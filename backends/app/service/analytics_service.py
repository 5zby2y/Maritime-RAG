"""科研分析编排服务层（衔接 Repository 数据访问与 Algorithms 纯科研算法层）。

职责边界：
- Service 层只负责：从只读 AISRepository 读取原始轨迹、调用 algorithms 层无状态算法、独立缓存清洗结果并返回标准化 UTC 响应；
- 绝不修改原始 AIS Parquet 数据，清洗结果独立存储在进程内有界 LRU 缓存中，原始轨迹与清洗轨迹可并行对比。
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from ..algorithms.registry import ResearchModelRegistry
from ..algorithms.seakeeping_physics import (
    ALGORITHM_VERSION as SEAKEEPING_ALGORITHM_VERSION,
)
from ..algorithms.seakeeping_physics import (
    DEFAULT_VESSEL_DIMS,
    KNOT_MS,
    KT_TO_MS,
    NMI_TO_KM,
    build_ship_resistance_params,
    check_imo_stability,
    era5_radial_wind_correction,
    fuel_consumption_tons,
    haversine_km,
    imo_encounter_period_ratio,
    power_components,
    quadrant_r34_km,
    resistance_domain_warnings,
    wave_added_speed_loss,
)
from ..algorithms.track_cleaning import ALGORITHM_VERSION, clean_ais_track_dataframe
from ..repository._duckdb_common import exec_duckdb, parse_utc_timestamp
from ..repository.ais_repo import AISRepository, _parse_iso_dt
from ..repository.weather_repo import (
    _NETCDF_LOCK,
    WeatherRepository,
    _bilinear_angle_deg,
    _bilinear_sample,
)

CLEANED_TRACK_CACHE_SIZE = 32
MAX_RAW_CLEAN_POINTS = 50_000


def _downsample_uniform(items: list[dict[str, Any]], max_points: int) -> tuple[list[dict[str, Any]], bool]:
    if max_points <= 0 or len(items) <= max_points:
        return items, False
    n = len(items)
    step = (n - 1) / max(1, max_points - 1)
    idxs = sorted({min(n - 1, int(round(i * step))) for i in range(max_points)} | {0, n - 1})
    return [items[i] for i in idxs], True


def _df_to_points(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    out: list[dict[str, Any]] = []
    for ts, lon, lat, spd, cog, src_idx in zip(
        df["updatetime"],
        df["lon"],
        df["lat"],
        df["speed"],
        df["course"],
        df["_source_row"],
        strict=True,
    ):
        ts_str = ts.isoformat(sep=" ") if isinstance(ts, datetime) else str(ts)[:19]
        out.append(
            {
                "updatetime": ts_str,
                "lon": round(float(lon), 6),
                "lat": round(float(lat), 6),
                "speed": round(float(spd), 2) if pd.notna(spd) else None,
                "course": round(float(cog), 1) if pd.notna(cog) else None,
                "source_index": int(src_idx),
            }
        )
    return out


class AnalyticsService:
    """科研分析统一编排服务（Phase 1：模型注册表 + 跳点清洗；Phase 4：IMO 稳性 + 风浪失速 + ITTC/Fujiwara/SNNM 阻力评估）。"""

    def __init__(
        self,
        ais_repo: AISRepository,
        model_registry: ResearchModelRegistry,
        weather_repo: WeatherRepository | None = None,
    ) -> None:
        self._ais = ais_repo
        self._registry = model_registry
        self._weather = weather_repo
        self._lock = threading.Lock()
        # 独立存储清洗后的轨迹结果（绝不覆盖原始 AIS 数据）
        self._cleaned_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._extra_wave_cache: dict[str, Any] | None = None
        self._extra_wave_loaded = False

    @property
    def model_registry(self) -> ResearchModelRegistry:
        return self._registry

    def list_research_models(
        self,
        *,
        stage: str | None = None,
        include_hash: bool = False,
    ) -> dict[str, Any]:
        """查询已注册科研算法与外部预训练模型资产的版本、路径、可用性及加载状态。"""
        models = self._registry.list_models(stage=stage, include_hash=include_hash)
        available_cnt = sum(1 for m in models if m["available"])
        loaded_cnt = sum(1 for m in models if m["loaded"])
        return {
            "total_models": len(models),
            "available_models": available_cnt,
            "loaded_models": loaded_cnt,
            "stage_filter": stage,
            "models": models,
        }

    def _fetch_raw_track_df(
        self,
        *,
        mmsi: str,
        start_time: str | None,
        end_time: str | None,
        dataset: str,
    ) -> tuple[pd.DataFrame, str, str]:
        mmsi_clean = str(mmsi or "").strip()
        if not mmsi_clean:
            raise ValueError("mmsi 不能为空")

        meta = self._ais.get_coverage_meta(dataset=dataset)
        t_range = meta.get("time_range") or {}
        t_end = parse_utc_timestamp(end_time, "end_time") if end_time else _parse_iso_dt(t_range.get("max_time"))
        if t_end is None:
            raise ValueError("AIS 数据集中没有有效时间记录")
        t_start = parse_utc_timestamp(start_time, "start_time") if start_time else (t_end - timedelta(hours=72))
        if t_start is None:
            raise ValueError("start_time 无效")
        if t_start > t_end:
            raise ValueError("start_time 不能晚于 end_time")

        start_str = t_start.isoformat(sep=" ")
        end_str = t_end.isoformat(sep=" ")

        with self._ais._readonly_conn() as (conn, datasets):
            table = self._ais._pick_dataset(dataset, datasets).name
            sql = f"""
                SELECT
                    CAST(mmsi AS VARCHAR) AS mmsi,
                    updatetime,
                    CAST(lon AS DOUBLE) AS lon,
                    CAST(lat AS DOUBLE) AS lat,
                    CAST(speed AS DOUBLE) AS speed,
                    CAST(course AS DOUBLE) AS course
                FROM {table}
                WHERE CAST(mmsi AS VARCHAR) = $mmsi
                  AND lon IS NOT NULL AND lat IS NOT NULL
                  AND updatetime >= CAST($start_time AS TIMESTAMP)
                  AND updatetime <= CAST($end_time AS TIMESTAMP)
                ORDER BY updatetime ASC, lon ASC, lat ASC
                LIMIT $limit
            """
            rows = exec_duckdb(
                conn,
                sql,
                {
                    "mmsi": mmsi_clean,
                    "start_time": start_str,
                    "end_time": end_str,
                    "limit": MAX_RAW_CLEAN_POINTS,
                },
            )
        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["mmsi", "updatetime", "lon", "lat", "speed", "course"])
        return df, start_str, end_str

    def clean_vessel_track(
        self,
        *,
        mmsi: str,
        start_time: str | None = None,
        end_time: str | None = None,
        dataset: str = "ais_all",
        max_points: int = 1200,
        enable_local_reversal: bool = True,
    ) -> dict[str, Any]:
        """非破坏性单船 AIS 跳点清洗：原始轨迹保持不变，清洗结果独立缓存并返回剔除跳点明细。"""
        mmsi_clean = str(mmsi or "").strip()
        if not mmsi_clean:
            raise ValueError("mmsi 不能为空")
        if not 50 <= int(max_points) <= 10_000:
            raise ValueError("max_points 必须在 50 到 10000 之间")

        raw_df, start_str, end_str = self._fetch_raw_track_df(
            mmsi=mmsi_clean,
            start_time=start_time,
            end_time=end_time,
            dataset=dataset,
        )
        cache_key = (dataset, mmsi_clean, start_str, end_str, bool(enable_local_reversal), len(raw_df))

        with self._lock:
            cached = self._cleaned_cache.get(cache_key)
            if cached is not None:
                self._cleaned_cache.move_to_end(cache_key)

        if cached is None:
            result = clean_ais_track_dataframe(
                raw_df,
                enable_local_reversal=bool(enable_local_reversal),
            )
            cleaned_full = _df_to_points(result["cleaned_df"])
            removed_full = _df_to_points(result["removed_df"])
            sig = hashlib.sha1(f"{dataset}:{mmsi_clean}:{start_str}:{end_str}:{len(raw_df)}".encode()).hexdigest()[:12]
            cached = {
                "clean_id": f"cln_{sig}",
                "algorithm_version": ALGORITHM_VERSION,
                "mmsi": mmsi_clean,
                "dataset": dataset,
                "timezone": "UTC",
                "raw_preserved": True,
                "time_window": {"start_time": start_str, "end_time": end_str},
                "calibration": {
                    "speed_threshold_kn": round(float(result["calibration"]["speed_threshold"]), 3),
                    "residual_threshold_kn": round(float(result["calibration"]["residual_threshold"]), 3),
                    "speed_ratio_threshold": round(float(result["calibration"]["speed_ratio_threshold"]), 3),
                    "calibration_source": result["calibration"]["calibration_source"],
                    "calibration_quantile": result["calibration"]["calibration_quantile"],
                    "calibration_edges": int(result["calibration"]["calibration_edges"]),
                },
                "diagnostics": result["diagnostics"],
                "cleaned_full": cleaned_full,
                "removed_full": removed_full,
            }
            with self._lock:
                self._cleaned_cache[cache_key] = cached
                self._cleaned_cache.move_to_end(cache_key)
                while len(self._cleaned_cache) > CLEANED_TRACK_CACHE_SIZE:
                    self._cleaned_cache.popitem(last=False)

        sampled_cleaned, was_sampled = _downsample_uniform(cached["cleaned_full"], int(max_points))
        return {
            "clean_id": cached["clean_id"],
            "algorithm_version": cached["algorithm_version"],
            "mmsi": cached["mmsi"],
            "dataset": cached["dataset"],
            "timezone": cached["timezone"],
            "raw_preserved": cached["raw_preserved"],
            "time_window": cached["time_window"],
            "calibration": cached["calibration"],
            "diagnostics": cached["diagnostics"],
            "sampled": was_sampled,
            "cleaned_points": sampled_cleaned,
            "removed_points": cached["removed_full"][:500],
            "total_removed_points": len(cached["removed_full"]),
        }

    def _get_extra_mwd_mwp(self) -> dict[str, Any] | None:
        """延迟加载 ERA5 扩展波向/波周期网格 (mwd/mwp)，不存在时返回 None 不报错。"""
        with self._lock:
            if self._extra_wave_loaded:
                return self._extra_wave_cache
        data: dict[str, Any] | None = None
        if self._registry.has("era5_doksuri_wave_mwd_mwp") and self._registry.is_available("era5_doksuri_wave_mwd_mwp"):
            nc_path = self._registry.get_spec("era5_doksuri_wave_mwd_mwp").path
            if nc_path is not None and nc_path.is_file():
                with _NETCDF_LOCK, xr.open_dataset(nc_path, engine="netcdf4") as ds:
                    t_coord = next((c for c in ds.coords if "time" in str(c).lower()), None)
                    if t_coord is not None and "mwd" in ds.data_vars and "mwp" in ds.data_vars:
                        t_vals = ds[t_coord].values.astype("datetime64[s]").astype(np.int64)
                        lats = np.asarray(ds["latitude"].values, dtype=np.float32)
                        lons = np.asarray(ds["longitude"].values, dtype=np.float32)
                        mwd = np.asarray(ds["mwd"].values, dtype=np.float32)
                        mwp = np.asarray(ds["mwp"].values, dtype=np.float32)
                        if lats.size >= 2 and float(lats[0]) < float(lats[-1]):
                            lats = lats[::-1].copy()
                            mwd = mwd[:, ::-1, :].copy()
                            mwp = mwp[:, ::-1, :].copy()
                        if lons.size >= 2 and float(lons[0]) > float(lons[-1]):
                            lons = lons[::-1].copy()
                            mwd = mwd[:, :, ::-1].copy()
                            mwp = mwp[:, :, ::-1].copy()
                        data = {
                            "t_sec": t_vals,
                            "lats": lats,
                            "lons": lons,
                            "mwd": mwd,
                            "mwp": mwp,
                            "source_file": nc_path.name,
                        }
        with self._lock:
            self._extra_wave_cache = data
            self._extra_wave_loaded = True
            return self._extra_wave_cache

    def assess_vessel_seakeeping(
        self,
        *,
        mmsi: str,
        start_time: str | None = None,
        end_time: str | None = None,
        storm: str | None = None,
        loa_m: float | None = None,
        beam_m: float | None = None,
        draught_m: float | None = None,
        roll_period_s: float | None = None,
        gap_minutes: int = 30,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """Phase 4: 沿途 IMO MSC.1/Circ.1228 C1/C2 稳性校核 + 风浪失速与代理油耗 + ITTC/Fujiwara/SNNM 分项阻力功估算。"""
        if self._weather is None:
            raise ValueError("海洋气象仓储未初始化，无法执行耐波稳性与阻力评估")
        mmsi_clean = str(mmsi or "").strip()
        if not mmsi_clean:
            raise ValueError("mmsi 不能为空")
        if not 5 <= int(gap_minutes) <= 360:
            raise ValueError("gap_minutes 必须在 5 到 360 分钟之间")

        meta = self._ais.get_coverage_meta(dataset=dataset)
        t_range = meta.get("time_range") or {}
        t_end = parse_utc_timestamp(end_time, "end_time") if end_time else _parse_iso_dt(t_range.get("max_time"))
        if t_end is None:
            raise ValueError("AIS 数据集中没有有效时间记录")
        t_start = parse_utc_timestamp(start_time, "start_time") if start_time else (t_end - timedelta(hours=48))
        if t_start is None:
            raise ValueError("start_time 无效")
        if t_start > t_end:
            raise ValueError("start_time 不能晚于 end_time")
        start_str = t_start.isoformat(sep=" ")
        end_str = t_end.isoformat(sep=" ")

        with self._ais._readonly_conn() as (conn, datasets):
            table = self._ais._pick_dataset(dataset, datasets).name
            rows = exec_duckdb(
                conn,
                f"""
                SELECT
                    updatetime,
                    CAST(lon AS DOUBLE) AS lon,
                    CAST(lat AS DOUBLE) AS lat,
                    CAST(speed AS DOUBLE) AS speed,
                    CAST(course AS DOUBLE) AS course,
                    CAST(draught AS DOUBLE) AS draught,
                    coalesce(nullif(trim(CAST(ship_class AS VARCHAR)), ''), 'generic') AS ship_class
                FROM {table}
                WHERE CAST(mmsi AS VARCHAR) = $mmsi
                  AND lon IS NOT NULL AND lat IS NOT NULL
                  AND updatetime >= CAST($start_time AS TIMESTAMP)
                  AND updatetime <= CAST($end_time AS TIMESTAMP)
                ORDER BY updatetime ASC, lon ASC, lat ASC
                LIMIT 20000
                """,
                {"mmsi": mmsi_clean, "start_time": start_str, "end_time": end_str},
            )

        if len(rows) < 2:
            return {
                "algorithm_version": SEAKEEPING_ALGORITHM_VERSION,
                "mmsi": mmsi_clean,
                "timezone": "UTC",
                "status": "insufficient_points",
                "message": f"船舶 {mmsi_clean} 在所选 UTC 时段内有效轨迹点不足（{len(rows)} 点），无法评估耐波稳性与阻力",
                "time_window": {"start_time": start_str, "end_time": end_str},
                "vessel_params": None,
                "imo_stability": None,
                "speed_and_fuel": None,
                "resistance_work": None,
                "risk_events": [],
                "series": [],
            }

        # 如点数 > 600，按时间均匀抽样并保留首尾（同时保留所有跨缺报边界）以兼顾精度与亚秒级响应
        parsed_pts: list[tuple[datetime, dict[str, Any]]] = []
        for r in rows:
            dt_v = _parse_iso_dt(r.get("updatetime"))
            if dt_v is not None:
                parsed_pts.append((dt_v, r))
        if len(parsed_pts) > 600:
            step = (len(parsed_pts) - 1) / 599.0
            keep_idx = {0, len(parsed_pts) - 1}
            for k in range(600):
                keep_idx.add(min(len(parsed_pts) - 1, int(round(k * step))))
            gap_sec = float(gap_minutes * 60)
            for idx in range(1, len(parsed_pts)):
                if (parsed_pts[idx][0] - parsed_pts[idx - 1][0]).total_seconds() > gap_sec:
                    keep_idx.add(idx - 1)
                    keep_idx.add(idx)
            parsed_pts = [parsed_pts[i] for i in sorted(keep_idx)]

        # 解析船型与尺度（优先采用用户输入，其次 AIS 中位吃水，其余按船型默认假设并显式披露）
        raw_classes = [str(r.get("ship_class") or "generic") for _, r in parsed_pts]
        ship_class = next((c for c in raw_classes if c and c not in ("Unknown", "generic")), "generic")
        defaults = DEFAULT_VESSEL_DIMS.get(ship_class, DEFAULT_VESSEL_DIMS["generic"])
        obs_draughts = [
            float(r["draught"])
            for _, r in parsed_pts
            if r.get("draught") is not None and 1.0 <= float(r["draught"]) <= 28.0
        ]
        eff_loa = float(loa_m) if loa_m is not None else defaults["loa_m"]
        eff_beam = float(beam_m) if beam_m is not None else defaults["beam_m"]
        eff_draught = (
            float(draught_m)
            if draught_m is not None
            else (float(np.median(obs_draughts)) if obs_draughts else defaults["draught_m"])
        )
        eff_draught = min(eff_draught, eff_beam * 0.48)  # 保证 SNNM 宽吃水比 B/T > 2
        eff_roll_period = float(roll_period_s) if roll_period_s is not None else defaults["roll_period_s"]
        eff_lpp = round(eff_loa * 0.97, 2)

        # 批量读取 ERA5 风场与浪场 + 扩展 mwd/mwp 场
        dts = [dt_v for dt_v, _ in parsed_pts]
        oper_batch = self._weather._load_era5_hours_batch("oper", dts)
        wave_batch = self._weather._load_era5_hours_batch("wave", dts)
        extra_wave = self._get_extra_mwd_mwp()

        # 如指定台风，读取台风路径以便内核风速径向修正
        ty_pts: list[tuple[float, dict[str, Any]]] = []
        storm_meta: dict[str, Any] | None = None
        if storm and storm.strip():
            try:
                tp = self._weather.get_typhoon_track(storm.strip())
                storm_meta = dict(tp["storm"])
                for p in tp.get("track") or []:
                    pdt = _parse_iso_dt(p.get("obs_time"))
                    if pdt is not None:
                        ty_pts.append((pdt.replace(tzinfo=UTC).timestamp(), p))
                ty_pts.sort(key=lambda x: x[0])
            except Exception:
                ty_pts = []

        def _nearest_typhoon(ts_sec: float) -> dict[str, Any] | None:
            if not ty_pts:
                return None
            best = min(ty_pts, key=lambda x: abs(x[0] - ts_sec))
            return best[1] if abs(best[0] - ts_sec) <= 6 * 3600.0 else None

        n_pts = len(parsed_pts)
        u10_arr = np.full(n_pts, np.nan, dtype=np.float64)
        v10_arr = np.full(n_pts, np.nan, dtype=np.float64)
        wind_ms_arr = np.full(n_pts, np.nan, dtype=np.float64)
        swh_arr = np.full(n_pts, np.nan, dtype=np.float64)
        shts_arr = np.full(n_pts, np.nan, dtype=np.float64)
        mwd_arr = np.full(n_pts, np.nan, dtype=np.float64)
        mwp_arr = np.full(n_pts, np.nan, dtype=np.float64)
        speed_kn_arr = np.zeros(n_pts, dtype=np.float64)
        course_arr = np.zeros(n_pts, dtype=np.float64)
        lon_arr = np.zeros(n_pts, dtype=np.float64)
        lat_arr = np.zeros(n_pts, dtype=np.float64)
        ts_sec_arr = np.zeros(n_pts, dtype=np.float64)

        mwd_mwp_obs_cnt = 0
        wind_corr_applied_cnt = 0

        for idx, (dt_v, r) in enumerate(parsed_pts):
            lon = float(r["lon"])
            lat = float(r["lat"])
            lon_arr[idx] = lon
            lat_arr[idx] = lat
            speed_kn_arr[idx] = max(0.0, float(r["speed"])) if r.get("speed") is not None else 0.0
            course_arr[idx] = float(r["course"]) % 360.0 if r.get("course") is not None else 0.0
            t_s = dt_v.replace(tzinfo=UTC).timestamp()
            ts_sec_arr[idx] = t_s

            hkey = ((dt_v + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)).isoformat(sep=" ")
            op = oper_batch.get(hkey)
            if op is not None:
                u_val = _bilinear_sample(op["lats"], op["lons"], op["arrays"]["u10"], lat, lon) if "u10" in op["arrays"] else None
                v_val = _bilinear_sample(op["lats"], op["lons"], op["arrays"]["v10"], lat, lon) if "v10" in op["arrays"] else None
                if u_val is not None and v_val is not None:
                    u10_arr[idx] = u_val
                    v10_arr[idx] = v_val
                    w_raw = math.hypot(u_val, v_val)
                    w_eff = w_raw
                    ty_p = _nearest_typhoon(t_s)
                    if ty_p is not None and ty_p.get("max_wind_kt") is not None:
                        r34_q_arr = np.array(
                            [float(ty_p.get(k) or 0.0) * NMI_TO_KM for k in ("r34_ne", "r34_se", "r34_sw", "r34_nw")],
                            dtype=np.float64,
                        )
                        d_st_km = float(haversine_km(lon, lat, float(ty_p["lon"]), float(ty_p["lat"])))
                        r34_km = float(quadrant_r34_km(lon, lat, float(ty_p["lon"]), float(ty_p["lat"]), r34_q_arr))
                        w_corr = era5_radial_wind_correction(w_raw, d_st_km, float(ty_p["max_wind_kt"]), r34_km)
                        if w_corr > w_raw + 0.05:
                            scale = w_corr / max(w_raw, 1e-6)
                            u10_arr[idx] *= scale
                            v10_arr[idx] *= scale
                            w_eff = w_corr
                            wind_corr_applied_cnt += 1
                    wind_ms_arr[idx] = w_eff

            wp = wave_batch.get(hkey)
            if wp is not None:
                swh_v = _bilinear_sample(wp["lats"], wp["lons"], wp["arrays"]["swh"], lat, lon) if "swh" in wp["arrays"] else None
                shts_v = _bilinear_sample(wp["lats"], wp["lons"], wp["arrays"]["shts"], lat, lon) if "shts" in wp["arrays"] else None
                mdts_v = _bilinear_angle_deg(wp["lats"], wp["lons"], wp["arrays"]["mdts"], lat, lon) if "mdts" in wp["arrays"] else None
                if swh_v is not None:
                    swh_arr[idx] = max(0.0, swh_v)
                if shts_v is not None:
                    shts_arr[idx] = max(0.0, shts_v)
                if mdts_v is not None:
                    mwd_arr[idx] = mdts_v

            if extra_wave is not None:
                ti = int(np.argmin(np.abs(extra_wave["t_sec"] - t_s)))
                if abs(float(extra_wave["t_sec"][ti]) - t_s) <= 3600.0:
                    ew_mwd = _bilinear_angle_deg(extra_wave["lats"], extra_wave["lons"], extra_wave["mwd"][ti], lat, lon)
                    ew_mwp = _bilinear_sample(extra_wave["lats"], extra_wave["lons"], extra_wave["mwp"][ti], lat, lon)
                    if ew_mwd is not None:
                        mwd_arr[idx] = ew_mwd
                    if ew_mwp is not None and ew_mwp > 0.5:
                        mwp_arr[idx] = ew_mwp
                        mwd_mwp_obs_cnt += 1

        # 有效时间段掩码（绝不跨缺报积分）
        dt_h_seg = np.diff(ts_sec_arr) / 3600.0
        valid_seg = (dt_h_seg > 0.0) & (dt_h_seg <= float(gap_minutes) / 60.0)
        valid_obs_hours = float(np.sum(dt_h_seg[valid_seg]))

        # 1. IMO MSC.1/Circ.1228 C1/C2 稳性与 T_R / T_E 共振比（仅在具备真实 swh + mwd + mwp 的点计算）
        imo_valid = np.isfinite(swh_arr) & np.isfinite(mwd_arr) & np.isfinite(mwp_arr) & (mwp_arr > 0.5)
        c1_arr = np.zeros(n_pts, dtype=bool)
        c2_arr = np.zeros(n_pts, dtype=bool)
        tr_te_arr = np.full(n_pts, np.nan, dtype=np.float64)
        if np.any(imo_valid):
            c1_v, c2_v = check_imo_stability(
                speed_kn_arr[imo_valid],
                course_arr[imo_valid],
                swh_arr[imo_valid],
                mwd_arr[imo_valid],
                mwp_arr[imo_valid],
                L_pp=eff_lpp,
                T_phi=eff_roll_period,
            )
            c1_arr[imo_valid] = np.asarray(c1_v, dtype=bool)
            c2_arr[imo_valid] = np.asarray(c2_v, dtype=bool)
            tr_te_arr[imo_valid] = imo_encounter_period_ratio(
                speed_kn_arr[imo_valid],
                course_arr[imo_valid],
                mwd_arr[imo_valid],
                mwp_arr[imo_valid],
                T_phi=eff_roll_period,
            )

        c1_hours = float(np.sum(dt_h_seg[valid_seg & (c1_arr[:-1] | c1_arr[1:])]))
        c2_hours = float(np.sum(dt_h_seg[valid_seg & (c2_arr[:-1] | c2_arr[1:])]))
        imo_any_hours = float(np.sum(dt_h_seg[valid_seg & ((c1_arr[:-1] | c2_arr[:-1]) | (c1_arr[1:] | c2_arr[1:]))]))

        risk_events: list[dict[str, Any]] = []
        for idx in np.flatnonzero(c1_arr | c2_arr):
            i = int(idx)
            risk_events.append(
                {
                    "time_utc": parsed_pts[i][0].isoformat(sep=" "),
                    "lon": round(float(lon_arr[i]), 5),
                    "lat": round(float(lat_arr[i]), 5),
                    "c1_surf_riding": bool(c1_arr[i]),
                    "c2_resonance_roll": bool(c2_arr[i]),
                    "t_r_over_t_e": round(float(tr_te_arr[i]), 3) if np.isfinite(tr_te_arr[i]) else None,
                    "swh_m": round(float(swh_arr[i]), 2) if np.isfinite(swh_arr[i]) else None,
                    "mwp_s": round(float(mwp_arr[i]), 2) if np.isfinite(mwp_arr[i]) else None,
                    "wind_kt": round(float(wind_ms_arr[i]) / KT_TO_MS, 1) if np.isfinite(wind_ms_arr[i]) else None,
                    "speed_kn": round(float(speed_kn_arr[i]), 1),
                    "course_deg": round(float(course_arr[i]), 1),
                }
            )

        # 2. 方向性风浪增阻失速 & 三次方代理油耗（严格复用 next/env/physics.py）
        wx_valid = np.isfinite(wind_ms_arr) & np.isfinite(swh_arr) & np.isfinite(mwd_arr)
        v_pred_arr = np.full(n_pts, np.nan, dtype=np.float64)
        loss_pct_arr = np.full(n_pts, np.nan, dtype=np.float64)
        if np.any(wx_valid):
            v_pred = wave_added_speed_loss(
                speed_kn_arr[wx_valid],
                course_arr[wx_valid],
                swh_arr[wx_valid],
                mwd_arr[wx_valid],
                wind_ms_arr[wx_valid],
            )
            v_pred_arr[wx_valid] = np.asarray(v_pred, dtype=np.float64)
            moving_m = wx_valid & (speed_kn_arr > 0.5)
            if np.any(moving_m):
                loss_pct_arr[moving_m] = np.clip(
                    (speed_kn_arr[moving_m] - v_pred_arr[moving_m]) / np.maximum(speed_kn_arr[moving_m], 0.5) * 100.0,
                    0.0,
                    100.0,
                )

        seg_mid_spd = 0.5 * (speed_kn_arr[:-1] + speed_kn_arr[1:])
        fuel_proxy_tons = float(np.sum(fuel_consumption_tons(seg_mid_spd[valid_seg], dt_h_seg[valid_seg])))

        # 3. ITTC-1957 + Fujiwara + SNNM 分项阻力有效功（kWh）
        res_block: dict[str, Any]
        power_kw_arr = np.full(n_pts, np.nan, dtype=np.float64)
        res_valid_mask = (
            np.isfinite(u10_arr)
            & np.isfinite(v10_arr)
            & np.isfinite(swh_arr)
            & np.isfinite(mwd_arr)
            & np.isfinite(mwp_arr)
            & (mwp_arr > 0.5)
            & (speed_kn_arr > 0.05)
        )
        if self._registry.has("resistance_model_config") and self._registry.is_available("resistance_model_config") and int(res_valid_mask.sum()) >= 2:
            cfg = self._registry.load("resistance_model_config")
            p_ship, scenario, assumed = build_ship_resistance_params(
                ship_class=ship_class,
                loa_m=eff_loa,
                beam_m=eff_beam,
                cfg=cfg,
                scenario_id="primary",
            )
            idx_v = np.flatnonzero(res_valid_mask)
            v_ms_v = speed_kn_arr[idx_v] * KNOT_MS
            draught_v = np.full(len(idx_v), eff_draught, dtype=np.float64)
            shts_clean = np.where(np.isfinite(shts_arr[idx_v]), shts_arr[idx_v], 0.0)
            wave_in = {
                "swh": swh_arr[idx_v],
                "pp1d": mwp_arr[idx_v],
                "mwd": np.where(swh_arr[idx_v] == 0.0, course_arr[idx_v], mwd_arr[idx_v]),
                "shts": shts_clean,
            }
            wind_in = {"u10": u10_arr[idx_v], "v10": v10_arr[idx_v]}
            try:
                p_net_v, parts_v = power_components(
                    v_ms_v,
                    course_arr[idx_v],
                    course_arr[idx_v],
                    draught_v,
                    wind_in,
                    wave_in,
                    p_ship,
                    cfg,
                    scenario,
                )
                power_kw_arr[idx_v] = p_net_v
                parts_full = {k: np.full(n_pts, np.nan, dtype=np.float64) for k in parts_v}
                for k, arr_v in parts_v.items():
                    parts_full[k][idx_v] = arr_v

                def _trapz_kwh(arr_f: np.ndarray) -> float:
                    m_seg = valid_seg & np.isfinite(arr_f[:-1]) & np.isfinite(arr_f[1:])
                    if not np.any(m_seg):
                        return 0.0
                    return float(np.sum(0.5 * (arr_f[:-1][m_seg] + arr_f[1:][m_seg]) * dt_h_seg[m_seg]))

                total_kwh = _trapz_kwh(power_kw_arr)
                water_kwh = _trapz_kwh(parts_full["water"])
                air_kwh = _trapz_kwh(parts_full["air"])
                wave_kwh = _trapz_kwh(parts_full["wave"])
                floor_kwh = _trapz_kwh(parts_full["floor_correction"])
                flags = resistance_domain_warnings(v_ms_v, draught_v, p_ship, wave_in, wind_in)
                if np.any(parts_v["floor_correction"] > 0):
                    flags.append("顺风浪助推_净需求下限为零")
                res_block = {
                    "status": "ok",
                    "scenario_id": "primary",
                    "total_effective_work_kwh": round(total_kwh, 2),
                    "water_kwh": round(water_kwh, 2),
                    "air_kwh": round(air_kwh, 2),
                    "wave_kwh": round(wave_kwh, 2),
                    "floor_correction_kwh": round(floor_kwh, 2),
                    "mean_power_kw": round(float(np.nanmean(p_net_v)), 1),
                    "max_power_kw": round(float(np.nanmax(p_net_v)), 1),
                    "valid_points": int(len(idx_v)),
                    "domain_warnings": flags,
                    "assumed_parameters": assumed,
                    "assumption_notice": "单位 kWh 为未标定的探索性有效推进阻力功估算（ITTC-1957 + Fujiwara + SNNM），不可直接等同于实测燃油吨数或主机轴功。",
                }
            except Exception as exc:
                res_block = {
                    "status": "failed",
                    "message": f"ITTC/Fujiwara/SNNM 阻力计算异常：{exc}",
                    "domain_warnings": [],
                }
        else:
            reason = (
                "缺少真实波周期 mwp 观测覆盖（当前仅 2023-07-19~07-31 UTC 挂载了 ERA5 mwd/mwp 扩展场）"
                if mwd_mwp_obs_cnt < 2
                else "resistance_model.json 未挂载或有效在航点数不足"
            )
            res_block = {
                "status": "unavailable",
                "message": reason,
                "domain_warnings": [],
            }

        # 组装紧凑时间序列（最多 200 点供前端/AI 使用）
        series_step = max(1, math.ceil(n_pts / 200))
        series_indices = sorted(set(range(0, n_pts, series_step)) | {n_pts - 1} | {int(x) for x in np.flatnonzero(c1_arr | c2_arr)})
        series_out = [
            {
                "time_utc": parsed_pts[i][0].isoformat(sep=" "),
                "lon": round(float(lon_arr[i]), 5),
                "lat": round(float(lat_arr[i]), 5),
                "speed_kn": round(float(speed_kn_arr[i]), 2),
                "wind_kt": round(float(wind_ms_arr[i]) / KT_TO_MS, 1) if np.isfinite(wind_ms_arr[i]) else None,
                "swh_m": round(float(swh_arr[i]), 2) if np.isfinite(swh_arr[i]) else None,
                "mwp_s": round(float(mwp_arr[i]), 2) if np.isfinite(mwp_arr[i]) else None,
                "t_r_over_t_e": round(float(tr_te_arr[i]), 3) if np.isfinite(tr_te_arr[i]) else None,
                "c1": bool(c1_arr[i]),
                "c2": bool(c2_arr[i]),
                "power_kw": round(float(power_kw_arr[i]), 1) if np.isfinite(power_kw_arr[i]) else None,
            }
            for i in series_indices[:260]
        ]

        valid_tr_te = tr_te_arr[np.isfinite(tr_te_arr)]
        valid_loss = loss_pct_arr[np.isfinite(loss_pct_arr)]
        return {
            "algorithm_version": SEAKEEPING_ALGORITHM_VERSION,
            "mmsi": mmsi_clean,
            "timezone": "UTC",
            "status": "ok",
            "time_window": {"start_time": start_str, "end_time": end_str},
            "storm": storm_meta,
            "vessel_params": {
                "ship_class": ship_class,
                "loa_m": round(eff_loa, 1),
                "lpp_m": eff_lpp,
                "beam_m": round(eff_beam, 1),
                "draught_m": round(eff_draught, 2),
                "roll_period_s": round(eff_roll_period, 1),
                "draught_source": "user_input" if draught_m is not None else ("ais_median" if obs_draughts else "ship_class_default"),
                "dims_source": "user_input" if (loa_m is not None and beam_m is not None) else "ship_class_default",
            },
            "data_coverage": {
                "evaluated_points": n_pts,
                "valid_obs_hours": round(valid_obs_hours, 2),
                "mwd_mwp_observed_points": mwd_mwp_obs_cnt,
                "mwd_mwp_coverage_pct": round(mwd_mwp_obs_cnt / max(n_pts, 1) * 100.0, 1),
                "mwd_mwp_source": extra_wave["source_file"] if (extra_wave and mwd_mwp_obs_cnt > 0) else None,
                "typhoon_core_wind_corrected_points": wind_corr_applied_cnt,
            },
            "imo_stability": {
                "c1_surf_riding_hours": round(c1_hours, 2),
                "c2_resonance_roll_hours": round(c2_hours, 2),
                "total_violation_hours": round(imo_any_hours, 2),
                "c1_trigger_points": int(c1_arr.sum()),
                "c2_trigger_points": int(c2_arr.sum()),
                "max_t_r_over_t_e": round(float(np.max(valid_tr_te)), 3) if len(valid_tr_te) else None,
                "in_sync_roll_zone_points": int(np.sum((valid_tr_te >= 0.7) & (valid_tr_te <= 1.3))),
                "in_param_roll_zone_points": int(np.sum((valid_tr_te >= 1.7) & (valid_tr_te <= 2.3))),
                "available": bool(np.any(imo_valid)),
            },
            "speed_and_fuel": {
                "mean_speed_loss_pct": round(float(np.mean(valid_loss)), 2) if len(valid_loss) else None,
                "max_speed_loss_pct": round(float(np.max(valid_loss)), 2) if len(valid_loss) else None,
                "estimated_fuel_proxy_tons": round(fuel_proxy_tons, 2),
                "max_wind_kt": round(float(np.nanmax(wind_ms_arr)) / KT_TO_MS, 1) if np.any(np.isfinite(wind_ms_arr)) else None,
                "max_swh_m": round(float(np.nanmax(swh_arr)), 2) if np.any(np.isfinite(swh_arr)) else None,
                "fuel_model_note": "基于三次方主机+辅机代理模型（设计航速 13.5 kn），仅供参考趋势。",
            },
            "resistance_work": res_block,
            "risk_events": risk_events[:120],
            "series": series_out,
        }
