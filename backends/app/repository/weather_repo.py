"""海洋气象与台风只读仓储（UTC 口径：DuckDB 查台风 Parquet + xarray 查 ERA5 NetCDF + 台风×AIS 联动）。"""

from __future__ import annotations

import bisect
import math
import re
import threading
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import xarray as xr

from ..config.settings import DEFAULT_AIS_DATA_DIR, DEFAULT_WEATHER_DATA_DIR
from ._duckdb_common import (
    STATEMENT_TIMEOUT_SEC,
    escape_like,
    exec_duckdb,
    find_parquet_files,
    open_duckdb_views,
    parse_utc_timestamp,
)

WEATHER_ENGINE = "duckdb+xarray"
MAX_WEATHER_POINTS = 168
MS_TO_KT = 1.9438444924406

_BEAUFORT_MS = (0.3, 1.6, 3.4, 5.5, 8.0, 10.8, 13.9, 17.2, 20.8, 24.5, 28.5, 32.7)
_COMPASS_16 = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")
_ERA5_FILE_RE = re.compile(r"^(oper|wave)_(\d{4})_(\d{2})\.nc$", re.IGNORECASE)
_ERA5_HOUR_CACHE_SIZE = 168
_PERIOD_SCREEN_CACHE_SIZE = 16
_STORM_KEYS = ("sid", "name", "basin", "start_time", "end_time", "peak_wind_kt", "min_pres_hpa", "min_lat", "max_lat", "min_lon", "max_lon")
_NETCDF_LOCK = threading.Lock()  # libnetcdf/HDF5 默认非线程安全，读取 .nc 时统一串行保护


def _haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """计算两点间大圆距离（海里 nm）。"""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 3440.065 * 2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """计算从点1指向点2的初始真方位（0°=正北，顺时针 0~360°）。"""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _quadrant_from_bearing(bearing_deg: float) -> str:
    b = bearing_deg % 360.0
    if b < 90.0:
        return "NE"
    if b < 180.0:
        return "SE"
    if b < 270.0:
        return "SW"
    return "NW"


def _pos_radius(val: Any) -> float | None:
    if val is None:
        return None
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        return None
    return round(fv, 1)


def _eval_wind_ring(dist_nm: float, bearing_deg: float, storm_pt: dict[str, Any]) -> dict[str, Any]:
    """根据台风中心指向船位的方位确定象限，评估 R34/R50/R64 风圈距离比与内外状态。"""
    quad = _quadrant_from_bearing(bearing_deg)
    q_low = quad.lower()
    r34_q = _pos_radius(storm_pt.get(f"r34_{q_low}"))
    r50_q = _pos_radius(storm_pt.get(f"r50_{q_low}"))
    r64_q = _pos_radius(storm_pt.get(f"r64_{q_low}"))

    r34_ratio = round(dist_nm / r34_q, 3) if r34_q is not None else None
    r50_ratio = round(dist_nm / r50_q, 3) if r50_q is not None else None
    r64_ratio = round(dist_nm / r64_q, 3) if r64_q is not None else None

    if r64_q is not None and dist_nm <= r64_q:
        ring_status = "inside_r64"
    elif r50_q is not None and dist_nm <= r50_q:
        ring_status = "inside_r50"
    elif r34_q is not None and dist_nm <= r34_q:
        ring_status = "inside_r34"
    elif r34_q is not None:
        ring_status = "outside"
    else:
        ring_status = "insufficient_radii"

    return {
        "quadrant": quad,
        "r34_nm": r34_q,
        "r50_nm": r50_q,
        "r64_nm": r64_q,
        "r34_ratio": r34_ratio,
        "r50_ratio": r50_ratio,
        "r64_ratio": r64_ratio,
        "ring_status": ring_status,
        "in_r34": r34_q is not None and dist_nm <= r34_q,
        "in_r50": r50_q is not None and dist_nm <= r50_q,
        "in_r64": r64_q is not None and dist_nm <= r64_q,
    }


def _match_typhoon_frame(
    track: list[dict[str, Any]],
    target_dt: datetime,
    *,
    edge_pad_hours: float = 0.0,
    max_delta_hours: float = 6.0,
) -> dict[str, Any] | None:
    """严格在台风观测起止生命周期 [first_obs, last_obs] 内匹配最近观测帧（并列取更早帧）；边界外不外延，返回 None。"""
    parsed: list[tuple[datetime, dict[str, Any]]] = []
    for pt in track:
        obs_str = str(pt.get("obs_time") or "").strip()
        if not obs_str:
            continue
        try:
            dt = datetime.fromisoformat(obs_str.replace("Z", "")).replace(tzinfo=None)
        except ValueError:
            continue
        parsed.append((dt, pt))
    if not parsed:
        return None
    first_dt, last_dt = parsed[0][0], parsed[-1][0]
    if target_dt < first_dt - timedelta(hours=edge_pad_hours) or target_dt > last_dt + timedelta(hours=edge_pad_hours):
        return None
    best_pt: dict[str, Any] | None = None
    best_diff = float("inf")
    for dt, pt in parsed:
        diff = abs((dt - target_dt).total_seconds())
        if diff < best_diff - 1e-6:
            best_diff = diff
            best_pt = pt
    if best_pt is None or best_diff > max_delta_hours * 3600.0:
        return None
    return best_pt


def _compass_16(deg: float) -> str:
    return _COMPASS_16[int(((deg % 360.0) + 11.25) // 22.5) % 16]


def _bilinear_sample(lats: np.ndarray, lons: np.ndarray, grid: np.ndarray, lat: float, lon: float) -> float | None:
    """在北→南降序 lats 与西→东升序 lons 的 2D 网格上做双线性插值，自动跳过陆地 NaN。"""
    n_lat, n_lon = grid.shape
    if n_lat == 0 or n_lon == 0:
        return None
    if lat > float(lats[0]) + 0.5 or lat < float(lats[-1]) - 0.5 or lon < float(lons[0]) - 0.5 or lon > float(lons[-1]) + 0.5:
        return None
    neg_lats = -lats
    r_hi = int(np.searchsorted(neg_lats, -lat))
    r0 = max(0, min(n_lat - 1, r_hi - 1))
    r1 = max(0, min(n_lat - 1, r_hi))
    c_hi = int(np.searchsorted(lons, lon))
    c0 = max(0, min(n_lon - 1, c_hi - 1))
    c1 = max(0, min(n_lon - 1, c_hi))

    y0, y1 = float(lats[r0]), float(lats[r1])
    x0, x1 = float(lons[c0]), float(lons[c1])
    ty = 0.0 if abs(y1 - y0) < 1e-9 else max(0.0, min(1.0, (lat - y0) / (y1 - y0)))
    tx = 0.0 if abs(x1 - x0) < 1e-9 else max(0.0, min(1.0, (lon - x0) / (x1 - x0)))

    corners = (
        (grid[r0, c0], (1.0 - ty) * (1.0 - tx)),
        (grid[r0, c1], (1.0 - ty) * tx),
        (grid[r1, c0], ty * (1.0 - tx)),
        (grid[r1, c1], ty * tx),
    )
    w_sum = 0.0
    v_sum = 0.0
    for val, w in corners:
        fv = float(val)
        if math.isfinite(fv) and w > 0:
            v_sum += fv * w
            w_sum += w
    if w_sum <= 1e-9:
        nr = r0 if abs(lat - y0) <= abs(lat - y1) else r1
        nc = c0 if abs(lon - x0) <= abs(lon - x1) else c1
        fv = float(grid[nr, nc])
        return fv if math.isfinite(fv) else None
    return v_sum / w_sum


def _bilinear_angle_deg(lats: np.ndarray, lons: np.ndarray, deg_grid: np.ndarray, lat: float, lon: float) -> float | None:
    """对角度网格（0~360°）按 sin/cos 分量双线性插值，避免跨越 0°/360° 产生 180° 错误均值。"""
    rad = np.deg2rad(deg_grid)
    s_val = _bilinear_sample(lats, lons, np.sin(rad), lat, lon)
    c_val = _bilinear_sample(lats, lons, np.cos(rad), lat, lon)
    if s_val is None or c_val is None or (abs(s_val) < 1e-9 and abs(c_val) < 1e-9):
        return None
    return round((math.degrees(math.atan2(s_val, c_val)) + 360.0) % 360.0, 1)


def _bilinear_sample_vec(
    lats: np.ndarray,
    lons: np.ndarray,
    grid: np.ndarray,
    lat_arr: np.ndarray,
    lon_arr: np.ndarray,
) -> np.ndarray:
    """向量化 2D 双线性插值（与 _bilinear_sample 数学口径一致，自动跳过陆地 NaN，适合数万轨迹点毫秒级批量计算）。"""
    n = lat_arr.size
    out = np.full(n, np.nan, dtype=np.float64)
    n_lat, n_lon = grid.shape
    if n == 0 or n_lat == 0 or n_lon == 0:
        return out

    in_box = (
        (lat_arr <= float(lats[0]) + 0.5)
        & (lat_arr >= float(lats[-1]) - 0.5)
        & (lon_arr >= float(lons[0]) - 0.5)
        & (lon_arr <= float(lons[-1]) + 0.5)
    )
    if not np.any(in_box):
        return out

    la = lat_arr[in_box]
    lo = lon_arr[in_box]
    neg_lats = -lats.astype(np.float64)
    lons_f = lons.astype(np.float64)
    lats_f = lats.astype(np.float64)

    r_hi = np.searchsorted(neg_lats, -la)
    r0 = np.clip(r_hi - 1, 0, n_lat - 1)
    r1 = np.clip(r_hi, 0, n_lat - 1)
    c_hi = np.searchsorted(lons_f, lo)
    c0 = np.clip(c_hi - 1, 0, n_lon - 1)
    c1 = np.clip(c_hi, 0, n_lon - 1)

    y0, y1 = lats_f[r0], lats_f[r1]
    x0, x1 = lons_f[c0], lons_f[c1]
    dy = y1 - y0
    dx = x1 - x0
    ty = np.where(np.abs(dy) < 1e-9, 0.0, np.clip((la - y0) / np.where(np.abs(dy) < 1e-9, 1.0, dy), 0.0, 1.0))
    tx = np.where(np.abs(dx) < 1e-9, 0.0, np.clip((lo - x0) / np.where(np.abs(dx) < 1e-9, 1.0, dx), 0.0, 1.0))

    v00 = grid[r0, c0].astype(np.float64)
    v01 = grid[r0, c1].astype(np.float64)
    v10 = grid[r1, c0].astype(np.float64)
    v11 = grid[r1, c1].astype(np.float64)

    w00 = (1.0 - ty) * (1.0 - tx)
    w01 = (1.0 - ty) * tx
    w10 = ty * (1.0 - tx)
    w11 = ty * tx

    w_sum = np.zeros_like(la)
    v_sum = np.zeros_like(la)
    for vv, ww in ((v00, w00), (v01, w01), (v10, w10), (v11, w11)):
        ok = np.isfinite(vv) & (ww > 0.0)
        v_sum = np.where(ok, v_sum + np.where(ok, vv * ww, 0.0), v_sum)
        w_sum = np.where(ok, w_sum + np.where(ok, ww, 0.0), w_sum)

    res = np.where(w_sum > 1e-9, v_sum / np.where(w_sum > 1e-9, w_sum, 1.0), np.nan)
    # 极端贴格点但权重为 0 时退回最近格点
    fallback_mask = w_sum <= 1e-9
    if np.any(fallback_mask):
        nr = np.where(np.abs(la - y0) <= np.abs(la - y1), r0, r1)
        nc = np.where(np.abs(lo - x0) <= np.abs(lo - x1), c0, c1)
        near_v = grid[nr, nc].astype(np.float64)
        res = np.where(fallback_mask & np.isfinite(near_v), near_v, res)

    out[in_box] = res
    return out


def _bilinear_angle_deg_vec(
    lats: np.ndarray,
    lons: np.ndarray,
    deg_grid: np.ndarray,
    lat_arr: np.ndarray,
    lon_arr: np.ndarray,
) -> np.ndarray:
    """向量化圆周角度双线性插值（sin/cos 分量平均，杜绝 355°/5° 均值变成 180°）。"""
    rad = np.deg2rad(deg_grid.astype(np.float64))
    sv = _bilinear_sample_vec(lats, lons, np.sin(rad), lat_arr, lon_arr)
    cv = _bilinear_sample_vec(lats, lons, np.cos(rad), lat_arr, lon_arr)
    ok = np.isfinite(sv) & np.isfinite(cv) & ((np.abs(sv) >= 1e-9) | (np.abs(cv) >= 1e-9))
    out = np.full(lat_arr.size, np.nan, dtype=np.float64)
    if np.any(ok):
        out[ok] = np.round((np.degrees(np.arctan2(sv[ok], cv[ok])) + 360.0) % 360.0, 1)
    return out


def _downsample_series_preserving_extrema(
    series: list[dict[str, Any]],
    max_points: int,
    mandatory_indices: set[int],
) -> list[dict[str, Any]]:
    """按连续段均匀抽样绘图序列，同时强制保留所有段首尾及极值关键点（max_wind/max_swh/min_dist/min_ratio）。"""
    n = len(series)
    if n <= max_points:
        return series

    # 收集每段的起止索引范围
    seg_ranges: list[tuple[int, int]] = []
    start_i = 0
    for i in range(1, n):
        if series[i].get("segment_id") != series[i - 1].get("segment_id"):
            seg_ranges.append((start_i, i - 1))
            start_i = i
    seg_ranges.append((start_i, n - 1))

    kept: set[int] = {idx for idx in mandatory_indices if 0 <= idx < n}
    for s0, s1 in seg_ranges:
        kept.add(s0)
        kept.add(s1)

    if len(kept) < max_points:
        budget = max_points - len(kept)
        for s0, s1 in seg_ranges:
            seg_len = s1 - s0 + 1
            if seg_len <= 2:
                continue
            quota = max(0, round(budget * (seg_len / n)))
            if quota <= 0:
                continue
            step = (seg_len - 1) / float(quota + 1)
            for k in range(1, quota + 1):
                idx = s0 + round(k * step)
                if s0 <= idx <= s1:
                    kept.add(idx)

    ordered = sorted(kept)
    if len(ordered) > max_points:
        # 优先保留 mandatory_indices 与首尾点，裁剪其余均匀点
        core = {idx for idx in mandatory_indices if 0 <= idx < n} | {0, n - 1}
        extras = [i for i in ordered if i not in core]
        need_extra = max(0, max_points - len(core))
        if need_extra == 0:
            ordered = sorted(core)
        elif len(extras) > need_extra:
            step = (len(extras) - 1) / float(max(1, need_extra - 1)) if need_extra > 1 else 1.0
            picked = {extras[round(k * step)] for k in range(need_extra)}
            ordered = sorted(core | picked)
    return [series[i] for i in ordered]


def _wind_from_uv(u10: float, v10: float) -> tuple[float, float, float, int]:
    """将 10m 经/纬向风分量 (m/s) 转为合风速 (m/s, kt)、气象来向风向 (度) 与蒲福风级。"""
    speed_ms = math.hypot(u10, v10)
    bft = next((lvl for lvl, upper in enumerate(_BEAUFORT_MS) if speed_ms < upper), 12)
    wind_dir = (math.degrees(math.atan2(-u10, -v10)) + 360.0) % 360.0
    return round(speed_ms, 2), round(speed_ms * MS_TO_KT, 2), round(wind_dir, 1), bft


def _safe_float(value: Any, digits: int = 2) -> float | None:
    if value is None:
        return None
    fval = float(value)
    return None if (math.isnan(fval) or math.isinf(fval)) else round(fval, digits)


def _iso_utc(t_np: np.datetime64) -> str:
    return str(np.datetime_as_string(t_np, unit="s")).replace("T", " ")


def _sample_indices(length: int, step_hours: int) -> list[int]:
    indices = list(range(0, length, step_hours))
    if len(indices) > MAX_WEATHER_POINTS:
        indices = indices[:: math.ceil(len(indices) / MAX_WEATHER_POINTS)]
    return indices


def _lat_slice(ds: xr.Dataset, min_lat: float, max_lat: float) -> slice:
    vals = ds["latitude"].values
    return slice(max_lat, min_lat) if len(vals) > 1 and vals[0] > vals[-1] else slice(min_lat, max_lat)


def _month_keys_between(start: datetime, end: datetime) -> set[tuple[int, int]]:
    keys: set[tuple[int, int]] = set()
    yr, mo = start.year, start.month
    while (yr, mo) <= (end.year, end.month):
        keys.add((yr, mo))
        yr, mo = (yr + 1, 1) if mo == 12 else (yr, mo + 1)
    return keys


class WeatherRepository:
    """面向本地台风 Parquet 与 ERA5 NetCDF 的只读海洋气象仓储（全链路 UTC）。"""

    def __init__(
        self,
        weather_dir: str | Path = DEFAULT_WEATHER_DATA_DIR,
        *,
        ais_data_dir: str | Path = DEFAULT_AIS_DATA_DIR,
    ) -> None:
        self._weather_dir = Path(weather_dir).expanduser()
        self._ais_data_dir = Path(ais_data_dir).expanduser()
        self._era5_coverage_cache: dict[str, Any] | None = None
        self._era5_hour_cache: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self._period_screen_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._cache_lock = threading.Lock()

    def get_era5_coverage(self) -> dict[str, Any] | None:
        """读取并缓存本地 ERA5 风浪 NetCDF 的真实经纬度边界与 UTC 时间覆盖范围。"""
        if self._era5_coverage_cache is not None:
            return dict(self._era5_coverage_cache)
        files = self._era5_files("oper") + self._era5_files("wave")
        if not files:
            return None
        min_lon = min_lat = float("inf")
        max_lon = max_lat = float("-inf")
        min_ts: str | None = None
        max_ts: str | None = None
        for fp in files:
            try:
                with _NETCDF_LOCK, xr.open_dataset(fp, engine="netcdf4") as ds:
                    if "longitude" in ds.coords and "latitude" in ds.coords:
                        min_lon = min(min_lon, float(ds.longitude.min()))
                        max_lon = max(max_lon, float(ds.longitude.max()))
                        min_lat = min(min_lat, float(ds.latitude.min()))
                        max_lat = max(max_lat, float(ds.latitude.max()))
                    t_coord = next((c for c in ds.coords if "time" in str(c).lower()), None)
                    if t_coord is not None and ds[t_coord].size > 0:
                        t0 = str(ds[t_coord].values[0])[:19].replace("T", " ")
                        t1 = str(ds[t_coord].values[-1])[:19].replace("T", " ")
                        if min_ts is None or t0 < min_ts:
                            min_ts = t0
                        if max_ts is None or t1 > max_ts:
                            max_ts = t1
            except Exception:  # noqa: BLE001
                continue
        if not (math.isfinite(min_lon) and math.isfinite(max_lon) and math.isfinite(min_lat) and math.isfinite(max_lat)):
            return None
        cov = {
            "bbox": [round(min_lon, 3), round(min_lat, 3), round(max_lon, 3), round(max_lat, 3)],
            "time_range": {"min_time": min_ts, "max_time": max_ts},
            "file_count": len(files),
        }
        self._era5_coverage_cache = cov
        return dict(cov)

    def _era5_files(self, kind: str, months: set[tuple[int, int]] | None = None) -> list[Path]:
        edir = self._weather_dir / "era5"
        if not edir.is_dir():
            return []
        matched: list[Path] = []
        for fp in sorted(edir.rglob("*.nc")):
            if not fp.is_file():
                continue
            m = _ERA5_FILE_RE.match(fp.name)
            if m and m.group(1).lower() == kind:
                if months is None or (int(m.group(2)), int(m.group(3))) in months:
                    matched.append(fp.resolve())
            elif months is None and kind in fp.stem.lower():
                matched.append(fp.resolve())
        return matched

    @contextmanager
    def _duckdb_conn(self, *, include_ais: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
        tfiles = find_parquet_files(self._weather_dir / "typhoon")
        if not tfiles:
            raise ValueError(f"台风数据目录 {self._weather_dir / 'typhoon'} 中未找到 Parquet 文件，请检查 WEATHER_DATA_DIR 配置")
        views: dict[str, list[Path]] = {"typhoon_tracks": tfiles}
        if include_ais:
            afiles = find_parquet_files(self._ais_data_dir)
            if not afiles:
                raise ValueError(f"AIS 数据目录 {self._ais_data_dir} 中未找到 Parquet 文件，无法执行台风船舶联动分析")
            views["ais_all"] = afiles
        with open_duckdb_views(
            views,
            timeout_seconds=STATEMENT_TIMEOUT_SEC,
            timeout_message=f"气象/台风查询超过 {int(STATEMENT_TIMEOUT_SEC)} 秒超时限制，请缩小时间或范围",
        ) as conn:
            yield conn

    def _resolve_storm(self, conn: duckdb.DuckDBPyConnection, storm: str, year: int | None = None) -> dict[str, Any]:
        key = (storm or "").strip()
        if not key:
            raise ValueError("storm 不能为空（请传入台风英文名如 DOKSURI 或 IBTrACS sid）")
        params: dict[str, Any] = {"key": key}
        conds = ["(upper(sid) = upper($key) OR upper(name) = upper($key))"]
        if year is not None:
            conds.append("year(obs_time) = $year")
            params["year"] = int(year)
        rows = exec_duckdb(
            conn,
            "SELECT sid, max(name) AS name, max(basin) AS basin, min(obs_time) AS start_time, "
            "max(obs_time) AS end_time, count(*) AS track_points, round(max(max_wind_kt), 1) AS peak_wind_kt, "
            "round(min(min_pres_hpa), 1) AS min_pres_hpa, min(lat) AS min_lat, max(lat) AS max_lat, "
            f"min(lon) AS min_lon, max(lon) AS max_lon FROM typhoon_tracks WHERE {' AND '.join(conds)} "
            "GROUP BY sid ORDER BY start_time DESC LIMIT 5",
            params,
        )
        if not rows:
            suffix = f"（{year}年）" if year is not None else ""
            raise ValueError(f"未找到匹配的台风：{storm}{suffix}，请先调用 list_typhoons 查看可用台风。")
        return rows[0]

    def list_typhoons(
        self,
        *,
        year: int | None = None,
        basin: str | None = None,
        name: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """按年份、海盆或英文名检索台风目录与强度概览（UTC）。"""
        if not 1 <= limit <= 200:
            raise ValueError("limit 必须在 1 到 200 之间")
        conds = ["1 = 1"]
        params: dict[str, Any] = {"limit": int(limit)}
        if year is not None:
            conds.append("year(obs_time) = $year")
            params["year"] = int(year)
        if basin:
            conds.append("upper(basin) = upper($basin)")
            params["basin"] = basin.strip()
        if name:
            conds.append("(name ILIKE $name_like ESCAPE '\\' OR sid ILIKE $name_like ESCAPE '\\')")
            params["name_like"] = f"%{escape_like(name.strip())}%"

        with self._duckdb_conn() as conn:
            typhoons = exec_duckdb(
                conn,
                "SELECT sid, max(name) AS name, max(basin) AS basin, min(obs_time) AS start_time, "
                "max(obs_time) AS end_time, count(*) AS track_points, round(max(max_wind_kt), 1) AS peak_wind_kt, "
                "round(min(min_pres_hpa), 1) AS min_pres_hpa, "
                "round(max(greatest(r34_ne, r34_se, r34_sw, r34_nw)), 1) AS max_r34_nm, "
                "round(min(lon), 3) AS min_lon, round(min(lat), 3) AS min_lat, "
                "round(max(lon), 3) AS max_lon, round(max(lat), 3) AS max_lat "
                f"FROM typhoon_tracks WHERE {' AND '.join(conds)} GROUP BY sid ORDER BY start_time DESC LIMIT $limit",
                params,
            )
            overview = exec_duckdb(
                conn,
                "SELECT count(DISTINCT sid) AS total_storms, min(obs_time) AS min_time, max(obs_time) AS max_time FROM typhoon_tracks",
            )[0]

        root = self._weather_dir.resolve()
        rel = lambda kind: [fp.relative_to(root).as_posix() if fp.is_relative_to(root) else fp.name for fp in self._era5_files(kind)]  # noqa: E731
        return {
            "engine": WEATHER_ENGINE,
            "timezone": "UTC",
            "typhoon_overview": overview,
            "returned_count": len(typhoons),
            "typhoons": typhoons,
            "era5_coverage": {"oper_files": rel("oper"), "wave_files": rel("wave")},
        }

    def get_typhoon_track(
        self,
        storm: str,
        *,
        year: int | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> dict[str, Any]:
        """获取指定台风的完整最佳路径与 34/50/64 节四象限风圈半径（UTC）。"""
        t_start = parse_utc_timestamp(start_time, "start_time")
        t_end = parse_utc_timestamp(end_time, "end_time")
        if t_start and t_end and t_start > t_end:
            raise ValueError("start_time 不能晚于 end_time")

        with self._duckdb_conn() as conn:
            info = self._resolve_storm(conn, storm, year)
            conds = ["sid = $sid"]
            params: dict[str, Any] = {"sid": info["sid"]}
            if t_start:
                conds.append("obs_time >= CAST($start_time AS TIMESTAMP)")
                params["start_time"] = t_start.isoformat(sep=" ")
            if t_end:
                conds.append("obs_time <= CAST($end_time AS TIMESTAMP)")
                params["end_time"] = t_end.isoformat(sep=" ")
            track = exec_duckdb(
                conn,
                "SELECT obs_time, round(lat, 3) AS lat, round(lon, 3) AS lon, "
                "round(max_wind_kt, 1) AS max_wind_kt, round(min_pres_hpa, 1) AS min_pres_hpa, "
                "round(storm_speed_kt, 1) AS storm_speed_kt, round(storm_dir_deg, 1) AS storm_dir_deg, "
                "r34_ne, r34_se, r34_sw, r34_nw, r50_ne, r50_se, r50_sw, r50_nw, r64_ne, r64_se, r64_sw, r64_nw "
                f"FROM typhoon_tracks WHERE {' AND '.join(conds)} ORDER BY obs_time",
                params,
            )

        return {
            "timezone": "UTC",
            "storm": {k: info[k] for k in _STORM_KEYS},
            "point_count": len(track),
            "track": track,
        }

    @staticmethod
    def _open_era5_slice(
        files: list[Path],
        start: datetime,
        end: datetime,
        min_lat: float,
        max_lat: float,
        min_lon: float,
        max_lon: float,
    ) -> xr.Dataset | None:
        parts: list[xr.Dataset] = []
        t0, t1 = np.datetime64(start), np.datetime64(end)
        for fp in files:
            with _NETCDF_LOCK, xr.open_dataset(fp, engine="netcdf4") as ds:
                sub = ds.sel(valid_time=slice(t0, t1))
                if sub.sizes.get("valid_time", 0) == 0:
                    continue
                sub = sub.sel(latitude=_lat_slice(sub, min_lat - 0.6, max_lat + 0.6), longitude=slice(min_lon - 0.6, max_lon + 0.6))
                if sub.sizes.get("latitude", 0) and sub.sizes.get("longitude", 0):
                    parts.append(sub.load())
        if not parts:
            return None
        return (xr.concat(parts, dim="valid_time") if len(parts) > 1 else parts[0]).sortby("valid_time")

    def query_marine_weather(
        self,
        lat: float,
        lon: float,
        start_time: str,
        *,
        end_time: str | None = None,
        max_lat: float | None = None,
        max_lon: float | None = None,
        step_hours: int = 1,
    ) -> dict[str, Any]:
        """查询 ERA5 单点逐时气象或矩形海域极值统计（风速风向/蒲福风级、气压、有效波高与涌浪，UTC）。"""
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("lat/lon 超出有效经纬度范围")
        if not 1 <= step_hours <= 24:
            raise ValueError("step_hours 必须在 1 到 24 小时之间")

        is_area = max_lat is not None or max_lon is not None
        if is_area:
            if max_lat is None or max_lon is None:
                raise ValueError("海域查询必须同时提供 max_lat 和 max_lon")
            if not (lat < max_lat <= 90 and lon < max_lon <= 180):
                raise ValueError("海域边界必须满足 lat < max_lat 且 lon < max_lon")

        t_start = parse_utc_timestamp(start_time, "start_time")
        if t_start is None:
            raise ValueError("start_time 不能为空")
        t_end = parse_utc_timestamp(end_time, "end_time") or t_start
        if t_start > t_end:
            raise ValueError("start_time 不能晚于 end_time")
        if (t_end - t_start) > timedelta(days=35):
            raise ValueError("单次气象查询时间跨度不得超过 35 天")

        months = _month_keys_between(t_start, t_end)
        oper_files, wave_files = self._era5_files("oper", months), self._era5_files("wave", months)
        if not oper_files and not wave_files:
            raise ValueError(f"未找到覆盖 {t_start.isoformat(sep=' ')} ~ {t_end.isoformat(sep=' ')} UTC 的 ERA5 气象文件")

        q_lat, q_lon = (max_lat, max_lon) if is_area and max_lat is not None and max_lon is not None else (lat, lon)
        oper_ds = self._open_era5_slice(oper_files, t_start, t_end, lat, q_lat, lon, q_lon)
        wave_ds = self._open_era5_slice(wave_files, t_start, t_end, lat, q_lat, lon, q_lon)
        if oper_ds is None and wave_ds is None:
            raise ValueError("所选时间或经纬度超出当前 ERA5 数据覆盖范围（通常为 0°~60°N, 100°~150°E）")

        if is_area:
            return self._summarize_area_weather(oper_ds, wave_ds, lat, q_lat, lon, q_lon, step_hours)
        return self._summarize_point_weather(oper_ds, wave_ds, lat, lon, step_hours)

    # ------------------------------------------------------------------
    # Round 2A (B01-B06): ERA5 整点网格缓存、风浪场切片与单点实时查询
    # ------------------------------------------------------------------

    def _load_era5_hour_grid(self, kind: str, target_dt: datetime) -> dict[str, Any] | None:
        """按整点 UTC 时间加载并 LRU 缓存 ERA5 2D 网格（北→南降序 lat，西→东升序 lon）。"""
        hour_dt = (target_dt + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
        hour_key = hour_dt.isoformat(sep=" ")
        cache_key = (kind, hour_key)
        with self._cache_lock:
            cached = self._era5_hour_cache.get(cache_key)
            if cached is not None:
                self._era5_hour_cache.move_to_end(cache_key)
                return cached

        files = self._era5_files(kind, {(hour_dt.year, hour_dt.month)})
        if not files:
            return None

        target_np = np.datetime64(hour_dt)
        loaded: dict[str, Any] | None = None
        for fp in files:
            with _NETCDF_LOCK, xr.open_dataset(fp, engine="netcdf4") as ds:
                t_coord = next((c for c in ds.coords if "time" in str(c).lower()), None)
                if t_coord is None or ds[t_coord].size == 0:
                    continue
                t_vals = ds[t_coord].values
                diffs = np.abs((t_vals - target_np) / np.timedelta64(1, "s"))
                best_idx = int(np.argmin(diffs))
                if float(diffs[best_idx]) > 3600.0:
                    continue
                matched_ts = str(t_vals[best_idx])[:19].replace("T", " ")
                sub = ds.isel({t_coord: best_idx})
                lats = np.asarray(sub["latitude"].values, dtype=np.float32)
                lons = np.asarray(sub["longitude"].values, dtype=np.float32)
                flip_lat = lats.size >= 2 and float(lats[0]) < float(lats[-1])
                flip_lon = lons.size >= 2 and float(lons[0]) > float(lons[-1])
                if flip_lat:
                    lats = lats[::-1].copy()
                if flip_lon:
                    lons = lons[::-1].copy()

                arrays: dict[str, np.ndarray] = {}
                want_vars = ("u10", "v10", "msl") if kind == "oper" else ("swh", "shts", "mdts")
                for var in want_vars:
                    if var not in sub.data_vars:
                        continue
                    arr = np.asarray(sub[var].values, dtype=np.float32)
                    if flip_lat:
                        arr = arr[::-1, :]
                    if flip_lon:
                        arr = arr[:, ::-1]
                    arrays[var] = arr.copy()
                loaded = {"matched_time": matched_ts, "lats": lats, "lons": lons, "arrays": arrays}
                break

        if loaded is None:
            return None

        with self._cache_lock:
            self._era5_hour_cache[cache_key] = loaded
            self._era5_hour_cache.move_to_end(cache_key)
            while len(self._era5_hour_cache) > _ERA5_HOUR_CACHE_SIZE:
                self._era5_hour_cache.popitem(last=False)
        return loaded

    def _load_era5_hours_batch(self, kind: str, hour_dts: list[datetime]) -> dict[str, dict[str, Any] | None]:
        """批量加载多整点 ERA5 网格：同月份 NetCDF 仅打开一次，大幅加速 48h/72h 轨迹气象匹配与多船对比。"""
        result: dict[str, dict[str, Any] | None] = {}
        missing_by_ym: dict[tuple[int, int], list[tuple[str, datetime]]] = {}

        with self._cache_lock:
            for dt in hour_dts:
                hour_dt = (dt + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
                hkey = hour_dt.isoformat(sep=" ")
                if hkey in result:
                    continue
                cached = self._era5_hour_cache.get((kind, hkey))
                if cached is not None:
                    self._era5_hour_cache.move_to_end((kind, hkey))
                    result[hkey] = cached
                else:
                    result[hkey] = None
                    missing_by_ym.setdefault((hour_dt.year, hour_dt.month), []).append((hkey, hour_dt))

        want_vars = ("u10", "v10", "msl") if kind == "oper" else ("swh", "shts", "mdts")
        newly_loaded: list[tuple[str, dict[str, Any]]] = []
        for ym, req_list in missing_by_ym.items():
            files = self._era5_files(kind, {ym})
            if not files:
                continue
            for fp in files:
                with _NETCDF_LOCK, xr.open_dataset(fp, engine="netcdf4") as ds:
                    t_coord = next((c for c in ds.coords if "time" in str(c).lower()), None)
                    if t_coord is None or ds[t_coord].size == 0:
                        continue
                    t_vals = ds[t_coord].values
                    lats = np.asarray(ds["latitude"].values, dtype=np.float32)
                    lons = np.asarray(ds["longitude"].values, dtype=np.float32)
                    flip_lat = lats.size >= 2 and float(lats[0]) < float(lats[-1])
                    flip_lon = lons.size >= 2 and float(lons[0]) > float(lons[-1])
                    if flip_lat:
                        lats = lats[::-1].copy()
                    if flip_lon:
                        lons = lons[::-1].copy()

                    idx_map: list[tuple[str, int, str]] = []
                    for hkey, hour_dt in req_list:
                        if result.get(hkey) is not None:
                            continue
                        diffs = np.abs((t_vals - np.datetime64(hour_dt)) / np.timedelta64(1, "s"))
                        best_idx = int(np.argmin(diffs))
                        if float(diffs[best_idx]) <= 3600.0:
                            idx_map.append((hkey, best_idx, str(t_vals[best_idx])[:19].replace("T", " ")))
                    if not idx_map:
                        continue

                    uniq_indices = sorted({item[1] for item in idx_map})
                    sub_all = ds.isel({t_coord: uniq_indices})
                    var_blocks: dict[str, np.ndarray] = {}
                    for var in want_vars:
                        if var not in sub_all.data_vars:
                            continue
                        arr = np.asarray(sub_all[var].values, dtype=np.float32)
                        if flip_lat:
                            arr = arr[:, ::-1, :]
                        if flip_lon:
                            arr = arr[:, :, ::-1]
                        var_blocks[var] = arr
                    pos_of_idx = {orig_i: pos for pos, orig_i in enumerate(uniq_indices)}

                    for hkey, orig_i, matched_ts in idx_map:
                        pos = pos_of_idx[orig_i]
                        pack = {
                            "matched_time": matched_ts,
                            "lats": lats,
                            "lons": lons,
                            "arrays": {v: blk[pos].copy() for v, blk in var_blocks.items()},
                        }
                        result[hkey] = pack
                        newly_loaded.append((hkey, pack))

        if newly_loaded:
            with self._cache_lock:
                for hkey, pack in newly_loaded:
                    self._era5_hour_cache[(kind, hkey)] = pack
                    self._era5_hour_cache.move_to_end((kind, hkey))
                while len(self._era5_hour_cache) > _ERA5_HOUR_CACHE_SIZE:
                    self._era5_hour_cache.popitem(last=False)
        return result

    def get_era5_field(
        self,
        field: str,
        at_time: str,
        *,
        min_lon: float | None = None,
        min_lat: float | None = None,
        max_lon: float | None = None,
        max_lat: float | None = None,
        max_dim: int = 84,
        arrow_target: int = 16,
    ) -> dict[str, Any]:
        """返回指定 UTC 时刻与视野的 ERA5 风场/有效波高/涌浪色斑格网及方向箭头矢量。"""
        field_clean = (field or "").strip().lower()
        if field_clean not in ("wind", "wave", "swell"):
            raise ValueError("field 必须是 wind、wave 或 swell")
        at_dt = parse_utc_timestamp(at_time, "at_time")
        if at_dt is None:
            raise ValueError("at_time 不能为空")
        max_dim = max(16, min(160, int(max_dim)))
        arrow_target = max(6, min(28, int(arrow_target)))

        kind = "oper" if field_clean == "wind" else "wave"
        grid_pack = self._load_era5_hour_grid(kind, at_dt)
        if grid_pack is None:
            cov = self.get_era5_coverage()
            return {
                "field": field_clean,
                "coverage_status": "outside_time_range",
                "requested_time": at_dt.isoformat(sep=" "),
                "matched_time": None,
                "era5_time_range": cov.get("time_range") if cov else None,
                "bbox": None,
                "rows": 0,
                "cols": 0,
                "values": [],
                "vectors": [],
                "stats": {"min": None, "max": None, "mean": None},
            }

        lats: np.ndarray = grid_pack["lats"]
        lons: np.ndarray = grid_pack["lons"]
        arrays: dict[str, np.ndarray] = grid_pack["arrays"]

        d_min_lon, d_max_lon = float(lons[0]), float(lons[-1])
        d_min_lat, d_max_lat = float(lats[-1]), float(lats[0])

        q_min_lon = max(d_min_lon, float(min_lon)) if min_lon is not None else d_min_lon
        q_max_lon = min(d_max_lon, float(max_lon)) if max_lon is not None else d_max_lon
        q_min_lat = max(d_min_lat, float(min_lat)) if min_lat is not None else d_min_lat
        q_max_lat = min(d_max_lat, float(max_lat)) if max_lat is not None else d_max_lat

        if q_min_lon >= q_max_lon or q_min_lat >= q_max_lat:
            return {
                "field": field_clean,
                "coverage_status": "outside_coverage",
                "requested_time": at_dt.isoformat(sep=" "),
                "matched_time": grid_pack["matched_time"],
                "bbox": None,
                "rows": 0,
                "cols": 0,
                "values": [],
                "vectors": [],
                "stats": {"min": None, "max": None, "mean": None},
            }

        lat_idx = np.where((lats >= q_min_lat - 0.5) & (lats <= q_max_lat + 0.5))[0]
        lon_idx = np.where((lons >= q_min_lon - 0.5) & (lons <= q_max_lon + 0.5))[0]
        if lat_idx.size < 2 or lon_idx.size < 2:
            return {
                "field": field_clean,
                "coverage_status": "outside_coverage",
                "requested_time": at_dt.isoformat(sep=" "),
                "matched_time": grid_pack["matched_time"],
                "bbox": None,
                "rows": 0,
                "cols": 0,
                "values": [],
                "vectors": [],
                "stats": {"min": None, "max": None, "mean": None},
            }

        r_step = max(1, math.ceil(lat_idx.size / max_dim))
        c_step = max(1, math.ceil(lon_idx.size / max_dim))
        r_sel = lat_idx[::r_step]
        if r_sel[-1] != lat_idx[-1]:
            r_sel = np.append(r_sel, lat_idx[-1])
        c_sel = lon_idx[::c_step]
        if c_sel[-1] != lon_idx[-1]:
            c_sel = np.append(c_sel, lon_idx[-1])

        sub_lats = lats[r_sel]
        sub_lons = lons[c_sel]
        out_bbox = [
            round(float(sub_lons[0]), 4),
            round(float(sub_lats[-1]), 4),
            round(float(sub_lons[-1]), 4),
            round(float(sub_lats[0]), 4),
        ]

        vectors: list[dict[str, Any]] = []
        vector_source: str | None = None
        if field_clean == "wind":
            u_sub = arrays["u10"][np.ix_(r_sel, c_sel)]
            v_sub = arrays["v10"][np.ix_(r_sel, c_sel)]
            mag_grid = np.hypot(u_sub, v_sub) * MS_TO_KT
            unit = "kt"
            vector_source = "wind_10m"
            ar = max(1, math.ceil(r_sel.size / arrow_target))
            ac = max(1, math.ceil(c_sel.size / arrow_target))
            for ri in range(0, r_sel.size, ar):
                for ci in range(0, c_sel.size, ac):
                    u_v = float(u_sub[ri, ci])
                    v_v = float(v_sub[ri, ci])
                    if not (math.isfinite(u_v) and math.isfinite(v_v)):
                        continue
                    spd_kt = math.hypot(u_v, v_v) * MS_TO_KT
                    flow_deg = (math.degrees(math.atan2(u_v, v_v)) + 360.0) % 360.0
                    from_deg = (flow_deg + 180.0) % 360.0
                    vectors.append({
                        "lon": round(float(sub_lons[ci]), 3),
                        "lat": round(float(sub_lats[ri]), 3),
                        "flow_deg": round(flow_deg, 1),
                        "from_deg": round(from_deg, 1),
                        "mag": round(spd_kt, 1),
                    })
        else:
            var_key = "swh" if field_clean == "wave" else "shts"
            mag_grid = arrays[var_key][np.ix_(r_sel, c_sel)]
            unit = "m"
            mdts_sub = arrays["mdts"][np.ix_(r_sel, c_sel)] if "mdts" in arrays else None
            if mdts_sub is not None:
                vector_source = "total_swell"
                ar = max(1, math.ceil(r_sel.size / arrow_target))
                ac = max(1, math.ceil(c_sel.size / arrow_target))
                for ri in range(0, r_sel.size, ar):
                    for ci in range(0, c_sel.size, ac):
                        mv = float(mag_grid[ri, ci])
                        dv = float(mdts_sub[ri, ci])
                        if not (math.isfinite(mv) and math.isfinite(dv)):
                            continue
                        flow_deg = (dv + 180.0) % 360.0
                        vectors.append({
                            "lon": round(float(sub_lons[ci]), 3),
                            "lat": round(float(sub_lats[ri]), 3),
                            "flow_deg": round(flow_deg, 1),
                            "from_deg": round(dv % 360.0, 1),
                            "mag": round(mv, 2),
                        })

        flat_vals: list[float | None] = []
        valid_vals: list[float] = []
        for val in mag_grid.ravel():
            fv = float(val)
            if math.isfinite(fv):
                rv = round(fv, 2)
                flat_vals.append(rv)
                valid_vals.append(rv)
            else:
                flat_vals.append(None)

        stats = {
            "min": round(min(valid_vals), 2) if valid_vals else None,
            "max": round(max(valid_vals), 2) if valid_vals else None,
            "mean": round(sum(valid_vals) / len(valid_vals), 2) if valid_vals else None,
        }

        return {
            "field": field_clean,
            "unit": unit,
            "vector_source": vector_source,
            "coverage_status": "covered",
            "requested_time": at_dt.isoformat(sep=" "),
            "matched_time": grid_pack["matched_time"],
            "bbox": out_bbox,
            "rows": int(r_sel.size),
            "cols": int(c_sel.size),
            "values": flat_vals,
            "vectors": vectors,
            "stats": stats,
        }

    def get_era5_point(self, lat: float, lon: float, at_time: str) -> dict[str, Any]:
        """单点毫秒级查询指定经纬度与 UTC 时刻的风速风向、气压、有效波高与涌浪。"""
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise ValueError("经纬度超出合法范围")
        at_dt = parse_utc_timestamp(at_time, "at_time")
        if at_dt is None:
            raise ValueError("at_time 不能为空")

        oper = self._load_era5_hour_grid("oper", at_dt)
        wave = self._load_era5_hour_grid("wave", at_dt)
        if oper is None and wave is None:
            cov = self.get_era5_coverage()
            return {
                "coverage_status": "outside_time_range",
                "lat": round(float(lat), 5),
                "lon": round(float(lon), 5),
                "requested_time": at_dt.isoformat(sep=" "),
                "matched_time": None,
                "era5_time_range": cov.get("time_range") if cov else None,
                "wind": None,
                "pressure_hpa": None,
                "wave": None,
                "swell": None,
            }

        ref = oper or wave
        assert ref is not None
        r_lats, r_lons = ref["lats"], ref["lons"]
        if lat < float(r_lats[-1]) - 0.5 or lat > float(r_lats[0]) + 0.5 or lon < float(r_lons[0]) - 0.5 or lon > float(r_lons[-1]) + 0.5:
            return {
                "coverage_status": "outside_coverage",
                "lat": round(float(lat), 5),
                "lon": round(float(lon), 5),
                "requested_time": at_dt.isoformat(sep=" "),
                "matched_time": ref["matched_time"],
                "wind": None,
                "pressure_hpa": None,
                "wave": None,
                "swell": None,
            }

        wind_info: dict[str, Any] | None = None
        pressure_hpa: float | None = None
        if oper is not None:
            o_lats, o_lons, o_arrs = oper["lats"], oper["lons"], oper["arrays"]
            u10 = _bilinear_sample(o_lats, o_lons, o_arrs["u10"], lat, lon) if "u10" in o_arrs else None
            v10 = _bilinear_sample(o_lats, o_lons, o_arrs["v10"], lat, lon) if "v10" in o_arrs else None
            if u10 is not None and v10 is not None:
                spd_ms, spd_kt, from_deg, bft = _wind_from_uv(u10, v10)
                to_deg = round((from_deg + 180.0) % 360.0, 1)
                wind_info = {
                    "speed_ms": spd_ms,
                    "speed_kt": spd_kt,
                    "direction_from_deg": from_deg,
                    "direction_to_deg": to_deg,
                    "compass_16": _compass_16(from_deg),
                    "beaufort": bft,
                }
            if "msl" in o_arrs:
                msl_pa = _bilinear_sample(o_lats, o_lons, o_arrs["msl"], lat, lon)
                if msl_pa is not None:
                    pressure_hpa = round(msl_pa / 100.0, 1)

        wave_info: dict[str, Any] | None = None
        swell_info: dict[str, Any] | None = None
        if wave is not None:
            w_lats, w_lons, w_arrs = wave["lats"], wave["lons"], wave["arrays"]
            swh = _bilinear_sample(w_lats, w_lons, w_arrs["swh"], lat, lon) if "swh" in w_arrs else None
            if swh is not None:
                wave_info = {"swh_m": round(swh, 2)}
            shts = _bilinear_sample(w_lats, w_lons, w_arrs["shts"], lat, lon) if "shts" in w_arrs else None
            mdts = _bilinear_angle_deg(w_lats, w_lons, w_arrs["mdts"], lat, lon) if "mdts" in w_arrs else None
            if shts is not None or mdts is not None:
                swell_info = {
                    "shts_m": round(shts, 2) if shts is not None else None,
                    "mdts_deg": mdts,
                    "flow_deg": round((mdts + 180.0) % 360.0, 1) if mdts is not None else None,
                    "compass_16": _compass_16(mdts) if mdts is not None else None,
                }

        note = "该位置位于陆地或近岸掩膜区，仅提供 10m 风场与气压" if (wind_info is not None and wave_info is None) else None
        return {
            "coverage_status": "covered",
            "lat": round(float(lat), 5),
            "lon": round(float(lon), 5),
            "requested_time": at_dt.isoformat(sep=" "),
            "matched_time": ref["matched_time"],
            "wind": wind_info,
            "pressure_hpa": pressure_hpa,
            "wave": wave_info,
            "swell": swell_info,
            "note": note,
        }

    @staticmethod
    def _summarize_point_weather(
        oper_ds: xr.Dataset | None,
        wave_ds: xr.Dataset | None,
        lat: float,
        lon: float,
        step_hours: int,
    ) -> dict[str, Any]:
        oper_pt = oper_ds.interp(latitude=lat, longitude=lon) if oper_ds is not None else None
        wave_pt = wave_ds.interp(latitude=lat, longitude=lon) if wave_ds is not None else None
        oper_map = {t: i for i, t in enumerate(oper_pt["valid_time"].values)} if oper_pt is not None else {}
        wave_map = {t: i for i, t in enumerate(wave_pt["valid_time"].values)} if wave_pt is not None else {}
        times = np.union1d(list(oper_map), list(wave_map)) if oper_map and wave_map else np.array(list(oper_map or wave_map))

        max_wind_kt = min_pres_hpa = max_swh_m = None
        if oper_pt is not None:
            if "u10" in oper_pt and "v10" in oper_pt:
                w_all = np.hypot(oper_pt["u10"].values, oper_pt["v10"].values) * MS_TO_KT
                if not np.all(np.isnan(w_all)):
                    max_wind_kt = _safe_float(np.nanmax(w_all), 2)
            if "msl" in oper_pt:
                msl_all = oper_pt["msl"].values
                if not np.all(np.isnan(msl_all)):
                    min_pres_hpa = _safe_float(np.nanmin(msl_all) / 100.0, 1)
        if wave_pt is not None and "swh" in wave_pt:
            swh_all = wave_pt["swh"].values
            if not np.all(np.isnan(swh_all)):
                max_swh_m = _safe_float(np.nanmax(swh_all), 2)

        series: list[dict[str, Any]] = []
        for idx in _sample_indices(len(times), step_hours):
            t_np = times[idx]
            row: dict[str, Any] = {"time_utc": _iso_utc(t_np)}
            if oper_pt is not None and t_np in oper_map:
                oi = oper_map[t_np]
                u = _safe_float(oper_pt["u10"].values[oi], 3) if "u10" in oper_pt else None
                v = _safe_float(oper_pt["v10"].values[oi], 3) if "v10" in oper_pt else None
                msl = _safe_float(oper_pt["msl"].values[oi], 1) if "msl" in oper_pt else None
                if u is not None and v is not None:
                    w_ms, w_kt, w_dir, bft = _wind_from_uv(u, v)
                    row.update(wind_speed_ms=w_ms, wind_speed_kt=w_kt, wind_dir_deg=w_dir, beaufort=bft)
                if msl is not None:
                    row["msl_hpa"] = round(msl / 100.0, 1)
            if wave_pt is not None and t_np in wave_map:
                wi = wave_map[t_np]
                swh = _safe_float(wave_pt["swh"].values[wi], 2) if "swh" in wave_pt else None
                shts = _safe_float(wave_pt["shts"].values[wi], 2) if "shts" in wave_pt else None
                mdts = _safe_float(wave_pt["mdts"].values[wi], 1) if "mdts" in wave_pt else None
                row.update(swh_m=swh, swell_height_m=shts, swell_dir_deg=mdts)
            series.append(row)

        return {
            "mode": "point",
            "timezone": "UTC",
            "location": {"lat": lat, "lon": lon},
            "summary": {
                "steps": len(series),
                "max_wind_kt": max_wind_kt,
                "min_msl_hpa": min_pres_hpa,
                "max_swh_m": max_swh_m,
            },
            "series": series,
        }

    @staticmethod
    def _summarize_area_weather(
        oper_ds: xr.Dataset | None,
        wave_ds: xr.Dataset | None,
        min_lat: float,
        max_lat: float,
        min_lon: float,
        max_lon: float,
        step_hours: int,
    ) -> dict[str, Any]:
        def _crop(ds: xr.Dataset | None) -> xr.Dataset | None:
            if ds is None:
                return None
            cropped = ds.sel(latitude=_lat_slice(ds, min_lat, max_lat), longitude=slice(min_lon, max_lon))
            return cropped if cropped.sizes.get("latitude", 0) and cropped.sizes.get("longitude", 0) else ds

        oper_c, wave_c = _crop(oper_ds), _crop(wave_ds)
        summary: dict[str, Any] = {}
        timeline: list[dict[str, Any]] = []

        if oper_c is not None and "u10" in oper_c and "v10" in oper_c:
            w_kt = np.hypot(oper_c["u10"].values, oper_c["v10"].values) * MS_TO_KT
            summary["max_wind_kt"] = _safe_float(np.nanmax(w_kt), 2)
            summary["mean_wind_kt"] = _safe_float(np.nanmean(w_kt), 2)
            if "msl" in oper_c:
                summary["min_msl_hpa"] = _safe_float(np.nanmin(oper_c["msl"].values) / 100.0, 1)
            times = oper_c["valid_time"].values
            for idx in _sample_indices(len(times), step_hours):
                entry: dict[str, Any] = {
                    "time_utc": _iso_utc(times[idx]),
                    "max_wind_kt": _safe_float(np.nanmax(w_kt[idx]), 2),
                    "mean_wind_kt": _safe_float(np.nanmean(w_kt[idx]), 2),
                }
                if "msl" in oper_c:
                    entry["min_msl_hpa"] = _safe_float(np.nanmin(oper_c["msl"].values[idx]) / 100.0, 1)
                timeline.append(entry)

        if wave_c is not None and "swh" in wave_c:
            swh_arr = wave_c["swh"].values
            if not np.all(np.isnan(swh_arr)):
                summary["max_swh_m"] = _safe_float(np.nanmax(swh_arr), 2)
                summary["mean_swh_m"] = _safe_float(np.nanmean(swh_arr), 2)
            wave_times = {_iso_utc(t): i for i, t in enumerate(wave_c["valid_time"].values)}
            if timeline:
                for entry in timeline:
                    wi = wave_times.get(entry["time_utc"])
                    if wi is not None and not np.all(np.isnan(swh_arr[wi])):
                        entry["max_swh_m"] = _safe_float(np.nanmax(swh_arr[wi]), 2)
                        entry["mean_swh_m"] = _safe_float(np.nanmean(swh_arr[wi]), 2)
            else:
                items = list(wave_times.items())
                for idx in _sample_indices(len(items), step_hours):
                    t_str, wi = items[idx]
                    if not np.all(np.isnan(swh_arr[wi])):
                        timeline.append({
                            "time_utc": t_str,
                            "max_swh_m": _safe_float(np.nanmax(swh_arr[wi]), 2),
                            "mean_swh_m": _safe_float(np.nanmean(swh_arr[wi]), 2),
                        })

        return {
            "mode": "area",
            "timezone": "UTC",
            "bbox": [min_lon, min_lat, max_lon, max_lat],
            "summary": summary,
            "timeline": timeline,
        }

    def query_typhoon_impact(
        self,
        storm: str,
        *,
        year: int | None = None,
        max_distance_nm: float = 200.0,
        start_time: str | None = None,
        end_time: str | None = None,
        ship_type: str | None = None,
        in_port: int | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """动态将台风路径与纯 AIS 轨迹按 UTC 时间对齐（ASOF JOIN），计算受影响船舶。"""
        if not 1 <= max_distance_nm <= 500:
            raise ValueError("max_distance_nm 必须在 1 到 500 海里之间")
        if not 1 <= limit <= 200:
            raise ValueError("limit 必须在 1 到 200 之间")
        if in_port is not None and in_port not in (0, 1):
            raise ValueError("in_port 必须是 0（在航/开阔海）或 1（在港）")
        t_start = parse_utc_timestamp(start_time, "start_time")
        t_end = parse_utc_timestamp(end_time, "end_time")
        if t_start and t_end and t_start > t_end:
            raise ValueError("start_time 不能晚于 end_time")

        with self._duckdb_conn(include_ais=True) as conn:
            info = self._resolve_storm(conn, storm, year)
            storm_t0, storm_t1 = datetime.fromisoformat(str(info["start_time"])), datetime.fromisoformat(str(info["end_time"]))
            win_start = max(storm_t0, t_start) if t_start else storm_t0
            win_end = min(storm_t1, t_end) if t_end else storm_t1
            storm_meta = {k: info[k] for k in _STORM_KEYS}
            if win_start > win_end:
                return {
                    "timezone": "UTC",
                    "storm": storm_meta,
                    "max_distance_nm": max_distance_nm,
                    "impact_summary": [],
                    "returned_vessels": 0,
                    "closest_vessels": [],
                }

            pad_deg = max_distance_nm / 60.0 + 2.0
            min_lat, max_lat = max(-90.0, float(info["min_lat"]) - pad_deg), min(90.0, float(info["max_lat"]) + pad_deg)
            lon_pad = pad_deg / max(math.cos(math.radians(min(89.0, max(abs(min_lat), abs(max_lat))))), 0.1)
            ais_conds = [
                "updatetime BETWEEN CAST($win_start AS TIMESTAMP) AND CAST($win_end AS TIMESTAMP)",
                "lat BETWEEN $min_lat AND $max_lat",
                "lon BETWEEN $min_lon AND $max_lon",
            ]
            params: dict[str, Any] = {
                "sid": info["sid"],
                "win_start": win_start.isoformat(sep=" "),
                "win_end": win_end.isoformat(sep=" "),
                "min_lat": min_lat,
                "max_lat": max_lat,
                "min_lon": float(info["min_lon"]) - lon_pad,
                "max_lon": float(info["max_lon"]) + lon_pad,
                "max_dist": float(max_distance_nm),
            }
            if ship_type:
                ais_conds.append("lower(ship_class) = lower($ship_type)")
                params["ship_type"] = ship_type.strip()
            if in_port is not None:
                ais_conds.append("port_event <> 'Open_Sea'" if in_port == 1 else "port_event = 'Open_Sea'")

            conn.execute(
                f"""CREATE TEMP TABLE _impacted AS
                WITH storm_pts AS (
                    SELECT obs_time, lat AS t_lat, lon AS t_lon, max_wind_kt AS t_wind_kt
                    FROM typhoon_tracks WHERE sid = $sid ORDER BY obs_time
                ),
                ais_sub AS (
                    SELECT mmsi, updatetime, lon, lat, speed, ship_class, matched_port, destination, port_event
                    FROM ais_all WHERE {' AND '.join(ais_conds)}
                ),
                joined AS (
                    SELECT a.*, s.obs_time AS storm_obs_time, s.t_wind_kt,
                        3440.065 * 2.0 * asin(sqrt(least(1.0,
                            pow(sin(radians(a.lat - s.t_lat) / 2.0), 2)
                            + cos(radians(a.lat)) * cos(radians(s.t_lat))
                            * pow(sin(radians(a.lon - s.t_lon) / 2.0), 2)
                        ))) AS dist_nm
                    FROM ais_sub a ASOF JOIN storm_pts s ON a.updatetime >= s.obs_time
                    WHERE epoch(a.updatetime) - epoch(s.obs_time) <= 21600
                )
                SELECT * FROM joined WHERE dist_nm <= $max_dist""",
                params,
            )
            stats = exec_duckdb(
                conn,
                "SELECT ship_class AS ship_type, CASE WHEN port_event <> 'Open_Sea' THEN 1 ELSE 0 END AS is_in_port, "
                "count(DISTINCT mmsi) AS vessel_count, round(min(dist_nm), 2) AS min_distance_nm, "
                "round(avg(speed), 2) AS avg_speed FROM _impacted GROUP BY 1, 2 ORDER BY vessel_count DESC",
            )
            vessels = exec_duckdb(
                conn,
                "SELECT mmsi, max(ship_class) AS ship_class, min(updatetime) AS first_seen, max(updatetime) AS last_seen, "
                "round(avg(speed), 2) AS avg_speed, round(min(dist_nm), 2) AS closest_distance_nm, "
                "round(arg_min(lat, dist_nm), 5) AS lat, round(arg_min(lon, dist_nm), 5) AS lon, "
                "max(CASE WHEN matched_port <> 'Open_Sea' THEN matched_port END) AS matched_port, "
                "max(destination) AS destination, max(CASE WHEN port_event <> 'Open_Sea' THEN 1 ELSE 0 END) AS was_in_port "
                "FROM _impacted GROUP BY mmsi ORDER BY closest_distance_nm ASC LIMIT $limit",
                {"limit": int(limit)},
            )

        return {
            "timezone": "UTC",
            "storm": storm_meta,
            "max_distance_nm": max_distance_nm,
            "impact_summary": stats,
            "returned_vessels": len(vessels),
            "closest_vessels": vessels,
        }

    # =========================================================================
    # Round 2B (B13-B26): 真实时空覆盖校验、台风分模式/风圈筛查、单船沿途气象与多船暴露对比
    # =========================================================================

    @staticmethod
    def check_storm_ais_overlap(
        storm_meta: dict[str, Any],
        ais_meta: dict[str, Any] | None,
        *,
        spatial_pad_deg: float = 5.0,
    ) -> dict[str, Any]:
        """基于真实 UTC 时间交集与空间包络交集判断台风是否与本地 AIS 数据集存在可联动范围。"""
        if not ais_meta:
            return {"ais_linked": False, "time_overlap": False, "spatial_overlap": False, "overlap_window": None}
        tr = ais_meta.get("time_range") or {}
        a_min_s, a_max_s = tr.get("min_time"), tr.get("max_time")
        s_min_s, s_max_s = storm_meta.get("start_time"), storm_meta.get("end_time")
        a_bbox = ais_meta.get("bbox")
        if not (a_min_s and a_max_s and s_min_s and s_max_s):
            return {"ais_linked": False, "time_overlap": False, "spatial_overlap": False, "overlap_window": None}

        try:
            a0 = datetime.fromisoformat(str(a_min_s).replace("Z", "")).replace(tzinfo=None)
            a1 = datetime.fromisoformat(str(a_max_s).replace("Z", "")).replace(tzinfo=None)
            s0 = datetime.fromisoformat(str(s_min_s).replace("Z", "")).replace(tzinfo=None)
            s1 = datetime.fromisoformat(str(s_max_s).replace("Z", "")).replace(tzinfo=None)
        except ValueError:
            return {"ais_linked": False, "time_overlap": False, "spatial_overlap": False, "overlap_window": None}

        ov0 = max(a0, s0)
        ov1 = min(a1, s1)
        time_overlap = ov0 <= ov1

        spatial_overlap = True
        s_min_lon = storm_meta.get("min_lon")
        s_max_lon = storm_meta.get("max_lon")
        s_min_lat = storm_meta.get("min_lat")
        s_max_lat = storm_meta.get("max_lat")
        if a_bbox and len(a_bbox) == 4 and None not in (s_min_lon, s_max_lon, s_min_lat, s_max_lat):
            al0, ab0, al1, ab1 = (float(x) for x in a_bbox)
            spatial_overlap = not (
                float(s_max_lon) + spatial_pad_deg < al0
                or float(s_min_lon) - spatial_pad_deg > al1
                or float(s_max_lat) + spatial_pad_deg < ab0
                or float(s_min_lat) - spatial_pad_deg > ab1
            )

        linked = bool(time_overlap and spatial_overlap)
        return {
            "ais_linked": linked,
            "time_overlap": time_overlap,
            "spatial_overlap": spatial_overlap,
            "overlap_window": {"start": ov0.isoformat(sep=" "), "end": ov1.isoformat(sep=" ")} if linked else None,
        }

    def screen_typhoon_vessels_moment(
        self,
        storm: str,
        at_time: str,
        *,
        filter_mode: str = "r34",
        max_distance_nm: float = 200.0,
        max_age_min: int = 15,
        ship_types: list[str] | None = None,
        statuses: list[str] | None = None,
        min_speed: float | None = None,
        max_speed: float | None = None,
        page: int = 1,
        page_size: int = 20,
        ais_repo: Any | None = None,
    ) -> dict[str, Any]:
        """B20/B22/B23: 当前观测帧（指定 UTC 时刻）台风范围与 R34/R50/R64 四象限风圈选船（单报文同口径 + 全量计数 + 分页）。"""
        mode_clean = (filter_mode or "r34").strip().lower()
        if mode_clean not in ("r34", "r50", "r64", "radius"):
            raise ValueError("filter_mode 必须是 r34、r50、r64 或 radius")
        if not 10.0 <= max_distance_nm <= 600.0:
            raise ValueError("max_distance_nm 必须在 10 到 600 海里之间")
        if not 1 <= max_age_min <= 240:
            raise ValueError("max_age_min 必须在 1 到 240 分钟之间")
        if not 1 <= page_size <= 200:
            raise ValueError("page_size 必须在 1 到 200 之间")
        page = max(1, int(page))

        at_dt = parse_utc_timestamp(at_time, "at_time")
        if at_dt is None:
            raise ValueError("at_time 不能为空")
        at_key = at_dt.isoformat(sep=" ")

        track_pack = self.get_typhoon_track(storm)
        storm_meta = track_pack["storm"]
        track_pts = track_pack["track"]
        storm_frame = _match_typhoon_frame(track_pts, at_dt)

        empty_counts = {"inside_r64": 0, "inside_r50": 0, "inside_r34": 0, "within_radius": 0, "insufficient_radii": 0}
        if storm_frame is None:
            return {
                "timezone": "UTC",
                "mode": "moment",
                "status": "outside_lifecycle",
                "message": f"当前时刻 {at_key} UTC 超出台风 {storm_meta['name']} 的生命周期（{storm_meta['start_time']} ~ {storm_meta['end_time']} UTC）",
                "storm": storm_meta,
                "at_time": at_key,
                "storm_frame": None,
                "filter_mode": mode_clean,
                "max_distance_nm": max_distance_nm,
                "ring_counts": empty_counts,
                "total_matched": 0,
                "returned_count": 0,
                "page": 1,
                "page_size": page_size,
                "total_pages": 1,
                "vessels": [],
                "map_vessels": [],
            }

        # 检查 AIS 真实数据存在性与时间覆盖
        from .ais_repo import AISRepository  # 避免模块顶层循环依赖

        repo_ais = ais_repo if ais_repo is not None else AISRepository(self._ais_data_dir)
        afiles = find_parquet_files(self._ais_data_dir)
        if not afiles and ais_repo is None:
            return {
                "timezone": "UTC",
                "mode": "moment",
                "status": "outside_coverage",
                "message": "本地未配置 AIS 数据文件，无法执行台风当前帧选船",
                "storm": storm_meta,
                "at_time": at_key,
                "storm_frame": storm_frame,
                "filter_mode": mode_clean,
                "max_distance_nm": max_distance_nm,
                "ring_counts": empty_counts,
                "total_matched": 0,
                "returned_count": 0,
                "page": 1,
                "page_size": page_size,
                "total_pages": 1,
                "vessels": [],
                "map_vessels": [],
            }

        ais_meta = repo_ais.get_coverage_meta()
        tr = ais_meta.get("time_range") or {}
        a_min_dt = parse_utc_timestamp(tr.get("min_time"), "min_time") if tr.get("min_time") else None
        a_max_dt = parse_utc_timestamp(tr.get("max_time"), "max_time") if tr.get("max_time") else None
        if a_min_dt is None or a_max_dt is None or at_dt < a_min_dt or at_dt > a_max_dt:
            return {
                "timezone": "UTC",
                "mode": "moment",
                "status": "outside_coverage",
                "message": f"当前时刻 {at_key} UTC 超出本地 AIS 覆盖时段（{tr.get('min_time')} ~ {tr.get('max_time')} UTC）",
                "ais_time_range": tr,
                "storm": storm_meta,
                "at_time": at_key,
                "storm_frame": storm_frame,
                "filter_mode": mode_clean,
                "max_distance_nm": max_distance_nm,
                "ring_counts": empty_counts,
                "total_matched": 0,
                "returned_count": 0,
                "page": 1,
                "page_size": page_size,
                "total_pages": 1,
                "vessels": [],
                "map_vessels": [],
            }

        rows = repo_ais.load_moment_vessels(at_dt, max_age_min=max_age_min)
        type_set = {t.strip().lower() for t in (ship_types or []) if t and t.strip()}
        status_set = {s.strip() for s in (statuses or []) if s and s.strip()}

        t_lat = float(storm_frame["lat"])
        t_lon = float(storm_frame["lon"])
        ring_counts = dict(empty_counts)
        matched: list[dict[str, Any]] = []

        for r in rows:
            if type_set and str(r.get("ship_class") or "").strip().lower() not in type_set:
                continue
            if status_set and str(r.get("status") or "").strip() not in status_set:
                continue
            spd = r.get("speed")
            if min_speed is not None:
                if spd is None or float(spd) < float(min_speed):
                    continue
            if max_speed is not None:
                if spd is None or float(spd) > float(max_speed):
                    continue

            v_lat = float(r["lat"])
            v_lon = float(r["lon"])
            dist_nm = _haversine_nm(t_lat, t_lon, v_lat, v_lon)
            brg = _bearing_deg(t_lat, t_lon, v_lat, v_lon)
            ev = _eval_wind_ring(dist_nm, brg, storm_frame)

            if ev["in_r64"]:
                ring_counts["inside_r64"] += 1
            if ev["in_r50"]:
                ring_counts["inside_r50"] += 1
            if ev["in_r34"]:
                ring_counts["inside_r34"] += 1
            if dist_nm <= max_distance_nm:
                ring_counts["within_radius"] += 1
            if ev["ring_status"] == "insufficient_radii" and dist_nm <= max(max_distance_nm, 300.0):
                ring_counts["insufficient_radii"] += 1

            hit = (
                ev["in_r34"]
                if mode_clean == "r34"
                else ev["in_r50"]
                if mode_clean == "r50"
                else ev["in_r64"]
                if mode_clean == "r64"
                else dist_nm <= max_distance_nm
            )
            if not hit:
                continue

            matched.append(
                {
                    "mmsi": str(r["mmsi"]),
                    "ship_class": r.get("ship_class"),
                    "lat": v_lat,
                    "lon": v_lon,
                    "speed": spd,
                    "course": r.get("course"),
                    "status": r.get("status"),
                    "draught": r.get("draught"),
                    "destination": r.get("destination"),
                    "report_time": r.get("report_time"),
                    "age_sec": r.get("age_sec"),
                    "storm_obs_time": storm_frame["obs_time"],
                    "storm_lat": t_lat,
                    "storm_lon": t_lon,
                    "distance_nm": round(dist_nm, 2),
                    "bearing_deg": round(brg, 1),
                    "quadrant": ev["quadrant"],
                    "r34_nm": ev["r34_nm"],
                    "r50_nm": ev["r50_nm"],
                    "r64_nm": ev["r64_nm"],
                    "r34_ratio": ev["r34_ratio"],
                    "ring_status": ev["ring_status"],
                }
            )

        matched.sort(key=lambda item: (item["distance_nm"], item["mmsi"]))
        total_matched = len(matched)
        total_pages = max(1, math.ceil(total_matched / page_size))
        eff_page = min(page, total_pages)
        start_i = (eff_page - 1) * page_size
        paged = matched[start_i : start_i + page_size]

        map_vessels = [
            {
                "mmsi": v["mmsi"],
                "lat": v["lat"],
                "lon": v["lon"],
                "distance_nm": v["distance_nm"],
                "ring_status": v["ring_status"],
                "r34_ratio": v["r34_ratio"],
                "report_time": v["report_time"],
                "storm_obs_time": v["storm_obs_time"],
                "storm_lat": v["storm_lat"],
                "storm_lon": v["storm_lon"],
            }
            for v in matched[:500]
        ]

        return {
            "timezone": "UTC",
            "mode": "moment",
            "status": "ok" if total_matched > 0 else "zero_hits",
            "message": None if total_matched > 0 else "当前观测帧无符合条件的受影响船舶",
            "storm": storm_meta,
            "at_time": at_key,
            "storm_frame": storm_frame,
            "filter_mode": mode_clean,
            "max_distance_nm": max_distance_nm,
            "ring_counts": ring_counts,
            "total_matched": total_matched,
            "returned_count": len(paged),
            "page": eff_page,
            "page_size": page_size,
            "total_pages": total_pages,
            "vessels": paged,
            "map_vessels": map_vessels,
        }

    def screen_typhoon_vessels_period(
        self,
        storm: str,
        *,
        filter_mode: str = "r34",
        max_distance_nm: float = 200.0,
        start_time: str | None = None,
        end_time: str | None = None,
        ship_types: list[str] | None = None,
        statuses: list[str] | None = None,
        min_speed: float | None = None,
        max_speed: float | None = None,
        gap_minutes: int = 30,
        page: int = 1,
        page_size: int = 20,
        ais_repo: Any | None = None,
    ) -> dict[str, Any]:
        """B21/B22/B23/B24: 时段内曾进入风圈/范围的去重船舶筛查（严格限制在观测起止内、分风圈无重叠暴露与未知时长、全量计数与分页）。"""
        mode_clean = (filter_mode or "r34").strip().lower()
        if mode_clean not in ("r34", "r50", "r64", "radius"):
            raise ValueError("filter_mode 必须是 r34、r50、r64 或 radius")
        if not 10.0 <= max_distance_nm <= 600.0:
            raise ValueError("max_distance_nm 必须在 10 到 600 海里之间")
        if not 5 <= gap_minutes <= 360:
            raise ValueError("gap_minutes 必须在 5 到 360 分钟之间")
        if not 1 <= page_size <= 200:
            raise ValueError("page_size 必须在 1 到 200 之间")
        page = max(1, int(page))

        t_start = parse_utc_timestamp(start_time, "start_time")
        t_end = parse_utc_timestamp(end_time, "end_time")
        if t_start and t_end and t_start > t_end:
            raise ValueError("start_time 不能晚于 end_time")

        track_pack = self.get_typhoon_track(storm)
        storm_meta = track_pack["storm"]
        s_t0 = datetime.fromisoformat(str(storm_meta["start_time"]))
        s_t1 = datetime.fromisoformat(str(storm_meta["end_time"]))
        # 严格限制在台风真实观测起止 [s_t0, s_t1] 之内，默认不向边界外推算
        win_start = max(s_t0, t_start) if t_start else s_t0
        win_end = min(s_t1, t_end) if t_end else s_t1

        empty_counts = {"inside_r64": 0, "inside_r50": 0, "inside_r34": 0, "within_radius": 0, "insufficient_radii": 0}
        if win_start > win_end:
            return {
                "timezone": "UTC",
                "mode": "period",
                "status": "outside_lifecycle",
                "message": "所选时间窗与台风生命周期无交集",
                "storm": storm_meta,
                "time_window": {"start_time": start_time, "end_time": end_time},
                "filter_mode": mode_clean,
                "max_distance_nm": max_distance_nm,
                "gap_minutes": gap_minutes,
                "ring_counts": empty_counts,
                "total_matched": 0,
                "returned_count": 0,
                "page": 1,
                "page_size": page_size,
                "total_pages": 1,
                "vessels": [],
                "map_vessels": [],
            }

        # 检查 AIS 真实数据存在性与时空覆盖交集
        ais_files = find_parquet_files(self._ais_data_dir)
        if not ais_files:
            return {
                "timezone": "UTC",
                "mode": "period",
                "status": "outside_coverage",
                "message": "本地未配置 AIS 数据文件，无法执行台风期间筛查",
                "storm": storm_meta,
                "time_window": {"start_time": win_start.isoformat(sep=" "), "end_time": win_end.isoformat(sep=" ")},
                "filter_mode": mode_clean,
                "max_distance_nm": max_distance_nm,
                "gap_minutes": gap_minutes,
                "ring_counts": empty_counts,
                "total_matched": 0,
                "returned_count": 0,
                "page": 1,
                "page_size": page_size,
                "total_pages": 1,
                "vessels": [],
                "map_vessels": [],
            }

        if ais_repo is not None:
            ais_meta = ais_repo.get_coverage_meta()
            ov = self.check_storm_ais_overlap(storm_meta, ais_meta)
            if not ov["ais_linked"]:
                return {
                    "timezone": "UTC",
                    "mode": "period",
                    "status": "outside_coverage",
                    "message": f"台风 {storm_meta['name']} 与本地 AIS 数据无时空覆盖交集",
                    "storm": storm_meta,
                    "time_window": {"start_time": win_start.isoformat(sep=" "), "end_time": win_end.isoformat(sep=" ")},
                    "filter_mode": mode_clean,
                    "max_distance_nm": max_distance_nm,
                    "gap_minutes": gap_minutes,
                    "ring_counts": empty_counts,
                    "total_matched": 0,
                    "returned_count": 0,
                    "page": 1,
                    "page_size": page_size,
                    "total_pages": 1,
                    "vessels": [],
                    "map_vessels": [],
                }

        norm_types = tuple(sorted({t.strip().lower() for t in (ship_types or []) if t and t.strip()}))
        norm_statuses = tuple(sorted({s.strip() for s in (statuses or []) if s and s.strip()}))
        cache_key = (
            storm_meta["sid"],
            mode_clean,
            round(float(max_distance_nm), 1),
            win_start.isoformat(sep=" "),
            win_end.isoformat(sep=" "),
            norm_types,
            norm_statuses,
            min_speed,
            max_speed,
            int(gap_minutes),
        )
        with self._cache_lock:
            cached_pack = self._period_screen_cache.get(cache_key)
            if cached_pack is not None:
                self._period_screen_cache.move_to_end(cache_key)

        if cached_pack is None:
            max_r34_track = max(
                (
                    max(
                        float(p.get("r34_ne") or 0),
                        float(p.get("r34_se") or 0),
                        float(p.get("r34_sw") or 0),
                        float(p.get("r34_nw") or 0),
                    )
                    for p in track_pack["track"]
                ),
                default=0.0,
            )
            env_nm = max(float(max_distance_nm), max_r34_track, 260.0)
            pad_deg = env_nm / 60.0 + 2.5
            s_min_lat = float(storm_meta.get("min_lat") if storm_meta.get("min_lat") is not None else -90.0)
            s_max_lat = float(storm_meta.get("max_lat") if storm_meta.get("max_lat") is not None else 90.0)
            s_min_lon = float(storm_meta.get("min_lon") if storm_meta.get("min_lon") is not None else -180.0)
            s_max_lon = float(storm_meta.get("max_lon") if storm_meta.get("max_lon") is not None else 180.0)
            min_lat = max(-90.0, s_min_lat - pad_deg)
            max_lat = min(90.0, s_max_lat + pad_deg)
            lon_pad = pad_deg / max(math.cos(math.radians(min(85.0, max(abs(min_lat), abs(max_lat))))), 0.15)
            min_lon = max(-180.0, s_min_lon - lon_pad)
            max_lon = min(180.0, s_max_lon + lon_pad)

            ais_conds = [
                "updatetime BETWEEN CAST($win_start AS TIMESTAMP) AND CAST($win_end AS TIMESTAMP)",
                "lon IS NOT NULL AND lat IS NOT NULL",
                "lat BETWEEN $min_lat AND $max_lat",
                "lon BETWEEN $min_lon AND $max_lon",
            ]
            params: dict[str, Any] = {
                "sid": storm_meta["sid"],
                "win_start": win_start.isoformat(sep=" "),
                "win_end": win_end.isoformat(sep=" "),
                "min_lat": min_lat,
                "max_lat": max_lat,
                "min_lon": min_lon,
                "max_lon": max_lon,
                "max_dist": float(max_distance_nm),
                "gap_sec": float(gap_minutes * 60),
            }
            if norm_types:
                ais_conds.append("list_contains($ship_types, lower(ship_class))")
                params["ship_types"] = list(norm_types)

            extra_row_conds: list[str] = ["1 = 1"]
            if norm_statuses:
                extra_row_conds.append("list_contains($statuses, status)")
                params["statuses"] = list(norm_statuses)
            if min_speed is not None:
                extra_row_conds.append("(speed IS NOT NULL AND speed >= $min_speed)")
                params["min_speed"] = float(min_speed)
            if max_speed is not None:
                extra_row_conds.append("(speed IS NOT NULL AND speed <= $max_speed)")
                params["max_speed"] = float(max_speed)
            row_filter_sql = " AND ".join(extra_row_conds)

            with self._duckdb_conn(include_ais=True) as conn:
                rows_all = exec_duckdb(
                    conn,
                    f"""
                    WITH storm_pts AS (
                        SELECT obs_time, lat AS t_lat, lon AS t_lon, max_wind_kt AS t_wind_kt,
                            r34_ne, r34_se, r34_sw, r34_nw,
                            r50_ne, r50_se, r50_sw, r50_nw,
                            r64_ne, r64_se, r64_sw, r64_nw
                        FROM typhoon_tracks
                        WHERE sid = $sid
                        ORDER BY obs_time
                    ),
                    ais_sub AS (
                        SELECT mmsi, updatetime,
                            CAST(lon AS DOUBLE) AS lon,
                            CAST(lat AS DOUBLE) AS lat,
                            CAST(speed AS DOUBLE) AS speed,
                            CAST(course AS DOUBLE) AS course,
                            status,
                            ship_class,
                            destination
                        FROM ais_all
                        WHERE {' AND '.join(ais_conds)}
                    ),
                    aligned AS (
                        SELECT
                            a.mmsi, a.updatetime, a.lon, a.lat, a.speed, a.course, a.status, a.ship_class, a.destination,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.obs_time ELSE sn.obs_time
                            END AS storm_obs_time,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.t_lat ELSE sn.t_lat
                            END AS t_lat,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.t_lon ELSE sn.t_lon
                            END AS t_lon,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.r34_ne ELSE sn.r34_ne
                            END AS r34_ne,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.r34_se ELSE sn.r34_se
                            END AS r34_se,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.r34_sw ELSE sn.r34_sw
                            END AS r34_sw,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.r34_nw ELSE sn.r34_nw
                            END AS r34_nw,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.r50_ne ELSE sn.r50_ne
                            END AS r50_ne,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.r50_se ELSE sn.r50_se
                            END AS r50_se,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.r50_sw ELSE sn.r50_sw
                            END AS r50_sw,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.r50_nw ELSE sn.r50_nw
                            END AS r50_nw,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.r64_ne ELSE sn.r64_ne
                            END AS r64_ne,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.r64_se ELSE sn.r64_se
                            END AS r64_se,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.r64_sw ELSE sn.r64_sw
                            END AS r64_sw,
                            CASE
                                WHEN sp.obs_time IS NOT NULL AND (
                                    sn.obs_time IS NULL
                                    OR abs(epoch(a.updatetime) - epoch(sp.obs_time)) <= abs(epoch(sn.obs_time) - epoch(a.updatetime))
                                ) THEN sp.r64_nw ELSE sn.r64_nw
                            END AS r64_nw
                        FROM ais_sub a
                        ASOF LEFT JOIN storm_pts sp ON a.updatetime >= sp.obs_time
                        ASOF LEFT JOIN storm_pts sn ON a.updatetime <= sn.obs_time
                    ),
                    geom AS (
                        SELECT *,
                            3440.065 * 2.0 * asin(sqrt(least(1.0,
                                pow(sin(radians(lat - t_lat) / 2.0), 2)
                                + cos(radians(lat)) * cos(radians(t_lat))
                                * pow(sin(radians(lon - t_lon) / 2.0), 2)
                            ))) AS dist_nm,
                            fmod(
                                degrees(atan2(
                                    sin(radians(lon - t_lon)) * cos(radians(lat)),
                                    cos(radians(t_lat)) * sin(radians(lat))
                                    - sin(radians(t_lat)) * cos(radians(lat)) * cos(radians(lon - t_lon))
                                )) + 360.0,
                                360.0
                            ) AS bearing_deg
                        FROM aligned
                        WHERE storm_obs_time IS NOT NULL
                          AND abs(epoch(updatetime) - epoch(storm_obs_time)) <= 21600
                    ),
                    evaled AS (
                        SELECT *,
                            CASE
                                WHEN bearing_deg < 90.0 THEN 'NE'
                                WHEN bearing_deg < 180.0 THEN 'SE'
                                WHEN bearing_deg < 270.0 THEN 'SW'
                                ELSE 'NW'
                            END AS quadrant,
                            CASE
                                WHEN bearing_deg < 90.0 THEN CASE WHEN r34_ne > 0 THEN r34_ne END
                                WHEN bearing_deg < 180.0 THEN CASE WHEN r34_se > 0 THEN r34_se END
                                WHEN bearing_deg < 270.0 THEN CASE WHEN r34_sw > 0 THEN r34_sw END
                                ELSE CASE WHEN r34_nw > 0 THEN r34_nw END
                            END AS r34_q,
                            CASE
                                WHEN bearing_deg < 90.0 THEN CASE WHEN r50_ne > 0 THEN r50_ne END
                                WHEN bearing_deg < 180.0 THEN CASE WHEN r50_se > 0 THEN r50_se END
                                WHEN bearing_deg < 270.0 THEN CASE WHEN r50_sw > 0 THEN r50_sw END
                                ELSE CASE WHEN r50_nw > 0 THEN r50_nw END
                            END AS r50_q,
                            CASE
                                WHEN bearing_deg < 90.0 THEN CASE WHEN r64_ne > 0 THEN r64_ne END
                                WHEN bearing_deg < 180.0 THEN CASE WHEN r64_se > 0 THEN r64_se END
                                WHEN bearing_deg < 270.0 THEN CASE WHEN r64_sw > 0 THEN r64_sw END
                                ELSE CASE WHEN r64_nw > 0 THEN r64_nw END
                            END AS r64_q,
                            ({row_filter_sql}) AS passes_filter
                        FROM geom
                    ),
                    flags AS (
                        SELECT *,
                            CASE WHEN r34_q IS NOT NULL THEN dist_nm / r34_q END AS r34_ratio,
                            (r34_q IS NOT NULL AND dist_nm <= r34_q) AS in_r34,
                            (r50_q IS NOT NULL AND dist_nm <= r50_q) AS in_r50,
                            (r64_q IS NOT NULL AND dist_nm <= r64_q) AS in_r64,
                            (r34_q IS NOT NULL) AS r34_known,
                            (r50_q IS NOT NULL) AS r50_known,
                            (r64_q IS NOT NULL) AS r64_known,
                            CASE
                                WHEN r64_q IS NOT NULL AND dist_nm <= r64_q THEN 'inside_r64'
                                WHEN r50_q IS NOT NULL AND dist_nm <= r50_q THEN 'inside_r50'
                                WHEN r34_q IS NOT NULL AND dist_nm <= r34_q THEN 'inside_r34'
                                WHEN r34_q IS NOT NULL THEN 'outside'
                                ELSE 'insufficient_radii'
                            END AS ring_status
                        FROM evaled
                    ),
                    stepped AS (
                        SELECT *,
                            epoch(updatetime) - epoch(lag(updatetime) OVER (PARTITION BY mmsi ORDER BY updatetime ASC)) AS dt_sec,
                            lag(in_r34) OVER (PARTITION BY mmsi ORDER BY updatetime ASC) AS prev_in_r34,
                            lag(in_r50) OVER (PARTITION BY mmsi ORDER BY updatetime ASC) AS prev_in_r50,
                            lag(in_r64) OVER (PARTITION BY mmsi ORDER BY updatetime ASC) AS prev_in_r64,
                            lag(r34_known) OVER (PARTITION BY mmsi ORDER BY updatetime ASC) AS prev_r34_known,
                            lag(r50_known) OVER (PARTITION BY mmsi ORDER BY updatetime ASC) AS prev_r50_known,
                            lag(r64_known) OVER (PARTITION BY mmsi ORDER BY updatetime ASC) AS prev_r64_known
                        FROM flags
                    ),
                    per_ship AS (
                        SELECT
                            mmsi,
                            count(*) AS point_count,
                            min(updatetime) AS first_seen,
                            max(updatetime) AS last_seen,
                            round(avg(speed), 2) AS avg_speed,
                            bool_or(passes_filter AND in_r34) AS ever_in_r34,
                            bool_or(passes_filter AND in_r50) AS ever_in_r50,
                            bool_or(passes_filter AND in_r64) AS ever_in_r64,
                            bool_or(passes_filter AND dist_nm <= $max_dist) AS ever_within_radius,
                            bool_or(passes_filter AND NOT r34_known AND dist_nm <= greatest($max_dist, 300.0)) AS ever_insufficient_radii,
                            round(sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec THEN dt_sec ELSE 0 END) / 3600.0, 2) AS observed_hours,
                            round(sum(CASE WHEN dt_sec > $gap_sec THEN dt_sec ELSE 0 END) / 3600.0, 2) AS unknown_gap_hours,
                            round(sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND r34_known AND prev_r34_known THEN dt_sec ELSE 0 END) / 3600.0, 2) AS r34_known_hours,
                            round(sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND (NOT r34_known OR NOT prev_r34_known) THEN dt_sec ELSE 0 END) / 3600.0, 2) AS r34_unknown_hours,
                            round(sum(CASE
                                WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND r34_known AND prev_r34_known AND in_r34 AND prev_in_r34 THEN dt_sec
                                WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND r34_known AND prev_r34_known AND (in_r34 OR prev_in_r34) THEN 0.5 * dt_sec
                                ELSE 0 END) / 3600.0, 2) AS r34_exposure_hours,
                            round(sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND r50_known AND prev_r50_known THEN dt_sec ELSE 0 END) / 3600.0, 2) AS r50_known_hours,
                            round(sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND (NOT r50_known OR NOT prev_r50_known) THEN dt_sec ELSE 0 END) / 3600.0, 2) AS r50_unknown_hours,
                            round(sum(CASE
                                WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND r50_known AND prev_r50_known AND in_r50 AND prev_in_r50 THEN dt_sec
                                WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND r50_known AND prev_r50_known AND (in_r50 OR prev_in_r50) THEN 0.5 * dt_sec
                                ELSE 0 END) / 3600.0, 2) AS r50_exposure_hours,
                            round(sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND r64_known AND prev_r64_known THEN dt_sec ELSE 0 END) / 3600.0, 2) AS r64_known_hours,
                            round(sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND (NOT r64_known OR NOT prev_r64_known) THEN dt_sec ELSE 0 END) / 3600.0, 2) AS r64_unknown_hours,
                            round(sum(CASE
                                WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND r64_known AND prev_r64_known AND in_r64 AND prev_in_r64 THEN dt_sec
                                WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND r64_known AND prev_r64_known AND (in_r64 OR prev_in_r64) THEN 0.5 * dt_sec
                                ELSE 0 END) / 3600.0, 2) AS r64_exposure_hours,
                            round(sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND (NOT r34_known OR NOT prev_r34_known) THEN dt_sec ELSE 0 END) / 3600.0, 2) AS insufficient_radii_hours
                        FROM stepped
                        GROUP BY mmsi
                    ),
                    closest_row AS (
                        SELECT
                            mmsi, ship_class, destination,
                            round(dist_nm, 2) AS closest_distance_nm,
                            updatetime AS closest_ais_time,
                            round(lat, 5) AS closest_lat,
                            round(lon, 5) AS closest_lon,
                            round(speed, 2) AS closest_speed,
                            round(course, 1) AS closest_course,
                            status AS closest_status,
                            storm_obs_time AS closest_storm_obs_time,
                            round(t_lat, 3) AS closest_storm_lat,
                            round(t_lon, 3) AS closest_storm_lon,
                            round(bearing_deg, 1) AS closest_bearing_deg,
                            quadrant AS closest_quadrant,
                            round(r34_q, 1) AS closest_r34_nm,
                            round(r34_ratio, 3) AS closest_r34_ratio,
                            ring_status AS closest_ring_status
                        FROM flags
                        WHERE passes_filter
                        QUALIFY row_number() OVER (PARTITION BY mmsi ORDER BY dist_nm ASC, updatetime ASC) = 1
                    ),
                    min_ratio_row AS (
                        SELECT
                            mmsi,
                            round(r34_ratio, 3) AS min_r34_ratio,
                            updatetime AS min_r34_ratio_time,
                            round(dist_nm, 2) AS min_r34_ratio_dist_nm,
                            round(lat, 5) AS min_r34_ratio_lat,
                            round(lon, 5) AS min_r34_ratio_lon,
                            storm_obs_time AS min_r34_ratio_storm_obs_time,
                            round(t_lat, 3) AS min_r34_ratio_storm_lat,
                            round(t_lon, 3) AS min_r34_ratio_storm_lon,
                            quadrant AS min_r34_ratio_quadrant
                        FROM flags
                        WHERE passes_filter AND r34_ratio IS NOT NULL
                        QUALIFY row_number() OVER (PARTITION BY mmsi ORDER BY r34_ratio ASC, updatetime ASC) = 1
                    )
                    SELECT
                        p.*,
                        c.ship_class, c.destination,
                        c.closest_distance_nm, c.closest_ais_time, c.closest_lat, c.closest_lon,
                        c.closest_speed, c.closest_course, c.closest_status,
                        c.closest_storm_obs_time, c.closest_storm_lat, c.closest_storm_lon,
                        c.closest_bearing_deg, c.closest_quadrant, c.closest_r34_nm,
                        c.closest_r34_ratio, c.closest_ring_status,
                        r.min_r34_ratio, r.min_r34_ratio_time, r.min_r34_ratio_dist_nm,
                        r.min_r34_ratio_lat, r.min_r34_ratio_lon,
                        r.min_r34_ratio_storm_obs_time, r.min_r34_ratio_storm_lat, r.min_r34_ratio_storm_lon,
                        r.min_r34_ratio_quadrant
                    FROM per_ship p
                    JOIN closest_row c ON p.mmsi = c.mmsi
                    LEFT JOIN min_ratio_row r ON p.mmsi = r.mmsi
                    """,
                    params,
                )

            ring_counts = dict(empty_counts)
            filtered_rows: list[dict[str, Any]] = []
            for row in rows_all:
                row["mmsi"] = str(row["mmsi"])
                if row.get("ever_in_r64"):
                    ring_counts["inside_r64"] += 1
                if row.get("ever_in_r50"):
                    ring_counts["inside_r50"] += 1
                if row.get("ever_in_r34"):
                    ring_counts["inside_r34"] += 1
                if row.get("ever_within_radius"):
                    ring_counts["within_radius"] += 1
                if row.get("ever_insufficient_radii"):
                    ring_counts["insufficient_radii"] += 1

                hit = (
                    bool(row.get("ever_in_r34"))
                    if mode_clean == "r34"
                    else bool(row.get("ever_in_r50"))
                    if mode_clean == "r50"
                    else bool(row.get("ever_in_r64"))
                    if mode_clean == "r64"
                    else bool(row.get("ever_within_radius"))
                )
                if not hit:
                    continue
                # 便于前端统一读取
                row["lat"] = row["closest_lat"]
                row["lon"] = row["closest_lon"]
                filtered_rows.append(row)

            if mode_clean in ("r34", "r50", "r64"):
                filtered_rows.sort(
                    key=lambda x: (
                        x["min_r34_ratio"] if x.get("min_r34_ratio") is not None else 9999.0,
                        x["closest_distance_nm"],
                        x["mmsi"],
                    )
                )
            else:
                filtered_rows.sort(key=lambda x: (x["closest_distance_nm"], x["mmsi"]))

            cached_pack = {"rows": filtered_rows, "ring_counts": ring_counts}
            with self._cache_lock:
                self._period_screen_cache[cache_key] = cached_pack
                self._period_screen_cache.move_to_end(cache_key)
                while len(self._period_screen_cache) > _PERIOD_SCREEN_CACHE_SIZE:
                    self._period_screen_cache.popitem(last=False)

        matched_all: list[dict[str, Any]] = cached_pack["rows"]
        ring_counts = cached_pack["ring_counts"]
        total_matched = len(matched_all)
        total_pages = max(1, math.ceil(total_matched / page_size))
        eff_page = min(page, total_pages)
        start_i = (eff_page - 1) * page_size
        paged = matched_all[start_i : start_i + page_size]

        map_vessels = [
            {
                "mmsi": v["mmsi"],
                "lat": v["closest_lat"],
                "lon": v["closest_lon"],
                "distance_nm": v["closest_distance_nm"],
                "ring_status": v["closest_ring_status"],
                "r34_ratio": v["min_r34_ratio"] if v.get("min_r34_ratio") is not None else v.get("closest_r34_ratio"),
                "report_time": v["closest_ais_time"],
                "storm_obs_time": v["closest_storm_obs_time"],
                "storm_lat": v["closest_storm_lat"],
                "storm_lon": v["closest_storm_lon"],
            }
            for v in matched_all[:500]
        ]

        return {
            "timezone": "UTC",
            "mode": "period",
            "status": "ok" if total_matched > 0 else "zero_hits",
            "message": None if total_matched > 0 else "所选时段内无曾进入该风圈/范围的船舶",
            "storm": storm_meta,
            "time_window": {"start_time": win_start.isoformat(sep=" "), "end_time": win_end.isoformat(sep=" ")},
            "filter_mode": mode_clean,
            "max_distance_nm": max_distance_nm,
            "gap_minutes": gap_minutes,
            "ring_counts": ring_counts,
            "total_matched": total_matched,
            "returned_count": len(paged),
            "page": eff_page,
            "page_size": page_size,
            "total_pages": total_pages,
            "vessels": paged,
            "map_vessels": map_vessels,
        }

    def analyze_vessel_along_track_weather(
        self,
        mmsi: str,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        storm: str | None = None,
        gap_minutes: int = 30,
        max_points: int = 240,
        wind_threshold_kt: float = 34.0,
        swh_threshold_m: float = 4.0,
        ais_repo: Any | None = None,
    ) -> dict[str, Any]:
        """B13-B19: 在完整原始有效 AIS 报文序列上精确计算沿途风浪、极值与分风圈无重叠暴露时长，最后才抽样绘图并强制保留关键极值点。"""
        if not 5 <= gap_minutes <= 360:
            raise ValueError("gap_minutes 必须在 5 到 360 分钟之间")
        max_points = max(20, min(500, int(max_points)))

        from .ais_repo import AISRepository

        repo_ais = ais_repo if ais_repo is not None else AISRepository(self._ais_data_dir)
        # 严格先取原始完整有序报文（downsample=False），避免抽样把连续航程误判为缺报或漏掉过中心极值点
        track = repo_ais.get_vessel_track_v2(
            int(mmsi),
            start_time=start_time,
            end_time=end_time,
            gap_minutes=gap_minutes,
            downsample=False,
        )
        pts = track.get("points") or []

        storm_meta: dict[str, Any] | None = None
        storm_track: list[dict[str, Any]] = []
        storm_ts_list: list[float] = []
        if storm and storm.strip():
            sp = self.get_typhoon_track(storm.strip())
            storm_meta = sp["storm"]
            for sp_pt in sp["track"]:
                obs_dt = parse_utc_timestamp(str(sp_pt.get("obs_time") or ""), "obs_time")
                if obs_dt is not None:
                    storm_track.append(sp_pt)
                    storm_ts_list.append(obs_dt.timestamp())

        # 解析全量原始点时间戳，并按整点 UTC 分组以向量化批量计算 ERA5
        raw_records: list[tuple[dict[str, Any], float, str]] = []
        hour_indices: dict[str, list[int]] = {}
        unique_hours: list[datetime] = []
        for pt in pts:
            ts_str = str(pt.get("updatetime") or "")
            pt_dt = parse_utc_timestamp(ts_str, "updatetime")
            if pt_dt is None:
                continue
            rounded_dt = (pt_dt + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
            hr_key = rounded_dt.isoformat(sep=" ")
            idx = len(raw_records)
            raw_records.append((pt, pt_dt.timestamp(), hr_key))
            if hr_key not in hour_indices:
                hour_indices[hr_key] = []
                unique_hours.append(rounded_dt)
            hour_indices[hr_key].append(idx)

        n_pts = len(raw_records)
        oper_by_hour = self._load_era5_hours_batch("oper", unique_hours) if unique_hours else {}
        wave_by_hour = self._load_era5_hours_batch("wave", unique_hours) if unique_hours else {}

        # 向量化批量计算全量原始轨迹点的 ERA5 气象要素（数千点仅需数毫秒）
        lat_all = np.array([float(r[0]["lat"]) for r in raw_records], dtype=np.float64) if n_pts else np.empty(0)
        lon_all = np.array([float(r[0]["lon"]) for r in raw_records], dtype=np.float64) if n_pts else np.empty(0)
        u10_all = np.full(n_pts, np.nan, dtype=np.float64)
        v10_all = np.full(n_pts, np.nan, dtype=np.float64)
        msl_all = np.full(n_pts, np.nan, dtype=np.float64)
        swh_all = np.full(n_pts, np.nan, dtype=np.float64)
        shts_all = np.full(n_pts, np.nan, dtype=np.float64)
        mdts_all = np.full(n_pts, np.nan, dtype=np.float64)
        era5_time_all: list[str | None] = [None] * n_pts
        w_qual_all: list[str] = ["outside_era5_time"] * n_pts

        for hr_key, idxs in hour_indices.items():
            oper = oper_by_hour.get(hr_key)
            wave = wave_by_hour.get(hr_key)
            if oper is None and wave is None:
                continue
            ref = oper or wave
            assert ref is not None
            m_ts = ref["matched_time"]
            idx_arr = np.array(idxs, dtype=np.int64)
            sub_lat = lat_all[idx_arr]
            sub_lon = lon_all[idx_arr]
            r_lats, r_lons = ref["lats"], ref["lons"]
            in_box = (
                (sub_lat >= float(r_lats[-1]) - 0.5)
                & (sub_lat <= float(r_lats[0]) + 0.5)
                & (sub_lon >= float(r_lons[0]) - 0.5)
                & (sub_lon <= float(r_lons[-1]) + 0.5)
            )
            for k, orig_i in enumerate(idxs):
                era5_time_all[orig_i] = m_ts
                w_qual_all[orig_i] = "missing" if bool(in_box[k]) else "outside_era5_bbox"

            if oper is not None:
                o_lats, o_lons, o_arrs = oper["lats"], oper["lons"], oper["arrays"]
                if "u10" in o_arrs:
                    u10_all[idx_arr] = _bilinear_sample_vec(o_lats, o_lons, o_arrs["u10"], sub_lat, sub_lon)
                if "v10" in o_arrs:
                    v10_all[idx_arr] = _bilinear_sample_vec(o_lats, o_lons, o_arrs["v10"], sub_lat, sub_lon)
                if "msl" in o_arrs:
                    msl_all[idx_arr] = _bilinear_sample_vec(o_lats, o_lons, o_arrs["msl"], sub_lat, sub_lon)
            if wave is not None:
                w_lats, w_lons, w_arrs = wave["lats"], wave["lons"], wave["arrays"]
                if "swh" in w_arrs:
                    swh_all[idx_arr] = _bilinear_sample_vec(w_lats, w_lons, w_arrs["swh"], sub_lat, sub_lon)
                if "shts" in w_arrs:
                    shts_all[idx_arr] = _bilinear_sample_vec(w_lats, w_lons, w_arrs["shts"], sub_lat, sub_lon)
                if "mdts" in w_arrs:
                    mdts_all[idx_arr] = _bilinear_angle_deg_vec(w_lats, w_lons, w_arrs["mdts"], sub_lat, sub_lon)

        # 严格在完整原始序列上逐点评估气象、台风距离与各风圈可用性（零重叠口径）
        gap_sec_limit = float(gap_minutes * 60)
        obs_sec = 0.0
        unknown_gap_sec = 0.0
        wind_known_sec = 0.0
        wind_unknown_sec = 0.0
        wind_exceed_sec = 0.0
        swh_known_sec = 0.0
        swh_unknown_sec = 0.0
        swh_exceed_sec = 0.0
        r34_known_sec = 0.0
        r34_unknown_sec = 0.0
        r34_sec = 0.0
        r50_known_sec = 0.0
        r50_unknown_sec = 0.0
        r50_sec = 0.0
        r64_known_sec = 0.0
        r64_unknown_sec = 0.0
        r64_sec = 0.0

        def _accum_ring(
            dt_s: float,
            known_a: bool,
            in_a: bool,
            known_b: bool,
            in_b: bool,
        ) -> tuple[float, float, float]:
            """优先判定两端点该档半径是否均可用；任一端未知则全部计入 unknown，绝不计入暴露。"""
            if not (known_a and known_b):
                return 0.0, dt_s, 0.0
            if in_a and in_b:
                return dt_s, 0.0, dt_s
            if in_a or in_b:
                return dt_s, 0.0, 0.5 * dt_s
            return dt_s, 0.0, 0.0

        full_series: list[dict[str, Any]] = []
        wind_sum = 0.0
        wind_cnt = 0
        swh_sum = 0.0
        swh_cnt = 0
        max_swell_m: float | None = None
        min_pressure_hpa: float | None = None

        max_wind_idx: int | None = None
        max_wind_val = -1.0
        max_swh_idx: int | None = None
        max_swh_val = -1.0
        min_dist_idx: int | None = None
        min_dist_val = float("inf")
        min_ratio_idx: int | None = None
        min_ratio_val = float("inf")

        storm_first_ts = storm_ts_list[0] if storm_ts_list else 0.0
        storm_last_ts = storm_ts_list[-1] if storm_ts_list else -1.0
        storm_max_delta_sec = 6.0 * 3600.0

        prev_ts: float | None = None
        prev_flags: tuple[bool, bool, bool, bool, bool, bool, bool, bool, bool, bool] | None = None

        for i, (pt, pt_ts, _hr_key) in enumerate(raw_records):
            ts_str = str(pt.get("updatetime") or "")
            lat = float(lat_all[i])
            lon = float(lon_all[i])

            u10 = float(u10_all[i])
            v10 = float(v10_all[i])
            msl = float(msl_all[i])
            swh_v = float(swh_all[i])
            shts_v = float(shts_all[i])
            mdts_v = float(mdts_all[i])

            wind_ms: float | None = None
            wind_kt: float | None = None
            wind_dir: float | None = None
            beaufort: int | None = None
            if math.isfinite(u10) and math.isfinite(v10):
                wind_ms, wind_kt, wind_dir, beaufort = _wind_from_uv(u10, v10)
            pressure_hpa = round(msl / 100.0, 1) if math.isfinite(msl) else None
            swh_m = round(swh_v, 2) if math.isfinite(swh_v) else None
            swell_h = round(shts_v, 2) if math.isfinite(shts_v) else None
            swell_dir = round(mdts_v, 1) if math.isfinite(mdts_v) else None

            w_quality = w_qual_all[i]
            if w_quality not in ("outside_era5_time", "outside_era5_bbox"):
                if wind_kt is not None and swh_m is not None:
                    w_quality = "ok"
                elif wind_kt is not None:
                    w_quality = "wind_only_land_mask"
                else:
                    w_quality = "missing"

            row: dict[str, Any] = {
                "time_utc": ts_str,
                "era5_time": era5_time_all[i],
                "lat": lat,
                "lon": lon,
                "speed": pt.get("speed"),
                "course": pt.get("course"),
                "segment_id": pt.get("segment_id", 0),
                "wind_speed_kt": wind_kt,
                "wind_speed_ms": wind_ms,
                "wind_dir_deg": wind_dir,
                "beaufort": beaufort,
                "pressure_hpa": pressure_hpa,
                "swh_m": swh_m,
                "swell_height_m": swell_h,
                "swell_dir_deg": swell_dir,
                "weather_quality": w_quality,
                "typhoon_dist_nm": None,
                "typhoon_obs_time": None,
                "typhoon_lat": None,
                "typhoon_lon": None,
                "typhoon_bearing_deg": None,
                "typhoon_quadrant": None,
                "typhoon_r34_nm": None,
                "r34_ratio": None,
                "ring_status": None,
            }

            r34_known = False
            in_r34 = False
            r50_known = False
            in_r50 = False
            r64_known = False
            in_r64 = False

            if storm_track:
                # 严格限定在 [storm_first_ts, storm_last_ts] 内（edge_pad_hours=0），二分定位最近观测帧（并列取更早）
                sf: dict[str, Any] | None = None
                if storm_first_ts <= pt_ts <= storm_last_ts:
                    pos = bisect.bisect_left(storm_ts_list, pt_ts)
                    best_k = -1
                    best_diff = float("inf")
                    for cand in (pos - 1, pos):
                        if 0 <= cand < len(storm_ts_list):
                            d = abs(storm_ts_list[cand] - pt_ts)
                            if d < best_diff - 1e-6:
                                best_diff = d
                                best_k = cand
                    if best_k >= 0 and best_diff <= storm_max_delta_sec:
                        sf = storm_track[best_k]

                if sf is None:
                    row["ring_status"] = "outside_lifecycle"
                else:
                    t_lat, t_lon = float(sf["lat"]), float(sf["lon"])
                    dist_nm = _haversine_nm(t_lat, t_lon, lat, lon)
                    brg = _bearing_deg(t_lat, t_lon, lat, lon)
                    ev = _eval_wind_ring(dist_nm, brg, sf)
                    dist_rounded = round(dist_nm, 2)
                    row.update(
                        typhoon_dist_nm=dist_rounded,
                        typhoon_obs_time=sf["obs_time"],
                        typhoon_lat=t_lat,
                        typhoon_lon=t_lon,
                        typhoon_bearing_deg=round(brg, 1),
                        typhoon_quadrant=ev["quadrant"],
                        typhoon_r34_nm=ev["r34_nm"],
                        r34_ratio=ev["r34_ratio"],
                        ring_status=ev["ring_status"],
                    )
                    r34_known = ev["r34_nm"] is not None
                    in_r34 = bool(ev["in_r34"])
                    r50_known = ev["r50_nm"] is not None
                    in_r50 = bool(ev["in_r50"])
                    r64_known = ev["r64_nm"] is not None
                    in_r64 = bool(ev["in_r64"])

                    if dist_nm < min_dist_val - 1e-9:
                        min_dist_val = dist_nm
                        min_dist_idx = i
                    if ev["r34_ratio"] is not None and ev["r34_ratio"] < min_ratio_val - 1e-9:
                        min_ratio_val = ev["r34_ratio"]
                        min_ratio_idx = i

            if wind_kt is not None:
                wind_sum += wind_kt
                wind_cnt += 1
                if wind_kt > max_wind_val:
                    max_wind_val = wind_kt
                    max_wind_idx = i
            if swh_m is not None:
                swh_sum += swh_m
                swh_cnt += 1
                if swh_m > max_swh_val:
                    max_swh_val = swh_m
                    max_swh_idx = i
            if swell_h is not None and (max_swell_m is None or swell_h > max_swell_m):
                max_swell_m = swell_h
            if pressure_hpa is not None and (min_pressure_hpa is None or pressure_hpa < min_pressure_hpa):
                min_pressure_hpa = pressure_hpa

            cur_flags = (
                wind_kt is not None,
                wind_kt is not None and wind_kt >= wind_threshold_kt,
                swh_m is not None,
                swh_m is not None and swh_m >= swh_threshold_m,
                r34_known,
                in_r34,
                r50_known,
                in_r50,
                r64_known,
                in_r64,
            )

            if prev_ts is not None and prev_flags is not None:
                dt_s = pt_ts - prev_ts
                if dt_s > 0.0:
                    if dt_s <= gap_sec_limit:
                        obs_sec += dt_s
                        wk, wu, we = _accum_ring(dt_s, prev_flags[0], prev_flags[1], cur_flags[0], cur_flags[1])
                        wind_known_sec += wk
                        wind_unknown_sec += wu
                        wind_exceed_sec += we

                        sk, su, se = _accum_ring(dt_s, prev_flags[2], prev_flags[3], cur_flags[2], cur_flags[3])
                        swh_known_sec += sk
                        swh_unknown_sec += su
                        swh_exceed_sec += se

                        k34, u34, e34 = _accum_ring(dt_s, prev_flags[4], prev_flags[5], cur_flags[4], cur_flags[5])
                        r34_known_sec += k34
                        r34_unknown_sec += u34
                        r34_sec += e34

                        k50, u50, e50 = _accum_ring(dt_s, prev_flags[6], prev_flags[7], cur_flags[6], cur_flags[7])
                        r50_known_sec += k50
                        r50_unknown_sec += u50
                        r50_sec += e50

                        k64, u64, e64 = _accum_ring(dt_s, prev_flags[8], prev_flags[9], cur_flags[8], cur_flags[9])
                        r64_known_sec += k64
                        r64_unknown_sec += u64
                        r64_sec += e64
                    else:
                        unknown_gap_sec += dt_s

            prev_ts = pt_ts
            prev_flags = cur_flags
            full_series.append(row)

        max_wind_row = full_series[max_wind_idx] if max_wind_idx is not None else None
        max_swh_row = full_series[max_swh_idx] if max_swh_idx is not None else None
        min_dist_row = full_series[min_dist_idx] if min_dist_idx is not None else None
        min_ratio_row = full_series[min_ratio_idx] if min_ratio_idx is not None else None

        exposure = {
            "point_count": n_pts,
            "observed_hours": round(obs_sec / 3600.0, 2),
            "unknown_gap_hours": round(unknown_gap_sec / 3600.0, 2),
            "gap_count": int(track.get("gap_count") or 0),
            "wind_threshold_kt": wind_threshold_kt,
            "swh_threshold_m": swh_threshold_m,
            "weather_valid_points": wind_cnt,
            "weather_missing_ratio": round(1.0 - (wind_cnt / n_pts), 3) if n_pts else 1.0,
            "wave_missing_ratio": round(1.0 - (swh_cnt / n_pts), 3) if n_pts else 1.0,
            "max_wind_kt": max_wind_row["wind_speed_kt"] if max_wind_row else None,
            "max_wind_time": max_wind_row["time_utc"] if max_wind_row else None,
            "mean_wind_kt": round(wind_sum / wind_cnt, 2) if wind_cnt else None,
            "wind_known_hours": round(wind_known_sec / 3600.0, 2),
            "wind_unknown_hours": round(wind_unknown_sec / 3600.0, 2),
            "wind_exceed_hours": round(wind_exceed_sec / 3600.0, 2),
            "max_swh_m": max_swh_row["swh_m"] if max_swh_row else None,
            "max_swh_time": max_swh_row["time_utc"] if max_swh_row else None,
            "mean_swh_m": round(swh_sum / swh_cnt, 2) if swh_cnt else None,
            "swh_known_hours": round(swh_known_sec / 3600.0, 2),
            "swh_unknown_hours": round(swh_unknown_sec / 3600.0, 2),
            "swh_exceed_hours": round(swh_exceed_sec / 3600.0, 2),
            "max_swell_m": max_swell_m,
            "min_pressure_hpa": min_pressure_hpa,
            "min_typhoon_dist_nm": min_dist_row["typhoon_dist_nm"] if min_dist_row else None,
            "min_typhoon_dist_time": min_dist_row["time_utc"] if min_dist_row else None,
            "min_typhoon_dist_lat": min_dist_row["lat"] if min_dist_row else None,
            "min_typhoon_dist_lon": min_dist_row["lon"] if min_dist_row else None,
            "min_typhoon_storm_obs_time": min_dist_row["typhoon_obs_time"] if min_dist_row else None,
            "min_typhoon_storm_lat": min_dist_row["typhoon_lat"] if min_dist_row else None,
            "min_typhoon_storm_lon": min_dist_row["typhoon_lon"] if min_dist_row else None,
            "min_r34_ratio": min_ratio_row["r34_ratio"] if min_ratio_row else None,
            "min_r34_ratio_time": min_ratio_row["time_utc"] if min_ratio_row else None,
            "min_r34_ratio_dist_nm": min_ratio_row["typhoon_dist_nm"] if min_ratio_row else None,
            "min_r34_ratio_lat": min_ratio_row["lat"] if min_ratio_row else None,
            "min_r34_ratio_lon": min_ratio_row["lon"] if min_ratio_row else None,
            "min_r34_ratio_storm_obs_time": min_ratio_row["typhoon_obs_time"] if min_ratio_row else None,
            "min_r34_ratio_storm_lat": min_ratio_row["typhoon_lat"] if min_ratio_row else None,
            "min_r34_ratio_storm_lon": min_ratio_row["typhoon_lon"] if min_ratio_row else None,
            "r34_known_hours": round(r34_known_sec / 3600.0, 2),
            "r34_unknown_hours": round(r34_unknown_sec / 3600.0, 2),
            "r34_exposure_hours": round(r34_sec / 3600.0, 2),
            "r50_known_hours": round(r50_known_sec / 3600.0, 2),
            "r50_unknown_hours": round(r50_unknown_sec / 3600.0, 2),
            "r50_exposure_hours": round(r50_sec / 3600.0, 2),
            "r64_known_hours": round(r64_known_sec / 3600.0, 2),
            "r64_unknown_hours": round(r64_unknown_sec / 3600.0, 2),
            "r64_exposure_hours": round(r64_sec / 3600.0, 2),
            "insufficient_radii_hours": round(r34_unknown_sec / 3600.0, 2),
        }

        # 最后抽样绘图序列，同时强制保留所有极值点与段首尾，保证图中能点选到真实极值帧
        mandatory = {
            idx
            for idx in (max_wind_idx, max_swh_idx, min_dist_idx, min_ratio_idx)
            if idx is not None
        }
        chart_series = _downsample_series_preserving_extrema(full_series, max_points, mandatory)

        raw_sum = track.get("summary")
        sum_dict = raw_sum[0] if isinstance(raw_sum, list) and raw_sum and isinstance(raw_sum[0], dict) else (raw_sum if isinstance(raw_sum, dict) else {})
        return {
            "timezone": "UTC",
            "mmsi": str(track["mmsi"]),
            "ship_class": sum_dict.get("ship_class"),
            "start_time": track.get("start_time"),
            "end_time": track.get("end_time"),
            "gap_minutes": gap_minutes,
            "raw_point_count": n_pts,
            "sampled_point_count": len(chart_series),
            "gaps": track.get("gaps") or [],
            "total_distance_nm": track.get("total_distance_nm"),
            "speed_stats": track.get("speed_stats"),
            "storm": storm_meta,
            "exposure": exposure,
            "series": chart_series,
        }

    def compare_vessels_exposure(
        self,
        mmsis: list[str],
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        storm: str | None = None,
        gap_minutes: int = 30,
        wind_threshold_kt: float = 34.0,
        swh_threshold_m: float = 4.0,
        ais_repo: Any | None = None,
    ) -> dict[str, Any]:
        """B25: 同一台风与同一时间窗下多船航行与风浪/风圈暴露对比。"""
        uniq: list[str] = []
        for raw in mmsis:
            s = str(raw).strip()
            if s and s not in uniq:
                uniq.append(s)
        if not uniq:
            raise ValueError("请至少提供 1 个 MMSI 进行对比")
        if len(uniq) > 10:
            uniq = uniq[:10]

        storm_meta: dict[str, Any] | None = None
        items: list[dict[str, Any]] = []
        for m in uniq:
            res = self.analyze_vessel_along_track_weather(
                m,
                start_time=start_time,
                end_time=end_time,
                storm=storm,
                gap_minutes=gap_minutes,
                max_points=60,
                wind_threshold_kt=wind_threshold_kt,
                swh_threshold_m=swh_threshold_m,
                ais_repo=ais_repo,
            )
            if storm_meta is None and res.get("storm") is not None:
                storm_meta = res["storm"]
            exp = res["exposure"]
            items.append(
                {
                    "mmsi": res["mmsi"],
                    "ship_class": res.get("ship_class"),
                    "total_distance_nm": res.get("total_distance_nm"),
                    "avg_speed_kn": (res.get("speed_stats") or {}).get("avg"),
                    "max_speed_kn": (res.get("speed_stats") or {}).get("max"),
                    **exp,
                }
            )

        items.sort(
            key=lambda x: (
                x["min_typhoon_dist_nm"] if x.get("min_typhoon_dist_nm") is not None else 99999.0,
                -(x["max_wind_kt"] if x.get("max_wind_kt") is not None else -1.0),
                x["mmsi"],
            )
        )
        return {
            "timezone": "UTC",
            "storm": storm_meta,
            "time_window": {"start_time": start_time, "end_time": end_time},
            "gap_minutes": gap_minutes,
            "wind_threshold_kt": wind_threshold_kt,
            "swh_threshold_m": swh_threshold_m,
            "vessels": items,
        }
