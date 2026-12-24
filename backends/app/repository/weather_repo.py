"""海洋气象与台风只读仓储（UTC 口径：DuckDB 查台风 Parquet + xarray 查 ERA5 NetCDF + 台风×AIS 联动）。"""

from __future__ import annotations

import math
import re
import threading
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
_ERA5_FILE_RE = re.compile(r"^(oper|wave)_(\d{4})_(\d{2})\.nc$", re.IGNORECASE)
_STORM_KEYS = ("sid", "name", "basin", "start_time", "end_time", "peak_wind_kt", "min_pres_hpa")
_NETCDF_LOCK = threading.Lock()  # libnetcdf/HDF5 默认非线程安全，读取 .nc 时统一串行保护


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
            conds.append("name ILIKE $name_like ESCAPE '\\'")
            params["name_like"] = f"%{escape_like(name.strip())}%"

        with self._duckdb_conn() as conn:
            typhoons = exec_duckdb(
                conn,
                "SELECT sid, max(name) AS name, max(basin) AS basin, min(obs_time) AS start_time, "
                "max(obs_time) AS end_time, count(*) AS track_points, round(max(max_wind_kt), 1) AS peak_wind_kt, "
                "round(min(min_pres_hpa), 1) AS min_pres_hpa, "
                "round(max(greatest(r34_ne, r34_se, r34_sw, r34_nw)), 1) AS max_r34_nm "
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
