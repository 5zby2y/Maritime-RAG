"""海洋气象与台风只读仓储（UTC 口径：DuckDB 查台风 Parquet + xarray 查 ERA5 NetCDF + 台风×AIS 联动）。"""

from __future__ import annotations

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
_ERA5_HOUR_CACHE_SIZE = 24
_STORM_KEYS = ("sid", "name", "basin", "start_time", "end_time", "peak_wind_kt", "min_pres_hpa")
_NETCDF_LOCK = threading.Lock()  # libnetcdf/HDF5 默认非线程安全，读取 .nc 时统一串行保护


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
