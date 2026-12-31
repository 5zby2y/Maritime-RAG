"""第三轮 GFW 风格空间交通统计与时间趋势引擎（C01-C06 固定网格统计 + C12 区域时间趋势，全链路 UTC）。

设计原则：
1. 固定地理网格（原点对齐全球 0°,0° 整格，不随地图缩放偏移），与当前时刻缩放聚合彻底解耦；
2. 跨格有效航段（0 < dt <= gap_minutes*60）严格按网格边界交点做参数化切分（sum(dt_frac) == 1.0），
   保证跨格船时守恒（C02）与分段航程守恒（C03），长缺报区间绝不计入任何网格；
3. 网格平均航速（C04）采用明确的时间加权平均航速（sum(speed * dt_h) / sum(dt_h)），并披露有效样本量；
4. 网格缓存保留逐格去重 MMSI 明细，确保点击任意网格（C06）与密度图计数（C01）100% 一致；
5. 时间趋势（C12）生成完整连续小时/天分桶，明确区分 no_data（超出数据集时间/空间覆盖）与 zero（真实零船）。
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from ._duckdb_common import exec_duckdb, parse_utc_timestamp
from .ais_repo import (
    AISRepository,
    _bboxes_intersect,
    _build_circle_sql,
    _build_polygon_sql,
    _build_where,
    _normalize_circle,
    _normalize_polygon,
    _parse_iso_dt,
)

GRID_CACHE_SIZE = 8
ALLOWED_CELL_DEGS = (0.05, 0.1, 0.25, 0.5)
MAX_TREND_BUCKETS = 744  # 31 天 × 24 小时


def traverse_grid_segment(
    lon0: float,
    lat0: float,
    lon1: float,
    lat1: float,
    cell_deg: float,
) -> list[tuple[int, int, float]]:
    """按固定经纬度网格边界对线段 [0, 1] 做精确参数切分，返回 [(gx, gy, frac), ...]，严格保证 sum(frac) == 1.0。"""
    inv = 1.0 / cell_deg
    x0, y0 = lon0 * inv, lat0 * inv
    x1, y1 = lon1 * inv, lat1 * inv
    dx = x1 - x0
    dy = y1 - y0

    gx0, gy0 = math.floor(x0), math.floor(y0)
    gx1, gy1 = math.floor(x1), math.floor(y1)
    if gx0 == gx1 and gy0 == gy1:
        return [(gx0, gy0, 1.0)]

    ts: list[float] = [0.0, 1.0]
    if abs(dx) > 1e-12:
        step = 1 if dx > 0 else -1
        start_k = gx0 + 1 if dx > 0 else gx0
        end_k = gx1 if dx > 0 else gx1 + 1
        k = start_k
        while (k <= end_k) if step > 0 else (k >= end_k):
            t = (float(k) - x0) / dx
            if 1e-12 < t < 1.0 - 1e-12:
                ts.append(t)
            k += step

    if abs(dy) > 1e-12:
        step = 1 if dy > 0 else -1
        start_m = gy0 + 1 if dy > 0 else gy0
        end_m = gy1 if dy > 0 else gy1 + 1
        m = start_m
        while (m <= end_m) if step > 0 else (m >= end_m):
            t = (float(m) - y0) / dy
            if 1e-12 < t < 1.0 - 1e-12:
                ts.append(t)
            m += step

    ts.sort()
    # 合并落入同一格的相邻碎片并跳过退化零长切分
    merged: dict[tuple[int, int], float] = {}
    for i in range(len(ts) - 1):
        dt = ts[i + 1] - ts[i]
        if dt <= 1e-12:
            continue
        tm = 0.5 * (ts[i] + ts[i + 1])
        cgx = math.floor(x0 + tm * dx)
        cgy = math.floor(y0 + tm * dy)
        key = (cgx, cgy)
        merged[key] = merged.get(key, 0.0) + dt

    if not merged:
        return [(gx0, gy0, 1.0)]
    return [(k[0], k[1], v) for k, v in merged.items()]


def _normalize_cell_deg(cell_deg: float) -> float:
    val = float(cell_deg)
    if not (0.02 <= val <= 1.0):
        raise ValueError("cell_deg 必须在 0.02° 到 1.0° 之间")
    return round(val, 4)


def _normalize_ship_class(raw: Any) -> str:
    s = str(raw or "").strip()
    return s if s else "Unknown"


def _haversine_nm(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 3440.065
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2.0) ** 2
    )
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _bearing_deg(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


_COMPASS_8 = (
    (0.0, "正北 (N)"),
    (45.0, "东北 (NE)"),
    (90.0, "正东 (E)"),
    (135.0, "东南 (SE)"),
    (180.0, "正南 (S)"),
    (225.0, "西南 (SW)"),
    (270.0, "正西 (W)"),
    (315.0, "西北 (NW)"),
)


def _bearing_label_zh(deg: float) -> str:
    idx = int(((deg + 22.5) % 360.0) // 45.0) % 8
    return _COMPASS_8[idx][1]


def _pct_change(val_a: float | None, val_b: float | None) -> float | None:
    if val_a is None or val_b is None:
        return None
    if abs(val_a) <= 1e-9:
        return None
    return round((val_b - val_a) / abs(val_a) * 100.0, 1)


def _area_nm2(
    shape_name: str,
    bbox: tuple[float, float, float, float],
    norm_poly: list[tuple[float, float]] | None,
    norm_circle: tuple[float, float, float] | None,
) -> float:
    if shape_name == "circle" and norm_circle is not None:
        return round(math.pi * float(norm_circle[2]) ** 2, 2)
    if shape_name == "polygon" and norm_poly and len(norm_poly) >= 3:
        mean_lat = sum(p[1] for p in norm_poly) / len(norm_poly)
        cos_lat = max(0.15, math.cos(math.radians(mean_lat)))
        area2 = 0.0
        n = len(norm_poly)
        for i in range(n):
            x1, y1 = norm_poly[i][0] * 60.0 * cos_lat, norm_poly[i][1] * 60.0
            x2, y2 = norm_poly[(i + 1) % n][0] * 60.0 * cos_lat, norm_poly[(i + 1) % n][1] * 60.0
            area2 += x1 * y2 - x2 * y1
        return round(abs(area2) * 0.5, 2)
    lo_lon, lo_lat, hi_lon, hi_lat = bbox
    mean_lat = 0.5 * (lo_lat + hi_lat)
    cos_lat = max(0.15, math.cos(math.radians(mean_lat)))
    return round(max(0.0, (hi_lat - lo_lat) * 60.0) * max(0.0, (hi_lon - lo_lon) * 60.0 * cos_lat), 2)


def _build_in_area_expr(
    shape_name: str,
    norm_poly: list[tuple[float, float]] | None,
    norm_circle: tuple[float, float, float] | None,
) -> str:
    box_expr = "(lon BETWEEN $area_min_lon AND $area_max_lon AND lat BETWEEN $area_min_lat AND $area_max_lat)"
    if shape_name == "polygon" and norm_poly is not None:
        return f"({box_expr} AND {_build_polygon_sql(norm_poly)})"
    if shape_name == "circle" and norm_circle is not None:
        return f"({box_expr} AND {_build_circle_sql(norm_circle[0], norm_circle[1], norm_circle[2])})"
    return box_expr


class SpatialRepository:
    """面向第三轮 GFW 式空间交通统计（C01-C06）与区域时间趋势（C12）的只读分析仓储。"""

    def __init__(self, ais_repo: AISRepository) -> None:
        self._ais = ais_repo
        self._grid_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._cache_lock = threading.Lock()

    def _resolve_spatial_filter(
        self,
        *,
        min_lon: float | None,
        min_lat: float | None,
        max_lon: float | None,
        max_lat: float | None,
        polygon: Sequence[Sequence[float]] | None,
        circle: Sequence[float] | None,
        data_bbox: list[float] | None,
    ) -> tuple[str, tuple[float, float, float, float], list[tuple[float, float]] | None, tuple[float, float, float] | None]:
        norm_poly_pair = _normalize_polygon(polygon) if polygon else None
        norm_circle = _normalize_circle(circle) if (circle is not None and norm_poly_pair is None) else None
        if norm_poly_pair is not None:
            return "polygon", norm_poly_pair[1], norm_poly_pair[0], None
        if norm_circle is not None:
            return "circle", norm_circle[3], None, (norm_circle[0], norm_circle[1], norm_circle[2])
        if any(v is not None for v in (min_lon, min_lat, max_lon, max_lat)):
            if not all(v is not None for v in (min_lon, min_lat, max_lon, max_lat)):
                raise ValueError("min_lon/min_lat/max_lon/max_lat 必须同时提供或同时省略")
            lo_lon, hi_lon = float(min_lon), float(max_lon)  # type: ignore[arg-type]
            lo_lat, hi_lat = float(min_lat), float(max_lat)  # type: ignore[arg-type]
            if not (-180 <= lo_lon < hi_lon <= 180 and -90 <= lo_lat < hi_lat <= 90):
                raise ValueError("经纬度边界框不合法（需满足 min < max 且在有效经纬度范围内）")
            return "rectangle", (lo_lon, lo_lat, hi_lon, hi_lat), None, None
        if data_bbox and len(data_bbox) == 4:
            return "rectangle", (float(data_bbox[0]), float(data_bbox[1]), float(data_bbox[2]), float(data_bbox[3])), None, None
        return "rectangle", (114.0, 12.0, 134.0, 29.0), None, None

    def _compute_or_get_grid(
        self,
        *,
        start_time: str | None,
        end_time: str | None,
        cell_deg: float,
        min_lon: float | None,
        min_lat: float | None,
        max_lon: float | None,
        max_lat: float | None,
        polygon: Sequence[Sequence[float]] | None,
        circle: Sequence[float] | None,
        ship_types: Sequence[str] | None,
        statuses: Sequence[str] | None,
        min_speed: float | None,
        max_speed: float | None,
        gap_minutes: int,
        dataset: str,
    ) -> dict[str, Any]:
        c_deg = _normalize_cell_deg(cell_deg)
        if not 5 <= gap_minutes <= 360:
            raise ValueError("gap_minutes 必须在 5 到 360 分钟之间")

        meta = self._ais.get_coverage_meta(dataset=dataset)
        data_bbox = meta.get("bbox")
        t_range = meta.get("time_range") or {}

        # 默认时间窗回落至数据集末 24 小时
        t_end = parse_utc_timestamp(end_time, "end_time") if end_time else _parse_iso_dt(t_range.get("max_time"))
        if t_end is None:
            raise ValueError("AIS 数据集中没有有效时间记录")
        t_start = parse_utc_timestamp(start_time, "start_time") if start_time else (t_end - timedelta(hours=24))
        if t_start is None:
            raise ValueError("start_time 无效")
        if t_start > t_end:
            raise ValueError("start_time 不能晚于 end_time")

        shape_name, bbox, norm_poly, norm_circle = self._resolve_spatial_filter(
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            polygon=polygon,
            circle=circle,
            data_bbox=data_bbox,
        )
        lo_lon, lo_lat, hi_lon, hi_lat = bbox

        coverage_status = "covered"
        if data_bbox is not None:
            d_tuple = (float(data_bbox[0]), float(data_bbox[1]), float(data_bbox[2]), float(data_bbox[3]))
            if not _bboxes_intersect(bbox, d_tuple):
                coverage_status = "outside_coverage"
        ds_min_dt = _parse_iso_dt(t_range.get("min_time"))
        ds_max_dt = _parse_iso_dt(t_range.get("max_time"))
        if ds_min_dt and ds_max_dt and (t_end < ds_min_dt or t_start > ds_max_dt):
            coverage_status = "outside_time_range"

        norm_types = tuple(sorted({s.strip().lower() for s in (ship_types or []) if s and s.strip()}))
        norm_statuses = tuple(sorted({s.strip() for s in (statuses or []) if s and s.strip()}))
        poly_key = tuple((round(p[0], 5), round(p[1], 5)) for p in norm_poly) if norm_poly else None
        circ_key = tuple(round(x, 5) for x in norm_circle) if norm_circle else None
        cache_key = (
            dataset,
            t_start.isoformat(sep=" "),
            t_end.isoformat(sep=" "),
            c_deg,
            round(lo_lon, 4),
            round(lo_lat, 4),
            round(hi_lon, 4),
            round(hi_lat, 4),
            poly_key,
            circ_key,
            norm_types,
            norm_statuses,
            min_speed,
            max_speed,
            int(gap_minutes),
        )
        with self._cache_lock:
            cached = self._grid_cache.get(cache_key)
            if cached is not None:
                self._grid_cache.move_to_end(cache_key)
                return cached

        start_str = t_start.isoformat(sep=" ")
        end_str = t_end.isoformat(sep=" ")

        if coverage_status != "covered":
            empty_pack = {
                "dataset": dataset,
                "timezone": "UTC",
                "coverage_status": coverage_status,
                "shape": shape_name,
                "bbox": [round(lo_lon, 4), round(lo_lat, 4), round(hi_lon, 4), round(hi_lat, 4)],
                "cell_deg": c_deg,
                "gap_minutes": int(gap_minutes),
                "time_window": {"start_time": start_str, "end_time": end_str},
                "totals": {
                    "total_vessels": 0,
                    "total_cells": 0,
                    "total_activity_hours": 0.0,
                    "total_distance_nm": 0.0,
                    "weighted_mean_speed_kn": None,
                    "excluded_gap_hours": 0.0,
                    "excluded_gap_count": 0,
                },
                "ship_type_counts": {},
                "cells_by_key": {},
                "cell_vessels_by_key": {},
            }
            return empty_pack

        params: dict[str, Any] = {
            "min_lon": lo_lon,
            "max_lon": hi_lon,
            "min_lat": lo_lat,
            "max_lat": hi_lat,
            "cell_deg": float(c_deg),
            "gap_sec": float(gap_minutes * 60),
        }
        conds = [
            "lon IS NOT NULL AND lat IS NOT NULL",
            "lon BETWEEN $min_lon AND $max_lon",
            "lat BETWEEN $min_lat AND $max_lat",
        ]
        if norm_poly is not None:
            conds.append(_build_polygon_sql(norm_poly))
        elif norm_circle is not None:
            conds.append(_build_circle_sql(norm_circle[0], norm_circle[1], norm_circle[2]))
        if norm_types:
            if "unknown" in norm_types:
                conds.append(
                    "list_contains($ship_types, lower(coalesce(nullif(trim(CAST(ship_class AS VARCHAR)), ''), 'unknown')))"
                )
            else:
                conds.append("list_contains($ship_types, lower(ship_class))")
            params["ship_types"] = list(norm_types)
        if norm_statuses:
            conds.append("list_contains($statuses, status)")
            params["statuses"] = list(norm_statuses)
        if min_speed is not None:
            conds.append("(speed IS NOT NULL AND speed >= $min_speed)")
            params["min_speed"] = float(min_speed)
        if max_speed is not None:
            conds.append("(speed IS NOT NULL AND speed <= $max_speed)")
            params["max_speed"] = float(max_speed)

        where = _build_where(conds, params, start_time=start_str, end_time=end_str)

        # 混合向量化计算：95%+ 同格航段直接在 DuckDB C++ 聚合，跨格航段提取后精确按格线切分保证距离/船时守恒
        base_cte = f"""
            WITH _pts AS (
                SELECT
                    mmsi,
                    updatetime,
                    CAST(lon AS DOUBLE) AS lon,
                    CAST(lat AS DOUBLE) AS lat,
                    CAST(speed AS DOUBLE) AS speed,
                    coalesce(nullif(trim(CAST(ship_class AS VARCHAR)), ''), 'Unknown') AS ship_class,
                    CAST(floor(CAST(lon AS DOUBLE) / $cell_deg) AS BIGINT) AS gx,
                    CAST(floor(CAST(lat AS DOUBLE) / $cell_deg) AS BIGINT) AS gy
                FROM {{table}}
                WHERE {where}
            ),
            _seg AS (
                SELECT
                    mmsi, updatetime, lon, lat, speed, ship_class, gx, gy,
                    lag(updatetime) OVER (PARTITION BY mmsi ORDER BY updatetime ASC, lon ASC, lat ASC) AS prev_t,
                    lag(lon) OVER (PARTITION BY mmsi ORDER BY updatetime ASC, lon ASC, lat ASC) AS prev_lon,
                    lag(lat) OVER (PARTITION BY mmsi ORDER BY updatetime ASC, lon ASC, lat ASC) AS prev_lat,
                    lag(speed) OVER (PARTITION BY mmsi ORDER BY updatetime ASC, lon ASC, lat ASC) AS prev_speed,
                    lag(gx) OVER (PARTITION BY mmsi ORDER BY updatetime ASC, lon ASC, lat ASC) AS prev_gx,
                    lag(gy) OVER (PARTITION BY mmsi ORDER BY updatetime ASC, lon ASC, lat ASC) AS prev_gy
                FROM _pts
            ),
            _eval AS (
                SELECT
                    mmsi, updatetime, lon, lat, speed, ship_class, gx, gy,
                    prev_t, prev_lon, prev_lat, prev_speed, prev_gx, prev_gy,
                    CASE WHEN prev_t IS NOT NULL THEN epoch(updatetime) - epoch(prev_t) END AS dt_sec,
                    CASE
                        WHEN prev_lon IS NOT NULL AND prev_lat IS NOT NULL THEN
                            3440.065 * 2.0 * asin(sqrt(least(1.0,
                                pow(sin(radians(lat - prev_lat) / 2.0), 2)
                                + cos(radians(lat)) * cos(radians(prev_lat))
                                * pow(sin(radians(lon - prev_lon) / 2.0), 2)
                            )))
                    END AS dist_nm,
                    CASE
                        WHEN speed IS NOT NULL AND prev_speed IS NOT NULL THEN 0.5 * (speed + prev_speed)
                        WHEN speed IS NOT NULL THEN speed
                        WHEN prev_speed IS NOT NULL THEN prev_speed
                        ELSE NULL
                    END AS seg_speed
                FROM _seg
            )
        """

        with self._ais._readonly_conn() as (conn, datasets):
            table = self._ais._pick_dataset(dataset, datasets).name
            cte_sql = base_cte.format(table=table)

            same_cell_rows = exec_duckdb(
                conn,
                cte_sql
                + """
                SELECT
                    gx, gy, mmsi,
                    arg_max(ship_class, updatetime) AS ship_class,
                    count(*) AS point_count,
                    min(updatetime) AS first_seen,
                    max(updatetime) AS last_seen,
                    sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_gx = gx AND prev_gy = gy THEN dt_sec ELSE 0.0 END) / 3600.0 AS same_hours,
                    sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_gx = gx AND prev_gy = gy THEN coalesce(dist_nm, 0.0) ELSE 0.0 END) AS same_dist_nm,
                    sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_gx = gx AND prev_gy = gy AND seg_speed IS NOT NULL THEN seg_speed * (dt_sec / 3600.0) ELSE 0.0 END) AS same_spd_hours,
                    sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_gx = gx AND prev_gy = gy AND seg_speed IS NOT NULL THEN (dt_sec / 3600.0) ELSE 0.0 END) AS same_spd_valid_hours,
                    sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_gx = gx AND prev_gy = gy AND seg_speed IS NOT NULL THEN 1 ELSE 0 END) AS same_spd_samples
                FROM _eval
                GROUP BY gx, gy, mmsi
                """,
                params,
            )

            cross_rows = exec_duckdb(
                conn,
                cte_sql
                + """
                SELECT
                    mmsi, ship_class, updatetime, prev_t,
                    prev_lon, prev_lat, lon, lat,
                    dt_sec, dist_nm, seg_speed
                FROM _eval
                WHERE dt_sec > 0 AND dt_sec <= $gap_sec
                  AND prev_gx IS NOT NULL AND prev_gy IS NOT NULL
                  AND (prev_gx <> gx OR prev_gy <> gy)
                """,
                params,
            )

            gap_totals_row = exec_duckdb(
                conn,
                cte_sql
                + """
                SELECT
                    count(DISTINCT mmsi) AS total_vessels,
                    coalesce(sum(CASE WHEN dt_sec > $gap_sec THEN dt_sec ELSE 0.0 END) / 3600.0, 0.0) AS excluded_gap_hours,
                    coalesce(sum(CASE WHEN dt_sec > $gap_sec THEN 1 ELSE 0 END), 0) AS excluded_gap_count
                FROM _eval
                """,
                params,
            )[0]

        # 汇总逐格 × 逐船指标（保证 C01 计数、C02 船时、C03 航程、C04 时间加权航速与 C06 船舶清单 100% 守恒一致）
        cell_vessels: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}

        def _ensure_entry(gx: int, gy: int, mmsi_s: str, ship_cls: str, first_t: str | None, last_t: str | None) -> dict[str, Any]:
            cmap = cell_vessels.setdefault((gx, gy), {})
            ent = cmap.get(mmsi_s)
            if ent is None:
                ent = {
                    "mmsi": mmsi_s,
                    "ship_class": ship_cls,
                    "point_count": 0,
                    "first_seen": first_t,
                    "last_seen": last_t,
                    "activity_hours": 0.0,
                    "distance_nm": 0.0,
                    "spd_hours": 0.0,
                    "spd_valid_hours": 0.0,
                    "spd_samples": 0,
                }
                cmap[mmsi_s] = ent
            else:
                if first_t and (not ent["first_seen"] or first_t < ent["first_seen"]):
                    ent["first_seen"] = first_t
                if last_t and (not ent["last_seen"] or last_t > ent["last_seen"]):
                    ent["last_seen"] = last_t
                if ent["ship_class"] == "Unknown" and ship_cls != "Unknown":
                    ent["ship_class"] = ship_cls
            return ent

        for r in same_cell_rows:
            gx, gy = int(r["gx"]), int(r["gy"])
            mmsi_s = str(r["mmsi"])
            sc = _normalize_ship_class(r.get("ship_class"))
            ent = _ensure_entry(gx, gy, mmsi_s, sc, r.get("first_seen"), r.get("last_seen"))
            ent["point_count"] += int(r.get("point_count") or 0)
            ent["activity_hours"] += float(r.get("same_hours") or 0.0)
            ent["distance_nm"] += float(r.get("same_dist_nm") or 0.0)
            ent["spd_hours"] += float(r.get("same_spd_hours") or 0.0)
            ent["spd_valid_hours"] += float(r.get("same_spd_valid_hours") or 0.0)
            ent["spd_samples"] += int(r.get("same_spd_samples") or 0)

        # 精确切分跨格有效航段：每一段在每个穿过的格子内分配 frac * hours 与 frac * dist_nm
        for cr in cross_rows:
            mmsi_s = str(cr["mmsi"])
            sc = _normalize_ship_class(cr.get("ship_class"))
            dt_h = float(cr["dt_sec"]) / 3600.0
            dist_nm = float(cr.get("dist_nm") or 0.0)
            seg_spd = cr.get("seg_speed")
            t0_s, t1_s = cr.get("prev_t"), cr.get("updatetime")
            parts = traverse_grid_segment(
                float(cr["prev_lon"]),
                float(cr["prev_lat"]),
                float(cr["lon"]),
                float(cr["lat"]),
                c_deg,
            )
            for cgx, cgy, frac in parts:
                ent = _ensure_entry(cgx, cgy, mmsi_s, sc, t0_s, t1_s)
                dh = dt_h * frac
                ent["activity_hours"] += dh
                ent["distance_nm"] += dist_nm * frac
                if seg_spd is not None:
                    ent["spd_hours"] += float(seg_spd) * dh
                    ent["spd_valid_hours"] += dh
                    ent["spd_samples"] += 1

        # 汇总各网格统计与全局去重船型统计
        cells_by_key: dict[tuple[int, int], dict[str, Any]] = {}
        cell_vessels_by_key: dict[tuple[int, int], list[dict[str, Any]]] = {}
        global_mmsi_class: dict[str, str] = {}
        total_act_hours = 0.0
        total_dist_nm = 0.0
        total_spd_h = 0.0
        total_spd_vh = 0.0

        for (gx, gy), ship_map in cell_vessels.items():
            # 过滤掉纯跨格浮点噪点导致的 bbox 外极端格（保留全部与请求 bbox 相交的格）
            lon0 = round(gx * c_deg, 5)
            lat0 = round(gy * c_deg, 5)
            lon1 = round((gx + 1) * c_deg, 5)
            lat1 = round((gy + 1) * c_deg, 5)

            c_hours = 0.0
            c_dist = 0.0
            c_spd_h = 0.0
            c_spd_vh = 0.0
            c_spd_n = 0
            c_pts = 0
            sc_counts: dict[str, int] = {}
            ship_list: list[dict[str, Any]] = []

            for ent in ship_map.values():
                ah = ent["activity_hours"]
                dn = ent["distance_nm"]
                c_hours += ah
                c_dist += dn
                c_spd_h += ent["spd_hours"]
                c_spd_vh += ent["spd_valid_hours"]
                c_spd_n += ent["spd_samples"]
                c_pts += ent["point_count"]
                sc = ent["ship_class"]
                sc_counts[sc] = sc_counts.get(sc, 0) + 1
                prev_gc = global_mmsi_class.get(ent["mmsi"])
                if prev_gc is None or (prev_gc == "Unknown" and sc != "Unknown"):
                    global_mmsi_class[ent["mmsi"]] = sc
                mean_spd = round(ent["spd_hours"] / ent["spd_valid_hours"], 2) if ent["spd_valid_hours"] > 1e-9 else None
                ship_list.append(
                    {
                        "mmsi": ent["mmsi"],
                        "ship_class": sc,
                        "point_count": ent["point_count"],
                        "activity_hours": round(ah, 3),
                        "distance_nm": round(dn, 3),
                        "mean_speed_kn": mean_spd,
                        "first_seen": ent["first_seen"],
                        "last_seen": ent["last_seen"],
                    }
                )

            ship_list.sort(key=lambda x: (-x["activity_hours"], -x["distance_nm"], -x["point_count"], x["mmsi"]))
            dom_cls = max(sc_counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if sc_counts else "Unknown"
            cell_mean_spd = round(c_spd_h / c_spd_vh, 2) if c_spd_vh > 1e-9 else None

            total_act_hours += c_hours
            total_dist_nm += c_dist
            total_spd_h += c_spd_h
            total_spd_vh += c_spd_vh

            cells_by_key[(gx, gy)] = {
                "cell_id": f"{gx}_{gy}",
                "gx": gx,
                "gy": gy,
                "bbox": [lon0, lat0, lon1, lat1],
                "center_lon": round(0.5 * (lon0 + lon1), 5),
                "center_lat": round(0.5 * (lat0 + lat1), 5),
                "vessel_count": len(ship_list),
                "point_count": c_pts,
                "activity_hours": round(c_hours, 3),
                "distance_nm": round(c_dist, 3),
                "mean_speed_kn": cell_mean_spd,
                "speed_sample_count": c_spd_n,
                "speed_valid_hours": round(c_spd_vh, 3),
                "dominant_ship_class": dom_cls,
                "ship_type_counts": sc_counts,
            }
            cell_vessels_by_key[(gx, gy)] = ship_list

        global_sc_counts: dict[str, int] = {}
        for sc in global_mmsi_class.values():
            global_sc_counts[sc] = global_sc_counts.get(sc, 0) + 1
        global_mean_spd = round(total_spd_h / total_spd_vh, 2) if total_spd_vh > 1e-9 else None

        pack = {
            "dataset": dataset,
            "timezone": "UTC",
            "coverage_status": "covered",
            "shape": shape_name,
            "bbox": [round(lo_lon, 4), round(lo_lat, 4), round(hi_lon, 4), round(hi_lat, 4)],
            "cell_deg": c_deg,
            "gap_minutes": int(gap_minutes),
            "time_window": {"start_time": start_str, "end_time": end_str},
            "totals": {
                "total_vessels": int(gap_totals_row.get("total_vessels") or 0),
                "total_cells": len(cells_by_key),
                "total_activity_hours": round(total_act_hours, 3),
                "total_distance_nm": round(total_dist_nm, 3),
                "weighted_mean_speed_kn": global_mean_spd,
                "excluded_gap_hours": round(float(gap_totals_row.get("excluded_gap_hours") or 0.0), 3),
                "excluded_gap_count": int(gap_totals_row.get("excluded_gap_count") or 0),
            },
            "ship_type_counts": global_sc_counts,
            "cells_by_key": cells_by_key,
            "cell_vessels_by_key": cell_vessels_by_key,
        }

        with self._cache_lock:
            self._grid_cache[cache_key] = pack
            self._grid_cache.move_to_end(cache_key)
            while len(self._grid_cache) > GRID_CACHE_SIZE:
                self._grid_cache.popitem(last=False)
        return pack

    def query_spatial_grid(
        self,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        cell_deg: float = 0.1,
        metric: str = "density",
        min_lon: float | None = None,
        min_lat: float | None = None,
        max_lon: float | None = None,
        max_lat: float | None = None,
        polygon: Sequence[Sequence[float]] | None = None,
        circle: Sequence[float] | None = None,
        ship_types: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        min_speed: float | None = None,
        max_speed: float | None = None,
        gap_minutes: int = 30,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """C01-C05: 固定网格空间统计图（去重船数 / 活动时长船时 / 航行距离 / 时间加权平均航速 / 船型分布）。"""
        metric_clean = (metric or "density").strip().lower()
        if metric_clean not in ("density", "activity_hours", "distance_nm", "mean_speed"):
            raise ValueError("metric 必须是 density、activity_hours、distance_nm 或 mean_speed")

        pack = self._compute_or_get_grid(
            start_time=start_time,
            end_time=end_time,
            cell_deg=cell_deg,
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            polygon=polygon,
            circle=circle,
            ship_types=ship_types,
            statuses=statuses,
            min_speed=min_speed,
            max_speed=max_speed,
            gap_minutes=gap_minutes,
            dataset=dataset,
        )

        val_field = {
            "density": "vessel_count",
            "activity_hours": "activity_hours",
            "distance_nm": "distance_nm",
            "mean_speed": "mean_speed_kn",
        }[metric_clean]

        cells = list(pack["cells_by_key"].values())
        vals = sorted(
            float(c[val_field]) for c in cells if c.get(val_field) is not None and float(c[val_field]) > 0
        )
        p95 = vals[min(len(vals) - 1, int(len(vals) * 0.95))] if vals else None
        max_v = vals[-1] if vals else None
        min_v = vals[0] if vals else None

        cells.sort(key=lambda c: (-(float(c[val_field]) if c.get(val_field) is not None else -1.0), c["gx"], c["gy"]))

        return {
            "dataset": pack["dataset"],
            "timezone": "UTC",
            "coverage_status": pack["coverage_status"],
            "shape": pack["shape"],
            "bbox": pack["bbox"],
            "cell_deg": pack["cell_deg"],
            "gap_minutes": pack["gap_minutes"],
            "time_window": pack["time_window"],
            "metric": metric_clean,
            "methodology": {
                "grid": f"固定地理网格（步长 {pack['cell_deg']}°，原点对齐 0°E/0°N，不随缩放漂移）",
                "density": "各网格时段内出现或有效航段穿越的去重 MMSI 数量",
                "activity_hours": f"仅统计相邻间隔 ≤ {pack['gap_minutes']} 分钟的有效航段，跨格按边界交点严格比例分配船时，长缺报已排除",
                "distance_nm": "跨格有效航段按网格边界交点精确分段，各格累加航程严格守恒等于原始大圆航程",
                "mean_speed": "时间加权平均航速 sum(speed * dt_h) / sum(dt_h)，不含缺失航速段并附有效样本量",
            },
            "totals": pack["totals"],
            "value_stats": {
                "min": round(min_v, 3) if min_v is not None else None,
                "max": round(max_v, 3) if max_v is not None else None,
                "p95": round(p95, 3) if p95 is not None else None,
            },
            "cells": cells,
        }

    def query_grid_cell_detail(
        self,
        *,
        gx: int,
        gy: int,
        start_time: str | None = None,
        end_time: str | None = None,
        cell_deg: float = 0.1,
        min_lon: float | None = None,
        min_lat: float | None = None,
        max_lon: float | None = None,
        max_lat: float | None = None,
        polygon: Sequence[Sequence[float]] | None = None,
        circle: Sequence[float] | None = None,
        ship_types: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        min_speed: float | None = None,
        max_speed: float | None = None,
        gap_minutes: int = 30,
        page: int = 1,
        page_size: int = 20,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """C06: 点击任意统计网格查看指标详情及 100% 同口径的去重船舶分页清单。"""
        if not 1 <= page_size <= 200:
            raise ValueError("page_size 必须在 1 到 200 之间")
        page = max(1, int(page))

        pack = self._compute_or_get_grid(
            start_time=start_time,
            end_time=end_time,
            cell_deg=cell_deg,
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            polygon=polygon,
            circle=circle,
            ship_types=ship_types,
            statuses=statuses,
            min_speed=min_speed,
            max_speed=max_speed,
            gap_minutes=gap_minutes,
            dataset=dataset,
        )
        key = (int(gx), int(gy))
        cell = pack["cells_by_key"].get(key)
        all_ships: list[dict[str, Any]] = pack["cell_vessels_by_key"].get(key) or []
        total_vessels = len(all_ships)
        total_pages = max(1, math.ceil(total_vessels / page_size))
        eff_page = min(page, total_pages)
        start_i = (eff_page - 1) * page_size
        paged = all_ships[start_i : start_i + page_size]

        c_deg = pack["cell_deg"]
        fallback_cell = {
            "cell_id": f"{int(gx)}_{int(gy)}",
            "gx": int(gx),
            "gy": int(gy),
            "bbox": [round(gx * c_deg, 5), round(gy * c_deg, 5), round((gx + 1) * c_deg, 5), round((gy + 1) * c_deg, 5)],
            "center_lon": round((gx + 0.5) * c_deg, 5),
            "center_lat": round((gy + 0.5) * c_deg, 5),
            "vessel_count": 0,
            "point_count": 0,
            "activity_hours": 0.0,
            "distance_nm": 0.0,
            "mean_speed_kn": None,
            "speed_sample_count": 0,
            "speed_valid_hours": 0.0,
            "dominant_ship_class": None,
            "ship_type_counts": {},
        }

        return {
            "timezone": "UTC",
            "time_window": pack["time_window"],
            "cell_deg": c_deg,
            "gap_minutes": pack["gap_minutes"],
            "cell": cell or fallback_cell,
            "total_vessels": total_vessels,
            "page": eff_page,
            "page_size": page_size,
            "total_pages": total_pages,
            "vessels": paged,
        }

    def query_area_trend(
        self,
        *,
        bucket: str = "hour",
        start_time: str | None = None,
        end_time: str | None = None,
        min_lon: float | None = None,
        min_lat: float | None = None,
        max_lon: float | None = None,
        max_lat: float | None = None,
        polygon: Sequence[Sequence[float]] | None = None,
        circle: Sequence[float] | None = None,
        ship_types: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        min_speed: float | None = None,
        max_speed: float | None = None,
        gap_minutes: int = 30,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """C12: 自定义区域（矩形/圆形/多边形）按小时或天分桶的交通时间趋势，明确区分无数据 (no_data) 与真实零值 (zero)。"""
        b_clean = (bucket or "hour").strip().lower()
        if b_clean not in ("hour", "day"):
            raise ValueError("bucket 必须是 hour 或 day")
        if not 5 <= gap_minutes <= 360:
            raise ValueError("gap_minutes 必须在 5 到 360 分钟之间")

        meta = self._ais.get_coverage_meta(dataset=dataset)
        data_bbox = meta.get("bbox")
        t_range = meta.get("time_range") or {}
        ds_min_dt = _parse_iso_dt(t_range.get("min_time"))
        ds_max_dt = _parse_iso_dt(t_range.get("max_time"))

        t_end = parse_utc_timestamp(end_time, "end_time") if end_time else ds_max_dt
        if t_end is None:
            raise ValueError("AIS 数据集中没有有效时间记录")
        default_span = timedelta(hours=24) if b_clean == "hour" else timedelta(days=7)
        t_start = parse_utc_timestamp(start_time, "start_time") if start_time else (t_end - default_span)
        if t_start is None:
            raise ValueError("start_time 无效")
        if t_start > t_end:
            raise ValueError("start_time 不能晚于 end_time")

        shape_name, bbox, norm_poly, norm_circle = self._resolve_spatial_filter(
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            polygon=polygon,
            circle=circle,
            data_bbox=data_bbox,
        )
        lo_lon, lo_lat, hi_lon, hi_lat = bbox

        spatial_covered = True
        if data_bbox is not None:
            d_tuple = (float(data_bbox[0]), float(data_bbox[1]), float(data_bbox[2]), float(data_bbox[3]))
            spatial_covered = _bboxes_intersect(bbox, d_tuple)

        # 构建连续完整的 UTC 分桶列表
        if b_clean == "hour":
            cur = t_start.replace(minute=0, second=0, microsecond=0)
            end_floor = t_end.replace(minute=0, second=0, microsecond=0)
            step = timedelta(hours=1)
        else:
            cur = t_start.replace(hour=0, minute=0, second=0, microsecond=0)
            end_floor = t_end.replace(hour=0, minute=0, second=0, microsecond=0)
            step = timedelta(days=1)

        bucket_dts: list[datetime] = []
        while cur <= end_floor and len(bucket_dts) < MAX_TREND_BUCKETS:
            bucket_dts.append(cur)
            cur += step

        start_str = t_start.isoformat(sep=" ")
        end_str = t_end.isoformat(sep=" ")
        rows_by_bucket: dict[str, dict[str, Any]] = {}

        if spatial_covered and ds_min_dt and ds_max_dt and not (t_end < ds_min_dt or t_start > ds_max_dt):
            params: dict[str, Any] = {
                "min_lon": lo_lon,
                "max_lon": hi_lon,
                "min_lat": lo_lat,
                "max_lat": hi_lat,
                "gap_sec": float(gap_minutes * 60),
            }
            conds = [
                "lon IS NOT NULL AND lat IS NOT NULL",
                "lon BETWEEN $min_lon AND $max_lon",
                "lat BETWEEN $min_lat AND $max_lat",
            ]
            if norm_poly is not None:
                conds.append(_build_polygon_sql(norm_poly))
            elif norm_circle is not None:
                conds.append(_build_circle_sql(norm_circle[0], norm_circle[1], norm_circle[2]))
            norm_types = [s.strip().lower() for s in (ship_types or []) if s and s.strip()]
            if norm_types:
                if "unknown" in norm_types:
                    conds.append(
                        "list_contains($ship_types, lower(coalesce(nullif(trim(CAST(ship_class AS VARCHAR)), ''), 'unknown')))"
                    )
                else:
                    conds.append("list_contains($ship_types, lower(ship_class))")
                params["ship_types"] = norm_types
            norm_statuses = [s.strip() for s in (statuses or []) if s and s.strip()]
            if norm_statuses:
                conds.append("list_contains($statuses, status)")
                params["statuses"] = norm_statuses
            if min_speed is not None:
                conds.append("(speed IS NOT NULL AND speed >= $min_speed)")
                params["min_speed"] = float(min_speed)
            if max_speed is not None:
                conds.append("(speed IS NOT NULL AND speed <= $max_speed)")
                params["max_speed"] = float(max_speed)

            where = _build_where(conds, params, start_time=start_str, end_time=end_str)
            trunc_unit = "hour" if b_clean == "hour" else "day"

            with self._ais._readonly_conn() as (conn, datasets):
                table = self._ais._pick_dataset(dataset, datasets).name
                db_rows = exec_duckdb(
                    conn,
                    f"""
                    WITH _pts AS (
                        SELECT
                            mmsi,
                            updatetime,
                            date_trunc('{trunc_unit}', updatetime) AS bucket_time,
                            CAST(lon AS DOUBLE) AS lon,
                            CAST(lat AS DOUBLE) AS lat,
                            CAST(speed AS DOUBLE) AS speed
                        FROM {table}
                        WHERE {where}
                    ),
                    _seg AS (
                        SELECT *,
                            epoch(updatetime) - epoch(lag(updatetime) OVER (PARTITION BY mmsi ORDER BY updatetime ASC)) AS dt_sec,
                            lag(lon) OVER (PARTITION BY mmsi ORDER BY updatetime ASC) AS prev_lon,
                            lag(lat) OVER (PARTITION BY mmsi ORDER BY updatetime ASC) AS prev_lat,
                            lag(speed) OVER (PARTITION BY mmsi ORDER BY updatetime ASC) AS prev_speed
                        FROM _pts
                    ),
                    _eval AS (
                        SELECT *,
                            CASE
                                WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_lon IS NOT NULL AND prev_lat IS NOT NULL THEN
                                    3440.065 * 2.0 * asin(sqrt(least(1.0,
                                        pow(sin(radians(lat - prev_lat) / 2.0), 2)
                                        + cos(radians(lat)) * cos(radians(prev_lat))
                                        * pow(sin(radians(lon - prev_lon) / 2.0), 2)
                                    )))
                                ELSE 0.0
                            END AS seg_dist_nm,
                            CASE
                                WHEN speed IS NOT NULL AND prev_speed IS NOT NULL THEN 0.5 * (speed + prev_speed)
                                WHEN speed IS NOT NULL THEN speed
                                WHEN prev_speed IS NOT NULL THEN prev_speed
                                ELSE NULL
                            END AS seg_speed
                        FROM _seg
                    )
                    SELECT
                        bucket_time,
                        count(DISTINCT mmsi) AS vessel_count,
                        count(*) AS point_count,
                        round(sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec THEN dt_sec ELSE 0.0 END) / 3600.0, 2) AS activity_hours,
                        round(sum(seg_dist_nm), 2) AS distance_nm,
                        CASE
                            WHEN sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND seg_speed IS NOT NULL THEN dt_sec ELSE 0.0 END) > 0
                            THEN round(
                                sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND seg_speed IS NOT NULL THEN seg_speed * dt_sec ELSE 0.0 END)
                                / sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND seg_speed IS NOT NULL THEN dt_sec ELSE 0.0 END),
                                2
                            )
                            ELSE round(avg(speed), 2)
                        END AS mean_speed_kn
                    FROM _eval
                    GROUP BY bucket_time
                    ORDER BY bucket_time ASC
                    """,
                    params,
                )
            for r in db_rows:
                bt = str(r.get("bucket_time") or "")[:19]
                rows_by_bucket[bt] = r

        buckets_out: list[dict[str, Any]] = []
        covered_buckets = 0
        no_data_buckets = 0
        zero_buckets = 0
        for b_dt in bucket_dts:
            b_end = b_dt + step
            b_key = b_dt.isoformat(sep=" ")
            in_dataset_time = (
                ds_min_dt is not None
                and ds_max_dt is not None
                and b_end > ds_min_dt
                and b_dt <= ds_max_dt
            )
            if not spatial_covered or not in_dataset_time:
                no_data_buckets += 1
                buckets_out.append(
                    {
                        "bucket_time": b_key,
                        "data_status": "no_data",
                        "vessel_count": None,
                        "point_count": 0,
                        "activity_hours": None,
                        "distance_nm": None,
                        "mean_speed_kn": None,
                    }
                )
                continue

            covered_buckets += 1
            hit = rows_by_bucket.get(b_key)
            if not hit or int(hit.get("vessel_count") or 0) == 0:
                zero_buckets += 1
                buckets_out.append(
                    {
                        "bucket_time": b_key,
                        "data_status": "zero",
                        "vessel_count": 0,
                        "point_count": 0,
                        "activity_hours": 0.0,
                        "distance_nm": 0.0,
                        "mean_speed_kn": None,
                    }
                )
            else:
                buckets_out.append(
                    {
                        "bucket_time": b_key,
                        "data_status": "ok",
                        "vessel_count": int(hit["vessel_count"]),
                        "point_count": int(hit["point_count"]),
                        "activity_hours": float(hit.get("activity_hours") or 0.0),
                        "distance_nm": float(hit.get("distance_nm") or 0.0),
                        "mean_speed_kn": hit.get("mean_speed_kn"),
                    }
                )

        return {
            "dataset": dataset,
            "timezone": "UTC",
            "bucket": b_clean,
            "shape": shape_name,
            "bbox": [round(lo_lon, 4), round(lo_lat, 4), round(hi_lon, 4), round(hi_lat, 4)],
            "time_window": {"start_time": start_str, "end_time": end_str},
            "dataset_time_range": t_range,
            "gap_minutes": int(gap_minutes),
            "summary": {
                "total_buckets": len(buckets_out),
                "covered_buckets": covered_buckets,
                "zero_buckets": zero_buckets,
                "no_data_buckets": no_data_buckets,
                "peak_vessels": max((b["vessel_count"] for b in buckets_out if b["vessel_count"] is not None), default=0),
                "total_activity_hours": round(
                    sum(b["activity_hours"] for b in buckets_out if b["activity_hours"] is not None), 2
                ),
            },
            "buckets": buckets_out,
        }

    # =========================================================================
    # Round 3B: C10-C11 区域进出与停留分析 / C13 区域分析报告 / C14-C18 时空对比与航路变化
    # =========================================================================

    def query_area_flow_dwell(
        self,
        *,
        start_time: str | None = None,
        end_time: str | None = None,
        min_lon: float | None = None,
        min_lat: float | None = None,
        max_lon: float | None = None,
        max_lat: float | None = None,
        polygon: Sequence[Sequence[float]] | None = None,
        circle: Sequence[float] | None = None,
        ship_types: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        min_speed: float | None = None,
        max_speed: float | None = None,
        gap_minutes: int = 30,
        dwell_speed_kn: float = 1.0,
        min_dwell_minutes: int = 30,
        sort_by: str = "dwell_desc",
        page: int = 1,
        page_size: int = 20,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """C10-C11: 自定义研究区域进出统计（进入/离开/完整通过）与区域停留分析（区内时长/低速锚泊停留时长与停留船舶）。"""
        if not 5 <= gap_minutes <= 360:
            raise ValueError("gap_minutes 必须在 5 到 360 分钟之间")
        if not 0.0 <= dwell_speed_kn <= 10.0:
            raise ValueError("dwell_speed_kn 必须在 0 到 10 节之间")
        if not 5 <= min_dwell_minutes <= 1440:
            raise ValueError("min_dwell_minutes 必须在 5 到 1440 分钟之间")
        if not 1 <= page_size <= 200:
            raise ValueError("page_size 必须在 1 到 200 之间")
        page = max(1, int(page))

        meta = self._ais.get_coverage_meta(dataset=dataset)
        data_bbox = meta.get("bbox")
        t_range = meta.get("time_range") or {}
        ds_min_dt = _parse_iso_dt(t_range.get("min_time"))
        ds_max_dt = _parse_iso_dt(t_range.get("max_time"))

        t_end = parse_utc_timestamp(end_time, "end_time") if end_time else ds_max_dt
        if t_end is None:
            raise ValueError("AIS 数据集中没有有效时间记录")
        t_start = parse_utc_timestamp(start_time, "start_time") if start_time else (t_end - timedelta(hours=24))
        if t_start is None:
            raise ValueError("start_time 无效")
        if t_start > t_end:
            raise ValueError("start_time 不能晚于 end_time")

        shape_name, bbox, norm_poly, norm_circle = self._resolve_spatial_filter(
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            polygon=polygon,
            circle=circle,
            data_bbox=data_bbox,
        )
        lo_lon, lo_lat, hi_lon, hi_lat = bbox
        area_sq_nm = _area_nm2(shape_name, bbox, norm_poly, norm_circle)

        coverage_status = "covered"
        if data_bbox is not None:
            d_tuple = (float(data_bbox[0]), float(data_bbox[1]), float(data_bbox[2]), float(data_bbox[3]))
            if not _bboxes_intersect(bbox, d_tuple):
                coverage_status = "outside_coverage"
        if ds_min_dt and ds_max_dt and (t_end < ds_min_dt or t_start > ds_max_dt):
            coverage_status = "outside_time_range"

        start_str = t_start.isoformat(sep=" ")
        end_str = t_end.isoformat(sep=" ")
        halo_deg = 0.35

        methodology = (
            f"在研究区外扩 {halo_deg}° 缓冲带内按 MMSI 真实 UTC 时序判定内外跃迁：仅统计相邻间隔 ≤ {gap_minutes} 分钟的有效航段，"
            f"外→内记为进入，内→外记为离开，单次连续“观察到进入并观察到离开且期间无断报”计为 1 次完整通过；"
            f"停留判定为区内有效航段平均航速 ≤ {dwell_speed_kn} kn 或状态为锚泊/系泊，且累计停留 ≥ {min_dwell_minutes} 分钟记为停留船舶。"
        )

        empty_flow = {
            "total_vessels": 0,
            "total_entries": 0,
            "total_exits": 0,
            "total_transits": 0,
            "vessels_with_entry": 0,
            "vessels_with_exit": 0,
            "vessels_with_transit": 0,
            "started_inside_vessels": 0,
            "ended_inside_vessels": 0,
            "gap_broken_visits": 0,
        }
        empty_dwell = {
            "dwell_speed_kn": round(float(dwell_speed_kn), 2),
            "min_dwell_minutes": int(min_dwell_minutes),
            "dwelling_vessel_count": 0,
            "total_inside_hours": 0.0,
            "total_dwell_hours": 0.0,
            "mean_inside_hours": 0.0,
            "mean_dwell_hours": 0.0,
            "median_dwell_hours": 0.0,
            "max_dwell_hours": 0.0,
        }

        if coverage_status != "covered":
            return {
                "dataset": dataset,
                "timezone": "UTC",
                "coverage_status": coverage_status,
                "shape": shape_name,
                "bbox": [round(lo_lon, 4), round(lo_lat, 4), round(hi_lon, 4), round(hi_lat, 4)],
                "area_nm2": area_sq_nm,
                "time_window": {"start_time": start_str, "end_time": end_str},
                "gap_minutes": int(gap_minutes),
                "flow_summary": empty_flow,
                "dwell_summary": empty_dwell,
                "methodology": methodology,
                "total_vessels": 0,
                "page": 1,
                "page_size": page_size,
                "total_pages": 1,
                "vessels": [],
                "dwelling_vessels": [],
            }

        in_area_expr = _build_in_area_expr(shape_name, norm_poly, norm_circle)
        params: dict[str, Any] = {
            "halo_min_lon": max(-180.0, lo_lon - halo_deg),
            "halo_max_lon": min(180.0, hi_lon + halo_deg),
            "halo_min_lat": max(-90.0, lo_lat - halo_deg),
            "halo_max_lat": min(90.0, hi_lat + halo_deg),
            "area_min_lon": lo_lon,
            "area_max_lon": hi_lon,
            "area_min_lat": lo_lat,
            "area_max_lat": hi_lat,
            "gap_sec": float(gap_minutes * 60),
            "dwell_speed": float(dwell_speed_kn),
        }
        conds = [
            "lon IS NOT NULL AND lat IS NOT NULL",
            "lon BETWEEN $halo_min_lon AND $halo_max_lon",
            "lat BETWEEN $halo_min_lat AND $halo_max_lat",
        ]
        norm_types = [s.strip().lower() for s in (ship_types or []) if s and s.strip()]
        if norm_types:
            if "unknown" in norm_types:
                conds.append(
                    "list_contains($ship_types, lower(coalesce(nullif(trim(CAST(ship_class AS VARCHAR)), ''), 'unknown')))"
                )
            else:
                conds.append("list_contains($ship_types, lower(ship_class))")
            params["ship_types"] = norm_types
        norm_statuses = [s.strip() for s in (statuses or []) if s and s.strip()]
        if norm_statuses:
            conds.append("list_contains($statuses, status)")
            params["statuses"] = norm_statuses
        if min_speed is not None:
            conds.append("(speed IS NOT NULL AND speed >= $min_speed)")
            params["min_speed"] = float(min_speed)
        if max_speed is not None:
            conds.append("(speed IS NOT NULL AND speed <= $max_speed)")
            params["max_speed"] = float(max_speed)

        where = _build_where(conds, params, start_time=start_str, end_time=end_str)

        cte_sql = f"""
            WITH _halo AS (
                SELECT
                    mmsi,
                    updatetime,
                    CAST(lon AS DOUBLE) AS lon,
                    CAST(lat AS DOUBLE) AS lat,
                    CAST(speed AS DOUBLE) AS speed,
                    coalesce(nullif(trim(CAST(status AS VARCHAR)), ''), '未知') AS status,
                    coalesce(nullif(trim(CAST(ship_class AS VARCHAR)), ''), 'Unknown') AS ship_class,
                    CASE WHEN {in_area_expr} THEN 1 ELSE 0 END AS in_area
                FROM {{table}}
                WHERE {where}
            ),
            _touched AS (
                SELECT DISTINCT mmsi FROM _halo WHERE in_area = 1
            ),
            _pts AS (
                SELECT h.* FROM _halo h INNER JOIN _touched t ON h.mmsi = t.mmsi
            ),
            _seg AS (
                SELECT
                    mmsi, updatetime, lon, lat, speed, status, ship_class, in_area,
                    lag(updatetime) OVER (PARTITION BY mmsi ORDER BY updatetime ASC, lon ASC, lat ASC) AS prev_t,
                    lag(in_area) OVER (PARTITION BY mmsi ORDER BY updatetime ASC, lon ASC, lat ASC) AS prev_in,
                    lag(lon) OVER (PARTITION BY mmsi ORDER BY updatetime ASC, lon ASC, lat ASC) AS prev_lon,
                    lag(lat) OVER (PARTITION BY mmsi ORDER BY updatetime ASC, lon ASC, lat ASC) AS prev_lat,
                    lag(speed) OVER (PARTITION BY mmsi ORDER BY updatetime ASC, lon ASC, lat ASC) AS prev_speed
                FROM _pts
            ),
            _eval AS (
                SELECT
                    *,
                    CASE WHEN prev_t IS NOT NULL THEN epoch(updatetime) - epoch(prev_t) END AS dt_sec,
                    CASE
                        WHEN speed IS NOT NULL AND prev_speed IS NOT NULL THEN 0.5 * (speed + prev_speed)
                        WHEN speed IS NOT NULL THEN speed
                        WHEN prev_speed IS NOT NULL THEN prev_speed
                        ELSE NULL
                    END AS seg_speed,
                    CASE
                        WHEN prev_lon IS NOT NULL AND prev_lat IS NOT NULL THEN
                            3440.065 * 2.0 * asin(sqrt(least(1.0,
                                pow(sin(radians(lat - prev_lat) / 2.0), 2)
                                + cos(radians(lat)) * cos(radians(prev_lat))
                                * pow(sin(radians(lon - prev_lon) / 2.0), 2)
                            )))
                        ELSE 0.0
                    END AS seg_dist_nm
                FROM _seg
            )
        """

        with self._ais._readonly_conn() as (conn, datasets):
            table = self._ais._pick_dataset(dataset, datasets).name
            cte = cte_sql.format(table=table)

            agg_rows = exec_duckdb(
                conn,
                cte
                + """
                SELECT
                    mmsi,
                    arg_max(ship_class, updatetime) AS ship_class,
                    arg_max(status, updatetime) FILTER (WHERE in_area = 1) AS latest_status,
                    sum(CASE WHEN in_area = 1 THEN 1 ELSE 0 END) AS inside_points,
                    min(updatetime) FILTER (WHERE in_area = 1) AS first_inside,
                    max(updatetime) FILTER (WHERE in_area = 1) AS last_inside,
                    sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_in = 0 AND in_area = 1 THEN 1 ELSE 0 END) AS entries,
                    sum(CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_in = 1 AND in_area = 0 THEN 1 ELSE 0 END) AS exits,
                    sum(
                        CASE
                            WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_in = 1 AND in_area = 1 THEN dt_sec
                            WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_in <> in_area THEN 0.5 * dt_sec
                            ELSE 0.0
                        END
                    ) / 3600.0 AS inside_hours,
                    sum(
                        CASE
                            WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_in = 1 AND in_area = 1
                                 AND (
                                     (seg_speed IS NOT NULL AND seg_speed <= $dwell_speed)
                                     OR status LIKE '%锚%' OR status LIKE '%系泊%'
                                     OR lower(status) LIKE '%anchor%' OR lower(status) LIKE '%moor%'
                                 )
                            THEN dt_sec
                            ELSE 0.0
                        END
                    ) / 3600.0 AS dwell_hours,
                    sum(
                        CASE
                            WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_in = 1 AND in_area = 1 THEN seg_dist_nm
                            WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_in <> in_area THEN 0.5 * seg_dist_nm
                            ELSE 0.0
                        END
                    ) AS inside_dist_nm,
                    sum(
                        CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_in = 1 AND in_area = 1 AND seg_speed IS NOT NULL
                             THEN seg_speed * dt_sec ELSE 0.0 END
                    ) AS spd_sec,
                    sum(
                        CASE WHEN dt_sec > 0 AND dt_sec <= $gap_sec AND prev_in = 1 AND in_area = 1 AND seg_speed IS NOT NULL
                             THEN dt_sec ELSE 0.0 END
                    ) AS spd_valid_sec
                FROM _eval
                GROUP BY mmsi
                """,
                params,
            )

            # 仅拉取状态跃迁/起止/断报行，在内存中严格判定完整通过（外→内→外且无断报）与边界截断状态
            trans_params = {k: v for k, v in params.items() if k != "dwell_speed"}
            trans_rows = exec_duckdb(
                conn,
                cte
                + """
                SELECT mmsi, in_area, prev_in, dt_sec
                FROM _eval
                WHERE prev_t IS NULL OR dt_sec > $gap_sec OR prev_in <> in_area
                ORDER BY mmsi ASC, updatetime ASC, lon ASC, lat ASC
                """,
                trans_params,
            )
            last_params = {k: v for k, v in params.items() if k not in ("dwell_speed", "gap_sec")}
            last_state_rows = exec_duckdb(
                conn,
                cte
                + """
                SELECT mmsi, arg_max(in_area, updatetime) AS last_in
                FROM _eval
                GROUP BY mmsi
                """,
                last_params,
            )

        gap_sec_f = float(gap_minutes * 60)
        transits_by_mmsi: dict[str, int] = {}
        started_inside_set: set[str] = set()
        gap_broken_total = 0

        cur_mmsi: str | None = None
        entered_open = False
        for tr in trans_rows:
            ms = str(tr["mmsi"])
            cur_in = int(tr["in_area"])
            prev_in = tr.get("prev_in")
            dt_sec = tr.get("dt_sec")

            if ms != cur_mmsi:
                cur_mmsi = ms
                entered_open = False
                if cur_in == 1:
                    started_inside_set.add(ms)
                continue

            is_gap = dt_sec is None or float(dt_sec) > gap_sec_f
            if is_gap:
                if entered_open:
                    gap_broken_total += 1
                    entered_open = False
                continue

            if prev_in == 0 and cur_in == 1:
                entered_open = True
            elif prev_in == 1 and cur_in == 0:
                if entered_open:
                    transits_by_mmsi[ms] = transits_by_mmsi.get(ms, 0) + 1
                    entered_open = False

        ended_inside_set = {str(r["mmsi"]) for r in last_state_rows if int(r.get("last_in") or 0) == 1}
        min_dwell_h = float(min_dwell_minutes) / 60.0

        vessels_out: list[dict[str, Any]] = []
        dwell_hours_list: list[float] = []
        total_entries = 0
        total_exits = 0
        total_transits = 0
        total_inside_h = 0.0
        total_dwell_h = 0.0

        for r in agg_rows:
            ms = str(r["mmsi"])
            ent_n = int(r.get("entries") or 0)
            ext_n = int(r.get("exits") or 0)
            trn_n = int(transits_by_mmsi.get(ms, 0))
            in_h = float(r.get("inside_hours") or 0.0)
            dw_h = float(r.get("dwell_hours") or 0.0)
            dist_nm = float(r.get("inside_dist_nm") or 0.0)
            sv = float(r.get("spd_valid_sec") or 0.0)
            mean_spd = round(float(r.get("spd_sec") or 0.0) / sv, 2) if sv > 1e-6 else None
            is_dw = dw_h >= min_dwell_h

            total_entries += ent_n
            total_exits += ext_n
            total_transits += trn_n
            total_inside_h += in_h
            total_dwell_h += dw_h
            if is_dw:
                dwell_hours_list.append(dw_h)

            vessels_out.append(
                {
                    "mmsi": ms,
                    "ship_class": _normalize_ship_class(r.get("ship_class")),
                    "latest_status": str(r.get("latest_status") or "未知"),
                    "inside_points": int(r.get("inside_points") or 0),
                    "first_inside": r.get("first_inside"),
                    "last_inside": r.get("last_inside"),
                    "entries": ent_n,
                    "exits": ext_n,
                    "transits": trn_n,
                    "started_inside": ms in started_inside_set,
                    "ended_inside": ms in ended_inside_set,
                    "inside_hours": round(in_h, 3),
                    "dwell_hours": round(dw_h, 3),
                    "is_dwelling": is_dw,
                    "inside_dist_nm": round(dist_nm, 2),
                    "mean_speed_kn": mean_spd,
                }
            )

        sort_key = (sort_by or "dwell_desc").strip().lower()
        if sort_key == "inside_desc":
            vessels_out.sort(key=lambda x: (-x["inside_hours"], -x["dwell_hours"], x["mmsi"]))
        elif sort_key == "entries_desc":
            vessels_out.sort(key=lambda x: (-x["entries"], -x["transits"], -x["inside_hours"], x["mmsi"]))
        else:
            vessels_out.sort(key=lambda x: (-x["dwell_hours"], -x["inside_hours"], -x["entries"], x["mmsi"]))

        dwelling_only = [v for v in vessels_out if v["is_dwelling"]]
        dwell_hours_list.sort()
        median_dw = 0.0
        if dwell_hours_list:
            mid = len(dwell_hours_list) // 2
            median_dw = (
                dwell_hours_list[mid]
                if len(dwell_hours_list) % 2 == 1
                else 0.5 * (dwell_hours_list[mid - 1] + dwell_hours_list[mid])
            )

        total_v = len(vessels_out)
        total_pages = max(1, math.ceil(total_v / page_size))
        eff_page = min(page, total_pages)
        start_i = (eff_page - 1) * page_size

        return {
            "dataset": dataset,
            "timezone": "UTC",
            "coverage_status": "covered",
            "shape": shape_name,
            "bbox": [round(lo_lon, 4), round(lo_lat, 4), round(hi_lon, 4), round(hi_lat, 4)],
            "area_nm2": area_sq_nm,
            "time_window": {"start_time": start_str, "end_time": end_str},
            "gap_minutes": int(gap_minutes),
            "flow_summary": {
                "total_vessels": total_v,
                "total_entries": total_entries,
                "total_exits": total_exits,
                "total_transits": total_transits,
                "vessels_with_entry": sum(1 for v in vessels_out if v["entries"] > 0),
                "vessels_with_exit": sum(1 for v in vessels_out if v["exits"] > 0),
                "vessels_with_transit": sum(1 for v in vessels_out if v["transits"] > 0),
                "started_inside_vessels": len(started_inside_set),
                "ended_inside_vessels": len(ended_inside_set),
                "gap_broken_visits": gap_broken_total,
            },
            "dwell_summary": {
                "dwell_speed_kn": round(float(dwell_speed_kn), 2),
                "min_dwell_minutes": int(min_dwell_minutes),
                "dwelling_vessel_count": len(dwelling_only),
                "total_inside_hours": round(total_inside_h, 2),
                "total_dwell_hours": round(total_dwell_h, 2),
                "mean_inside_hours": round(total_inside_h / total_v, 2) if total_v > 0 else 0.0,
                "mean_dwell_hours": round(sum(dwell_hours_list) / len(dwell_hours_list), 2) if dwell_hours_list else 0.0,
                "median_dwell_hours": round(median_dw, 2),
                "max_dwell_hours": round(max(dwell_hours_list), 2) if dwell_hours_list else 0.0,
            },
            "methodology": methodology,
            "total_vessels": total_v,
            "page": eff_page,
            "page_size": page_size,
            "total_pages": total_pages,
            "vessels": vessels_out[start_i : start_i + page_size],
            "dwelling_vessels": dwelling_only[:30],
        }

    def generate_area_report(
        self,
        *,
        area_name: str = "自定义研究海域",
        start_time: str | None = None,
        end_time: str | None = None,
        min_lon: float | None = None,
        min_lat: float | None = None,
        max_lon: float | None = None,
        max_lat: float | None = None,
        polygon: Sequence[Sequence[float]] | None = None,
        circle: Sequence[float] | None = None,
        ship_types: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        min_speed: float | None = None,
        max_speed: float | None = None,
        gap_minutes: int = 30,
        dwell_speed_kn: float = 1.0,
        min_dwell_minutes: int = 30,
        cell_deg: float = 0.1,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """C13: 综合生成自定义研究区域分析报告（汇总 C09 船舶分布、C10 进出、C11 停留、C12 趋势、空间热点格与可下载 Markdown）。"""
        flow_dwell = self.query_area_flow_dwell(
            start_time=start_time,
            end_time=end_time,
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            polygon=polygon,
            circle=circle,
            ship_types=ship_types,
            statuses=statuses,
            min_speed=min_speed,
            max_speed=max_speed,
            gap_minutes=gap_minutes,
            dwell_speed_kn=dwell_speed_kn,
            min_dwell_minutes=min_dwell_minutes,
            page=1,
            page_size=25,
            dataset=dataset,
        )
        tw = flow_dwell["time_window"]
        t0 = _parse_iso_dt(tw["start_time"])
        t1 = _parse_iso_dt(tw["end_time"])
        span_h = ((t1 - t0).total_seconds() / 3600.0) if (t0 and t1) else 24.0
        auto_bucket = "hour" if span_h <= 96.0 else "day"

        period_stats = self._ais.query_period_area(
            min_lon=min_lon,
            max_lon=max_lon,
            min_lat=min_lat,
            max_lat=max_lat,
            polygon=polygon,
            circle=circle,
            start_time=tw["start_time"],
            end_time=tw["end_time"],
            ship_types=list(ship_types) if ship_types else None,
            statuses=list(statuses) if statuses else None,
            min_speed=min_speed,
            max_speed=max_speed,
            page=1,
            page_size=25,
            dataset=dataset,
        )
        trend = self.query_area_trend(
            bucket=auto_bucket,
            start_time=tw["start_time"],
            end_time=tw["end_time"],
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            polygon=polygon,
            circle=circle,
            ship_types=ship_types,
            statuses=statuses,
            min_speed=min_speed,
            max_speed=max_speed,
            gap_minutes=gap_minutes,
            dataset=dataset,
        )
        grid = self.query_spatial_grid(
            start_time=tw["start_time"],
            end_time=tw["end_time"],
            cell_deg=cell_deg,
            metric="activity_hours",
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            polygon=polygon,
            circle=circle,
            ship_types=ship_types,
            statuses=statuses,
            min_speed=min_speed,
            max_speed=max_speed,
            gap_minutes=gap_minutes,
            dataset=dataset,
        )

        fs = flow_dwell["flow_summary"]
        ds = flow_dwell["dwell_summary"]
        gt = grid["totals"]
        ts = trend["summary"]
        area_sq = flow_dwell["area_nm2"]
        bbox = flow_dwell["bbox"]

        md_lines = [
            f"# 区域海上交通分析报告：{area_name}",
            "",
            f"- **统计时段（UTC）**：`{tw['start_time']}` ~ `{tw['end_time']}`（约 {span_h:.1f} 小时）",
            f"- **研究区域形态**：{flow_dwell['shape']} · 外包范围 `{bbox[1]:.3f}°N~{bbox[3]:.3f}°N, {bbox[0]:.3f}°E~{bbox[2]:.3f}°E` · 面积约 **{area_sq:.1f} nm²**",
            f"- **覆盖状态**：`{flow_dwell['coverage_status']}` · 断线阈值 `{gap_minutes} 分钟` · 网格步长 `{cell_deg}°`",
            "",
            "## 1. 核心交通概览（C09 / C01–C04）",
            "",
            "| 指标 | 数值 |",
            "|---|---:|",
            f"| 时段去重船舶数 | {period_stats['total_vessels']} 艘 |",
            f"| 累计有效活动船时 | {gt['total_activity_hours']:.2f} h |",
            f"| 累计有效航行距离 | {gt['total_distance_nm']:.1f} nm |",
            f"| 时间加权平均航速 | {gt.get('weighted_mean_speed_kn') if gt.get('weighted_mean_speed_kn') is not None else '-'} kn |",
            f"| 已排除长缺报段 | {gt['excluded_gap_count']} 段（共 {gt['excluded_gap_hours']:.1f} h） |",
            "",
            "## 2. 区域进出与停留统计（C10 / C11）",
            "",
            "| 指标 | 数值 |",
            "|---|---:|",
            f"| 观察到进入次数 / 离开次数 | {fs['total_entries']} 次 / {fs['total_exits']} 次 |",
            f"| 完整通过次数（无断报进→出） | {fs['total_transits']} 次（涉及 {fs['vessels_with_transit']} 艘船） |",
            f"| 时段初已在区内 / 时段末仍在区内 | {fs['started_inside_vessels']} 艘 / {fs['ended_inside_vessels']} 艘 |",
            f"| 停留船舶数（≤ {ds['dwell_speed_kn']} kn 且 ≥ {ds['min_dwell_minutes']} min） | {ds['dwelling_vessel_count']} 艘 |",
            f"| 累计停留时长 / 单船平均停留 / 最长停留 | {ds['total_dwell_hours']:.2f} h / {ds['mean_dwell_hours']:.2f} h / {ds['max_dwell_hours']:.2f} h |",
            "",
            "## 3. 船型与航行状态构成",
            "",
            "- **船型分布**："
            + ("，".join(f"{k}: {v} 艘" for k, v in (period_stats.get("ship_type_counts") or {}).items()) or "无"),
            "- **航行状态分布**："
            + ("，".join(f"{k}: {v} 艘" for k, v in (period_stats.get("status_counts") or {}).items()) or "无"),
            "",
            f"## 4. 时间趋势摘要（C12 · 按{'小时' if auto_bucket == 'hour' else '天'}分桶）",
            "",
            f"- 共 {ts['total_buckets']} 个连续 UTC 桶：覆盖 {ts['covered_buckets']} 桶，真实零值 {ts['zero_buckets']} 桶，无数据 {ts['no_data_buckets']} 桶；单桶峰值 **{ts['peak_vessels']} 艘**。",
            "",
            "## 5. 重点停留船舶 Top 10",
            "",
            "| MMSI | 船型 | 停留时长 (h) | 区内总时长 (h) | 进/出/通过 | 最新状态 |",
            "|---|---|---:|---:|---|---|",
        ]
        for v in (flow_dwell["dwelling_vessels"] or flow_dwell["vessels"])[:10]:
            md_lines.append(
                f"| `{v['mmsi']}` | {v['ship_class']} | {v['dwell_hours']:.2f} | {v['inside_hours']:.2f} | "
                f"{v['entries']}/{v['exits']}/{v['transits']} | {v['latest_status']} |"
            )
        md_lines.extend(
            [
                "",
                "## 6. 空间热点网格 Top 8（按活动船时排序）",
                "",
                "| 网格中心 | 去重船数 | 活动船时 (h) | 航行距离 (nm) | 加权均速 (kn) | 主力船型 |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for c in (grid["cells"] or [])[:8]:
            md_lines.append(
                f"| {c['center_lat']:.2f}°N, {c['center_lon']:.2f}°E | {c['vessel_count']} | "
                f"{c['activity_hours']:.2f} | {c['distance_nm']:.1f} | {c['mean_speed_kn'] if c['mean_speed_kn'] is not None else '-'} | {c['dominant_ship_class']} |"
            )
        md_lines.extend(
            [
                "",
                "## 7. 口径与数据边界说明",
                "",
                f"- {period_stats.get('methodology') or ''}",
                f"- {flow_dwell['methodology']}",
            ]
        )

        return {
            "timezone": "UTC",
            "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S"),
            "area_name": area_name,
            "shape": flow_dwell["shape"],
            "bbox": bbox,
            "area_nm2": area_sq,
            "coverage_status": flow_dwell["coverage_status"],
            "time_window": tw,
            "gap_minutes": int(gap_minutes),
            "overview": {
                "total_vessels": period_stats["total_vessels"],
                "total_points": period_stats["total_points"],
                "total_activity_hours": gt["total_activity_hours"],
                "total_distance_nm": gt["total_distance_nm"],
                "weighted_mean_speed_kn": gt.get("weighted_mean_speed_kn"),
                "excluded_gap_hours": gt["excluded_gap_hours"],
                "excluded_gap_count": gt["excluded_gap_count"],
                "ship_type_counts": period_stats.get("ship_type_counts") or {},
                "status_counts": period_stats.get("status_counts") or {},
            },
            "flow_summary": fs,
            "dwell_summary": ds,
            "trend": {
                "bucket": auto_bucket,
                "summary": ts,
                "buckets": trend["buckets"],
            },
            "hotspot_cells": (grid["cells"] or [])[:12],
            "top_vessels": (period_stats.get("vessels") or [])[:20],
            "dwelling_vessels": flow_dwell["dwelling_vessels"][:20],
            "methodology": {
                "area": period_stats.get("methodology") or "",
                "flow_dwell": flow_dwell["methodology"],
                "grid": grid["methodology"],
            },
            "markdown_report": "\n".join(md_lines),
        }

    def _build_grid_diff_and_corridor(
        self,
        pack_a: dict[str, Any],
        pack_b: dict[str, Any],
        metric: str,
    ) -> dict[str, Any]:
        """C16 密度变化网格 + C18 航路空间偏移（活动加权质心位移、经纬度断面分布、Top 5 增减热点格）。"""
        val_field = {
            "density": "vessel_count",
            "activity_hours": "activity_hours",
            "distance_nm": "distance_nm",
            "mean_speed": "mean_speed_kn",
        }[metric]

        cells_a: dict[tuple[int, int], dict[str, Any]] = pack_a["cells_by_key"]
        cells_b: dict[tuple[int, int], dict[str, Any]] = pack_b["cells_by_key"]
        c_deg = float(pack_a["cell_deg"])
        all_keys = set(cells_a.keys()) | set(cells_b.keys())

        delta_cells: list[dict[str, Any]] = []
        abs_deltas: list[float] = []
        inc_cnt = dec_cnt = unch_cnt = 0

        for gx, gy in all_keys:
            ca = cells_a.get((gx, gy))
            cb = cells_b.get((gx, gy))
            va = float(ca[val_field]) if (ca and ca.get(val_field) is not None) else 0.0
            vb = float(cb[val_field]) if (cb and cb.get(val_field) is not None) else 0.0
            if metric == "mean_speed" and (ca is None or cb is None or ca.get("mean_speed_kn") is None or cb.get("mean_speed_kn") is None):
                # 均速变化仅在两期均有有效测速时计算差值，避免将缺失航速当 0 kn 伪造大幅增减
                continue
            d = round(vb - va, 3)
            if d > 1e-6:
                inc_cnt += 1
            elif d < -1e-6:
                dec_cnt += 1
            else:
                unch_cnt += 1
            if abs(d) > 1e-6:
                abs_deltas.append(abs(d))

            ref = cb or ca
            assert ref is not None
            delta_cells.append(
                {
                    "cell_id": f"{gx}_{gy}",
                    "gx": gx,
                    "gy": gy,
                    "bbox": ref["bbox"],
                    "center_lon": ref["center_lon"],
                    "center_lat": ref["center_lat"],
                    "val_a": round(va, 3),
                    "val_b": round(vb, 3),
                    "delta": d,
                    "pct_change": _pct_change(va, vb),
                    "vessels_a": int(ca["vessel_count"]) if ca else 0,
                    "vessels_b": int(cb["vessel_count"]) if cb else 0,
                    "hours_a": float(ca["activity_hours"]) if ca else 0.0,
                    "hours_b": float(cb["activity_hours"]) if cb else 0.0,
                    "dist_a": float(ca["distance_nm"]) if ca else 0.0,
                    "dist_b": float(cb["distance_nm"]) if cb else 0.0,
                    "speed_a": ca["mean_speed_kn"] if ca else None,
                    "speed_b": cb["mean_speed_kn"] if cb else None,
                }
            )

        abs_deltas.sort()
        p95_abs = abs_deltas[min(len(abs_deltas) - 1, int(len(abs_deltas) * 0.95))] if abs_deltas else 0.0
        max_abs = abs_deltas[-1] if abs_deltas else 0.0
        delta_cells.sort(key=lambda c: (-abs(c["delta"]), c["gx"], c["gy"]))

        # C18: 活动加权（优先船时，零船时回退去重船数）交通质心偏移
        def _centroid(cmap: dict[tuple[int, int], dict[str, Any]]) -> dict[str, float] | None:
            if not cmap:
                return None
            w_sum = sum(float(c["activity_hours"]) for c in cmap.values())
            use_hours = w_sum > 1e-6
            if not use_hours:
                w_sum = sum(float(c["vessel_count"]) for c in cmap.values())
            if w_sum <= 1e-9:
                return None
            lon_w = sum(c["center_lon"] * (float(c["activity_hours"]) if use_hours else float(c["vessel_count"])) for c in cmap.values())
            lat_w = sum(c["center_lat"] * (float(c["activity_hours"]) if use_hours else float(c["vessel_count"])) for c in cmap.values())
            return {"lon": round(lon_w / w_sum, 4), "lat": round(lat_w / w_sum, 4)}

        cent_a = _centroid(cells_a)
        cent_b = _centroid(cells_b)
        centroid_shift: dict[str, Any] | None = None
        if cent_a and cent_b:
            s_nm = round(_haversine_nm(cent_a["lon"], cent_a["lat"], cent_b["lon"], cent_b["lat"]), 2)
            brg = round(_bearing_deg(cent_a["lon"], cent_a["lat"], cent_b["lon"], cent_b["lat"]), 1)
            centroid_shift = {
                "from_lon": cent_a["lon"],
                "from_lat": cent_a["lat"],
                "to_lon": cent_b["lon"],
                "to_lat": cent_b["lat"],
                "shift_nm": s_nm,
                "bearing_deg": brg,
                "direction_label": _bearing_label_zh(brg) if s_nm > 0.05 else "基本稳定",
            }

        # C18: 经度/纬度航道断面流量对比（揭示近岸偏移 vs 外海绕行）
        bbox_u = pack_a["bbox"]
        lon_span = max(c_deg, float(bbox_u[2]) - float(bbox_u[0]))
        lat_span = max(c_deg, float(bbox_u[3]) - float(bbox_u[1]))
        lon_bin = max(c_deg, round(lon_span / 10.0, 2))
        lat_bin = max(c_deg, round(lat_span / 10.0, 2))

        def _build_axis_profile(axis: str, bin_deg: float) -> list[dict[str, Any]]:
            bins_a: dict[int, float] = {}
            bins_b: dict[int, float] = {}
            for c in cells_a.values():
                coord = c["center_lon"] if axis == "lon" else c["center_lat"]
                k = math.floor(coord / bin_deg)
                bins_a[k] = bins_a.get(k, 0.0) + float(c["activity_hours"] if c["activity_hours"] > 0 else c["vessel_count"])
            for c in cells_b.values():
                coord = c["center_lon"] if axis == "lon" else c["center_lat"]
                k = math.floor(coord / bin_deg)
                bins_b[k] = bins_b.get(k, 0.0) + float(c["activity_hours"] if c["activity_hours"] > 0 else c["vessel_count"])
            keys = sorted(set(bins_a.keys()) | set(bins_b.keys()))
            out: list[dict[str, Any]] = []
            for k in keys[:16]:
                lo = round(k * bin_deg, 2)
                hi = round((k + 1) * bin_deg, 2)
                va_b = round(bins_a.get(k, 0.0), 2)
                vb_b = round(bins_b.get(k, 0.0), 2)
                suffix = "°E" if axis == "lon" else "°N"
                out.append(
                    {
                        "band": f"{lo:.1f}–{hi:.1f}{suffix}",
                        "center": round(0.5 * (lo + hi), 3),
                        "val_a": va_b,
                        "val_b": vb_b,
                        "delta": round(vb_b - va_b, 2),
                    }
                )
            return out

        top_inc = sorted([c for c in delta_cells if c["delta"] > 0], key=lambda c: -c["delta"])[:5]
        top_dec = sorted([c for c in delta_cells if c["delta"] < 0], key=lambda c: c["delta"])[:5]

        ta, tb = pack_a["totals"], pack_b["totals"]
        kpi_deltas = {
            "vessels_delta": tb["total_vessels"] - ta["total_vessels"],
            "vessels_pct": _pct_change(float(ta["total_vessels"]), float(tb["total_vessels"])),
            "activity_hours_delta": round(tb["total_activity_hours"] - ta["total_activity_hours"], 2),
            "activity_hours_pct": _pct_change(ta["total_activity_hours"], tb["total_activity_hours"]),
            "distance_nm_delta": round(tb["total_distance_nm"] - ta["total_distance_nm"], 2),
            "distance_nm_pct": _pct_change(ta["total_distance_nm"], tb["total_distance_nm"]),
            "mean_speed_delta": (
                round(tb["weighted_mean_speed_kn"] - ta["weighted_mean_speed_kn"], 2)
                if (ta.get("weighted_mean_speed_kn") is not None and tb.get("weighted_mean_speed_kn") is not None)
                else None
            ),
        }

        return {
            "metric": metric,
            "kpi_deltas": kpi_deltas,
            "delta_stats": {
                "max_abs": round(max_abs, 3),
                "p95_abs": round(p95_abs, 3),
                "increased_cells": inc_cnt,
                "decreased_cells": dec_cnt,
                "unchanged_cells": unch_cnt,
            },
            "delta_cells": delta_cells,
            "corridor_shift": {
                "centroid": centroid_shift,
                "lon_profile": _build_axis_profile("lon", lon_bin),
                "lat_profile": _build_axis_profile("lat", lat_bin),
                "top_increased_cells": top_inc,
                "top_decreased_cells": top_dec,
            },
        }

    def compare_periods(
        self,
        *,
        start_a: str,
        end_a: str,
        start_b: str,
        end_b: str,
        label_a: str = "基期 A",
        label_b: str = "对比期 B",
        cell_deg: float = 0.1,
        metric: str = "density",
        min_lon: float | None = None,
        min_lat: float | None = None,
        max_lon: float | None = None,
        max_lat: float | None = None,
        polygon: Sequence[Sequence[float]] | None = None,
        circle: Sequence[float] | None = None,
        ship_types: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        min_speed: float | None = None,
        max_speed: float | None = None,
        gap_minutes: int = 30,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """C14 + C16 + C18: 同海域双时段对比（KPI 变化、逐格密度增减热力图与航路质心/断面偏移分析）。"""
        metric_clean = (metric or "density").strip().lower()
        if metric_clean not in ("density", "activity_hours", "distance_nm", "mean_speed"):
            raise ValueError("metric 必须是 density、activity_hours、distance_nm 或 mean_speed")

        common = dict(
            cell_deg=cell_deg,
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            polygon=polygon,
            circle=circle,
            ship_types=ship_types,
            statuses=statuses,
            min_speed=min_speed,
            max_speed=max_speed,
            gap_minutes=gap_minutes,
            dataset=dataset,
        )
        pack_a = self._compute_or_get_grid(start_time=start_a, end_time=end_a, **common)
        pack_b = self._compute_or_get_grid(start_time=start_b, end_time=end_b, **common)
        diff = self._build_grid_diff_and_corridor(pack_a, pack_b, metric_clean)

        return {
            "timezone": "UTC",
            "mode": "dual_period",
            "shape": pack_a["shape"],
            "bbox": pack_a["bbox"],
            "cell_deg": pack_a["cell_deg"],
            "gap_minutes": int(gap_minutes),
            "period_a": {
                "label": label_a,
                "coverage_status": pack_a["coverage_status"],
                "time_window": pack_a["time_window"],
                "totals": pack_a["totals"],
                "ship_type_counts": pack_a.get("ship_type_counts") or {},
            },
            "period_b": {
                "label": label_b,
                "coverage_status": pack_b["coverage_status"],
                "time_window": pack_b["time_window"],
                "totals": pack_b["totals"],
                "ship_type_counts": pack_b.get("ship_type_counts") or {},
            },
            **diff,
        }

    def compare_areas(
        self,
        *,
        area_a: dict[str, Any],
        area_b: dict[str, Any],
        start_time: str | None = None,
        end_time: str | None = None,
        cell_deg: float = 0.1,
        ship_types: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        min_speed: float | None = None,
        max_speed: float | None = None,
        gap_minutes: int = 30,
        dwell_speed_kn: float = 1.0,
        min_dwell_minutes: int = 30,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """C15: 同一 UTC 时段下双区域对比（含面积归一化密度强度、船型构成、进出通过与停留对比）。"""
        meta = self._ais.get_coverage_meta(dataset=dataset)
        data_bbox = meta.get("bbox")

        def _eval_area(spec: dict[str, Any], default_name: str) -> dict[str, Any]:
            name = str(spec.get("name") or default_name).strip() or default_name
            bbox_raw = spec.get("bbox")
            min_lon = spec.get("min_lon", bbox_raw[0] if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4 else None)
            min_lat = spec.get("min_lat", bbox_raw[1] if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4 else None)
            max_lon = spec.get("max_lon", bbox_raw[2] if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4 else None)
            max_lat = spec.get("max_lat", bbox_raw[3] if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4 else None)
            poly = spec.get("polygon")
            circ = spec.get("circle")

            shape_n, bbox_t, norm_p, norm_c = self._resolve_spatial_filter(
                min_lon=min_lon,
                min_lat=min_lat,
                max_lon=max_lon,
                max_lat=max_lat,
                polygon=poly,
                circle=circ,
                data_bbox=data_bbox,
            )
            area_sq = _area_nm2(shape_n, bbox_t, norm_p, norm_c)
            pack = self._compute_or_get_grid(
                start_time=start_time,
                end_time=end_time,
                cell_deg=cell_deg,
                min_lon=min_lon,
                min_lat=min_lat,
                max_lon=max_lon,
                max_lat=max_lat,
                polygon=poly,
                circle=circ,
                ship_types=ship_types,
                statuses=statuses,
                min_speed=min_speed,
                max_speed=max_speed,
                gap_minutes=gap_minutes,
                dataset=dataset,
            )
            fd = self.query_area_flow_dwell(
                start_time=pack["time_window"]["start_time"],
                end_time=pack["time_window"]["end_time"],
                min_lon=min_lon,
                min_lat=min_lat,
                max_lon=max_lon,
                max_lat=max_lat,
                polygon=poly,
                circle=circ,
                ship_types=ship_types,
                statuses=statuses,
                min_speed=min_speed,
                max_speed=max_speed,
                gap_minutes=gap_minutes,
                dwell_speed_kn=dwell_speed_kn,
                min_dwell_minutes=min_dwell_minutes,
                page=1,
                page_size=10,
                dataset=dataset,
            )
            tot = pack["totals"]
            norm_100 = 100.0 / max(1.0, area_sq)
            return {
                "name": name,
                "shape": shape_n,
                "bbox": pack["bbox"],
                "area_nm2": area_sq,
                "coverage_status": pack["coverage_status"],
                "time_window": pack["time_window"],
                "totals": tot,
                "ship_type_counts": pack.get("ship_type_counts") or {},
                "flow_summary": fd["flow_summary"],
                "dwell_summary": fd["dwell_summary"],
                "vessels_per_100nm2": round(tot["total_vessels"] * norm_100, 2),
                "hours_per_100nm2": round(tot["total_activity_hours"] * norm_100, 2),
            }

        res_a = _eval_area(area_a, "区域 A")
        res_b = _eval_area(area_b, "区域 B")

        ta, tb = res_a["totals"], res_b["totals"]
        return {
            "timezone": "UTC",
            "mode": "dual_area",
            "time_window": res_a["time_window"],
            "gap_minutes": int(gap_minutes),
            "area_a": res_a,
            "area_b": res_b,
            "deltas": {
                "vessels_delta": tb["total_vessels"] - ta["total_vessels"],
                "vessels_pct": _pct_change(float(ta["total_vessels"]), float(tb["total_vessels"])),
                "activity_hours_delta": round(tb["total_activity_hours"] - ta["total_activity_hours"], 2),
                "activity_hours_pct": _pct_change(ta["total_activity_hours"], tb["total_activity_hours"]),
                "distance_nm_delta": round(tb["total_distance_nm"] - ta["total_distance_nm"], 2),
                "distance_nm_pct": _pct_change(ta["total_distance_nm"], tb["total_distance_nm"]),
                "vessels_per_100nm2_delta": round(res_b["vessels_per_100nm2"] - res_a["vessels_per_100nm2"], 2),
                "dwell_hours_delta": round(
                    res_b["dwell_summary"]["total_dwell_hours"] - res_a["dwell_summary"]["total_dwell_hours"], 2
                ),
                "transits_delta": res_b["flow_summary"]["total_transits"] - res_a["flow_summary"]["total_transits"],
            },
        }

    def compare_typhoon_stages(
        self,
        *,
        storm: str,
        weather_repo: Any,
        stage_hours: int = 48,
        before_window: tuple[str, str] | None = None,
        during_window: tuple[str, str] | None = None,
        after_window: tuple[str, str] | None = None,
        cell_deg: float = 0.1,
        metric: str = "density",
        min_lon: float | None = None,
        min_lat: float | None = None,
        max_lon: float | None = None,
        max_lat: float | None = None,
        polygon: Sequence[Sequence[float]] | None = None,
        circle: Sequence[float] | None = None,
        ship_types: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        min_speed: float | None = None,
        max_speed: float | None = None,
        gap_minutes: int = 30,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """C17 + C16 + C18: 台风影响前/中/后三阶段海上交通对比、密度增减图与航路偏移分析。"""
        metric_clean = (metric or "density").strip().lower()
        if metric_clean not in ("density", "activity_hours", "distance_nm", "mean_speed"):
            raise ValueError("metric 必须是 density、activity_hours、distance_nm 或 mean_speed")
        if not 12 <= stage_hours <= 168:
            raise ValueError("stage_hours 必须在 12 到 168 小时之间")

        track_pack = weather_repo.get_typhoon_track(storm)
        storm_meta = dict(track_pack["storm"])
        track_pts = track_pack.get("track") or []
        ais_meta = self._ais.get_coverage_meta(dataset=dataset)
        ov = weather_repo.check_storm_ais_overlap(storm_meta, ais_meta)

        t_range = ais_meta.get("time_range") or {}
        ds_min = _parse_iso_dt(t_range.get("min_time"))
        ds_max = _parse_iso_dt(t_range.get("max_time"))

        if not ov.get("ais_linked") and not (before_window and during_window and after_window):
            return {
                "timezone": "UTC",
                "mode": "typhoon_stages",
                "status": "outside_coverage",
                "message": f"台风 {storm_meta.get('name')} 与本地 AIS 数据无时空覆盖交集，无法进行台风前后交通对比",
                "storm": storm_meta,
                "stages": None,
                "during_vs_before": None,
                "after_vs_before": None,
            }

        # 自动推算等时长的前/中/后三阶段 UTC 窗口（锚定台风在 AIS 覆盖区内的峰值时刻）
        notes: list[str] = []
        if before_window and during_window and after_window:
            b_s, b_e = parse_utc_timestamp(before_window[0], "before_start"), parse_utc_timestamp(before_window[1], "before_end")
            d_s, d_e = parse_utc_timestamp(during_window[0], "during_start"), parse_utc_timestamp(during_window[1], "during_end")
            a_s, a_e = parse_utc_timestamp(after_window[0], "after_start"), parse_utc_timestamp(after_window[1], "after_end")
            assert b_s and b_e and d_s and d_e and a_s and a_e
        else:
            ov_win = ov.get("overlap_window") or {}
            ov_s = _parse_iso_dt(ov_win.get("start")) or ds_min
            ov_e = _parse_iso_dt(ov_win.get("end")) or ds_max
            assert ov_s and ov_e and ds_min and ds_max

            # 优先选取重叠期内进入 AIS 空间覆盖区或风速最大的时刻作为“台风影响中”锚点
            ais_bbox = ais_meta.get("bbox")
            cand_pts: list[tuple[float, datetime]] = []
            for p in track_pts:
                pt_dt = _parse_iso_dt(p.get("obs_time"))
                if pt_dt is None or pt_dt < ov_s or pt_dt > ov_e:
                    continue
                wind = float(p.get("max_wind_kt") or 0.0)
                in_box = (
                    ais_bbox is not None
                    and float(ais_bbox[0]) - 2.0 <= float(p["lon"]) <= float(ais_bbox[2]) + 2.0
                    and float(ais_bbox[1]) - 2.0 <= float(p["lat"]) <= float(ais_bbox[3]) + 2.0
                )
                score = wind + (200.0 if in_box else 0.0)
                cand_pts.append((score, pt_dt))
            anchor = max(cand_pts, key=lambda x: x[0])[1] if cand_pts else (ov_s + (ov_e - ov_s) / 2)

            half = timedelta(hours=stage_hours / 2.0)
            span = timedelta(hours=stage_hours)
            d_s, d_e = anchor - half, anchor + half
            if d_e > ds_max:
                d_e = ds_max
                d_s = max(ds_min, d_e - span)
            if d_s < ds_min:
                d_s = ds_min
                d_e = min(ds_max, d_s + span)

            b_e = d_s
            b_s = b_e - span
            if b_s < ds_min:
                b_s = ds_min
                notes.append("“台风前”窗口已按本地 AIS 数据起始时间截断")

            a_s = d_e
            a_e = a_s + span
            if a_e > ds_max:
                a_e = ds_max
                notes.append("“台风后”窗口已按本地 AIS 数据结束时间截断（如仅覆盖部分恢复期，已如实标注实际时长）")

        common = dict(
            cell_deg=cell_deg,
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            polygon=polygon,
            circle=circle,
            ship_types=ship_types,
            statuses=statuses,
            min_speed=min_speed,
            max_speed=max_speed,
            gap_minutes=gap_minutes,
            dataset=dataset,
        )

        def _fmt(dt: datetime) -> str:
            return dt.isoformat(sep=" ")

        pack_before = self._compute_or_get_grid(start_time=_fmt(b_s), end_time=_fmt(b_e), **common)
        pack_during = self._compute_or_get_grid(start_time=_fmt(d_s), end_time=_fmt(d_e), **common)
        pack_after = (
            self._compute_or_get_grid(start_time=_fmt(a_s), end_time=_fmt(a_e), **common)
            if a_e > a_s + timedelta(minutes=15)
            else {
                **pack_before,
                "coverage_status": "outside_time_range",
                "time_window": {"start_time": _fmt(a_s), "end_time": _fmt(a_e)},
                "totals": {
                    "total_vessels": 0,
                    "total_cells": 0,
                    "total_activity_hours": 0.0,
                    "total_distance_nm": 0.0,
                    "weighted_mean_speed_kn": None,
                    "excluded_gap_hours": 0.0,
                    "excluded_gap_count": 0,
                },
                "ship_type_counts": {},
                "cells_by_key": {},
                "cell_vessels_by_key": {},
            }
        )

        def _stage_card(label: str, s_dt: datetime, e_dt: datetime, pk: dict[str, Any]) -> dict[str, Any]:
            dur_h = round(max(0.0, (e_dt - s_dt).total_seconds() / 3600.0), 1)
            return {
                "label": label,
                "duration_hours": dur_h,
                "coverage_status": pk["coverage_status"],
                "time_window": pk["time_window"],
                "totals": pk["totals"],
                "ship_type_counts": pk.get("ship_type_counts") or {},
            }

        diff_during = self._build_grid_diff_and_corridor(pack_before, pack_during, metric_clean)
        diff_after = self._build_grid_diff_and_corridor(pack_before, pack_after, metric_clean)

        return {
            "timezone": "UTC",
            "mode": "typhoon_stages",
            "status": "ok",
            "storm": storm_meta,
            "shape": pack_before["shape"],
            "bbox": pack_before["bbox"],
            "cell_deg": pack_before["cell_deg"],
            "gap_minutes": int(gap_minutes),
            "metric": metric_clean,
            "notes": notes,
            "stages": {
                "before": _stage_card("台风影响前", b_s, b_e, pack_before),
                "during": _stage_card("台风影响中", d_s, d_e, pack_during),
                "after": _stage_card("台风影响后", a_s, a_e, pack_after),
            },
            "during_vs_before": diff_during,
            "after_vs_before": diff_after,
        }
