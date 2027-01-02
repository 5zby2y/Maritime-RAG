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

import csv
import io
import math
import re
import threading
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

from ._duckdb_common import exec_duckdb, parse_utc_timestamp
from .ais_repo import (
    AISRepository,
    _bboxes_intersect,
    _build_circle_sql,
    _build_polygon_sql,
    _haversine_nm,
    _normalize_circle,
    _normalize_polygon,
    _parse_iso_dt,
    _point_in_polygon,
)

GRID_CACHE_SIZE = 24
FLOW_DWELL_CACHE_SIZE = 16
ALLOWED_CELL_DEGS = (0.05, 0.1, 0.25, 0.5)
MAX_TREND_BUCKETS = 744  # 31 天 × 24 小时
_SQL_PARAM_RE = re.compile(r"\$([a-zA-Z_][a-zA-Z0-9_]*)")
_METRIC_FIELD_MAP = {
    "density": "vessel_count",
    "activity_hours": "activity_hours",
    "distance_nm": "distance_nm",
    "mean_speed": "mean_speed_kn",
}
_HAVERSINE_SEG_SQL = (
    "3440.065 * 2.0 * asin(sqrt(least(1.0, "
    "pow(sin(radians(lat - prev_lat) / 2.0), 2) "
    "+ cos(radians(lat)) * cos(radians(prev_lat)) * pow(sin(radians(lon - prev_lon) / 2.0), 2))))"
)
_ANCHORED_STATUS_SQL = (
    "(status LIKE '%锚%' OR status LIKE '%系泊%' OR lower(status) LIKE '%anchor%' OR lower(status) LIKE '%moor%')"
)


def _filter_sql_params(sql: str, params: dict[str, Any]) -> dict[str, Any]:
    """仅保留 SQL 中实际引用到的 $param 键，避免 DuckDB 报多余参数异常。"""
    used = set(_SQL_PARAM_RE.findall(sql))
    return {k: v for k, v in params.items() if k in used}


def _utc_epoch(dt: datetime) -> float:
    return dt.replace(tzinfo=UTC).timestamp()


def _epoch_to_utc_str(epoch_sec: float) -> str:
    return datetime.fromtimestamp(epoch_sec, UTC).replace(tzinfo=None).isoformat(sep=" ")


def _is_anchored_status(status: str | None) -> bool:
    s = str(status or "").strip()
    low = s.lower()
    return ("锚" in s) or ("系泊" in s) or ("anchor" in low) or ("moor" in low)


def _point_on_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float, eps: float = 1e-11) -> bool:
    abx, aby = bx - ax, by - ay
    apx, apy = px - ax, py - ay
    cross = abs(abx * apy - aby * apx)
    if cross > eps * max(1.0, abs(abx) + abs(aby)):
        return False
    dot = apx * abx + apy * aby
    if dot < -eps:
        return False
    return dot <= abx * abx + aby * aby + eps


def _point_in_or_on_polygon(lon: float, lat: float, poly: Sequence[tuple[float, float]]) -> bool:
    if _point_in_polygon(lon, lat, poly):
        return True
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        if _point_on_segment(lon, lat, ax, ay, bx, by):
            return True
    return False


def _is_convex_polygon(poly: Sequence[tuple[float, float]]) -> bool:
    n = len(poly)
    if n < 3:
        return False
    sign = 0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        x2, y2 = poly[(i + 2) % n]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if abs(cross) <= 1e-12:
            continue
        cur = 1 if cross > 0 else -1
        if sign == 0:
            sign = cur
        elif cur != sign:
            return False
    return True


def _clip_segment_rect(
    lon0: float,
    lat0: float,
    lon1: float,
    lat1: float,
    bbox: tuple[float, float, float, float],
) -> list[tuple[float, float]]:
    """Liang-Barsky 精确矩形裁剪，返回线段参数 t ∈ [0, 1] 落在矩形内的区间。"""
    lo_x, lo_y, hi_x, hi_y = bbox
    dx = lon1 - lon0
    dy = lat1 - lat0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, lon0 - lo_x),
        (dx, hi_x - lon0),
        (-dy, lat0 - lo_y),
        (dy, hi_y - lat0),
    ):
        if abs(p) <= 1e-15:
            if q < -1e-12:
                return []
        else:
            r = q / p
            if p < 0:
                if r > t1 + 1e-12:
                    return []
                if r > t0:
                    t0 = r
            else:
                if r < t0 - 1e-12:
                    return []
                if r < t1:
                    t1 = r
    t0 = max(0.0, min(1.0, t0))
    t1 = max(0.0, min(1.0, t1))
    return [(t0, t1)] if t1 > t0 + 1e-12 else []


def _clip_segment_circle(
    lon0: float,
    lat0: float,
    lon1: float,
    lat1: float,
    center_lon: float,
    center_lat: float,
    radius_nm: float,
) -> list[tuple[float, float]]:
    """基于精确 Haversine 球面距离的圆形研究区线段求交，支持单侧跨界与两端在外弦切穿越。"""
    dx = lon1 - lon0
    dy = lat1 - lat0

    def _dist_diff(t: float) -> float:
        return _haversine_nm(center_lon, center_lat, lon0 + t * dx, lat0 + t * dy) - radius_nm

    d0 = _dist_diff(0.0)
    d1 = _dist_diff(1.0)
    if d0 <= 1e-9 and d1 <= 1e-9:
        return [(0.0, 1.0)]

    cos_c = max(0.05, math.cos(math.radians(center_lat)))
    ux, uy = (lon0 - center_lon) * cos_c, (lat0 - center_lat)
    vx, vy = dx * cos_c, dy
    vv = vx * vx + vy * vy
    if vv <= 1e-18:
        return [(0.0, 1.0)] if d0 <= 1e-9 else []

    t_min = max(0.0, min(1.0, -(ux * vx + uy * vy) / vv))
    dm = _dist_diff(t_min)
    if d0 > 1e-9 and d1 > 1e-9 and dm > 1e-9:
        return []

    def _bisect_root(a: float, b: float, fa_inside: bool) -> float:
        lo, hi = a, b
        for _ in range(26):
            mid = 0.5 * (lo + hi)
            in_mid = _dist_diff(mid) <= 0.0
            if in_mid == fa_inside:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    s0 = 0.0 if d0 <= 1e-9 else _bisect_root(0.0, t_min, fa_inside=False)
    s1 = 1.0 if d1 <= 1e-9 else _bisect_root(t_min, 1.0, fa_inside=True)
    return [(s0, s1)] if s1 > s0 + 1e-12 else []


def _clip_segment_polygon(
    lon0: float,
    lat0: float,
    lon1: float,
    lat1: float,
    poly: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """通用简单多边形（含凹多边形）线段精确裁剪，返回所有落在多边形内部的有序不相交参数区间 [(s0, s1), ...]。"""
    dx = lon1 - lon0
    dy = lat1 - lat0
    if abs(dx) <= 1e-15 and abs(dy) <= 1e-15:
        return [(0.0, 1.0)] if _point_in_or_on_polygon(lon0, lat0, poly) else []

    ts: list[float] = [0.0, 1.0]
    n = len(poly)
    seg_len2 = dx * dx + dy * dy
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        denom = dx * ey - dy * ex
        if abs(denom) > 1e-15:
            t = ((ax - lon0) * ey - (ay - lat0) * ex) / denom
            u = ((ax - lon0) * dy - (ay - lat0) * dx) / denom
            if -1e-11 <= t <= 1.0 + 1e-11 and -1e-11 <= u <= 1.0 + 1e-11:
                ts.append(max(0.0, min(1.0, t)))
        else:
            # 共线边：投影端点
            if abs((ax - lon0) * dy - (ay - lat0) * dx) <= 1e-11 * max(1.0, abs(dx) + abs(dy)):
                for px, py in ((ax, ay), (bx, by)):
                    t = ((px - lon0) * dx + (py - lat0) * dy) / seg_len2
                    if -1e-11 <= t <= 1.0 + 1e-11:
                        ts.append(max(0.0, min(1.0, t)))

    ts.sort()
    uniq: list[float] = [ts[0]]
    for t in ts[1:]:
        if t - uniq[-1] > 1e-11:
            uniq.append(t)

    spans: list[tuple[float, float]] = []
    for i in range(len(uniq) - 1):
        ta, tb = uniq[i], uniq[i + 1]
        if tb - ta <= 1e-12:
            continue
        tm = 0.5 * (ta + tb)
        xm, ym = lon0 + tm * dx, lat0 + tm * dy
        if _point_in_or_on_polygon(xm, ym, poly):
            if spans and abs(spans[-1][1] - ta) <= 1e-11:
                spans[-1] = (spans[-1][0], tb)
            else:
                spans.append((ta, tb))
    return spans


def clip_segment_to_region(
    lon0: float,
    lat0: float,
    lon1: float,
    lat1: float,
    shape_name: str,
    bbox: tuple[float, float, float, float],
    norm_poly: Sequence[tuple[float, float]] | None,
    norm_circle: tuple[float, float, float] | None,
) -> list[tuple[float, float]]:
    """统一将航段 [0, 1] 与矩形 / 精确球面圆 / 任意多边形（含凹多边形）求交，返回区内参数子区间列表。"""
    if (
        max(lon0, lon1) < bbox[0] - 1e-9
        or min(lon0, lon1) > bbox[2] + 1e-9
        or max(lat0, lat1) < bbox[1] - 1e-9
        or min(lat0, lat1) > bbox[3] + 1e-9
    ):
        return []
    if shape_name == "polygon" and norm_poly is not None:
        return _clip_segment_polygon(lon0, lat0, lon1, lat1, norm_poly)
    if shape_name == "circle" and norm_circle is not None:
        return _clip_segment_circle(lon0, lat0, lon1, lat1, norm_circle[0], norm_circle[1], norm_circle[2])
    return _clip_segment_rect(lon0, lat0, lon1, lat1, bbox)


def slice_interval_by_utc_bucket(
    t0_sec: float,
    t1_sec: float,
    step_sec: int,
) -> list[tuple[int, float, float]]:
    """按 UTC 整点（3600s）或 UTC 午夜（86400s）切分时间区间，返回 [(bucket_epoch_sec, sub_t0, sub_t1), ...]。"""
    if t1_sec <= t0_sec + 1e-9:
        return []
    out: list[tuple[int, float, float]] = []
    cur = t0_sec
    while cur < t1_sec - 1e-9:
        b_start = int(math.floor(cur / step_sec)) * step_sec
        nxt = min(t1_sec, float(b_start + step_sec))
        if nxt > cur + 1e-9:
            out.append((b_start, cur, nxt))
        cur = nxt
    return out


def _intersect_spans(
    spans: Sequence[tuple[float, float]],
    w0: float,
    w1: float,
) -> list[tuple[float, float]]:
    if w1 <= w0 + 1e-12:
        return []
    out: list[tuple[float, float]] = []
    for s0, s1 in spans:
        a = max(s0, w0)
        b = min(s1, w1)
        if b > a + 1e-12:
            out.append((a, b))
    return out


def _effective_overlap_hours(
    t_start: datetime,
    t_end: datetime,
    ds_min: datetime | None,
    ds_max: datetime | None,
) -> float:
    req = max(0.0, (t_end - t_start).total_seconds() / 3600.0)
    if ds_min is None or ds_max is None:
        return round(req, 2)
    eff_s = max(t_start, ds_min)
    eff_e = min(t_end, ds_max)
    if eff_e <= eff_s:
        return 0.0
    return round((eff_e - eff_s).total_seconds() / 3600.0, 2)


def _uncomparable_diff(metric: str, reason: str) -> dict[str, Any]:
    return {
        "comparable": False,
        "incomparable_reason": reason,
        "metric": metric,
        "kpi_deltas": {
            "vessels_delta": None,
            "vessels_pct": None,
            "activity_hours_delta": None,
            "activity_hours_pct": None,
            "distance_nm_delta": None,
            "distance_nm_pct": None,
            "mean_speed_delta": None,
        },
        "delta_stats": {
            "max_abs": 0.0,
            "p95_abs": 0.0,
            "increased_cells": 0,
            "decreased_cells": 0,
            "unchanged_cells": 0,
        },
        "delta_cells": [],
        "corridor_shift": {
            "centroid": None,
            "lon_profile": [],
            "lat_profile": [],
            "top_increased_cells": [],
            "top_decreased_cells": [],
        },
    }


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


def _normalize_grid_metric(metric: str | None) -> str:
    clean = (metric or "density").strip().lower()
    if clean not in _METRIC_FIELD_MAP:
        raise ValueError("metric 必须是 density、activity_hours、distance_nm 或 mean_speed")
    return clean


def _build_halo_row_filter(
    params: dict[str, Any],
    *,
    ship_types: Sequence[str] | None,
    statuses: Sequence[str] | None,
    min_speed: float | None,
    max_speed: float | None,
) -> tuple[list[str], str]:
    """返回 (静态船型 WHERE 条件列表, 行级动态筛选 SQL 布尔表达式)。
    航速与状态筛选在 lag() 之后判定，避免中间慢速报文被预过滤导致跨缺口误连。"""
    static_conds: list[str] = []
    norm_types = sorted({s.strip().lower() for s in (ship_types or []) if s and s.strip()})
    if norm_types:
        if "unknown" in norm_types:
            static_conds.append(
                "list_contains($ship_types, lower(coalesce(nullif(trim(CAST(ship_class AS VARCHAR)), ''), 'unknown')))"
            )
        else:
            static_conds.append("list_contains($ship_types, lower(ship_class))")
        params["ship_types"] = norm_types

    dyn_parts: list[str] = []
    norm_statuses = sorted({s.strip() for s in (statuses or []) if s and s.strip()})
    if norm_statuses:
        dyn_parts.append("list_contains($statuses, status)")
        params["statuses"] = norm_statuses
    if min_speed is not None:
        dyn_parts.append("(speed IS NOT NULL AND speed >= $min_speed)")
        params["min_speed"] = float(min_speed)
    if max_speed is not None:
        dyn_parts.append("(speed IS NOT NULL AND speed <= $max_speed)")
        params["max_speed"] = float(max_speed)

    dyn_expr = " AND ".join(dyn_parts) if dyn_parts else "TRUE"
    return static_conds, dyn_expr


def _empty_grid_pack(
    *,
    dataset: str,
    coverage_status: str,
    shape: str,
    bbox: list[float],
    cell_deg: float,
    gap_minutes: int,
    start_str: str,
    end_str: str,
    requested_hours: float = 0.0,
    effective_hours: float = 0.0,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "timezone": "UTC",
        "coverage_status": coverage_status,
        "shape": shape,
        "bbox": bbox,
        "cell_deg": cell_deg,
        "gap_minutes": int(gap_minutes),
        "requested_hours": round(requested_hours, 2),
        "effective_hours": round(effective_hours, 2),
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
        self._flow_dwell_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._trend_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._cache_lock = threading.Lock()

    @staticmethod
    def _build_halo_cte(
        *,
        table: str,
        shape_name: str,
        bbox: tuple[float, float, float, float],
        norm_poly: list[tuple[float, float]] | None,
        norm_circle: tuple[float, float, float] | None,
        t_start: datetime,
        t_end: datetime,
        gap_minutes: int,
        ship_types: Sequence[str] | None,
        statuses: Sequence[str] | None,
        min_speed: float | None,
        max_speed: float | None,
        cell_deg: float | None = None,
        trunc_unit: str | None = None,
        include_status: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        """构造统一时空缓冲带 CTE：在任何空间/时间/航速裁剪前先按 MMSI 完整排序做 lag()，彻底杜绝区外点被丢弃后误连。"""
        lo_lon, lo_lat, hi_lon, hi_lat = bbox
        halo_deg = min(3.5, max(0.35, (gap_minutes / 60.0) * 0.55))
        halo_start = (t_start - timedelta(minutes=gap_minutes)).isoformat(sep=" ")
        halo_end = (t_end + timedelta(minutes=gap_minutes)).isoformat(sep=" ")
        start_str = t_start.isoformat(sep=" ")
        end_str = t_end.isoformat(sep=" ")

        params: dict[str, Any] = {
            "halo_min_lon": max(-180.0, lo_lon - halo_deg),
            "halo_max_lon": min(180.0, hi_lon + halo_deg),
            "halo_min_lat": max(-90.0, lo_lat - halo_deg),
            "halo_max_lat": min(90.0, hi_lat + halo_deg),
            "area_min_lon": lo_lon,
            "area_max_lon": hi_lon,
            "area_min_lat": lo_lat,
            "area_max_lat": hi_lat,
            "halo_start": halo_start,
            "halo_end": halo_end,
            "win_start": start_str,
            "win_end": end_str,
            "gap_sec": float(gap_minutes * 60),
        }
        if cell_deg is not None:
            params["cell_deg"] = float(cell_deg)

        static_conds, dyn_expr = _build_halo_row_filter(
            params,
            ship_types=ship_types,
            statuses=statuses,
            min_speed=min_speed,
            max_speed=max_speed,
        )
        where_parts = [
            "lon IS NOT NULL AND lat IS NOT NULL",
            "lon BETWEEN $halo_min_lon AND $halo_max_lon",
            "lat BETWEEN $halo_min_lat AND $halo_max_lat",
            "updatetime >= CAST($halo_start AS TIMESTAMP)",
            "updatetime <= CAST($halo_end AS TIMESTAMP)",
            *static_conds,
        ]
        in_area_expr = _build_in_area_expr(shape_name, norm_poly, norm_circle)

        need_status = include_status or bool(statuses)
        extra_halo_cols = ""
        extra_seg_cols = ""
        if need_status:
            extra_halo_cols += ",\n                    coalesce(nullif(trim(CAST(status AS VARCHAR)), ''), '未知') AS status"
            extra_seg_cols += ",\n                    lag(status) OVER w AS prev_status"
        if cell_deg is not None:
            extra_halo_cols += (
                ",\n                    CAST(floor(CAST(lon AS DOUBLE) / $cell_deg) AS BIGINT) AS gx"
                ",\n                    CAST(floor(CAST(lat AS DOUBLE) / $cell_deg) AS BIGINT) AS gy"
            )
            extra_seg_cols += (
                ",\n                    lag(gx) OVER w AS prev_gx"
                ",\n                    lag(gy) OVER w AS prev_gy"
            )
        if trunc_unit is not None:
            extra_halo_cols += f",\n                    date_trunc('{trunc_unit}', updatetime) AS bucket_time"
            extra_seg_cols += ",\n                    lag(bucket_time) OVER w AS prev_bucket"

        cte_sql = f"""
            WITH _halo AS (
                SELECT
                    mmsi,
                    updatetime,
                    epoch(updatetime) AS t_epoch,
                    CAST(lon AS DOUBLE) AS lon,
                    CAST(lat AS DOUBLE) AS lat,
                    CAST(speed AS DOUBLE) AS speed,
                    coalesce(nullif(trim(CAST(ship_class AS VARCHAR)), ''), 'Unknown') AS ship_class,
                    CASE WHEN {in_area_expr} THEN 1 ELSE 0 END AS in_area,
                    CASE WHEN updatetime >= CAST($win_start AS TIMESTAMP) AND updatetime <= CAST($win_end AS TIMESTAMP) THEN 1 ELSE 0 END AS in_time,
                    CASE WHEN ({dyn_expr}) THEN 1 ELSE 0 END AS passes_row
                    {extra_halo_cols}
                FROM {table}
                WHERE {' AND '.join(where_parts)}
            ),
            _seg AS (
                SELECT
                    *,
                    lag(updatetime) OVER w AS prev_t,
                    lag(t_epoch) OVER w AS prev_epoch,
                    lag(lon) OVER w AS prev_lon,
                    lag(lat) OVER w AS prev_lat,
                    lag(speed) OVER w AS prev_speed,
                    lag(in_area) OVER w AS prev_in,
                    lag(in_time) OVER w AS prev_in_time,
                    lag(passes_row) OVER w AS prev_passes
                    {extra_seg_cols}
                FROM _halo
                WINDOW w AS (PARTITION BY mmsi ORDER BY updatetime ASC, lon ASC, lat ASC)
            ),
            _eval AS (
                SELECT
                    *,
                    CASE WHEN prev_epoch IS NOT NULL THEN t_epoch - prev_epoch END AS dt_sec,
                    CASE
                        WHEN prev_epoch IS NOT NULL AND (t_epoch - prev_epoch) > 0 AND (t_epoch - prev_epoch) <= $gap_sec
                             AND prev_lon IS NOT NULL AND prev_lat IS NOT NULL
                        THEN {_HAVERSINE_SEG_SQL}
                        ELSE 0.0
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
        return cte_sql, params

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
            if min_lon is None or min_lat is None or max_lon is None or max_lat is None:
                raise ValueError("min_lon/min_lat/max_lon/max_lat 必须同时提供或同时省略")
            lo_lon, hi_lon = float(min_lon), float(max_lon)
            lo_lat, hi_lat = float(min_lat), float(max_lat)
            if not (-180 <= lo_lon < hi_lon <= 180 and -90 <= lo_lat < hi_lat <= 90):
                raise ValueError("经纬度边界框不合法（需满足 min < max 且在有效经纬度范围内）")
            return "rectangle", (lo_lon, lo_lat, hi_lon, hi_lat), None, None
        if data_bbox and len(data_bbox) == 4:
            return "rectangle", (float(data_bbox[0]), float(data_bbox[1]), float(data_bbox[2]), float(data_bbox[3])), None, None
        return "rectangle", (114.0, 12.0, 134.0, 29.0), None, None

    @staticmethod
    def _extract_grid_pack_from_mat(
        conn: Any,
        *,
        dataset: str,
        shape_name: str,
        bbox: tuple[float, float, float, float],
        rounded_bbox: list[float],
        norm_poly: list[tuple[float, float]] | None,
        norm_circle: tuple[float, float, float] | None,
        shape_is_convex: bool,
        c_deg: float,
        gap_minutes: int,
        t_start: datetime,
        t_end: datetime,
        req_hours: float,
        eff_hours: float,
        use_window_filter: bool,
    ) -> dict[str, Any]:
        """从已物化的 `_eval_mat` 临时表抽取单个时间窗的网格统计包（将 gap 折叠进 same 查询并直接读取元组，零重复扫表）。"""
        start_str = t_start.isoformat(sep=" ")
        end_str = t_end.isoformat(sep=" ")
        t_start_ep = _utc_epoch(t_start)
        t_end_ep = _utc_epoch(t_end)
        lo_lon, lo_lat, hi_lon, hi_lat = bbox

        if use_window_filter:
            in_t_expr = "(updatetime >= CAST($win_start AS TIMESTAMP) AND updatetime <= CAST($win_end AS TIMESTAMP))"
            prev_in_t_expr = "(prev_t >= CAST($win_start AS TIMESTAMP) AND prev_t <= CAST($win_end AS TIMESTAMP))"
        else:
            in_t_expr = "(in_time = 1)"
            prev_in_t_expr = "(prev_in_time = 1)"

        interior_cond = (
            f"dt_sec > 0 AND dt_sec <= $gap_sec AND passes_row = 1 AND prev_passes = 1 "
            f"AND prev_in = 1 AND in_area = 1 AND {prev_in_t_expr} AND {in_t_expr} "
            f"AND prev_gx = gx AND prev_gy = gy"
            if shape_is_convex
            else "FALSE"
        )
        gap_cond = (
            f"in_area = 1 AND {in_t_expr} AND prev_in = 1 AND {prev_in_t_expr} "
            f"AND passes_row = 1 AND prev_passes = 1 AND dt_sec > $gap_sec"
        )
        cross_cond = (
            "dt_sec > 0 AND dt_sec <= $gap_sec AND passes_row = 1 AND prev_passes = 1 "
            "AND (prev_in = 1 OR in_area = 1 OR ("
            "  least(lon, prev_lon) <= $area_max_lon AND greatest(lon, prev_lon) >= $area_min_lon "
            "  AND least(lat, prev_lat) <= $area_max_lat AND greatest(lat, prev_lat) >= $area_min_lat"
            ")) "
            "AND prev_t <= CAST($win_end AS TIMESTAMP) AND updatetime >= CAST($win_start AS TIMESTAMP)"
            + (
                f" AND NOT (prev_in = 1 AND in_area = 1 AND {prev_in_t_expr} AND {in_t_expr} AND prev_gx = gx AND prev_gy = gy)"
                if shape_is_convex
                else ""
            )
        )

        q_params: dict[str, Any] = {
            "gap_sec": float(gap_minutes * 60),
            "area_min_lon": lo_lon,
            "area_max_lon": hi_lon,
            "area_min_lat": lo_lat,
            "area_max_lat": hi_lat,
            "win_start": start_str,
            "win_end": end_str,
        }

        same_sql = f"""
            SELECT
                gx, gy, mmsi,
                arg_max(ship_class, updatetime),
                count(*),
                min(updatetime),
                max(updatetime),
                sum(CASE WHEN {interior_cond} THEN dt_sec ELSE 0.0 END) / 3600.0,
                sum(CASE WHEN {interior_cond} THEN coalesce(dist_nm, 0.0) ELSE 0.0 END),
                sum(CASE WHEN {interior_cond} AND seg_speed IS NOT NULL THEN seg_speed * (dt_sec / 3600.0) ELSE 0.0 END),
                sum(CASE WHEN {interior_cond} AND seg_speed IS NOT NULL THEN (dt_sec / 3600.0) ELSE 0.0 END),
                sum(CASE WHEN {interior_cond} AND seg_speed IS NOT NULL THEN 1 ELSE 0 END),
                sum(CASE WHEN {gap_cond} THEN dt_sec ELSE 0.0 END) / 3600.0,
                sum(CASE WHEN {gap_cond} THEN 1 ELSE 0 END)
            FROM _eval_mat
            WHERE in_area = 1 AND {in_t_expr} AND passes_row = 1
            GROUP BY gx, gy, mmsi
        """
        same_rows = conn.execute(same_sql, _filter_sql_params(same_sql, q_params)).fetchall()

        cross_sql = f"""
            SELECT
                mmsi, ship_class, t_epoch, prev_epoch,
                prev_lon, prev_lat, lon, lat,
                dt_sec, dist_nm, seg_speed,
                prev_in, in_area,
                CASE WHEN {prev_in_t_expr} THEN 1 ELSE 0 END,
                CASE WHEN {in_t_expr} THEN 1 ELSE 0 END
            FROM _eval_mat
            WHERE {cross_cond}
        """
        cross_rows = conn.execute(cross_sql, _filter_sql_params(cross_sql, q_params)).fetchall()

        cell_vessels: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}

        def _fmt_ts(val: Any) -> str | None:
            if val is None:
                return None
            if isinstance(val, datetime):
                return val.isoformat(sep=" ")
            return str(val)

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

        excluded_gap_hours = 0.0
        excluded_gap_count = 0
        for r in same_rows:
            gx, gy = int(r[0]), int(r[1])
            mmsi_s = str(r[2])
            sc = _normalize_ship_class(r[3])
            ent = _ensure_entry(gx, gy, mmsi_s, sc, _fmt_ts(r[5]), _fmt_ts(r[6]))
            ent["point_count"] += int(r[4] or 0)
            ent["activity_hours"] += float(r[7] or 0.0)
            ent["distance_nm"] += float(r[8] or 0.0)
            ent["spd_hours"] += float(r[9] or 0.0)
            ent["spd_valid_hours"] += float(r[10] or 0.0)
            ent["spd_samples"] += int(r[11] or 0)
            excluded_gap_hours += float(r[12] or 0.0)
            excluded_gap_count += int(r[13] or 0)

        for cr in cross_rows:
            dt_sec = float(cr[8])
            if dt_sec <= 0:
                continue
            t0_ep = float(cr[3])
            p0_lon, p0_lat = float(cr[4]), float(cr[5])
            p1_lon, p1_lat = float(cr[6]), float(cr[7])
            if shape_is_convex and cr[11] == 1 and cr[12] == 1 and cr[13] == 1 and cr[14] == 1:
                clipped: list[tuple[float, float]] = [(0.0, 1.0)]
            else:
                w0 = max(0.0, (t_start_ep - t0_ep) / dt_sec)
                w1 = min(1.0, (t_end_ep - t0_ep) / dt_sec)
                if w1 <= w0 + 1e-12:
                    continue
                reg_spans = clip_segment_to_region(p0_lon, p0_lat, p1_lon, p1_lat, shape_name, bbox, norm_poly, norm_circle)
                clipped = _intersect_spans(reg_spans, w0, w1)
                if not clipped:
                    continue

            mmsi_s = str(cr[0])
            sc = _normalize_ship_class(cr[1])
            dt_h = dt_sec / 3600.0
            dist_nm = float(cr[9] or 0.0)
            seg_spd = cr[10]
            dx, dy = p1_lon - p0_lon, p1_lat - p0_lat

            for a, b in clipped:
                span_frac = b - a
                sub_lon0, sub_lat0 = p0_lon + a * dx, p0_lat + a * dy
                sub_lon1, sub_lat1 = p0_lon + b * dx, p0_lat + b * dy
                sub_t0_s = _epoch_to_utc_str(t0_ep + a * dt_sec)
                sub_t1_s = _epoch_to_utc_str(t0_ep + b * dt_sec)
                parts = traverse_grid_segment(sub_lon0, sub_lat0, sub_lon1, sub_lat1, c_deg)
                for cgx, cgy, frac in parts:
                    ent = _ensure_entry(cgx, cgy, mmsi_s, sc, sub_t0_s, sub_t1_s)
                    dh = dt_h * span_frac * frac
                    ent["activity_hours"] += dh
                    ent["distance_nm"] += dist_nm * span_frac * frac
                    if seg_spd is not None:
                        ent["spd_hours"] += float(seg_spd) * dh
                        ent["spd_valid_hours"] += dh
                        ent["spd_samples"] += 1

        cells_by_key: dict[tuple[int, int], dict[str, Any]] = {}
        cell_vessels_by_key: dict[tuple[int, int], list[dict[str, Any]]] = {}
        global_mmsi_class: dict[str, str] = {}
        total_act_hours = 0.0
        total_dist_nm = 0.0
        total_spd_h = 0.0
        total_spd_vh = 0.0

        for (gx, gy), ship_map in cell_vessels.items():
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

        return {
            "dataset": dataset,
            "timezone": "UTC",
            "coverage_status": "covered",
            "shape": shape_name,
            "bbox": rounded_bbox,
            "cell_deg": c_deg,
            "gap_minutes": int(gap_minutes),
            "requested_hours": req_hours,
            "effective_hours": eff_hours,
            "time_window": {"start_time": start_str, "end_time": end_str},
            "totals": {
                "total_vessels": len(global_mmsi_class),
                "total_cells": len(cells_by_key),
                "total_activity_hours": round(total_act_hours, 3),
                "total_distance_nm": round(total_dist_nm, 3),
                "weighted_mean_speed_kn": global_mean_spd,
                "excluded_gap_hours": round(excluded_gap_hours, 3),
                "excluded_gap_count": excluded_gap_count,
            },
            "ship_type_counts": global_sc_counts,
            "cells_by_key": cells_by_key,
            "cell_vessels_by_key": cell_vessels_by_key,
        }

    def _compute_or_get_grids_batch(
        self,
        *,
        windows: Sequence[tuple[str | None, str | None]],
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
    ) -> list[dict[str, Any]]:
        """批量计算同海域多个 UTC 时间窗的网格包：相邻窗（如台风前/中/后三阶段）合并为单次 Parquet 扫描 + 临时表物化，速度提升 3-4 倍且数值严格一致。"""
        c_deg = _normalize_cell_deg(cell_deg)
        if not 5 <= gap_minutes <= 360:
            raise ValueError("gap_minutes 必须在 5 到 360 分钟之间")

        meta = self._ais.get_coverage_meta(dataset=dataset)
        data_bbox = meta.get("bbox")
        t_range = meta.get("time_range") or {}
        ds_min_dt = _parse_iso_dt(t_range.get("min_time"))
        ds_max_dt = _parse_iso_dt(t_range.get("max_time"))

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
        rounded_bbox = [round(lo_lon, 4), round(lo_lat, 4), round(hi_lon, 4), round(hi_lat, 4)]

        spatial_covered = True
        if data_bbox is not None:
            d_tuple = (float(data_bbox[0]), float(data_bbox[1]), float(data_bbox[2]), float(data_bbox[3]))
            if not _bboxes_intersect(bbox, d_tuple):
                spatial_covered = False

        norm_types = tuple(sorted({s.strip().lower() for s in (ship_types or []) if s and s.strip()}))
        norm_statuses = tuple(sorted({s.strip() for s in (statuses or []) if s and s.strip()}))
        poly_key = tuple((round(p[0], 5), round(p[1], 5)) for p in norm_poly) if norm_poly else None
        circ_key = tuple(round(x, 5) for x in norm_circle) if norm_circle else None

        results: list[dict[str, Any] | None] = [None] * len(windows)
        pending: list[tuple[int, datetime, datetime, float, float, tuple[Any, ...]]] = []

        for idx, (s_raw, e_raw) in enumerate(windows):
            t_end = parse_utc_timestamp(e_raw, "end_time") if e_raw else ds_max_dt
            if t_end is None:
                raise ValueError("AIS 数据集中没有有效时间记录")
            t_start = parse_utc_timestamp(s_raw, "start_time") if s_raw else (t_end - timedelta(hours=24))
            if t_start is None:
                raise ValueError("start_time 无效")
            if t_start > t_end:
                raise ValueError("start_time 不能晚于 end_time")

            cov = "covered" if spatial_covered else "outside_coverage"
            if ds_min_dt and ds_max_dt and (t_end < ds_min_dt or t_start > ds_max_dt):
                cov = "outside_time_range"

            start_str = t_start.isoformat(sep=" ")
            end_str = t_end.isoformat(sep=" ")
            req_hours = round(max(0.0, (t_end - t_start).total_seconds() / 3600.0), 2)
            eff_hours = _effective_overlap_hours(t_start, t_end, ds_min_dt, ds_max_dt)

            if cov != "covered":
                results[idx] = _empty_grid_pack(
                    dataset=dataset,
                    coverage_status=cov,
                    shape=shape_name,
                    bbox=rounded_bbox,
                    cell_deg=c_deg,
                    gap_minutes=gap_minutes,
                    start_str=start_str,
                    end_str=end_str,
                    requested_hours=req_hours,
                    effective_hours=0.0,
                )
                continue

            cache_key = (
                dataset,
                start_str,
                end_str,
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
                    results[idx] = cached
                    continue
            pending.append((idx, t_start, t_end, req_hours, eff_hours, cache_key))

        if not pending:
            return [r for r in results if r is not None]

        shape_is_convex = shape_name != "polygon" or (norm_poly is not None and _is_convex_polygon(norm_poly))

        def _store_cache(ck: tuple[Any, ...], pk: dict[str, Any]) -> None:
            with self._cache_lock:
                self._grid_cache[ck] = pk
                self._grid_cache.move_to_end(ck)
                while len(self._grid_cache) > GRID_CACHE_SIZE:
                    self._grid_cache.popitem(last=False)

        def _run_group(group: list[tuple[int, datetime, datetime, float, float, tuple[Any, ...]]]) -> None:
            span_start = min(item[1] for item in group)
            span_end = max(item[2] for item in group)
            multi = len(group) > 1
            with self._ais._readonly_conn() as (conn, datasets):
                table = self._ais._pick_dataset(dataset, datasets).name
                cte_sql, params = self._build_halo_cte(
                    table=table,
                    shape_name=shape_name,
                    bbox=bbox,
                    norm_poly=norm_poly,
                    norm_circle=norm_circle,
                    t_start=span_start,
                    t_end=span_end,
                    gap_minutes=gap_minutes,
                    ship_types=norm_types,
                    statuses=norm_statuses,
                    min_speed=min_speed,
                    max_speed=max_speed,
                    cell_deg=c_deg,
                    include_status=False,
                )
                mat_sql = f"CREATE TEMP TABLE _eval_mat AS {cte_sql} SELECT * FROM _eval"
                conn.execute(mat_sql, _filter_sql_params(mat_sql, params))
                for idx, t_start, t_end, req_hours, eff_hours, cache_key in group:
                    pack = self._extract_grid_pack_from_mat(
                        conn,
                        dataset=dataset,
                        shape_name=shape_name,
                        bbox=bbox,
                        rounded_bbox=rounded_bbox,
                        norm_poly=norm_poly,
                        norm_circle=norm_circle,
                        shape_is_convex=shape_is_convex,
                        c_deg=c_deg,
                        gap_minutes=gap_minutes,
                        t_start=t_start,
                        t_end=t_end,
                        req_hours=req_hours,
                        eff_hours=eff_hours,
                        use_window_filter=multi,
                    )
                    results[idx] = pack
                    _store_cache(cache_key, pack)

        if len(pending) == 1:
            _run_group(pending)
        else:
            span_total_s = (max(x[2] for x in pending) - min(x[1] for x in pending)).total_seconds()
            sum_dur_s = sum((x[2] - x[1]).total_seconds() for x in pending)
            # 相邻或间隔 ≤ 72h 的多时间窗合并为单次 Parquet 扫描；大跨度远期对比则并发分扫避免扫空档期
            if span_total_s <= sum_dur_s + 72 * 3600:
                _run_group(pending)
            else:
                with ThreadPoolExecutor(max_workers=min(3, len(pending))) as pool:
                    list(pool.map(lambda item: _run_group([item]), pending))

        return [r for r in results if r is not None]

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
        return self._compute_or_get_grids_batch(
            windows=[(start_time, end_time)],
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
        )[0]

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
        metric_clean = _normalize_grid_metric(metric)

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

        val_field = _METRIC_FIELD_MAP[metric_clean]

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
        step_sec = 3600 if b_clean == "hour" else 86400
        trunc_unit = "hour" if b_clean == "hour" else "day"

        cache_key = (
            dataset,
            b_clean,
            start_str,
            end_str,
            shape_name,
            tuple(round(x, 5) for x in bbox),
            tuple((round(x, 5), round(y, 5)) for x, y in norm_poly) if norm_poly else None,
            tuple(round(x, 5) for x in norm_circle) if norm_circle else None,
            tuple(sorted(str(s) for s in (ship_types or []))),
            tuple(sorted(str(s) for s in (statuses or []))),
            min_speed,
            max_speed,
            gap_minutes,
        )
        with self._cache_lock:
            cached_trend = self._trend_cache.get(cache_key)
            if cached_trend is not None:
                self._trend_cache.move_to_end(cache_key)
                return cached_trend

        # 精确内部浮点累加器（按 UTC 桶边界与真实研究区同步裁剪）
        bucket_acc: dict[str, dict[str, Any]] = {}

        def _ensure_bucket(bk: str) -> dict[str, Any]:
            acc = bucket_acc.get(bk)
            if acc is None:
                acc = {
                    "mmsis": set(),
                    "point_count": 0,
                    "activity_hours": 0.0,
                    "distance_nm": 0.0,
                    "spd_hours": 0.0,
                    "spd_valid_hours": 0.0,
                    "pt_spd_sum": 0.0,
                    "pt_spd_cnt": 0,
                }
                bucket_acc[bk] = acc
            return acc

        if spatial_covered and ds_min_dt and ds_max_dt and not (t_end < ds_min_dt or t_start > ds_max_dt):
            shape_is_convex = shape_name != "polygon" or (norm_poly is not None and _is_convex_polygon(norm_poly))
            t_start_ep = _utc_epoch(t_start)
            t_end_ep = _utc_epoch(t_end)
            interior_cond = (
                "dt_sec > 0 AND dt_sec <= $gap_sec AND passes_row = 1 AND prev_passes = 1 "
                "AND prev_in = 1 AND in_area = 1 AND prev_in_time = 1 AND in_time = 1 "
                "AND prev_bucket = bucket_time"
                if shape_is_convex
                else "FALSE"
            )
            cross_cond = (
                "dt_sec > 0 AND dt_sec <= $gap_sec AND passes_row = 1 AND prev_passes = 1 "
                "AND (prev_in = 1 OR in_area = 1 OR ("
                "  least(lon, prev_lon) <= $area_max_lon AND greatest(lon, prev_lon) >= $area_min_lon "
                "  AND least(lat, prev_lat) <= $area_max_lat AND greatest(lat, prev_lat) >= $area_min_lat"
                ")) "
                "AND (prev_in_time = 1 OR in_time = 1 OR (prev_t <= CAST($win_end AS TIMESTAMP) AND updatetime >= CAST($win_start AS TIMESTAMP)))"
                + (
                    " AND NOT (prev_in = 1 AND in_area = 1 AND prev_in_time = 1 AND in_time = 1 AND prev_bucket = bucket_time)"
                    if shape_is_convex
                    else ""
                )
            )

            span_days = max(0.0, (t_end - t_start).total_seconds() / 86400.0)
            query_timeout = 55.0 if span_days > 5.0 else 25.0
            with self._ais._readonly_conn(timeout_seconds=query_timeout) as (conn, datasets):
                table = self._ais._pick_dataset(dataset, datasets).name
                cte_sql, params = self._build_halo_cte(
                    table=table,
                    shape_name=shape_name,
                    bbox=bbox,
                    norm_poly=norm_poly,
                    norm_circle=norm_circle,
                    t_start=t_start,
                    t_end=t_end,
                    gap_minutes=gap_minutes,
                    ship_types=ship_types,
                    statuses=statuses,
                    min_speed=min_speed,
                    max_speed=max_speed,
                    trunc_unit=trunc_unit,
                    include_status=False,
                )

                # 仅物化趋势统计所需的精简列，显著降低长时段（15~31天）内存占用与耗时
                mat_sql = f"""
                    CREATE TEMP TABLE _eval_mat AS
                    {cte_sql}
                    SELECT
                        mmsi, t_epoch, prev_epoch,
                        lon, lat, prev_lon, prev_lat,
                        speed, dt_sec, dist_nm, seg_speed,
                        in_area, prev_in, in_time, prev_in_time,
                        passes_row, prev_passes,
                        bucket_time, prev_bucket, updatetime, prev_t
                    FROM _eval
                    WHERE (in_area = 1 AND in_time = 1 AND passes_row = 1)
                       OR ({cross_cond})
                """
                conn.execute(mat_sql, _filter_sql_params(mat_sql, params))

                same_sql = f"""
                    SELECT
                        bucket_time,
                        list(DISTINCT mmsi) AS mmsis,
                        count(*) AS point_count,
                        sum(CASE WHEN {interior_cond} THEN dt_sec ELSE 0.0 END) / 3600.0 AS same_hours,
                        sum(CASE WHEN {interior_cond} THEN coalesce(dist_nm, 0.0) ELSE 0.0 END) AS same_dist_nm,
                        sum(CASE WHEN {interior_cond} AND seg_speed IS NOT NULL THEN seg_speed * (dt_sec / 3600.0) ELSE 0.0 END) AS same_spd_hours,
                        sum(CASE WHEN {interior_cond} AND seg_speed IS NOT NULL THEN (dt_sec / 3600.0) ELSE 0.0 END) AS same_spd_valid_hours,
                        sum(CASE WHEN speed IS NOT NULL THEN speed ELSE 0.0 END) AS pt_spd_sum,
                        sum(CASE WHEN speed IS NOT NULL THEN 1 ELSE 0 END) AS pt_spd_cnt
                    FROM _eval_mat
                    WHERE in_area = 1 AND in_time = 1 AND passes_row = 1
                    GROUP BY bucket_time
                    ORDER BY bucket_time ASC
                """
                same_rows = exec_duckdb(conn, same_sql, _filter_sql_params(same_sql, params))

                cross_sql = f"""
                    SELECT
                        mmsi, t_epoch, prev_epoch,
                        prev_lon, prev_lat, lon, lat,
                        dt_sec, dist_nm, seg_speed
                    FROM _eval_mat
                    WHERE {cross_cond}
                """
                cross_rows = exec_duckdb(conn, cross_sql, _filter_sql_params(cross_sql, params))

            for r in same_rows:
                bk = str(r.get("bucket_time") or "")[:19]
                if not bk:
                    continue
                acc = _ensure_bucket(bk)
                for m in r.get("mmsis") or []:
                    acc["mmsis"].add(str(m))
                acc["point_count"] += int(r.get("point_count") or 0)
                acc["activity_hours"] += float(r.get("same_hours") or 0.0)
                acc["distance_nm"] += float(r.get("same_dist_nm") or 0.0)
                acc["spd_hours"] += float(r.get("same_spd_hours") or 0.0)
                acc["spd_valid_hours"] += float(r.get("same_spd_valid_hours") or 0.0)
                acc["pt_spd_sum"] += float(r.get("pt_spd_sum") or 0.0)
                acc["pt_spd_cnt"] += int(r.get("pt_spd_cnt") or 0)

            for cr in cross_rows:
                dt_sec = float(cr["dt_sec"])
                if dt_sec <= 0:
                    continue
                t0_ep = float(cr["prev_epoch"])
                w0 = max(0.0, (t_start_ep - t0_ep) / dt_sec)
                w1 = min(1.0, (t_end_ep - t0_ep) / dt_sec)
                if w1 <= w0 + 1e-12:
                    continue
                reg_spans = clip_segment_to_region(
                    float(cr["prev_lon"]),
                    float(cr["prev_lat"]),
                    float(cr["lon"]),
                    float(cr["lat"]),
                    shape_name,
                    bbox,
                    norm_poly,
                    norm_circle,
                )
                clipped = _intersect_spans(reg_spans, w0, w1)
                if not clipped:
                    continue
                ms = str(cr["mmsi"])
                dist_nm = float(cr.get("dist_nm") or 0.0)
                seg_spd = cr.get("seg_speed")
                for a, b in clipped:
                    sub_t0 = t0_ep + a * dt_sec
                    sub_t1 = t0_ep + b * dt_sec
                    for b_ep, st0, st1 in slice_interval_by_utc_bucket(sub_t0, sub_t1, step_sec):
                        bk = _epoch_to_utc_str(float(b_ep))
                        acc = _ensure_bucket(bk)
                        acc["mmsis"].add(ms)
                        frac_full = (st1 - st0) / dt_sec
                        dh = (st1 - st0) / 3600.0
                        acc["activity_hours"] += dh
                        acc["distance_nm"] += dist_nm * frac_full
                        if seg_spd is not None:
                            acc["spd_hours"] += float(seg_spd) * dh
                            acc["spd_valid_hours"] += dh

        buckets_out: list[dict[str, Any]] = []
        covered_buckets = 0
        no_data_buckets = 0
        zero_buckets = 0
        raw_total_hours = 0.0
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
            hit = bucket_acc.get(b_key)
            if not hit or len(hit["mmsis"]) == 0:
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
                raw_total_hours += hit["activity_hours"]
                if hit["spd_valid_hours"] > 1e-9:
                    mean_spd = round(hit["spd_hours"] / hit["spd_valid_hours"], 2)
                elif hit["pt_spd_cnt"] > 0:
                    mean_spd = round(hit["pt_spd_sum"] / hit["pt_spd_cnt"], 2)
                else:
                    mean_spd = None
                buckets_out.append(
                    {
                        "bucket_time": b_key,
                        "data_status": "ok",
                        "vessel_count": len(hit["mmsis"]),
                        "point_count": int(hit["point_count"]),
                        "activity_hours": round(hit["activity_hours"], 3),
                        "distance_nm": round(hit["distance_nm"], 3),
                        "mean_speed_kn": mean_spd,
                    }
                )

        result = {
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
                "total_activity_hours": round(raw_total_hours, 3),
            },
            "buckets": buckets_out,
        }
        with self._cache_lock:
            self._trend_cache[cache_key] = result
            self._trend_cache.move_to_end(cache_key)
            while len(self._trend_cache) > 32:
                self._trend_cache.popitem(last=False)
        return result

    # =========================================================================
    # Round 3B: C10-C11 区域进出与停留分析 / C13 区域分析报告 / C14-C18 时空对比与航路变化
    # =========================================================================

    def _compute_or_get_flow_dwell(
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
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        if not 5 <= gap_minutes <= 360:
            raise ValueError("gap_minutes 必须在 5 到 360 分钟之间")
        if not 0.0 <= dwell_speed_kn <= 10.0:
            raise ValueError("dwell_speed_kn 必须在 0 到 10 节之间")
        if not 5 <= min_dwell_minutes <= 1440:
            raise ValueError("min_dwell_minutes 必须在 5 到 1440 分钟之间")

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
        norm_types = tuple(sorted({s.strip().lower() for s in (ship_types or []) if s and s.strip()}))
        norm_statuses = tuple(sorted({s.strip() for s in (statuses or []) if s and s.strip()}))
        poly_key = tuple((round(p[0], 5), round(p[1], 5)) for p in norm_poly) if norm_poly else None
        circ_key = tuple(round(x, 5) for x in norm_circle) if norm_circle else None
        sort_key = (sort_by or "dwell_desc").strip().lower()
        cache_key = (
            dataset,
            start_str,
            end_str,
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
            round(float(dwell_speed_kn), 2),
            int(min_dwell_minutes),
            sort_key,
        )
        with self._cache_lock:
            cached = self._flow_dwell_cache.get(cache_key)
            if cached is not None:
                self._flow_dwell_cache.move_to_end(cache_key)
                return cached

        methodology = (
            f"在研究区时空缓冲带内先按 MMSI 完整 UTC 时序识别断报（> {gap_minutes} 分钟），再将有效航段与真实研究区边界"
            f"（矩形/球面圆/多边形）及时间窗做精确线性求交分配在区时长与在区航程，与网格、趋势和报告保持同一口径；"
            f"外→内记进入、内→外记离开、单次无断报进→出记 1 次完整通过；"
            f"停留判定为区内有效航段平均航速 ≤ {dwell_speed_kn} kn 或状态为锚泊/系泊，且累计停留 ≥ {min_dwell_minutes} 分钟。"
        )
        rounded_bbox = [round(lo_lon, 4), round(lo_lat, 4), round(hi_lon, 4), round(hi_lat, 4)]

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
                "bbox": rounded_bbox,
                "area_nm2": area_sq_nm,
                "time_window": {"start_time": start_str, "end_time": end_str},
                "gap_minutes": int(gap_minutes),
                "flow_summary": empty_flow,
                "dwell_summary": empty_dwell,
                "methodology": methodology,
                "vessels_all": [],
                "dwelling_all": [],
            }

        shape_is_convex = shape_name != "polygon" or (norm_poly is not None and _is_convex_polygon(norm_poly))
        t_start_ep = _utc_epoch(t_start)
        t_end_ep = _utc_epoch(t_end)
        gap_sec_f = float(gap_minutes * 60)

        interior_cond = (
            "dt_sec > 0 AND dt_sec <= $gap_sec AND passes_row = 1 AND prev_passes = 1 "
            "AND prev_in = 1 AND in_area = 1 AND prev_in_time = 1 AND in_time = 1"
            if shape_is_convex
            else "FALSE"
        )
        # 需要 Python 精确裁剪或判定跃迁的行：首点、断报、跨越区域或时间窗边界、凹多边形任意航段、两端在外但外包框相交
        event_cond = (
            "prev_t IS NULL OR dt_sec > $gap_sec OR prev_in <> in_area OR prev_in_time <> in_time "
            "OR (prev_in = 0 AND in_area = 0 AND dt_sec > 0 AND dt_sec <= $gap_sec "
            "  AND least(lon, prev_lon) <= $area_max_lon AND greatest(lon, prev_lon) >= $area_min_lon "
            "  AND least(lat, prev_lat) <= $area_max_lat AND greatest(lat, prev_lat) >= $area_min_lat)"
            + ("" if shape_is_convex else " OR (dt_sec > 0 AND dt_sec <= $gap_sec)")
        )

        with self._ais._readonly_conn() as (conn, datasets):
            table = self._ais._pick_dataset(dataset, datasets).name
            cte_sql, params = self._build_halo_cte(
                table=table,
                shape_name=shape_name,
                bbox=bbox,
                norm_poly=norm_poly,
                norm_circle=norm_circle,
                t_start=t_start,
                t_end=t_end,
                gap_minutes=gap_minutes,
                ship_types=norm_types,
                statuses=norm_statuses,
                min_speed=min_speed,
                max_speed=max_speed,
            )
            params["dwell_speed"] = float(dwell_speed_kn)

            # 仅保留与研究区在时间窗内存在交集或可能穿过的候选 MMSI
            candidate_cte = (
                cte_sql
                + """,
            _cand AS (
                SELECT DISTINCT mmsi FROM _eval
                WHERE (in_area = 1 AND in_time = 1 AND passes_row = 1)
                   OR (
                        dt_sec > 0 AND dt_sec <= $gap_sec AND passes_row = 1 AND prev_passes = 1
                        AND (prev_in = 1 OR in_area = 1 OR (
                            least(lon, prev_lon) <= $area_max_lon AND greatest(lon, prev_lon) >= $area_min_lon
                            AND least(lat, prev_lat) <= $area_max_lat AND greatest(lat, prev_lat) >= $area_min_lat
                        ))
                        AND (prev_in_time = 1 OR in_time = 1 OR (prev_t <= CAST($win_end AS TIMESTAMP) AND updatetime >= CAST($win_start AS TIMESTAMP)))
                   )
            ),
            _cand_eval AS (
                SELECT e.* FROM _eval e INNER JOIN _cand c ON e.mmsi = c.mmsi
            )
            """
            )

            mat_sql = f"CREATE TEMP TABLE _cand_eval_mat AS {candidate_cte} SELECT * FROM _cand_eval"
            conn.execute(mat_sql, _filter_sql_params(mat_sql, params))

            agg_sql = f"""
                SELECT
                    mmsi,
                    arg_max(ship_class, updatetime) AS ship_class,
                    arg_max(status, updatetime) FILTER (WHERE in_area = 1 AND in_time = 1) AS latest_status,
                    sum(CASE WHEN in_area = 1 AND in_time = 1 AND passes_row = 1 THEN 1 ELSE 0 END) AS inside_points,
                    min(updatetime) FILTER (WHERE in_area = 1 AND in_time = 1 AND passes_row = 1) AS first_inside,
                    max(updatetime) FILTER (WHERE in_area = 1 AND in_time = 1 AND passes_row = 1) AS last_inside,
                    arg_min(in_area, updatetime) FILTER (WHERE in_time = 1) AS first_in_win,
                    arg_max(in_area, updatetime) FILTER (WHERE in_time = 1) AS last_in_win,
                    sum(CASE WHEN {interior_cond} THEN dt_sec ELSE 0.0 END) / 3600.0 AS same_inside_hours,
                    sum(
                        CASE
                            WHEN {interior_cond}
                                 AND ((seg_speed IS NOT NULL AND seg_speed <= $dwell_speed) OR {_ANCHORED_STATUS_SQL})
                            THEN dt_sec ELSE 0.0
                        END
                    ) / 3600.0 AS same_dwell_hours,
                    sum(CASE WHEN {interior_cond} THEN coalesce(dist_nm, 0.0) ELSE 0.0 END) AS same_inside_dist_nm,
                    sum(CASE WHEN {interior_cond} AND seg_speed IS NOT NULL THEN seg_speed * dt_sec ELSE 0.0 END) AS same_spd_sec,
                    sum(CASE WHEN {interior_cond} AND seg_speed IS NOT NULL THEN dt_sec ELSE 0.0 END) AS same_spd_valid_sec
                FROM _cand_eval_mat
                GROUP BY mmsi
            """
            agg_rows = exec_duckdb(conn, agg_sql, _filter_sql_params(agg_sql, params))

            events_sql = f"""
                SELECT
                    mmsi, ship_class, status, prev_status, updatetime, t_epoch, prev_epoch,
                    lon, lat, prev_lon, prev_lat, in_area, prev_in, in_time, prev_in_time,
                    passes_row, prev_passes, dt_sec, dist_nm, seg_speed
                FROM _cand_eval_mat
                WHERE {event_cond}
                ORDER BY mmsi ASC, updatetime ASC, lon ASC, lat ASC
            """
            event_rows = exec_duckdb(conn, events_sql, _filter_sql_params(events_sql, params))

        ship_acc: dict[str, dict[str, Any]] = {}
        for r in agg_rows:
            ms = str(r["mmsi"])
            ship_acc[ms] = {
                "mmsi": ms,
                "ship_class": _normalize_ship_class(r.get("ship_class")),
                "latest_status": str(r.get("latest_status") or "未知"),
                "inside_points": int(r.get("inside_points") or 0),
                "first_inside": r.get("first_inside"),
                "last_inside": r.get("last_inside"),
                "started_inside": int(r.get("first_in_win") or 0) == 1,
                "ended_inside": int(r.get("last_in_win") or 0) == 1,
                "entries": 0,
                "exits": 0,
                "transits": 0,
                "inside_hours": float(r.get("same_inside_hours") or 0.0),
                "dwell_hours": float(r.get("same_dwell_hours") or 0.0),
                "inside_dist_nm": float(r.get("same_inside_dist_nm") or 0.0),
                "spd_sec": float(r.get("same_spd_sec") or 0.0),
                "spd_valid_sec": float(r.get("same_spd_valid_sec") or 0.0),
                "touched": int(r.get("inside_points") or 0) > 0,
            }

        gap_broken_total = 0
        cur_mmsi: str | None = None
        entered_open = False

        for ev in event_rows:
            ms = str(ev["mmsi"])
            acc = ship_acc.get(ms)
            if acc is None:
                continue
            if ms != cur_mmsi:
                cur_mmsi = ms
                entered_open = False

            dt_sec = ev.get("dt_sec")
            if dt_sec is None:
                continue
            dt_f = float(dt_sec)
            if dt_f <= 0:
                continue
            if dt_f > gap_sec_f:
                if entered_open:
                    gap_broken_total += 1
                    entered_open = False
                continue

            if int(ev.get("passes_row") or 0) != 1 or int(ev.get("prev_passes") or 0) != 1:
                continue

            t0_ep = float(ev["prev_epoch"])
            w0 = max(0.0, (t_start_ep - t0_ep) / dt_f)
            w1 = min(1.0, (t_end_ep - t0_ep) / dt_f)
            if w1 <= w0 + 1e-12:
                continue

            prev_in = int(ev.get("prev_in") or 0)
            cur_in = int(ev.get("in_area") or 0)
            reg_spans = clip_segment_to_region(
                float(ev["prev_lon"]),
                float(ev["prev_lat"]),
                float(ev["lon"]),
                float(ev["lat"]),
                shape_name,
                bbox,
                norm_poly,
                norm_circle,
            )
            clipped = _intersect_spans(reg_spans, w0, w1)

            if clipped:
                acc["touched"] = True
                seg_dist = float(ev.get("dist_nm") or 0.0)
                seg_spd = ev.get("seg_speed")
                both_inside = prev_in == 1 and cur_in == 1
                is_dwell_seg = (seg_spd is not None and float(seg_spd) <= dwell_speed_kn) or (
                    both_inside and (_is_anchored_status(ev.get("status")) or _is_anchored_status(ev.get("prev_status")))
                )
                for a, b in clipped:
                    frac = b - a
                    d_sec = dt_f * frac
                    d_h = d_sec / 3600.0
                    acc["inside_hours"] += d_h
                    acc["inside_dist_nm"] += seg_dist * frac
                    if is_dwell_seg:
                        acc["dwell_hours"] += d_h
                    if seg_spd is not None:
                        acc["spd_sec"] += float(seg_spd) * d_sec
                        acc["spd_valid_sec"] += d_sec
                    sub_t0 = _epoch_to_utc_str(t0_ep + a * dt_f)
                    sub_t1 = _epoch_to_utc_str(t0_ep + b * dt_f)
                    if not acc["first_inside"] or sub_t0 < acc["first_inside"]:
                        acc["first_inside"] = sub_t0
                    if not acc["last_inside"] or sub_t1 > acc["last_inside"]:
                        acc["last_inside"] = sub_t1
                    if acc["latest_status"] == "未知" and ev.get("status"):
                        acc["latest_status"] = str(ev["status"])
                    # 若在时间窗边界瞬间已在区内，同步标记 started_inside / ended_inside
                    if w0 > 1e-9 and abs(a - w0) <= 1e-9:
                        acc["started_inside"] = True
                    if w1 < 1.0 - 1e-9 and abs(b - w1) <= 1e-9:
                        acc["ended_inside"] = True

            # 严格判定进入 / 离开 / 无断报完整通过
            if reg_spans:
                for idx, (s0, s1) in enumerate(reg_spans):
                    if s0 > 1e-9 or (idx == 0 and prev_in == 0):
                        t_ent = t0_ep + s0 * dt_f
                        if t_start_ep - 1e-6 <= t_ent <= t_end_ep + 1e-6:
                            acc["entries"] += 1
                            entered_open = True
                    if s1 < 1.0 - 1e-9 or (idx == len(reg_spans) - 1 and cur_in == 0):
                        t_ext = t0_ep + s1 * dt_f
                        if t_start_ep - 1e-6 <= t_ext <= t_end_ep + 1e-6:
                            acc["exits"] += 1
                            if entered_open:
                                acc["transits"] += 1
                                entered_open = False
            elif int(ev.get("in_time") or 0) == 1:
                if prev_in == 0 and cur_in == 1:
                    acc["entries"] += 1
                    entered_open = True
                elif prev_in == 1 and cur_in == 0:
                    acc["exits"] += 1
                    if entered_open:
                        acc["transits"] += 1
                        entered_open = False

        min_dwell_h = float(min_dwell_minutes) / 60.0
        vessels_out: list[dict[str, Any]] = []
        dwell_hours_list: list[float] = []
        total_entries = 0
        total_exits = 0
        total_transits = 0
        total_inside_h = 0.0
        total_dwell_h = 0.0
        started_inside_cnt = 0
        ended_inside_cnt = 0

        for acc in ship_acc.values():
            if not acc["touched"] and acc["entries"] == 0 and acc["exits"] == 0:
                continue
            in_h = acc["inside_hours"]
            dw_h = acc["dwell_hours"]
            sv = acc["spd_valid_sec"]
            mean_spd = round(acc["spd_sec"] / sv, 2) if sv > 1e-6 else None
            is_dw = dw_h >= min_dwell_h

            total_entries += acc["entries"]
            total_exits += acc["exits"]
            total_transits += acc["transits"]
            total_inside_h += in_h
            total_dwell_h += dw_h
            if acc["started_inside"]:
                started_inside_cnt += 1
            if acc["ended_inside"]:
                ended_inside_cnt += 1
            if is_dw:
                dwell_hours_list.append(dw_h)

            vessels_out.append(
                {
                    "mmsi": acc["mmsi"],
                    "ship_class": acc["ship_class"],
                    "latest_status": acc["latest_status"],
                    "inside_points": acc["inside_points"],
                    "first_inside": acc["first_inside"],
                    "last_inside": acc["last_inside"],
                    "entries": acc["entries"],
                    "exits": acc["exits"],
                    "transits": acc["transits"],
                    "started_inside": acc["started_inside"],
                    "ended_inside": acc["ended_inside"],
                    "inside_hours": round(in_h, 3),
                    "dwell_hours": round(dw_h, 3),
                    "is_dwelling": is_dw,
                    "inside_dist_nm": round(acc["inside_dist_nm"], 3),
                    "mean_speed_kn": mean_spd,
                }
            )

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
        pack = {
            "dataset": dataset,
            "timezone": "UTC",
            "coverage_status": "covered",
            "shape": shape_name,
            "bbox": rounded_bbox,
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
                "started_inside_vessels": started_inside_cnt,
                "ended_inside_vessels": ended_inside_cnt,
                "gap_broken_visits": gap_broken_total,
            },
            "dwell_summary": {
                "dwell_speed_kn": round(float(dwell_speed_kn), 2),
                "min_dwell_minutes": int(min_dwell_minutes),
                "dwelling_vessel_count": len(dwelling_only),
                "total_inside_hours": round(total_inside_h, 3),
                "total_dwell_hours": round(total_dwell_h, 3),
                "mean_inside_hours": round(total_inside_h / total_v, 3) if total_v > 0 else 0.0,
                "mean_dwell_hours": round(sum(dwell_hours_list) / len(dwell_hours_list), 3) if dwell_hours_list else 0.0,
                "median_dwell_hours": round(median_dw, 3),
                "max_dwell_hours": round(max(dwell_hours_list), 3) if dwell_hours_list else 0.0,
            },
            "methodology": methodology,
            "vessels_all": vessels_out,
            "dwelling_all": dwelling_only,
        }
        with self._cache_lock:
            self._flow_dwell_cache[cache_key] = pack
            self._flow_dwell_cache.move_to_end(cache_key)
            while len(self._flow_dwell_cache) > FLOW_DWELL_CACHE_SIZE:
                self._flow_dwell_cache.popitem(last=False)
        return pack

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
        scope: str = "all",
        page: int = 1,
        page_size: int = 20,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """C10-C11: 自定义研究区域进出统计与停留分析（支持 scope=all|dwelling 分页与同快照全量导出）。"""
        scope_clean = (scope or "all").strip().lower()
        if scope_clean not in ("all", "dwelling"):
            raise ValueError("scope 必须是 all 或 dwelling")
        if not 1 <= page_size <= 200:
            raise ValueError("page_size 必须在 1 到 200 之间")
        page = max(1, int(page))

        pack = self._compute_or_get_flow_dwell(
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
            sort_by=sort_by,
            dataset=dataset,
        )
        all_list: list[dict[str, Any]] = pack["vessels_all"]
        dwell_list: list[dict[str, Any]] = pack["dwelling_all"]
        target = dwell_list if scope_clean == "dwelling" else all_list
        total_target = len(target)
        total_pages = max(1, math.ceil(total_target / page_size))
        eff_page = min(page, total_pages)
        start_i = (eff_page - 1) * page_size

        return {
            "dataset": pack["dataset"],
            "timezone": "UTC",
            "coverage_status": pack["coverage_status"],
            "shape": pack["shape"],
            "bbox": pack["bbox"],
            "area_nm2": pack["area_nm2"],
            "time_window": pack["time_window"],
            "gap_minutes": pack["gap_minutes"],
            "scope": scope_clean,
            "flow_summary": pack["flow_summary"],
            "dwell_summary": pack["dwell_summary"],
            "methodology": pack["methodology"],
            "total_vessels": total_target,
            "all_vessels_count": len(all_list),
            "dwelling_vessels_count": len(dwell_list),
            "page": eff_page,
            "page_size": page_size,
            "total_pages": total_pages,
            "vessels": target[start_i : start_i + page_size],
            "dwelling_vessels": dwell_list[:30],
        }

    def export_area_flow_dwell_csv(
        self,
        *,
        scope: str = "all",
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
        dataset: str = "ais_all",
    ) -> tuple[str, int, str]:
        """C20: 全量无分页截断导出区域进出船舶（scope=all）或全部停留船舶（scope=dwelling）CSV（UTF-8 BOM）。"""
        scope_clean = (scope or "all").strip().lower()
        if scope_clean not in ("all", "dwelling"):
            raise ValueError("scope 必须是 all 或 dwelling")

        pack = self._compute_or_get_flow_dwell(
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
            sort_by=sort_by,
            dataset=dataset,
        )
        rows = pack["dwelling_all"] if scope_clean == "dwelling" else pack["vessels_all"]
        buf = io.StringIO()
        buf.write("\ufeff")
        writer = csv.writer(buf, lineterminator="\r\n")
        writer.writerow(
            [
                "mmsi",
                "ship_class",
                "latest_status",
                "entries",
                "exits",
                "transits",
                "started_inside",
                "ended_inside",
                "inside_hours",
                "dwell_hours",
                "is_dwelling",
                "inside_dist_nm",
                "mean_speed_kn",
                "first_inside_utc",
                "last_inside_utc",
            ]
        )
        for v in rows:
            writer.writerow(
                [
                    v["mmsi"],
                    v["ship_class"],
                    v["latest_status"],
                    v["entries"],
                    v["exits"],
                    v["transits"],
                    1 if v["started_inside"] else 0,
                    1 if v["ended_inside"] else 0,
                    v["inside_hours"],
                    v["dwell_hours"],
                    1 if v["is_dwelling"] else 0,
                    v["inside_dist_nm"],
                    "" if v["mean_speed_kn"] is None else v["mean_speed_kn"],
                    v["first_inside"] or "",
                    v["last_inside"] or "",
                ]
            )
        day_tag = str(pack["time_window"]["start_time"])[:10]
        filename = f"area_flow_dwell_{scope_clean}_{day_tag}.csv"
        return buf.getvalue(), len(rows), filename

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
        *,
        label_a: str = "基期 A",
        label_b: str = "对比期 B",
        dur_a_h: float | None = None,
        dur_b_h: float | None = None,
    ) -> dict[str, Any]:
        """C16 密度变化网格 + C18 航路空间偏移（严格前置覆盖可比性校验，禁止无覆盖时生成虚假下降结论）。"""
        cov_a = str(pack_a.get("coverage_status") or "covered")
        cov_b = str(pack_b.get("coverage_status") or "covered")
        eff_a = dur_a_h if dur_a_h is not None else float(pack_a.get("effective_hours") or 0.0)
        eff_b = dur_b_h if dur_b_h is not None else float(pack_b.get("effective_hours") or 0.0)

        if cov_a != "covered":
            return _uncomparable_diff(
                metric,
                f"「{label_a}」超出本地 AIS 数据覆盖范围（{cov_a}），不具备可比性，已禁止生成变化率与变化网格",
            )
        if cov_b != "covered":
            return _uncomparable_diff(
                metric,
                f"「{label_b}」超出本地 AIS 数据覆盖范围（{cov_b}），不具备可比性，已禁止生成变化率与变化网格",
            )
        if dur_a_h is not None and dur_a_h <= 1e-6:
            return _uncomparable_diff(
                metric,
                f"「{label_a}」有效可用 AIS 时长为 0.0 h，不具备可比性，已禁止生成变化率与变化网格",
            )
        if dur_b_h is not None and dur_b_h <= 1e-6:
            return _uncomparable_diff(
                metric,
                f"「{label_b}」有效可用 AIS 时长为 0.0 h，不具备可比性，已禁止生成变化率与变化网格",
            )

        val_field = _METRIC_FIELD_MAP[metric]
        duration_truncated = eff_a > 0 and eff_b > 0 and (abs(eff_a - eff_b) / max(eff_a, eff_b) > 0.05)
        # 对时间累积型指标（船时/航程），当两期有效时长差异 > 5% 时按日均（每 24h）归一化逐格差值，防止长窗口虚增失真
        delta_normalized = duration_truncated and metric in ("activity_hours", "distance_nm")
        scale_a = (24.0 / eff_a) if delta_normalized else 1.0
        scale_b = (24.0 / eff_b) if delta_normalized else 1.0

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
            ref = cb if cb is not None else ca
            if ref is None:
                continue
            va_raw = float(ca[val_field]) if (ca and ca.get(val_field) is not None) else 0.0
            vb_raw = float(cb[val_field]) if (cb and cb.get(val_field) is not None) else 0.0
            if metric == "mean_speed" and (ca is None or cb is None or ca.get("mean_speed_kn") is None or cb.get("mean_speed_kn") is None):
                continue
            va = va_raw * scale_a
            vb = vb_raw * scale_b
            d = round(vb - va, 3)
            if d > 1e-6:
                inc_cnt += 1
            elif d < -1e-6:
                dec_cnt += 1
            else:
                unch_cnt += 1
            if abs(d) > 1e-6:
                abs_deltas.append(abs(d))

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

        rate_a_h = round(ta["total_activity_hours"] / eff_a, 3) if eff_a > 0 else None
        rate_b_h = round(tb["total_activity_hours"] / eff_b, 3) if eff_b > 0 else None
        rate_a_d = round(ta["total_distance_nm"] / eff_a, 3) if eff_a > 0 else None
        rate_b_d = round(tb["total_distance_nm"] / eff_b, 3) if eff_b > 0 else None
        comparability_note = (
            (
                f"两期有效覆盖时长不等（{label_a} {eff_a:.1f}h vs {label_b} {eff_b:.1f}h）："
                f"{'地图变化热力图已自动按日均强度（每 24h）归一化；' if delta_normalized else ''}"
                f"请优先参考单位小时活动强度（船时/h、航程/h），去重船数不可直接除以小时换算。"
            )
            if duration_truncated
            else None
        )

        return {
            "comparable": True,
            "incomparable_reason": None,
            "effective_hours_a": round(eff_a, 2),
            "effective_hours_b": round(eff_b, 2),
            "duration_truncated": duration_truncated,
            "delta_normalized_by_duration": delta_normalized,
            "vessels_comparable": not duration_truncated,
            "comparability_note": comparability_note,
            "rate_comparison": {
                "activity_hours_per_hour_a": rate_a_h,
                "activity_hours_per_hour_b": rate_b_h,
                "activity_hours_rate_pct": _pct_change(rate_a_h, rate_b_h),
                "distance_nm_per_hour_a": rate_a_d,
                "distance_nm_per_hour_b": rate_b_d,
                "distance_nm_rate_pct": _pct_change(rate_a_d, rate_b_d),
            },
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
        """C14 + C16 + C18: 同海域双时段对比（严格覆盖校验、KPI 变化、逐格密度增减热力图与航路质心/断面偏移分析）。"""
        metric_clean = _normalize_grid_metric(metric)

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
        pack_a, pack_b = self._compute_or_get_grids_batch(
            windows=[(start_a, end_a), (start_b, end_b)],
            **common,
        )
        diff = self._build_grid_diff_and_corridor(
            pack_a,
            pack_b,
            metric_clean,
            label_a=label_a,
            label_b=label_b,
        )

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
                "requested_hours": pack_a.get("requested_hours", 0.0),
                "effective_hours": pack_a.get("effective_hours", 0.0),
                "time_window": pack_a["time_window"],
                "totals": pack_a["totals"],
                "ship_type_counts": pack_a.get("ship_type_counts") or {},
            },
            "period_b": {
                "label": label_b,
                "coverage_status": pack_b["coverage_status"],
                "requested_hours": pack_b.get("requested_hours", 0.0),
                "effective_hours": pack_b.get("effective_hours", 0.0),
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
        """C15: 同一 UTC 时段下双区域对比（严格覆盖校验、面积归一化密度强度、船型构成、进出通过与停留对比）。"""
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
            covered = pack["coverage_status"] == "covered"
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
                "vessels_per_100nm2": round(tot["total_vessels"] * norm_100, 2) if covered else None,
                "hours_per_100nm2": round(tot["total_activity_hours"] * norm_100, 2) if covered else None,
            }

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(_eval_area, area_a, "区域 A")
            fut_b = pool.submit(_eval_area, area_b, "区域 B")
            res_a = fut_a.result()
            res_b = fut_b.result()

        cov_a = res_a["coverage_status"]
        cov_b = res_b["coverage_status"]
        if cov_a != "covered" or cov_b != "covered":
            bad_side = f"区域 A（{res_a['name']}，{cov_a}）" if cov_a != "covered" else f"区域 B（{res_b['name']}，{cov_b}）"
            return {
                "timezone": "UTC",
                "mode": "dual_area",
                "comparable": False,
                "incomparable_reason": f"{bad_side} 超出本地 AIS 覆盖范围，不具备可比性，已禁止生成双区域差值与变化率",
                "time_window": res_a["time_window"],
                "gap_minutes": int(gap_minutes),
                "area_a": res_a,
                "area_b": res_b,
                "deltas": {
                    "vessels_delta": None,
                    "vessels_pct": None,
                    "activity_hours_delta": None,
                    "activity_hours_pct": None,
                    "distance_nm_delta": None,
                    "distance_nm_pct": None,
                    "vessels_per_100nm2_delta": None,
                    "dwell_hours_delta": None,
                    "transits_delta": None,
                },
            }

        ta, tb = res_a["totals"], res_b["totals"]
        return {
            "timezone": "UTC",
            "mode": "dual_area",
            "comparable": True,
            "incomparable_reason": None,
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

    @staticmethod
    def _point_to_region_distance_nm(
        lon: float,
        lat: float,
        shape_name: str,
        bbox: tuple[float, float, float, float],
        norm_poly: list[tuple[float, float]] | None,
        norm_circle: tuple[float, float, float] | None,
    ) -> tuple[float, float, float]:
        """计算点 (lon, lat) 到目标研究区（矩形/圆形/多边形）的最短大圆距离 (nm) 及最近点坐标 (qx, qy)。"""
        if shape_name == "circle" and norm_circle is not None:
            c_lon, c_lat, r_nm = norm_circle
            d_center = _haversine_nm(lon, lat, c_lon, c_lat)
            return max(0.0, d_center - r_nm), c_lon, c_lat

        if shape_name == "polygon" and norm_poly and len(norm_poly) >= 3:
            if _point_in_polygon(lon, lat, norm_poly):
                return 0.0, lon, lat
            best_d = float("inf")
            best_q = (norm_poly[0][0], norm_poly[0][1])
            cos_lat = max(0.05, math.cos(math.radians(lat)))
            n = len(norm_poly)
            for i in range(n):
                x1, y1 = norm_poly[i]
                x2, y2 = norm_poly[(i + 1) % n]
                dx = (x2 - x1) * cos_lat
                dy = y2 - y1
                seg_len2 = dx * dx + dy * dy
                if seg_len2 <= 1e-18:
                    qx, qy = x1, y1
                else:
                    t = ((lon - x1) * cos_lat * dx + (lat - y1) * dy) / seg_len2
                    t = max(0.0, min(1.0, t))
                    qx = x1 + t * (x2 - x1)
                    qy = y1 + t * (y2 - y1)
                d_nm = _haversine_nm(lon, lat, qx, qy)
                if d_nm < best_d:
                    best_d = d_nm
                    best_q = (qx, qy)
            return best_d, best_q[0], best_q[1]

        lo_lon, lo_lat, hi_lon, hi_lat = bbox
        qx = min(max(lon, lo_lon), hi_lon)
        qy = min(max(lat, lo_lat), hi_lat)
        if abs(qx - lon) <= 1e-12 and abs(qy - lat) <= 1e-12:
            return 0.0, lon, lat
        return _haversine_nm(lon, lat, qx, qy), qx, qy

    @staticmethod
    def _quadrant_r34_nm(pt: dict[str, Any], bearing_deg: float) -> tuple[float, bool]:
        """按方位角读取台风该时刻对应象限的 R34 半径 (nm)；缺失时按风速回退估算并标注 used_fallback=True。"""
        quad_keys = ("r34_ne", "r34_se", "r34_sw", "r34_nw")
        raw_vals = [pt.get(k) for k in quad_keys]
        valid = [float(v) for v in raw_vals if v is not None and float(v) > 0]
        if valid:
            q_idx = int(bearing_deg // 90.0) % 4
            q_val = raw_vals[q_idx]
            if q_val is not None and float(q_val) > 0:
                return float(q_val), False
            return max(valid), False
        wind = float(pt.get("max_wind_kt") or 0.0)
        if wind >= 64.0:
            return 180.0, True
        if wind >= 34.0:
            return 120.0, True
        return 0.0, True

    def compare_typhoon_stages(
        self,
        *,
        storm: str,
        weather_repo: Any,
        stage_hours: int = 48,
        impact_mode: str = "r34",
        impact_radius_nm: float = 200.0,
        buffer_hours: int = 0,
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
        """C17 + C16 + C18: 基于目标研究区真实物理影响期（R34 大风圈 / 警戒半径 / 手动自定义）的台风前/中/后三阶段交通对比。"""
        metric_clean = _normalize_grid_metric(metric)
        if not 12 <= stage_hours <= 168:
            raise ValueError("stage_hours 必须在 12 到 168 小时之间")
        mode_clean = (impact_mode or "r34").strip().lower()
        if mode_clean not in ("r34", "radius", "custom"):
            raise ValueError("impact_mode 必须是 r34、radius 或 custom")
        if not 50.0 <= float(impact_radius_nm) <= 500.0:
            raise ValueError("impact_radius_nm 必须在 50 到 500 海里之间")
        if not 0 <= int(buffer_hours) <= 72:
            raise ValueError("buffer_hours 必须在 0 到 72 小时之间")

        track_pack = weather_repo.get_typhoon_track(storm)
        storm_meta = dict(track_pack["storm"])
        track_pts = track_pack.get("track") or []
        ais_meta = self._ais.get_coverage_meta(dataset=dataset)
        ov = weather_repo.check_storm_ais_overlap(storm_meta, ais_meta)

        t_range = ais_meta.get("time_range") or {}
        ds_min = _parse_iso_dt(t_range.get("min_time"))
        ds_max = _parse_iso_dt(t_range.get("max_time"))
        has_custom_windows = bool(before_window and during_window and after_window)

        if not ov.get("ais_linked") and not has_custom_windows:
            return {
                "timezone": "UTC",
                "mode": "typhoon_stages",
                "status": "outside_coverage",
                "message": f"台风 {storm_meta.get('name')} 与本地 AIS 数据无时空覆盖交集，无法进行台风前后交通对比",
                "storm": storm_meta,
                "impact_detection": None,
                "stages": None,
                "during_vs_before": None,
                "after_vs_before": None,
            }

        target_shape, target_bbox, target_poly, target_circle = self._resolve_spatial_filter(
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            polygon=polygon,
            circle=circle,
            data_bbox=ais_meta.get("bbox"),
        )
        user_specified_area = any(
            v is not None for v in (min_lon, min_lat, max_lon, max_lat, polygon, circle)
        )

        # 解析并计算台风对当前目标研究区的真实物理影响时段（R34 / 警戒半径 / 手动自定义）
        notes: list[str] = []
        impact_detection: dict[str, Any]

        if has_custom_windows or mode_clean == "custom":
            if not has_custom_windows:
                raise ValueError("手动模式必须同时提供前/中/后三阶段的起止 UTC 时间")
            b_s = parse_utc_timestamp(before_window[0], "before_start")  # type: ignore[index]
            b_e = parse_utc_timestamp(before_window[1], "before_end")  # type: ignore[index]
            d_s = parse_utc_timestamp(during_window[0], "during_start")  # type: ignore[index]
            d_e = parse_utc_timestamp(during_window[1], "during_end")  # type: ignore[index]
            a_s = parse_utc_timestamp(after_window[0], "after_start")  # type: ignore[index]
            a_e = parse_utc_timestamp(after_window[1], "after_end")  # type: ignore[index]
            if not (b_s and b_e and d_s and d_e and a_s and a_e):
                raise ValueError("台风三阶段时间参数不能为空")
            if b_s >= b_e or d_s >= d_e or a_s >= a_e:
                raise ValueError("每个阶段的结束时间必须晚于开始时间")
            impact_detection = {
                "mode": "custom",
                "matched": True,
                "criterion_label": "用户手动指定前/中/后三阶段 UTC 窗口",
                "impact_radius_nm": None,
                "buffer_hours": 0,
                "hit_points": 0,
                "closest_dist_nm": None,
                "closest_time_utc": None,
                "peak_wind_in_impact_kt": None,
                "used_fallback_r34": False,
                "impact_start_utc": d_s.isoformat(sep=" "),
                "impact_end_utc": d_e.isoformat(sep=" "),
            }
        else:
            if not (ds_min and ds_max):
                raise ValueError("AIS 数据集时间范围缺失，无法推算台风三阶段时间窗口")

            parsed_pts: list[tuple[datetime, dict[str, Any], float, float]] = []
            for p in track_pts:
                pt_dt = _parse_iso_dt(p.get("obs_time"))
                if pt_dt is None:
                    continue
                lon_p, lat_p = float(p["lon"]), float(p["lat"])
                d_nm, qx, qy = self._point_to_region_distance_nm(
                    lon_p, lat_p, target_shape, target_bbox, target_poly, target_circle
                )
                brg = _bearing_deg(lon_p, lat_p, qx, qy) if d_nm > 1e-6 else 0.0
                parsed_pts.append((pt_dt, p, d_nm, brg))
            parsed_pts.sort(key=lambda x: x[0])

            # 计算观测时间步长（常规 IBTrACS 为 3h 或 6h），用于合理补全最后命中点的持续时段
            step_hours = 3.0
            if len(parsed_pts) >= 2:
                deltas_h = [
                    (parsed_pts[i + 1][0] - parsed_pts[i][0]).total_seconds() / 3600.0
                    for i in range(len(parsed_pts) - 1)
                    if 0.5 <= (parsed_pts[i + 1][0] - parsed_pts[i][0]).total_seconds() / 3600.0 <= 12.0
                ]
                if deltas_h:
                    deltas_h.sort()
                    step_hours = deltas_h[len(deltas_h) // 2]

            closest_item = min(parsed_pts, key=lambda x: (x[2], -(float(x[1].get("max_wind_kt") or 0.0)))) if parsed_pts else None
            has_gale_any = any((x[1].get("max_wind_kt") is None or float(x[1].get("max_wind_kt") or 0.0) >= 34.0) for x in parsed_pts)

            hits: list[tuple[datetime, dict[str, Any], float]] = []
            used_fallback_r34 = False
            for pt_dt, p, d_nm, brg in parsed_pts:
                wind_raw = p.get("max_wind_kt")
                wind_val = float(wind_raw) if wind_raw is not None else None
                if has_gale_any and wind_val is not None and wind_val < 34.0:
                    continue
                if mode_clean == "radius":
                    threshold_nm = float(impact_radius_nm)
                else:
                    threshold_nm, fb = self._quadrant_r34_nm(p, brg)
                    if fb and d_nm <= threshold_nm:
                        used_fallback_r34 = True
                if d_nm <= threshold_nm:
                    hits.append((pt_dt, p, d_nm))

            span_ref = timedelta(hours=stage_hours)
            buf_td = timedelta(hours=int(buffer_hours))
            area_scope_txt = "当前研究区" if user_specified_area else "全海域覆盖区"

            if hits and len(parsed_pts) >= 2:
                d_s = hits[0][0]
                d_e = hits[-1][0] + timedelta(hours=step_hours)
                matched = True
                peak_w_vals = [float(h[1]["max_wind_kt"]) for h in hits if h[1].get("max_wind_kt") is not None]
                peak_w = max(peak_w_vals) if peak_w_vals else None
                if mode_clean == "radius":
                    criterion_label = f"警戒半径 {int(round(impact_radius_nm))} nm 覆盖{area_scope_txt}"
                else:
                    criterion_label = f"R34 34节大风圈覆盖{area_scope_txt}"
                    if used_fallback_r34:
                        notes.append("部分观测时刻缺失象限 R34 记录，已按风速等级估算大风半径")
                if not user_specified_area:
                    notes.append("当前为全海域模式，影响期覆盖台风穿越整个 AIS 海域全过程；建议先绘制具体研究区以聚焦局部过境时段")
            else:
                # 单点合成轨迹或台风未直接触及所选研究区：锚定距目标研究区最近时刻对称取窗
                ov_win = ov.get("overlap_window") or {}
                ov_s = _parse_iso_dt(ov_win.get("start")) or ds_min
                ov_e = _parse_iso_dt(ov_win.get("end")) or ds_max
                anchor = closest_item[0] if closest_item is not None else (ov_s + (ov_e - ov_s) / 2)
                half = timedelta(hours=stage_hours / 2.0)
                d_s, d_e = anchor - half, anchor + half
                matched = bool(hits)
                peak_w = float(closest_item[1]["max_wind_kt"]) if (closest_item and closest_item[1].get("max_wind_kt") is not None) else None
                criterion_label = (
                    "单点轨迹对称参考窗口"
                    if len(parsed_pts) < 2
                    else f"未直接进入{'警戒圈' if mode_clean == 'radius' else 'R34风圈'}（按最近接近时刻推算）"
                )
                if len(parsed_pts) >= 2 and closest_item is not None:
                    notes.append(
                        f"台风未直接覆盖{area_scope_txt}（最近距离 {closest_item[2]:.0f} nm，发生于 {closest_item[0].isoformat(sep=' ')[:16]} UTC），已按最近接近时刻前后对称取窗"
                    )

            # 将「影响中」按 AIS 可用时间范围边界做温和截断提示（不强行反向挪动，避免把仍在受影响的时段错划给影响后）
            if d_s < ds_min:
                d_s = ds_min
                notes.append("“台风影响中”起始时间已按本地 AIS 最早记录截断")
            if d_e > ds_max:
                d_e = ds_max
                notes.append("“台风影响中”结束时间已按本地 AIS 最晚记录截断")

            b_e = d_s - buf_td
            b_s = b_e - span_ref
            if b_s < ds_min:
                b_s = ds_min
                notes.append("“台风影响前”窗口已按本地 AIS 数据起始时间截断")

            a_s = d_e + buf_td
            a_e = a_s + span_ref
            if a_e > ds_max:
                a_e = ds_max
                notes.append("“台风影响后”窗口已按本地 AIS 数据结束时间截断（已如实标注实际有效时长）")

            impact_detection = {
                "mode": mode_clean,
                "matched": matched,
                "criterion_label": criterion_label,
                "impact_radius_nm": round(float(impact_radius_nm), 1) if mode_clean == "radius" else None,
                "buffer_hours": int(buffer_hours),
                "hit_points": len(hits),
                "closest_dist_nm": round(closest_item[2], 1) if closest_item is not None else None,
                "closest_time_utc": closest_item[0].isoformat(sep=" ") if closest_item is not None else None,
                "peak_wind_in_impact_kt": round(peak_w, 1) if peak_w is not None else None,
                "used_fallback_r34": used_fallback_r34,
                "impact_start_utc": d_s.isoformat(sep=" "),
                "impact_end_utc": d_e.isoformat(sep=" "),
            }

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

        stage_defs = [("before", b_s, b_e), ("during", d_s, d_e), ("after", a_s, a_e)]
        valid_defs = [(k, s_dt, e_dt) for k, s_dt, e_dt in stage_defs if e_dt > s_dt + timedelta(minutes=15)]
        stage_packs: dict[str, dict[str, Any]] = {}
        if valid_defs:
            computed = self._compute_or_get_grids_batch(
                windows=[(_fmt(s_dt), _fmt(e_dt)) for _, s_dt, e_dt in valid_defs],
                **common,
            )
            for (k, _, _), pk in zip(valid_defs, computed, strict=True):
                stage_packs[k] = pk

        template = stage_packs.get("during") or next(iter(stage_packs.values()), None)
        shape_ref = template["shape"] if template else "rectangle"
        bbox_ref = template["bbox"] if template else [0.0, 0.0, 0.0, 0.0]
        cdeg_ref = template["cell_deg"] if template else _normalize_cell_deg(cell_deg)
        for k, s_dt, e_dt in stage_defs:
            if k not in stage_packs:
                stage_packs[k] = _empty_grid_pack(
                    dataset=dataset,
                    coverage_status="outside_time_range",
                    shape=shape_ref,
                    bbox=bbox_ref,
                    cell_deg=cdeg_ref,
                    gap_minutes=gap_minutes,
                    start_str=_fmt(s_dt),
                    end_str=_fmt(e_dt),
                    requested_hours=round(max(0.0, (e_dt - s_dt).total_seconds() / 3600.0), 2),
                    effective_hours=0.0,
                )

        pack_before = stage_packs["before"]
        pack_during = stage_packs["during"]
        pack_after = stage_packs["after"]

        def _stage_card(label: str, s_dt: datetime, e_dt: datetime, pk: dict[str, Any]) -> dict[str, Any]:
            dur_h = round(max(0.0, (e_dt - s_dt).total_seconds() / 3600.0), 1)
            eff_h = float(pk.get("effective_hours") or 0.0)
            return {
                "label": label,
                "duration_hours": dur_h,
                "effective_hours": eff_h,
                "coverage_status": pk["coverage_status"],
                "time_window": pk["time_window"],
                "totals": pk["totals"],
                "ship_type_counts": pk.get("ship_type_counts") or {},
            }

        card_before = _stage_card("台风影响前", b_s, b_e, pack_before)
        card_during = _stage_card("台风影响中", d_s, d_e, pack_during)
        card_after = _stage_card("台风影响后", a_s, a_e, pack_after)

        diff_during = self._build_grid_diff_and_corridor(
            pack_before,
            pack_during,
            metric_clean,
            label_a="台风影响前",
            label_b="台风影响中",
            dur_a_h=card_before["effective_hours"],
            dur_b_h=card_during["effective_hours"],
        )
        diff_after = self._build_grid_diff_and_corridor(
            pack_before,
            pack_after,
            metric_clean,
            label_a="台风影响前",
            label_b="台风影响后",
            dur_a_h=card_before["effective_hours"],
            dur_b_h=card_after["effective_hours"],
        )

        return {
            "timezone": "UTC",
            "mode": "typhoon_stages",
            "status": "ok",
            "storm": storm_meta,
            "shape": pack_during["shape"],
            "bbox": pack_during["bbox"],
            "cell_deg": pack_during["cell_deg"],
            "gap_minutes": int(gap_minutes),
            "metric": metric_clean,
            "impact_detection": impact_detection,
            "notes": notes,
            "stages": {
                "before": card_before,
                "during": card_during,
                "after": card_after,
            },
            "during_vs_before": diff_during,
            "after_vs_before": diff_after,
        }
