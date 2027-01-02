"""IHO S-100 确定性路径规划服务与 plan_id 安全护栏闭环引擎。

核心设计原则（快慢分层、零坐标幻觉）：
1. 基于 S-102 5m 精细水深执行保守最小池化（block min-pooling），构建 ~50m 规划格网，绝不遗漏浅点；
2. 将 S-101 陆地、沉船、障碍物、禁航区、警戒区、锚地与主航道/分道通航制（TSS）栅格化并计算欧氏安全离岸距离场（EDT）；
3. 支持静态安全航线（最短安全 / 主航道保守 / 宽裕度降速）与动态会遇目标（COLREGs 避让船尾约束）的多策略确定性 A* + 视线拉直（LOS）求解；
4. 每条候选方案均经原始 5m S-102 + 全量 S-101 矢量二次校核并分配唯一 `plan_id` 缓存；
5. 大模型只做高层权衡并按 `plan_id` 拍板，由程序原样回填经纬度并过 Safety Shield 硬护栏输出机器可执行决策包。
"""

from __future__ import annotations

import heapq
import math
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import h5py
import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely import contains_xy, make_valid
from shapely.geometry import Polygon

from ..repository.chart import (
    _CRITICAL_HAZARD_CODES,
    _HDF5_LOCK,
    _NAV_CORRIDOR_CODES,
    NM_TO_M,
    S102_NODATA_ABS,
    _extract_attr_float,
    _haversine_m,
    _S102GridMeta,
    is_transit_prohibited_zone,
    select_best_scale_cells,
)
from ..repository.chart_repo import ChartRepository
from ..repository.plan_store import PlanStore

ROUTING_ENGINE = "s100-astar+edt+safety-shield"
MAX_PLANNING_DIM = 520
MIN_VALID_BLOCK_RATIO = 0.5
PLAN_CACHE_MAX_SIZE = 256
PLAN_CACHE_TTL_SECONDS = 1800.0
MAX_ASTAR_EXPANSIONS = 120_000

_RESTRICTED_HARD_CODES = frozenset(
    {
        "RestrictedArea",
        "RestrictedAreaNavigational",
        "RestrictedAreaRegulatory",
    }
)
_SEPARATION_CODES = frozenset({"TrafficSeparationZone", "SeparationZoneOrLine"})
_ONE_WAY_LANE_CODES = frozenset({"TrafficSeparationSchemeLanePart", "DeepWaterRoutePart"})
_SOFT_PENALTY_CODES = frozenset({"CautionArea", "AnchorageArea", "Bridge"})

# 8 邻域方向：(d_row, d_col, step_cost_multiplier)
_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (1, 1, math.sqrt(2.0)),
)


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """计算从 (lat1, lon1) 到 (lat2, lon2) 的初始真航向（0~360°）。"""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _angle_diff_deg(a: float, b: float) -> float:
    diff = abs(a - b) % 360.0
    return diff if diff <= 180.0 else 360.0 - diff


def _offset_latlon(lat: float, lon: float, bearing_deg: float, dist_m: float) -> tuple[float, float]:
    rad = math.radians(bearing_deg)
    dlat = (dist_m * math.cos(rad)) / 111_320.0
    dlon = (dist_m * math.sin(rad)) / (111_320.0 * max(0.15, math.cos(math.radians(lat))))
    return lat + dlat, lon + dlon


def _evaluate_route_vs_targets(
    waypoints: list[list[float]],
    own_speed_kn: float,
    targets: list[dict[str, Any]],
) -> dict[str, Any]:
    """沿航路点与本船速度做等时间步运动学推演，计算与全部动态目标的最小 DCPA、TCPA 及绕船尾判定。"""
    if not targets or len(waypoints) < 2:
        return {"target_count": 0, "min_dcpa_nm": None, "encounters": []}

    own_speed_ms = max(0.5, own_speed_kn * NM_TO_M / 3600.0)
    # 构建本船离散时间轨迹（每 10 秒一帧，上限 720 帧 = 2 小时）
    own_track: list[tuple[float, float, float]] = [(0.0, waypoints[0][0], waypoints[0][1])]
    t_cum = 0.0
    for i in range(len(waypoints) - 1):
        lat0, lon0 = waypoints[i]
        lat1, lon1 = waypoints[i + 1]
        leg_m = _haversine_m(lat0, lon0, lat1, lon1)
        leg_sec = leg_m / own_speed_ms if leg_m > 0 else 0.0
        n_steps = max(1, int(math.ceil(leg_sec / 10.0)))
        for s in range(1, n_steps + 1):
            frac = s / n_steps
            t_now = t_cum + leg_sec * frac
            if t_now > 7200.0:
                break
            own_track.append((t_now, lat0 + (lat1 - lat0) * frac, lon0 + (lon1 - lon0) * frac))
        t_cum += leg_sec
        if t_cum > 7200.0:
            break

    encounters: list[dict[str, Any]] = []
    global_min_dcpa: float | None = None

    for tgt in targets:
        tid = str(tgt.get("id") or "target")
        t_lat0 = float(tgt["lat"])
        t_lon0 = float(tgt["lon"])
        t_cog = float(tgt.get("cog", 0.0))
        t_sog = float(tgt.get("sog", 0.0))
        t_speed_ms = max(0.0, t_sog * NM_TO_M / 3600.0)

        best_dist_m = math.inf
        best_t = 0.0
        best_rel_bearing_from_target = 180.0

        for t_sec, o_lat, o_lon in own_track:
            tl, tn = _offset_latlon(t_lat0, t_lon0, t_cog, t_speed_ms * t_sec)
            d_m = _haversine_m(o_lat, o_lon, tl, tn)
            if d_m < best_dist_m:
                best_dist_m = d_m
                best_t = t_sec
                brg_tgt_to_own = _bearing_deg(tl, tn, o_lat, o_lon)
                best_rel_bearing_from_target = _angle_diff_deg(brg_tgt_to_own, t_cog)

        dcpa_nm = round(best_dist_m / NM_TO_M, 3)
        if global_min_dcpa is None or dcpa_nm < global_min_dcpa:
            global_min_dcpa = dcpa_nm
        # 当最近会遇时刻本船位于目标船正横之后（相对方位 > 90°），判定为安全绕船尾通过
        passed_astern = best_rel_bearing_from_target >= 90.0 if t_sog > 0.5 else None
        encounters.append(
            {
                "target_id": tid,
                "min_dcpa_nm": dcpa_nm,
                "tcpa_min": round(best_t / 60.0, 2),
                "passed_astern": passed_astern,
            }
        )

    return {
        "target_count": len(encounters),
        "min_dcpa_nm": global_min_dcpa,
        "encounters": encounters,
    }


@dataclass
class _PlanningGrid:
    """缓存的保守最小池化规划栅格（S-102 水深 + S-101 静态障碍/航道掩码）。"""

    dataset_id: str
    source_mtime: float
    stride: int
    rows: int
    cols: int
    origin_lat: float
    origin_lon: float
    step_lat: float
    step_lon: float
    cell_size_m: float
    min_depth_m: np.ndarray        # float32 (rows, cols), NaN=陆地/无水深（S-102 优先，空缺处由 S-101 兜底）
    s101_fallback_mask: np.ndarray # bool (rows, cols) True 表示该格水深来自 S-101 DepthArea 保守下界兜底
    land_mask: np.ndarray          # bool (rows, cols)
    wreck_obs_mask: np.ndarray     # bool (rows, cols)
    restricted_mask: np.ndarray    # bool (rows, cols)
    separation_mask: np.ndarray    # bool (rows, cols) 分道通航分隔线/分隔带缓冲掩码
    caution_mask: np.ndarray       # bool (rows, cols)
    corridor_mask: np.ndarray      # bool (rows, cols) 航道/TSS/警戒区掩码
    lane_dir_mask: np.ndarray      # bool (rows, cols) 单向分道通航车道掩码
    lane_dx: np.ndarray            # float32 (rows, cols) 车道流向东向单位分量 sin(rad)
    lane_dy: np.ndarray            # float32 (rows, cols) 车道流向北向单位分量 cos(rad)

    @property
    def step_unit_vectors(self) -> tuple[tuple[float, float], ...]:
        """预计算 8 邻域移动在真实地理空间的单位方向向量 (east_ux, north_uy)。"""
        mid_lat = self.origin_lat + (self.rows - 1) * self.step_lat / 2.0
        cos_lat = max(0.15, math.cos(math.radians(mid_lat)))
        vecs: list[tuple[float, float]] = []
        for dr, dc, _ in _NEIGHBORS_8:
            dy = dr * self.step_lat * 111_320.0
            dx = dc * self.step_lon * 111_320.0 * cos_lat
            norm = math.hypot(dx, dy) or 1.0
            vecs.append((dx / norm, dy / norm))
        return tuple(vecs)

    @property
    def bounds(self) -> dict[str, float]:
        end_lat = self.origin_lat + (self.rows - 1) * self.step_lat
        end_lon = self.origin_lon + (self.cols - 1) * self.step_lon
        return {
            "min_lat": round(min(self.origin_lat, end_lat), 6),
            "max_lat": round(max(self.origin_lat, end_lat), 6),
            "min_lon": round(min(self.origin_lon, end_lon), 6),
            "max_lon": round(max(self.origin_lon, end_lon), 6),
        }

    def latlon_to_rc(self, lat: float, lon: float) -> tuple[int, int]:
        r = round((lat - self.origin_lat) / self.step_lat)
        c = round((lon - self.origin_lon) / self.step_lon)
        return r, c

    def rc_to_latlon(self, r: int, c: int) -> tuple[float, float]:
        return (
            round(self.origin_lat + r * self.step_lat, 6),
            round(self.origin_lon + c * self.step_lon, 6),
        )

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols


@dataclass
class _CachedPlan:
    plan_id: str
    created_at: float
    strategy: str
    label: str
    waypoints: list[list[float]]
    recommended_max_speed_kn: float
    request_params: dict[str, Any]
    metrics: dict[str, Any]
    compliance_report: dict[str, Any]
    dynamic_eval: dict[str, Any] = field(default_factory=dict)


class RoutingService:
    """确定性 S-100 路径规划与 `plan_id` 安全护栏决策服务。"""

    def __init__(self, chart_repo: ChartRepository, *, plan_store: PlanStore | None = None) -> None:
        self._chart_repo = chart_repo
        self._plan_store = plan_store
        self._grid_lock = threading.Lock()
        self._grid_cache: _PlanningGrid | None = None
        self._plan_lock = threading.Lock()
        self._plan_cache: OrderedDict[str, _CachedPlan] = OrderedDict()

    def _build_planning_grid(self, meta: _S102GridMeta) -> _PlanningGrid:
        """从 S-102 5m 原始网格执行保守最小池化，并叠加 S-101 矢量约束掩码。"""
        stride = max(1, math.ceil(max(meta.rows, meta.cols) / MAX_PLANNING_DIM))
        out_rows = meta.rows // stride if stride > 1 else meta.rows
        out_cols = meta.cols // stride if stride > 1 else meta.cols
        if out_rows < 2 or out_cols < 2:
            stride = 1
            out_rows, out_cols = meta.rows, meta.cols

        with _HDF5_LOCK, h5py.File(meta.path, "r") as f:
            raw = f[meta.group_path][: out_rows * stride, : out_cols * stride]["depth"]

        arr = raw.astype(np.float32)
        valid = np.isfinite(arr) & (np.abs(arr) < S102_NODATA_ABS)

        if stride > 1:
            arr_masked = np.where(valid, arr, np.inf)
            reshaped = arr_masked.reshape(out_rows, stride, out_cols, stride)
            block_min = reshaped.min(axis=(1, 3))
            valid_ratio = valid.reshape(out_rows, stride, out_cols, stride).mean(axis=(1, 3))
            min_depth = np.where(valid_ratio >= MIN_VALID_BLOCK_RATIO, block_min, np.nan).astype(np.float32)
        else:
            min_depth = np.where(valid, arr, np.nan).astype(np.float32)

        # 每个块中心坐标
        half_offset = (stride - 1) / 2.0
        origin_lat = meta.origin_lat + half_offset * meta.spacing_lat
        origin_lon = meta.origin_lon + half_offset * meta.spacing_lon
        step_lat = meta.spacing_lat * stride
        step_lon = meta.spacing_lon * stride

        mid_lat = (meta.min_lat + meta.max_lat) / 2.0
        cell_dy = abs(step_lat) * 111_320.0
        cell_dx = abs(step_lon) * 111_320.0 * math.cos(math.radians(mid_lat))
        cell_size_m = round((cell_dx + cell_dy) / 2.0, 2)

        lats = origin_lat + np.arange(out_rows, dtype=np.float64) * step_lat
        lons = origin_lon + np.arange(out_cols, dtype=np.float64) * step_lon
        lon_grid, lat_grid = np.meshgrid(lons, lats)

        land_mask = np.zeros((out_rows, out_cols), dtype=bool)
        s101_fallback_mask = np.zeros((out_rows, out_cols), dtype=bool)
        wreck_obs_mask = np.zeros((out_rows, out_cols), dtype=bool)
        restricted_mask = np.zeros((out_rows, out_cols), dtype=bool)
        separation_mask = np.zeros((out_rows, out_cols), dtype=bool)
        caution_mask = np.zeros((out_rows, out_cols), dtype=bool)
        corridor_mask = np.zeros((out_rows, out_cols), dtype=bool)
        lane_dir_mask = np.zeros((out_rows, out_cols), dtype=bool)
        lane_dx = np.zeros((out_rows, out_cols), dtype=np.float32)
        lane_dy = np.zeros((out_rows, out_cols), dtype=np.float32)

        # 按 IHO S-98 比例尺优先原则栅格化最高精度 S-101 矢量要素
        s101_cells = select_best_scale_cells(
            self._chart_repo._ensure_s101_loaded(),  # noqa: SLF001
            meta.min_lon,
            meta.min_lat,
            meta.max_lon,
            meta.max_lat,
        )
        if s101_cells:
            from shapely.geometry import box as shapely_box

            grid_box = shapely_box(meta.min_lon, meta.min_lat, meta.max_lon, meta.max_lat)
            deg_per_m = 1.0 / (111_320.0 * max(0.2, math.cos(math.radians(mid_lat))))
            wreck_buf_deg = max(125.0, cell_size_m * 2.5) * deg_per_m
            sep_buf_deg = max(42.0, cell_size_m * 1.05) * deg_per_m

            buckets: dict[str, list[Any]] = {
                "land": [],
                "wreck": [],
                "restricted": [],
                "separation": [],
                "caution": [],
                "corridor": [],
            }
            dir_lanes: list[tuple[Any, float, float]] = []
            depth_areas: list[tuple[Any, float]] = []

            for cell in s101_cells:
                for idx_raw in cell.tree.query(grid_box, predicate="intersects"):
                    idx = int(idx_raw)
                    rec = cell.records[idx]
                    code = rec["feature_code"]
                    attrs = rec["attributes"]
                    geom = cell.geometries[idx]
                    if code in {"DepthArea", "DredgedArea"} and geom.geom_type in {"Polygon", "MultiPolygon"}:
                        d_min = _extract_attr_float(attrs, "depthRangeMinimumValue", "valueOfSounding")
                        if d_min is not None:
                            depth_areas.append((geom, d_min))
                    if code == "LandArea":
                        buckets["land"].append(geom)
                    elif code in _CRITICAL_HAZARD_CODES:
                        obs_depth = _extract_attr_float(attrs, "valueOfSounding")
                        if code in {"Obstruction", "FoulGround"} and obs_depth is not None and obs_depth >= 12.0:
                            buckets["caution"].append(geom.buffer(wreck_buf_deg) if geom.geom_type in {"Point", "MultiPoint"} else geom)
                        else:
                            buckets["wreck"].append(geom.buffer(wreck_buf_deg) if geom.geom_type in {"Point", "MultiPoint", "LineString"} else geom)
                    elif code in _SEPARATION_CODES:
                        # 分隔线多为 1D LineString，必须做安全缓冲后栅格化，防止对角步斜穿红线
                        buckets["separation"].append(
                            geom.buffer(sep_buf_deg)
                            if geom.geom_type in {"Point", "MultiPoint", "LineString", "MultiLineString"}
                            else geom
                        )
                    elif code in _RESTRICTED_HARD_CODES:
                        if is_transit_prohibited_zone(code, attrs):
                            buckets["restricted"].append(geom)
                        else:
                            buckets["caution"].append(geom)
                    elif code == "PrecautionaryArea":
                        buckets["corridor"].append(geom)
                    elif code in _SOFT_PENALTY_CODES:
                        buckets["caution"].append(geom)
                    elif code in _NAV_CORRIDOR_CODES:
                        if geom.geom_type in {"Polygon", "MultiPolygon"}:
                            buckets["corridor"].append(geom)
                            orient = _extract_attr_float(attrs, "orientationValue")
                            is_one_way = orient is not None and (
                                code in _ONE_WAY_LANE_CODES
                                or (
                                    code == "Fairway"
                                    and any(
                                        k in str(attrs.get("trafficFlow") or "").lower()
                                        for k in ("one-way", "one way", "inbound", "outbound")
                                    )
                                )
                            )
                            if is_one_way and orient is not None:
                                rad = math.radians(orient)
                                dir_lanes.append((geom, math.sin(rad), math.cos(rad)))

            def _bbox_slice(g: Any) -> tuple[int, int, int, int] | None:
                g_min_lon, g_min_lat, g_max_lon, g_max_lat = g.bounds
                r_a = math.floor((g_min_lat - origin_lat) / step_lat)
                r_b = math.ceil((g_max_lat - origin_lat) / step_lat)
                c_a = math.floor((g_min_lon - origin_lon) / step_lon)
                c_b = math.ceil((g_max_lon - origin_lon) / step_lon)
                r0, r1 = max(0, min(r_a, r_b)), min(out_rows - 1, max(r_a, r_b))
                c0, c1 = max(0, min(c_a, c_b)), min(out_cols - 1, max(c_a, c_b))
                if r0 > r1 or c0 > c1:
                    return None
                return r0, r1, c0, c1

            def _rasterize(geoms: list[Any], target_mask: np.ndarray) -> None:
                for raw_g in geoms:
                    g = raw_g if raw_g.is_valid else make_valid(raw_g)
                    if g.is_empty:
                        continue
                    sl = _bbox_slice(g)
                    if sl is None:
                        continue
                    r0, r1, c0, c1 = sl
                    target_mask[r0 : r1 + 1, c0 : c1 + 1] |= contains_xy(
                        g, lon_grid[r0 : r1 + 1, c0 : c1 + 1], lat_grid[r0 : r1 + 1, c0 : c1 + 1]
                    )

            _rasterize(buckets["land"], land_mask)
            _rasterize(buckets["wreck"], wreck_obs_mask)
            _rasterize(buckets["restricted"], restricted_mask)
            _rasterize(buckets["separation"], separation_mask)
            _rasterize(buckets["caution"], caution_mask)
            _rasterize(buckets["corridor"], corridor_mask)

            # 对 S-102 为 NaN 的非陆地水域（如黄浦江内河段）使用 S-101 DepthArea/DredgedArea 保守下界兜底
            if depth_areas:
                s101_depth = np.full((out_rows, out_cols), np.nan, dtype=np.float32)
                for raw_g, d_min in depth_areas:
                    g = raw_g if raw_g.is_valid else make_valid(raw_g)
                    if g.is_empty:
                        continue
                    sl = _bbox_slice(g)
                    if sl is None:
                        continue
                    r0, r1, c0, c1 = sl
                    hit = contains_xy(g, lon_grid[r0 : r1 + 1, c0 : c1 + 1], lat_grid[r0 : r1 + 1, c0 : c1 + 1])
                    if not np.any(hit):
                        continue
                    sub = s101_depth[r0 : r1 + 1, c0 : c1 + 1]
                    # 同一格落入多个水深面时取保守最小值（宁浅勿深）
                    s101_depth[r0 : r1 + 1, c0 : c1 + 1] = np.where(
                        hit,
                        np.where(np.isfinite(sub), np.minimum(sub, np.float32(d_min)), np.float32(d_min)),
                        sub,
                    )
                s101_fallback_mask = (~np.isfinite(min_depth)) & (~land_mask) & np.isfinite(s101_depth)
                min_depth = np.where(s101_fallback_mask, s101_depth, min_depth).astype(np.float32)

            if dir_lanes:
                dir_buf_deg = 0.75 * max(abs(step_lat), abs(step_lon))
                acc_dx = np.zeros((out_rows, out_cols), dtype=np.float32)
                acc_dy = np.zeros((out_rows, out_cols), dtype=np.float32)
                for raw_g, vx, vy in dir_lanes:
                    g_valid = raw_g if raw_g.is_valid else make_valid(raw_g)
                    if g_valid.is_empty:
                        continue
                    g = g_valid.buffer(dir_buf_deg)
                    sl = _bbox_slice(g)
                    if sl is None:
                        continue
                    r0, r1, c0, c1 = sl
                    hit = contains_xy(g, lon_grid[r0 : r1 + 1, c0 : c1 + 1], lat_grid[r0 : r1 + 1, c0 : c1 + 1])
                    acc_dx[r0 : r1 + 1, c0 : c1 + 1] += np.where(hit, vx, 0.0).astype(np.float32)
                    acc_dy[r0 : r1 + 1, c0 : c1 + 1] += np.where(hit, vy, 0.0).astype(np.float32)
                mag = np.hypot(acc_dx, acc_dy)
                lane_dir_mask = mag > 1e-4
                lane_dx = np.where(lane_dir_mask, acc_dx / np.maximum(mag, 1e-6), 0.0).astype(np.float32)
                lane_dy = np.where(lane_dir_mask, acc_dy / np.maximum(mag, 1e-6), 0.0).astype(np.float32)

        return _PlanningGrid(
            dataset_id=meta.dataset_id,
            source_mtime=meta.path.stat().st_mtime,
            stride=stride,
            rows=out_rows,
            cols=out_cols,
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            step_lat=step_lat,
            step_lon=step_lon,
            cell_size_m=cell_size_m,
            min_depth_m=min_depth,
            s101_fallback_mask=s101_fallback_mask,
            land_mask=land_mask,
            wreck_obs_mask=wreck_obs_mask,
            restricted_mask=restricted_mask,
            separation_mask=separation_mask,
            caution_mask=caution_mask,
            corridor_mask=corridor_mask,
            lane_dir_mask=lane_dir_mask,
            lane_dx=lane_dx,
            lane_dy=lane_dy,
        )

    def _get_grid(self) -> _PlanningGrid:
        metas = self._chart_repo._load_s102_metas()  # noqa: SLF001
        if not metas:
            raise FileNotFoundError("未找到可用的 S-102 水深格网，无法构建路径规划栅格")
        meta = metas[0]
        mtime = meta.path.stat().st_mtime
        with self._grid_lock:
            if (
                self._grid_cache is not None
                and self._grid_cache.dataset_id == meta.dataset_id
                and self._grid_cache.source_mtime == mtime
            ):
                return self._grid_cache
            grid = self._build_planning_grid(meta)
            self._grid_cache = grid
            return grid

    def _purge_expired_plans(self) -> None:
        now = time.monotonic()
        expired = [k for k, v in self._plan_cache.items() if now - v.created_at > PLAN_CACHE_TTL_SECONDS]
        for k in expired:
            self._plan_cache.pop(k, None)

    @staticmethod
    def _serialize_plan(plan: _CachedPlan) -> dict[str, Any]:
        return {
            "plan_id": plan.plan_id,
            "created_at": time.time(),
            "strategy": plan.strategy,
            "label": plan.label,
            "waypoints": plan.waypoints,
            "recommended_max_speed_kn": plan.recommended_max_speed_kn,
            "request_params": plan.request_params,
            "metrics": plan.metrics,
            "compliance_report": plan.compliance_report,
            "dynamic_eval": plan.dynamic_eval,
        }

    @staticmethod
    def _deserialize_plan(raw: dict[str, Any]) -> _CachedPlan:
        return _CachedPlan(
            plan_id=str(raw["plan_id"]),
            created_at=time.monotonic(),
            strategy=str(raw.get("strategy") or ""),
            label=str(raw.get("label") or ""),
            waypoints=list(raw.get("waypoints") or []),
            recommended_max_speed_kn=float(raw.get("recommended_max_speed_kn") or 8.0),
            request_params=dict(raw.get("request_params") or {}),
            metrics=dict(raw.get("metrics") or {}),
            compliance_report=dict(raw.get("compliance_report") or {}),
            dynamic_eval=dict(raw.get("dynamic_eval") or {}),
        )

    @staticmethod
    def _format_recent_plan(p: _CachedPlan) -> dict[str, Any]:
        return {
            "plan_id": p.plan_id,
            "strategy": p.strategy,
            "label": p.label,
            "waypoints": p.waypoints,
            "metrics": p.metrics,
            "dynamic_encounters": p.dynamic_eval.get("encounters") or [],
            "request_params": p.request_params,
            "suggested_regulation_topics": p.compliance_report.get("suggested_regulation_topics") or [],
        }

    def _store_plan(self, plan: _CachedPlan) -> None:
        with self._plan_lock:
            self._purge_expired_plans()
            self._plan_cache[plan.plan_id] = plan
            self._plan_cache.move_to_end(plan.plan_id)
            while len(self._plan_cache) > PLAN_CACHE_MAX_SIZE:
                self._plan_cache.popitem(last=False)
        if self._plan_store is not None:
            self._plan_store.save_plan(self._serialize_plan(plan))

    def _load_plan(self, plan_id: str) -> _CachedPlan | None:
        key = plan_id.strip()
        with self._plan_lock:
            self._purge_expired_plans()
            plan = self._plan_cache.get(key)
            if plan is not None:
                self._plan_cache.move_to_end(key)
                return plan
        if self._plan_store is not None:
            raw = self._plan_store.get_plan(key)
            if raw is not None:
                restored = self._deserialize_plan(raw)
                with self._plan_lock:
                    self._plan_cache[restored.plan_id] = restored
                    self._plan_cache.move_to_end(restored.plan_id)
                return restored
        return None

    def list_recent_plans(self, *, limit: int = 12) -> list[dict[str, Any]]:
        """返回最近生成的候选航线列表（优先内存缓存，不足时回查 SQLite 持久化记录）。"""
        with self._plan_lock:
            self._purge_expired_plans()
            items = list(self._plan_cache.values())[-limit:]
        items.reverse()
        seen = {p.plan_id for p in items}
        out = [self._format_recent_plan(p) for p in items]
        if len(out) < limit and self._plan_store is not None:
            for raw in self._plan_store.list_recent_plans(limit=limit):
                pid = str(raw.get("plan_id") or "")
                if pid and pid not in seen:
                    seen.add(pid)
                    out.append(self._format_recent_plan(self._deserialize_plan(raw)))
                    if len(out) >= limit:
                        break
        return out

    def list_decisions(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        session_id: str | None = None,
        status_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """按时间倒序分页查询已持久化的 Safety Shield 审批决策单记录。"""
        if self._plan_store is None:
            return []
        return self._plan_store.list_decisions(
            limit=limit,
            offset=offset,
            session_id=session_id,
            status_filter=status_filter,
        )

    def count_decisions(
        self,
        *,
        session_id: str | None = None,
        status_filter: str | None = None,
    ) -> int:
        """统计符合条件的审批决策单总数。"""
        if self._plan_store is None:
            return 0
        return self._plan_store.count_decisions(session_id=session_id, status_filter=status_filter)

    def get_decision(self, decision_id: str) -> dict[str, Any] | None:
        """按 decision_id 查询单条审批决策单。"""
        if self._plan_store is None:
            return None
        return self._plan_store.get_decision(decision_id)

    def delete_decision(self, decision_id: str) -> bool:
        """按 decision_id 删除单条审批决策单。"""
        if self._plan_store is None:
            return False
        return self._plan_store.delete_decision(decision_id)

    def clear_decisions(
        self,
        *,
        session_id: str | None = None,
        status_filter: str | None = None,
    ) -> int:
        """清空符合筛选条件的审批决策单。"""
        if self._plan_store is None:
            return 0
        return self._plan_store.clear_decisions(session_id=session_id, status_filter=status_filter)

    def review_decision(
        self,
        decision_id: str,
        *,
        action: str,
        reviewer: str = "VTS值班员",
        comment: str = "",
    ) -> dict[str, Any] | None:
        """执行人工复核（批准/驳回）并更新决策单状态。"""
        if self._plan_store is None:
            return None
        return self._plan_store.review_decision(
            decision_id,
            action=action,
            reviewer=reviewer,
            comment=comment,
        )

    def get_routing_coverage(self) -> dict[str, Any]:
        """返回规划格网覆盖范围、分辨率、水域与航道统计以及当前缓存方案数。"""
        grid = self._get_grid()
        valid_water = np.isfinite(grid.min_depth_m) & (~grid.land_mask)
        with self._plan_lock:
            self._purge_expired_plans()
            cached_ids = list(self._plan_cache.keys())[-10:]
            cached_count = len(self._plan_cache)
        return {
            "engine": ROUTING_ENGINE,
            "s102_dataset_id": grid.dataset_id,
            "grid_shape": [grid.rows, grid.cols],
            "downsample_stride": grid.stride,
            "approx_cell_size_m": grid.cell_size_m,
            "bounds": grid.bounds,
            "valid_water_cells": int(valid_water.sum()),
            "corridor_cells": int((valid_water & grid.corridor_mask).sum()),
            "wreck_or_obs_cells": int(grid.wreck_obs_mask.sum()),
            "restricted_cells": int(grid.restricted_mask.sum()),
            "cached_plan_count": cached_count,
            "recent_plan_ids": cached_ids,
        }

    @staticmethod
    def _snap_to_navigable(
        rc: tuple[int, int], navigable: np.ndarray, max_radius: int = 8
    ) -> tuple[int, int] | None:
        rows, cols = navigable.shape
        r0, c0 = rc
        if 0 <= r0 < rows and 0 <= c0 < cols and navigable[r0, c0]:
            return (r0, c0)
        for rad in range(1, max_radius + 1):
            best: tuple[int, int, float] | None = None
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    if max(abs(dr), abs(dc)) != rad:
                        continue
                    r, c = r0 + dr, c0 + dc
                    if 0 <= r < rows and 0 <= c < cols and navigable[r, c]:
                        dist = math.hypot(dr, dc)
                        if best is None or dist < best[2]:
                            best = (r, c, dist)
            if best is not None:
                return (best[0], best[1])
        return None

    @staticmethod
    def _directional_cell_cost(
        base_cost: float,
        has_dir: bool,
        ldx: float,
        ldy: float,
        ux: float,
        uy: float,
        lane_follow_factor: float,
    ) -> float:
        """按航行方向与分道通航单向流向夹角调整栅格代价：顺向奖励、直角横穿轻罚、逆行重罚。"""
        if not has_dir:
            return base_cost
        dot = ux * ldx + uy * ldy
        if dot >= 0.45:
            return base_cost * lane_follow_factor
        if dot >= -0.25:
            return base_cost + 2.4
        return base_cost + 48.0

    @staticmethod
    def _path_has_wrong_way(raw_path: list[tuple[int, int]], grid: _PlanningGrid) -> bool:
        if len(raw_path) < 2 or not np.any(grid.lane_dir_mask):
            return False
        cos_lat = max(0.15, math.cos(math.radians(grid.origin_lat + (grid.rows - 1) * grid.step_lat / 2.0)))
        for idx in range(1, len(raw_path)):
            r0, c0 = raw_path[idx - 1]
            r1, c1 = raw_path[idx]
            if not grid.lane_dir_mask[r1, c1]:
                continue
            dy_v = (r1 - r0) * grid.step_lat * 111_320.0
            dx_v = (c1 - c0) * grid.step_lon * 111_320.0 * cos_lat
            nm = math.hypot(dx_v, dy_v) or 1.0
            if (dx_v / nm) * float(grid.lane_dx[r1, c1]) + (dy_v / nm) * float(grid.lane_dy[r1, c1]) < -0.20:
                return True
        return False

    @classmethod
    def _astar(
        cls,
        start: tuple[int, int],
        goal: tuple[int, int],
        navigable: np.ndarray,
        cost_grid: np.ndarray,
        *,
        grid: _PlanningGrid | None = None,
        lane_follow_factor: float = 0.55,
    ) -> list[tuple[int, int]] | None:
        """在二维可航栅格上执行 8 邻域有向航道感知 A* 路径搜索。"""
        rows, cols = navigable.shape
        sr, sc = start
        gr, gc = goal
        if sr == gr and sc == gc:
            return [start]

        min_base = float(np.min(cost_grid[navigable])) if np.any(navigable) else 1.0
        use_dir = grid is not None and bool(np.any(grid.lane_dir_mask))
        min_step_cost = max(0.08, min_base * (min(1.0, lane_follow_factor) if use_dir else 1.0))
        step_vecs = grid.step_unit_vectors if grid is not None else ((0.0, 1.0),) * 8
        dir_mask = grid.lane_dir_mask if grid is not None else None
        dir_dx = grid.lane_dx if grid is not None else None
        dir_dy = grid.lane_dy if grid is not None else None

        start_idx = sr * cols + sc
        goal_idx = gr * cols + gc
        g_score = np.full(rows * cols, np.inf, dtype=np.float64)
        parent = np.full(rows * cols, -1, dtype=np.int32)
        closed = np.zeros(rows * cols, dtype=bool)

        g_score[start_idx] = 0.0
        h0 = math.hypot(gr - sr, gc - sc) * min_step_cost
        open_heap: list[tuple[float, float, int]] = [(h0, 0.0, start_idx)]

        expansions = 0
        while open_heap and expansions < MAX_ASTAR_EXPANSIONS:
            _, cur_g, cur_idx = heapq.heappop(open_heap)
            if closed[cur_idx]:
                continue
            if cur_idx == goal_idx:
                path: list[tuple[int, int]] = []
                node = cur_idx
                while node != -1:
                    path.append((node // cols, node % cols))
                    node = int(parent[node])
                path.reverse()
                return path

            closed[cur_idx] = True
            expansions += 1
            cr, cc = divmod(cur_idx, cols)

            for dir_i, (dr, dc, mult) in enumerate(_NEIGHBORS_8):
                nr, nc = cr + dr, cc + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or not navigable[nr, nc]:
                    continue
                if dr != 0 and dc != 0 and (not navigable[cr + dr, cc] or not navigable[cr, cc + dc]):
                    continue
                n_idx = nr * cols + nc
                if closed[n_idx]:
                    continue
                cell_cost = float(cost_grid[nr, nc])
                if use_dir and dir_mask is not None and dir_mask[nr, nc]:
                    ux, uy = step_vecs[dir_i]
                    cell_cost = cls._directional_cell_cost(
                        cell_cost,
                        True,
                        float(dir_dx[nr, nc]),  # type: ignore[index]
                        float(dir_dy[nr, nc]),  # type: ignore[index]
                        ux,
                        uy,
                        lane_follow_factor,
                    )
                step = mult * cell_cost
                tentative_g = cur_g + step
                if tentative_g < g_score[n_idx]:
                    g_score[n_idx] = tentative_g
                    parent[n_idx] = cur_idx
                    h = math.hypot(gr - nr, gc - nc) * min_step_cost
                    heapq.heappush(open_heap, (tentative_g + h, tentative_g, n_idx))

        return None

    @classmethod
    def _smooth_path_los(
        cls,
        raw_path: list[tuple[int, int]],
        navigable: np.ndarray,
        cost_grid: np.ndarray,
        *,
        grid: _PlanningGrid | None = None,
        lane_follow_factor: float = 0.55,
    ) -> list[tuple[int, int]]:
        """保航道与保流向的视线平滑：在安全且不脱离航道、不违章越线/逆行的前提下稀疏化航路点。"""
        if len(raw_path) <= 2:
            return raw_path

        n = len(raw_path)
        mid_lat = (
            grid.origin_lat + (grid.rows - 1) * grid.step_lat / 2.0
            if grid is not None
            else 31.38
        )
        cos_lat = max(0.15, math.cos(math.radians(mid_lat)))

        def _vec(p_from: tuple[int, int], p_to: tuple[int, int]) -> tuple[float, float]:
            if grid is None:
                dy_v = float(p_to[0] - p_from[0])
                dx_v = float(p_to[1] - p_from[1])
            else:
                dy_v = (p_to[0] - p_from[0]) * grid.step_lat * 111_320.0
                dx_v = (p_to[1] - p_from[1]) * grid.step_lon * 111_320.0 * cos_lat
            nm = math.hypot(dx_v, dy_v) or 1.0
            return dx_v / nm, dy_v / nm

        # 预计算原始 A* 路径的累计有向代价
        cum_cost = [0.0] * n
        for idx in range(1, n):
            r0, c0 = raw_path[idx - 1]
            r1, c1 = raw_path[idx]
            mult = math.hypot(r1 - r0, c1 - c0)
            ux, uy = _vec((r0, c0), (r1, c1))
            cc = float(cost_grid[r1, c1])
            if grid is not None and grid.lane_dir_mask[r1, c1]:
                cc = cls._directional_cell_cost(
                    cc, True, float(grid.lane_dx[r1, c1]), float(grid.lane_dy[r1, c1]), ux, uy, lane_follow_factor
                )
            cum_cost[idx] = cum_cost[idx - 1] + mult * cc

        def _chord_valid(i0: int, i1: int) -> bool:
            r0, c0 = raw_path[i0]
            r1, c1 = raw_path[i1]
            steps = max(abs(r1 - r0), abs(c1 - c0)) * 2
            if steps == 0:
                return True
            cx, cy = _vec((r0, c0), (r1, c1))
            seg_nodes = raw_path[i0 : i1 + 1]
            raw_crossed_sep = (
                any(grid.separation_mask[r, c] for r, c in seg_nodes) if grid is not None else False
            )
            raw_corr_ratio = (
                sum(1 for r, c in seg_nodes if grid.corridor_mask[r, c]) / len(seg_nodes)
                if grid is not None
                else 0.0
            )
            raw_wrong_way = False
            raw_dir_dots: list[float] = []
            if grid is not None:
                for k in range(i0 + 1, i1 + 1):
                    pr, pc = raw_path[k]
                    if grid.lane_dir_mask[pr, pc]:
                        kux, kuy = _vec(raw_path[k - 1], raw_path[k])
                        kdot = kux * float(grid.lane_dx[pr, pc]) + kuy * float(grid.lane_dy[pr, pc])
                        raw_dir_dots.append(kdot)
                        if kdot < -0.20:
                            raw_wrong_way = True
            raw_was_following = bool(raw_dir_dots) and (sum(raw_dir_dots) / len(raw_dir_dots)) >= 0.42

            chord_dist_cells = math.hypot(r1 - r0, c1 - c0)
            ds = chord_dist_cells / steps
            chord_cost = 0.0
            in_corr_count = 0
            outside_run = 0
            max_outside_run = 0

            for s in range(1, steps + 1):
                frac = s / steps
                r = round(r0 + (r1 - r0) * frac)
                c = round(c0 + (c1 - c0) * frac)
                if not navigable[r, c]:
                    return False
                cc = float(cost_grid[r, c])
                if grid is not None:
                    if grid.separation_mask[r, c] and not raw_crossed_sep:
                        return False
                    if grid.lane_dir_mask[r, c]:
                        dot = cx * float(grid.lane_dx[r, c]) + cy * float(grid.lane_dy[r, c])
                        if dot < -0.08 and not raw_wrong_way:
                            return False
                        if raw_was_following and dot < 0.35 and (i1 - i0) > 8:
                            return False
                        cc = cls._directional_cell_cost(
                            cc, True, float(grid.lane_dx[r, c]), float(grid.lane_dy[r, c]), cx, cy, lane_follow_factor
                        )
                    if grid.corridor_mask[r, c]:
                        in_corr_count += 1
                        outside_run = 0
                    elif 2 < s < steps - 1:
                        outside_run += 1
                        max_outside_run = max(max_outside_run, outside_run)
                chord_cost += ds * cc

            if grid is not None and raw_corr_ratio >= 0.55:
                if max_outside_run > 2:
                    return False
                if (in_corr_count / steps) < raw_corr_ratio - 0.08:
                    return False

            raw_seg_cost = cum_cost[i1] - cum_cost[i0]
            return chord_cost <= raw_seg_cost * 1.05 + 0.15

        smoothed: list[tuple[int, int]] = [raw_path[0]]
        anchor = 0
        while anchor < n - 1:
            farthest = anchor + 1
            for probe in range(n - 1, anchor + 1, -1):
                if _chord_valid(anchor, probe):
                    farthest = probe
                    break
            smoothed.append(raw_path[farthest])
            anchor = farthest
        return smoothed

    def _apply_dynamic_and_custom_masks(
        self,
        grid: _PlanningGrid,
        start: tuple[float, float],
        goal: tuple[float, float],
        own_speed_kn: float,
        dynamic_targets: list[dict[str, Any]] | None,
        no_go_zones: list[dict[str, Any]] | None,
        min_dcpa_nm: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """构造动态目标（含 COLREGs 禁越船头区）与自定义禁航区的硬阻断/软斥力掩码（返回 hard_block, soft_penalty, nogo_block）。"""
        hard_block = np.zeros((grid.rows, grid.cols), dtype=bool)
        nogo_block = np.zeros((grid.rows, grid.cols), dtype=bool)
        soft_penalty = np.zeros((grid.rows, grid.cols), dtype=np.float32)

        lats = grid.origin_lat + np.arange(grid.rows, dtype=np.float64) * grid.step_lat
        lons = grid.origin_lon + np.arange(grid.cols, dtype=np.float64) * grid.step_lon
        lon_grid, lat_grid = np.meshgrid(lons, lats)
        mid_lat = (start[0] + goal[0]) / 2.0
        cos_lat = max(0.15, math.cos(math.radians(mid_lat)))

        # 1. 自定义禁航区（支持圆形 {lat, lon, radius_nm} 或多边形 {polygon: [[lat, lon], ...]}）
        for zone in no_go_zones or []:
            if "polygon" in zone and isinstance(zone["polygon"], list) and len(zone["polygon"]) >= 3:
                poly = Polygon([(float(p[1]), float(p[0])) for p in zone["polygon"]])
                if not poly.is_empty:
                    hit = contains_xy(poly, lon_grid, lat_grid)
                    hard_block |= hit
                    nogo_block |= hit
            elif "lat" in zone and "lon" in zone:
                z_lat, z_lon = float(zone["lat"]), float(zone["lon"])
                rad_m = float(zone.get("radius_nm", 0.3)) * NM_TO_M
                dy = (lat_grid - z_lat) * 111_320.0
                dx = (lon_grid - z_lon) * 111_320.0 * cos_lat
                hit_c = (dx * dx + dy * dy) <= (rad_m * rad_m)
                hard_block |= hit_c
                nogo_block |= hit_c

        # 2. 动态会遇目标：在预测会遇窗口内叠加防撞安全圈与 COLREGs 禁越船头走廊
        own_speed_ms = max(1.0, own_speed_kn * NM_TO_M / 3600.0)
        route_dist_m = _haversine_m(start[0], start[1], goal[0], goal[1])
        route_brg = _bearing_deg(start[0], start[1], goal[0], goal[1])
        base_dcpa_m = max(150.0, min_dcpa_nm * NM_TO_M)

        for tgt in dynamic_targets or []:
            t_lat0 = float(tgt["lat"])
            t_lon0 = float(tgt["lon"])
            t_cog = float(tgt.get("cog", 0.0))
            t_sog = float(tgt.get("sog", 0.0))
            avoid_side = str(tgt.get("avoid_side") or "astern").lower()
            t_speed_ms = max(0.0, t_sog * NM_TO_M / 3600.0)

            # 估算沿直线航向的大致会遇时刻 TCPA
            best_t = 0.0
            best_d = math.inf
            total_sec = min(3600.0, route_dist_m / own_speed_ms)
            for s in range(0, max(1, int(total_sec // 15)) + 1):
                t_sec = s * 15.0
                ol, on = _offset_latlon(start[0], start[1], route_brg, own_speed_ms * t_sec)
                tl, tn = _offset_latlon(t_lat0, t_lon0, t_cog, t_speed_ms * t_sec)
                d_m = _haversine_m(ol, on, tl, tn)
                if d_m < best_d:
                    best_d = d_m
                    best_t = t_sec

            # 在预测会遇点周围添加硬安全圈（防止穿越核心碰撞区）
            enc_lat, enc_lon = _offset_latlon(t_lat0, t_lon0, t_cog, t_speed_ms * best_t)
            dy = (lat_grid - enc_lat) * 111_320.0
            dx = (lon_grid - enc_lon) * 111_320.0 * cos_lat
            dist_sq = dx * dx + dy * dy
            hard_block |= dist_sq <= (base_dcpa_m * 0.75) ** 2
            soft_penalty += np.where(dist_sq <= (base_dcpa_m * 1.4) ** 2, 3.5, 0.0).astype(np.float32)

            # 若要求绕船尾通过（COLREGs 交叉让路），在目标船前方船首方向再加一道禁越船头屏障
            if avoid_side == "astern" and t_sog > 0.5:
                for ahead_frac in (0.4, 0.8, 1.2):
                    bow_lat, bow_lon = _offset_latlon(enc_lat, enc_lon, t_cog, base_dcpa_m * ahead_frac)
                    bdy = (lat_grid - bow_lat) * 111_320.0
                    bdx = (lon_grid - bow_lon) * 111_320.0 * cos_lat
                    bdist_sq = bdx * bdx + bdy * bdy
                    hard_block |= bdist_sq <= (base_dcpa_m * 0.55) ** 2
                    soft_penalty += np.where(bdist_sq <= (base_dcpa_m * 1.0) ** 2, 4.0, 0.0).astype(np.float32)

        return hard_block, soft_penalty, nogo_block

    @staticmethod
    def _diagnose_endpoint(
        label: str,
        rc: tuple[int, int],
        grid: _PlanningGrid,
        req_chart_depth: float,
        dyn_block: np.ndarray,
        nogo_block: np.ndarray,
    ) -> str:
        """精确诊断不可航端点的物理原因，替代笼统报错。"""
        r, c = rc
        if nogo_block[r, c]:
            return f"{label}位于人工划定的临时禁航区内"
        if grid.land_mask[r, c]:
            return f"{label}位于陆地或岸线内"
        if grid.restricted_mask[r, c]:
            return f"{label}位于 S-101 禁航区或禁止通行区域内"
        if grid.wreck_obs_mask[r, c]:
            return f"{label}紧邻沉船或碍航物安全缓冲区"
        d_val = float(grid.min_depth_m[r, c])
        if not math.isfinite(d_val):
            return f"{label}周边无 S-102/S-101 有效水深数据（可能超出测绘范围或位于未测岸边）"
        if d_val < req_chart_depth:
            src_tag = "S-101 参考" if grid.s101_fallback_mask[r, c] else "S-102"
            if d_val <= 0.0:
                return f"{label}位于干出滩/极浅区（{src_tag}水深 {d_val:.1f}m，需 ≥ {req_chart_depth:.2f}m）"
            return f"{label}当前{src_tag}最浅水深 {d_val:.2f}m，低于所需图载水深 {req_chart_depth:.2f}m"
        if dyn_block[r, c]:
            return f"{label}被周边会遇他船的安全避碰圈覆盖"
        return f"{label}周围 400m 内无满足水深 ≥ {req_chart_depth:.2f}m 的连续可航水域"

    def generate_route_candidates(
        self,
        start_lat: float,
        start_lon: float,
        goal_lat: float,
        goal_lon: float,
        *,
        draft_m: float = 6.0,
        tide_m: float = 0.0,
        squat_m: float = 0.0,
        safety_margin_m: float = 0.8,
        max_speed_kn: float = 10.0,
        min_dcpa_nm: float = 0.5,
        dynamic_targets: list[dict[str, Any]] | None = None,
        no_go_zones: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """确定性生成多策略合规候选航线（plan_A / plan_B / plan_C），返回带 `plan_id` 与 5m 校验指标的对比清单。"""
        grid = self._get_grid()
        req_chart_depth = draft_m + squat_m + safety_margin_m - tide_m

        # 基础硬可航掩码：有效 S-102 水深达标 + 非陆地 + 非沉船/障碍 + 非禁航区/分隔带
        base_nav = (
            np.isfinite(grid.min_depth_m)
            & (grid.min_depth_m >= req_chart_depth)
            & (~grid.land_mask)
            & (~grid.wreck_obs_mask)
            & (~grid.restricted_mask)
        )
        dyn_block, dyn_soft, nogo_block = self._apply_dynamic_and_custom_masks(
            grid,
            (start_lat, start_lon),
            (goal_lat, goal_lon),
            max_speed_kn,
            dynamic_targets,
            no_go_zones,
            min_dcpa_nm,
        )
        # 起终点周围 150m 不被动态/禁航掩码误锁死，保留起终点接驳
        nav_with_dyn = base_nav & (~dyn_block)
        start_rc_raw = grid.latlon_to_rc(start_lat, start_lon)
        goal_rc_raw = grid.latlon_to_rc(goal_lat, goal_lon)
        if not grid.in_bounds(*start_rc_raw) or not grid.in_bounds(*goal_rc_raw):
            oob_parts = []
            if not grid.in_bounds(*start_rc_raw):
                oob_parts.append("起点")
            if not grid.in_bounds(*goal_rc_raw):
                oob_parts.append("终点")
            return {
                "ok": False,
                "engine": ROUTING_ENGINE,
                "error": f"{'、'.join(oob_parts)}超出当前吴淞口 S-100 规划格网覆盖范围",
                "available_bounds": grid.bounds,
            }

        start_rc = self._snap_to_navigable(start_rc_raw, nav_with_dyn) or (
            None if no_go_zones else self._snap_to_navigable(start_rc_raw, base_nav)
        )
        goal_rc = self._snap_to_navigable(goal_rc_raw, nav_with_dyn) or (
            None if no_go_zones else self._snap_to_navigable(goal_rc_raw, base_nav)
        )
        if start_rc is None or goal_rc is None:
            reasons: list[str] = []
            if start_rc is None:
                reasons.append(self._diagnose_endpoint("起点", start_rc_raw, grid, req_chart_depth, dyn_block, nogo_block))
            if goal_rc is None:
                reasons.append(self._diagnose_endpoint("终点", goal_rc_raw, grid, req_chart_depth, dyn_block, nogo_block))
            return {
                "ok": False,
                "engine": ROUTING_ENGINE,
                "error": "；".join(reasons) + "（请调整起终点位置、吃水/潮高或禁航区）",
                "required_chart_depth_m": round(req_chart_depth, 3),
                "available_bounds": grid.bounds,
            }
        # 确保起终点格子本身可通行
        nav_with_dyn[start_rc] = True
        nav_with_dyn[goal_rc] = True

        # 计算所有可航格子到最近静态硬障碍（浅滩/陆地/沉船/禁航区）的欧氏安全离岸距离（米）
        static_nav = base_nav.copy()
        for zone in no_go_zones or []:
            if "polygon" in zone or ("lat" in zone and "lon" in zone):
                static_nav = nav_with_dyn
                break
        clearance_m = distance_transform_edt(static_nav) * grid.cell_size_m
        depth_surplus = np.where(np.isfinite(grid.min_depth_m), np.maximum(0.0, grid.min_depth_m - req_chart_depth), 0.0)
        sep_penalty = np.where(grid.separation_mask, 18.0, 0.0)

        # 三套差异化工程策略：A 最短顺向安全 / B 主航道严格分道深水 / C 宽裕度降速谨慎
        strategies = [
            {
                "suffix": "A",
                "key": "shortest_safe",
                "label": "方案 A：最短合规航线（遵守单向航道流向与 UKC 约束）",
                "speed_kn": round(max_speed_kn, 1),
                "min_clearance_m": 0.0,
                "lane_follow_factor": 0.68,
                "cost_grid": (
                    np.where(grid.corridor_mask, 1.0, 1.32)
                    + np.where(grid.caution_mask, 0.25, 0.0)
                    + np.where(clearance_m < 120.0, 0.8 * (1.0 - clearance_m / 120.0), 0.0)
                    + sep_penalty
                    + dyn_soft
                ).astype(np.float32),
            },
            {
                "suffix": "B",
                "key": "channel_conservative",
                "label": "方案 B：主航道分道深水航线（严格沿 TSS 单向车道 + 高离岸裕度）",
                "speed_kn": round(min(max_speed_kn, max(0.5, max_speed_kn * 0.85)), 1),
                "min_clearance_m": max(75.0, grid.cell_size_m * 1.5),
                "lane_follow_factor": 0.46,
                "cost_grid": (
                    np.where(grid.corridor_mask, 0.92, 1.85)
                    + np.where(grid.caution_mask, 0.75, 0.0)
                    + np.where(clearance_m < 280.0, 2.2 * (1.0 - clearance_m / 280.0), 0.0)
                    + np.where(depth_surplus < 2.0, 0.9 * (1.0 - depth_surplus / 2.0), 0.0)
                    + sep_penalty
                    + dyn_soft * 1.3
                ).astype(np.float32),
            },
            {
                "suffix": "C",
                "key": "wide_clearance_slow",
                "label": "方案 C：宽安全裕度降速方案（适合密集会遇/受限能见度谨慎通过）",
                "speed_kn": round(min(max_speed_kn, 6.0, max(0.5, max_speed_kn * 0.6)), 1),
                "min_clearance_m": max(120.0, grid.cell_size_m * 2.2),
                "lane_follow_factor": 0.52,
                "cost_grid": (
                    np.where(grid.corridor_mask, 0.95, 1.70)
                    + np.where(grid.caution_mask, 1.1, 0.0)
                    + np.where(clearance_m < 400.0, 3.0 * (1.0 - clearance_m / 400.0), 0.0)
                    + sep_penalty
                    + dyn_soft * 1.8
                ).astype(np.float32),
            },
        ]

        batch_token = uuid.uuid4().hex[:6]
        candidates_out: list[dict[str, Any]] = []
        direct_dist_nm = round(_haversine_m(start_lat, start_lon, goal_lat, goal_lon) / NM_TO_M, 3)

        for strat in strategies:
            nav_no_sep = nav_with_dyn & (~grid.separation_mask)
            nav_no_sep[start_rc] = True
            nav_no_sep[goal_rc] = True

            nav_eff = nav_no_sep.copy()
            if strat["min_clearance_m"] > 0:
                wider = nav_eff & (clearance_m >= strat["min_clearance_m"])
                for anchor_r, anchor_c in (start_rc, goal_rc):
                    r0, r1 = max(0, anchor_r - 8), min(grid.rows, anchor_r + 9)
                    c0, c1 = max(0, anchor_c - 8), min(grid.cols, anchor_c + 9)
                    wider[r0:r1, c0:c1] = nav_eff[r0:r1, c0:c1]
                nav_eff = wider

            lff = float(strat["lane_follow_factor"])
            used_nav = nav_eff
            raw_path = self._astar(
                start_rc, goal_rc, nav_eff, strat["cost_grid"], grid=grid, lane_follow_factor=lff
            )
            if strat["min_clearance_m"] > 0:
                if raw_path is None:
                    raw_path = self._astar(
                        start_rc, goal_rc, nav_no_sep, strat["cost_grid"], grid=grid, lane_follow_factor=lff
                    )
                    if raw_path is not None:
                        used_nav = nav_no_sep
                elif self._path_has_wrong_way(raw_path, grid):
                    alt_path = self._astar(
                        start_rc, goal_rc, nav_no_sep, strat["cost_grid"], grid=grid, lane_follow_factor=lff
                    )
                    if alt_path is not None and not self._path_has_wrong_way(alt_path, grid):
                        raw_path = alt_path
                        used_nav = nav_no_sep
            if raw_path is None:
                # 仅在起终点被连续分隔线完全拓扑隔断时，允许回退到高罚分直角横穿
                raw_path = self._astar(
                    start_rc, goal_rc, nav_with_dyn, strat["cost_grid"], grid=grid, lane_follow_factor=lff
                )
                used_nav = nav_with_dyn
            if raw_path is None:
                continue

            def _rc_to_waypoints(rc_list: list[tuple[int, int]]) -> list[list[float]]:
                pts = [[round(start_lat, 6), round(start_lon, 6)]]
                for r, c in rc_list[1:-1]:
                    lat_v, lon_v = grid.rc_to_latlon(r, c)
                    pts.append([lat_v, lon_v])
                pts.append([round(goal_lat, 6), round(goal_lon, 6)])
                return pts

            def _eval_compliance(pts: list[list[float]]) -> dict[str, Any]:
                # 与 Safety Shield 统一采用 25m 步长做 5m S-102 + S-101 精细体检，杜绝拉直后擦边浅滩
                return self._chart_repo.check_route_compliance(
                    pts,
                    draft_m=draft_m,
                    tide_m=tide_m,
                    squat_m=squat_m,
                    safety_margin_m=safety_margin_m,
                    sample_step_m=25.0,
                    corridor_width_m=80.0,
                    no_go_zones=no_go_zones,
                )

            # 在实际寻路所用的安全裕度掩码 used_nav 上做视线平滑，避免平滑时丢掉方案 B/C 的离浅水安全裕度
            smooth_rc = self._smooth_path_los(
                raw_path, used_nav, strat["cost_grid"], grid=grid, lane_follow_factor=lff
            )
            waypoints = _rc_to_waypoints(smooth_rc)
            compliance = _eval_compliance(waypoints)

            # 若 5m S-102 精细抽检仍检出局部浅滩擦边 UKC 违约，自动修复（先回退未拉直安全折线，再局部屏蔽浅滩重搜）
            if compliance["bathymetry_profile_s102"]["ukc_violation_count"] > 0:
                best_ukc_viol = compliance["bathymetry_profile_s102"]["ukc_violation_count"]
                raw_wps = _rc_to_waypoints(raw_path)
                raw_comp = _eval_compliance(raw_wps)
                if raw_comp["bathymetry_profile_s102"]["ukc_violation_count"] < best_ukc_viol:
                    waypoints = raw_wps
                    compliance = raw_comp
                    best_ukc_viol = raw_comp["bathymetry_profile_s102"]["ukc_violation_count"]

                if best_ukc_viol > 0:
                    repaired_nav = used_nav.copy()
                    for viol in compliance["bathymetry_profile_s102"].get("worst_ukc_violations") or []:
                        v_rc = grid.latlon_to_rc(float(viol["lat"]), float(viol["lon"]))
                        if v_rc is None:
                            continue
                        vr, vc = v_rc
                        r0, r1 = max(0, vr - 1), min(grid.rows, vr + 2)
                        c0, c1 = max(0, vc - 1), min(grid.cols, vc + 2)
                        repaired_nav[r0:r1, c0:c1] = False
                    repaired_nav[start_rc] = True
                    repaired_nav[goal_rc] = True
                    rep_raw = self._astar(
                        start_rc, goal_rc, repaired_nav, strat["cost_grid"], grid=grid, lane_follow_factor=lff
                    )
                    if rep_raw is not None:
                        rep_smooth = self._smooth_path_los(
                            rep_raw, repaired_nav, strat["cost_grid"], grid=grid, lane_follow_factor=lff
                        )
                        rep_wps = _rc_to_waypoints(rep_smooth)
                        rep_comp = _eval_compliance(rep_wps)
                        if rep_comp["bathymetry_profile_s102"]["ukc_violation_count"] > 0:
                            rep_raw_wps = _rc_to_waypoints(rep_raw)
                            rep_raw_comp = _eval_compliance(rep_raw_wps)
                            if (
                                rep_raw_comp["bathymetry_profile_s102"]["ukc_violation_count"]
                                < rep_comp["bathymetry_profile_s102"]["ukc_violation_count"]
                            ):
                                rep_wps = rep_raw_wps
                                rep_comp = rep_raw_comp
                        if rep_comp["bathymetry_profile_s102"]["ukc_violation_count"] < best_ukc_viol:
                            waypoints = rep_wps
                            compliance = rep_comp

            # 统计航程、最大转向角与预计耗时
            total_m = 0.0
            bearings: list[float] = []
            for i in range(len(waypoints) - 1):
                leg_m = _haversine_m(waypoints[i][0], waypoints[i][1], waypoints[i + 1][0], waypoints[i + 1][1])
                total_m += leg_m
                if leg_m > 1.0:
                    bearings.append(_bearing_deg(waypoints[i][0], waypoints[i][1], waypoints[i + 1][0], waypoints[i + 1][1]))
            max_turn = max(
                (_angle_diff_deg(bearings[i], bearings[i + 1]) for i in range(len(bearings) - 1)),
                default=0.0,
            )
            dist_nm = round(total_m / NM_TO_M, 3)
            eta_min = round((dist_nm / max(0.5, strat["speed_kn"])) * 60.0, 1)

            dyn_eval = _evaluate_route_vs_targets(waypoints, strat["speed_kn"], dynamic_targets or [])
            bathy = compliance["bathymetry_profile_s102"]
            s101_c = compliance["s101_compliance"]

            plan_id = f"plan_{batch_token}_{strat['suffix']}"
            metrics = {
                "distance_nm": dist_nm,
                "detour_nm": round(max(0.0, dist_nm - direct_dist_nm), 3),
                "recommended_max_speed_kn": strat["speed_kn"],
                "estimated_time_min": eta_min,
                "waypoint_count": len(waypoints),
                "max_turn_angle_deg": round(max_turn, 1),
                "min_depth_5m_grid_m": bathy["min_depth_m"],
                "min_ukc_m": bathy["min_ukc_m"],
                "ukc_violation_count": bathy["ukc_violation_count"],
                "s101_critical_hazards": s101_c["critical_hazard_count"],
                "s101_nav_corridors_used": s101_c["nav_corridor_count"],
                "corridor_coverage_pct": round(float(s101_c.get("corridor_coverage_ratio") or 0.0) * 100.0, 1),
                "tss_wrong_way_count": int(s101_c.get("tss_wrong_way_count") or 0),
                "separation_crossing_count": int(s101_c.get("separation_crossing_count") or 0),
                "compliant": compliance["compliant"],
                "risk_level": compliance["risk_level"],
                "dynamic_min_dcpa_nm": dyn_eval["min_dcpa_nm"],
            }

            cached = _CachedPlan(
                plan_id=plan_id,
                created_at=time.monotonic(),
                strategy=strat["key"],
                label=strat["label"],
                waypoints=waypoints,
                recommended_max_speed_kn=strat["speed_kn"],
                request_params={
                    "start": [start_lat, start_lon],
                    "goal": [goal_lat, goal_lon],
                    "draft_m": draft_m,
                    "tide_m": tide_m,
                    "squat_m": squat_m,
                    "safety_margin_m": safety_margin_m,
                    "min_dcpa_nm": min_dcpa_nm,
                    "dynamic_targets": list(dynamic_targets or []),
                    "no_go_zones": list(no_go_zones or []),
                },
                metrics=metrics,
                compliance_report=compliance,
                dynamic_eval=dyn_eval,
            )
            self._store_plan(cached)

            candidates_out.append(
                {
                    "plan_id": plan_id,
                    "strategy": strat["key"],
                    "label": strat["label"],
                    "waypoints": waypoints,
                    "metrics": metrics,
                    "dynamic_encounters": dyn_eval["encounters"],
                    "suggested_regulation_topics": compliance["suggested_regulation_topics"],
                }
            )

        if not candidates_out:
            return {
                "ok": False,
                "engine": ROUTING_ENGINE,
                "error": "未能在当前水深与障碍约束下找到连通安全航线，请检查吃水、潮高或禁航区设置",
                "required_chart_depth_m": round(req_chart_depth, 3),
            }

        return {
            "ok": True,
            "engine": ROUTING_ENGINE,
            "s102_dataset_id": grid.dataset_id,
            "direct_distance_nm": direct_dist_nm,
            "required_chart_depth_m": round(req_chart_depth, 3),
            "candidate_count": len(candidates_out),
            "candidates": candidates_out,
            "next_step_hint": (
                "请结合法规、水深冗余、航程与会遇风险对比各候选方案，"
                "然后调用 select_and_validate_plan 仅传入选定的 plan_id（切勿手写经纬度），由安全护栏校验并输出最终决策包。"
            ),
        }

    def get_plan_detail(self, plan_id: str) -> dict[str, Any]:
        """按 plan_id 查阅已缓存候选方案的完整航路点、逐段航向距离与合规校核明细。"""
        plan = self._load_plan(plan_id.strip())
        if plan is None:
            raise ValueError(f"未找到有效方案 ID：{plan_id}（可能不存在或已过期，请先调用 generate_route_candidates）")

        legs: list[dict[str, Any]] = []
        for i in range(len(plan.waypoints) - 1):
            p0, p1 = plan.waypoints[i], plan.waypoints[i + 1]
            dist_nm = round(_haversine_m(p0[0], p0[1], p1[0], p1[1]) / NM_TO_M, 3)
            brg = round(_bearing_deg(p0[0], p0[1], p1[0], p1[1]), 1)
            legs.append({"leg": i + 1, "from": p0, "to": p1, "distance_nm": dist_nm, "bearing_deg": brg})

        return {
            "ok": True,
            "plan_id": plan.plan_id,
            "strategy": plan.strategy,
            "label": plan.label,
            "waypoints": plan.waypoints,
            "legs": legs,
            "metrics": plan.metrics,
            "dynamic_eval": plan.dynamic_eval,
            "compliance_report": plan.compliance_report,
        }

    def select_and_validate_plan(
        self,
        plan_id: str,
        *,
        override_max_speed_kn: float | None = None,
        min_dcpa_nm: float | None = None,
        colregs_role: str = "normal",
        legal_citations: list[str] | None = None,
        rationale: str = "",
        draft_m: float | None = None,
        tide_m: float | None = None,
        squat_m: float | None = None,
        safety_margin_m: float | None = None,
        no_go_zones: list[dict[str, Any]] | None = None,
        dynamic_targets: list[dict[str, Any]] | None = None,
        max_allowed_turn_deg: float = 110.0,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """按 plan_id 锁定方案、原样回填确定性坐标，并使用最新约束执行 Safety Shield 二次硬校验，输出可执行决策包。"""
        plan = self._load_plan(plan_id.strip())
        if plan is None:
            raise ValueError(f"方案 ID 无效或已过期：{plan_id}，严禁绕过规划器手写航路点")

        params = dict(plan.request_params)
        eff_draft = params["draft_m"] if draft_m is None else draft_m
        eff_tide = params["tide_m"] if tide_m is None else tide_m
        eff_squat = params["squat_m"] if squat_m is None else squat_m
        eff_margin = params["safety_margin_m"] if safety_margin_m is None else safety_margin_m
        eff_speed = plan.recommended_max_speed_kn if override_max_speed_kn is None else override_max_speed_kn
        eff_dcpa = params["min_dcpa_nm"] if min_dcpa_nm is None else min_dcpa_nm
        eff_no_go_zones = params.get("no_go_zones") if no_go_zones is None else no_go_zones
        eff_targets = params.get("dynamic_targets") if dynamic_targets is None else dynamic_targets

        # Safety Shield 二次硬校验：始终用最新吃水/潮高及实时禁航区对原样回填的 waypoints 重跑 5m S-102 + S-101 校核
        fresh_compliance = self._chart_repo.check_route_compliance(
            plan.waypoints,
            draft_m=eff_draft,
            tide_m=eff_tide,
            squat_m=eff_squat,
            safety_margin_m=eff_margin,
            sample_step_m=25.0,
            corridor_width_m=80.0,
            no_go_zones=eff_no_go_zones,
        )

        # 若外部传入最新动态他船或覆盖了航速，重算动态会遇 DCPA
        fresh_dyn_eval = (
            _evaluate_route_vs_targets(plan.waypoints, eff_speed, eff_targets or [])
            if (dynamic_targets is not None or override_max_speed_kn is not None)
            else plan.dynamic_eval
        )

        shield_issues: list[str] = []
        bathy = fresh_compliance["bathymetry_profile_s102"]
        s101_c = fresh_compliance["s101_compliance"]

        if bathy["ukc_violation_count"] > 0:
            shield_issues.append(
                f"S-102 5m 精细水深校核存在 {bathy['ukc_violation_count']} 处 UKC 违约（最小 UKC={bathy['min_ukc_m']}m < {eff_margin}m）"
            )
        if s101_c.get("custom_nogo_violation_count", 0) > 0:
            shield_issues.append("航线侵入了人工划定的临时管控禁航区")
        if s101_c.get("tss_wrong_way_count", 0) > 0:
            shield_issues.append(
                f"违反 COLREGs 第10条分道通航制：存在 {s101_c['tss_wrong_way_count']} 处单向航道逆流向行驶"
            )
        if s101_c.get("separation_crossing_count", 0) > 0:
            shield_issues.append("违反分道通航制：航线跨越了分道通航分隔线/分隔带")
        if s101_c["critical_hazard_count"] > 0:
            codes = sorted({h["feature_code"] for h in s101_c["critical_hazards"]})
            shield_issues.append(f"S-101 航线走廊命中关键障碍物：{', '.join(codes)}")
        if not fresh_compliance["compliant"] and not shield_issues:
            shield_issues.append(f"S-101 合规校核未通过（风险等级 {fresh_compliance['risk_level']}）")

        max_turn = float(plan.metrics.get("max_turn_angle_deg") or 0.0)
        if max_turn > max_allowed_turn_deg:
            shield_issues.append(f"最大单点转向角 {max_turn:.1f}° 超过允许上限 {max_allowed_turn_deg:.1f}°")

        dyn_min_dcpa = fresh_dyn_eval.get("min_dcpa_nm")
        if dyn_min_dcpa is not None and float(dyn_min_dcpa) < eff_dcpa:
            shield_issues.append(f"与动态目标最小会遇距离 {dyn_min_dcpa}nm 小于安全门槛 {eff_dcpa}nm")

        shield_passed = len(shield_issues) == 0
        requires_approval = (not shield_passed) or (fresh_compliance["risk_level"] in {"MEDIUM", "HIGH", "CRITICAL"}) or (
            colregs_role != "normal"
        )
        if not shield_passed:
            decision_status = "BLOCKED_BY_SAFETY_SHIELD"
            approval_status = "BLOCKED"
        elif requires_approval:
            decision_status = "PENDING_HUMAN_APPROVAL"
            approval_status = "PENDING_HUMAN_APPROVAL"
        else:
            decision_status = "READY_FOR_DISPATCH"
            approval_status = "AUTO_READY"

        result = {
            "engine": ROUTING_ENGINE,
            "decision_id": f"dec_{uuid.uuid4().hex[:10]}",
            "status": decision_status,
            "approval_status": approval_status,
            "shield_passed": shield_passed,
            "shield_issues": shield_issues,
            "requires_human_approval": requires_approval,
            "selected_plan_id": plan.plan_id,
            "strategy": plan.strategy,
            "decision_package": {
                "waypoints": [list(pt) for pt in plan.waypoints],
                "constraints": {
                    "max_speed_kn": round(eff_speed, 2),
                    "min_dcpa_nm": round(eff_dcpa, 3),
                    "colregs_role": colregs_role,
                    "draft_m": eff_draft,
                    "tide_m": eff_tide,
                    "safety_margin_m": eff_margin,
                },
                "fallback_mode": "REDUCE_SPEED_AND_HOLD_COURSE",
                "legal_citations": list(legal_citations or []),
                "rationale": rationale.strip(),
            },
            "verified_metrics": {
                "distance_nm": plan.metrics["distance_nm"],
                "min_depth_5m_m": bathy["min_depth_m"],
                "min_ukc_m": bathy["min_ukc_m"],
                "corridor_coverage_pct": round(float(s101_c.get("corridor_coverage_ratio") or 0.0) * 100.0, 1),
                "tss_wrong_way_count": int(s101_c.get("tss_wrong_way_count") or 0),
                "risk_level": fresh_compliance["risk_level"],
                "max_turn_angle_deg": max_turn,
                "dynamic_min_dcpa_nm": dyn_min_dcpa,
            },
            "suggested_regulation_topics": fresh_compliance["suggested_regulation_topics"],
        }
        if self._plan_store is not None:
            self._plan_store.save_decision(result, session_id=session_id)
        return result
