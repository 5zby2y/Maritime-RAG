"""通用 AIS 跳点与短跳点簇清洗算法（严格等价迁移自 universal_ais_jump_cleaner.py）。

算法保真约束：
- 保留原脚本全部核心函数、常量、阈值与惩罚公式：
  * 动态规划可行路径（`_plausible_path_keep_numba`：`10.0 * violations + 30.0 * (z1^2 + z2^2 + z3^2)`）
  * 远程跳点簇桥接（`bridge_remote_jump_cluster`：两端强跳边 `>= 40.0`）
  * 有界短回返搜索 + 双异常边运动学验证（`remove_short_return` + `short_return_has_kinematic_evidence`）
  * 局部假折返噪点逐次清除（`local_reversal_candidate` + `remove_local_reversal_noise`）
  * 多证据航段初筛（`quick_segment_screen` + 500 m 等距平面锚点 `segment_turn_angle_p95`）
  * 稳健自标定阈值（`learn_thresholds`：无外部正常参照时取 97.5% 分位，与原版完全一致）
- 严禁修改输入 DataFrame，所有清洗均非破坏性执行，并返回独立清洗轨与精确剔除跳点清单。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - 当前环境已安装 numba，保留纯 Python 兼容回退
    NUMBA_AVAILABLE = False

    def njit(*jit_args: Any, **jit_kwargs: Any):  # type: ignore[misc]
        def decorator(func: Any) -> Any:
            return func

        if jit_args and callable(jit_args[0]):
            return jit_args[0]
        return decorator


ALGORITHM_VERSION = "universal_ais_jump_cleaner_v1"
EARTH_KM = 6371.0088
EARTH_M = EARTH_KM * 1000.0
KM_PER_NM = 1.852


@njit(cache=False, nogil=True)
def _haversine_scalar_numba(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    a = math.sin((p2 - p1) / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    a = min(1.0, max(0.0, a))
    return 2.0 * EARTH_KM * math.asin(math.sqrt(a))


@njit(cache=False, nogil=True)
def _plausible_path_keep_numba(
    lon: np.ndarray,
    lat: np.ndarray,
    speed: np.ndarray,
    times_ns: np.ndarray,
    speed_threshold: float,
    residual_threshold: float,
    ratio_threshold: float,
    max_bypass: int,
) -> np.ndarray:
    """动态规划核心；Numba 可用时编译为机器码（与原脚本逐项等价）。"""
    n = len(lon)
    dp = np.ones(n, dtype=np.float64)
    parent = np.full(n, -1, dtype=np.int64)
    for j in range(1, n):
        start = max(0, j - max_bypass - 1)
        for i in range(start, j):
            dt = (times_ns[j] - times_ns[i]) / 1_000_000_000.0
            if dt <= 0:
                cost = 1e12
            else:
                dist = _haversine_scalar_numba(lon[i], lat[i], lon[j], lat[j])
                v = dist / dt * 1943.844492
                reported = (speed[i] + speed[j]) / 2.0
                res = abs(v - reported)
                ratio = v / max(reported, 1.0)
                z1 = max(0.0, v / speed_threshold - 1.0)
                z2 = max(0.0, res / residual_threshold - 1.0)
                z3 = max(0.0, ratio / ratio_threshold - 1.0) if reported > 2.0 else 0.0
                violations = 1 if (z1 > 0 or z2 > 0 or z3 > 0) else 0
                cost = 10.0 * violations + 30.0 * (z1 * z1 + z2 * z2 + z3 * z3)
            score = dp[i] + 1.0 - cost
            if score > dp[j]:
                dp[j] = score
                parent[j] = i
    keep = np.zeros(n, dtype=np.bool_)
    k = int(np.argmax(dp))
    while k >= 0:
        keep[k] = True
        k = parent[k]
    return keep


@njit(cache=False, nogil=True)
def _bearing_scalar_numba(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    value = math.degrees(math.atan2(y, x)) + 360.0
    return value % 360.0


@njit(cache=False, nogil=True)
def _remove_short_return_numba(
    lon: np.ndarray,
    lat: np.ndarray,
    times_ns: np.ndarray,
    max_minutes: float,
) -> np.ndarray:
    """Numba implementation of the bounded short-return search."""
    n = len(lon)
    if n < 5:
        return np.empty(0, dtype=np.int64)

    step = np.empty(n - 1, dtype=np.float64)
    for i in range(n - 1):
        step[i] = _haversine_scalar_numba(lon[i], lat[i], lon[i + 1], lat[i + 1])
    cum = np.empty(n, dtype=np.float64)
    cum[0] = 0.0
    for i in range(1, n):
        cum[i] = cum[i - 1] + step[i - 1]

    best_score = -1.0
    best_a = -1
    best_b = -1
    max_seconds = max_minutes * 60.0
    for a in range(1, n - 3):
        upper = min(n - 1, a + 31)
        for b in range(a + 2, upper):
            if (times_ns[b] - times_ns[a]) / 1_000_000_000.0 > max_seconds:
                break
            path = cum[b] - cum[a]
            close = _haversine_scalar_numba(lon[a], lat[a], lon[b], lat[b])
            if path < 0.8 or close > 0.25 or close / max(path, 1e-9) > 0.18:
                continue
            before = _bearing_scalar_numba(lon[a - 1], lat[a - 1], lon[a], lat[a])
            after = _bearing_scalar_numba(lon[b], lat[b], lon[b + 1], lat[b + 1])
            turn = abs((before - after + 180.0) % 360.0 - 180.0)
            if turn > 55.0:
                continue
            score = path / max(close, 0.03)
            if score > best_score:
                best_score = score
                best_a = a
                best_b = b
    if best_a < 0:
        return np.empty(0, dtype=np.int64)
    return np.arange(best_a + 1, best_b, dtype=np.int64)


@njit(cache=False, nogil=True)
def _geometry_anchor_indices_numba(x: np.ndarray, y: np.ndarray, min_distance_m: float) -> np.ndarray:
    """按空间距离抽取几何锚点，与特征计算文件的 500 m 基线一致。"""
    n = len(x)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    temp = np.empty(n, dtype=np.int64)
    temp[0] = 0
    count = 1
    last = 0
    min_d2 = min_distance_m * min_distance_m
    for i in range(1, n):
        dx = x[i] - x[last]
        dy = y[i] - y[last]
        if dx * dx + dy * dy >= min_d2:
            temp[count] = i
            count += 1
            last = i
    return temp[:count]


def project_aeqd(lon_deg: np.ndarray, lat_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """将单航段经纬度投影到局部等距平面，单位为米。"""
    lon = np.unwrap(np.radians(lon_deg))
    lat = np.radians(lat_deg)
    lon0 = float(np.mean(lon))
    lat0 = float(np.mean(lat))
    dlon = lon - lon0
    sin_lat0 = np.sin(lat0)
    cos_lat0 = np.cos(lat0)
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    cos_c = np.clip(sin_lat0 * sin_lat + cos_lat0 * cos_lat * np.cos(dlon), -1.0, 1.0)
    c = np.arccos(cos_c)
    sin_c = np.sin(c)
    k = np.ones_like(c)
    mask = np.abs(sin_c) > 1e-12
    k[mask] = c[mask] / sin_c[mask]
    x = EARTH_M * k * cos_lat * np.sin(dlon)
    y = EARTH_M * k * (cos_lat0 * sin_lat - sin_lat0 * cos_lat * np.cos(dlon))
    return x.astype(np.float64, copy=False), y.astype(np.float64, copy=False)


def segment_turn_angle_p95(g: pd.DataFrame, baseline_m: float = 500.0) -> float:
    """按照 500 m 空间锚点定义计算航段 turn_angle_p95。"""
    if len(g) < 3:
        return 0.0
    lon = g.lon.to_numpy(float)
    lat = g.lat.to_numpy(float)
    x, y = project_aeqd(lon, lat)
    anchor_idx = _geometry_anchor_indices_numba(x, y, float(baseline_m))
    if len(anchor_idx) < 3:
        return 0.0
    gx = x[anchor_idx]
    gy = y[anchor_idx]
    gdx = np.diff(gx)
    gdy = np.diff(gy)
    if len(gdx) < 2:
        return 0.0
    dot = gdx[:-1] * gdx[1:] + gdy[:-1] * gdy[1:]
    cross = gdx[:-1] * gdy[1:] - gdy[:-1] * gdx[1:]
    turn = np.degrees(np.arctan2(np.abs(cross), dot))
    turn = turn[np.isfinite(turn)]
    return float(np.percentile(turn, 95)) if len(turn) else 0.0


def haversine(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def bearing(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def angle_diff(a: Any, b: Any) -> Any:
    return np.abs((a - b + 180) % 360 - 180)


def ensure_time_sorted(g: pd.DataFrame) -> pd.DataFrame:
    return g if g.updatetime.is_monotonic_increasing else g.sort_values("updatetime", kind="stable")


def edge_frame(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values(["segment_id", "updatetime"], kind="stable")
    g = d.groupby("segment_id", sort=False)
    plon, plat, pt, ps = g.lon.shift(), g.lat.shift(), g.updatetime.shift(), g.speed.shift()
    dt = (d.updatetime - pt).dt.total_seconds()
    dist = haversine(plon, plat, d.lon, d.lat)
    implied = dist / dt * 1943.844492
    reported = (ps + d.speed) / 2
    return pd.DataFrame(
        {
            "dt": dt,
            "distance": dist,
            "implied": implied,
            "residual": (implied - reported).abs(),
            "ratio": implied / reported.clip(lower=1),
            "reported": reported,
        }
    )


def learn_thresholds(
    input_df: pd.DataFrame,
    normal_df: pd.DataFrame | None = None,
    q: float = 0.995,
) -> dict[str, Any]:
    e = edge_frame(normal_df if normal_df is not None else input_df)
    valid = e[(e.dt > 0) & np.isfinite(e.implied)].copy()
    if valid.empty:
        return {
            "speed_threshold": 30.0,
            "residual_threshold": 10.0,
            "speed_ratio_threshold": 2.5,
            "calibration_source": "empty_fallback",
            "calibration_quantile": q if normal_df is not None else 0.975,
            "calibration_edges": 0,
        }
    if normal_df is not None:
        speed = float(valid.implied.quantile(q))
        res = float(valid.residual.quantile(q))
        r_series = valid.loc[valid.reported > 2, "ratio"]
        ratio = float(r_series.quantile(q)) if len(r_series) else 1.2
        source = "normal_reference"
    else:
        speed = float(valid.implied.quantile(0.975))
        res = float(valid.residual.quantile(0.975))
        r_series = valid.loc[valid.reported > 2, "ratio"]
        ratio = float(r_series.quantile(0.975)) if len(r_series) else 1.2
        source = "robust_input_97.5_percentile"
    return {
        "speed_threshold": max(speed, 1.0),
        "residual_threshold": max(res, 1.0),
        "speed_ratio_threshold": max(ratio, 1.2),
        "calibration_source": source,
        "calibration_quantile": q if normal_df is not None else 0.975,
        "calibration_edges": int(len(valid)),
    }


def transition(g: pd.DataFrame, i: int, j: int) -> tuple[float, float, float]:
    dt = (g.updatetime.iloc[j] - g.updatetime.iloc[i]).total_seconds()
    if dt <= 0:
        return np.inf, np.inf, np.inf
    dist = float(haversine(g.lon.iloc[i], g.lat.iloc[i], g.lon.iloc[j], g.lat.iloc[j]))
    v = dist / dt * 1943.844492
    reported = (g.speed.iloc[i] + g.speed.iloc[j]) / 2
    return v, abs(v - reported), v / max(reported, 1.0)


def edge_cost(g: pd.DataFrame, i: int, j: int, t: dict[str, Any]) -> float:
    v, r, q = transition(g, i, j)
    if not np.isfinite(v):
        return 1e12
    z = [
        max(0.0, v / t["speed_threshold"] - 1),
        max(0.0, r / t["residual_threshold"] - 1),
        max(0.0, q / t["speed_ratio_threshold"] - 1) if (g.speed.iloc[i] + g.speed.iloc[j]) / 2 > 2 else 0.0,
    ]
    return float(10 * sum(x > 0 for x in z) + 30 * sum(x * x for x in z))


def quick_segment_screen(
    g: pd.DataFrame,
    t: dict[str, Any],
    turn_p95_force: float = 120.0,
    geometry_baseline_m: float = 500.0,
) -> tuple[bool, str, float]:
    """多证据航段筛查，避免单条轻微越界阻止正常航段快速通过。"""
    g = ensure_time_sorted(g)
    n = len(g)
    if n < 3:
        return False, "TOO_SHORT_FAST_PASS", 0.0

    lon = g.lon.to_numpy(float)
    lat = g.lat.to_numpy(float)
    speed = g.speed.to_numpy(float)
    times = g.updatetime.to_numpy(dtype="datetime64[ns]")
    dt = np.diff(times) / np.timedelta64(1, "s")
    step = haversine(lon[:-1], lat[:-1], lon[1:], lat[1:])
    valid = (dt > 0) & np.isfinite(dt) & np.isfinite(step)
    implied = np.full(n - 1, np.nan, dtype=float)
    implied[valid] = step[valid] / dt[valid] * 1943.844492
    reported = (speed[:-1] + speed[1:]) / 2
    residual = np.abs(implied - reported)
    ratio = implied / np.maximum(reported, 1.0)

    soft = valid & (
        (implied > t["speed_threshold"])
        | (residual > t["residual_threshold"])
        | ((reported > 2) & (ratio > t["speed_ratio_threshold"]))
    )
    hard = valid & (
        (implied > max(35.0, 1.25 * t["speed_threshold"]))
        | (residual > 1.5 * t["residual_threshold"])
        | ((reported > 2) & (ratio > 1.5 * t["speed_ratio_threshold"]))
    )
    consecutive_soft = soft[:-1] & soft[1:] if len(soft) >= 2 else np.empty(0, dtype=bool)
    soft_count = int(soft.sum())
    soft_limit = max(2, int(np.ceil(len(soft) * 0.01)))

    turn_p95 = segment_turn_angle_p95(g, baseline_m=geometry_baseline_m)
    if turn_p95 >= turn_p95_force:
        return True, "TURN_ANGLE_P95_FORCE", turn_p95
    if np.any(hard):
        return True, "HARD_KINEMATIC_EDGE", turn_p95
    if np.any(consecutive_soft):
        return True, "CONSECUTIVE_SOFT_EDGES", turn_p95
    if soft_count >= soft_limit:
        return True, "EXCESS_SOFT_EDGES", turn_p95

    if n >= 3:
        bridge = haversine(lon[:-2], lat[:-2], lon[2:], lat[2:])
        min_leg = np.minimum(step[:-1], step[1:])
        aba = (min_leg > 0.8) & (step[:-1] + step[1:] > np.maximum(3.0, 6.0 * bridge))
        if np.any(aba):
            return True, "ABA_JUMP_OR_RETURN", turn_p95

    return False, "FAST_PASS", turn_p95


def plausible_path(g: pd.DataFrame, t: dict[str, Any], max_bypass: int = 30) -> tuple[pd.DataFrame, np.ndarray]:
    g = ensure_time_sorted(g).reset_index(drop=True)
    n = len(g)
    if n < 3:
        return g, np.ones(n, dtype=bool)
    lon = g.lon.to_numpy(float)
    lat = g.lat.to_numpy(float)
    speed = g.speed.to_numpy(float)
    times_ns = g.updatetime.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    keep = _plausible_path_keep_numba(
        lon,
        lat,
        speed,
        times_ns,
        float(t["speed_threshold"]),
        float(t["residual_threshold"]),
        float(t["speed_ratio_threshold"]),
        int(max_bypass),
    )
    return g, keep


def short_return_has_kinematic_evidence(g: pd.DataFrame, drop: np.ndarray, t: dict[str, Any]) -> bool:
    if len(drop) == 0 or len(g) < 3:
        return False
    left = max(0, int(drop[0]) - 1)
    right = min(len(g) - 1, int(drop[-1]) + 1)
    if right - left < 2:
        return False
    c = g.iloc[left : right + 1]
    lon = c.lon.to_numpy(float)
    lat = c.lat.to_numpy(float)
    speed = c.speed.to_numpy(float)
    times = c.updatetime.to_numpy(dtype="datetime64[ns]")
    dt = np.diff(times) / np.timedelta64(1, "s")
    step = haversine(lon[:-1], lat[:-1], lon[1:], lat[1:])
    valid = (dt > 0) & np.isfinite(dt) & np.isfinite(step)
    implied = np.full(len(step), np.nan, dtype=float)
    implied[valid] = step[valid] / dt[valid] * 1943.844492
    reported = (speed[:-1] + speed[1:]) / 2.0
    residual = np.abs(implied - reported)
    ratio = implied / np.maximum(reported, 1.0)
    hard = valid & (
        (implied > max(35.0, 1.25 * t["speed_threshold"]))
        | ((reported > 2) & (residual > 1.5 * t["residual_threshold"]) & (ratio > 1.5 * t["speed_ratio_threshold"]))
    )
    return int(hard.sum()) >= 2


def remove_short_return(g: pd.DataFrame, t: dict[str, Any], max_minutes: int = 20) -> np.ndarray:
    n = len(g)
    if n < 5:
        return np.array([], dtype=int)
    if NUMBA_AVAILABLE:
        times_ns = g.updatetime.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        drop = _remove_short_return_numba(
            g.lon.to_numpy(dtype=np.float64),
            g.lat.to_numpy(dtype=np.float64),
            times_ns,
            float(max_minutes),
        )
    else:
        lon, lat = g.lon.to_numpy(), g.lat.to_numpy()
        step = haversine(lon[:-1], lat[:-1], lon[1:], lat[1:])
        cum = np.r_[0, np.cumsum(step)]
        best = None
        for a in range(1, n - 3):
            for b in range(a + 2, min(n - 1, a + 31)):
                if (g.updatetime.iloc[b] - g.updatetime.iloc[a]).total_seconds() > max_minutes * 60:
                    break
                path = float(cum[b] - cum[a])
                close = float(haversine(lon[a], lat[a], lon[b], lat[b]))
                if path < 0.8 or close > 0.25 or close / max(path, 1e-9) > 0.18:
                    continue
                before = bearing(lon[a - 1], lat[a - 1], lon[a], lat[a])
                after = bearing(lon[b], lat[b], lon[b + 1], lat[b + 1])
                if angle_diff(before, after) > 55:
                    continue
                score = path / max(close, 0.03)
                if best is None or score > best[0]:
                    best = (score, np.arange(a + 1, b))
        drop = np.array([], dtype=int) if best is None else best[1]
    if len(drop) and not short_return_has_kinematic_evidence(g, drop, t):
        return np.array([], dtype=int)
    return drop


def local_reversal_candidate(
    g: pd.DataFrame,
    angle_threshold: float = 155.0,
    min_leg_km: float = 0.25,
    detour_ratio_threshold: float = 1.25,
    course_error_threshold: float = 100.0,
    geometric_angle_threshold: float = 165.0,
    geometric_detour_threshold: float = 3.0,
) -> dict[str, Any] | None:
    g = ensure_time_sorted(g).reset_index(drop=True)
    n = len(g)
    if n < 3:
        return None
    lon = g.lon.to_numpy(float)
    lat = g.lat.to_numpy(float)
    course = g.course.to_numpy(float)
    leg = haversine(lon[:-1], lat[:-1], lon[1:], lat[1:])
    direction = bearing(lon[:-1], lat[:-1], lon[1:], lat[1:])
    turn = angle_diff(direction[:-1], direction[1:])
    bridge = haversine(lon[:-2], lat[:-2], lon[2:], lat[2:])
    detour = (leg[:-1] + leg[1:]) / np.maximum(bridge, 0.05)
    min_leg = np.minimum(leg[:-1], leg[1:])
    incoming_error = angle_diff(direction[:-1], course[:-2])
    outgoing_error = angle_diff(direction[1:], course[1:-1])
    course_error = np.maximum(incoming_error, outgoing_error)

    course_conflict = (
        (turn >= angle_threshold)
        & (min_leg >= min_leg_km)
        & (detour >= detour_ratio_threshold)
        & (course_error >= course_error_threshold)
    )
    strong_geometric = (
        (turn >= geometric_angle_threshold)
        & (min_leg >= max(0.30, min_leg_km))
        & (detour >= geometric_detour_threshold)
        & (course_error >= min(75.0, course_error_threshold))
    )
    candidate = course_conflict | strong_geometric
    if not np.any(candidate):
        return None
    score = 2.0 * turn / 180.0 + np.log1p(detour) + course_error / 180.0
    score[~candidate] = -np.inf
    local_index = int(np.argmax(score))
    point_index = local_index + 1
    return {
        "point_index": point_index,
        "turn_angle": float(turn[local_index]),
        "detour_ratio": float(detour[local_index]),
        "min_leg_km": float(min_leg[local_index]),
        "course_error": float(course_error[local_index]),
        "score": float(score[local_index]),
    }


def remove_local_reversal_noise(
    g: pd.DataFrame,
    max_remove: int,
    angle_threshold: float = 155.0,
    min_leg_km: float = 0.25,
    detour_ratio_threshold: float = 1.25,
    course_error_threshold: float = 100.0,
    geometric_angle_threshold: float = 165.0,
    geometric_detour_threshold: float = 3.0,
) -> tuple[pd.DataFrame, int]:
    active = ensure_time_sorted(g).reset_index(drop=True)
    removed = 0
    while removed < max_remove and len(active) >= 3:
        candidate = local_reversal_candidate(
            active,
            angle_threshold=angle_threshold,
            min_leg_km=min_leg_km,
            detour_ratio_threshold=detour_ratio_threshold,
            course_error_threshold=course_error_threshold,
            geometric_angle_threshold=geometric_angle_threshold,
            geometric_detour_threshold=geometric_detour_threshold,
        )
        if candidate is None:
            break
        active = active.drop(index=candidate["point_index"]).reset_index(drop=True)
        removed += 1
    return active, removed


def _adjacent_edge_costs(active: pd.DataFrame, t: dict[str, Any]) -> np.ndarray:
    """向量化预计算相邻边代价（与逐边调用 edge_cost(active, k, k+1, t) 数学完全等价）。"""
    n = len(active)
    if n < 2:
        return np.empty(0, dtype=np.float64)
    lon = active.lon.to_numpy(float)
    lat = active.lat.to_numpy(float)
    speed = active.speed.to_numpy(float)
    times = active.updatetime.to_numpy(dtype="datetime64[ns]")
    dt = np.diff(times) / np.timedelta64(1, "s")
    dist = haversine(lon[:-1], lat[:-1], lon[1:], lat[1:])
    costs = np.full(n - 1, 1e12, dtype=np.float64)
    valid = (dt > 0) & np.isfinite(dt) & np.isfinite(dist)
    if np.any(valid):
        v = dist[valid] / dt[valid] * 1943.844492
        rep = (speed[:-1][valid] + speed[1:][valid]) / 2.0
        r = np.abs(v - rep)
        q = v / np.maximum(rep, 1.0)
        z1 = np.maximum(0.0, v / t["speed_threshold"] - 1.0)
        z2 = np.maximum(0.0, r / t["residual_threshold"] - 1.0)
        z3 = np.where(rep > 2.0, np.maximum(0.0, q / t["speed_ratio_threshold"] - 1.0), 0.0)
        violations = (z1 > 0).astype(np.float64) + (z2 > 0).astype(np.float64) + (z3 > 0).astype(np.float64)
        costs[valid] = 10.0 * violations + 30.0 * (z1 * z1 + z2 * z2 + z3 * z3)
    return costs


def bridge_remote_jump_cluster(g: pd.DataFrame, t: dict[str, Any], max_bridge_points: int = 80) -> tuple[pd.DataFrame, int]:
    active = ensure_time_sorted(g).reset_index(drop=True)
    removed = 0
    while len(active) >= 5:
        adj_costs = _adjacent_edge_costs(active, t)
        strong_left = np.flatnonzero(adj_costs >= 40.0)
        if len(strong_left) < 2:
            break
        lon = active.lon.to_numpy(float)
        lat = active.lat.to_numpy(float)
        speed = active.speed.to_numpy(float)
        times_ns = active.updatetime.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        hit = None
        n_act = len(active)
        for i_raw in strong_left:
            i = int(i_raw)
            if i >= n_act - 2:
                break
            j_upper = min(n_act, i + max_bridge_points + 2)
            for j in range(i + 2, j_upper):
                if adj_costs[j - 1] < 40.0:
                    continue
                dt = (times_ns[j] - times_ns[i]) / 1_000_000_000.0
                if dt <= 0:
                    continue
                dist = float(_haversine_scalar_numba(lon[i], lat[i], lon[j], lat[j]))
                v = dist / dt * 1943.844492
                rep = (speed[i] + speed[j]) / 2.0
                r = abs(v - rep)
                q = v / max(rep, 1.0)
                if (
                    v <= 1.15 * t["speed_threshold"]
                    and r <= t["residual_threshold"]
                    and q <= t["speed_ratio_threshold"]
                ):
                    hit = (i, j)
                    break
            if hit:
                break
        if not hit:
            break
        i, j = hit
        active = active.drop(index=range(i + 1, j)).reset_index(drop=True)
        removed += j - i - 1
    return active, removed


def point_clean(
    group: pd.DataFrame,
    t: dict[str, Any],
    max_rounds: int = 12,
    max_bypass: int = 30,
    enable_local_reversal: bool = True,
    local_reversal_angle: float = 155.0,
    local_reversal_min_leg_km: float = 0.25,
    local_reversal_detour_ratio: float = 1.25,
    local_reversal_course_error: float = 100.0,
    local_reversal_geometric_angle: float = 165.0,
    local_reversal_geometric_detour: float = 3.0,
    max_local_reversal_fraction: float = 0.20,
) -> tuple[pd.DataFrame, int, int, int, bool, bool]:
    active = ensure_time_sorted(group).reset_index(drop=True)
    removed_count = 0
    active, bridge_removed = bridge_remote_jump_cluster(active, t, max_bridge_points=max(80, max_bypass))
    removed_count += bridge_removed
    rounds_used = 0
    changed = False
    local_reversal_removed = 0
    local_reversal_cap = (
        min(50, max(1, int(np.ceil(len(active) * max_local_reversal_fraction))))
        if enable_local_reversal
        else 0
    )
    for rnd in range(1, max_rounds + 1):
        rounds_used = rnd
        active, keep = plausible_path(active, t, max_bypass=max_bypass)
        changed = False
        if (~keep).any():
            removed_count += int((~keep).sum())
            active = active.loc[keep].reset_index(drop=True)
            changed = True
        drop = remove_short_return(active, t)
        if len(drop):
            removed_count += len(drop)
            active = active.drop(index=drop).reset_index(drop=True)
            changed = True
        remaining_local_cap = local_reversal_cap - local_reversal_removed
        if remaining_local_cap > 0:
            active, local_removed = remove_local_reversal_noise(
                active,
                max_remove=remaining_local_cap,
                angle_threshold=local_reversal_angle,
                min_leg_km=local_reversal_min_leg_km,
                detour_ratio_threshold=local_reversal_detour_ratio,
                course_error_threshold=local_reversal_course_error,
                geometric_angle_threshold=local_reversal_geometric_angle,
                geometric_detour_threshold=local_reversal_geometric_detour,
            )
            if local_removed:
                removed_count += local_removed
                local_reversal_removed += local_removed
                changed = True
        if not changed:
            break
    hit_round_limit = bool(rounds_used >= max_rounds and changed)
    local_reversal_limit_hit = False
    if enable_local_reversal and local_reversal_removed >= local_reversal_cap:
        local_reversal_limit_hit = (
            local_reversal_candidate(
                active,
                angle_threshold=local_reversal_angle,
                min_leg_km=local_reversal_min_leg_km,
                detour_ratio_threshold=local_reversal_detour_ratio,
                course_error_threshold=local_reversal_course_error,
                geometric_angle_threshold=local_reversal_geometric_angle,
                geometric_detour_threshold=local_reversal_geometric_detour,
            )
            is not None
        )
    return (
        active,
        removed_count,
        local_reversal_removed,
        rounds_used,
        hit_round_limit,
        local_reversal_limit_hit,
    )


def _track_distance_km(df: pd.DataFrame) -> float:
    if len(df) < 2:
        return 0.0
    lon = df.lon.to_numpy(float)
    lat = df.lat.to_numpy(float)
    step = haversine(lon[:-1], lat[:-1], lon[1:], lat[1:])
    return float(np.nansum(step))


def clean_ais_track_dataframe(
    raw_df: pd.DataFrame,
    *,
    thresholds: dict[str, Any] | None = None,
    max_rounds: int = 12,
    max_bypass: int = 30,
    enable_local_reversal: bool = True,
) -> dict[str, Any]:
    """非破坏性清洗单船 AIS 轨迹 DataFrame（绝不修改 raw_df，返回独立清洗轨与剔除跳点）。"""
    if raw_df.empty:
        return {
            "algorithm_version": ALGORITHM_VERSION,
            "calibration": thresholds or learn_thresholds(pd.DataFrame(columns=["segment_id", "updatetime", "lon", "lat", "speed"])),
            "cleaned_df": raw_df.copy(),
            "removed_df": raw_df.copy(),
            "diagnostics": {
                "screen_triggered": False,
                "screen_reason": "EMPTY_TRACK",
                "raw_point_count": 0,
                "cleaned_point_count": 0,
                "removed_count": 0,
                "removed_ratio_pct": 0.0,
                "local_reversal_removed": 0,
                "rounds_used": 0,
                "hit_round_limit": False,
                "local_reversal_limit_hit": False,
                "raw_distance_nm": 0.0,
                "cleaned_distance_nm": 0.0,
                "distance_reduction_nm": 0.0,
                "raw_turn_angle_p95": 0.0,
                "cleaned_turn_angle_p95": 0.0,
            },
        }

    df = raw_df.copy()
    if "segment_id" not in df.columns:
        df["segment_id"] = "track_0"
    df["updatetime"] = pd.to_datetime(df["updatetime"], errors="coerce")
    for col in ("lon", "lat", "speed", "course"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    df = df.dropna(subset=["updatetime", "lon", "lat"]).copy()
    med_spd = float(df["speed"].median()) if df["speed"].notna().any() else 0.0
    df["speed"] = df["speed"].fillna(med_spd).clip(lower=0.0)
    df["course"] = df["course"].fillna(0.0) % 360.0
    df = ensure_time_sorted(df).reset_index(drop=True)
    df["_source_row"] = np.arange(len(df), dtype=np.int64)

    t_cfg = dict(thresholds) if thresholds is not None else learn_thresholds(df)
    need_clean, screen_reason, raw_turn_p95 = quick_segment_screen(df, t_cfg)
    raw_dist_km = _track_distance_km(df)

    if not need_clean:
        cleaned_df = df.copy()
        removed_df = df.iloc[0:0].copy()
        removed_count = 0
        local_rev_removed = 0
        rounds_used = 0
        hit_round_limit = False
        local_rev_limit_hit = False
    else:
        (
            cleaned_df,
            removed_count,
            local_rev_removed,
            rounds_used,
            hit_round_limit,
            local_rev_limit_hit,
        ) = point_clean(
            df,
            t_cfg,
            max_rounds=max_rounds,
            max_bypass=max_bypass,
            enable_local_reversal=enable_local_reversal,
        )
        kept_rows = set(int(x) for x in cleaned_df["_source_row"].to_numpy())
        removed_mask = ~df["_source_row"].isin(kept_rows)
        removed_df = df.loc[removed_mask].reset_index(drop=True)

    cleaned_dist_km = _track_distance_km(cleaned_df)
    cleaned_turn_p95 = segment_turn_angle_p95(cleaned_df) if len(cleaned_df) >= 3 else 0.0
    raw_n = len(df)
    cleaned_n = len(cleaned_df)
    removed_n = len(removed_df)

    return {
        "algorithm_version": ALGORITHM_VERSION,
        "calibration": t_cfg,
        "cleaned_df": cleaned_df,
        "removed_df": removed_df,
        "diagnostics": {
            "screen_triggered": bool(need_clean),
            "screen_reason": screen_reason,
            "raw_point_count": raw_n,
            "cleaned_point_count": cleaned_n,
            "removed_count": removed_n,
            "removed_ratio_pct": round((removed_n / raw_n * 100.0) if raw_n > 0 else 0.0, 2),
            "local_reversal_removed": int(local_rev_removed),
            "rounds_used": int(rounds_used),
            "hit_round_limit": bool(hit_round_limit),
            "local_reversal_limit_hit": bool(local_rev_limit_hit),
            "raw_distance_nm": round(raw_dist_km / KM_PER_NM, 3),
            "cleaned_distance_nm": round(cleaned_dist_km / KM_PER_NM, 3),
            "distance_reduction_nm": round(max(0.0, raw_dist_km - cleaned_dist_km) / KM_PER_NM, 3),
            "raw_turn_angle_p95": round(raw_turn_p95, 2),
            "cleaned_turn_angle_p95": round(cleaned_turn_p95, 2),
        },
    }
