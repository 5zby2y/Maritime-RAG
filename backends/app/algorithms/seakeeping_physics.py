"""船舶耐波稳性、风浪失速、油耗及 ITTC/Fujiwara/SNNM 分项阻力物理内核。

严格等价迁移自：
1. `E:\\pythonCode\\wang_suggestion\\next\\env\\physics.py`
   - ERA5 台风内核风速径向修正 (`era5_radial_wind_correction`)
   - 方向性风浪增阻失速 (`wave_added_speed_loss`)
   - 三次方主机 + 辅机油耗估算 (`fuel_consumption_tons`)
   - IMO MSC.1/Circ.1228 C1（骑浪/横甩）& C2（谐摇/参数横摇）及 `T_R / T_E` 共振比
2. `E:\\pythonCode\\wang_suggestion\\1015\\stage3\\typhoon_screening\\physics\\resistance_costs.py`
   - ITTC-1957 静水摩阻近似 (`calm_water_resistance`)
   - ITTC F.4 Fujiwara 风阻 (`fujiwara_coefficient`, `air_resistance`)
   - ITTC G.3 SNNM 波浪增阻 + 等效单向 JONSWAP 谱 (`snnm_regular`, `wave_resistance`)
   - 有效推进阻力功分项积分 (`power_components`) 与发表适用域告警 (`domain_warnings`)

算法保真约束：
- 所有公式常数、适用域阈值、边界条件均与源科研仓逐项一致，未经验证不做改动；
- 明确区分“估算有效阻力功 (kWh)”与“三次方代理油耗 (t)”，绝不将未标定有效功直接解释为实测燃油消耗。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

ALGORITHM_VERSION = "seakeeping_ittc_imo_v1"
NMI_TO_KM = 1.852
KT_TO_MS = 0.514444
KNOT_MS = 0.5144444444444445  # 与 resistance_costs / weather_costs 一致 (1852 / 3600)
KMH_PER_KT = 1.852
G_ACCEL = 9.80665

# 按常见商船船型给出的默认船长/船宽/吃水/自摇周期参考（仅在用户未指定船尺度时显式声明使用）
DEFAULT_VESSEL_DIMS: dict[str, dict[str, float]] = {
    "Container": {"loa_m": 210.0, "beam_m": 32.2, "draught_m": 10.5, "roll_period_s": 14.0},
    "Bulk": {"loa_m": 190.0, "beam_m": 32.0, "draught_m": 10.0, "roll_period_s": 12.5},
    "Tanker": {"loa_m": 185.0, "beam_m": 32.0, "draught_m": 10.2, "roll_period_s": 12.0},
    "General_Cargo": {"loa_m": 135.0, "beam_m": 21.0, "draught_m": 7.5, "roll_period_s": 11.0},
    "Gas_Carrier": {"loa_m": 175.0, "beam_m": 28.0, "draught_m": 9.0, "roll_period_s": 13.0},
    "generic": {"loa_m": 155.0, "beam_m": 24.5, "draught_m": 8.5, "roll_period_s": 12.0},
}


# =========================================================================
# Part A: 严格等价自 next/env/physics.py
# =========================================================================


def haversine_km(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
    r = 6371.0
    dlon = np.radians(lon2 - lon1)
    dlat = np.radians(lat2 - lat1)
    a = (
        np.sin(dlat * 0.5) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon * 0.5) ** 2
    )
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing_deg(lon1: Any, lat1: Any, lon2: Any, lat2: Any) -> Any:
    """Initial compass bearing in [0, 360) deg clockwise from North."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dlon = np.radians(lon2 - lon1)
    y = np.sin(dlon) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlon)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0


def quadrant_r34_km(ship_lon: Any, ship_lat: Any, storm_lon: Any, storm_lat: Any, r34_4quad: np.ndarray) -> Any:
    """JTWC ATCF 象限顺序：0=NE [0,90), 1=SE [90,180), 2=SW [180,270), 3=NW [270,360)。"""
    brg = bearing_deg(storm_lon, storm_lat, ship_lon, ship_lat)
    q = (np.floor(brg / 90.0).astype(np.int32)) % 4
    return r34_4quad[q]


def step_latlon(lon: Any, lat: Any, heading_deg: Any, dist_km: Any) -> tuple[Any, Any]:
    hdg_rad = np.radians(heading_deg)
    dlat = (dist_km * np.cos(hdg_rad)) / 111.195
    new_lat = lat + dlat
    cos_mid = np.clip(np.cos(np.radians(0.5 * (lat + new_lat))), 0.1, 1.0)
    dlon = (dist_km * np.sin(hdg_rad)) / (111.195 * cos_mid)
    return lon + dlon, new_lat


def angle_diff_deg(a: Any, b: Any) -> Any:
    """Smallest absolute angular difference in [0, 180] deg."""
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def bilinear_sample_2d(
    field: np.ndarray,
    lat: Any,
    lon: Any,
    lat0: float,
    lon0: float,
    dlat: float,
    dlon: float,
) -> Any:
    H, W = field.shape
    fi = np.clip((lat - lat0) / dlat, 0.0, H - 1.0001)
    fj = np.clip((lon - lon0) / dlon, 0.0, W - 1.0001)
    i0 = fi.astype(np.int32)
    j0 = fj.astype(np.int32)
    di = fi - i0
    dj = fj - j0
    return (
        field[i0, j0] * (1.0 - di) * (1.0 - dj)
        + field[i0, j0 + 1] * (1.0 - di) * dj
        + field[i0 + 1, j0] * di * (1.0 - dj)
        + field[i0 + 1, j0 + 1] * di * dj
    )


def era5_radial_wind_correction(
    era_wind_ms: float,
    d_storm_km: float,
    bdeck_vmax_kt: float,
    r34_km: float,
) -> float:
    """ERA5 台风内核风速低估的径向平滑混合修正（与 next/env/physics.py 逐行一致）。"""
    vmax_ms = bdeck_vmax_kt * KT_TO_MS
    if vmax_ms < 18.0 or r34_km < 30.0 or d_storm_km > r34_km * 1.15:
        return float(era_wind_ms)
    rmw_km = max(25.0, min(65.0, 0.22 * r34_km))
    r_eff = max(float(d_storm_km), 1.0)
    if r_eff <= rmw_km:
        v_core = vmax_ms * (r_eff / rmw_km) ** 0.75
    else:
        x = (r_eff - rmw_km) / max(r34_km - rmw_km, 25.0)
        v_core = 17.5 + (vmax_ms - 17.5) * math.exp(-1.15 * x)
    w = max(0.0, 1.0 - max(0.0, r_eff - rmw_km) / max(r34_km * 1.15 - rmw_km, 25.0))
    return float(max(era_wind_ms, era_wind_ms * (1.0 - 0.65 * w) + v_core * (0.65 * w)))


def wave_added_speed_loss(v_cmd_kn: Any, heading_deg: Any, swh_m: Any, mwd_deg: Any, wind_ms: Any) -> Any:
    """方向性风浪增阻失速后的实际对地航速（kn）。"""
    enc_wave = angle_diff_deg(heading_deg, mwd_deg)
    dir_w = 0.60 + 0.40 * np.cos(np.radians(enc_wave))
    wave_frac = 0.0115 * (np.maximum(swh_m, 0.0) ** 1.85) * dir_w
    wind_frac = 0.00022 * (np.maximum(wind_ms, 0.0) ** 2.0) * dir_w
    loss_frac = np.clip(wave_frac + wind_frac, 0.0, 0.52)
    v_act = v_cmd_kn * (1.0 - loss_frac)
    return np.where(v_cmd_kn <= 0.1, 0.0, np.maximum(v_act, np.minimum(v_cmd_kn, 1.5)))


def fuel_consumption_tons(v_cmd_kn: Any, dt_h: Any, is_waiting: bool = False) -> Any:
    """三次方主机 + 辅机油耗估算（公吨）。"""
    v_design = 13.5
    p_ref_tph = 1.45
    aux_tph = 0.12
    if np.ndim(v_cmd_kn) == 0:
        if is_waiting or float(v_cmd_kn) <= 0.1:
            return float(aux_tph * dt_h)
        return float((aux_tph + p_ref_tph * (float(v_cmd_kn) / v_design) ** 3.0) * dt_h)
    prop = np.where(v_cmd_kn <= 0.1, 0.0, p_ref_tph * (v_cmd_kn / v_design) ** 3.0)
    return (aux_tph + prop) * dt_h


def check_imo_stability(
    v_act_kn: Any,
    heading_deg: Any,
    swh_m: Any,
    mwd_deg: Any,
    mwp_s: Any,
    L_pp: float = 150.0,
    T_phi: float = 12.0,
) -> tuple[Any, Any]:
    """IMO MSC.1/Circ.1228 C1（骑浪/横甩）与 C2（谐摇/参数横摇）校核。"""
    v_ms = v_act_kn * KT_TO_MS
    wave_to_deg = (mwd_deg + 180.0) % 360.0
    follow_diff = angle_diff_deg(heading_deg, wave_to_deg)
    lam = (G_ACCEL / (2.0 * math.pi)) * (mwp_s ** 2)

    cos_f = np.maximum(np.cos(np.radians(np.minimum(follow_diff, 85.0))), 0.15)
    v_crit_c1_kn = 1.8 * math.sqrt(L_pp) / cos_f
    c1 = (
        (swh_m >= 4.0)
        & (follow_diff <= 45.0)
        & (lam >= 0.75 * L_pp)
        & (lam <= 2.2 * L_pp)
        & (v_act_kn >= 0.60 * v_crit_c1_kn)
    )

    omega = 2.0 * math.pi / np.maximum(mwp_s, 2.0)
    omega_e = np.abs(omega - (omega ** 2) * v_ms * np.cos(np.radians(follow_diff)) / G_ACCEL)
    T_e = 2.0 * math.pi / np.maximum(omega_e, 0.05)

    sync_roll = (
        (swh_m >= 3.2)
        & (follow_diff >= 35.0)
        & (follow_diff <= 145.0)
        & (np.abs(T_e - T_phi) <= 0.18 * T_phi)
    )
    param_roll = (
        (swh_m >= 3.8)
        & ((follow_diff <= 35.0) | (follow_diff >= 145.0))
        & (lam >= 0.75 * L_pp)
        & (lam <= 1.6 * L_pp)
        & (np.abs(T_e - 0.5 * T_phi) <= 0.15 * T_phi)
    )
    return c1, (sync_roll | param_roll)


def imo_encounter_period_ratio(
    v_act_kn: Any,
    heading_deg: Any,
    mwd_deg: Any,
    mwp_s: Any,
    T_phi: float = 12.0,
) -> np.ndarray:
    """IMO MSC.1/Circ.1228 船舶自然横摇周期与遭遇周期之比 T_R / T_E（~1.0 谐摇，~2.0 参数横摇）。"""
    v_ms = np.asarray(v_act_kn, dtype=np.float64) * KT_TO_MS
    wave_to_deg = (np.asarray(mwd_deg, dtype=np.float64) + 180.0) % 360.0
    follow_diff = angle_diff_deg(np.asarray(heading_deg, dtype=np.float64), wave_to_deg)
    omega = 2.0 * math.pi / np.maximum(np.asarray(mwp_s, dtype=np.float64), 2.0)
    omega_e = np.abs(omega - (omega ** 2) * v_ms * np.cos(np.radians(follow_diff)) / G_ACCEL)
    T_e = 2.0 * math.pi / np.maximum(omega_e, 0.05)
    return np.clip(T_phi / np.maximum(T_e, 0.5), 0.0, 3.5)


# =========================================================================
# Part B: 严格等价自 1015/stage3/typhoon_screening/physics/resistance_costs.py
# =========================================================================


def build_ship_resistance_params(
    *,
    ship_class: str,
    loa_m: float,
    beam_m: float,
    cfg: dict[str, Any],
    scenario_id: str = "primary",
) -> tuple[dict[str, float], dict[str, Any], list[str]]:
    """按 resistance_model.json 构造主情景船体与受风面积参数（显式记录全部假设字段）。"""
    model_cfg = cfg.get("resistance_model") if "resistance_model" in cfg else cfg
    scenarios = model_cfg["scenarios"]
    scenario = next((s for s in scenarios if s["id"] == scenario_id), scenarios[0])
    profiles = model_cfg["ship_profiles"]
    profile = profiles.get(ship_class, profiles["generic"])

    loa = float(loa_m)
    b = float(beam_m)
    lpp = loa * float(scenario["lpp_loa_ratio"])
    h = b * float(profile["windage_height_beam_ratio"]) * float(scenario["windage_scale"])
    p: dict[str, float] = {
        "loa_m": loa,
        "beam_m": b,
        "lpp_m": lpp,
        "cb": float(profile["cb"]) + float(scenario["cb_delta"]),
        "kyy": float(model_cfg["pitch_radius_ratio"]),
        "entrance_length_m": lpp * float(profile["entrance_fraction"]),
        "run_length_m": lpp * float(profile["run_fraction"]),
        "wind_frontal_area_m2": b * h,
        "wind_lateral_area_m2": loa * h,
        "deck_lateral_area_m2": loa * h * float(profile["deck_area_fraction"]),
        "bridge_height_m": 1.5 * h,
        "wind_centroid_height_m": 0.5 * h,
        "wind_centroid_from_midship_m": 0.0,
        "wetted_area_factor": float(model_cfg["wetted_area_factor"]),
        "form_factor": float(scenario["form_factor"]),
        "residual_coefficient": float(scenario["residual_coefficient"]),
    }
    assumed = sorted(set(p) - {"loa_m", "beam_m"})
    return p, scenario, assumed


def calm_water_resistance(speed_ms: Any, draught: Any, p: dict[str, float], cfg: dict[str, Any]) -> np.ndarray:
    """ITTC-1957 Cf + 假设形状因子与剩余阻力项（与 resistance_costs.py 逐项一致）。"""
    model_cfg = cfg.get("resistance_model") if "resistance_model" in cfg else cfg
    v = np.asarray(speed_ms, float)
    re = v * p["lpp_m"] / float(model_cfg["kinematic_viscosity_m2_s"])
    cf = np.zeros_like(v)
    moving = v > 0
    if np.any(re[moving] <= 100):
        raise ValueError("Reynolds number too small for friction approximation")
    cf[moving] = 0.075 / (np.log10(re[moving]) - 2) ** 2
    area = p.get("wetted_area_m2", p["wetted_area_factor"] * p["lpp_m"] * (p["beam_m"] + 2 * np.asarray(draught)))
    return 0.5 * float(model_cfg["water_density_kg_m3"]) * area * ((1 + p["form_factor"]) * cf + p["residual_coefficient"]) * v * v


def fujiwara_coefficient(angle_rad: Any, p: dict[str, float]) -> np.ndarray:
    """ITTC F.4 Fujiwara 风压系数（0 = 顶风，保留顺风助推负号）。"""
    a = np.asarray(angle_rad, float)
    l_val, b = p["loa_m"], p["beam_m"]
    ay, ax, ad = p["wind_lateral_area_m2"], p["wind_frontal_area_m2"], p["deck_lateral_area_m2"]
    hb, hc, cm = p["bridge_height_m"], p["wind_centroid_height_m"], p["wind_centroid_from_midship_m"]

    def _eval(x: Any) -> Any:
        front = x < np.pi / 2
        clf = np.where(
            front,
            0.922 - 0.507 * ay / (l_val * b) - 1.162 * cm / l_val,
            -0.018 + 5.091 * b / l_val - 10.367 * hc / l_val + 3.011 * ad / l_val**2 + 0.341 * ax / b**2,
        )
        cx = np.where(
            front,
            -0.458 - 3.245 * ay / (l_val * hb) + 2.313 * ax / (b * hb),
            1.901 - 12.727 * ay / (l_val * hb) - 24.407 * ax / ay + 40.310 * b / l_val + 5.481 * ax / (b * hb),
        )
        ca = np.where(front, 0.585 + 0.906 * ad / ay - 3.239 * b / l_val, 0.314 + 1.117 * ad / ay)
        sn, co = np.sin(x), np.cos(x)
        return clf * co + cx * (sn - 0.5 * sn * co**2) * sn * co + ca * sn * co**3

    result = _eval(a)
    side = (_eval(np.pi / 2 - np.pi / 18) + _eval(np.pi / 2 + np.pi / 18)) / 2
    return np.where(np.isclose(a, np.pi / 2, atol=1e-12, rtol=0), side, result)


def air_resistance(
    speed_ms: Any,
    heading_deg: Any,
    course_deg: Any,
    wind_u: Any,
    wind_v: Any,
    p: dict[str, float],
    cfg: dict[str, Any],
) -> np.ndarray:
    """Fujiwara 绝对空气阻力（N）。"""
    model_cfg = cfg.get("resistance_model") if "resistance_model" in cfg else cfg
    course = np.deg2rad(course_deg)
    u = np.asarray(wind_u, float) - np.asarray(speed_ms, float) * np.sin(course)
    v = np.asarray(wind_v, float) - np.asarray(speed_ms, float) * np.cos(course)
    relative_from = np.rad2deg(np.arctan2(-u, -v)) % 360.0
    angle = np.deg2rad(angle_diff_deg(relative_from, heading_deg))
    return 0.5 * float(model_cfg["air_density_kg_m3"]) * p["wind_frontal_area_m2"] * fujiwara_coefficient(angle, p) * (u * u + v * v)


def snnm_regular(
    omega: Any,
    angle_rad: Any,
    speed_ms: Any,
    draught: Any,
    p: dict[str, float],
    rho: float = 1025.0,
) -> np.ndarray:
    """ITTC G.3 SNNM 规则波传递函数 R / zeta_A^2（N/m^2，与 resistance_costs.py 逐项一致）。"""
    om, a, v, t = np.broadcast_arrays(omega, angle_rad, speed_ms, draught)
    l_val, b, cb, k = p["lpp_m"], p["beam_m"], p["cb"], p["kyy"]
    if min(l_val, b, cb, k) <= 0 or np.any(t <= 0) or np.any(b / t <= 1) or np.any(om <= 0) or np.any(v < 0):
        raise ValueError("SNNM requires positive geometry/frequency and B/T>1")
    fr = v / np.sqrt(G_ACCEL * l_val)
    rel = (v - G_ACCEL / (2 * om)) / np.sqrt(G_ACCEL * l_val)
    vg = G_ACCEL / (2 * om)

    def _motion(alpha: Any, following: bool = False) -> Any:
        co = np.cos(alpha)
        wb = (
            2.142
            * k ** (1 / 3)
            * np.sqrt(l_val / (2 * np.pi * G_ACCEL))
            * (cb / 0.65) ** 0.17
            * (1 - 0.111 / cb * (np.log(b / t) - np.log(2.75)))
            * ((-1.377 * fr**2 + 1.157 * fr) * np.abs(co) + 0.618 * (13 + np.cos(2 * alpha)) / 14)
            * om
        )
        if np.any(wb <= 0):
            raise ValueError("Nonpositive SNNM normalized frequency")
        if following:
            a1 = np.where((v > vg) & (rel >= 0.12), (0.87 / cb) ** (1 + rel), 0.87 / cb) / np.log(b / t)
            positive_rel = np.maximum(rel, 0)
            a2 = np.where(
                v <= vg,
                0.0072 * (2 * v / vg - 1),
                np.where(rel < 0.12, 0.0072 + 0.1676 * rel, positive_rel**1.5 * np.exp(-3.5 * rel)),
            )
        else:
            a1 = (0.87 / cb) ** ((1 + fr) * co) * np.log(b / t) ** (-(1 + 2 * co) / 3)
            a2 = np.where(fr < 0.12, 0.0072 + 0.1676 * fr, fr**1.5 * np.exp(-3.5 * fr))
        low = wb < 1
        b1 = np.where(low, 11.0, -8.5)
        d1 = np.where(low, 566 * (l_val * cb / b) ** -2.66, -566 * (l_val / b) ** -2.66 * 4)
        exponent = b1 * np.log(wb) + (b1 / d1) * (1 - wb**d1)
        return 3859.2 * rho * G_ACCEL * b * b / l_val * cb**1.34 * k * k * a1 * a2 * np.exp(exponent)

    forward = _motion(np.minimum(a, np.pi / 2))
    beam = _motion(np.full_like(a, np.pi / 2))
    follow = _motion(np.full_like(a, np.pi), True)
    mot = np.where(a <= np.pi / 2, forward, beam + (follow - beam) * (a - np.pi / 2) / (np.pi / 2))

    e1 = np.arctan(0.495 * b / p["entrance_length_m"])
    e2 = np.arctan(0.495 * b / p["run_length_m"])
    wavelength = 2 * np.pi * G_ACCEL / om**2

    def _alpha_t(depth: Any) -> Any:
        x = 4 * np.pi * (depth / wavelength - depth / (2.5 * l_val))
        return np.where(wavelength / l_val <= 2.5, -np.expm1(-np.maximum(x, 0)), 0.0)

    front = _alpha_t(t)
    aft = _alpha_t(
        t * ((4 + np.sqrt(np.abs(np.cos(a)))) / 5 if cb <= 0.75 else (2 + np.sqrt(np.abs(np.cos(a)))) / 3)
    )
    factor = (0.87 / cb) ** ((1 + 4 * np.sqrt(fr)) * np.where(a <= e1, np.cos(a), 0.0))

    def _term(e: Any, sign: float) -> Any:
        return np.sin(e + sign * a) ** 2 + 2 * om * v / G_ACCEL * (np.cos(a) - np.cos(e) * np.cos(e + sign * a))

    reflection = (
        np.where(a <= np.pi - e1, front * _term(e1, 1) * factor, 0)
        + np.where(a <= e1, front * _term(e1, -1) * factor, 0)
        - np.where(a >= e2, aft * _term(e2, -1), 0)
        - np.where(a >= np.pi - e2, aft * _term(e2, 1), 0)
    )
    return mot + (2.25 / 4) * rho * G_ACCEL * b * reflection


def wave_resistance(
    speed_ms: Any,
    heading: Any,
    hs: Any,
    peak_period: Any,
    wave_from: Any,
    draught: Any,
    p: dict[str, float],
    cfg: dict[str, Any],
    gamma: float = 3.3,
) -> np.ndarray:
    """等效单向 JONSWAP 谱积分计算波浪增阻（N）。"""
    model_cfg = cfg.get("resistance_model") if "resistance_model" in cfg else cfg
    hs_arr = np.asarray(hs, float)
    period = np.asarray(peak_period, float)
    if np.any(hs_arr < 0) or np.any((hs_arr > 0) & (~np.isfinite(period) | (period <= 0))):
        raise ValueError("Positive waves require a positive observed peak period")
    x = np.geomspace(0.2, 8.0, int(model_cfg["frequency_points"]))
    wp = 2 * np.pi / np.where(hs_arr > 0, period, 1.0)
    omega = wp[:, None] * x
    sigma = np.where(x < 1, 0.07, 0.09)
    shape = x**-5 * np.exp(-1.25 * x**-4) * gamma ** np.exp(-0.5 * ((x - 1) / sigma) ** 2)
    spectrum = (
        (hs_arr[:, None] ** 2 / 16)
        * shape[None, :]
        / np.trapezoid(np.broadcast_to(shape, omega.shape), omega, axis=1)[:, None]
    )
    angle = np.deg2rad(angle_diff_deg(wave_from, heading))
    transfer = snnm_regular(
        omega,
        angle[:, None],
        np.asarray(speed_ms, float)[:, None],
        np.asarray(draught, float)[:, None],
        p,
        float(model_cfg["water_density_kg_m3"]),
    )
    return 2 * np.trapezoid(transfer * spectrum, omega, axis=1)


def power_components(
    speed_ms: Any,
    heading: Any,
    course: Any,
    draught: Any,
    wind: dict[str, Any],
    wave: dict[str, Any],
    p: dict[str, float],
    cfg: dict[str, Any],
    scenario: dict[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """计算静水/空气/波浪有效推进阻力功分项（kW）及净需求下限零补偿。"""
    v_arr = np.asarray(speed_ms, float)
    water = calm_water_resistance(v_arr, draught, p, cfg)
    air = air_resistance(v_arr, heading, course, wind["u10"], wind["v10"], p, cfg)
    waves = wave_resistance(
        v_arr,
        heading,
        wave["swh"],
        wave["pp1d"],
        wave["mwd"],
        draught,
        p,
        cfg,
        float(scenario["spectrum_gamma"]),
    )
    parts = {
        "water": water * v_arr / 1000.0,
        "air": air * v_arr / 1000.0,
        "wave": waves * v_arr / 1000.0,
    }
    net = parts["water"] + parts["air"] + parts["wave"]
    parts["floor_correction"] = -np.minimum(net, 0.0)
    return np.maximum(net, 0.0), parts


def resistance_domain_warnings(
    v_ms: np.ndarray,
    draught: np.ndarray,
    p: dict[str, float],
    wave: dict[str, np.ndarray],
    wind: dict[str, np.ndarray],
) -> list[str]:
    """返回与原 resistance_costs.py 一致的 SNNM/ITTC 适用域外推警告标签。"""
    l_val, b, cb = p["lpp_m"], p["beam_m"], p["cb"]
    fr = v_ms / np.sqrt(G_ACCEL * l_val)
    flags = ["SOG代替对水航速", "未标定静水阻力", "假设等效单向频谱", "未计辅助机和推进效率"]
    if not 75 <= l_val <= 400:
        flags.append("SNNM船长域外")
    if not 5 <= l_val / b <= 8:
        flags.append("SNNM长宽比域外")
    if np.any((b / draught < 2) | (b / draught > 8)):
        flags.append("SNNM宽吃水比域外")
    if not 0.52 <= cb <= 0.88:
        flags.append("SNNM方形系数域外")
    if np.any((fr < 0.09) | (fr > 0.30)):
        flags.append("SNNM航速域外")
    if np.any(wave["swh"] > 2.25 * np.sqrt(l_val / 100)):
        flags.append("超过ITTC试航测谱波高条件")
    swh = wave["swh"]
    shts = wave.get("shts", np.zeros_like(swh))
    share = np.divide(shts**2, swh**2, out=np.zeros(len(v_ms)), where=swh > 0)
    if np.any(share > 0.5):
        flags.append("高涌浪占比_单谱近似不确定")
    wind_from = np.rad2deg(np.arctan2(-wind["u10"], -wind["v10"])) % 360.0
    if np.any(angle_diff_deg(wind_from, wave["mwd"]) > 45):
        flags.append("风浪不同向_独立计算")
    if np.any(np.hypot(wind["u10"], wind["v10"]) > 13.9):
        flags.append("强风外推")
    return flags
