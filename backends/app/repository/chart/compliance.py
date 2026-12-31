"""沿航线走廊的 S-102 5m 水深/UKC 剖面校核与 S-101 障碍/分道通航顺逆流向/自定义禁航区合规审查。"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from shapely import make_valid
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.base import BaseGeometry

from .constants import (
    _CRITICAL_HAZARD_CODES,
    _NAV_CORRIDOR_CODES,
    _REGULATORY_ZONE_CODES,
    CHART_ENGINE,
    MAX_ROUTE_SAMPLES,
    NM_TO_M,
    _compact_compliance_feature,
    _extract_attr_float,
    _haversine_m,
    _S101CellIndex,
    _S102GridMeta,
    is_transit_prohibited_zone,
    select_best_scale_cells,
)

SampleFn = Callable[[_S102GridMeta, list[tuple[float, float]]], tuple[list[float | None], list[float | None]]]

_ONE_WAY_LANE_CODES = frozenset({"TrafficSeparationSchemeLanePart", "DeepWaterRoutePart"})
_SEPARATION_CODES = frozenset({"TrafficSeparationZone", "SeparationZoneOrLine"})


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _angle_diff_deg(a: float, b: float) -> float:
    diff = abs(a - b) % 360.0
    return diff if diff <= 180.0 else 360.0 - diff


def _build_nogo_geometries(no_go_zones: list[dict[str, Any]] | None) -> list[BaseGeometry]:
    geoms: list[BaseGeometry] = []
    for zone in no_go_zones or []:
        poly_coords = zone.get("polygon")
        if isinstance(poly_coords, list) and len(poly_coords) >= 3:
            ring = [(float(p[1]), float(p[0])) for p in poly_coords if isinstance(p, (list, tuple)) and len(p) >= 2]
            if len(ring) >= 3:
                poly = Polygon(ring)
                if not poly.is_valid:
                    poly = make_valid(poly)
                if not poly.is_empty:
                    geoms.append(poly)
        elif zone.get("lat") is not None and zone.get("lon") is not None:
            z_lat, z_lon = float(zone["lat"]), float(zone["lon"])
            rad_m = float(zone.get("radius_nm") or 0.25) * NM_TO_M
            cos_lat = max(0.15, math.cos(math.radians(z_lat)))
            coords = [
                (
                    z_lon + (rad_m * math.sin(math.radians(deg))) / (111_320.0 * cos_lat),
                    z_lat + (rad_m * math.cos(math.radians(deg))) / 111_320.0,
                )
                for deg in range(0, 360, 12)
            ]
            poly = Polygon(coords)
            if not poly.is_empty:
                geoms.append(poly)
    return geoms


def _is_one_way_feature(fcode: str, attrs: dict[str, Any]) -> float | None:
    orient = _extract_attr_float(attrs, "orientationValue")
    if orient is None:
        return None
    if fcode in _ONE_WAY_LANE_CODES:
        return orient
    if fcode == "Fairway":
        flow = str(attrs.get("trafficFlow") or "").strip().lower()
        if any(k in flow for k in ("one-way", "one way", "inbound", "outbound")):
            return orient
    return None


def check_route_compliance(
    waypoints: list[tuple[float, float] | list[float]],
    *,
    s101_cells: list[_S101CellIndex],
    s102_metas: list[_S102GridMeta],
    sample_s102_fn: SampleFn,
    draft_m: float = 5.0,
    tide_m: float = 0.0,
    squat_m: float = 0.0,
    safety_margin_m: float = 0.5,
    sample_step_m: float = 50.0,
    corridor_width_m: float = 100.0,
    no_go_zones: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """沿给定航路点序列执行 S-102 5m 精细水深/UKC 剖面校核与 S-101 障碍/TSS流向/禁航区合规审查。"""
    if len(waypoints) < 2 or len(waypoints) > 200:
        raise ValueError("waypoints 必须包含 2 到 200 个 [lat, lon] 航路点")
    pts: list[tuple[float, float]] = []
    for idx, pt in enumerate(waypoints):
        if len(pt) != 2:
            raise ValueError(f"第 {idx} 个航路点格式无效，需为 [lat, lon]")
        lat_v, lon_v = float(pt[0]), float(pt[1])
        if not (-90.0 <= lat_v <= 90.0 and -180.0 <= lon_v <= 180.0):
            raise ValueError(f"第 {idx} 个航路点经纬度越界：({lat_v}, {lon_v})")
        pts.append((lat_v, lon_v))

    leg_lengths_m = [_haversine_m(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) for i in range(len(pts) - 1)]
    leg_bearings = [
        _bearing_deg(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) if leg_lengths_m[i] > 0.5 else 0.0
        for i in range(len(pts) - 1)
    ]
    total_dist_m = sum(leg_lengths_m)
    eff_step_m = max(sample_step_m, total_dist_m / MAX_ROUTE_SAMPLES if total_dist_m > 0 else sample_step_m)

    sampled: list[tuple[float, float, float, float]] = []
    cum_m = 0.0
    for i, leg_m in enumerate(leg_lengths_m):
        n_steps = max(1, math.ceil(leg_m / eff_step_m)) if leg_m > 0 else 1
        lat0, lon0 = pts[i]
        lat1, lon1 = pts[i + 1]
        brg = leg_bearings[i]
        for s in range(n_steps):
            frac = s / n_steps
            sampled.append(
                (lat0 + (lat1 - lat0) * frac, lon0 + (lon1 - lon0) * frac, (cum_m + leg_m * frac) / NM_TO_M, brg)
            )
        cum_m += leg_m
    sampled.append((pts[-1][0], pts[-1][1], total_dist_m / NM_TO_M, leg_bearings[-1]))

    req_chart_depth = draft_m + squat_m + safety_margin_m - tide_m
    coords_only = [(lat_v, lon_v) for lat_v, lon_v, _, _ in sampled]
    merged_depths: list[float | None] = [None] * len(sampled)
    for meta in s102_metas:
        d_vals, _ = sample_s102_fn(meta, coords_only)
        for idx, val in enumerate(d_vals):
            if val is not None and (merged_depths[idx] is None or val < merged_depths[idx]):
                merged_depths[idx] = val

    s102_covered_points = sum(1 for v in merged_depths if v is not None)
    s101_fallback_points = 0

    route_line = LineString([(lon_v, lat_v) for lat_v, lon_v in pts])
    mid_lat = sum(p[0] for p in pts) / len(pts)
    buf_deg = (corridor_width_m / 2.0) / (111_320.0 * max(0.2, math.cos(math.radians(mid_lat))))
    corridor = route_line.buffer(buf_deg)
    c_min_lon, c_min_lat, c_max_lon, c_max_lat = corridor.bounds
    active_cells = select_best_scale_cells(s101_cells, c_min_lon, c_min_lat, c_max_lon, c_max_lat)

    # 若沿线存在 S-102 空白采样点（如黄浦江内河段），用 S-101 DepthArea/DredgedArea 保守下界兜底校核
    if s102_covered_points < len(sampled) and active_cells:
        s101_depth_geoms: list[tuple[BaseGeometry, float]] = []
        s101_land_geoms: list[BaseGeometry] = []
        for cell in active_cells:
            for idx_raw in cell.tree.query(corridor, predicate="intersects"):
                rec = cell.records[int(idx_raw)]
                fcode = rec["feature_code"]
                geom = cell.geometries[int(idx_raw)]
                if fcode in {"DepthArea", "DredgedArea"} and geom.geom_type in {"Polygon", "MultiPolygon"}:
                    d_min = _extract_attr_float(rec["attributes"], "depthRangeMinimumValue", "valueOfSounding")
                    if d_min is not None:
                        s101_depth_geoms.append((geom, d_min))
                elif fcode == "LandArea" and geom.geom_type in {"Polygon", "MultiPolygon"}:
                    s101_land_geoms.append(geom)
        if s101_depth_geoms:
            for idx, (lat_v, lon_v, _, _) in enumerate(sampled):
                if merged_depths[idx] is not None:
                    continue
                pt_g = Point(lon_v, lat_v)
                matched = [d_min for g, d_min in s101_depth_geoms if g.covers(pt_g)]
                if matched:
                    merged_depths[idx] = min(matched)
                    s101_fallback_points += 1
                elif any(lg.covers(pt_g) for lg in s101_land_geoms):
                    continue

    covered_points = 0
    min_depth_m: float | None = None
    shallowest_sample: dict[str, Any] | None = None
    ukc_violations: list[dict[str, Any]] = []
    for (lat_v, lon_v, dist_nm, _), d_val in zip(sampled, merged_depths, strict=True):
        if d_val is None:
            continue
        covered_points += 1
        eff_d = round(d_val + tide_m, 3)
        ukc = round(eff_d - draft_m - squat_m, 3)
        if min_depth_m is None or d_val < min_depth_m:
            min_depth_m = d_val
            shallowest_sample = {
                "lat": round(lat_v, 6),
                "lon": round(lon_v, 6),
                "along_track_nm": round(dist_nm, 3),
                "chart_depth_m": d_val,
                "ukc_m": ukc,
            }
        if ukc < safety_margin_m:
            ukc_violations.append(
                {
                    "lat": round(lat_v, 6),
                    "lon": round(lon_v, 6),
                    "along_track_nm": round(dist_nm, 3),
                    "chart_depth_m": d_val,
                    "ukc_m": ukc,
                }
            )
    ukc_violations.sort(key=lambda item: item["ukc_m"])

    critical_hazards: list[dict[str, Any]] = []
    shallow_depth_areas: list[dict[str, Any]] = []
    regulatory_zones: list[dict[str, Any]] = []
    nav_corridors: list[dict[str, Any]] = []
    corridor_geoms: list[BaseGeometry] = []
    one_way_lanes: list[tuple[BaseGeometry, float]] = []
    separation_geoms: list[BaseGeometry] = []
    seen_ids: set[str] = set()

    for cell in active_cells:
        for idx_raw in cell.tree.query(corridor, predicate="intersects"):
            idx = int(idx_raw)
            rec = cell.records[idx]
            if rec["id"] in seen_ids:
                continue
            seen_ids.add(rec["id"])
            fcode = rec["feature_code"]
            attrs = rec["attributes"]
            geom = cell.geometries[idx]
            if fcode in _SEPARATION_CODES:
                separation_geoms.append(geom)
            if fcode in _NAV_CORRIDOR_CODES or fcode == "PrecautionaryArea":
                if geom.geom_type in {"Polygon", "MultiPolygon"}:
                    corridor_geoms.append(geom)
                lane_orient = _is_one_way_feature(fcode, attrs)
                if lane_orient is not None and geom.geom_type in {"Polygon", "MultiPolygon"}:
                    one_way_lanes.append((geom, lane_orient))

            if fcode in _CRITICAL_HAZARD_CODES:
                brief = _compact_compliance_feature(rec, geom, include_centroid=True)
                obs_depth = _extract_attr_float(attrs, "valueOfSounding")
                if (
                    fcode in {"Obstruction", "FoulGround"}
                    and obs_depth is not None
                    and obs_depth >= req_chart_depth + 1.0
                ):
                    brief["clearance_note"] = f"障碍物水深 {obs_depth}m 大于所需安全水深 {req_chart_depth:.2f}m"
                    regulatory_zones.append(brief)
                else:
                    critical_hazards.append(brief)
            elif fcode == "DepthArea":
                drval1 = _extract_attr_float(attrs, "depthRangeMinimumValue")
                drval2 = _extract_attr_float(attrs, "depthRangeMaximumValue")
                if drval1 is not None and drval1 < req_chart_depth:
                    brief = _compact_compliance_feature(rec, geom)
                    brief["depth_range_m"] = [drval1, drval2]
                    shallow_depth_areas.append(brief)
            elif fcode in _REGULATORY_ZONE_CODES:
                brief = _compact_compliance_feature(rec, geom)
                brief["transit_prohibited"] = is_transit_prohibited_zone(fcode, attrs)
                regulatory_zones.append(brief)
            elif fcode in _NAV_CORRIDOR_CODES:
                nav_corridors.append(_compact_compliance_feature(rec, geom))

    # 统计航道内覆盖率、分道通航逆行点数、分隔线穿越数及自定义禁航区侵入数
    in_corridor_pts = 0
    tss_wrong_way_count = 0
    nogo_geoms = _build_nogo_geometries(no_go_zones)
    custom_nogo_violation_count = 0

    for lat_v, lon_v, _, leg_brg in sampled:
        pt = Point(lon_v, lat_v)
        if any(g.contains(pt) for g in corridor_geoms):
            in_corridor_pts += 1
        if one_way_lanes:
            matching_orients = [ori for g, ori in one_way_lanes if g.contains(pt)]
            if matching_orients and all(_angle_diff_deg(leg_brg, ori) > 105.0 for ori in matching_orients):
                tss_wrong_way_count += 1
        if nogo_geoms and any(g.contains(pt) for g in nogo_geoms):
            custom_nogo_violation_count += 1

    if nogo_geoms and custom_nogo_violation_count == 0 and any(route_line.intersects(g) for g in nogo_geoms):
        custom_nogo_violation_count = 1

    separation_crossing_count = sum(1 for g in separation_geoms if route_line.intersects(g))
    corridor_coverage_ratio = round(in_corridor_pts / len(sampled), 4) if sampled else 0.0

    has_grounding = any(h["feature_code"] == "LandArea" for h in critical_hazards)
    has_wreck_obs = any(
        h["feature_code"] in {"Wreck", "Obstruction", "UnderwaterAwashRock", "FoulGround"}
        for h in critical_hazards
    )
    has_ukc_fail = len(ukc_violations) > 0
    has_restricted = any(
        bool(z.get("transit_prohibited")) and z["feature_code"] not in _SEPARATION_CODES
        for z in regulatory_zones
    )
    has_sep_violation = separation_crossing_count > 0
    has_wrong_way = tss_wrong_way_count > 0
    has_custom_nogo = custom_nogo_violation_count > 0

    s102_coverage_ratio = (covered_points / len(sampled)) if sampled else 0.0
    s102_supersedes_depth_area = s102_coverage_ratio >= 0.95 and not has_ukc_fail
    effective_shallow_area_violation = bool(shallow_depth_areas) and not s102_supersedes_depth_area

    if has_grounding or has_ukc_fail or has_wreck_obs or has_custom_nogo:
        risk_level = "CRITICAL"
        compliant = False
    elif has_restricted or has_wrong_way or has_sep_violation or effective_shallow_area_violation:
        risk_level = "HIGH"
        compliant = False
    elif regulatory_zones:
        risk_level = "MEDIUM"
        compliant = True
    else:
        risk_level = "LOW"
        compliant = True

    reg_topics: list[str] = []
    if has_wrong_way or has_sep_violation:
        reg_topics.append("COLREGs Rule 10（分道通航制：严禁逆向航行或违规穿越分隔线）")
    elif any(c["feature_code"] == "TrafficSeparationSchemeLanePart" for c in nav_corridors) or any(
        z["feature_code"] in _SEPARATION_CODES for z in regulatory_zones
    ):
        reg_topics.append("COLREGs Rule 10（分道通航制）")
    if any(c["feature_code"] == "Fairway" for c in nav_corridors):
        reg_topics.append("COLREGs Rule 9（狭水道航行）")
    if has_restricted or has_custom_nogo:
        reg_topics.append("禁航区/限制区通航合规与海上交通安全法")
    if any(z["feature_code"] == "Bridge" for z in regulatory_zones):
        reg_topics.append("桥梁通航净空高度与桥区水域安全规定")

    return {
        "engine": CHART_ENGINE,
        "compliant": compliant,
        "risk_level": risk_level,
        "route_summary": {
            "waypoint_count": len(pts),
            "total_distance_nm": round(total_dist_m / NM_TO_M, 3),
            "corridor_width_m": corridor_width_m,
            "draft_m": draft_m,
            "tide_m": tide_m,
            "squat_m": squat_m,
            "safety_margin_m": safety_margin_m,
            "required_chart_depth_m": round(req_chart_depth, 3),
        },
        "bathymetry_profile_s102": {
            "sampled_points": len(sampled),
            "s102_covered_points": s102_covered_points,
            "s101_fallback_points": s101_fallback_points,
            "coverage_ratio": round(s102_coverage_ratio, 4),
            "min_depth_m": min_depth_m,
            "min_ukc_m": shallowest_sample["ukc_m"] if shallowest_sample else None,
            "shallowest_point": shallowest_sample,
            "ukc_violation_count": len(ukc_violations),
            "worst_ukc_violations": ukc_violations[:10],
        },
        "s101_compliance": {
            "corridor_coverage_ratio": corridor_coverage_ratio,
            "tss_wrong_way_count": tss_wrong_way_count,
            "separation_crossing_count": separation_crossing_count,
            "custom_nogo_violation_count": custom_nogo_violation_count,
            "critical_hazard_count": len(critical_hazards),
            "critical_hazards": critical_hazards[:15],
            "shallow_depth_area_count": len(shallow_depth_areas),
            "shallow_depth_areas": shallow_depth_areas[:10],
            "regulatory_zone_count": len(regulatory_zones),
            "regulatory_zones": regulatory_zones[:15],
            "nav_corridor_count": len(nav_corridors),
            "nav_corridors": nav_corridors[:15],
        },
        "suggested_regulation_topics": reg_topics,
    }
