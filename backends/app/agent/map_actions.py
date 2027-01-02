"""将 Agent 工具输出提取为前端海图大屏实时联动动作（map_action）。"""

from __future__ import annotations

from typing import Any

MAX_MAP_OVERLAYS = 12


def _is_valid_output(output: Any) -> bool:
    if not isinstance(output, dict):
        return False
    return not (output.get("error") or output.get("ok") is False or output.get("status") == "error")


def extract_map_action(
    tool_name: str,
    arguments: dict[str, Any],
    output: Any,
) -> dict[str, Any] | None:
    """根据工具名称与返回值生成紧凑的 `map_action` 载荷；无需联动地图时返回 None。"""
    if not _is_valid_output(output):
        return None

    if tool_name == "routing__generate_route_candidates":
        candidates = output.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return None
        start = [arguments["start_lat"], arguments["start_lon"]] if (
            "start_lat" in arguments and "start_lon" in arguments
        ) else None
        goal = [arguments["goal_lat"], arguments["goal_lon"]] if (
            "goal_lat" in arguments and "goal_lon" in arguments
        ) else None
        return {
            "action": "set_routes",
            "mode": "s100",
            "start": start,
            "goal": goal,
            "draft_m": arguments.get("draft_m"),
            "tide_m": arguments.get("tide_m"),
            "dynamic_targets": list(arguments.get("dynamic_targets") or []),
            "no_go_zones": list(arguments.get("no_go_zones") or []),
            "candidates": candidates,
        }

    if tool_name == "routing__get_plan_detail":
        plan_id = output.get("plan_id")
        waypoints = output.get("waypoints")
        if not plan_id or not isinstance(waypoints, list) or len(waypoints) < 2:
            return None
        dynamic_eval = output.get("dynamic_eval") if isinstance(output.get("dynamic_eval"), dict) else {}
        return {
            "action": "focus_plan",
            "mode": "s100",
            "plan": {
                "plan_id": plan_id,
                "strategy": output.get("strategy") or "",
                "label": output.get("label") or plan_id,
                "waypoints": waypoints,
                "metrics": output.get("metrics") or {},
                "dynamic_encounters": dynamic_eval.get("encounters") or [],
            },
        }

    if tool_name == "routing__select_and_validate_plan":
        if not output.get("decision_id"):
            return None
        return {
            "action": "set_decision",
            "mode": "s100",
            "decision": output,
        }

    if tool_name == "chart__query_s102_depth":
        if output.get("mode") != "point":
            return None
        lat = arguments.get("lat")
        lon = arguments.get("lon")
        if lat is None or lon is None:
            return None
        return {
            "action": "focus_point",
            "mode": "s100",
            "lat": float(lat),
            "lon": float(lon),
            "depth": output,
        }

    if tool_name == "ais__get_vessel_track":
        points = output.get("points")
        if not isinstance(points, list) or not points:
            return None
        summary_list = output.get("summary")
        summary = summary_list[0] if isinstance(summary_list, list) and summary_list else None
        return {
            "action": "set_ais_track",
            "mode": "ais",
            "mmsi": str(output.get("mmsi") or arguments.get("mmsi") or ""),
            "summary": summary,
            "points": points[:150],
        }

    if tool_name == "ais__query_area_vessels":
        vessels = output.get("vessels")
        if not isinstance(vessels, list) or not vessels:
            return None
        return {
            "action": "set_ais_vessels",
            "mode": "ais",
            "bbox": output.get("bbox"),
            "vessels": vessels[:100],
        }

    if tool_name == "weather__get_typhoon_track":
        track = output.get("track")
        if not isinstance(track, list) or not track:
            return None
        return {
            "action": "set_typhoon",
            "mode": "weather",
            "storm": output.get("storm"),
            "track": track,
        }

    if tool_name == "weather__query_typhoon_impact":
        vessels = output.get("closest_vessels")
        if not isinstance(vessels, list):
            return None
        return {
            "action": "set_typhoon_impact",
            "mode": "weather",
            "storm": output.get("storm"),
            "impact_summary": output.get("impact_summary") or [],
            "vessels": vessels[:80],
        }

    if tool_name == "analytics__clean_ais_track_jumps":
        cleaned = output.get("cleaned_points")
        if not isinstance(cleaned, list) or not cleaned:
            return None
        return {
            "action": "set_cleaned_track",
            "mode": "ais",
            "clean_id": output.get("clean_id"),
            "mmsi": str(output.get("mmsi") or arguments.get("mmsi") or ""),
            "algorithm_version": output.get("algorithm_version"),
            "time_window": output.get("time_window"),
            "diagnostics": output.get("diagnostics") or {},
            "cleaned_points": cleaned[:300],
            "removed_points": (output.get("removed_points") or [])[:200],
        }

    if tool_name == "analytics__assess_vessel_seakeeping":
        if output.get("status") != "ok":
            return None
        return {
            "action": "set_seakeeping_risk",
            "mode": "ais",
            "mmsi": str(output.get("mmsi") or arguments.get("mmsi") or ""),
            "time_window": output.get("time_window"),
            "imo_stability": output.get("imo_stability"),
            "speed_and_fuel": output.get("speed_and_fuel"),
            "resistance_work": output.get("resistance_work"),
            "risk_events": (output.get("risk_events") or [])[:100],
        }

    if tool_name == "spatial__compare_typhoon_stages":
        if output.get("status") != "ok" or not output.get("bbox"):
            return None
        return {
            "action": "set_spatial_typhoon_compare",
            "mode": "ais",
            "storm": output.get("storm"),
            "bbox": output.get("bbox"),
            "impact_detection": output.get("impact_detection"),
            "stages": output.get("stages"),
        }

    if tool_name == "avoidance__plan_typhoon_avoidance":
        if output.get("status") != "ok" or not isinstance(output.get("plans"), list):
            return None
        return {
            "action": "set_typhoon_avoidance",
            "mode": "s100",
            "bbox": output.get("bbox"),
            "scenario": output.get("scenario"),
            "comparison_summary": output.get("comparison_summary"),
            "plans": output.get("plans"),
            "typhoon_track": output.get("typhoon_track") or [],
        }

    return None
