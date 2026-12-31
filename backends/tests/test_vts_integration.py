"""VTS 岸基态势联动与持久化集成测试（PlanStore / map_actions / chart & vts controllers / map_context）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backends.app.agent.map_actions import extract_map_action
from backends.app.common.models import AskRequest
from backends.app.config.container import AppContainer
from backends.app.config.settings import Settings
from backends.app.controller import chart_controller, vts_controller
from backends.app.handler.exception_handler import install_exception_handlers
from backends.app.repository.chart_repo import ChartRepository
from backends.app.repository.plan_store import PlanStore
from backends.app.service.routing_service import RoutingService
from backends.tests.test_routing_s100 import _make_synthetic_routing_chart_dir


class _FakeAISRepo:
    def get_coverage_meta(self) -> dict[str, Any]:
        return {
            "dataset": "ais_all",
            "timezone": "UTC",
            "vessel_count": 120,
            "row_count": 5000,
            "time_range": {"min_time": "2023-07-01 00:00:00", "max_time": "2023-07-31 15:59:59"},
            "bbox": [114.16, 12.18, 133.68, 28.10],
            "ship_types": ["Container", "Bulk"],
            "statuses": ["机动船在航"],
        }

    def query_vessel_snapshot(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "dataset": "ais_all",
            "timezone": "UTC",
            "at_time": "2023-07-31 15:59:59",
            "coverage_status": "covered",
            "render_mode": "vessels",
            "total_in_view": 1,
            "clusters": [],
            "vessels": [
                {
                    "mmsi": 413123456,
                    "ship_class": "Container",
                    "lon": 118.12,
                    "lat": 24.45,
                    "speed": 10.5,
                    "course": 90.0,
                    "report_time": "2023-07-31 15:59:00",
                    "age_sec": 59,
                }
            ],
            "list_items": [{"mmsi": 413123456, "ship_class": "Container", "lon": 118.12, "lat": 24.45, "speed": 10.5}],
            "page": 1,
            "total_pages": 1,
        }

    def get_vessel_track_v2(self, mmsi: int, **kwargs: Any) -> dict[str, Any]:
        return {
            "mmsi": str(mmsi),
            "summary": [{"ship_class": "Container", "avg_speed": 10.5, "total_points": 2}],
            "points": [
                {"mmsi": mmsi, "updatetime": "2023-07-26 01:00:00", "lon": 118.1, "lat": 24.4, "segment_id": 0},
                {"mmsi": mmsi, "updatetime": "2023-07-26 02:00:00", "lon": 118.2, "lat": 24.5, "segment_id": 0},
            ],
            "gap_count": 0,
            "gaps": [],
        }


class _FakeWeatherRepo:
    def list_typhoons(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "typhoons": [
                {"sid": "2025001N10130", "name": "FUTURE", "start_time": "2025-07-01 00:00:00", "end_time": "2025-07-05 00:00:00", "peak_wind_kt": 90.0},
                {"sid": "2023201N13134", "name": "DOKSURI", "start_time": "2023-07-21 00:00:00", "end_time": "2023-07-29 00:00:00", "peak_wind_kt": 130.0},
            ],
            "era5_coverage": {},
        }

    def get_typhoon_track(self, storm: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "storm": {"sid": "2023201N13134", "name": "DOKSURI", "start_time": "2023-07-21 00:00:00", "end_time": "2023-07-29 00:00:00", "peak_wind_kt": 130.0},
            "track": [{"obs_time": "2023-07-26 00:00:00", "lat": 20.5, "lon": 121.2, "max_wind_kt": 120.0, "r34_ne": 120.0}],
            "point_count": 1,
        }

    def screen_typhoon_vessels_period(self, storm: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "timezone": "UTC",
            "mode": "period",
            "status": "ok",
            "storm": {"sid": "2023201N13134", "name": "DOKSURI"},
            "filter_mode": kwargs.get("filter_mode", "r34"),
            "max_distance_nm": kwargs.get("max_distance_nm", 200.0),
            "ring_counts": {"inside_r64": 0, "inside_r50": 0, "inside_r34": 1, "within_radius": 1, "insufficient_radii": 0},
            "total_matched": 1,
            "returned_count": 1,
            "page": 1,
            "page_size": 20,
            "total_pages": 1,
            "vessels": [{"mmsi": "413123456", "ship_class": "Container", "closest_distance_nm": 45.2, "lat": 24.45, "lon": 118.12}],
            "map_vessels": [{"mmsi": "413123456", "lat": 24.45, "lon": 118.12, "distance_nm": 45.2, "ring_status": "inside_r34"}],
        }


def test_plan_store_persistence_and_decision_recovery(tmp_path: Path) -> None:
    """方案与 Safety Shield 决策单写入 SQLite 后，新建 RoutingService 实例仍可恢复。"""
    chart_dir = _make_synthetic_routing_chart_dir(tmp_path)
    db_path = tmp_path / "vts_state.sqlite3"
    chart_repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)

    store1 = PlanStore(db_path)
    routing1 = RoutingService(chart_repo, plan_store=store1)
    res = routing1.generate_route_candidates(
        31.320, 121.505, 31.320, 121.535,
        draft_m=6.0, tide_m=0.0, safety_margin_m=1.0,
        no_go_zones=[{"lat": 31.332, "lon": 121.520, "radius_nm": 0.1}],
    )
    assert res["ok"] is True
    plan_id = res["candidates"][0]["plan_id"]
    dec = routing1.select_and_validate_plan(plan_id, session_id="sess_demo", rationale="持久化测试")
    assert dec["shield_passed"] is True

    # 模拟服务重启：全新的 PlanStore + RoutingService 实例
    store2 = PlanStore(db_path)
    routing2 = RoutingService(chart_repo, plan_store=store2)
    restored = routing2.get_plan_detail(plan_id)
    assert restored["plan_id"] == plan_id
    assert any(p["plan_id"] == plan_id for p in routing2.list_recent_plans(limit=10))
    decisions = routing2.list_decisions(session_id="sess_demo")
    assert len(decisions) == 1
    assert decisions[0]["decision_id"] == dec["decision_id"]


def test_chart_and_vts_controllers_and_bugfix(tmp_path: Path) -> None:
    """覆盖 invalid plan_id 返回 422（修复 AttributeError）、no_go_zones、/decisions 与 AIS/台风接口。"""
    chart_dir = _make_synthetic_routing_chart_dir(tmp_path)
    chart_repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)
    store = PlanStore(tmp_path / "vts.sqlite3")
    routing = RoutingService(chart_repo, plan_store=store)

    api = FastAPI()
    api.state.container = AppContainer(
        settings=Settings(chart_data_dir=chart_dir),
        chart_repo=chart_repo,
        routing_service=routing,
        ais_repo=_FakeAISRepo(),  # type: ignore[arg-type]
        weather_repo=_FakeWeatherRepo(),  # type: ignore[arg-type]
    )
    install_exception_handlers(api)
    api.include_router(chart_controller.router)
    api.include_router(vts_controller.router)
    client = TestClient(api)

    # 无效 plan_id 必须返回 422（不再因 ErrorCode.VALIDATION_ERROR 报 500）
    bad_sel = client.post("/api/chart/route/select", json={"plan_id": "plan_missing_999"})
    assert bad_sel.status_code == 422

    # 规划 + 锁定 + /decisions 查询
    cand = client.post(
        "/api/chart/route/candidates",
        json={
            "start_lat": 31.320, "start_lon": 121.505,
            "goal_lat": 31.320, "goal_lon": 121.535,
            "draft_m": 6.0, "tide_m": 0.0, "safety_margin_m": 1.0,
            "own_ship_name": "沪航01",
            "dynamic_targets": [
                {"id": "VIS_042", "name": "浙渔042", "ship_type": "fishing", "lat": 31.335, "lon": 121.522, "cog": 180.0, "sog": 5.5}
            ],
            "no_go_zones": [
                {"id": "NG_C1", "lat": 31.335, "lon": 121.520, "radius_nm": 0.1},
                {"id": "NG_P1", "label": "多边形禁航区", "polygon": [[31.309, 121.515], [31.313, 121.515], [31.313, 121.519]]},
            ],
        },
    )
    assert cand.status_code == 200 and cand.json()["ok"] is True
    first_cand = cand.json()["candidates"][0]
    plan_id = first_cand["plan_id"]
    prof = client.post(
        "/api/chart/route/profile",
        json={"waypoints": first_cand["waypoints"], "draft_m": 6.0, "tide_m": 0.5, "num_samples": 20},
    )
    assert prof.status_code == 200 and len(prof.json()["points"]) == 20
    sel = client.post("/api/chart/route/select", json={"plan_id": plan_id, "session_id": "s1"})
    assert sel.status_code == 200
    dec_id = sel.json()["decision_id"]

    dec_list = client.get("/api/chart/decisions", params={"session_id": "s1", "page": 1, "page_size": 5})
    assert dec_list.status_code == 200
    dec_payload = dec_list.json()
    assert dec_payload["total"] >= 1 and dec_payload["page"] == 1 and dec_payload["page_size"] == 5
    assert any(d["decision_id"] == dec_id for d in dec_payload["items"])
    dec_detail = client.get(f"/api/chart/decisions/{dec_id}")
    assert dec_detail.status_code == 200 and dec_detail.json()["decision_id"] == dec_id

    # 单条删除、人工复核与按状态范围清空决策留痕
    del_one = client.delete(f"/api/chart/decisions/{dec_id}")
    assert del_one.status_code == 200 and del_one.json()["deleted"] is True
    assert client.get(f"/api/chart/decisions/{dec_id}").status_code == 404
    sel_pending = client.post(
        "/api/chart/route/select",
        json={"plan_id": plan_id, "session_id": "s1", "colregs_role": "give_way"},
    )
    assert sel_pending.status_code == 200 and sel_pending.json()["status"] == "PENDING_HUMAN_APPROVAL"
    rev = client.post(
        f"/api/chart/decisions/{sel_pending.json()['decision_id']}/review",
        json={"action": "approve", "reviewer": "值班员A"},
    )
    assert rev.status_code == 200 and rev.json()["status"] == "APPROVED"
    # 按 blocked 清空不应误删已批准记录
    del_blocked = client.delete("/api/chart/decisions", params={"session_id": "s1", "status": "blocked"})
    assert del_blocked.status_code == 200 and del_blocked.json()["deleted_count"] == 0
    assert len(client.get("/api/chart/decisions", params={"session_id": "s1"}).json()["items"]) == 1
    del_all = client.delete("/api/chart/decisions", params={"session_id": "s1", "status": "all"})
    assert del_all.status_code == 200 and del_all.json()["deleted_count"] == 1
    assert client.get("/api/chart/decisions", params={"session_id": "s1"}).json()["items"] == []

    # AIS v2 接口
    assert client.get("/api/vts/ais/meta").status_code == 200
    snap = client.get("/api/vts/ais/snapshot", params={"zoom": 10.5})
    assert snap.status_code == 200 and snap.json()["vessels"][0]["mmsi"] == 413123456
    track = client.get("/api/vts/ais/track/413123456")
    assert track.status_code == 200 and len(track.json()["points"]) == 2

    # 台风接口（2023 DOKSURI 排在首位并标注 ais_linked，受影响船统一走 /vessels 筛查端点）
    ty_list = client.get("/api/vts/weather/typhoons")
    assert ty_list.status_code == 200
    assert ty_list.json()["typhoons"][0]["name"] == "DOKSURI"
    assert ty_list.json()["typhoons"][0]["ais_linked"] is True
    ty_detail = client.get("/api/vts/weather/typhoons/DOKSURI")
    assert ty_detail.status_code == 200
    assert ty_detail.json()["ais_linked"] is True
    assert ty_detail.json()["point_count"] == 1
    ty_screen = client.get("/api/vts/weather/typhoons/DOKSURI/vessels", params={"mode": "period", "filter_mode": "r34"})
    assert ty_screen.status_code == 200
    assert ty_screen.json()["vessels"][0]["lat"] == 24.45


def test_extract_map_action_and_ask_request_map_context() -> None:
    """覆盖 routing / chart / ais / weather 全部 map_action 提取及 AskRequest.map_context 校验。"""
    assert extract_map_action("routing__generate_route_candidates", {"start_lat": 31.4, "start_lon": 121.5, "goal_lat": 31.3, "goal_lon": 121.7}, {"ok": True, "candidates": [{"plan_id": "p1"}]})["action"] == "set_routes"  # type: ignore[index]
    assert extract_map_action("routing__get_plan_detail", {"plan_id": "p1"}, {"ok": True, "plan_id": "p1", "waypoints": [[31.4, 121.5], [31.3, 121.7]]})["action"] == "focus_plan"  # type: ignore[index]
    assert extract_map_action("routing__select_and_validate_plan", {"plan_id": "p1"}, {"decision_id": "dec_1", "shield_passed": True})["action"] == "set_decision"  # type: ignore[index]
    assert extract_map_action("chart__query_s102_depth", {"lat": 31.4, "lon": 121.5}, {"mode": "point", "chart_depth_m": 10.2})["action"] == "focus_point"  # type: ignore[index]
    assert extract_map_action("chart__query_s102_depth", {"lat": 31.4, "lon": 121.5}, {"mode": "area"}) is None
    assert extract_map_action("ais__get_vessel_track", {"mmsi": "413123456"}, {"mmsi": "413123456", "points": [{"lon": 118.1, "lat": 24.4}]})["action"] == "set_ais_track"  # type: ignore[index]
    assert extract_map_action("ais__query_area_vessels", {}, {"vessels": [{"mmsi": 1, "lon": 118.1, "lat": 24.4}]})["action"] == "set_ais_vessels"  # type: ignore[index]
    assert extract_map_action("weather__get_typhoon_track", {}, {"storm": {"name": "DOKSURI"}, "track": [{"lon": 121.0, "lat": 20.0}]})["action"] == "set_typhoon"  # type: ignore[index]
    assert extract_map_action("weather__query_typhoon_impact", {}, {"storm": {"name": "DOKSURI"}, "closest_vessels": [{"mmsi": 1, "lat": 24.4, "lon": 118.1}]})["action"] == "set_typhoon_impact"  # type: ignore[index]
    assert extract_map_action("routing__get_plan_detail", {}, {"ok": False, "error": "boom"}) is None

    req = AskRequest(
        session="sess_1",
        question="评估当前选中方案",
        map_context={"type": "plan", "label": "方案 p1", "plan_id": "p1"},
    )
    assert req.map_context["plan_id"] == "p1"  # type: ignore[index]
