"""IHO S-100 确定性路径规划器（RoutingService）与 /mcp/routing/ plan_id 闭环测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from backends.app.repository.chart_repo import ChartRepository
from backends.app.service.routing_service import RoutingService
from backends.app.tools.mcp.routing_tool import build_routing_server
from backends.app.tools.registry import tool_sources


def _make_synthetic_routing_chart_dir(tmp_path: Path) -> Path:
    """构造 40x40 合成 S-102 精细水深 + S-101 障碍（中央浅滩 + 沉船 + 北侧深水主航道）。"""
    chart_dir = tmp_path / "chart"
    (chart_dir / "processed").mkdir(parents=True)
    (chart_dir / "s102").mkdir(parents=True)

    rows, cols = 40, 40
    origin_lat, origin_lon = 31.30, 121.50
    spacing = 0.001  # ~100m 格点，覆盖 4km x 4km

    h5_path = chart_dir / "s102" / "102ROUTE.H5"
    with h5py.File(h5_path, "w") as f:
        f.attrs["productSpecification"] = "INT.IHO.S-102.3.0.0"
        f.attrs["issueDate"] = "20250826"
        inst = f.create_group("BathymetryCoverage/BathymetryCoverage.01")
        inst.attrs["gridOriginLongitude"] = origin_lon
        inst.attrs["gridOriginLatitude"] = origin_lat
        inst.attrs["gridSpacingLongitudinal"] = spacing
        inst.attrs["gridSpacingLatitudinal"] = spacing
        inst.attrs["numPointsLongitudinal"] = cols
        inst.attrs["numPointsLatitudinal"] = rows
        grp = inst.create_group("Group_001")
        grp.attrs["minimumDepth"] = 2.0
        grp.attrs["maximumDepth"] = 16.0
        dt = np.dtype([("depth", "<f4"), ("uncertainty", "<f4")])
        arr = np.empty((rows, cols), dtype=dt)
        arr["depth"] = 11.0
        arr["uncertainty"] = 0.2
        # 北侧主航道更深（15m）
        arr["depth"][28:36, :] = 15.0
        # 中央浅滩阻断直线路径（row 15..24, col 16..24 → 2.5m 不可通航）
        arr["depth"][15:25, 16:25] = 2.5
        # 南侧陆地边缘（row 0..3 → NoData）
        arr["depth"][0:4, :] = 1_000_000.0
        grp.create_dataset("values", data=arr)

    geojson: dict[str, Any] = {
        "type": "FeatureCollection",
        "metadata": {
            "cell_id": "101ROUTE",
            "product_id": "S-101",
            "bounds": [121.50, 31.30, 121.54, 31.34],
            "exported_features": 3,
            "feature_type_counts": {"Fairway": 1, "Wreck": 1, "RestrictedArea": 1},
        },
        "features": [
            {
                "type": "Feature",
                "id": "101ROUTE:1",
                "properties": {
                    "cell_id": "101ROUTE",
                    "rcid": 1,
                    "feature_code": "Fairway",
                    "geometry_type": "Polygon",
                    "attributes": {"featureName.name": "North Deep Fairway"},
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.50, 31.328], [121.54, 31.328], [121.54, 31.336], [121.50, 31.336], [121.50, 31.328]]],
                },
            },
            {
                "type": "Feature",
                "id": "101ROUTE:2",
                "properties": {
                    "cell_id": "101ROUTE",
                    "rcid": 2,
                    "feature_code": "Wreck",
                    "geometry_type": "Point",
                    "attributes": {"categoryOfWreck": "Dangerous Wreck"},
                },
                "geometry": {"type": "Point", "coordinates": [121.520, 31.310]},
            },
            {
                "type": "Feature",
                "id": "101ROUTE:3",
                "properties": {
                    "cell_id": "101ROUTE",
                    "rcid": 3,
                    "feature_code": "RestrictedArea",
                    "geometry_type": "Polygon",
                    "attributes": {"restriction": "Entry Prohibited"},
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.518, 31.304], [121.523, 31.304], [121.523, 31.308], [121.518, 31.308], [121.518, 31.304]]],
                },
            },
        ],
    }
    (chart_dir / "processed" / "101ROUTE.geojson").write_text(
        json.dumps(geojson, ensure_ascii=False), encoding="utf-8"
    )
    return chart_dir


def test_routing_generates_safe_detour_and_plan_id_shield(tmp_path: Path) -> None:
    chart_dir = _make_synthetic_routing_chart_dir(tmp_path)
    chart_repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)
    routing = RoutingService(chart_repo)

    cov = routing.get_routing_coverage()
    assert cov["s102_dataset_id"] == "102ROUTE"
    assert cov["corridor_cells"] > 0

    # 起点 (31.320, 121.505) → 终点 (31.320, 121.535)：直线会被中央 2.5m 浅滩阻断，必须自动绕行
    res = routing.generate_route_candidates(
        31.320,
        121.505,
        31.320,
        121.535,
        draft_m=6.0,
        tide_m=0.0,
        safety_margin_m=1.0,
        max_speed_kn=10.0,
    )
    assert res["ok"] is True
    assert res["candidate_count"] >= 2

    # 所有候选航线都应通过 5m S-102 精细校核且无 UKC 违约
    safe_plans = [c for c in res["candidates"] if c["metrics"]["compliant"]]
    assert safe_plans, f"期望至少有一条合规候选航线，实际：{res['candidates']}"
    chosen = safe_plans[0]
    assert chosen["metrics"]["min_depth_5m_grid_m"] >= 7.0
    assert chosen["metrics"]["ukc_violation_count"] == 0
    assert len(chosen["waypoints"]) >= 3  # 必须绕开浅滩而非直线穿行

    # 查阅方案明细
    detail = routing.get_plan_detail(chosen["plan_id"])
    assert detail["ok"] is True
    assert detail["waypoints"] == chosen["waypoints"]

    # 通过 plan_id 锁定方案并过 Safety Shield（正常吃水 6m → 通过）
    decision_ok = routing.select_and_validate_plan(
        chosen["plan_id"],
        colregs_role="normal",
        legal_citations=["COLREGs Rule 9"],
        rationale="选择合规深水绕行方案",
    )
    assert decision_ok["status"] == "READY_FOR_DISPATCH"
    assert decision_ok["shield_passed"] is True
    assert decision_ok["decision_package"]["waypoints"] == chosen["waypoints"]

    # Safety Shield 拦截测试：吃水突然增大到 16m（超出最大水深）→ 必须硬拦截！
    decision_blocked = routing.select_and_validate_plan(
        chosen["plan_id"],
        draft_m=16.0,
        tide_m=0.0,
        safety_margin_m=1.0,
        rationale="模拟吃水突变拦截测试",
    )
    assert decision_blocked["status"] == "BLOCKED_BY_SAFETY_SHIELD"
    assert decision_blocked["shield_passed"] is False
    assert decision_blocked["requires_human_approval"] is True
    assert decision_blocked["shield_issues"]

    # 伪造不存在的 plan_id 必须报错拒绝
    with pytest.raises(ValueError, match="无效或已过期"):
        routing.select_and_validate_plan("plan_fake_hallucinated_id")


def test_routing_dynamic_target_colregs_avoidance(tmp_path: Path) -> None:
    chart_dir = _make_synthetic_routing_chart_dir(tmp_path)
    chart_repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)
    routing = RoutingService(chart_repo)

    # 在主航道 (31.332, 121.505 -> 31.332, 121.535) 上注入一条南向横穿的渔船
    res = routing.generate_route_candidates(
        31.332,
        121.505,
        31.332,
        121.535,
        draft_m=5.0,
        max_speed_kn=8.0,
        min_dcpa_nm=0.35,
        dynamic_targets=[
            {"id": "VIS_042", "lat": 31.335, "lon": 121.522, "cog": 180.0, "sog": 6.0, "avoid_side": "astern"}
        ],
    )
    assert res["ok"] is True
    assert res["candidates"]
    for cand in res["candidates"]:
        assert len(cand["dynamic_encounters"]) == 1
        assert cand["dynamic_encounters"][0]["target_id"] == "VIS_042"
        assert cand["metrics"]["dynamic_min_dcpa_nm"] is not None


def test_s101_anchoring_prohibited_does_not_block_transit() -> None:
    from backends.app.repository.chart_repo import is_transit_prohibited_zone

    assert is_transit_prohibited_zone("RestrictedArea", {"restriction": "Anchoring Prohibited"}) is False
    assert is_transit_prohibited_zone("RestrictedArea", {"restriction": ["Anchoring Prohibited", "Fishing Prohibited"]}) is False
    assert is_transit_prohibited_zone("RestrictedArea", {"restriction": "Entry Prohibited"}) is True
    assert is_transit_prohibited_zone("SeparationZoneOrLine", {}) is True


def test_directional_tss_lanes_and_polygon_nogo_zones(tmp_path: Path) -> None:
    """验证分道通航制（TSS）单向流向识别、分隔线避让、流向箭头输出与多边形连线禁航区绕行。"""
    chart_dir = tmp_path / "tss_chart"
    (chart_dir / "processed").mkdir(parents=True)
    (chart_dir / "s102").mkdir(parents=True)

    rows, cols = 40, 50
    origin_lat, origin_lon = 31.30, 121.50
    spacing = 0.001

    h5_path = chart_dir / "s102" / "102TSS.H5"
    with h5py.File(h5_path, "w") as f:
        f.attrs["productSpecification"] = "INT.IHO.S-102.3.0.0"
        inst = f.create_group("BathymetryCoverage/BathymetryCoverage.01")
        inst.attrs["gridOriginLongitude"] = origin_lon
        inst.attrs["gridOriginLatitude"] = origin_lat
        inst.attrs["gridSpacingLongitudinal"] = spacing
        inst.attrs["gridSpacingLatitudinal"] = spacing
        inst.attrs["numPointsLongitudinal"] = cols
        inst.attrs["numPointsLatitudinal"] = rows
        grp = inst.create_group("Group_001")
        dt = np.dtype([("depth", "<f4"), ("uncertainty", "<f4")])
        arr = np.empty((rows, cols), dtype=dt)
        arr["depth"] = 13.5
        arr["uncertainty"] = 0.2
        grp.create_dataset("values", data=arr)

    # 北侧单向进港道（270° 西行，lat 31.321..31.329），南侧单向出港道（90° 东行，lat 31.311..31.319），中间 31.320 分隔线
    geojson: dict[str, Any] = {
        "type": "FeatureCollection",
        "metadata": {
            "cell_id": "101TSS",
            "product_id": "S-101",
            "bounds": [121.50, 31.30, 121.55, 31.34],
            "exported_features": 3,
        },
        "features": [
            {
                "type": "Feature",
                "id": "101TSS:1",
                "properties": {
                    "cell_id": "101TSS",
                    "rcid": 1,
                    "feature_code": "TrafficSeparationSchemeLanePart",
                    "geometry_type": "Polygon",
                    "attributes": {"featureName.name": "North Westbound Lane", "orientationValue": "270.0"},
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.508, 31.321], [121.542, 31.321], [121.542, 31.329], [121.508, 31.329], [121.508, 31.321]]],
                },
            },
            {
                "type": "Feature",
                "id": "101TSS:2",
                "properties": {
                    "cell_id": "101TSS",
                    "rcid": 2,
                    "feature_code": "TrafficSeparationSchemeLanePart",
                    "geometry_type": "Polygon",
                    "attributes": {"featureName.name": "South Eastbound Lane", "orientationValue": "90.0"},
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.508, 31.311], [121.542, 31.311], [121.542, 31.319], [121.508, 31.319], [121.508, 31.311]]],
                },
            },
            {
                "type": "Feature",
                "id": "101TSS:3",
                "properties": {
                    "cell_id": "101TSS",
                    "rcid": 3,
                    "feature_code": "SeparationZoneOrLine",
                    "geometry_type": "LineString",
                    "attributes": {},
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[121.508, 31.320], [121.542, 31.320]],
                },
            },
        ],
    }
    (chart_dir / "processed" / "101TSS.geojson").write_text(json.dumps(geojson), encoding="utf-8")

    chart_repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)
    routing = RoutingService(chart_repo)

    # 1. 海图图层接口必须自动为带 orientationValue 的 TSS 车道生成 lane_arrow 流向箭头要素
    layers = chart_repo.export_map_layers()
    assert layers["layer_counts"].get("lane_arrow", 0) >= 2

    # 2. 东行出港（31.320, 121.503 -> 31.320, 121.547）：自动走南侧 90° 顺向车道，零逆行、零越分隔线
    east_res = routing.generate_route_candidates(31.320, 121.503, 31.320, 121.547, draft_m=6.0)
    assert east_res["ok"] is True
    for cand in east_res["candidates"]:
        assert cand["metrics"]["tss_wrong_way_count"] == 0
        assert cand["metrics"]["separation_crossing_count"] == 0
        assert cand["metrics"]["compliant"] is True
        mid_lats = [wp[0] for wp in cand["waypoints"][1:-1]]
        assert any(lat < 31.3195 for lat in mid_lats)

    # 3. 西行进港（31.320, 121.547 -> 31.320, 121.503）：自动走北侧 270° 顺向车道
    west_res = routing.generate_route_candidates(31.320, 121.547, 31.320, 121.503, draft_m=6.0)
    assert west_res["ok"] is True
    for cand in west_res["candidates"]:
        assert cand["metrics"]["tss_wrong_way_count"] == 0
        assert cand["metrics"]["separation_crossing_count"] == 0
        assert cand["metrics"]["compliant"] is True
        mid_lats = [wp[0] for wp in cand["waypoints"][1:-1]]
        assert any(lat > 31.3205 for lat in mid_lats)

    # 4. 人工构造在北侧 270° 西行道内向东逆行的航线 → 合规体检必须判定逆行违约
    wrong_way_check = chart_repo.check_route_compliance(
        [[31.325, 121.510], [31.325, 121.540]],
        draft_m=6.0,
    )
    assert wrong_way_check["compliant"] is False
    assert wrong_way_check["s101_compliance"]["tss_wrong_way_count"] > 0

    # 5. 多边形连线禁航区测试：在南侧 90° 车道中央画一块四边形临时禁航区，规划器必须自动绕开且不侵入该多边形
    poly_zone = {
        "id": "NG_POLY_1",
        "polygon": [
            [31.313, 121.522],
            [31.318, 121.522],
            [31.318, 121.528],
            [31.313, 121.528],
        ],
    }
    poly_res = routing.generate_route_candidates(
        31.315, 121.504, 31.315, 121.546, draft_m=6.0, no_go_zones=[poly_zone]
    )
    assert poly_res["ok"] is True
    assert any(c["metrics"]["compliant"] is True for c in poly_res["candidates"])

    # 直接穿越该多边形禁航区的直线必须被 check_route_compliance 判为 CRITICAL 违约
    cut_poly = chart_repo.check_route_compliance(
        [[31.315, 121.515], [31.315, 121.535]],
        draft_m=6.0,
        no_go_zones=[poly_zone],
    )
    assert cut_poly["compliant"] is False
    assert cut_poly["risk_level"] == "CRITICAL"
    assert cut_poly["s101_compliance"]["custom_nogo_violation_count"] > 0


@pytest.mark.asyncio
async def test_routing_mcp_mount_catalog_and_evidence(tmp_path: Path) -> None:
    from fastapi import FastAPI

    from backends.app.config.settings import Settings
    from backends.app.tools.mcp_servers import collect_mounted_mcp_catalog, mount_mcp_servers

    chart_dir = _make_synthetic_routing_chart_dir(tmp_path)
    chart_repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)
    routing = RoutingService(chart_repo)
    server = build_routing_server(routing)
    assert len(await server.list_tools()) == 4

    api = FastAPI()
    mounted = mount_mcp_servers(api, chart_repo=chart_repo, routing_service=routing)
    assert {"chart", "routing"} <= set(mounted)

    catalog = await collect_mounted_mcp_catalog(mounted, settings=Settings(chart_data_dir=chart_dir))
    routing_entries = {item["name"]: item for item in catalog if item["server"] == "routing"}
    assert set(routing_entries) == {
        "routing__get_routing_coverage",
        "routing__generate_route_candidates",
        "routing__get_plan_detail",
        "routing__select_and_validate_plan",
    }
    # select_and_validate_plan 是决策锁定屏障，必须非只读（强制串行）
    assert routing_entries["routing__select_and_validate_plan"]["read_only"] is False
    assert routing_entries["routing__generate_route_candidates"]["read_only"] is True

    # S-100 路径规划工具仅展示在工具调用轨迹中，不作为前端证据来源卡片
    src = tool_sources({"status": "READY_FOR_DISPATCH"}, "routing__select_and_validate_plan", category="routing")
    assert src == []


def test_chart_http_controller_endpoints(tmp_path: Path) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from backends.app.config.container import AppContainer
    from backends.app.config.settings import Settings
    from backends.app.controller import chart_controller
    from backends.app.handler.exception_handler import install_exception_handlers

    chart_dir = _make_synthetic_routing_chart_dir(tmp_path)
    chart_repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)
    routing = RoutingService(chart_repo)

    api = FastAPI()
    api.state.container = AppContainer(
        settings=Settings(chart_data_dir=chart_dir),
        chart_repo=chart_repo,
        routing_service=routing,
    )
    install_exception_handlers(api)
    api.include_router(chart_controller.router)

    client = TestClient(api)
    layers_resp = client.get("/api/chart/layers")
    assert layers_resp.status_code == 200
    layers = layers_resp.json()
    assert layers["type"] == "FeatureCollection"
    assert layers["feature_count"] >= 3
    assert layers["layer_counts"].get("corridor") == 1
    assert layers["layer_counts"].get("corridor_edge") == 1

    depth_resp = client.get("/api/chart/depth", params={"lat": 31.33, "lon": 121.52, "draft_m": 6.0})
    assert depth_resp.status_code == 200
    assert depth_resp.json()["depth"]["chart_depth_m"] == 15.0

    cand_resp = client.post(
        "/api/chart/route/candidates",
        json={
            "start_lat": 31.320,
            "start_lon": 121.505,
            "goal_lat": 31.320,
            "goal_lon": 121.535,
            "draft_m": 6.0,
            "tide_m": 0.0,
            "safety_margin_m": 1.0,
        },
    )
    assert cand_resp.status_code == 200
    cands = cand_resp.json()
    assert cands["ok"] is True
    plan_id = cands["candidates"][0]["plan_id"]

    sel_resp = client.post("/api/chart/route/select", json={"plan_id": plan_id})
    assert sel_resp.status_code == 200
    assert sel_resp.json()["shield_passed"] is True

    recent_resp = client.get("/api/chart/plans/recent")
    assert recent_resp.status_code == 200
    assert any(p["plan_id"] == plan_id for p in recent_resp.json()["items"])


@pytest.mark.asyncio
async def test_direct_synthesis_without_verbatim_blocking_and_clean_pdf_citations() -> None:
    """回归测试：移除逐字校验后，混合航线+法规直接复用流式回答、不拦截正文，且仅保留真实 PDF 来源卡片。"""
    from backends.app.agent.context import build_observation_card
    from backends.app.agent.synthesizer import AnswerSynthesizer

    # S-100 路径规划与海图工具不编入文档证据来源，但观察卡片仍向规划器提供完整 result_preview
    long_payload = {"plan_id": "plan_ca3c36_B", "estimated_time_min": 66.7, "padding": "x" * 1500, "tail_marker": "TAIL_VISIBLE"}
    assert tool_sources(long_payload, "routing__get_plan_detail", category="routing") == []
    assert tool_sources({"ok": True}, "chart__query_s102_depth", category="chart") == []
    card = build_observation_card(1, "routing__get_plan_detail", {"plan_id": "plan_ca3c36_B"}, output=long_payload)
    assert "result_preview" in card
    assert "TAIL_VISIBLE" in card["result_preview"]

    class _NeverCalledClient:
        async def complete_json(self, *_a: Any, **_kw: Any) -> Any:
            raise AssertionError("移除逐字校验后不应再发起额外 JSON 校验/修复调用")

    synth = AnswerSynthesizer(
        _NeverCalledClient(),  # type: ignore[arg-type]
        history=[],
        on_event=lambda *_a, **_kw: None,
    )
    pdf_evidence = [
        {"id": "S1", "source_file": "COLREGs_1972.pdf", "text": "第十五条 交叉相遇局面：有他船在本船右舷的船舶应给他船让路。"},
        {"id": "S2", "source_file": "海上交通安全法.pdf", "text": "船舶在定线制水域航行应当遵守相关航行规则。"},
    ]

    # 1. 混合查询（规划直答带 66.7min 与有效 [S1] + 无效 [S99]）：零额外调用、不拦截、清理无效编号、仅保留被引用的 PDF
    result, route = await synth.synthesize(
        "查阅方案 plan_ca3c36_B 并结合《1972年国际海上避碰规则》与《海上交通安全法》评估合规性",
        direct_reply="方案 B 预计耗时 66.7min，按交叉相遇规则本船应让路 [S1][S99]。",
        observations=[{"tool": "routing__get_plan_detail"}, {"tool": "knowledge_search"}],
        evidence=pdf_evidence,
        artifacts=[],
        summary=None,
    )
    assert route == "agent_evidence"
    assert result["status"] == "answered"
    assert result["validation"] == "evidence_grounded"
    assert "[S1]" in result["answer"]
    assert "[S99]" not in result["answer"]
    assert [c["id"] for c in result["citations"]] == ["S1"]

    # 2. 正文未显式写 [Sn] 时，自动保留检索到的 PDF 来源卡片
    prose_res, _ = await synth.synthesize(
        "评估方案合规性",
        direct_reply="方案 B 满足《1972年国际海上避碰规则》和《海上交通安全法》要求。",
        observations=[{"tool": "routing__get_plan_detail"}, {"tool": "knowledge_search"}],
        evidence=pdf_evidence,
        artifacts=[],
        summary=None,
    )
    assert [c["id"] for c in prose_res["citations"]] == ["S1", "S2"]

    # 3. 纯航线规划（即便问题含“避碰合规”关键词，也不误拦截且 citations 为空）
    pure_res, pure_route = await synth.synthesize(
        "帮我规划一条避碰合规的安全航线",
        direct_reply="已为您规划方案 B（航程 9.444 海里，最小 UKC 1.39 米）。",
        observations=[{"tool": "routing__generate_route_candidates"}],
        evidence=[],
        artifacts=[],
        summary=None,
    )
    assert pure_route == "agent_execution"
    assert pure_res["status"] == "answered"
    assert pure_res["citations"] == []


def test_routing_s101_depth_fallback_and_endpoint_diagnostics(tmp_path: Path) -> None:
    """验证 S-102 空缺水域自动使用 S-101 DepthArea 保守下界兜底规划，以及不可航端点的精准诊断。"""
    chart_dir = tmp_path / "chart_fb_route"
    (chart_dir / "processed").mkdir(parents=True)
    (chart_dir / "s102").mkdir(parents=True)

    rows, cols = 30, 30
    origin_lat, origin_lon, spacing = 31.30, 121.50, 0.001
    h5_path = chart_dir / "s102" / "102FB.H5"
    with h5py.File(h5_path, "w") as f:
        f.attrs["productSpecification"] = "INT.IHO.S-102.3.0.0"
        f.attrs["issueDate"] = "20250826"
        inst = f.create_group("BathymetryCoverage/BathymetryCoverage.01")
        inst.attrs["gridOriginLongitude"] = origin_lon
        inst.attrs["gridOriginLatitude"] = origin_lat
        inst.attrs["gridSpacingLongitudinal"] = spacing
        inst.attrs["gridSpacingLatitudinal"] = spacing
        inst.attrs["numPointsLongitudinal"] = cols
        inst.attrs["numPointsLatitudinal"] = rows
        grp = inst.create_group("Group_001")
        grp.attrs["minimumDepth"] = 12.0
        grp.attrs["maximumDepth"] = 12.0
        dt = np.dtype([("depth", "<f4"), ("uncertainty", "<f4")])
        arr = np.empty((rows, cols), dtype=dt)
        arr["depth"] = 12.0
        arr["uncertainty"] = 0.2
        # 西半侧 (col 0..14) S-102 全部 NoData，模拟黄浦江内河段无 S-102
        arr["depth"][:, 0:15] = 1_000_000.0
        grp.create_dataset("values", data=arr)

    geojson: dict[str, Any] = {
        "type": "FeatureCollection",
        "metadata": {
            "cell_id": "101FB",
            "product_id": "S-101",
            "bounds": [121.50, 31.30, 121.53, 31.33],
        },
        "features": [
            {
                "type": "Feature",
                "id": "101FB:1",
                "properties": {
                    "cell_id": "101FB",
                    "rcid": 1,
                    "feature_code": "DepthArea",
                    "geometry_type": "Polygon",
                    "attributes": {"depthRangeMinimumValue": "10", "depthRangeMaximumValue": "20"},
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.50, 31.312], [121.516, 31.312], [121.516, 31.326], [121.50, 31.326], [121.50, 31.312]]],
                },
            },
            {
                "type": "Feature",
                "id": "101FB:2",
                "properties": {
                    "cell_id": "101FB",
                    "rcid": 2,
                    "feature_code": "LandArea",
                    "geometry_type": "Polygon",
                    "attributes": {},
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.50, 31.30], [121.512, 31.30], [121.512, 31.311], [121.50, 31.311], [121.50, 31.30]]],
                },
            },
        ],
    }
    (chart_dir / "processed" / "101FB.geojson").write_text(
        json.dumps(geojson, ensure_ascii=False), encoding="utf-8"
    )

    repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)
    svc = RoutingService(repo)

    # 1. 从西侧 S-102 空白区（S-101 10~20m 兜底）规划到东侧 S-102 12m 区 → 成功连通并合规
    ok_res = svc.generate_route_candidates(
        31.315, 121.504, 31.315, 121.526, draft_m=7.5, tide_m=0.5, safety_margin_m=0.8
    )
    assert ok_res["ok"] is True
    assert any(c["metrics"]["compliant"] for c in ok_res["candidates"])

    # 2. 起点放在陆地 → 明确诊断“起点位于陆地或岸线内”
    land_res = svc.generate_route_candidates(
        31.301, 121.502, 31.315, 121.526, draft_m=7.5, tide_m=0.5, safety_margin_m=0.8
    )
    assert land_res["ok"] is False
    assert "起点位于陆地或岸线内" in land_res["error"]

    # 3. 吃水过大导致起点 S-101 参考水深不足 → 明确诊断水深数值与所需水深
    deep_res = svc.generate_route_candidates(
        31.315, 121.504, 31.315, 121.526, draft_m=15.0, tide_m=0.0, safety_margin_m=0.8
    )
    assert deep_res["ok"] is False
    assert "起点当前S-101 参考最浅水深" in deep_res["error"] and "低于所需图载水深 15.80m" in deep_res["error"]


def test_p0_regressions_speed_cap_live_nogo_and_human_review(tmp_path: Path) -> None:
    """回归验证：低航速上限(2kn)严禁超速、新增禁航区实时拦截旧方案、人工复核批准与按状态范围清空。"""
    from backends.app.repository.plan_store import PlanStore

    chart_dir = _make_synthetic_routing_chart_dir(tmp_path)
    repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)
    store = PlanStore(tmp_path / "p0_state.sqlite3")
    svc = RoutingService(repo, plan_store=store)

    # P0-6: 最大航速 2.0 kn 时，所有策略推荐航速绝不能超过 2.0 kn（旧 bug 曾出现 4.0 / 3.0 kn）
    slow_res = svc.generate_route_candidates(
        31.320, 121.505, 31.320, 121.535, draft_m=6.0, tide_m=0.0, safety_margin_m=1.0, max_speed_kn=2.0
    )
    assert slow_res["ok"] is True and slow_res["candidates"]
    for cand in slow_res["candidates"]:
        assert cand["metrics"]["recommended_max_speed_kn"] <= 2.0

    plan_id = slow_res["candidates"][0]["plan_id"]
    start_pt = slow_res["candidates"][0]["waypoints"][0]

    # P0-4: 存在避让角色(give_way)时，护栏通过但要求人工复核 → status 必须为 PENDING_HUMAN_APPROVAL
    pending_dec = svc.select_and_validate_plan(
        plan_id,
        colregs_role="give_way",
        draft_m=6.0,
        tide_m=0.0,
        safety_margin_m=1.0,
        session_id="s_p0",
    )
    assert pending_dec["shield_passed"] is True
    assert pending_dec["requires_human_approval"] is True
    assert pending_dec["status"] == "PENDING_HUMAN_APPROVAL"

    # 人工批准后转为 APPROVED
    approved_dec = svc.review_decision(pending_dec["decision_id"], action="approve", reviewer="值班长")
    assert approved_dec is not None
    assert approved_dec["status"] == "APPROVED"
    assert approved_dec["requires_human_approval"] is False

    # P0-2: 新增覆盖起点的禁航区，对旧方案调用 select_and_validate_plan 必须实时拦截！
    blocked_dec = svc.select_and_validate_plan(
        plan_id,
        draft_m=6.0,
        tide_m=0.0,
        safety_margin_m=1.0,
        no_go_zones=[{"id": "NG_START", "lat": start_pt[0], "lon": start_pt[1], "radius_nm": 0.2}],
        session_id="s_p0",
    )
    assert blocked_dec["shield_passed"] is False
    assert blocked_dec["status"] == "BLOCKED_BY_SAFETY_SHIELD"
    assert any("临时管控禁航区" in msg for msg in blocked_dec["shield_issues"])

    # 安全护栏未通过的记录严禁人工批准
    with pytest.raises(ValueError, match="禁止直接人工批准"):
        svc.review_decision(blocked_dec["decision_id"], action="approve")

    # P0-1: 仅清空 blocked 状态时，绝不能误删已批准记录！
    deleted_blocked = svc.clear_decisions(session_id="s_p0", status_filter="blocked")
    assert deleted_blocked == 1
    remaining = svc.list_decisions(session_id="s_p0")
    assert len(remaining) == 1
    assert remaining[0]["decision_id"] == pending_dec["decision_id"]
