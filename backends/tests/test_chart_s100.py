"""IHO S-100 电子海图仓储、/mcp/chart/ 服务与证据归一化离线测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from backends.app.repository.chart_repo import ChartRepository
from backends.app.tools.mcp.chart_tool import build_chart_server
from backends.app.tools.registry import tool_sources


def _make_synthetic_chart_dir(tmp_path: Path) -> Path:
    chart_dir = tmp_path / "chart"
    (chart_dir / "processed").mkdir(parents=True)
    (chart_dir / "s102").mkdir(parents=True)

    # 1. 构造合成 S-102 HDF5（5x5 网格，中心浅水 3.5m，周边深水 12.0m，角落 NoData 1e6）
    h5_path = chart_dir / "s102" / "102TEST001.H5"
    with h5py.File(h5_path, "w") as f:
        f.attrs["productSpecification"] = "INT.IHO.S-102.3.0.0"
        f.attrs["issueDate"] = "20250826"
        inst = f.create_group("BathymetryCoverage/BathymetryCoverage.01")
        inst.attrs["gridOriginLongitude"] = 121.50
        inst.attrs["gridOriginLatitude"] = 31.30
        inst.attrs["gridSpacingLongitudinal"] = 0.01
        inst.attrs["gridSpacingLatitudinal"] = 0.01
        inst.attrs["numPointsLongitudinal"] = 5
        inst.attrs["numPointsLatitudinal"] = 5
        grp = inst.create_group("Group_001")
        grp.attrs["minimumDepth"] = 3.5
        grp.attrs["maximumDepth"] = 12.0
        dt = np.dtype([("depth", "<f4"), ("uncertainty", "<f4")])
        arr = np.empty((5, 5), dtype=dt)
        arr["depth"] = 12.0
        arr["uncertainty"] = 0.25
        arr["depth"][2, 2] = 3.5  # (lat=31.32, lon=121.52) 浅滩点
        arr["depth"][0, 0] = 1_000_000.0  # NoData
        arr["uncertainty"][0, 0] = 1_000_000.0
        grp.create_dataset("values", data=arr)

    # 2. 构造合成 S-101 导出 GeoJSON 缓存（含 Fairway、Wreck、RestrictedAreaNavigational、LandArea）
    geojson: dict[str, Any] = {
        "type": "FeatureCollection",
        "metadata": {
            "cell_id": "101TEST001",
            "file_name": "101TEST001.000",
            "dataset_title": "Synthetic Wusong Test Cell",
            "edition": "1",
            "reference_date": "20250826",
            "product_id": "S-101",
            "bounds": [121.50, 31.30, 121.55, 31.35],
            "total_feature_records": 4,
            "exported_features": 4,
            "skipped_no_geometry": 0,
            "feature_type_counts": {
                "Fairway": 1,
                "Wreck": 1,
                "RestrictedAreaNavigational": 1,
                "LandArea": 1,
            },
        },
        "features": [
            {
                "type": "Feature",
                "id": "101TEST001:1",
                "properties": {
                    "cell_id": "101TEST001",
                    "rcid": 1,
                    "feature_code": "Fairway",
                    "geometry_type": "Polygon",
                    "attributes": {"featureName.name": "Main Deep Channel"},
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.505, 31.305], [121.545, 31.305], [121.545, 31.315], [121.505, 31.315], [121.505, 31.305]]],
                },
            },
            {
                "type": "Feature",
                "id": "101TEST001:2",
                "properties": {
                    "cell_id": "101TEST001",
                    "rcid": 2,
                    "feature_code": "Wreck",
                    "geometry_type": "Point",
                    "attributes": {"categoryOfWreck": "dangerous wreck", "valueOfSounding": "4.2"},
                },
                "geometry": {"type": "Point", "coordinates": [121.52, 31.32]},
            },
            {
                "type": "Feature",
                "id": "101TEST001:3",
                "properties": {
                    "cell_id": "101TEST001",
                    "rcid": 3,
                    "feature_code": "RestrictedAreaNavigational",
                    "geometry_type": "Polygon",
                    "attributes": {"restriction": "entry prohibited"},
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.528, 31.328], [121.538, 31.328], [121.538, 31.338], [121.528, 31.338], [121.528, 31.328]]],
                },
            },
            {
                "type": "Feature",
                "id": "101TEST001:4",
                "properties": {
                    "cell_id": "101TEST001",
                    "rcid": 4,
                    "feature_code": "LandArea",
                    "geometry_type": "Polygon",
                    "attributes": {"featureName.name": "North Shoal Island"},
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.50, 31.34], [121.51, 31.34], [121.51, 31.35], [121.50, 31.35], [121.50, 31.34]]],
                },
            },
        ],
    }
    (chart_dir / "processed" / "101TEST001.geojson").write_text(
        json.dumps(geojson, ensure_ascii=False), encoding="utf-8"
    )
    return chart_dir


def test_chart_repo_datasets_s102_and_s101_queries(tmp_path: Path) -> None:
    chart_dir = _make_synthetic_chart_dir(tmp_path)
    repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)

    catalog = repo.list_chart_datasets()
    assert catalog["s101_count"] == 1
    assert catalog["s102_count"] == 1
    assert catalog["s101_cells"][0]["cell_id"] == "101TEST001"

    # 单点水深 + UKC 违约检测（3.5m 水深，吃水 5m → UKC=-1.5m 不安全）
    shallow = repo.query_s102_depth(31.32, 121.52, draft_m=5.0, tide_m=0.0, safety_margin_m=0.5)
    assert shallow["chart_depth_m"] == 3.5
    assert shallow["ukc_assessment"]["ukc_m"] == -1.5
    assert shallow["ukc_assessment"]["safe"] is False

    # 涨潮 +2.5m 后有效水深 6.0m，UKC=1.0m 安全
    high_tide = repo.query_s102_depth(31.32, 121.52, draft_m=5.0, tide_m=2.5, safety_margin_m=0.5)
    assert high_tide["ukc_assessment"]["ukc_m"] == 1.0
    assert high_tide["ukc_assessment"]["safe"] is True

    # NoData 点 (31.30, 121.50) 应返回 chart_depth_m=None
    nodata = repo.query_s102_depth(31.30, 121.50)
    assert nodata["chart_depth_m"] is None

    # 矩形海域水深统计
    area = repo.query_s102_depth(31.30, 121.50, max_lat=31.34, max_lon=121.54, draft_m=5.0)
    assert area["min_depth_m"] == 3.5
    assert area["max_depth_m"] == 12.0
    assert area["valid_cells"] == 24
    assert area["ukc_assessment"]["all_cells_safe"] is False

    # S-101 要素分组检索
    hazards = repo.query_chart_features(
        min_lat=31.30, max_lat=31.35, min_lon=121.50, max_lon=121.55, feature_types=["hazard"]
    )
    assert hazards["total_matched"] == 3
    assert set(hazards["type_counts"]) == {"Wreck", "RestrictedAreaNavigational", "LandArea"}


def test_chart_repo_route_compliance_safe_vs_critical(tmp_path: Path) -> None:
    chart_dir = _make_synthetic_chart_dir(tmp_path)
    repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)

    # 安全航线：沿南侧深水 Fairway 航行（12m 水深，无沉船/禁航区）
    safe_report = repo.check_route_compliance(
        [[31.31, 121.51], [31.31, 121.54]], draft_m=6.0, safety_margin_m=1.0
    )
    assert safe_report["compliant"] is True
    assert safe_report["risk_level"] == "LOW"
    assert safe_report["bathymetry_profile_s102"]["min_depth_m"] == 12.0
    assert safe_report["s101_compliance"]["nav_corridor_count"] == 1

    # 危险航线：直穿沉船点与 3.5m 浅滩点 (31.32, 121.52)
    danger_report = repo.check_route_compliance(
        [[31.32, 121.51], [31.32, 121.53]], draft_m=5.0, safety_margin_m=0.5
    )
    assert danger_report["compliant"] is False
    assert danger_report["risk_level"] == "CRITICAL"
    assert danger_report["bathymetry_profile_s102"]["ukc_violation_count"] > 0
    assert any(h["feature_code"] == "Wreck" for h in danger_report["s101_compliance"]["critical_hazards"])


@pytest.mark.asyncio
async def test_chart_mcp_server_and_evidence_normalization(tmp_path: Path) -> None:
    chart_dir = _make_synthetic_chart_dir(tmp_path)
    repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)
    server = build_chart_server(repo)

    tools = await server.list_tools()
    tool_names = {t.name for t in tools}
    assert tool_names == {
        "list_chart_datasets",
        "query_s102_depth",
        "query_chart_features",
        "check_route_compliance",
    }

    # S-100 海图工具仅展示在工具调用轨迹中，不编入文档证据来源卡片
    normalized = tool_sources({"compliant": True, "min_depth_m": 12.0}, "chart__check_route_compliance", category="chart")
    assert normalized == []


@pytest.mark.asyncio
async def test_chart_mcp_mounted_catalog_discovery(tmp_path: Path) -> None:
    from fastapi import FastAPI

    from backends.app.config.settings import Settings
    from backends.app.tools.mcp_servers import collect_mounted_mcp_catalog, mount_mcp_servers

    chart_dir = _make_synthetic_chart_dir(tmp_path)
    repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)
    api = FastAPI()
    mounted = mount_mcp_servers(api, chart_repo=repo)
    assert "chart" in mounted

    cfg = Settings(chart_data_dir=chart_dir)
    catalog = await collect_mounted_mcp_catalog(mounted, settings=cfg)
    names = {item["name"] for item in catalog}
    assert names == {
        "chart__list_chart_datasets",
        "chart__query_s102_depth",
        "chart__query_chart_features",
        "chart__check_route_compliance",
    }
    assert all(item["category"] == "chart" and item["read_only"] is True for item in catalog)


def test_query_s102_depth_falls_back_to_s101_on_nodata(tmp_path: Path) -> None:
    chart_dir = tmp_path / "chart_fb"
    (chart_dir / "processed").mkdir(parents=True)
    (chart_dir / "s102").mkdir(parents=True)

    # S-102 全 NoData 的 5x5 网格
    h5_path = chart_dir / "s102" / "102TESTFB.H5"
    with h5py.File(h5_path, "w") as f:
        f.attrs["productSpecification"] = "INT.IHO.S-102.3.0.0"
        f.attrs["issueDate"] = "20250826"
        inst = f.create_group("BathymetryCoverage/BathymetryCoverage.01")
        inst.attrs["gridOriginLongitude"] = 121.50
        inst.attrs["gridOriginLatitude"] = 31.38
        inst.attrs["gridSpacingLongitudinal"] = 0.005
        inst.attrs["gridSpacingLatitudinal"] = 0.005
        inst.attrs["numPointsLongitudinal"] = 5
        inst.attrs["numPointsLatitudinal"] = 5
        grp = inst.create_group("Group_001")
        grp.attrs["minimumDepth"] = 0.0
        grp.attrs["maximumDepth"] = 0.0
        dt = np.dtype([("depth", "<f4"), ("uncertainty", "<f4")])
        arr = np.empty((5, 5), dtype=dt)
        arr["depth"] = 1_000_000.0
        arr["uncertainty"] = 1_000_000.0
        grp.create_dataset("values", data=arr)

    geojson: dict[str, Any] = {
        "type": "FeatureCollection",
        "metadata": {
            "cell_id": "101TESTFB",
            "product_id": "S-101",
            "bounds": [121.49, 31.37, 121.53, 31.41],
        },
        "features": [
            {
                "type": "Feature",
                "id": "101TESTFB:1",
                "properties": {
                    "cell_id": "101TESTFB",
                    "rcid": 1,
                    "feature_code": "DepthArea",
                    "geometry_type": "Polygon",
                    "attributes": {"depthRangeMinimumValue": "10", "depthRangeMaximumValue": "20"},
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.50, 31.38], [121.52, 31.38], [121.52, 31.40], [121.50, 31.40], [121.50, 31.38]]],
                },
            },
            {
                "type": "Feature",
                "id": "101TESTFB:2",
                "properties": {
                    "cell_id": "101TESTFB",
                    "rcid": 2,
                    "feature_code": "Sounding",
                    "geometry_type": "MultiPoint",
                    "attributes": {},
                    "sounding_count": 1,
                    "sounding_min_m": 14.2,
                    "sounding_max_m": 14.2,
                },
                "geometry": {"type": "MultiPoint", "coordinates": [[121.5105, 31.3905, 14.2]]},
            },
            {
                "type": "Feature",
                "id": "101TESTFB:3",
                "properties": {
                    "cell_id": "101TESTFB",
                    "rcid": 3,
                    "feature_code": "LandArea",
                    "geometry_type": "Polygon",
                    "attributes": {},
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[121.521, 31.38], [121.53, 31.38], [121.53, 31.40], [121.521, 31.40], [121.521, 31.38]]],
                },
            },
        ],
    }
    (chart_dir / "processed" / "101TESTFB.geojson").write_text(
        json.dumps(geojson, ensure_ascii=False), encoding="utf-8"
    )

    repo = ChartRepository(chart_dir, opens100_bridge_bin=None, opens100_fc_path=None)

    # S-102 为 NoData，但位于 S-101 DepthArea + 邻近 Sounding → 自动回退并计算保守 UKC
    fb = repo.query_s102_depth(31.39, 121.51, draft_m=7.5, tide_m=0.5, safety_margin_m=0.8)
    assert fb["chart_depth_m"] is None
    assert fb["depth_source"] == "s101_fallback"
    assert fb["s101_fallback"]["depth_band_min_m"] == 10.0
    assert fb["s101_fallback"]["depth_band_max_m"] == 20.0
    assert fb["s101_fallback"]["nearest_sounding_m"] == 14.2
    assert fb["s101_fallback"]["reference_depth_m"] == 10.0
    assert fb["ukc_assessment"]["source"] == "s101_fallback"
    assert fb["ukc_assessment"]["ukc_m"] == 3.0
    assert fb["ukc_assessment"]["safe"] is True

    # 位于 LandArea 且不在任何 DepthArea 内 → 不做错误水深回退
    land = repo.query_s102_depth(31.39, 121.525, draft_m=7.5)
    assert land["depth_source"] == "none"
    assert "s101_fallback" not in land

    # 沿程水深剖面采样（S-102 全 NoData 时自动回退至 S-101）+ 地图图层导出含抽稀 Sounding
    prof = repo.sample_route_profile([[31.385, 121.505], [31.395, 121.515]], draft_m=7.5, tide_m=0.5, num_samples=16)
    assert len(prof["points"]) == 16
    assert prof["min_depth_m"] == 10.0
    assert prof["min_ukc_m"] == 3.0
    assert all(p["source"] == "s101_fallback" for p in prof["points"])

    layers = repo.export_map_layers()
    assert layers["layer_counts"].get("sounding", 0) >= 1
