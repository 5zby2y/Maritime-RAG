"""Phase 1 专项回归与等价性验证测试：
1. 科研模型注册表、版本/SHA-256 指纹与线程安全延迟加载；
2. 通用 AIS 跳点清洗与源脚本 E:\\pythonCode\\wang_suggestion\\跳点\\universal_ais_jump_cleaner.py 严格逐点等价；
3. 非破坏性清洗保证（原始 AIS Parquet 与轨迹完全保留，清洗结果独立缓存）；
4. REST 接口、/mcp/spatial/ 与 /mcp/analytics/ 挂载发现、证据归一化、map_action 联动及 Agent Skill 加载。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backends.app.agent.map_actions import extract_map_action
from backends.app.agent.skills import SkillLoader
from backends.app.algorithms.registry import (
    ModelAssetSpec,
    ResearchModelRegistry,
    build_default_model_registry,
)
from backends.app.algorithms.track_cleaning import (
    clean_ais_track_dataframe,
    learn_thresholds,
    point_clean,
    quick_segment_screen,
)
from backends.app.config.container import AppContainer
from backends.app.config.settings import SKILLS_DIR, Settings
from backends.app.controller import vts_controller
from backends.app.handler.exception_handler import install_exception_handlers
from backends.app.repository.ais_repo import AISRepository
from backends.app.repository.spatial_repo import SpatialRepository
from backends.app.service.analytics_service import AnalyticsService
from backends.app.tools.mcp_servers import collect_mounted_mcp_catalog, mount_mcp_servers
from backends.app.tools.registry import tool_sources

ORIG_CLEANER_PATH = Path(r"E:\pythonCode\wang_suggestion\跳点\universal_ais_jump_cleaner.py")


def _write_synthetic_ais_parquet(path: Path, rows: list[tuple[Any, ...]]) -> None:
    conn = duckdb.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE t (
            mmsi BIGINT,
            updatetime TIMESTAMP,
            lon DOUBLE,
            lat DOUBLE,
            speed DOUBLE,
            course DOUBLE,
            status VARCHAR,
            draught DOUBLE,
            destination VARCHAR,
            ship_class VARCHAR,
            matched_port VARCHAR,
            port_event VARCHAR
        )
        """
    )
    conn.executemany(
        "INSERT INTO t VALUES (?, CAST(? AS TIMESTAMP), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    escaped = str(path).replace("'", "''")
    conn.execute(f"COPY t TO '{escaped}' (FORMAT PARQUET)")
    conn.close()


def _make_jump_track_df() -> pd.DataFrame:
    """构造含典型单点瞬移跳点、连续跳点簇与局部假折返噪点的测试轨迹（180 点，跳点占比 < 2.5%）。"""
    times = pd.date_range("2023-07-25 00:00:00", periods=180, freq="2min")
    rows = []
    for i, ts in enumerate(times):
        lon = 119.0 + i * 0.006  # ~10 kn 向东平稳航行
        lat = 24.0 + i * 0.001
        spd = 10.5
        cog = 80.0
        # 注入 3 处典型异常：单点远距瞬移、双点跳点簇、强反向假折返
        if i == 30:
            lon, lat = 119.95, 24.85  # 瞬移 > 100 km
        elif i in (90, 91):
            lon, lat = 118.20, 23.20  # 2 点远距跳点簇
        elif i == 140:
            lon, lat = 119.0 + 137 * 0.006, 24.0 + 137 * 0.001  # 反向折返噪点
        rows.append(
            {
                "segment_id": "seg_test_1",
                "mmsi": "413999001",
                "updatetime": ts,
                "lon": lon,
                "lat": lat,
                "speed": spd,
                "course": cog,
            }
        )
    return pd.DataFrame(rows)


def test_model_registry_lazy_loading_version_and_missing_hint(tmp_path: Path):
    """验证统一科研模型注册表的延迟加载、SHA-256 指纹与缺失路径可读提示。"""
    cfg_file = tmp_path / "thresholds.json"
    cfg_file.write_text(json.dumps({"tau_g1": 0.62, "tau_g2": 0.66}), encoding="utf-8")

    load_calls = 0

    def _counting_loader(p: Path) -> dict[str, Any]:
        nonlocal load_calls
        load_calls += 1
        return json.loads(p.read_text(encoding="utf-8"))

    reg = ResearchModelRegistry()
    reg.register(
        ModelAssetSpec(
            model_id="test_thresholds",
            stage="phase4",
            display_name="测试阻力参数配置",
            version="v1.0",
            asset_format="json",
            path=cfg_file,
            loader=_counting_loader,
            env_var="RESEARCH_BEHAVIOR_CONFIG_DIR",
        )
    )
    reg.register(
        ModelAssetSpec(
            model_id="missing_asset",
            stage="phase5",
            display_name="缺失权重",
            version="v0",
            asset_format="pytorch",
            path=tmp_path / "not_found.pt",
            loader=_counting_loader,
            env_var="RESEARCH_HRL_CHECKPOINT_DIR",
        )
    )

    # 注册后绝不提前加载
    assert load_calls == 0
    meta_before = reg.describe("test_thresholds", include_hash=True)
    assert meta_before["available"] is True
    assert meta_before["loaded"] is False
    assert meta_before["sha256_prefix"] and len(meta_before["sha256_prefix"]) == 16

    # 首次 load 才真正读盘，二次 load 命中缓存
    first = reg.load("test_thresholds")
    second = reg.load("test_thresholds")
    assert first == {"tau_g1": 0.62, "tau_g2": 0.66}
    assert first is second
    assert load_calls == 1
    assert reg.describe("test_thresholds")["loaded"] is True

    # 缺失资产给出环境变量提示
    with pytest.raises(FileNotFoundError, match="RESEARCH_HRL_CHECKPOINT_DIR"):
        reg.load("missing_asset")

    # 验证默认注册表仅包含已启用的 Phase 1/4/5 资产（不含已跳过的 Phase 2/3 残留）
    default_reg = build_default_model_registry(Settings())
    stages = {item["stage"] for item in default_reg.list_models()}
    assert stages == {"phase1", "phase4", "phase5"}
    assert len(default_reg.list_models()) == 9


def test_jump_cleaner_strict_parity_with_original_script():
    """核心保真校验：验证迁移后的清洗结果与原 universal_ais_jump_cleaner.py 逐点完全一致。"""
    df = _make_jump_track_df()
    df_copy = df.copy(deep=True)

    # 运行迁移版本
    res = clean_ais_track_dataframe(df)
    # 原始 DataFrame 绝不被修改
    pd.testing.assert_frame_equal(df, df_copy)

    diag = res["diagnostics"]
    assert diag["screen_triggered"] is True
    assert diag["raw_point_count"] == 180
    assert diag["removed_count"] >= 4
    removed_indices = set(int(x) for x in res["removed_df"]["_source_row"].to_numpy())
    assert {30, 90, 91}.issubset(removed_indices)
    assert diag["cleaned_distance_nm"] < diag["raw_distance_nm"]

    # 如本机存在源脚本，直接动态加载并做逐点 100% 等价比对
    if ORIG_CLEANER_PATH.exists():
        spec = importlib.util.spec_from_file_location("orig_universal_cleaner", ORIG_CLEANER_PATH)
        assert spec and spec.loader
        orig = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(orig)

        t_orig = orig.learn_thresholds(df)
        t_new = learn_thresholds(df)
        assert t_orig["speed_threshold"] == pytest.approx(t_new["speed_threshold"], rel=1e-12)
        assert t_orig["residual_threshold"] == pytest.approx(t_new["residual_threshold"], rel=1e-12)
        assert t_orig["speed_ratio_threshold"] == pytest.approx(t_new["speed_ratio_threshold"], rel=1e-12)

        s_orig = orig.quick_segment_screen(df, t_orig)
        s_new = quick_segment_screen(df, t_new)
        assert s_orig[0] == s_new[0]
        assert s_orig[1] == s_new[1]
        assert s_orig[2] == pytest.approx(s_new[2], rel=1e-12)

        orig_in = df.copy()
        orig_in["_source_row"] = list(range(len(orig_in)))
        c_orig = orig.point_clean(orig_in, t_orig)
        c_new = point_clean(orig_in, t_new)
        assert c_orig[1:] == c_new[1:]
        assert list(c_orig[0]["_source_row"]) == list(c_new[0]["_source_row"])


@pytest.mark.asyncio
async def test_phase1_rest_mcp_evidence_map_action_and_skill(tmp_path: Path):
    """端到端验证 Phase 1 的 REST、/mcp/spatial/、/mcp/analytics/、证据归档、map_action 与 Skill 加载。"""
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "phase1_test.parquet"

    df = _make_jump_track_df()
    rows = [
        (
            int(r.mmsi),
            r.updatetime.isoformat(sep=" "),
            float(r.lon),
            float(r.lat),
            float(r.speed),
            float(r.course),
            "在航",
            8.0,
            "XIAMEN",
            "Container",
            "Open_Sea",
            "Open_Sea",
        )
        for r in df.itertuples(index=False)
    ]
    _write_synthetic_ais_parquet(pq, rows)

    settings = Settings()
    ais_repo = AISRepository(ais_dir)
    spatial_repo = SpatialRepository(ais_repo)
    registry = build_default_model_registry(settings)
    analytics_svc = AnalyticsService(ais_repo, registry)

    class _StubWeatherRepo:
        @staticmethod
        def get_typhoon_track(storm: str):
            return {
                "storm": {"sid": "2023202N14132", "name": "DOKSURI", "start_time": "2023-07-24 00:00:00", "end_time": "2023-07-26 00:00:00"},
                "track": [{"obs_time": "2023-07-25 00:30:00", "lon": 119.1, "lat": 24.0, "max_wind_kt": 90.0}],
            }

        @staticmethod
        def check_storm_ais_overlap(storm_meta, ais_meta):
            return {"ais_linked": True, "overlap_window": {"start": "2023-07-25 00:00:00", "end": "2023-07-25 01:30:00"}}

    app = FastAPI()
    install_exception_handlers(app)
    app.state.container = AppContainer(
        settings=settings,
        ais_repo=ais_repo,
        spatial_repo=spatial_repo,
        weather_repo=_StubWeatherRepo(),  # type: ignore[arg-type]
        model_registry=registry,
        analytics_service=analytics_svc,
    )
    app.include_router(vts_controller.router)

    # 1. REST 接口验证
    client = TestClient(app)
    r_models = client.get("/api/vts/analytics/models")
    assert r_models.status_code == 200
    models_body = r_models.json()
    assert models_body["total_models"] >= 6
    assert any(m["model_id"] == "ais_jump_cleaner" and m["available"] for m in models_body["models"])

    r_clean = client.get(
        "/api/vts/analytics/clean-track",
        params={"mmsi": "413999001", "start_time": "2023-07-25 00:00:00", "end_time": "2023-07-25 08:00:00"},
    )
    assert r_clean.status_code == 200
    clean_body = r_clean.json()
    assert clean_body["raw_preserved"] is True
    assert clean_body["diagnostics"]["raw_point_count"] == 180
    assert clean_body["diagnostics"]["removed_count"] >= 4

    # 原始 AIS 轨迹点数保持 180 点，绝未被破坏
    raw_check = ais_repo.get_vessel_track_v2("413999001", start_time="2023-07-25 00:00:00", end_time="2023-07-25 08:00:00")
    assert raw_check["total_points"] == 180

    # 2. MCP 挂载与目录发现验证
    mounted = mount_mcp_servers(
        app,
        spatial_repo=spatial_repo,
        analytics_service=analytics_svc,
        weather_repo=_StubWeatherRepo(),
    )
    assert {"spatial", "analytics"}.issubset(set(mounted.keys()))
    catalog = await collect_mounted_mcp_catalog(mounted, settings=settings)
    names = {item["name"]: item for item in catalog}
    expected_tools = {
        "spatial__query_spatial_grid",
        "spatial__query_area_flow_dwell",
        "spatial__compare_typhoon_stages",
        "analytics__list_research_models",
        "analytics__clean_ais_track_jumps",
    }
    assert expected_tools.issubset(set(names.keys()))
    for tname in expected_tools:
        assert names[tname]["read_only"] is True

    # 3. 证据归一化验证
    src_clean = tool_sources(clean_body, "analytics__clean_ais_track_jumps", category="analytics")
    assert len(src_clean) == 1
    assert src_clean[0]["source_type"] == "research_analytics"

    src_spatial = tool_sources({"totals": {"total_vessels": 1}}, "spatial__query_spatial_grid", category="spatial")
    assert len(src_spatial) == 1
    assert src_spatial[0]["source_type"] == "spatial_analytics"

    # 4. map_action 联动提取验证
    ma_clean = extract_map_action("analytics__clean_ais_track_jumps", {"mmsi": "413999001"}, clean_body)
    assert ma_clean is not None
    assert ma_clean["action"] == "set_cleaned_track"
    assert ma_clean["mmsi"] == "413999001"
    assert len(ma_clean["removed_points"]) >= 4

    ma_ty = extract_map_action(
        "spatial__compare_typhoon_stages",
        {"storm": "DOKSURI"},
        {"status": "ok", "storm": {"sid": "2023202N14132", "name": "DOKSURI"}, "bbox": [116.0, 20.0, 120.0, 24.0]},
    )
    assert ma_ty is not None
    assert ma_ty["action"] == "set_spatial_typhoon_compare"

    # 5. Agent Skill 发现验证
    loader = SkillLoader(SKILLS_DIR)
    skill_names = {s.name for s in loader.discover()}
    assert "maritime-spatial-analytics" in skill_names
