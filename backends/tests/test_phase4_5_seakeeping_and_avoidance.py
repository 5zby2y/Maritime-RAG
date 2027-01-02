"""Phase 4（物理耐波稳性与阻力功）与 Phase 5（CVaR-HRL + Rolling DP 远海台风避台）自动化验收测试。"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backends.app.agent.map_actions import extract_map_action
from backends.app.agent.skills import SkillLoader
from backends.app.algorithms.registry import build_default_model_registry
from backends.app.algorithms.seakeeping_physics import (
    air_resistance,
    build_ship_resistance_params,
    calm_water_resistance,
    check_imo_stability,
    era5_radial_wind_correction,
    fuel_consumption_tons,
    fujiwara_coefficient,
    imo_encounter_period_ratio,
    power_components,
    resistance_domain_warnings,
    snnm_regular,
    wave_added_speed_loss,
    wave_resistance,
)
from backends.app.algorithms.typhoon_avoidance import (
    LazyTyphoonDataStore,
    TyphoonAvoidanceInferenceEnv,
    load_cvar_hrl_checkpoint,
    rollout_avoidance_policy,
)
from backends.app.config.settings import SKILLS_DIR, Settings
from backends.app.repository.ais_repo import AISRepository
from backends.app.service.analytics_service import AnalyticsService
from backends.app.service.avoidance_service import TyphoonAvoidanceService
from backends.app.tools.mcp_servers import collect_mounted_mcp_catalog, mount_mcp_servers
from backends.app.tools.registry import tool_sources

ORIG_PHYSICS_PATH = Path(r"E:\pythonCode\wang_suggestion\next\env\physics.py")
ORIG_RESIST_PATH = Path(r"E:\pythonCode\wang_suggestion\1015\stage3\typhoon_screening\physics\resistance_costs.py")
ORIG_NEXT_ROOT = Path(r"E:\pythonCode\wang_suggestion\next")


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# Phase 4: 物理耐波稳性与阻力功 — 原始代码严格数值一致校验
# =============================================================================


def test_phase4_physics_exact_parity_with_origin():
    if not ORIG_PHYSICS_PATH.is_file():
        pytest.skip(f"Original physics.py not found at {ORIG_PHYSICS_PATH}")
    orig = _load_module_from_path("_orig_next_physics", ORIG_PHYSICS_PATH)

    # 1. era5_radial_wind_correction
    for w_era, r_km, vmax_kt, r34_km in [
        (14.0, 45.0, 110.0, 220.0),
        (18.5, 120.0, 95.0, 260.0),
        (12.0, 320.0, 90.0, 200.0),
        (8.0, 25.0, 40.0, 180.0),
    ]:
        assert era5_radial_wind_correction(w_era, r_km, vmax_kt, r34_km) == pytest.approx(
            orig.era5_radial_wind_correction(w_era, r_km, vmax_kt, r34_km), rel=1e-12, abs=1e-12
        )

    # 2. wave_added_speed_loss(v_cmd_kn, heading_deg, swh_m, mwd_deg, wind_ms)
    for v_cmd, hdg, swh, mwd, wind_ms in [
        (13.5, 90.0, 0.4, 90.0, 8.0),
        (13.5, 45.0, 3.8, 225.0, 18.0),
        (12.0, 180.0, 5.2, 180.0, 24.0),
        (10.0, 0.0, 6.5, 90.0, 28.0),
    ]:
        assert float(wave_added_speed_loss(v_cmd, hdg, swh, mwd, wind_ms)) == pytest.approx(
            float(orig.wave_added_speed_loss(v_cmd, hdg, swh, mwd, wind_ms)), rel=1e-12, abs=1e-12
        )

    # 3. fuel_consumption_tons(v_cmd_kn, dt_h, is_waiting)
    for v_cmd, dt_h, waiting in [
        (13.5, 1.0, False),
        (0.0, 6.0, True),
        (6.0, 1.0, False),
    ]:
        assert float(fuel_consumption_tons(v_cmd, dt_h, waiting)) == pytest.approx(
            float(orig.fuel_consumption_tons(v_cmd, dt_h, waiting)), rel=1e-12, abs=1e-12
        )

    # 4. check_imo_stability(v_act_kn, heading_deg, swh_m, mwd_deg, mwp_s)
    for v_kn, hdg, swh, mwd, mwp in [
        (14.5, 90.0, 4.8, 270.0, 10.5),  # following sea (wave_to=90, same as heading=90 -> C1)
        (12.0, 90.0, 3.5, 90.0, 11.0),   # head sea
        (11.0, 45.0, 2.0, 135.0, 9.0),
        (13.5, 180.0, 5.5, 0.0, 12.0),
    ]:
        c1_new, c2_new = check_imo_stability(v_kn, hdg, swh, mwd, mwp)
        c1_old, c2_old = orig.check_imo_stability(v_kn, hdg, swh, mwd, mwp)
        assert (bool(c1_new), bool(c2_new)) == (bool(c1_old), bool(c2_old))
        ratio = float(imo_encounter_period_ratio(v_kn, hdg, mwd, mwp))
        assert np.isfinite(ratio) and ratio > 0


def test_phase4_resistance_exact_parity_with_origin():
    settings = Settings()
    cfg_path = settings.research_behavior_config_dir / "resistance_model.json"
    if not ORIG_RESIST_PATH.is_file() or not cfg_path.is_file():
        pytest.skip("Original resistance_costs.py or resistance_model.json not found")

    typhoon_scr_root = str(ORIG_RESIST_PATH.parent.parent)
    if typhoon_scr_root not in sys.path:
        sys.path.insert(0, typhoon_scr_root)
    from physics import resistance_costs as orig  # type: ignore[import-not-found]
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_cfg = cfg["resistance_model"]
    p_new, scenario, assumed = build_ship_resistance_params(
        ship_class="Cargo", loa_m=175.0, beam_m=28.0, cfg=cfg, scenario_id="primary"
    )
    assert p_new["loa_m"] == 175.0
    assert len(assumed) > 0

    v_ms = np.array([5.0, 6.5, 7.2, 4.0], dtype=np.float64)
    heading = np.array([30.0, 90.0, 180.0, 270.0], dtype=np.float64)
    draught = np.array([9.5, 9.5, 9.0, 9.2], dtype=np.float64)
    wind = {
        "u10": np.array([-8.0, 10.0, 14.0, -5.0], dtype=np.float64),
        "v10": np.array([-6.0, -12.0, 3.0, 9.0], dtype=np.float64),
    }
    wave = {
        "swh": np.array([2.5, 4.2, 5.1, 1.8], dtype=np.float64),
        "pp1d": np.array([9.5, 11.0, 12.2, 8.0], dtype=np.float64),
        "mwd": np.array([210.0, 270.0, 0.0, 90.0], dtype=np.float64),
        "shts": np.array([1.2, 2.5, 3.1, 0.8], dtype=np.float64),
    }

    np.testing.assert_allclose(
        calm_water_resistance(v_ms, draught, p_new, cfg),
        orig.calm_water_resistance(v_ms, draught, p_new, model_cfg),
        rtol=1e-12,
        atol=1e-12,
    )
    psi_rad = np.deg2rad(np.array([0.0, 30.0, 90.0, 150.0, 180.0]))
    np.testing.assert_allclose(
        fujiwara_coefficient(psi_rad, p_new),
        orig.fujiwara_coefficient(psi_rad, p_new),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        air_resistance(v_ms, heading, heading, wind["u10"], wind["v10"], p_new, cfg),
        orig.air_resistance(v_ms, heading, heading, wind["u10"], wind["v10"], p_new, model_cfg),
        rtol=1e-12,
        atol=1e-12,
    )
    omega = np.linspace(0.4, 1.2, 16)
    np.testing.assert_allclose(
        snnm_regular(omega, np.pi, 6.5, 9.5, p_new, float(model_cfg["water_density_kg_m3"])),
        orig.snnm_regular(omega, np.pi, 6.5, 9.5, p_new, float(model_cfg["water_density_kg_m3"])),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        wave_resistance(
            v_ms, heading, wave["swh"], wave["pp1d"], wave["mwd"], draught, p_new, cfg, float(scenario["spectrum_gamma"])
        ),
        orig.wave_resistance(
            v_ms, heading, wave["swh"], wave["pp1d"], wave["mwd"], draught, p_new, model_cfg, float(scenario["spectrum_gamma"])
        ),
        rtol=1e-11,
        atol=1e-11,
    )
    p_net_new, parts_new = power_components(v_ms, heading, heading, draught, wind, wave, p_new, cfg, scenario)
    p_net_old, parts_old = orig.power_components(v_ms, heading, heading, draught, wind, wave, p_new, model_cfg, scenario)
    np.testing.assert_allclose(p_net_new, p_net_old, rtol=1e-11, atol=1e-11)
    for k in ("water", "air", "wave", "floor_correction"):
        np.testing.assert_allclose(parts_new[k], parts_old[k], rtol=1e-11, atol=1e-11)
    assert isinstance(resistance_domain_warnings(v_ms, draught, p_new, wave, wind), list)


# =============================================================================
# Phase 4: Service / Evidence / map_action 集成测试（可控合成轨迹 + ERA5 stub）
# =============================================================================


class _StubWeatherRepo:
    def get_typhoon_track(self, storm: str):
        return {
            "storm": {"sid": "2023199N14135", "name": "DOKSURI", "season": 2023},
            "track": [
                {
                    "obs_time": "2023-07-27 00:00:00",
                    "lat": 22.0,
                    "lon": 119.5,
                    "max_wind_kt": 105.0,
                    "r34_ne": 140.0,
                    "r34_se": 130.0,
                    "r34_sw": 120.0,
                    "r34_nw": 135.0,
                }
            ],
        }

    def _load_era5_hours_batch(self, kind: str, dts: list[datetime]) -> dict[str, dict[str, Any]]:
        lats = np.array([24.0, 21.0], dtype=np.float32)
        lons = np.array([118.0, 122.0], dtype=np.float32)
        out: dict[str, dict[str, Any]] = {}
        for dt_v in dts:
            hkey = ((dt_v + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)).isoformat(sep=" ")
            if kind == "oper":
                out[hkey] = {
                    "lats": lats,
                    "lons": lons,
                    "arrays": {
                        "u10": np.full((2, 2), -18.0, dtype=np.float32),
                        "v10": np.full((2, 2), 0.0, dtype=np.float32),
                    },
                }
            else:
                out[hkey] = {
                    "lats": lats,
                    "lons": lons,
                    "arrays": {
                        "swh": np.full((2, 2), 5.0, dtype=np.float32),
                        "shts": np.full((2, 2), 3.2, dtype=np.float32),
                        "mdts": np.full((2, 2), 270.0, dtype=np.float32),
                    },
                }
        return out


def test_phase4_service_seakeeping_and_evidence_map_action(tmp_path: Path):
    settings = Settings()
    registry = build_default_model_registry(settings)

    # 创建真实 Parquet 临时数据，端到端验证 AISRepository SQL 抽取 + ERA5 匹配 + IMO C1/C2 + ITTC/Fujiwara/SNNM
    pq_path = tmp_path / "ais_all.parquet"
    conn = duckdb.connect()
    conn.execute(
        """
        CREATE TABLE ais_all (
            mmsi VARCHAR,
            updatetime TIMESTAMP,
            lon DOUBLE,
            lat DOUBLE,
            speed DOUBLE,
            course DOUBLE,
            draught DOUBLE,
            ship_class VARCHAR,
            status VARCHAR
        )
        """
    )
    t0 = datetime(2023, 7, 27, 0, 0, 0)
    rows = [
        (
            "413999001",
            t0 + timedelta(minutes=20 * k),
            119.8 + 0.05 * k,
            22.4 + 0.02 * k,
            14.5,
            90.0,  # wave_from=270 => wave_to=90 (following sea -> C1 surf-riding!)
            9.5,
            "Cargo",
            "Under way using engine",
        )
        for k in range(10)
    ]
    conn.executemany("INSERT INTO ais_all VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.execute(f"COPY ais_all TO '{pq_path.as_posix()}' (FORMAT PARQUET)")
    conn.close()

    ais_repo = AISRepository(tmp_path)
    svc = AnalyticsService(ais_repo=ais_repo, model_registry=registry, weather_repo=_StubWeatherRepo())
    # 注入确定性逐小时 mwd/mwp 扩展场（UTC epoch 秒，波来自正西 270° -> 向东 90° 传播，周期 10.5s，Lpp≈165m -> λ≈172m 触发 C1）
    t_sec = np.array(
        [int((t0 + timedelta(hours=h)).replace(tzinfo=UTC).timestamp()) for h in range(5)],
        dtype=np.int64,
    )
    lats = np.array([24.0, 21.0], dtype=np.float32)
    lons = np.array([118.0, 122.0], dtype=np.float32)
    mwd = np.full((5, 2, 2), 270.0, dtype=np.float32)
    mwp = np.full((5, 2, 2), 10.5, dtype=np.float32)
    svc._extra_wave_loaded = True
    svc._extra_wave_cache = {
        "t_sec": t_sec,
        "lats": lats,
        "lons": lons,
        "mwd": mwd,
        "mwp": mwp,
        "source_file": "synthetic_mwd_mwp.nc",
    }

    res = svc.assess_vessel_seakeeping(
        mmsi="413999001",
        start_time="2023-07-27 00:00:00",
        end_time="2023-07-27 03:00:00",
        storm="DOKSURI",
        loa_m=170.0,
        beam_m=27.0,
        draught_m=9.5,
    )
    assert res["status"] == "ok"
    assert res["timezone"] == "UTC"
    assert res["data_coverage"]["mwd_mwp_coverage_pct"] == 100.0
    assert res["data_coverage"]["typhoon_core_wind_corrected_points"] == 10
    assert res["imo_stability"]["available"] is True
    assert res["imo_stability"]["c1_surf_riding_hours"] > 0.0
    assert len(res["risk_events"]) > 0
    if (settings.research_behavior_config_dir / "resistance_model.json").is_file():
        assert res["resistance_work"]["status"] == "ok"
        assert res["resistance_work"]["total_effective_work_kwh"] > 0.0
        assert "不可直接等同" in res["resistance_work"]["assumption_notice"]

    # Evidence & map_action extraction
    sources = tool_sources(res, "analytics__assess_vessel_seakeeping", category="analytics")
    assert len(sources) == 1
    assert sources[0]["source_type"] == "research_analytics"

    action = extract_map_action(
        "analytics__assess_vessel_seakeeping", {"mmsi": "413999001"}, res
    )
    assert action is not None
    assert action["action"] == "set_seakeeping_risk"
    assert action["mmsi"] == "413999001"
    assert len(action["risk_events"]) > 0


# =============================================================================
# Phase 5: CVaR-HRL + Rolling DP 远海避台 — 原始环境一致性 + REST/MCP/Skill 测试
# =============================================================================


def test_phase5_hrl_exact_parity_with_origin():
    settings = Settings()
    cache_dir = settings.research_hrl_cache_dir
    ckpt_path = settings.research_hrl_checkpoint_dir / "ours_a20_s42_best.pt"
    if not (cache_dir / "static_geo.npz").is_file() or not ckpt_path.is_file():
        pytest.skip("HRL cache or checkpoint not found on this machine")
    if not (ORIG_NEXT_ROOT / "env" / "typhoon_env.py").is_file():
        pytest.skip("Original next/env/typhoon_env.py not found")

    # 1. 新实现推演 doksuri_2023 route 122
    store = LazyTyphoonDataStore(cache_dir)
    model, _ = load_cvar_hrl_checkpoint(ckpt_path)
    env_new = TyphoonAvoidanceInferenceEnv(store, forecast_source="adeck")
    res_new = rollout_avoidance_policy(env_new, storm_id="doksuri_2023", route_id=122, model=model)
    assert res_new["arrived"] is True
    assert res_new["total_hours"] > 0

    # 2. 动态导入原始 next/env/typhoon_env.py 并对比完全一致的决策序列与指标
    orig_next_str = str(ORIG_NEXT_ROOT)
    if orig_next_str not in sys.path:
        sys.path.insert(0, orig_next_str)
    import torch
    from env.typhoon_env import (  # type: ignore[import-not-found]
        TyphoonAvoidanceEnv,
        TyphoonDataStore,
    )
    from models.networks import DuelingQuantileNetwork as OrigNet  # type: ignore[import-not-found]

    orig_store = TyphoonDataStore(str(cache_dir))
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    orig_model = OrigNet(**ck["kwargs"])
    orig_model.load_state_dict(ck["state_dict"])
    orig_model.eval()

    orig_env = TyphoonAvoidanceEnv(orig_store, forecast_source="adeck")
    obs, _ = orig_env.reset(
        storm_id="doksuri_2023",
        route_id=122,
        start_progress=0.0,
        depart_ts_h=res_new["t_start_h"],
    )
    orig_actions: list[int] = []
    done = False
    for _ in range(40):
        with torch.no_grad():
            g = torch.from_numpy(obs["grid"]).unsqueeze(0)
            v = torch.from_numpy(obs["vec"]).unsqueeze(0)
            m = torch.from_numpy(obs["action_mask"]).unsqueeze(0)
            q_vals = orig_model(g, v)
            scores = orig_model.cvar_scores(q_vals, m)
            a = int(torch.argmax(scores, dim=-1).item())
        orig_actions.append(a)
        obs, _r, term, trunc, _info = orig_env.step(a)
        done = term or trunc
        if done:
            break

    new_actions = [m["action_id"] for m in res_new["macro_log"]]
    assert new_actions == orig_actions, f"Action sequence mismatch: {new_actions} vs {orig_actions}"
    assert res_new["total_hours"] == float(orig_env.elapsed_h)
    assert res_new["r34_intrusion_h"] == pytest.approx(round(float(orig_env.ep_stats["r34_intrusion_h"]), 1), abs=1e-6)
    assert res_new["imo_violation_h"] == pytest.approx(round(float(orig_env.ep_stats["imo_violation_h"]), 1), abs=1e-6)
    assert res_new["max_swh_m"] == pytest.approx(round(float(orig_env.ep_stats["max_swh_m"]), 2), abs=1e-6)
    assert res_new["fuel_tons"] == pytest.approx(round(float(orig_env.ep_stats["fuel_tons"]), 2), abs=1e-6)


@pytest.mark.asyncio
async def test_phase5_service_rest_mcp_skill_and_map_action():
    settings = Settings()
    cache_dir = settings.research_hrl_cache_dir
    ckpt_path = settings.research_hrl_checkpoint_dir / "ours_a20_s42_best.pt"
    if not (cache_dir / "static_geo.npz").is_file() or not ckpt_path.is_file():
        pytest.skip("HRL cache or checkpoint not found on this machine")

    registry = build_default_model_registry(settings)
    svc = TyphoonAvoidanceService(settings=settings, model_registry=registry)

    # 1. Scenarios catalog
    sc = svc.list_scenarios()
    assert sc["total_storms"] >= 1
    assert sc["total_routes"] == 360
    assert sc["default_route_id"] == 122
    assert any(s["storm_id"] == "doksuri_2023" for s in sc["storms"])
    assert len(sc["risk_profiles"]) == 3

    # 2. Preset flagship route 122 rollout (all 3 strategies)
    plan_res = svc.plan_typhoon_avoidance(
        storm_id="doksuri_2023",
        route_id=122,
        risk_alpha=0.20,
        forecast_source="adeck",
    )
    assert plan_res["status"] == "ok"
    assert len(plan_res["plans"]) == 3
    keys = [p["strategy_key"] for p in plan_res["plans"]]
    assert keys == ["cvar_hrl", "standalone_dp", "normal_follow"]
    assert len(plan_res["typhoon_track"]) >= 2
    assert len(plan_res["bbox"]) == 4

    # 3. Custom OD rollout
    custom_res = svc.plan_typhoon_avoidance(
        storm_id="doksuri_2023",
        origin_lon=117.1,
        origin_lat=21.3,
        dest_lon=121.8,
        dest_lat=26.4,
        risk_alpha=0.10,
        forecast_source="adeck",
    )
    assert custom_res["status"] == "ok"
    assert custom_res["scenario"]["route_id"] is None
    assert len(custom_res["plans"]) == 3

    # 4. Evidence & map_action
    sources = tool_sources(plan_res, "avoidance__plan_typhoon_avoidance", category="avoidance")
    assert len(sources) == 1
    assert sources[0]["source_type"] == "typhoon_avoidance"

    action = extract_map_action(
        "avoidance__plan_typhoon_avoidance", {"storm_id": "doksuri_2023", "route_id": 122}, plan_res
    )
    assert action is not None
    assert action["action"] == "set_typhoon_avoidance"
    assert len(action["plans"]) == 3

    # 5. MCP server mounting + catalog discovery + read_only metadata
    test_app = FastAPI()
    mounted = mount_mcp_servers(test_app, avoidance_service=svc)
    assert "avoidance" in mounted
    catalog = await collect_mounted_mcp_catalog(mounted, settings=settings)
    names = {item["name"]: item for item in catalog}
    assert "avoidance__list_avoidance_scenarios" in names
    assert "avoidance__plan_typhoon_avoidance" in names
    assert names["avoidance__list_avoidance_scenarios"]["read_only"] is True
    assert names["avoidance__plan_typhoon_avoidance"]["read_only"] is True

    # 6. Agent Skill discovery
    loader = SkillLoader(SKILLS_DIR)
    skill_names = {s.name for s in loader.discover()}
    assert "maritime-typhoon-avoidance" in skill_names
    assert "maritime-spatial-analytics" in skill_names


def test_phase4_5_rest_endpoints_smoke():
    from backends.app.main import create_app

    settings = Settings()
    if not (settings.research_hrl_cache_dir / "static_geo.npz").is_file():
        pytest.skip("HRL cache not found")

    app = create_app()
    with TestClient(app) as client:
        r_sc = client.get("/api/vts/avoidance/scenarios")
        assert r_sc.status_code == 200
        body = r_sc.json()
        assert body["total_routes"] == 360

        r_plan = client.post(
            "/api/vts/avoidance/plan",
            json={
                "storm_id": "doksuri_2023",
                "route_id": 122,
                "risk_alpha": 0.20,
                "forecast_source": "adeck",
            },
        )
        assert r_plan.status_code == 200
        p_body = r_plan.json()
        assert p_body["status"] == "ok"
        assert len(p_body["plans"]) == 3
