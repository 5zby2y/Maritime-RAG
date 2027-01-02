"""Phase 5 远海台风多策略避台编排服务（CVaR-HRL + Rolling DP + 基准对比）。

职责边界：
- 持有按需延迟加载的 LazyTyphoonDataStore 与 CVaR-HRL PyTorch 推理模型缓存（从环境变量目录只读加载）；
- 提供场景目录检索（8 场台风 + 360 条预置 OD 航线）与单次三方案并行对比推演（原航线跟航 vs 纯 Rolling DP vs CVaR-HRL）；
- 所有输出时间戳统一转换为 UTC ISO 字符串，支持前端直接绘图与 MCP / map_action 联动。
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import Any

import numpy as np

from ..algorithms.registry import ResearchModelRegistry
from ..algorithms.seakeeping_physics import KT_TO_MS, NMI_TO_KM
from ..algorithms.typhoon_avoidance import (
    ALGORITHM_VERSION,
    DuelingQuantileNetwork,
    LazyTyphoonDataStore,
    TyphoonAvoidanceInferenceEnv,
    load_cvar_hrl_checkpoint,
    rollout_avoidance_policy,
)
from ..config.settings import Settings
from ..repository._duckdb_common import parse_utc_timestamp

_ALPHA_MODEL_MAP: dict[str, tuple[str, str, float]] = {
    "0.10": ("hrl_cvar_a10", "保守避险 (CVaR α=0.10)", 0.10),
    "0.20": ("hrl_cvar_a20", "旗舰平衡 (CVaR α=0.20)", 0.20),
    "1.00": ("hrl_cvar_a100", "风险中性 (期望最优 α=1.00)", 1.00),
}

_STORM_LABELS_ZH: dict[str, str] = {
    "doksuri_2023": "杜苏芮 DOKSURI (2023-07)",
    "khanun_2023": "卡努 KHANUN (2023-08)",
    "saola_2023": "苏拉 SAOLA (2023-08)",
    "haikui_2023": "海葵 HAIKUI (2023-08)",
    "koinu_2023": "小犬 KOINU (2023-10)",
    "gaemi_2024": "格美 GAEMI (2024-07)",
    "yagi_2024": "摩羯 YAGI (2024-09)",
    "kong_rey_2024": "康妮 KONG-REY (2024-10)",
}


def _hours_to_utc_str(ts_h: int) -> str:
    return datetime.fromtimestamp(int(ts_h) * 3600, UTC).replace(tzinfo=None).isoformat(sep=" ")


def _normalize_alpha_key(risk_alpha: float) -> str:
    if risk_alpha <= 0.15:
        return "0.10"
    if risk_alpha >= 0.60:
        return "1.00"
    return "0.20"


class TyphoonAvoidanceService:
    """远海台风多策略避台决策编排服务（按需延迟加载缓存与 PyTorch 权重）。"""

    def __init__(self, settings: Settings, model_registry: ResearchModelRegistry) -> None:
        self._settings = settings
        self._registry = model_registry
        self._lock = threading.RLock()
        self._store: LazyTyphoonDataStore | None = None
        self._models: dict[str, tuple[DuelingQuantileNetwork, dict[str, Any]]] = {}

    def _get_store(self) -> LazyTyphoonDataStore:
        with self._lock:
            if self._store is not None:
                return self._store
            cache_dir = self._settings.research_hrl_cache_dir
            if not (cache_dir / "static_geo.npz").is_file():
                raise ValueError(
                    f"远海避台预报缓存未找到：{cache_dir}（可通过环境变量 RESEARCH_HRL_CACHE_DIR 配置）"
                )
            self._store = LazyTyphoonDataStore(cache_dir)
            return self._store

    def _get_model(self, alpha_key: str) -> tuple[DuelingQuantileNetwork, dict[str, Any], str, str]:
        model_id, alpha_label, alpha_val = _ALPHA_MODEL_MAP[alpha_key]
        with self._lock:
            if model_id in self._models:
                m, meta = self._models[model_id]
                return m, meta, model_id, alpha_label
        spec = self._registry.get_spec(model_id)
        if spec.path is None or not spec.path.is_file():
            raise ValueError(
                f"CVaR-HRL 权重 '{model_id}' 未找到：{spec.path}（可通过 RESEARCH_HRL_CHECKPOINT_DIR 配置）"
            )
        model, meta = load_cvar_hrl_checkpoint(spec.path)
        meta["cvar_alpha"] = alpha_val
        meta["version"] = spec.version
        with self._lock:
            self._models[model_id] = (model, meta)
            return model, meta, model_id, alpha_label

    def list_scenarios(self) -> dict[str, Any]:
        """列出可用远海避台台风场景、代表性预设航线及 CVaR 风险偏好模型状态。"""
        store = self._get_store()
        ty_manifest = store.manifest.get("typhoons") or {}
        storms_out: list[dict[str, Any]] = []
        for sid in store.available_storm_ids():
            info = ty_manifest.get(sid) or {}
            storms_out.append(
                {
                    "storm_id": sid,
                    "label": _STORM_LABELS_ZH.get(sid, sid.upper()),
                    "split": info.get("split", "eval"),
                    "start_utc": info.get("start"),
                    "end_utc": info.get("end"),
                    "hours": info.get("hours"),
                    "max_bdeck_vmax_kt": info.get("max_bdeck_vmax_kt"),
                    "max_era_swh_m": round(float(info["max_era_swh_m"]), 2) if info.get("max_era_swh_m") is not None else None,
                    "supports_ec52": sid == "doksuri_2023" and (store.cache_dir / "doksuri_ec_ensemble.npz").is_file(),
                }
            )
        # 优先将杜苏芮排在首位，其余按时间排序
        storms_out.sort(key=lambda s: (0 if s["storm_id"] == "doksuri_2023" else 1, s["storm_id"]))

        # 挑选代表性预设航线（固定主测 OD + 各海域代表航线）
        sample_ids = [store.fixed_od_route_id]
        for zone in ("nearshore", "transitional", "offshore"):
            for rec in store.route_records:
                if rec["zone"] == zone and int(rec["route_id"]) not in sample_ids:
                    sample_ids.append(int(rec["route_id"]))
                    if sum(1 for r in sample_ids if store.route_records[r]["zone"] == zone) >= 3:
                        break
        sample_routes = []
        for rid in sample_ids:
            rec = store.route_records[rid]
            sample_routes.append(
                {
                    "route_id": rid,
                    "is_default_od": rid == store.fixed_od_route_id,
                    "zone": rec["zone"],
                    "corridor_id": rec.get("corridor_id", ""),
                    "path_nm": round(float(rec["path_km"]) / NMI_TO_KM, 1),
                    "origin": rec["origin"],
                    "dest": rec["dest"],
                    "label": (
                        f"#{rid} [{'旗舰OD' if rid == store.fixed_od_route_id else rec['zone']}] "
                        f"({rec['origin'][1]:.1f}°N,{rec['origin'][0]:.1f}°E → {rec['dest'][1]:.1f}°N,{rec['dest'][0]:.1f}°E, "
                        f"{float(rec['path_km']) / NMI_TO_KM:.0f}nm)"
                    ),
                }
            )

        risk_profiles = []
        for akey, (mid, label, aval) in _ALPHA_MODEL_MAP.items():
            risk_profiles.append(
                {
                    "alpha": aval,
                    "alpha_key": akey,
                    "model_id": mid,
                    "label": label,
                    "available": self._registry.has(mid) and self._registry.is_available(mid),
                }
            )

        return {
            "algorithm_version": ALGORITHM_VERSION,
            "timezone": "UTC",
            "total_storms": len(storms_out),
            "total_routes": len(store.route_records),
            "default_storm_id": "doksuri_2023" if any(s["storm_id"] == "doksuri_2023" for s in storms_out) else (storms_out[0]["storm_id"] if storms_out else None),
            "default_route_id": store.fixed_od_route_id,
            "storms": storms_out,
            "sample_routes": sample_routes,
            "risk_profiles": risk_profiles,
        }

    def plan_typhoon_avoidance(
        self,
        *,
        storm_id: str = "doksuri_2023",
        route_id: int | None = None,
        origin_lon: float | None = None,
        origin_lat: float | None = None,
        dest_lon: float | None = None,
        dest_lat: float | None = None,
        depart_time_utc: str | None = None,
        risk_alpha: float = 0.20,
        forecast_source: str = "adeck",
    ) -> dict[str, Any]:
        """运行三套远海避台方案因果对比推演：原航线跟航 vs 纯 Rolling DP vs CVaR-HRL 多策略避台。"""
        store = self._get_store()
        sid = storm_id.strip().lower()
        # 兼容直接传 "DOKSURI" 等英文简名
        avail = store.available_storm_ids()
        if sid not in avail:
            matched = next((a for a in avail if a.startswith(sid + "_") or sid in a), None)
            if matched is None:
                raise ValueError(f"未找到台风 '{storm_id}' 的避台预报缓存，可用：{', '.join(avail)}")
            sid = matched

        fcst_clean = (forecast_source or "adeck").strip().lower()
        if fcst_clean not in ("adeck", "ec52"):
            raise ValueError("forecast_source 必须是 adeck 或 ec52")

        custom_poly: np.ndarray | None = None
        if any(v is not None for v in (origin_lon, origin_lat, dest_lon, dest_lat)):
            if any(v is None for v in (origin_lon, origin_lat, dest_lon, dest_lat)):
                raise ValueError("自定义起终点必须同时提供 origin_lon/origin_lat/dest_lon/dest_lat")
            custom_poly = store.compute_custom_route_poly(
                float(origin_lon),  # type: ignore[arg-type]
                float(origin_lat),  # type: ignore[arg-type]
                float(dest_lon),    # type: ignore[arg-type]
                float(dest_lat),    # type: ignore[arg-type]
            )
            eff_route_id = None
        else:
            eff_route_id = int(route_id) if route_id is not None else store.fixed_od_route_id

        depart_ts_h: int | None = None
        if depart_time_utc and depart_time_utc.strip():
            dt_dep = parse_utc_timestamp(depart_time_utc, "depart_time_utc")
            if dt_dep is not None:
                depart_ts_h = int(round(dt_dep.replace(tzinfo=UTC).timestamp() / 3600.0))

        alpha_key = _normalize_alpha_key(float(risk_alpha))
        model, model_meta, model_id, alpha_label = self._get_model(alpha_key)

        env = TyphoonAvoidanceInferenceEnv(store, forecast_source=fcst_clean)

        raw_normal = rollout_avoidance_policy(
            env, storm_id=sid, route_id=eff_route_id, custom_poly=custom_poly, depart_ts_h=depart_ts_h, fixed_action=0
        )
        t_start_h = raw_normal["t_start_h"]
        ref_eta_h = round(float(env.ref_eta_h), 1)
        total_route_nm = round(float(env.total_route_km) / NMI_TO_KM, 1)
        orig_pt = [round(float(env.route_poly[0, 0]), 4), round(float(env.route_poly[0, 1]), 4)]
        dest_pt = [round(float(env.route_poly[-1, 0]), 4), round(float(env.route_poly[-1, 1]), 4)]
        zone_used = env.route_zone

        raw_dp = rollout_avoidance_policy(
            env, storm_id=sid, route_id=eff_route_id, custom_poly=custom_poly, depart_ts_h=t_start_h, fixed_action=-1
        )
        raw_hrl = rollout_avoidance_policy(
            env, storm_id=sid, route_id=eff_route_id, custom_poly=custom_poly, depart_ts_h=t_start_h, model=model
        )

        def _format_plan(key: str, label: str, raw: dict[str, Any]) -> dict[str, Any]:
            macro_out = [
                {
                    "step": m["step"],
                    "time_utc": _hours_to_utc_str(m["t_h"]),
                    "action_id": m["action_id"],
                    "action_name": m["action_name"],
                    "action_label_zh": m["action_label_zh"],
                    "semantic": m["semantic"],
                    "lon": m["lon"],
                    "lat": m["lat"],
                    "max_wind_kt": m["max_wind_kt"],
                    "max_swh_m": m["max_swh_m"],
                    "shelter_anch_id": m["shelter_anch_id"],
                }
                for m in raw["macro_log"]
            ]
            # 抽取高层策略切换点（供地图标注决策节点）
            decision_points = []
            prev_sem = None
            for m in macro_out:
                if m["semantic"] != prev_sem:
                    decision_points.append(m)
                    prev_sem = m["semantic"]

            traj_out = [
                {
                    "time_utc": _hours_to_utc_str(int(pt[0])),
                    "lon": round(float(pt[1]), 4),
                    "lat": round(float(pt[2]), 4),
                    "wind_kt": round(float(pt[3]) / KT_TO_MS, 1),
                    "swh_m": round(float(pt[4]), 2),
                    "action_id": int(pt[5]),
                    "speed_kn": round(float(pt[7]), 1),
                }
                for pt in raw["traj"]
            ]
            shelters_used = []
            seen_anch: set[int] = set()
            for aid in raw["anchor_ids"]:
                if aid in seen_anch:
                    continue
                seen_anch.add(aid)
                shelters_used.append(
                    {
                        "anch_id": int(aid),
                        "lon": round(float(store.geo["anch_lon"][aid]), 4),
                        "lat": round(float(store.geo["anch_lat"][aid]), 4),
                    }
                )
            return {
                "strategy_key": key,
                "label": label,
                "metrics": {
                    "arrived": raw["arrived"],
                    "total_hours": raw["total_hours"],
                    "delay_h": raw["delay_h"],
                    "total_dist_nm": raw["total_dist_nm"],
                    "fuel_tons": raw["fuel_tons"],
                    "max_wind_kt": raw["max_wind_kt"],
                    "max_swh_m": raw["max_swh_m"],
                    "r34_intrusion_h": raw["r34_intrusion_h"],
                    "imo_violation_h": raw["imo_violation_h"],
                    "combined_exceed_h": raw["combined_exceed_h"],
                    "wait_total_h": raw["wait_total_h"],
                    "sheltered_wait_h": raw["sheltered_wait_h"],
                    "episodic_risk_loss": raw["episodic_risk_loss"],
                    "episode_reward": raw["episode_reward"],
                    "decision_ms": raw["decision_ms"],
                },
                "action_timeline": macro_out,
                "decision_points": decision_points,
                "shelters_used": shelters_used,
                "trajectory": traj_out,
            }

        plan_normal = _format_plan("normal_follow", "基准：原航线正常跟航", raw_normal)
        plan_dp = _format_plan("standalone_dp", "基线：Rolling DP 走廊绕航", raw_dp)
        plan_hrl = _format_plan("cvar_hrl", f"推荐：CVaR-HRL 多策略避台 ({alpha_label})", raw_hrl)

        # 导出航次期间台风 B-deck 路径（每 3 小时采样，供前端同屏叠加台风轨迹）
        td = store.get_typhoon(sid)
        sim_ts = td["sim_ts"]
        end_h = t_start_h + int(max(raw_normal["total_hours"], raw_dp["total_hours"], raw_hrl["total_hours"], 48))
        ty_track_out = []
        for idx in range(0, len(sim_ts), 3):
            th = int(sim_ts[idx])
            if t_start_h - 12 <= th <= end_h + 12:
                r34_max_nm = round(float(np.max(td["bdeck_r34_km"][idx])) / NMI_TO_KM, 1)
                ty_track_out.append(
                    {
                        "time_utc": _hours_to_utc_str(th),
                        "lon": round(float(td["bdeck_lon"][idx]), 3),
                        "lat": round(float(td["bdeck_lat"][idx]), 3),
                        "vmax_kt": round(float(td["bdeck_vmax_kt"][idx]), 1),
                        "r34_max_nm": r34_max_nm,
                    }
                )

        # 计算 bbox 供地图自动定位
        all_lons = [p["lon"] for pl in (plan_normal, plan_dp, plan_hrl) for p in pl["trajectory"]]
        all_lats = [p["lat"] for pl in (plan_normal, plan_dp, plan_hrl) for p in pl["trajectory"]]
        bbox = [
            round(min(all_lons) - 0.6, 3),
            round(min(all_lats) - 0.6, 3),
            round(max(all_lons) + 0.6, 3),
            round(max(all_lats) + 0.6, 3),
        ]

        mn, md, mh = plan_normal["metrics"], plan_dp["metrics"], plan_hrl["metrics"]
        risk_red_vs_normal = (
            round((mn["episodic_risk_loss"] - mh["episodic_risk_loss"]) / mn["episodic_risk_loss"] * 100.0, 1)
            if mn["episodic_risk_loss"] > 1e-6
            else 0.0
        )

        return {
            "algorithm_version": ALGORITHM_VERSION,
            "timezone": "UTC",
            "status": "ok",
            "bbox": bbox,
            "scenario": {
                "storm_id": sid,
                "storm_label": _STORM_LABELS_ZH.get(sid, sid.upper()),
                "route_id": eff_route_id,
                "zone": zone_used,
                "origin": orig_pt,
                "dest": dest_pt,
                "depart_utc": _hours_to_utc_str(t_start_h),
                "ref_eta_h": ref_eta_h,
                "total_route_nm": total_route_nm,
                "forecast_source": fcst_clean,
                "risk_alpha": float(model_meta["cvar_alpha"]),
                "alpha_label": alpha_label,
                "model_id": model_id,
                "model_version": model_meta.get("version"),
            },
            "comparison_summary": {
                "r34_reduction_vs_normal_h": round(mn["r34_intrusion_h"] - mh["r34_intrusion_h"], 1),
                "imo_reduction_vs_normal_h": round(mn["imo_violation_h"] - mh["imo_violation_h"], 1),
                "max_swh_reduction_vs_normal_m": round(mn["max_swh_m"] - mh["max_swh_m"], 2),
                "risk_loss_reduction_vs_normal_pct": risk_red_vs_normal,
                "r34_reduction_vs_dp_h": round(md["r34_intrusion_h"] - mh["r34_intrusion_h"], 1),
                "extra_hours_vs_normal": round(mh["total_hours"] - mn["total_hours"], 1),
                "extra_fuel_vs_normal_tons": round(mh["fuel_tons"] - mn["fuel_tons"], 2),
            },
            "plans": [plan_hrl, plan_dp, plan_normal],
            "typhoon_track": ty_track_out,
            "methodology_note": "在线决策严格因果隔离（仅使用 t <= t_now 的 GFS-Wave 与 ATCF/EC 运行预报），事后安全与风浪风险基于小时级 ERA5 再分析与 JTWC 最佳路径评估。",
        }
