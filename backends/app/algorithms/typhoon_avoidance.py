"""论文 3 远海多策略避台决策核心算法（CVaR-HRL 网络 + CorridorRollingDP + 严格因果 Semi-MDP 环境）。

严格等价迁移自：
- `E:\\pythonCode\\wang_suggestion\\next\\models\\networks.py`
- `E:\\pythonCode\\wang_suggestion\\next\\baselines\\rolling_dp.py`
- `E:\\pythonCode\\wang_suggestion\\next\\env\\typhoon_env.py`

算法保真与工程约束：
- 完整保留 Multi-Lead 2D-CNN (22ch) + Dueling Quantile Head (N=50) 网络结构与 CVaR 下尾动作评分；
- 完整保留 CorridorRollingDP 280 km 共享走廊、8 层 × 9 横向节点、硬适航护栏与因果预报评估；
- 完整保留 Semi-MDP 严格因果隔离（在线观测与 DP 仅读取 init_ts <= t_now 的运行预报，事后物理推演严格基于小时级 ERA5 + JTWC B-deck）；
- 优化按需延迟加载：单场台风 `.npz` 在首次被请求时才读入内存，避免应用启动期占满内存。
"""

from __future__ import annotations

import heapq
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from .seakeeping_physics import (
    KMH_PER_KT,
    KT_TO_MS,
    bearing_deg,
    bilinear_sample_2d,
    check_imo_stability,
    era5_radial_wind_correction,
    fuel_consumption_tons,
    haversine_km,
    quadrant_r34_km,
    step_latlon,
    wave_added_speed_loss,
)

ALGORITHM_VERSION = "cvar_hrl_rolling_dp_v1"

ACTION_NAMES = [
    "normal_follow",       # 0
    "route_detour",        # 1
    "stationary_wait",     # 2
    "relocate_shelter_1",  # 3
    "relocate_shelter_2",  # 4
    "relocate_shelter_3",  # 5
    "resume_or_return",    # 6
]

ACTION_LABELS_ZH = {
    -1: "走廊滚动绕航 (Rolling DP)",
    0: "正常沿线跟航",
    1: "宽走廊主动绕航",
    2: "原地/避风区待机",
    3: "转移避风锚地 #1",
    4: "转移避风锚地 #2",
    5: "转移避风锚地 #3",
    6: "恢复航线 / 返航",
}

ACTION_TO_SEMANTIC = {
    -1: "detour",
    0: "normal",
    1: "detour",
    2: "wait",
    3: "relocate",
    4: "relocate",
    5: "relocate",
    6: "return",
}

MODE_SPECS = {
    "normal_follow": (20.0, np.array([13.0, 14.0], dtype=np.float32), 0.10, 1.80),
    "route_detour": (280.0, np.array([6.0, 10.0, 13.5], dtype=np.float32), 3.20, 0.90),
    "relocate_shelter": (100.0, np.array([8.5, 11.5, 13.5], dtype=np.float32), 1.80, 1.65),
    "resume_or_return": (130.0, np.array([10.0, 12.5, 13.8], dtype=np.float32), 1.50, 1.60),
    "standalone_dp": (280.0, np.array([4.0, 8.0, 11.0, 13.5], dtype=np.float32), 2.60, 0.95),
}


# =========================================================================
# Part 1: Neural Architectures (strictly identical to next/models/networks.py)
# =========================================================================


class MultiLeadCNNBackbone(nn.Module):
    """Spatiotemporal 2D-CNN encoder without recurrent GRU layers."""

    def __init__(
        self,
        n_leads: int = 5,
        grid_channels: int = 6,
        vec_dim: int = 46,
        use_cnn: bool = True,
        use_multilead: bool = True,
        spatial_dim: int = 64,
        fusion_dim: int = 128,
    ) -> None:
        super().__init__()
        self.n_leads = n_leads
        self.grid_channels = grid_channels
        self.use_cnn = use_cnn
        self.use_multilead = use_multilead
        self.spatial_dim = spatial_dim
        self.fusion_dim = fusion_dim

        if use_cnn:
            in_ch = (4 * n_leads + 2) if use_multilead else grid_channels
            c1, c2 = (24, 48) if use_multilead else (16, 32)
            self.cnn = nn.Sequential(
                nn.Conv2d(in_ch, c1, kernel_size=5, stride=2, padding=2),
                nn.GroupNorm(4, c1),
                nn.SiLU(inplace=True),
                nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, c2),
                nn.SiLU(inplace=True),
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
                nn.Linear(c2 * 4 * 4, spatial_dim),
                nn.LayerNorm(spatial_dim),
                nn.SiLU(inplace=True),
            )
        else:
            self.point_enc = nn.Sequential(
                nn.Linear(grid_channels, spatial_dim),
                nn.LayerNorm(spatial_dim),
                nn.SiLU(inplace=True),
            )

        self.vec_enc = nn.Sequential(
            nn.Linear(vec_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )

        self.fusion = nn.Sequential(
            nn.Linear(spatial_dim + 64, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, grid: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = grid.shape
        if self.use_cnn:
            if self.use_multilead:
                dyn = grid[:, :, :4, :, :].reshape(B, T * 4, H, W)
                stat = grid[:, 0, 4:6, :, :]
                x_spatial = torch.cat([dyn, stat], dim=1)
            else:
                x_spatial = grid[:, 0]
            spatial_feat = self.cnn(x_spatial)
        else:
            center = grid[:, 0, :, H // 2, W // 2]
            spatial_feat = self.point_enc(center)
        vec_feat = self.vec_enc(vec)
        return self.fusion(torch.cat([spatial_feat, vec_feat], dim=-1))


class DuelingQuantileNetwork(nn.Module):
    """Dueling QR-DQN head predicting N=50 return quantiles per action + CVaR risk-sensitive action score."""

    def __init__(
        self,
        n_actions: int = 7,
        n_quantiles: int = 50,
        vec_dim: int = 46,
        use_cnn: bool = True,
        use_multilead: bool = True,
        cvar_alpha: float = 0.20,
    ) -> None:
        super().__init__()
        self.n_actions = n_actions
        self.n_quantiles = n_quantiles
        self.cvar_alpha = float(cvar_alpha)
        self.k_cvar = max(1, int(round(self.cvar_alpha * n_quantiles)))

        self.backbone = MultiLeadCNNBackbone(
            n_leads=5, grid_channels=6, vec_dim=vec_dim, use_cnn=use_cnn, use_multilead=use_multilead
        )
        fdim = self.backbone.fusion_dim
        self.val_head = nn.Sequential(
            nn.Linear(fdim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, n_quantiles),
        )
        self.adv_head = nn.Sequential(
            nn.Linear(fdim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, n_actions * n_quantiles),
        )
        taus = (torch.arange(n_quantiles, dtype=torch.float32) + 0.5) / n_quantiles
        self.register_buffer("taus", taus.view(1, n_quantiles, 1))

    def forward(self, grid: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        h = self.backbone(grid, vec)
        val = self.val_head(h).unsqueeze(1)
        adv = self.adv_head(h).view(-1, self.n_actions, self.n_quantiles)
        return val + adv - adv.mean(dim=1, keepdim=True)

    def cvar_scores(self, quantiles: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.k_cvar >= self.n_quantiles:
            scores = quantiles.mean(dim=-1)
        else:
            q_sorted, _ = torch.sort(quantiles, dim=-1)
            scores = q_sorted[:, :, : self.k_cvar].mean(dim=-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        return scores


def load_cvar_hrl_checkpoint(path: Path) -> tuple[DuelingQuantileNetwork, dict[str, Any]]:
    """从 `.pt` 权重文件在 CPU 上延迟加载 DuelingQuantileNetwork（eval 模式）。"""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    kwargs = dict(ck.get("kwargs") or {})
    model = DuelingQuantileNetwork(**kwargs)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    meta = {
        "algo": ck.get("algo", "cvar_qr_dqn"),
        "kwargs": kwargs,
        "step": ck.get("step"),
        "val_metrics": ck.get("val_metrics"),
    }
    return model, meta


# =========================================================================
# Part 2: CorridorRollingDP (strictly identical to next/baselines/rolling_dp.py)
# =========================================================================


class CorridorRollingDP:
    """Deterministic curvilinear-corridor Dynamic Programming planner (24-h horizon, 3-h layers)."""

    def __init__(self, static_geo: dict[str, Any], n_layers: int = 8, n_lateral: int = 9, dt_layer_h: float = 3.0) -> None:
        self.nav_lat0 = float(static_geo["nav_lat"][0])
        self.nav_lon0 = float(static_geo["nav_lon"][0])
        self.nav_dlat = float(static_geo["nav_lat"][1] - static_geo["nav_lat"][0])
        self.nav_dlon = float(static_geo["nav_lon"][1] - static_geo["nav_lon"][0])
        self.navigable = static_geo["navigable_mask"]
        self.nav_h, self.nav_w = self.navigable.shape
        self.dist_coast = static_geo["dist_coast_km"]

        self.wx_lat0 = float(static_geo["wx_lat"][0])
        self.wx_lon0 = float(static_geo["wx_lon"][0])
        self.wx_dlat = float(static_geo["wx_lat"][1] - static_geo["wx_lat"][0])
        self.wx_dlon = float(static_geo["wx_lon"][1] - static_geo["wx_lon"][0])

        self.n_layers = n_layers
        self.n_lateral = n_lateral
        self.dt_layer_h = dt_layer_h
        self.lat_fracs = np.linspace(-1.0, 1.0, n_lateral, dtype=np.float32)
        self.lat_diff_mat = np.abs(np.arange(n_lateral)[:, None] - np.arange(n_lateral)[None, :])
        self.allowed_trans = self.lat_diff_mat <= 2
        self.last_guard_triggered = False

    def _is_navigable(self, lon: Any, lat: Any) -> Any:
        ii = np.round((lat - self.nav_lat0) / self.nav_dlat).astype(np.int32)
        jj = np.round((lon - self.nav_lon0) / self.nav_dlon).astype(np.int32)
        in_b = (ii >= 0) & (ii < self.nav_h) & (jj >= 0) & (jj < self.nav_w)
        return in_b & self.navigable[np.clip(ii, 0, self.nav_h - 1), np.clip(jj, 0, self.nav_w - 1)]

    def _segment_safe(self, lon0: Any, lat0: Any, lon1: Any, lat1: Any, n_checks: int = 6) -> Any:
        safe = np.ones_like(lon1, dtype=bool)
        for k in range(1, n_checks + 1):
            frac = k / n_checks
            safe &= self._is_navigable(lon0 + frac * (lon1 - lon0), lat0 + frac * (lat1 - lat0))
        return safe

    def plan_next_command(
        self,
        ship_lon: float,
        ship_lat: float,
        target_lon: float,
        target_lat: float,
        mode: str,
        fcst_bundle: dict[str, Any],
        lead_offset_h: float = 0.0,
    ) -> tuple[float, float]:
        self.last_guard_triggered = False
        if mode == "stationary_wait":
            ii = int(np.clip(round((ship_lat - self.nav_lat0) / self.nav_dlat), 0, self.nav_h - 1))
            jj = int(np.clip(round((ship_lon - self.nav_lon0) / self.nav_dlon), 0, self.nav_w - 1))
            f0_w = min(int(round(lead_offset_h / 12.0)), fcst_bundle["mwd"].shape[0] - 1)
            mwd_now = float(
                bilinear_sample_2d(
                    fcst_bundle["mwd"][f0_w], ship_lat, ship_lon, self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon
                )
            )
            return mwd_now, (0.0 if float(self.dist_coast[ii, jj]) <= 45.0 else 1.5)

        dist_tgt = float(haversine_km(ship_lon, ship_lat, target_lon, target_lat))
        if dist_tgt < 8.0:
            return float(bearing_deg(ship_lon, ship_lat, target_lon, target_lat)), 0.0

        half_width_km, speed_cands, rw, prog_w = MODE_SPECS[mode]
        hdg_axis = float(bearing_deg(ship_lon, ship_lat, target_lon, target_lat))
        perp_right = (hdg_axis + 90.0) % 360.0
        max_reach = min(dist_tgt, self.n_layers * self.dt_layer_h * 13.5 * KMH_PER_KT * 0.92)
        layer_dists = np.linspace(max_reach / self.n_layers, max_reach, self.n_layers)

        L, K = self.n_layers, self.n_lateral
        node_lon = np.empty((L, K), dtype=np.float32)
        node_lat = np.empty((L, K), dtype=np.float32)
        for li in range(L):
            clon, clat = step_latlon(ship_lon, ship_lat, hdg_axis, float(layer_dists[li]))
            taper = math.sin(math.pi * (li + 0.6) / (L + 0.8))
            offsets = self.lat_fracs * (half_width_km * max(0.35, taper))
            if li == L - 1 and dist_tgt <= max_reach * 1.08:
                offsets *= 0.15
            node_lon[li], node_lat[li] = step_latlon(clon, clat, perp_right, offsets)

        node_nav = self._is_navigable(node_lon, node_lat)
        node_risk = np.empty((L, K), dtype=np.float32)
        node_swh = np.empty((L, K), dtype=np.float32)
        node_wind = np.empty((L, K), dtype=np.float32)
        node_mwd = np.empty((L, K), dtype=np.float32)
        node_mwp = np.empty((L, K), dtype=np.float32)

        for li in range(L):
            fpos = min((lead_offset_h + (li + 1) * self.dt_layer_h) / 12.0, 3.999)
            f0 = int(fpos)
            a = fpos - f0
            w_val = (1.0 - a) * bilinear_sample_2d(
                fcst_bundle["wind"][f0], node_lat[li], node_lon[li], self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon
            ) + a * bilinear_sample_2d(
                fcst_bundle["wind"][f0 + 1], node_lat[li], node_lon[li], self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon
            )
            h_val = (1.0 - a) * bilinear_sample_2d(
                fcst_bundle["swh"][f0], node_lat[li], node_lon[li], self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon
            ) + a * bilinear_sample_2d(
                fcst_bundle["swh"][f0 + 1], node_lat[li], node_lon[li], self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon
            )
            node_wind[li] = w_val
            node_swh[li] = h_val
            node_mwp[li] = bilinear_sample_2d(
                fcst_bundle["mwp"][f0], node_lat[li], node_lon[li], self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon
            )
            node_mwd[li] = bilinear_sample_2d(
                fcst_bundle["mwd"][f0], node_lat[li], node_lon[li], self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon
            )

            slon = (1.0 - a) * fcst_bundle["storm_lon"][f0] + a * fcst_bundle["storm_lon"][f0 + 1]
            slat = (1.0 - a) * fcst_bundle["storm_lat"][f0] + a * fcst_bundle["storm_lat"][f0 + 1]
            sr34_4 = (1.0 - a) * fcst_bundle["storm_r34_4"][f0] + a * fcst_bundle["storm_r34_4"][f0 + 1]
            sig = (1.0 - a) * fcst_bundle["sigma_km"][f0] + a * fcst_bundle["sigma_km"][f0 + 1]

            d_st = haversine_km(node_lon[li], node_lat[li], slon, slat)
            sr34_q = quadrant_r34_km(node_lon[li], node_lat[li], slon, slat, sr34_4)
            eff_r34 = sr34_q + 0.5 * sig
            r34_pen = np.where(sr34_q > 0.0, np.maximum(0.0, (eff_r34 - d_st) / np.maximum(eff_r34, 80.0)), 0.0)

            w_pen = 0.35 * np.maximum(0.0, w_val / 13.5 - 1.0) ** 2 + 2.5 * np.maximum(0.0, w_val / 17.2 - 1.0) ** 2
            h_pen = 0.45 * np.maximum(0.0, h_val / 3.2 - 1.0) ** 2 + 3.5 * np.maximum(0.0, h_val / 4.5 - 1.0) ** 2
            node_risk[li] = rw * (w_pen + h_pen + 2.0 * (r34_pen ** 1.5)) + np.where(node_nav[li], 0.0, 1e5)

        dp_cost = np.full((L, K), 1e9, dtype=np.float32)
        first_choice_k = np.zeros((L, K), dtype=np.int32)
        first_choice_spd = np.full(K, float(speed_cands[-1]), dtype=np.float32)

        d0_km = haversine_km(ship_lon, ship_lat, node_lon[0], node_lat[0])
        hdg0 = bearing_deg(ship_lon, ship_lat, node_lon[0], node_lat[0])
        seg_ok0 = self._segment_safe(
            np.full(K, ship_lon, dtype=np.float32),
            np.full(K, ship_lat, dtype=np.float32),
            node_lon[0],
            node_lat[0],
        )

        best_c0 = np.full(K, 1e9, dtype=np.float32)
        for sp in speed_cands:
            sp_arr = np.full(K, sp, dtype=np.float32)
            v_act = wave_added_speed_loss(sp_arr, hdg0, node_swh[0], node_mwd[0], node_wind[0])
            dt_h = d0_km / np.maximum(v_act * KMH_PER_KT, 2.0)
            fuel = fuel_consumption_tons(sp_arr, dt_h)
            c1, c2 = check_imo_stability(v_act, hdg0, node_swh[0], node_mwd[0], node_mwp[0])
            imo_pen = 1.6 * (c1.astype(np.float32) + c2.astype(np.float32))
            edge_cost = dt_h * (0.28 + node_risk[0] + imo_pen) + 0.15 * fuel + np.where(seg_ok0, 0.0, 1e5)
            better = edge_cost < best_c0
            best_c0 = np.where(better, edge_cost, best_c0)
            first_choice_spd = np.where(better, sp, first_choice_spd)

        dp_cost[0] = best_c0
        first_choice_k[0] = np.arange(K, dtype=np.int32)

        v_nom = float(speed_cands[-1])
        for li in range(1, L):
            lo_prev, la_prev = node_lon[li - 1][:, None], node_lat[li - 1][:, None]
            lo_curr, la_curr = node_lon[li][None, :], node_lat[li][None, :]
            d_mat = haversine_km(lo_prev, la_prev, lo_curr, la_curr)
            hdg_mat = bearing_deg(lo_prev, la_prev, lo_curr, la_curr)
            v_act_mat = wave_added_speed_loss(
                np.full_like(d_mat, v_nom),
                hdg_mat,
                np.broadcast_to(node_swh[li][None, :], (K, K)),
                np.broadcast_to(node_mwd[li][None, :], (K, K)),
                np.broadcast_to(node_wind[li][None, :], (K, K)),
            )
            dt_mat = d_mat / np.maximum(v_act_mat * KMH_PER_KT, 2.0)
            mid_ok = self._is_navigable(0.5 * (lo_prev + lo_curr), 0.5 * (la_prev + la_curr))
            edge_mat = (
                dt_mat * (0.28 + node_risk[li][None, :])
                + 0.08 * self.lat_diff_mat
                + np.where(self.allowed_trans & mid_ok, 0.0, 1e5)
            )
            tot_mat = dp_cost[li - 1][:, None] + edge_mat
            best_prev = np.argmin(tot_mat, axis=0)
            dp_cost[li] = tot_mat[best_prev, np.arange(K)]
            first_choice_k[li] = first_choice_k[li - 1][best_prev]

        rem_d = haversine_km(node_lon[L - 1], node_lat[L - 1], target_lon, target_lat)
        k0 = int(first_choice_k[L - 1, int(np.argmin(dp_cost[L - 1] + prog_w * (rem_d / 25.0)))])

        if not seg_ok0[k0]:
            self.last_guard_triggered = True
            valid_k = np.where(seg_ok0)[0]
            if len(valid_k) > 0:
                k0 = int(valid_k[np.argmin(best_c0[valid_k])])
            else:
                for d_ang in (30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0):
                    alt_h = (hdg_axis + d_ang) % 360.0
                    alo, ala = step_latlon(ship_lon, ship_lat, alt_h, 22.0)
                    if self._is_navigable(np.array([alo]), np.array([ala]))[0]:
                        return alt_h, 9.0
                return hdg_axis, 0.0

        chosen_hdg = float(bearing_deg(ship_lon, ship_lat, float(node_lon[0, k0]), float(node_lat[0, k0])))
        return chosen_hdg, float(first_choice_spd[k0])


# =========================================================================
# Part 3: Lazy TyphoonDataStore & Strictly Causal Semi-MDP Env
# =========================================================================


class LazyTyphoonDataStore:
    """线程安全的按需延迟加载缓存：启动仅读 static_geo / routes_meta / manifest，单场台风 .npz 按需加载。"""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self._lock = threading.RLock()
        geo_npz = np.load(self.cache_dir / "static_geo.npz", allow_pickle=True)
        self.geo: dict[str, Any] = {k: geo_npz[k] for k in geo_npz.files}
        self.anch_tree = cKDTree(np.column_stack([self.geo["anch_lon"], self.geo["anch_lat"]]))

        self.routes_poly = np.load(self.cache_dir / "routes_library.npz")["routes_poly"]
        self.routes_meta = json.loads((self.cache_dir / "routes_meta.json").read_text(encoding="utf-8"))
        self.route_records: list[dict[str, Any]] = self.routes_meta["routes"]
        self.fixed_od_route_id = int(self.routes_meta["fixed_od_route_id"])
        manifest_path = self.cache_dir / "cache_manifest.json"
        self.manifest: dict[str, Any] = (
            json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {"typhoons": {}}
        )

        self._typhoons: dict[str, dict[str, Any]] = {}
        self._encounter_windows: dict[tuple[str, int], tuple[int, int]] = {}
        self._doksuri_ec: dict[str, Any] | None = None

    def available_storm_ids(self) -> list[str]:
        ty_dir = self.cache_dir / "typhoons"
        if not ty_dir.is_dir():
            return []
        return sorted(p.stem for p in ty_dir.glob("*.npz"))

    def get_typhoon(self, storm_id: str) -> dict[str, Any]:
        sid = storm_id.strip().lower()
        with self._lock:
            if sid in self._typhoons:
                return self._typhoons[sid]
        npz_path = self.cache_dir / "typhoons" / f"{sid}.npz"
        if not npz_path.is_file():
            raise ValueError(f"未找到台风预报缓存 '{storm_id}'，可用台风：{', '.join(self.available_storm_ids())}")
        npz = np.load(npz_path, allow_pickle=True)
        td = {k: npz[k] for k in npz.files}
        with self._lock:
            self._typhoons[sid] = td
            self._compute_encounter_windows_for(sid, td)
            return td

    def get_doksuri_ec(self) -> dict[str, Any] | None:
        with self._lock:
            if self._doksuri_ec is not None:
                return self._doksuri_ec
        ec_path = self.cache_dir / "doksuri_ec_ensemble.npz"
        if not ec_path.is_file():
            return None
        ec_npz = np.load(ec_path, allow_pickle=True)
        ec = {k: ec_npz[k] for k in ec_npz.files}
        with self._lock:
            self._doksuri_ec = ec
            return ec

    def _compute_encounter_windows_for(self, sid: str, td: dict[str, Any]) -> None:
        sim_ts = td["sim_ts"]
        b_lon, b_lat = td["bdeck_lon"], td["bdeck_lat"]
        t0, t1 = int(sim_ts[0]), int(sim_ts[-1])
        for rid, poly in enumerate(self.routes_poly):
            ref_eta_h = int(math.ceil(float(self.route_records[rid]["path_km"]) / (12.8 * KMH_PER_KT)))
            max_dep = t1 - min(108, ref_eta_h + 42)
            if max_dep < t0:
                continue
            pts = poly[[10, 30, 50, 70]]
            d_min_t = np.min([haversine_km(b_lon, b_lat, pts[p, 0], pts[p, 1]) for p in range(4)], axis=0)
            cpa_idx = int(np.argmin(d_min_t))
            if float(d_min_t[cpa_idx]) <= 620.0:
                cpa_t = int(sim_ts[cpa_idx])
                dep_lo = max(t0, cpa_t - ref_eta_h - 18)
                dep_hi = min(max_dep, cpa_t - 6)
                if dep_hi >= dep_lo:
                    self._encounter_windows[(sid, rid)] = (dep_lo, dep_hi)

    def get_encounter_window(self, storm_id: str, route_id: int) -> tuple[int, int] | None:
        self.get_typhoon(storm_id)
        return self._encounter_windows.get((storm_id.strip().lower(), int(route_id)))

    def compute_custom_route_poly(
        self,
        origin_lon: float,
        origin_lat: float,
        dest_lon: float,
        dest_lat: float,
        n_pts: int = 80,
    ) -> np.ndarray:
        """根据自定义起终点生成 80 点插值参考航线（若端点略偏陆地则自动吸附最近可航点）。"""
        nav = self.geo["navigable_mask"]
        lat0, lon0 = float(self.geo["nav_lat"][0]), float(self.geo["nav_lon"][0])
        dlat = float(self.geo["nav_lat"][1] - self.geo["nav_lat"][0])
        dlon = float(self.geo["nav_lon"][1] - self.geo["nav_lon"][0])
        nh, nw = nav.shape

        def _snap(lo: float, la: float) -> tuple[float, float]:
            ii = int(np.clip(round((la - lat0) / dlat), 0, nh - 1))
            jj = int(np.clip(round((lo - lon0) / dlon), 0, nw - 1))
            if bool(nav[ii, jj]):
                return float(lo), float(la)
            best = None
            for rad in range(1, 18):
                for di in range(-rad, rad + 1):
                    for dj in range(-rad, rad + 1):
                        ni, nj = ii + di, jj + dj
                        if 0 <= ni < nh and 0 <= nj < nw and bool(nav[ni, nj]):
                            d2 = di * di + dj * dj
                            if best is None or d2 < best[0]:
                                best = (d2, lon0 + nj * dlon, lat0 + ni * dlat)
                if best is not None:
                    return float(best[1]), float(best[2])
            raise ValueError(f"坐标 ({lo:.3f}°E, {la:.3f}°N) 附近无可航水域，请在西北太平洋预报域内选取海上点")

        o_lon, o_lat = _snap(origin_lon, origin_lat)
        d_lon, d_lat = _snap(dest_lon, dest_lat)
        if float(haversine_km(o_lon, o_lat, d_lon, d_lat)) < 50.0:
            raise ValueError("远海台风避台起终点直线距离需至少 50 km（约 27 nm）")

        # 优先检验直线是否全程可航；若穿过台湾岛/大陆/海南等陆地则自动在 navigable_mask 上跑 8 邻域 A* 绕岛
        lons_lin = np.linspace(o_lon, d_lon, n_pts, dtype=np.float64)
        lats_lin = np.linspace(o_lat, d_lat, n_pts, dtype=np.float64)
        ii_lin = np.clip(np.rint((lats_lin - lat0) / dlat).astype(np.int32), 0, nh - 1)
        jj_lin = np.clip(np.rint((lons_lin - lon0) / dlon).astype(np.int32), 0, nw - 1)
        if bool(np.all(nav[ii_lin, jj_lin])):
            return np.column_stack([lons_lin.astype(np.float32), lats_lin.astype(np.float32)])

        # A* 在 0.05° 海陆掩码上绕过岛屿/陆地，并偏好距岸 >= 15 km 的开阔水域
        dist_coast = self.geo.get("dist_coast_km")
        si = int(np.clip(round((o_lat - lat0) / dlat), 0, nh - 1))
        sj = int(np.clip(round((o_lon - lon0) / dlon), 0, nw - 1))
        gi = int(np.clip(round((d_lat - lat0) / dlat), 0, nh - 1))
        gj = int(np.clip(round((d_lon - lon0) / dlon), 0, nw - 1))

        g_score = np.full((nh, nw), np.inf, dtype=np.float64)
        g_score[si, sj] = 0.0
        parent_i = np.full((nh, nw), -1, dtype=np.int16)
        parent_j = np.full((nh, nw), -1, dtype=np.int16)
        heap: list[tuple[float, int, int]] = [(math.hypot(gi - si, gj - sj), si, sj)]
        nbrs = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142))
        found = False
        while heap:
            _, ci, cj = heapq.heappop(heap)
            if ci == gi and cj == gj:
                found = True
                break
            cur_g = g_score[ci, cj]
            for di, dj, step_c in nbrs:
                ni, nj = ci + di, cj + dj
                if 0 <= ni < nh and 0 <= nj < nw and bool(nav[ni, nj]):
                    coast_pen = 0.0
                    if dist_coast is not None:
                        dc = float(dist_coast[ni, nj])
                        if dc < 18.0:
                            coast_pen = 0.45 * (1.0 - dc / 18.0)
                    ng = cur_g + step_c * (1.0 + coast_pen)
                    if ng < g_score[ni, nj]:
                        g_score[ni, nj] = ng
                        parent_i[ni, nj] = ci
                        parent_j[ni, nj] = cj
                        heapq.heappush(heap, (ng + math.hypot(gi - ni, gj - nj), ni, nj))

        if not found:
            raise ValueError("所选起终点之间在当前预报海域内无连通可航水域，请重新在海上点选起终点")

        path_pts: list[tuple[float, float]] = []
        ci, cj = gi, gj
        while ci >= 0 and cj >= 0:
            path_pts.append((lon0 + cj * dlon, lat0 + ci * dlat))
            if ci == si and cj == sj:
                break
            pi, pj = int(parent_i[ci, cj]), int(parent_j[ci, cj])
            ci, cj = pi, pj
        path_pts.reverse()
        path_pts[0] = (o_lon, o_lat)
        path_pts[-1] = (d_lon, d_lat)

        arr = np.asarray(path_pts, dtype=np.float64)
        seg_d = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(seg_d)])
        total = float(cum[-1])
        if total <= 1e-9:
            return np.column_stack([lons_lin.astype(np.float32), lats_lin.astype(np.float32)])
        targets = np.linspace(0.0, total, n_pts)
        res_lon = np.interp(targets, cum, arr[:, 0]).astype(np.float32)
        res_lat = np.interp(targets, cum, arr[:, 1]).astype(np.float32)
        return np.column_stack([res_lon, res_lat])


class TyphoonAvoidanceInferenceEnv:
    """严格等价自 next/env/typhoon_env.py 的因果推理推演环境（支持预置航线与自定义 OD）。"""

    GRID_SIZE = 33
    GRID_HALF_SPAN_DEG = 6.0
    VEC_DIM = 46
    N_ACTIONS = 7
    N_LEADS = 5

    W_PROGRESS = 24.0
    W_WEATHER = 36.0
    W_R34 = 9.0
    W_IMO = 4.5
    W_TIME = 4.5
    W_FUEL = 3.5
    C_CHATTER_ABA = 2.0
    B_GOAL = 20.0
    B_FAIL = 22.0

    def __init__(
        self,
        store: LazyTyphoonDataStore,
        *,
        forecast_source: str = "adeck",
        max_episode_hours: int = 144,
    ) -> None:
        self.store = store
        self.geo = store.geo
        self.forecast_source = forecast_source
        self.max_episode_hours = max_episode_hours
        self.dp = CorridorRollingDP(self.geo, n_layers=8, n_lateral=9, dt_layer_h=3.0)

        self.wx_lat0 = float(self.geo["wx_lat"][0])
        self.wx_lon0 = float(self.geo["wx_lon"][0])
        self.wx_dlat = float(self.geo["wx_lat"][1] - self.geo["wx_lat"][0])
        self.wx_dlon = float(self.geo["wx_lon"][1] - self.geo["wx_lon"][0])

        self.nav_lat0 = float(self.geo["nav_lat"][0])
        self.nav_lon0 = float(self.geo["nav_lon"][0])
        self.nav_dlat = float(self.geo["nav_lat"][1] - self.geo["nav_lat"][0])
        self.nav_dlon = float(self.geo["nav_lon"][1] - self.geo["nav_lon"][0])
        self.nav_h, self.nav_w = self.geo["navigable_mask"].shape

        offs = np.linspace(-self.GRID_HALF_SPAN_DEG, self.GRID_HALF_SPAN_DEG, self.GRID_SIZE, dtype=np.float32)
        self.off_lon, self.off_lat = np.meshgrid(offs, offs)

        self.storm_id = ""
        self.route_id = -1
        self.route_zone = "custom"
        self.td: dict[str, Any] = {}
        self.route_poly = np.empty((0, 2), dtype=np.float32)
        self.route_cum_km = np.empty(0, dtype=np.float32)
        self.total_route_km = 50.0
        self.ref_eta_h = 24.0
        self.ref_fuel_tons = 30.0
        self.ship_lon = 0.0
        self.ship_lat = 0.0
        self.dest_lon = 0.0
        self.dest_lat = 0.0
        self.ship_hdg = 0.0
        self.ship_spd = 13.5
        self.t_start_h = 0
        self.t_now_h = 0
        self.elapsed_h = 0
        self.wait_total_h = 0
        self.prev_action = 0
        self.locked_anch_id = -1
        self.prev_semantic = "normal"
        self.prev2_semantic = "normal"
        self._last_fcst: dict[str, Any] = {}
        self.top3_anch_indices = [-1, -1, -1]
        self.top3_anch_feats = np.zeros((3, 5), dtype=np.float32)
        self.ep_stats: dict[str, Any] = {}

    def _is_navigable_pt(self, lon: float, lat: float) -> bool:
        ii = int(round((lat - self.nav_lat0) / self.nav_dlat))
        jj = int(round((lon - self.nav_lon0) / self.nav_dlon))
        return 0 <= ii < self.nav_h and 0 <= jj < self.nav_w and bool(self.geo["navigable_mask"][ii, jj])

    def _coast_and_depth(self, lon: float, lat: float) -> tuple[float, float]:
        ii = int(np.clip(round((lat - self.nav_lat0) / self.nav_dlat), 0, self.nav_h - 1))
        jj = int(np.clip(round((lon - self.nav_lon0) / self.nav_dlon), 0, self.nav_w - 1))
        return float(self.geo["dist_coast_km"][ii, jj]), float(self.geo["depth_m"][ii, jj])

    def _route_projection(self, lon: float, lat: float) -> tuple[float, float, int]:
        dists = haversine_km(lon, lat, self.route_poly[:, 0], self.route_poly[:, 1])
        idx = int(np.argmin(dists))
        return float(self.route_cum_km[idx] / self.total_route_km), float(dists[idx]), idx

    def _get_causal_forecast(self, t_h: int) -> dict[str, Any]:
        td = self.td
        g_inits = td["gfs_init_ts"]
        gi = max(0, min(int(np.searchsorted(g_inits, t_h, side="right")) - 1, len(g_inits) - 1))
        offset_h = float(np.clip(t_h - int(g_inits[gi]), 0, 24))
        g_leads = td["gfs_lead_h"].astype(np.float32)

        H, W = len(self.geo["wx_lat"]), len(self.geo["wx_lon"])
        out_wind = np.empty((self.N_LEADS, H, W), dtype=np.float32)
        out_swh = np.empty_like(out_wind)
        out_shts = np.empty_like(out_wind)
        out_mwp = np.empty_like(out_wind)
        out_mwd = np.empty_like(out_wind)

        for k in range(self.N_LEADS):
            req_lead = offset_h + 12.0 * k
            idx_hi = int(np.searchsorted(g_leads, req_lead))
            if idx_hi == 0:
                l0, l1, a = 0, 0, 0.0
            elif idx_hi >= len(g_leads):
                l0, l1, a = len(g_leads) - 1, len(g_leads) - 1, 0.0
            else:
                l0, l1 = idx_hi - 1, idx_hi
                a = float((req_lead - g_leads[l0]) / (g_leads[l1] - g_leads[l0]))
            out_wind[k] = (1.0 - a) * td["gfs_wind"][gi, l0] + a * td["gfs_wind"][gi, l1]
            out_swh[k] = (1.0 - a) * td["gfs_swh"][gi, l0] + a * td["gfs_swh"][gi, l1]
            out_shts[k] = (1.0 - a) * td["gfs_shts"][gi, l0] + a * td["gfs_shts"][gi, l1]
            out_mwp[k] = (1.0 - a) * td["gfs_mwp"][gi, l0] + a * td["gfs_mwp"][gi, l1]
            out_mwd[k] = td["gfs_mwd"][gi, l0]

        ec = self.store.get_doksuri_ec() if (self.forecast_source == "ec52" and self.storm_id == "doksuri_2023") else None
        if ec is not None:
            ai = max(0, min(int(np.searchsorted(ec["ec_init_ts"], t_h, side="right")) - 1, len(ec["ec_init_ts"]) - 1))
            a_off = float(np.clip(t_h - int(ec["ec_init_ts"][ai]), 0, 24))
            m_lat, m_lon, m_vmax, m_r34_4, sig = (
                ec["ec_mean_lat"][ai],
                ec["ec_mean_lon"][ai],
                ec["ec_mean_vmax_kt"][ai],
                ec["ec_mean_r34_km"][ai],
                ec["ec_sigma_km"][ai],
            )
        else:
            ai = max(0, min(int(np.searchsorted(td["adeck_init_ts"], t_h, side="right")) - 1, len(td["adeck_init_ts"]) - 1))
            a_off = float(np.clip(t_h - int(td["adeck_init_ts"][ai]), 0, 24))
            m_lat, m_lon, m_vmax, m_r34_4, sig = (
                td["adeck_mean_lat"][ai],
                td["adeck_mean_lon"][ai],
                td["adeck_mean_vmax_kt"][ai],
                td["adeck_mean_r34_km"][ai],
                td["adeck_sigma_km"][ai],
            )

        req_leads = a_off + np.array([0.0, 12.0, 24.0, 36.0, 48.0], dtype=np.float32)
        s_lat = np.interp(req_leads, g_leads, m_lat).astype(np.float32)
        s_lon = np.interp(req_leads, g_leads, m_lon).astype(np.float32)
        s_vmax = np.interp(req_leads, g_leads, m_vmax).astype(np.float32)
        s_r34_4 = np.column_stack([np.interp(req_leads, g_leads, m_r34_4[:, q]) for q in range(4)]).astype(np.float32)
        s_sig = np.interp(req_leads, g_leads, sig).astype(np.float32)

        sim_end = int(td["sim_ts"][-1])
        if t_h > sim_end:
            dt_ext = float(t_h - sim_end)
            n_b = len(td["bdeck_lon"])
            i_prev = max(0, n_b - 13)
            dt_vel = max(float(td["sim_ts"][-1] - td["sim_ts"][i_prev]), 1.0)
            v_lon = float(td["bdeck_lon"][-1] - td["bdeck_lon"][i_prev]) / dt_vel
            v_lat = float(td["bdeck_lat"][-1] - td["bdeck_lat"][i_prev]) / dt_vel
            lead_arr = np.array([0.0, 12.0, 24.0, 36.0, 48.0], dtype=np.float32)
            s_lon = (float(td["bdeck_lon"][-1]) + v_lon * (dt_ext + lead_arr)).astype(np.float32)
            s_lat = (float(td["bdeck_lat"][-1]) + v_lat * (dt_ext + lead_arr)).astype(np.float32)
            dec = np.exp(-(dt_ext + lead_arr) / 18.0).astype(np.float32)
            s_r34_4 = (td["bdeck_r34_km"][-1][None, :].astype(np.float32) * dec[:, None]).astype(np.float32)
            s_vmax = np.maximum(15.0, float(td["bdeck_vmax_kt"][-1]) * dec).astype(np.float32)

        return {
            "wind": out_wind,
            "swh": out_swh,
            "shts": out_shts,
            "mwp": out_mwp,
            "mwd": out_mwd,
            "storm_lon": s_lon,
            "storm_lat": s_lat,
            "storm_vmax": s_vmax,
            "storm_r34_4": s_r34_4,
            "sigma_km": s_sig,
            "in_data_window": bool(t_h <= sim_end),
        }

    def _get_ground_truth_at(self, t_h: int, lon: float, lat: float) -> tuple[float, float, float, float, float, float, float, bool]:
        td = self.td
        sim_ts = td["sim_ts"]
        in_data_window = bool(t_h <= int(sim_ts[-1]))
        ti = int(np.clip(t_h - int(sim_ts[0]), 0, len(sim_ts) - 1))
        era_w = float(bilinear_sample_2d(td["era_wind"][ti], lat, lon, self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon))
        era_h = float(bilinear_sample_2d(td["era_swh"][ti], lat, lon, self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon))
        era_mwd = float(bilinear_sample_2d(td["era_mwd"][ti], lat, lon, self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon))
        era_mwp = float(bilinear_sample_2d(td["era_mwp"][ti], lat, lon, self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon))

        if not in_data_window:
            dt_ext = float(t_h - int(sim_ts[-1]))
            n_b = len(td["bdeck_lon"])
            i_prev = max(0, n_b - 13)
            dt_vel = max(float(sim_ts[-1] - sim_ts[i_prev]), 1.0)
            v_lon = float(td["bdeck_lon"][-1] - td["bdeck_lon"][i_prev]) / dt_vel
            v_lat = float(td["bdeck_lat"][-1] - td["bdeck_lat"][i_prev]) / dt_vel
            ext_lon = float(td["bdeck_lon"][-1]) + v_lon * dt_ext
            ext_lat = float(td["bdeck_lat"][-1]) + v_lat * dt_ext
            dec = math.exp(-dt_ext / 18.0)
            ext_r34_4 = td["bdeck_r34_km"][-1].astype(np.float32) * dec
            ext_vmax = max(15.0, float(td["bdeck_vmax_kt"][-1]) * dec)
            d_storm = float(haversine_km(lon, lat, ext_lon, ext_lat))
            r34_q = float(quadrant_r34_km(lon, lat, ext_lon, ext_lat, ext_r34_4))
            return era_w, era_h, era_mwd, era_mwp, d_storm, r34_q, ext_vmax, False

        blon = float(td["bdeck_lon"][ti])
        blat = float(td["bdeck_lat"][ti])
        bvmax = float(td["bdeck_vmax_kt"][ti])
        br34_4 = td["bdeck_r34_km"][ti].astype(np.float32)
        d_storm = float(haversine_km(lon, lat, blon, blat))
        r34_q = float(quadrant_r34_km(lon, lat, blon, blat, br34_4))
        wind_corr = era5_radial_wind_correction(era_w, d_storm, bvmax, r34_q)
        return wind_corr, era_h, era_mwd, era_mwp, d_storm, r34_q, bvmax, True

    def _rank_top3_anchorages(self, fcst: dict[str, Any]) -> tuple[list[int], np.ndarray]:
        a_lon, a_lat = self.geo["anch_lon"], self.geo["anch_lat"]
        dists = haversine_km(self.ship_lon, self.ship_lat, a_lon, a_lat)
        cand = np.where((dists >= 12.0) & (dists <= 260.0))[0]
        if self.locked_anch_id >= 0 and (12.0 <= float(dists[self.locked_anch_id]) <= 290.0):
            if self.locked_anch_id not in cand:
                cand = np.append(cand, self.locked_anch_id)
        feats = np.zeros((3, 5), dtype=np.float32)
        top_ids = [-1, -1, -1]
        if len(cand) == 0:
            self.locked_anch_id = -1
            return top_ids, feats

        c_lon, c_lat, c_d = a_lon[cand], a_lat[cand], dists[cand]
        max_swh_24 = np.zeros(len(cand), dtype=np.float32)
        min_r34_margin = np.full(len(cand), 999.0, dtype=np.float32)
        for k in range(3):
            sh = bilinear_sample_2d(fcst["swh"][k], c_lat, c_lon, self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon)
            max_swh_24 = np.maximum(max_swh_24, sh)
            d_st = haversine_km(c_lon, c_lat, fcst["storm_lon"][k], fcst["storm_lat"][k])
            r34_q = quadrant_r34_km(c_lon, c_lat, fcst["storm_lon"][k], fcst["storm_lat"][k], fcst["storm_r34_4"][k])
            min_r34_margin = np.minimum(min_r34_margin, d_st - r34_q)

        order = np.argsort(2.2 * max_swh_24 + 0.006 * c_d - 0.004 * np.clip(min_r34_margin, -200.0, 400.0))
        chosen: list[int] = []
        if self.locked_anch_id >= 0 and self.locked_anch_id in cand:
            pos_lk = int(np.where(cand == self.locked_anch_id)[0][0])
            if float(max_swh_24[pos_lk]) < 4.5 and float(dists[self.locked_anch_id]) > 24.0:
                chosen.append(int(self.locked_anch_id))
            else:
                self.locked_anch_id = -1
        for oi in order:
            idx = int(cand[oi])
            if idx in chosen:
                continue
            if all(haversine_km(a_lon[idx], a_lat[idx], a_lon[p], a_lat[p]) >= 35.0 for p in chosen):
                chosen.append(idx)
                if len(chosen) == 3:
                    break
        for slot, idx in enumerate(chosen):
            top_ids[slot] = idx
            pos = int(np.where(cand == idx)[0][0])
            brg = float(bearing_deg(self.ship_lon, self.ship_lat, float(a_lon[idx]), float(a_lat[idx])))
            feats[slot] = [
                min(float(dists[idx]) / 260.0, 1.0),
                math.sin(math.radians(brg)),
                math.cos(math.radians(brg)),
                min(float(max_swh_24[pos]) / 10.0, 1.5),
                float(np.clip(min_r34_margin[pos] / 400.0, -1.0, 1.5)),
            ]
        return top_ids, feats

    def _build_obs(self) -> dict[str, Any]:
        fcst = self._get_causal_forecast(self.t_now_h)
        self._last_fcst = fcst
        self.top3_anch_indices, self.top3_anch_feats = self._rank_top3_anchorages(fcst)

        glon = self.ship_lon + self.off_lon
        glat = self.ship_lat + self.off_lat
        grid = np.empty((self.N_LEADS, 6, self.GRID_SIZE, self.GRID_SIZE), dtype=np.float32)

        nav_ch = bilinear_sample_2d(self.geo["wx_nav_mask"], glat, glon, self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon)
        d_dest = haversine_km(glon, glat, self.dest_lon, self.dest_lat)
        route_ch = np.exp(-((d_dest / 120.0) ** 2)).astype(np.float32)
        prog, cte, ridx = self._route_projection(self.ship_lon, self.ship_lat)
        sub_pts = self.route_poly[ridx : min(len(self.route_poly), ridx + 24) : 5]
        if len(sub_pts) > 0:
            dlat_p = (glat[:, :, None] - sub_pts[None, None, :, 1]) * 111.195
            dlon_p = (glon[:, :, None] - sub_pts[None, None, :, 0]) * (111.195 * math.cos(math.radians(self.ship_lat)))
            route_ch = np.maximum(
                route_ch,
                0.7 * np.exp(-np.min(dlat_p * dlat_p + dlon_p * dlon_p, axis=-1) / (65.0**2)).astype(np.float32),
            )

        for k in range(self.N_LEADS):
            grid[k, 0] = bilinear_sample_2d(fcst["wind"][k], glat, glon, self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon) / 35.0
            grid[k, 1] = bilinear_sample_2d(fcst["swh"][k], glat, glon, self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon) / 12.0
            grid[k, 2] = bilinear_sample_2d(fcst["shts"][k], glat, glon, self.wx_lat0, self.wx_lon0, self.wx_dlat, self.wx_dlon) / 8.0
            d_st = haversine_km(glon, glat, float(fcst["storm_lon"][k]), float(fcst["storm_lat"][k]))
            r34_grid = np.maximum(
                quadrant_r34_km(glon, glat, float(fcst["storm_lon"][k]), float(fcst["storm_lat"][k]), fcst["storm_r34_4"][k]),
                40.0,
            )
            sig_k = max(float(fcst["sigma_km"][k]), 35.0)
            grid[k, 3] = 1.0 / (1.0 + np.exp(-np.clip(1.7 * (r34_grid - d_st) / sig_k, -12.0, 12.0)))
            grid[k, 4] = nav_ch
            grid[k, 5] = route_ch

        dist_dest = float(haversine_km(self.ship_lon, self.ship_lat, self.dest_lon, self.dest_lat))
        brg_dest = float(bearing_deg(self.ship_lon, self.ship_lat, self.dest_lon, self.dest_lat))
        c_dist, depth = self._coast_and_depth(self.ship_lon, self.ship_lat)
        sem_map = {"normal": 0, "detour": 1, "wait": 2, "relocate": 3, "return": 1}
        sem_oh = [0.0, 0.0, 0.0, 0.0]
        sem_oh[sem_map[ACTION_TO_SEMANTIC[self.prev_action]]] = 1.0

        st_feats = []
        for k in (0, 2, 4):
            ds = float(haversine_km(self.ship_lon, self.ship_lat, float(fcst["storm_lon"][k]), float(fcst["storm_lat"][k])))
            bs = float(bearing_deg(self.ship_lon, self.ship_lat, float(fcst["storm_lon"][k]), float(fcst["storm_lat"][k])))
            r34_q = float(
                quadrant_r34_km(self.ship_lon, self.ship_lat, float(fcst["storm_lon"][k]), float(fcst["storm_lat"][k]), fcst["storm_r34_4"][k])
            )
            st_feats.extend(
                [
                    min(ds / 1200.0, 1.5),
                    math.sin(math.radians(bs - brg_dest)),
                    math.cos(math.radians(bs - brg_dest)),
                    float(np.clip((ds - r34_q) / 400.0, -1.0, 2.0)),
                    float(fcst["storm_vmax"][k]) / 120.0,
                ]
            )

        mid = self.GRID_SIZE // 2
        w_loc0 = float(grid[0, 0, mid, mid])
        h_loc0 = float(grid[0, 1, mid, mid])
        h_loc24 = float(grid[2, 1, mid, mid])
        sig24 = min(float(fcst["sigma_km"][2]) / 300.0, 1.5)

        vec = np.array(
            [
                prog,
                min(dist_dest / 1200.0, 1.5),
                min(cte / 300.0, 1.5),
                min(c_dist / 200.0, 1.5),
                min(depth / 500.0, 1.5),
                self.ship_spd / 13.5,
                self.elapsed_h / float(self.max_episode_hours),
                self.wait_total_h / 72.0,
                w_loc0,
                h_loc0,
                h_loc24,
                sig24,
            ]
            + sem_oh
            + st_feats
            + self.top3_anch_feats.flatten().tolist(),
            dtype=np.float32,
        )

        mask = np.zeros(self.N_ACTIONS, dtype=bool)
        mask[0] = True
        mask[1] = True
        d_nearest_anch = float(self.store.anch_tree.query([self.ship_lon, self.ship_lat])[0]) * 111.0
        at_shelter = d_nearest_anch <= 26.0
        loc_swh0_m = h_loc0 * 12.0
        loc_swh24_m = h_loc24 * 12.0
        mask[2] = (at_shelter and loc_swh0_m < 6.0) or (c_dist <= 95.0 and loc_swh0_m < 5.0 and loc_swh24_m < 5.8)
        shelter_in_danger = (loc_swh0_m >= 4.8) or (loc_swh24_m >= 5.0)
        if (c_dist <= 185.0) and (not at_shelter or shelter_in_danger):
            for slot in range(3):
                aidx = self.top3_anch_indices[slot]
                if aidx >= 0:
                    da = float(haversine_km(self.ship_lon, self.ship_lat, float(self.geo["anch_lon"][aidx]), float(self.geo["anch_lat"][aidx])))
                    if 24.0 < da <= 260.0:
                        mask[3 + slot] = True
        mask[6] = (cte >= 18.0) or at_shelter or (self.prev_action in (1, 2, 3, 4, 5))
        return {"grid": grid, "vec": vec, "action_mask": mask}

    def reset(
        self,
        *,
        storm_id: str,
        route_id: int | None = None,
        custom_poly: np.ndarray | None = None,
        start_progress: float = 0.0,
        depart_ts_h: int | None = None,
    ) -> dict[str, Any]:
        self.storm_id = storm_id.strip().lower()
        self.td = self.store.get_typhoon(self.storm_id)
        self.locked_anch_id = -1
        self.prev_semantic = "normal"
        self.prev2_semantic = "normal"

        if custom_poly is not None:
            self.route_id = -1
            self.route_zone = "custom"
            base_poly = custom_poly
            sim_ts = self.td["sim_ts"]
            t0, t1 = int(sim_ts[0]), int(sim_ts[-1])
            pts = base_poly[[10, 30, 50, 70]]
            d_min_t = np.min([haversine_km(self.td["bdeck_lon"], self.td["bdeck_lat"], pts[p, 0], pts[p, 1]) for p in range(4)], axis=0)
            cpa_t = int(sim_ts[int(np.argmin(d_min_t))])
            est_h = int(math.ceil(float(haversine_km(base_poly[0, 0], base_poly[0, 1], base_poly[-1, 0], base_poly[-1, 1])) / (12.8 * KMH_PER_KT)))
            default_dep = int(np.clip(cpa_t - max(18, est_h // 2 + 6), t0, max(t0, t1 - 36)))
        else:
            self.route_id = int(route_id if route_id is not None else self.store.fixed_od_route_id)
            if not 0 <= self.route_id < len(self.store.routes_poly):
                raise ValueError(f"route_id 超出范围（0 ~ {len(self.store.routes_poly) - 1}）")
            self.route_zone = str(self.store.route_records[self.route_id]["zone"])
            base_poly = self.store.routes_poly[self.route_id]
            win = self.store.get_encounter_window(self.storm_id, self.route_id)
            sim_ts = self.td["sim_ts"]
            default_dep = int((win[0] + win[1]) // 2) if win is not None else int(sim_ts[0]) + 12

        start_idx = int(np.clip(round(float(start_progress) * (len(base_poly) - 1)), 0, max(0, len(base_poly) - 25)))
        self.route_poly = base_poly[start_idx:].copy()
        seg_d = haversine_km(self.route_poly[:-1, 0], self.route_poly[:-1, 1], self.route_poly[1:, 0], self.route_poly[1:, 1])
        self.route_cum_km = np.concatenate([[0.0], np.cumsum(seg_d)]).astype(np.float32)
        self.total_route_km = max(float(self.route_cum_km[-1]), 50.0)
        self.ref_eta_h = self.total_route_km / (12.8 * KMH_PER_KT)
        self.ref_fuel_tons = float(fuel_consumption_tons(13.5, self.ref_eta_h))

        self.ship_lon = float(self.route_poly[0, 0])
        self.ship_lat = float(self.route_poly[0, 1])
        self.dest_lon = float(self.route_poly[-1, 0])
        self.dest_lat = float(self.route_poly[-1, 1])
        idx_hdg = min(3, len(self.route_poly) - 1)
        self.ship_hdg = float(bearing_deg(self.ship_lon, self.ship_lat, float(self.route_poly[idx_hdg, 0]), float(self.route_poly[idx_hdg, 1])))
        self.ship_spd = 13.5

        sim_ts = self.td["sim_ts"]
        self.t_start_h = (
            int(np.clip(int(depart_ts_h), int(sim_ts[0]), int(sim_ts[-1]) - 12))
            if depart_ts_h is not None
            else default_dep
        )
        self.t_now_h = self.t_start_h
        self.elapsed_h = 0
        self.wait_total_h = 0
        self.prev_action = 0

        self.ep_stats = {
            "storm_id": self.storm_id,
            "route_id": self.route_id,
            "zone": self.route_zone,
            "t_start_h": self.t_start_h,
            "max_wind_ms": 0.0,
            "max_swh_m": 0.0,
            "wind_exceed_h": 0.0,
            "swh_exceed_h": 0.0,
            "combined_exceed_h": 0.0,
            "raw_max_wind_ms": 0.0,
            "raw_max_swh_m": 0.0,
            "sheltered_wait_h": 0.0,
            "r34_intrusion_h": 0.0,
            "imo_violation_h": 0.0,
            "nav_block_interceptions": 0,
            "dp_guard_interceptions": 0,
            "total_dist_km": 0.0,
            "fuel_tons": 0.0,
            "episodic_risk_loss": 0.0,
            "episode_reward": 0.0,
            "ref_eta_h": self.ref_eta_h,
            "actions": [],
            "anchor_ids": [],
            "semantic_seq": [],
            "macro_log": [],
            "traj": [(self.t_now_h, self.ship_lon, self.ship_lat, 0.0, 0.0, 0, self.ship_spd, self.ship_spd)],
            "dp_ms_list": [],
        }
        return self._build_obs()

    def _lookahead_route_point(self, dist_ahead_km: float) -> tuple[float, float]:
        _, _, ridx = self._route_projection(self.ship_lon, self.ship_lat)
        rem_cum = self.route_cum_km - self.route_cum_km[ridx]
        la_idx = min(int(np.searchsorted(rem_cum, dist_ahead_km)), len(self.route_poly) - 1)
        return float(self.route_poly[la_idx, 0]), float(self.route_poly[la_idx, 1])

    def _resolve_target(self, action: int) -> tuple[str, float, float]:
        if action == -1:
            return "standalone_dp", *self._lookahead_route_point(340.0)
        if action == 0:
            return "normal_follow", *self._lookahead_route_point(170.0)
        if action == 1:
            return "route_detour", *self._lookahead_route_point(340.0)
        if action == 2:
            return "stationary_wait", self.ship_lon, self.ship_lat
        if action in (3, 4, 5):
            aidx = self.top3_anch_indices[action - 3]
            return "relocate_shelter", float(self.geo["anch_lon"][aidx]), float(self.geo["anch_lat"][aidx])
        return "resume_or_return", *self._lookahead_route_point(140.0)

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        t_dec0 = time.perf_counter()
        act_i = int(action)
        mode, tgt_lon, tgt_lat = self._resolve_target(act_i)

        chosen_anch = -1
        if act_i in (3, 4, 5):
            chosen_anch = int(self.top3_anch_indices[act_i - 3])
            self.locked_anch_id = chosen_anch
        elif act_i in (0, 1, 2, 6):
            self.locked_anch_id = -1
        self.ep_stats["anchor_ids"].append(chosen_anch)

        sem_now = ACTION_TO_SEMANTIC[act_i]
        is_aba_chatter = (
            len(self.ep_stats["semantic_seq"]) >= 2
            and sem_now == self.prev2_semantic
            and sem_now != self.prev_semantic
        )
        self.ep_stats["actions"].append(act_i)
        self.ep_stats["semantic_seq"].append(sem_now)

        macro_start_t = self.t_now_h
        macro_start_lon = self.ship_lon
        macro_start_lat = self.ship_lat

        fcst = self._last_fcst
        prev_dist_dest = float(haversine_km(self.ship_lon, self.ship_lat, self.dest_lon, self.dest_lat))

        sum_weather = 0.0
        sum_r34 = 0.0
        sum_imo = 0.0
        step_fuel = 0.0
        step_hours = 0
        max_w_step = 0.0
        max_h_step = 0.0
        arrived = False
        truncated = False
        hdg_cmd, spd_cmd = self.ship_hdg, 13.5

        for h_sub in range(6):
            sub_mode = (
                "stationary_wait"
                if (mode == "relocate_shelter" and haversine_km(self.ship_lon, self.ship_lat, tgt_lon, tgt_lat) <= 16.0)
                else mode
            )
            if h_sub % 3 == 0 or sub_mode == "stationary_wait":
                hdg_cmd, spd_cmd = self.dp.plan_next_command(
                    self.ship_lon, self.ship_lat, tgt_lon, tgt_lat, sub_mode, fcst, lead_offset_h=float(h_sub)
                )
                if self.dp.last_guard_triggered:
                    self.ep_stats["dp_guard_interceptions"] += 1

            w_raw, swh_raw, mwd_true, mwp_true, d_storm_true, r34_q_true, _, _ = self._get_ground_truth_at(
                self.t_now_h, self.ship_lon, self.ship_lat
            )
            v_act = float(wave_added_speed_loss(spd_cmd, hdg_cmd, swh_raw, mwd_true, w_raw))
            is_wait = (sub_mode == "stationary_wait") or (v_act <= 1.6)

            w_true, swh_true = w_raw, swh_raw
            if sub_mode == "stationary_wait":
                c_dist_now, _ = self._coast_and_depth(self.ship_lon, self.ship_lat)
                d_anch_now = float(self.store.anch_tree.query([self.ship_lon, self.ship_lat])[0]) * 111.0
                if d_anch_now <= 26.0:
                    swh_true = swh_raw * 0.55
                    w_true = w_raw * 0.80
                    self.ep_stats["sheltered_wait_h"] += 1.0
                elif c_dist_now <= 50.0:
                    swh_true = swh_raw * 0.72
                    w_true = w_raw * 0.88
                    self.ep_stats["sheltered_wait_h"] += 1.0

            step_km = v_act * KMH_PER_KT
            moved_km = 0.0
            if step_km > 0.1:
                nlo, nla = step_latlon(self.ship_lon, self.ship_lat, hdg_cmd, step_km)
                if self._is_navigable_pt(0.5 * (self.ship_lon + nlo), 0.5 * (self.ship_lat + nla)) and self._is_navigable_pt(nlo, nla):
                    self.ship_lon, self.ship_lat = float(nlo), float(nla)
                    moved_km = step_km
                else:
                    self.ep_stats["nav_block_interceptions"] += 1
                    v_act, is_wait = 0.0, True

            self.ship_hdg, self.ship_spd = hdg_cmd, v_act
            fuel_1h = float(fuel_consumption_tons(spd_cmd, 1.0, is_waiting=is_wait))
            c1, c2 = check_imo_stability(v_act, hdg_cmd, swh_true, mwd_true, mwp_true)
            imo_cnt = (int(bool(c1)) + int(bool(c2))) if not is_wait else 0

            w_ex = 1.0 if w_true > 17.2 else 0.0
            h_ex = 1.0 if swh_true > 4.5 else 0.0
            comb_ex = 1.0 if (w_true > 17.2 or swh_true > 4.5) else 0.0
            r34_in = 1.0 if (r34_q_true > 0.0 and d_storm_true <= r34_q_true) else 0.0

            max_w_step = max(max_w_step, w_true)
            max_h_step = max(max_h_step, swh_true)
            self.ep_stats["max_wind_ms"] = max(self.ep_stats["max_wind_ms"], w_true)
            self.ep_stats["max_swh_m"] = max(self.ep_stats["max_swh_m"], swh_true)
            self.ep_stats["raw_max_wind_ms"] = max(self.ep_stats["raw_max_wind_ms"], w_raw)
            self.ep_stats["raw_max_swh_m"] = max(self.ep_stats["raw_max_swh_m"], swh_raw)
            self.ep_stats["wind_exceed_h"] += w_ex
            self.ep_stats["swh_exceed_h"] += h_ex
            self.ep_stats["combined_exceed_h"] += comb_ex
            self.ep_stats["r34_intrusion_h"] += r34_in
            self.ep_stats["imo_violation_h"] += float(imo_cnt > 0)
            self.ep_stats["total_dist_km"] += moved_km
            self.ep_stats["fuel_tons"] += fuel_1h
            if is_wait:
                self.wait_total_h += 1

            wx_h = (
                0.35 * max(0.0, w_true / 13.5 - 1.0) ** 2
                + 2.50 * max(0.0, w_true / 17.2 - 1.0) ** 2
                + 0.45 * max(0.0, swh_true / 3.2 - 1.0) ** 2
                + 3.50 * max(0.0, swh_true / 4.5 - 1.0) ** 2
            )
            sum_weather += wx_h
            sum_r34 += r34_in
            sum_imo += float(imo_cnt)
            step_fuel += fuel_1h
            step_hours += 1

            self.t_now_h += 1
            self.elapsed_h += 1
            self.ep_stats["traj"].append(
                (self.t_now_h, self.ship_lon, self.ship_lat, w_true, swh_true, act_i, float(spd_cmd), float(v_act))
            )

            if float(haversine_km(self.ship_lon, self.ship_lat, self.dest_lon, self.dest_lat)) <= 20.0:
                arrived = True
                break
            if self.elapsed_h >= self.max_episode_hours:
                truncated = True
                break

        dp_ms = (time.perf_counter() - t_dec0) * 1000.0
        self.ep_stats["dp_ms_list"].append(dp_ms)
        self.ep_stats["macro_log"].append(
            {
                "step": len(self.ep_stats["actions"]),
                "t_h": macro_start_t,
                "action_id": act_i,
                "action_name": "standalone_dp" if act_i == -1 else ACTION_NAMES[act_i],
                "action_label_zh": ACTION_LABELS_ZH.get(act_i, str(act_i)),
                "semantic": sem_now,
                "lon": round(macro_start_lon, 4),
                "lat": round(macro_start_lat, 4),
                "max_wind_kt": round(max_w_step / KT_TO_MS, 1),
                "max_swh_m": round(max_h_step, 2),
                "shelter_anch_id": chosen_anch if chosen_anch >= 0 else None,
            }
        )

        new_dist_dest = float(haversine_km(self.ship_lon, self.ship_lat, self.dest_lon, self.dest_lat))
        r_progress = self.W_PROGRESS * ((prev_dist_dest - new_dist_dest) / self.total_route_km)
        c_weather = self.W_WEATHER * (sum_weather / 6.0)
        c_r34 = self.W_R34 * (sum_r34 / 6.0)
        c_imo = self.W_IMO * (sum_imo / 6.0)
        c_time = self.W_TIME * (step_hours / self.ref_eta_h)
        c_fuel = self.W_FUEL * (step_fuel / self.ref_fuel_tons)

        self.ep_stats["episodic_risk_loss"] += c_weather + c_r34 + c_imo
        r_arrival = self.B_GOAL if arrived else (-self.B_FAIL - 12.0 * (new_dist_dest / self.total_route_km) if truncated else 0.0)
        macro_reward = r_progress + r_arrival - c_weather - c_r34 - c_imo - c_time - c_fuel - (self.C_CHATTER_ABA if is_aba_chatter else 0.0)
        self.ep_stats["episode_reward"] += macro_reward
        self.prev2_semantic = self.prev_semantic
        self.prev_semantic = sem_now
        self.prev_action = act_i

        next_obs = self._build_obs()
        delay_h = max(0.0, self.elapsed_h - self.ref_eta_h) if arrived else max(0.0, self.elapsed_h + new_dist_dest / 22.0 - self.ref_eta_h)
        info: dict[str, Any] = {"arrived": arrived, "truncated": truncated, "remaining_km": new_dist_dest, "delay_h": delay_h}
        return next_obs, float(macro_reward), arrived, truncated, info


def rollout_avoidance_policy(
    env: TyphoonAvoidanceInferenceEnv,
    *,
    storm_id: str,
    route_id: int | None = None,
    custom_poly: np.ndarray | None = None,
    depart_ts_h: int | None = None,
    fixed_action: int | None = None,
    model: DuelingQuantileNetwork | None = None,
) -> dict[str, Any]:
    """执行单套策略的完整因果推演并返回指标、策略时序与逐小时轨迹。"""
    obs = env.reset(
        storm_id=storm_id,
        route_id=route_id,
        custom_poly=custom_poly,
        depart_ts_h=depart_ts_h,
    )
    arrived = False
    delay_h = 0.0
    for _ in range(40):
        if fixed_action is not None:
            act = int(fixed_action)
        elif model is not None:
            with torch.no_grad():
                g_t = torch.from_numpy(obs["grid"]).unsqueeze(0)
                v_t = torch.from_numpy(obs["vec"]).unsqueeze(0)
                m_t = torch.from_numpy(obs["action_mask"]).unsqueeze(0)
                q_vals = model(g_t, v_t)
                scores = model.cvar_scores(q_vals, m_t)
                act = int(torch.argmax(scores, dim=-1).item())
        else:
            act = 0
        obs, _, arrived, truncated, info = env.step(act)
        delay_h = float(info["delay_h"])
        if arrived or truncated:
            break

    st = env.ep_stats
    return {
        "arrived": bool(arrived),
        "t_start_h": int(st["t_start_h"]),
        "total_hours": float(env.elapsed_h),
        "delay_h": round(delay_h, 1),
        "total_dist_nm": round(float(st["total_dist_km"]) / 1.852, 1),
        "fuel_tons": round(float(st["fuel_tons"]), 2),
        "max_wind_kt": round(float(st["max_wind_ms"]) / KT_TO_MS, 1),
        "max_swh_m": round(float(st["max_swh_m"]), 2),
        "r34_intrusion_h": round(float(st["r34_intrusion_h"]), 1),
        "imo_violation_h": round(float(st["imo_violation_h"]), 1),
        "combined_exceed_h": round(float(st["combined_exceed_h"]), 1),
        "wait_total_h": round(float(env.wait_total_h), 1),
        "sheltered_wait_h": round(float(st["sheltered_wait_h"]), 1),
        "episodic_risk_loss": round(float(st["episodic_risk_loss"]), 2),
        "episode_reward": round(float(st["episode_reward"]), 2),
        "decision_ms": round(float(np.mean(st["dp_ms_list"])) if st["dp_ms_list"] else 0.0, 2),
        "macro_log": list(st["macro_log"]),
        "traj": list(st["traj"]),
        "anchor_ids": [a for a in st["anchor_ids"] if a >= 0],
    }
