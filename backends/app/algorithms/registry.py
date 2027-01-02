"""统一科研模型注册、版本指纹记录与线程安全延迟加载中心。

职责边界：
- 仅管理外部只读模型/先验/配置资产的元信息登记、存在性校验、SHA-256 指纹与按需延迟加载；
- 不在应用启动时 eager 加载大型 `.joblib`/`.pkl`/`.pt` 权重，首次调用对应算法时再加载并缓存；
- 当本机未挂载某个可选模型资产时，仅在调用该资产时抛出清晰可读的路径提示，不影响主系统运行。
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..config.settings import Settings

AssetLoader = Callable[[Path], Any]


def _default_json_loader(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_sha256_prefix(path: Path, length: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:length]


@dataclass(frozen=True)
class ModelAssetSpec:
    """单个科研算法或外部模型资产的声明式规格。"""

    model_id: str
    stage: str
    display_name: str
    version: str
    asset_format: str
    path: Path | None = None
    loader: AssetLoader | None = None
    env_var: str = ""
    description: str = ""


class ResearchModelRegistry:
    """线程安全的科研模型注册表（支持版本登记、SHA-256 指纹与延迟加载缓存）。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._specs: dict[str, ModelAssetSpec] = {}
        self._loaded: dict[str, Any] = {}
        self._loaded_at: dict[str, str] = {}
        self._sha256_cache: dict[str, tuple[int, int, str]] = {}

    def register(self, spec: ModelAssetSpec, *, replace: bool = False) -> None:
        with self._lock:
            if spec.model_id in self._specs and not replace:
                raise ValueError(f"模型资产重名：{spec.model_id}")
            self._specs[spec.model_id] = spec
            self._loaded.pop(spec.model_id, None)
            self._loaded_at.pop(spec.model_id, None)
            self._sha256_cache.pop(spec.model_id, None)

    def has(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._specs

    def get_spec(self, model_id: str) -> ModelAssetSpec:
        with self._lock:
            spec = self._specs.get(model_id)
            if spec is None:
                raise KeyError(f"未注册的科研模型资产：{model_id}")
            return spec

    def is_available(self, model_id: str) -> bool:
        spec = self.get_spec(model_id)
        if spec.path is None:
            return True
        return spec.path.exists()

    def load(self, model_id: str) -> Any:
        """线程安全延迟加载指定模型资产并缓存；纯算法条目直接返回 None。"""
        with self._lock:
            if model_id in self._loaded:
                return self._loaded[model_id]
            spec = self.get_spec(model_id)

        if spec.path is None:
            return None
        if not spec.path.exists():
            hint = f"（可通过环境变量 {spec.env_var} 指定目录）" if spec.env_var else ""
            raise FileNotFoundError(
                f"科研模型资产 '{spec.model_id}' ({spec.display_name}) 未找到：{spec.path}{hint}"
            )
        if spec.loader is None:
            raise ValueError(f"科研模型资产 '{spec.model_id}' 未配置加载器（format={spec.asset_format}）")

        obj = spec.loader(spec.path)
        now_utc = datetime.now(UTC).replace(tzinfo=None).isoformat(sep=" ", timespec="seconds")
        with self._lock:
            self._loaded[model_id] = obj
            self._loaded_at[model_id] = now_utc
            return obj

    def unload(self, model_id: str) -> bool:
        with self._lock:
            existed = model_id in self._loaded
            self._loaded.pop(model_id, None)
            self._loaded_at.pop(model_id, None)
            return existed

    def describe(self, model_id: str, *, include_hash: bool = False) -> dict[str, Any]:
        """返回单个模型资产的版本、路径、可用性、加载状态与可选 SHA-256 指纹。"""
        with self._lock:
            spec = self.get_spec(model_id)
            loaded = model_id in self._loaded
            loaded_at = self._loaded_at.get(model_id)

        if spec.path is None:
            return {
                "model_id": spec.model_id,
                "stage": spec.stage,
                "display_name": spec.display_name,
                "version": spec.version,
                "asset_format": spec.asset_format,
                "available": True,
                "loaded": True,
                "loaded_at_utc": loaded_at,
                "path": None,
                "env_var": spec.env_var or None,
                "size_bytes": None,
                "mtime_utc": None,
                "sha256_prefix": None,
                "description": spec.description,
            }

        exists = spec.path.exists()
        size_bytes: int | None = None
        mtime_utc: str | None = None
        sha_prefix: str | None = None
        if exists and spec.path.is_file():
            st = spec.path.stat()
            size_bytes = int(st.st_size)
            mtime_utc = datetime.fromtimestamp(st.st_mtime, UTC).replace(tzinfo=None).isoformat(
                sep=" ", timespec="seconds"
            )
            if include_hash:
                with self._lock:
                    cached_sig = self._sha256_cache.get(model_id)
                if cached_sig and cached_sig[0] == size_bytes and cached_sig[1] == st.st_mtime_ns:
                    sha_prefix = cached_sig[2]
                else:
                    sha_prefix = _file_sha256_prefix(spec.path)
                    with self._lock:
                        self._sha256_cache[model_id] = (size_bytes, st.st_mtime_ns, sha_prefix)

        return {
            "model_id": spec.model_id,
            "stage": spec.stage,
            "display_name": spec.display_name,
            "version": spec.version,
            "asset_format": spec.asset_format,
            "available": exists,
            "loaded": loaded,
            "loaded_at_utc": loaded_at,
            "path": str(spec.path),
            "env_var": spec.env_var or None,
            "size_bytes": size_bytes,
            "mtime_utc": mtime_utc,
            "sha256_prefix": sha_prefix,
            "description": spec.description,
        }

    def list_models(self, *, stage: str | None = None, include_hash: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            ids = sorted(self._specs.keys())
        items = [self.describe(mid, include_hash=include_hash) for mid in ids]
        if stage:
            stage_clean = stage.strip().lower()
            items = [item for item in items if str(item["stage"]).lower() == stage_clean]
        return items


def build_default_model_registry(settings: Settings) -> ResearchModelRegistry:
    """根据全局 Settings 环境变量构造默认科研模型注册表（不触发任何磁盘模型读取）。"""
    reg = ResearchModelRegistry()

    # Phase 1: 纯算法引擎（无外部二进制权重依赖）
    reg.register(
        ModelAssetSpec(
            model_id="ais_jump_cleaner",
            stage="phase1",
            display_name="通用 AIS 跳点与短跳点簇清洗引擎 (DP + 短回返 + 局部假折返)",
            version="universal_ais_jump_cleaner_v1",
            asset_format="algorithm",
            path=None,
            description="严格复用 universal_ais_jump_cleaner.py 全部运动学/几何阈值与动态规划路径保留逻辑，非破坏性清洗",
        )
    )

    # Phase 4: 物理耐波稳性与 ITTC/Fujiwara/SNNM 阻力评估
    beh_dir = settings.research_behavior_config_dir
    era5_extra_dir = settings.research_era5_wave_extra_dir
    reg.register(
        ModelAssetSpec(
            model_id="seakeeping_physics",
            stage="phase4",
            display_name="IMO MSC.1/Circ.1228 稳性 + 方向性风浪失速 + ITTC/Fujiwara/SNNM 物理内核",
            version="seakeeping_ittc_imo_v1",
            asset_format="algorithm",
            path=None,
            description="严格复用 next/env/physics.py 与 resistance_costs.py 全部公式与域外告警",
        )
    )
    reg.register(
        ModelAssetSpec(
            model_id="resistance_model_config",
            stage="phase4",
            display_name="ITTC 7.5-04-01-01.1 / Fujiwara / SNNM 阻力模型参数配置",
            version="ittc_2024_rev08",
            asset_format="json",
            path=beh_dir / "resistance_model.json",
            loader=_default_json_loader,
            env_var="RESEARCH_BEHAVIOR_CONFIG_DIR",
            description="静水摩阻、Fujiwara 风阻与 SNNM 波浪增阻分船型参数假设与情景表",
        )
    )
    reg.register(
        ModelAssetSpec(
            model_id="era5_doksuri_wave_mwd_mwp",
            stage="phase4",
            display_name="ERA5 杜苏芮时段平均波向/波周期扩展场 (mwd/mwp)",
            version="era5_mwd_mwp_202307",
            asset_format="netcdf",
            path=era5_extra_dir / "era5_doksuri_2023_wave_mwd_mwp.nc",
            env_var="RESEARCH_ERA5_WAVE_EXTRA_DIR",
            description="2023-07-19~07-31 UTC 真实 ERA5 mwd/mwp，用于 IMO C1/C2 稳性与 SNNM 波阻",
        )
    )

    # Phase 5: 论文 3 CVaR 分层强化学习避台模型与预报缓存
    hrl_ckpt = settings.research_hrl_checkpoint_dir
    hrl_cache = settings.research_hrl_cache_dir
    reg.register(
        ModelAssetSpec(
            model_id="hrl_cvar_a20",
            stage="phase5",
            display_name="CVaR-HRL 旗舰避台策略网络 (alpha=0.20 平衡模式)",
            version="ours_a20_s42",
            asset_format="pytorch",
            path=hrl_ckpt / "ours_a20_s42_best.pt",
            env_var="RESEARCH_HRL_CHECKPOINT_DIR",
            description="Multi-Lead 2D-CNN + Dueling Quantile Head 分层避台旗舰权重",
        )
    )
    reg.register(
        ModelAssetSpec(
            model_id="hrl_cvar_a10",
            stage="phase5",
            display_name="CVaR-HRL 保守避台策略网络 (alpha=0.10 强避险模式)",
            version="exp5_cvar_a10",
            asset_format="pytorch",
            path=hrl_ckpt / "exp5_cvar_a10_best.pt",
            env_var="RESEARCH_HRL_CHECKPOINT_DIR",
            description="CVaR 下尾 10% 强风险厌恶分层避台策略权重",
        )
    )
    reg.register(
        ModelAssetSpec(
            model_id="hrl_cvar_a100",
            stage="phase5",
            display_name="CVaR-HRL 风险中性策略网络 (alpha=1.00 期望最优模式)",
            version="exp5_cvar_a100",
            asset_format="pytorch",
            path=hrl_ckpt / "exp5_cvar_a100_best.pt",
            env_var="RESEARCH_HRL_CHECKPOINT_DIR",
            description="期望回报最优（无下尾截断）分层避台策略权重",
        )
    )
    reg.register(
        ModelAssetSpec(
            model_id="hrl_static_geo",
            stage="phase5",
            display_name="远海避台静态地理与 ETOPO180 水深掩码缓存",
            version="next_static_geo_v1",
            asset_format="npz",
            path=hrl_cache / "static_geo.npz",
            env_var="RESEARCH_HRL_CACHE_DIR",
            description="远海避台规划水深 UKC、岸线安全距离与避风锚地缓存",
        )
    )
    reg.register(
        ModelAssetSpec(
            model_id="hrl_routes_library",
            stage="phase5",
            display_name="远海避台 360 条典型 AIS 参考航线库",
            version="next_routes_library_v1",
            asset_format="npz",
            path=hrl_cache / "routes_library.npz",
            env_var="RESEARCH_HRL_CACHE_DIR",
            description="覆盖近岸/过渡/远海三类海域的 360 条预置 OD 航线与元数据",
        )
    )

    return reg
