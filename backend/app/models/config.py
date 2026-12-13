"""Locate and verify local models and their matching tokenizer."""

from __future__ import annotations

import importlib.metadata
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..core.config import PROJECT_ROOT
from ..core.storage import sha256_file

CACHE_HOME = Path(
    os.environ.get(
        "MARITIME_MODEL_CACHE",
        r"D:\Maritime-RAG\huggingface"
        if os.name == "nt"
        else str(PROJECT_ROOT / "models" / "huggingface"),
    )
)
CACHE_HUB = CACHE_HOME / "hub"
BGE_MODEL_FILES = (
    "config.json",
    "pytorch_model.bin",
    "sentencepiece.bpe.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "colbert_linear.pt",
    "sparse_linear.pt",
)


def configure_model_cache() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(CACHE_HOME)
    os.environ["HF_HUB_CACHE"] = str(CACHE_HUB)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_HUB)
    if "TRANSFORMERS_CACHE" in os.environ:
        os.environ["TRANSFORMERS_CACHE"] = str(CACHE_HUB)


def missing_model_files(path: Path, *, bge_m3: bool = True) -> list[str]:
    required = BGE_MODEL_FILES if bge_m3 else ("config.json",)
    return [
        name
        for name in required
        if not (path / name).is_file() or (path / name).stat().st_size == 0
    ]


def local_model_path(model_name: str, *, cache_dir: Path | None = None) -> Path:
    direct = Path(model_name).expanduser()
    if direct.is_dir():
        return direct.resolve()
    parts = model_name.split("/")
    if (
        direct.is_absolute()
        or model_name.startswith((".", "~"))
        or len(parts) != 2
        or any(not p or p in (".", "..") or "\\" in p or ":" in p for p in parts)
    ):
        raise FileNotFoundError(f"本地模型目录不存在：{model_name}")
    model_cache = (cache_dir or CACHE_HUB) / ("models--" + "--".join(parts))
    ref = model_cache / "refs" / "main"
    if ref.is_file():
        commit = ref.read_text(encoding="utf-8").strip()
        if commit and all(char in "0123456789abcdefABCDEF" for char in commit):
            snapshot = model_cache / "snapshots" / commit
            if snapshot.is_dir():
                return snapshot.resolve()
    raise FileNotFoundError(
        f"未找到已下载的本地模型：{model_name}；请通过 --model 或 --tokenizer 指定完整模型目录"
    )


configure_model_cache()


EMBEDDING_VERSION = "2.1.0"


LOCAL_MODEL = PROJECT_ROOT / "models" / "bge-m3"
MODEL_NAME = str(LOCAL_MODEL) if LOCAL_MODEL.is_dir() else "BAAI/bge-m3"
logger = logging.getLogger(__name__)


@dataclass
class EmbeddingConfig:
    model_name: str = MODEL_NAME
    device: str = "cpu"
    batch_size: int = 4
    max_length: int = 1024
    dimension: int = 1024
    use_fp16: bool = False
    cache_enabled: bool = True
    cpu_threads: int | None = None
    work_window: int = 256

    def validate(self) -> None:
        if self.cpu_threads is not None and self.cpu_threads < 1:
            raise ValueError("cpu_threads 必须为正整数")
        if self.work_window < self.batch_size:
            raise ValueError("work_window 必须不小于 batch_size")
        if (
            self.batch_size < 1
            or not 8 <= self.max_length <= 8192
            or self.dimension < 1
        ):
            raise ValueError("batch_size / max_length / dimension 参数不合法")
        if (
            self.device != "cpu"
            and self.device != "cuda"
            and not (self.device.startswith("cuda:") and self.device[5:].isdigit())
        ):
            raise ValueError("device 必须是 cpu、cuda 或 cuda:设备编号")
        if self.device == "cpu" and self.use_fp16:
            raise ValueError("CPU 不支持本项目的 fp16 模式")
        if not self.model_name.strip():
            raise ValueError("模型名称或目录不能为空")


def config_from_manifest(values: dict) -> EmbeddingConfig:
    """Keep previously published vector batches readable."""
    values = dict(values)
    for retired in ("local_files_only", "revision", "hf_endpoint", "direct_download"):
        values.pop(retired, None)
    return EmbeddingConfig(**values)


def resolve_model(config: EmbeddingConfig) -> Path:
    """Locate and validate an existing model without network access."""
    config.validate()
    local = local_model_path(config.model_name)
    missing = missing_model_files(local)
    if missing:
        raise RuntimeError(
            f"本地 BGE-M3 模型不完整：{local}；缺少 " + ", ".join(missing)
        )
    logger.info("使用本地模型：%s", local)
    return local


def model_identity(path: Path, config: EmbeddingConfig) -> dict:
    """Content identity independent of location, timestamps and runtime device.

    Hash weights as well as tokenizer/configuration files. Copying or touching
    a model preserves identity; changing even same-size weights invalidates it.
    """
    files = []
    for item in sorted(
        path.rglob("*"), key=lambda item: item.relative_to(path).as_posix()
    ):
        if item.is_file() and item.suffix in {
            ".json",
            ".txt",
            ".model",
            ".safetensors",
            ".bin",
            ".pt",
        }:
            files.append(
                {
                    "name": item.relative_to(path).as_posix(),
                    "size": item.stat().st_size,
                    "sha256": sha256_file(item),
                }
            )
    if not files:
        raise ValueError("模型目录没有可校验的模型文件")
    return {
        "identity_version": 2,
        "files": files,
        "normalized": True,
        "dimension": config.dimension,
        "encoder": "BGE-M3:dense",
        "embedding_version": EMBEDDING_VERSION,
    }


def runtime_environment(path: Path, config: EmbeddingConfig) -> dict:
    packages = {}
    for name in ("FlagEmbedding", "transformers", "torch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not_installed"
    return {
        "path": str(path),
        "packages": packages,
        "device": config.device,
        "fp16": config.use_fp16,
    }


def verified_query_model(
    manifest: dict, config: EmbeddingConfig, model_path: str | Path | None
) -> Path:
    """Verify local weights against the exact identity recorded at ingest time."""
    saved = manifest.get("resolved_model")
    if model_path is not None:
        resolved = Path(model_path).expanduser().resolve()
        if not resolved.is_dir():
            raise ValueError("指定的本地模型目录不存在")
    else:
        resolved = (
            Path(saved) if saved and Path(saved).is_dir() else resolve_model(config)
        )
    expected = manifest["model_identity"]
    if expected.get("identity_version") != 2:
        raise ValueError("不支持旧版模型身份，请重新生成并导入向量")
    actual = model_identity(resolved, config)
    if actual != expected:
        raise ValueError("模型文件内容与入库批次不一致，请使用对应模型")
    return resolved


class TokenCounter:
    def __init__(self, tokenizer: Any = None, model_name: str = "BAAI/bge-m3"):
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.mode = "bge_tokenizer" if tokenizer is not None else "utf8_conservative"
        self._count_cached = lru_cache(maxsize=8192)(self._count_uncached)

    @classmethod
    def load(
        cls,
        model_name: str = "BAAI/bge-m3",
        *,
        require_exact: bool = False,
    ) -> TokenCounter:
        try:
            from transformers import AutoTokenizer

            resolved = str(local_model_path(model_name))
            tokenizer = AutoTokenizer.from_pretrained(
                resolved,
                local_files_only=True,
                trust_remote_code=False,
                cache_dir=str(CACHE_HUB),
            )
            return cls(tokenizer, model_name)
        except (ImportError, OSError) as exc:
            if require_exact:
                raise RuntimeError(
                    "BGE tokenizer 无法加载，请检查依赖并提供完整的本地模型目录。"
                ) from exc
            logger.warning(
                "没有可用的 BGE tokenizer，使用 UTF-8 字节数保守计数；切块会偏短。原因：%s",
                exc,
            )
            return cls(None, model_name)

    def _count_uncached(self, text: str) -> int:
        if self.tokenizer is None:
            return len(text.encode("utf-8")) + 2
        return len(
            self.tokenizer.encode(text, add_special_tokens=True, truncation=False)
        )

    def count(self, text: str) -> int:
        return self._count_cached(text)

    def prefix_length(self, text: str, budget: int) -> int:
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if self.count(text[:mid]) <= budget:
                low = mid
            else:
                high = mid - 1
        while low and self.count(text[:low]) > budget:
            low -= 1
        return low

    def split(self, text: str, budget: int) -> list[str]:
        if budget < 8:
            raise ValueError("切块内容预算过小，请增大 max_tokens 或减少标题上下文。")
        result = []
        remaining = text.strip()
        while remaining:
            if self.count(remaining) <= budget:
                result.append(remaining)
                break
            end = self.prefix_length(remaining, budget)
            if end == 0:
                raise ValueError("单个字符超过 token 预算。")
            floor = max(1, int(end * 0.65))
            candidates = [
                i + 1
                for i, c in enumerate(remaining[:end])
                if i + 1 >= floor and c in "\n。！？.!?;； "
            ]
            if candidates:
                end = candidates[-1]
            part = remaining[:end].strip()
            if part:
                result.append(part)
            remaining = remaining[end:].lstrip()
        return result

    def tail(self, text: str, budget: int) -> str:
        if budget <= 2:
            return ""
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if self.count(text[-mid:]) <= budget:
                low = mid
            else:
                high = mid - 1
        result = text[-low:].strip() if low else ""
        while result and self.count(result) > budget:
            result = result[1:]
        return result
