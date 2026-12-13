"""Model settings, local artifact resolution and corpus identity."""

from __future__ import annotations

import importlib.metadata
import logging
from dataclasses import dataclass
from pathlib import Path

from ...core.config import PROJECT_ROOT
from ..model_cache import local_model_path, missing_model_files
from ..storage import sha256_file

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
