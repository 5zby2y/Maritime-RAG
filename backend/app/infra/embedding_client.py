"""Encode queries against a fixed corpus manifest using a local or remote model."""

from __future__ import annotations

import logging
from copy import deepcopy
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .bge_backend import BGEBackend
from .embedding_config import (
    EMBEDDING_VERSION,
    MODEL_NAME,
    EmbeddingConfig,
    config_from_manifest,
    model_identity,
    resolve_model,
    runtime_environment,
)
from .embedding_store import published_run, read_chunks
from .remote_embedding import RemoteEmbeddingBackend, remote_embedding_settings
from .token_counter import TokenCounter

__all__ = [
    "EMBEDDING_VERSION",
    "MODEL_NAME",
    "BGEBackend",
    "EmbeddingBackend",
    "EmbeddingConfig",
    "QueryEncoder",
    "RemoteEmbeddingBackend",
    "config_from_manifest",
    "model_identity",
    "normalize_vectors",
    "read_chunks",
    "resolve_model",
    "runtime_environment",
]

logger = logging.getLogger(__name__)


class EmbeddingBackend(Protocol):
    def encode(self, texts: list[str]) -> Any: ...


def normalize_vectors(vectors, rows: int, dimension: int) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float32)
    if values.shape != (rows, dimension):
        raise ValueError(f"模型向量维度异常：{values.shape}，预期 {(rows, dimension)}")
    if not np.all(np.isfinite(values)):
        raise ValueError("模型产生 NaN/Inf 向量")
    # Accumulate in float64 to avoid overflow when checking faulty output.
    norms = np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("模型产生零向量")
    return np.ascontiguousarray(values / norms, dtype=np.float32)


class QueryEncoder:
    """Reusable query encoder pinned to one corpus generation.

    若配置了 EMBEDDING_API_KEY，则直连云端 OpenAI 兼容 BGE-M3 接口（零本地模型内存占用）；
    否则按入库 manifest 校验并加载本机 BGE-M3 模型。
    """

    def __init__(
        self,
        output_dir: str | Path | None = None,
        *,
        manifest: dict | None = None,
        model_path: str | Path | None = None,
        device: str | None = None,
    ):
        if manifest is None:
            if output_dir is None:
                raise ValueError("需要 embedding 输出目录或已固定的 manifest")
            _, manifest = published_run(output_dir)
        elif output_dir is not None:
            raise ValueError("output_dir 与 manifest 不能同时指定")
        # A database reader can supply its transaction-pinned manifest without
        # consulting current.json, which may refer to a different generation.
        self.manifest = deepcopy(manifest)
        # Published batches may contain settings from the former downloader.
        self.config = config_from_manifest(self.manifest["config"])
        if device is not None:
            self.config.device = device
            if device == "cpu":
                self.config.use_fp16 = False
        self.config.validate()

        remote = remote_embedding_settings() if model_path is None else None
        if remote is not None:
            api_url, api_key, api_model = remote
            self.resolved = None
            self.counter = None
            self.backend = RemoteEmbeddingBackend(
                api_url, api_key, api_model, self.config.dimension
            )
            self.closed = False
            logger.info("查询编码已启用云端 Embedding API: %s (%s)", api_url, api_model)
            return

        saved = self.manifest.get("resolved_model")
        if model_path is not None:
            self.resolved = Path(model_path).expanduser().resolve()
            if not self.resolved.is_dir():
                raise ValueError("指定的本地模型目录不存在")
        else:
            self.resolved = (
                Path(saved)
                if saved and Path(saved).is_dir()
                else resolve_model(self.config)
            )
        expected = self.manifest["model_identity"]
        if expected.get("identity_version") != 2:
            raise ValueError("不支持旧版模型身份，请重新生成并导入向量")
        actual = model_identity(self.resolved, self.config)
        if actual != expected:
            raise ValueError("模型文件内容与入库批次不一致，请使用对应模型")
        self.counter = TokenCounter.load(str(self.resolved), require_exact=True)
        self.backend = None
        self.closed = False

    def encode(self, texts: str | list[str]) -> np.ndarray:
        if self.closed:
            raise RuntimeError("查询编码器已经关闭")
        single = isinstance(texts, str)
        values = [texts] if single else list(texts)
        if not values:
            return np.empty((0, self.config.dimension), dtype=np.float32)
        for text in values:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("查询为空或不是字符串")
            if (
                self.counter is not None
                and self.counter.count(text) > self.config.max_length
            ):
                raise ValueError("查询超过 max_length，未截断文本")
        if self.backend is None:
            self.backend = BGEBackend(self.resolved, self.config)
        vectors = normalize_vectors(
            self.backend.encode(values), len(values), self.config.dimension
        )
        return vectors[0] if single else vectors

    def close(self) -> None:
        if self.backend is not None:
            self.backend.close()
            self.backend = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
