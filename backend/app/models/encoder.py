"""Create and reuse query encoders pinned to the indexed model identity."""

from __future__ import annotations

import logging
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from .batch import published_run
from .config import (
    TokenCounter,
    config_from_manifest,
    verified_query_model,
)
from .embeddings import (
    BGEBackend,
    RemoteEmbeddingBackend,
    normalize_vectors,
    remote_embedding_settings,
)

logger = logging.getLogger(__name__)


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

        self.resolved = verified_query_model(self.manifest, self.config, model_path)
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


def _vector_literal(value: Any) -> str:
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (1024,) or not np.all(np.isfinite(vector)):
        raise ValueError("查询向量必须是有限数值的 1024 维向量")
    return "[" + ",".join(str(float(item)) for item in vector) + "]"


class EncoderCache:
    def __init__(self, model_path=None, device=None):
        self.model_path = model_path
        self.device = device
        self._encoder = None
        self._model_id = None
        self._encoding_config = None
        self._closed = False
        self._lock = threading.Lock()

    def encode(self, run: dict, manifest: dict, query: str) -> str:
        with self._lock:
            if self._closed:
                raise RuntimeError("检索器已经关闭")
            self._ensure_encoder(run, manifest)
            encoder = self._encoder
            is_remote = isinstance(
                getattr(encoder, "backend", None), RemoteEmbeddingBackend
            )
            if not is_remote:
                return _vector_literal(encoder.encode(query))
        return _vector_literal(encoder.encode(query))

    def _ensure_encoder(self, run: dict, manifest: dict) -> None:
        if (
            self._model_id == run["model_id"]
            and self._encoding_config == manifest["config"]
        ):
            return
        self._release_encoder()
        overrides = {}
        if self.model_path is not None:
            overrides["model_path"] = self.model_path
        if self.device is not None:
            overrides["device"] = self.device
        elif str(manifest["config"].get("device", "")).startswith("cuda"):
            try:
                import torch

                if (
                    not torch.cuda.is_available()
                    or torch.cuda.mem_get_info()[0] < 1800 * 1024 * 1024
                ):
                    logger.info("可用显存不足 1.8 GB，查询编码直接使用 CPU")
                    overrides["device"] = "cpu"
            except (ImportError, RuntimeError):
                overrides["device"] = "cpu"
        self._encoder = QueryEncoder(manifest=manifest, **overrides)
        self._model_id = run["model_id"]
        self._encoding_config = dict(manifest["config"])

    def _release_encoder(self) -> None:
        if self._encoder is not None:
            self._encoder.close()
        self._encoder = self._model_id = self._encoding_config = None

    def close(self) -> None:
        with self._lock:
            self._release_encoder()
            self._closed = True
