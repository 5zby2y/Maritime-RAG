"""Serialize local inference and reuse an encoder while the model identity is stable."""

import logging
import threading
from typing import Any

import numpy as np

from ..infra.embedding_client import QueryEncoder, RemoteEmbeddingBackend

logger = logging.getLogger(__name__)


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
