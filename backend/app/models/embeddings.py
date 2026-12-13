"""Vector normalization and local and remote embedding adapters."""

from __future__ import annotations

import logging
import os
import time
from itertools import batched
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import numpy as np
import requests

from ..core.config import read_settings
from .config import CACHE_HUB, EmbeddingConfig

logger = logging.getLogger(__name__)
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")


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


class BGEBackend:
    """One local BGE-M3 model on one device; corpus and query encoding match."""

    def __init__(self, model_path: Path, config: EmbeddingConfig):
        try:
            import torch
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:
            raise RuntimeError("缺少 FlagEmbedding/PyTorch 模型依赖") from exc
        if config.dimension != 1024:
            raise ValueError("BGE-M3 dense 向量维度必须为 1024")
        if config.device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA 不可用，请使用 --device cpu")
            index = int(config.device.split(":")[1]) if ":" in config.device else 0
            if index >= torch.cuda.device_count():
                raise ValueError(f"CUDA 设备不存在：{config.device}")
        self.config = config
        if config.device == "cpu" and config.cpu_threads is not None:
            torch.set_num_threads(config.cpu_threads)
        logger.info("推理线程数：%s", torch.get_num_threads())
        started = perf_counter()
        logger.info(
            "加载 BGE-M3 | device=%s | fp16=%s | batch=%s",
            config.device,
            config.use_fp16,
            config.batch_size,
        )
        self.model = BGEM3FlagModel(
            str(model_path),
            devices=config.device,
            use_fp16=config.use_fp16,
            normalize_embeddings=True,
            pooling_method="cls",
            trust_remote_code=False,
            cache_dir=str(CACHE_HUB),
            batch_size=config.batch_size,
            query_max_length=config.max_length,
            passage_max_length=config.max_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        # Keep the same FlagEmbedding model/pooling/normalization, but avoid
        # encode_single_device's discarded first-batch memory probe on every
        # call. Our outer loop already controls batch size and checkpoints.
        self.model.model.to(config.device)
        self.model.model.eval()
        logger.info("BGE-M3 已加载 | %.2f s", perf_counter() - started)

    def encode(self, texts: list[str]) -> np.ndarray:
        import torch

        if not texts:
            return np.empty((0, self.config.dimension), dtype=np.float32)
        result = []
        for batch in batched(texts, self.config.batch_size):
            result.append(self._encode_batch(list(batch), torch))
        return np.concatenate(result, axis=0)

    def _encode_batch(self, texts: list[str], torch) -> np.ndarray:
        inputs = self.model.tokenizer(
            texts, padding=True, truncation=False, return_tensors="pt"
        )
        if inputs["input_ids"].shape[1] > self.config.max_length:
            raise ValueError("文本超过 max_length，未截断文本")
        try:
            with torch.no_grad():
                outputs = self.model.model(
                    inputs.to(self.config.device),
                    return_dense=True,
                    return_sparse=False,
                    return_colbert_vecs=False,
                )
                return outputs["dense_vecs"].detach().float().cpu().numpy()
        except torch.cuda.OutOfMemoryError as exc:
            if not self.config.device.startswith("cuda"):
                raise
            if len(texts) == 1:
                raise RuntimeError(
                    "单条文本也超过显存容量，请改用 --device cpu；已完成批次可从缓存续算"
                ) from exc
        # Release the failed forward's traceback before retrying smaller halves.
        del inputs
        torch.cuda.empty_cache()
        middle = len(texts) // 2
        logger.warning(
            "显存不足，将批次 %s 拆成 %s + %s", len(texts), middle, len(texts) - middle
        )
        return np.concatenate(
            [
                self._encode_batch(texts[:middle], torch),
                self._encode_batch(texts[middle:], torch),
            ],
            axis=0,
        )

    def close(self) -> None:
        # Release only this owned model; injected backends remain caller-owned.
        import gc

        model, self.model = self.model, None
        del model
        gc.collect()
        if self.config.device.startswith("cuda"):
            import torch

            with torch.cuda.device(self.config.device):
                torch.cuda.empty_cache()


DEFAULT_EMBEDDING_API_URL = "https://api.siliconflow.cn/v1/embeddings"
DEFAULT_EMBEDDING_API_MODEL = "BAAI/bge-m3"
EMBEDDING_API_RETRY_STATUS = frozenset((429, 500, 502, 503, 504))


class RemoteEmbeddingBackend:
    """OpenAI 兼容云端向量后端（如硅基流动 BAAI/bge-m3），适配无 GPU / 低内存服务器。"""

    def __init__(self, api_url: str, api_key: str, model: str, dimension: int):
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.dimension = dimension

    def encode(self, texts: list[str]) -> np.ndarray:
        payload = {
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        delay = 1.0
        for attempt in range(3):
            try:
                resp = requests.post(
                    self.api_url, json=payload, headers=headers, timeout=(10, 30)
                )
            except requests.RequestException:
                if attempt == 2:
                    raise RuntimeError(
                        "云端 Embedding API 请求失败或超时，请检查网络"
                    ) from None
                time.sleep(delay)
                delay *= 2
                continue
            if resp.status_code == 200:
                try:
                    raw = resp.json()
                    items = sorted(raw["data"], key=lambda x: x.get("index", 0))
                    vectors = np.asarray(
                        [item["embedding"] for item in items], dtype=np.float32
                    )
                except (ValueError, KeyError, TypeError):
                    raise RuntimeError("云端 Embedding API 返回格式无效") from None
                if vectors.shape != (len(texts), self.dimension):
                    raise RuntimeError(
                        f"云端向量维度不匹配：期望 {(len(texts), self.dimension)}，实际 {vectors.shape}"
                    )
                return vectors
            if resp.status_code not in EMBEDDING_API_RETRY_STATUS or attempt == 2:
                raise RuntimeError(
                    f"云端 Embedding API HTTP {resp.status_code}；请检查密钥、余额与模型名"
                )
            time.sleep(delay)
            delay *= 2
        raise RuntimeError("云端 Embedding API 请求失败或超时")

    def close(self) -> None:
        return None


def remote_embedding_settings() -> tuple[str, str, str] | None:
    """若配置了 EMBEDDING_API_KEY，则返回 (api_url, api_key, model)，启用云端向量编码。"""
    settings = read_settings()
    api_key = (settings.get("EMBEDDING_API_KEY") or "").strip()
    if not api_key:
        return None
    api_url = (settings.get("EMBEDDING_API_URL") or DEFAULT_EMBEDDING_API_URL).strip()
    model = (settings.get("EMBEDDING_API_MODEL") or DEFAULT_EMBEDDING_API_MODEL).strip()
    return api_url, api_key, model
