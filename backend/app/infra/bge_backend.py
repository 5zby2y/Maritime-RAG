"""Local BGE-M3 inference, batching and GPU resource ownership."""

from __future__ import annotations

import logging
import os
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np

from .embedding_config import EmbeddingConfig
from .model_cache import CACHE_HUB

logger = logging.getLogger(__name__)
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")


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
