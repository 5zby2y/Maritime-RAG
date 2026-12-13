"""Vector encoder contract and normalization shared by indexing and retrieval."""

from typing import Any, Protocol

import numpy as np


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
