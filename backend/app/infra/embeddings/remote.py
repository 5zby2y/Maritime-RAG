"""OpenAI-compatible embedding requests and retry policy."""

from __future__ import annotations

import time

import numpy as np
import requests

from ...core.config import read_settings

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
