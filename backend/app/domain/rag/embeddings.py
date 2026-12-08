"""LangChain sync & true-async Embeddings contracts for Maritime-RAG."""

from __future__ import annotations

import asyncio
import inspect
import logging
from pathlib import Path
from typing import Self

import httpx
import numpy as np
from langchain_core.embeddings import Embeddings

from ...infra.embedding_client import (
    DEFAULT_EMBEDDING_API_MODEL,
    DEFAULT_EMBEDDING_API_URL,
    EMBEDDING_API_RETRY_STATUS,
    BGEBackend,
    EmbeddingBackend,
    EmbeddingConfig,
    MaritimeEmbeddings,
    QueryEncoder,
    RemoteEmbeddingBackend,
    _batches,
    _remote_embedding_settings,
    normalize_vectors,
)

logger = logging.getLogger(__name__)


class AsyncMaritimeEmbeddings(Embeddings):
    """True-async LangChain `Embeddings` implementation for Maritime-RAG.

    - Remote OpenAI-compatible mode uses `httpx.AsyncClient` so `asyncio.CancelledError`
      interrupts in-flight HTTP requests immediately.
    - Local BGE-M3 or dependency-injected sync backend mode offloads encoding to
      `asyncio.to_thread` (or awaits `backend.aencode(...)` when available).
    """

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        *,
        backend: EmbeddingBackend | None = None,
        api_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        async_client: httpx.AsyncClient | None = None,
        model_path: str | Path | None = None,
        prefer_remote: bool = True,
        timeout: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        self.config = config or EmbeddingConfig()
        self.config.validate()
        self._backend = backend
        self._model_path = model_path
        self._prefer_remote = prefer_remote
        self._timeout = timeout
        self._max_retries = max(1, int(max_retries))
        self._async_client = async_client
        self._owns_async_client = False
        self._closed = False

        self._api_url = api_url
        self._api_key = api_key
        self._api_model = model

        if (
            self._backend is None
            and self._api_key is None
            and self._async_client is None
            and self._prefer_remote
            and self._model_path is None
        ):
            remote = _remote_embedding_settings()
            if remote is not None:
                self._api_url, self._api_key, self._api_model = remote

        self._sync_adapter = MaritimeEmbeddings(
            config=self.config,
            backend=backend,
            model_path=model_path,
            prefer_remote=prefer_remote,
        )

    @property
    def is_remote_mode(self) -> bool:
        return self._backend is None and (
            self._async_client is not None or bool(self._api_key)
        )

    def _validate_texts(self, texts: list[str]) -> list[str]:
        if self._closed:
            raise RuntimeError("AsyncMaritimeEmbeddings 客户端已经关闭")
        values = list(texts)
        for text in values:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("待编码文本为空或不是字符串")
        return values

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout, connect=min(10.0, self._timeout))
            )
            self._owns_async_client = True
        return self._async_client

    async def _aencode_remote_batch(self, batch: list[str]) -> np.ndarray:
        client = self._get_async_client()
        url = self._api_url or DEFAULT_EMBEDDING_API_URL
        model = self._api_model or DEFAULT_EMBEDDING_API_MODEL
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {
            "model": model,
            "input": batch,
            "encoding_format": "float",
        }
        delay = 0.5
        for attempt in range(self._max_retries):
            try:
                resp = await client.post(url, json=payload, headers=headers)
            except asyncio.CancelledError:
                raise
            except httpx.HTTPError as exc:
                if attempt == self._max_retries - 1:
                    raise RuntimeError(
                        "云端异步 Embedding API 请求失败或超时，请检查网络"
                    ) from exc
                await asyncio.sleep(delay)
                delay *= 2
                continue

            if resp.status_code == 200:
                try:
                    raw = resp.json()
                    items = sorted(raw["data"], key=lambda x: x.get("index", 0))
                    vectors = np.asarray(
                        [item["embedding"] for item in items], dtype=np.float32
                    )
                except (ValueError, KeyError, TypeError) as exc:
                    raise RuntimeError("云端异步 Embedding API 返回格式无效") from exc
                return normalize_vectors(vectors, len(batch), self.config.dimension)

            if (
                resp.status_code not in EMBEDDING_API_RETRY_STATUS
                or attempt == self._max_retries - 1
            ):
                raise RuntimeError(
                    f"云端异步 Embedding API HTTP {resp.status_code}；请检查密钥、余额与模型名"
                )
            await asyncio.sleep(delay)
            delay *= 2

        raise RuntimeError("云端异步 Embedding API 请求失败或超时")

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Asynchronously embed documents in batches into L2-normalized dense vectors."""
        values = self._validate_texts(texts)
        if not values:
            return []

        results: list[list[float]] = []
        if self.is_remote_mode:
            for batch in _batches(values, self.config.batch_size):
                normalized = await self._aencode_remote_batch(batch)
                results.extend(row.tolist() for row in normalized)
            return results

        backend = self._backend or self._sync_adapter._ensure_backend()
        aencode = getattr(backend, "aencode", None)
        for batch in _batches(values, self.config.batch_size):
            if callable(aencode):
                raw = aencode(batch)
                raw = await raw if inspect.isawaitable(raw) else raw
            else:
                raw = await asyncio.to_thread(backend.encode, batch)
            normalized = normalize_vectors(raw, len(batch), self.config.dimension)
            results.extend(row.tolist() for row in normalized)
        return results

    async def aembed_query(self, text: str) -> list[float]:
        """Asynchronously embed a single query string into an L2-normalized dense vector."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("查询为空或不是字符串")
        return (await self.aembed_documents([text]))[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Synchronously embed documents."""
        values = self._validate_texts(texts)
        if not values:
            return []
        if self._backend is None and self._api_key:
            remote_backend = RemoteEmbeddingBackend(
                self._api_url or DEFAULT_EMBEDDING_API_URL,
                self._api_key,
                self._api_model or DEFAULT_EMBEDDING_API_MODEL,
                self.config.dimension,
            )
            vectors: list[list[float]] = []
            for batch in _batches(values, self.config.batch_size):
                normalized = normalize_vectors(
                    remote_backend.encode(batch), len(batch), self.config.dimension
                )
                vectors.extend(row.tolist() for row in normalized)
            return vectors
        return self._sync_adapter.embed_documents(values)

    def embed_query(self, text: str) -> list[float]:
        """Synchronously embed a single query string."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("查询为空或不是字符串")
        return self.embed_documents([text])[0]

    async def aclose(self) -> None:
        if self._async_client is not None and self._owns_async_client:
            await self._async_client.aclose()
            self._async_client = None
            self._owns_async_client = False
        self._sync_adapter.close()
        self._closed = True

    def close(self) -> None:
        self._sync_adapter.close()
        self._closed = True

    async def __aenter__(self) -> Self:
        if self._closed:
            raise RuntimeError("AsyncMaritimeEmbeddings 客户端已经关闭")
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()


__all__ = [
    "AsyncMaritimeEmbeddings",
    "BGEBackend",
    "EmbeddingBackend",
    "EmbeddingConfig",
    "MaritimeEmbeddings",
    "QueryEncoder",
    "RemoteEmbeddingBackend",
    "normalize_vectors",
]
