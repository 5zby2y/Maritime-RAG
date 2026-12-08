"""LangChain BaseRetriever & Document adapters for Maritime-RAG hybrid retrieval."""

from __future__ import annotations

import asyncio
import copy
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from pydantic import ConfigDict

from .neighbors import DEFAULT_NEIGHBOR_WINDOW

_CONFIGURABLE_FIELDS = frozenset(
    {
        "strategy",
        "top_k",
        "rerank",
        "rerank_candidates",
        "llm_client",
        "source_file",
        "logical_doc_id",
        "version_id",
        "include_superseded",
        "content_type",
        "min_score",
        "mode",
        "auto_scope",
        "bilingual",
        "neighbor_window",
    }
)


def hit_to_document(hit: dict[str, Any]) -> Document:
    """Losslessly convert a Maritime-RAG retrieval hit dict into a LangChain Document.

    Preserves all maritime metadata fields (chunk_id, source_file, version_id,
    pages, section_path, score, matched_channels, evidence_kind, title, author,
    block_refs, image_files, etc.) without dropping or mutating caller data.
    """
    if not isinstance(hit, dict):
        raise TypeError("retrieval hit 必须为 dict")
    page_content = str(hit.get("text") or "")
    metadata = {
        key: copy.deepcopy(value)
        for key, value in hit.items()
        if key != "text"
    }
    raw_id = hit.get("chunk_id")
    doc_id = str(raw_id) if raw_id is not None and str(raw_id) else None
    return Document(id=doc_id, page_content=page_content, metadata=metadata)


def document_to_hit(doc: Document) -> dict[str, Any]:
    """Losslessly convert a LangChain Document back into a Maritime-RAG hit dict."""
    if not isinstance(doc, Document):
        raise TypeError("输入必须为 langchain_core.documents.Document")
    hit: dict[str, Any] = copy.deepcopy(dict(doc.metadata or {}))
    hit["text"] = doc.page_content
    if doc.id is not None and "chunk_id" not in hit:
        hit["chunk_id"] = doc.id
    return hit


class MaritimeHybridRetriever(BaseRetriever):
    """LangChain BaseRetriever wrapping Maritime-RAG's SearchEngine (BM25 + BGE-M3).

    Supports synchronous `invoke`, asynchronous `ainvoke` (via `asyncio.to_thread`),
    optional LLM reranking, superseded-version filtering, and per-call overrides via
    `RunnableConfig(configurable={...})`.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    engine: Any = None
    strategy: str = "hybrid"
    top_k: int = 5
    rerank: bool = False
    rerank_candidates: int = 15
    llm_client: Any = None
    source_file: str | None = None
    logical_doc_id: str | None = None
    version_id: str | None = None
    include_superseded: bool = False
    content_type: str | None = None
    min_score: float | None = None
    mode: str = "exact"
    auto_scope: bool = True
    bilingual: bool = True
    neighbor_window: int = DEFAULT_NEIGHBOR_WINDOW

    @staticmethod
    def _extract_configurable_overrides(
        config: RunnableConfig | None, kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        configurable = (config or {}).get("configurable") or {}
        merged: dict[str, Any] = {}
        if isinstance(configurable, dict):
            for key in _CONFIGURABLE_FIELDS:
                if key in configurable:
                    merged[key] = configurable[key]
        merged.update(kwargs)
        return merged

    def invoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        merged = self._extract_configurable_overrides(config, kwargs)
        return super().invoke(input, config=config, **merged)

    async def ainvoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        merged = self._extract_configurable_overrides(config, kwargs)
        return await super().ainvoke(input, config=config, **merged)

    def _resolve_engine(self) -> Any:
        if self.engine is not None:
            return self.engine
        from .retriever import get_shared_engine

        return get_shared_engine()

    def _search_documents(self, query: str, **overrides: Any) -> list[Document]:
        strategy = overrides.get("strategy", self.strategy)
        top_k = overrides.get("top_k", self.top_k)
        rerank = overrides.get("rerank", self.rerank)
        rerank_candidates = overrides.get("rerank_candidates", self.rerank_candidates)
        llm_client = overrides.get("llm_client", self.llm_client)
        source_file = overrides.get("source_file", self.source_file)
        logical_doc_id = overrides.get("logical_doc_id", self.logical_doc_id)
        version_id = overrides.get("version_id", self.version_id)
        include_superseded = overrides.get(
            "include_superseded", self.include_superseded
        )
        content_type = overrides.get("content_type", self.content_type)
        min_score = overrides.get("min_score", self.min_score)
        mode = overrides.get("mode", self.mode)
        auto_scope = overrides.get("auto_scope", self.auto_scope)
        bilingual = overrides.get("bilingual", self.bilingual)
        neighbor_window = overrides.get("neighbor_window", self.neighbor_window)

        document_id = version_id or logical_doc_id
        search_kwargs: dict[str, Any] = {
            "top_k": top_k,
            "strategy": strategy,
            "source_file": source_file,
            "document_id": document_id,
            "content_type": content_type,
            "min_score": min_score,
            "mode": mode,
            "auto_scope": auto_scope,
            "bilingual": bilingual,
            "neighbor_window": neighbor_window,
        }

        engine = self._resolve_engine()
        if rerank:
            from .comparison import retrieve_evidence

            client = llm_client
            if client is None:
                from ..infra.llm_client import DeepSeekClient, DeepSeekConfig

                client = DeepSeekClient(DeepSeekConfig.load())
            payload = retrieve_evidence(
                engine,
                query,
                client,
                rerank=True,
                rerank_candidates=rerank_candidates,
                **search_kwargs,
            )
        else:
            payload = engine.search(query, **search_kwargs)

        rows = list(payload.get("results") or [])
        if not include_superseded and version_id is None:
            rows = [
                row
                for row in rows
                if row.get("publication_status") != "superseded"
            ]
        return [hit_to_document(row) for row in rows]

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> list[Document]:
        return self._search_documents(query, **kwargs)

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> list[Document]:
        return await asyncio.to_thread(self._search_documents, query, **kwargs)


__all__ = [
    "MaritimeHybridRetriever",
    "document_to_hit",
    "hit_to_document",
]
