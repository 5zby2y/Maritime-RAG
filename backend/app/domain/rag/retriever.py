"""Hybrid (BM25 + BGE-M3 dense) search engine with shared lazy singleton."""

from __future__ import annotations

import asyncio
import copy
import logging
import re
import threading
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from psycopg import sql
from psycopg.rows import dict_row
from pydantic import ConfigDict

from ...infra.db import DatabaseConfig
from ...infra.document_repo import catalog_fingerprint
from ...infra.embedding_client import QueryEncoder
from ...infra.storage import resolve_source
from .channels import (
    DEFAULT_RRF_K,
    _mark_single_channel,
    fetch_neighbor_chunks,
    keyword_search,
    rrf_fuse,
    vector_search,
)
from .neighbors import (
    DEFAULT_NEIGHBOR_WINDOW,
    MAX_NEIGHBOR_WINDOW,
    expand_neighbors,
    neighbor_pairs,
)
from .query_rewrite import (
    build_lexical_terms,
    has_multiple_document_references,
    is_comparison_question,
    match_query_documents,
    prepare_lexical_query,
)

RETRIEVAL_VERSION = "hybrid-bm25-cjk-3"
CONTENT_TYPES = ("text", "table", "figure")
STRATEGIES = ("hybrid", "dense", "lexical")
VECTOR_MODES = ("exact", "hnsw")

logger = logging.getLogger(__name__)


def _validate_query(
    query: str,
    top_k: int,
    content_type: str | None,
    min_score: float | None,
    mode: str,
    strategy: str,
    candidate_k: int | None,
    dense_weight: float,
    lexical_weight: float,
    rrf_k: int,
    neighbor_window: int,
) -> None:
    if not query or not query.strip():
        raise ValueError("查询不能为空")
    if not 1 <= top_k <= 1000:
        raise ValueError("top_k 必须是 1 到 1000 的整数")
    if content_type is not None and content_type not in CONTENT_TYPES:
        raise ValueError("content_type 必须是 text、table 或 figure")
    if min_score is not None:
        if strategy == "lexical":
            raise ValueError("lexical 检索没有 dense 相似度，不能使用 min_score")
        if not -1 <= min_score <= 1:
            raise ValueError("min_score 必须在 -1 到 1 之间")
    if mode not in VECTOR_MODES:
        raise ValueError("mode 必须是 exact 或 hnsw")
    if strategy not in STRATEGIES:
        raise ValueError("strategy 必须是 hybrid、dense 或 lexical")
    if candidate_k is not None and not top_k <= candidate_k <= 1000:
        raise ValueError("candidate_k 必须是不小于 top_k、且不超过 1000 的整数")
    if dense_weight < 0 or lexical_weight < 0:
        raise ValueError("检索权重必须是非负数")
    if strategy == "hybrid" and dense_weight == 0 and lexical_weight == 0:
        raise ValueError("hybrid 至少一个检索权重必须大于 0")
    if not 1 <= rrf_k <= 10000:
        raise ValueError("rrf_k 必须是 1 到 10000 的整数")
    if not 0 <= neighbor_window <= MAX_NEIGHBOR_WINDOW:
        raise ValueError(f"neighbor_window 必须是 0 到 {MAX_NEIGHBOR_WINDOW} 的整数")


def _vector_literal(value: Any) -> str:
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (1024,) or not np.all(np.isfinite(vector)):
        raise ValueError("查询向量必须是有限数值的 1024 维向量")
    return "[" + ",".join(str(float(item)) for item in vector) + "]"


def _validate_run(run: dict) -> dict:
    manifest = run.get("manifest")
    if not isinstance(manifest, dict) or not manifest.get("config"):
        raise ValueError("当前批次缺少有效 manifest 或查询编码配置，请重新生成并导入向量")
    if run["dimension"] != 1024 or manifest.get("cache_namespace") != run["model_id"]:
        raise ValueError("当前批次与数据库模型身份不一致")
    return manifest


def _decorate_results(results: list[dict]) -> None:
    for row in results:
        metadata = row.get("chunk_metadata") or {}
        if metadata.get("source_url"):
            row["source_url"] = metadata["source_url"]
            row["pages"] = []  # Internal synthetic page 1 is not a real PDF page.
        for field in ("source_pdf", "source_json", "markdown_path"):
            resolved = resolve_source(row.get(field))
            row[field] = str(resolved) if resolved else None
        row["image_files"] = [
            str(resolved)
            for path in row.get("image_files", [])
            if (resolved := resolve_source(path)) is not None
        ]


class SearchEngine:
    """Reuse one local query encoder and pin every query to one DB snapshot."""

    def __init__(
        self,
        config: DatabaseConfig | None = None,
        *,
        model_path: str | Path | None = None,
        device: str | None = None,
    ):
        self.config = config or DatabaseConfig.load()
        self.model_path = model_path
        self.device = device
        self._encoder = None
        self._model_id = None
        self._encoding_config = None
        self._closed = False
        self._lock = threading.Lock()
        self._catalog_key: tuple[Any, tuple] | None = None
        self._catalog: list[dict] = []

    def _documents(self, cursor, run: dict) -> list[dict]:
        fingerprint = catalog_fingerprint(cursor)
        cache_key = (run["run_id"], fingerprint) if fingerprint is not None else None
        with self._lock:
            if cache_key is None or self._catalog_key != cache_key:
                cursor.execute(
                    """SELECT v.version_id AS document_id, v.version_id,
                        d.document_id::text AS logical_document_id,
                        v.source_file, v.title_snapshot AS title,
                        d.canonical_title, v.version_label, v.publication_status,
                        COALESCE((SELECT array_agg(a.alias ORDER BY a.alias)
                          FROM maritime_rag_v2_lite.document_aliases a
                          WHERE a.document_id=d.document_id
                          AND a.review_status='approved'), ARRAY[]::text[]) AS aliases
                    FROM maritime_rag_v2_lite.document_versions v
                    JOIN maritime_rag_v2_lite.documents d ON d.document_id=v.document_id
                    WHERE EXISTS (
                        SELECT 1 FROM maritime_rag_v2_lite.chunks c
                        JOIN maritime_rag_v2_lite.chunk_embeddings e USING(chunk_id)
                        WHERE c.version_id=v.version_id AND e.run_id=%s)
                    ORDER BY v.version_id""",
                    (run["run_id"],),
                )
                catalog = cursor.fetchall()
                if cache_key is not None:
                    self._catalog = catalog
                    self._catalog_key = cache_key
                return catalog
            return self._catalog

    def _encode_query(self, run: dict, manifest: dict, query: str) -> str:
        with self._lock:
            self._ensure_encoder(run, manifest)
            return _vector_literal(self._encoder.encode(query))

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

    @staticmethod
    def _matches_version_label(label: str, query: str) -> bool:
        escaped = re.escape(label.strip())
        if not escaped:
            return False
        # Avoid ASCII alphanumeric/dot prefix overlap (e.g. "202" matching "2020", "2.0" matching "2.0.1").
        return bool(
            re.search(rf"(?<![A-Za-z0-9.]){escaped}(?![A-Za-z0-9.])", query, re.IGNORECASE)
        )

    @staticmethod
    def _auto_scope(
        query: str, catalog: list[dict]
    ) -> tuple[list[dict], str | None, str | None]:
        matched = match_query_documents(query, catalog)
        if (
            not matched
            or is_comparison_question(query)
            or has_multiple_document_references(query)
        ):
            return matched, None, None
        logical_ids = {doc["logical_document_id"] for doc in matched}
        if len(logical_ids) != 1:
            return matched, None, None
        versions = [d for d in catalog if d["logical_document_id"] in logical_ids]
        labels = [
            d
            for d in matched
            if d.get("version_label")
            and SearchEngine._matches_version_label(str(d["version_label"]), query)
        ]
        if len(labels) == 1:
            return matched, labels[0]["version_id"], "explicit_version"
        if len(versions) == 1:
            return matched, versions[0]["version_id"], "explicit_document_name"
        current = [d for d in versions if d["publication_status"] == "current"]
        if len(current) == 1:
            return matched, current[0]["version_id"], "verified_current_version"
        return matched, next(iter(logical_ids)), "all_versions_status_uncertain"

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        content_type: str | None = None,
        document_id: str | None = None,
        source_file: str | None = None,
        min_score: float | None = None,
        mode: str = "exact",
        strategy: str = "hybrid",
        candidate_k: int | None = None,
        dense_weight: float = 1.0,
        lexical_weight: float = 1.0,
        rrf_k: int = DEFAULT_RRF_K,
        auto_scope: bool = True,
        bilingual: bool = True,
        neighbor_window: int = DEFAULT_NEIGHBOR_WINDOW,
    ) -> dict:
        if self._closed:
            raise RuntimeError("检索器已经关闭")
        _validate_query(
            query,
            top_k,
            content_type,
            min_score,
            mode,
            strategy,
            candidate_k,
            dense_weight,
            lexical_weight,
            rrf_k,
            neighbor_window,
        )
        started = perf_counter()
        pool = candidate_k or min(1000, max(20, top_k * 4))
        options = {
            "content_type": content_type,
            "document_id": document_id,
            "source_file": source_file,
        }
        actual_strategy = strategy
        actual_mode = mode
        dense_rows: list[dict] = []
        lexical_rows: list[dict] = []
        matched_documents: list[dict] = []
        scope_reason = None

        with (
            self.config.connect() as connection,
            connection.cursor(row_factory=dict_row) as cursor,
        ):
            cursor.execute(
                "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
            )
            cursor.execute(
                "SELECT n.nspname AS name, e.extversion FROM pg_extension e "
                "JOIN pg_namespace n ON n.oid=e.extnamespace WHERE e.extname='vector'"
            )
            extension = cursor.fetchone()
            if extension is None:
                raise RuntimeError(
                    "数据库缺少 pgvector，请先运行 python -m backend.app.cli database --init"
                )
            cursor.execute(
                sql.SQL(
                    "SET LOCAL search_path TO maritime_rag_v2_lite, {}, pg_catalog"
                ).format(sql.Identifier(extension["name"]))
            )
            cursor.execute("""SELECT r.run_id, r.model_id, r.expected_rows, r.manifest,
                r.chunks_sha256, r.vectors_sha256, m.model_identity,
                m.dimension, m.normalized, m.metric, m.embedding_version
                FROM maritime_rag_v2_lite.embedding_runs r
                JOIN maritime_rag_v2_lite.embedding_models m ON m.model_id=r.model_id
                WHERE r.is_current AND r.status='ready' AND r.completed_at IS NOT NULL""")
            run = cursor.fetchone()
            if run is None:
                raise RuntimeError(
                    "没有可检索的当前 ready 批次，请先运行 python -m backend.app.cli import"
                )
            manifest = _validate_run(run)
            catalog = self._documents(cursor, run)

            if auto_scope and not document_id and not source_file:
                matched_documents, scoped_id, scope_reason = self._auto_scope(
                    query, catalog
                )
                if scoped_id:
                    options["document_id"] = scoped_id

            scoped_filter = bool(options["document_id"] or options["source_file"])
            lexical_terms = (
                build_lexical_terms(query, scoped=scoped_filter, bilingual=bilingual)
                if strategy in ("hybrid", "lexical")
                else []
            )
            lexical_query = (
                prepare_lexical_query(query, scoped=scoped_filter, bilingual=bilingual)
                if strategy in ("hybrid", "lexical")
                else None
            )
            cursor.execute("""SELECT 1 FROM information_schema.columns
                WHERE table_schema='maritime_rag_v2_lite' AND table_name='chunks'
                  AND column_name='search_tsv' """)
            lexical_ready = cursor.fetchone() is not None

            if strategy in ("hybrid", "lexical") and not lexical_ready:
                if strategy == "lexical":
                    raise RuntimeError(
                        "数据库尚未建立词法索引；请先运行 python -m backend.app.cli database --init"
                    )
                actual_strategy = "dense_fallback_no_lexical_index"

            use_dense = (
                strategy == "dense"
                or actual_strategy.startswith("dense_fallback")
                or (strategy == "hybrid" and dense_weight > 0)
            )
            use_lexical = lexical_ready and (
                strategy == "lexical"
                or (strategy == "hybrid" and lexical_weight > 0)
            )
            channel_k = pool if strategy == "hybrid" else top_k

            if use_dense:
                vector = self._encode_query(run, manifest, query)
                if mode == "hnsw":
                    cursor.execute(
                        "SELECT set_config('hnsw.ef_search', %s, true)",
                        (str(max(100, pool)),),
                    )
                    version = tuple(
                        int(x) for x in extension["extversion"].split(".")[:3]
                    )
                    if version >= (0, 8, 0):
                        cursor.execute(
                            "SET LOCAL hnsw.iterative_scan = 'strict_order'"
                        )
                dense_rows = vector_search(
                    cursor, run, vector, channel_k, mode=mode, **options
                )
                if mode == "hnsw" and len(dense_rows) < channel_k:
                    dense_rows = vector_search(
                        cursor, run, vector, channel_k, mode="exact", **options
                    )
                    actual_mode = "exact_fallback"

            if use_lexical:
                lexical_rows = keyword_search(
                    cursor,
                    run,
                    lexical_query or "",
                    channel_k,
                    terms=lexical_terms,
                    **options,
                )

            if strategy == "hybrid" and actual_strategy == "hybrid":
                results = rrf_fuse(
                    dense_rows,
                    lexical_rows,
                    top_k=pool,
                    rrf_k=rrf_k,
                    dense_weight=dense_weight,
                    lexical_weight=lexical_weight,
                )
                if min_score is not None:
                    results = [
                        row
                        for row in results
                        if row.get("dense_score") is not None
                        and row["dense_score"] >= min_score
                    ]
                results = results[:top_k]
            elif strategy == "lexical":
                results = _mark_single_channel(lexical_rows[:top_k], "lexical")
            else:
                if min_score is not None:
                    dense_rows = [
                        row for row in dense_rows if row["score"] >= min_score
                    ]
                results = _mark_single_channel(dense_rows[:top_k], "dense")

            if neighbor_window > 0 and results:
                pairs = neighbor_pairs(results, neighbor_window)
                if pairs:
                    neighbors = fetch_neighbor_chunks(cursor, run, pairs)
                    expand_neighbors(results, neighbors, neighbor_window)

        _decorate_results(results)
        names = {doc["document_id"]: doc["canonical_title"] for doc in catalog}
        for row in results:
            row["canonical_title"] = names.get(row["document_id"], row["title"])
        return {
            "retrieval_version": RETRIEVAL_VERSION,
            "query": query,
            "run_id": run["run_id"],
            "model_id": run["model_id"],
            "strategy": actual_strategy,
            "mode": "lexical" if strategy == "lexical" else actual_mode,
            "top_k": top_k,
            "candidate_k": channel_k,
            "neighbor_window": neighbor_window,
            "min_score": min_score,
            "filters": options,
            "scope_reason": scope_reason,
            "matched_documents": [
                {
                    key: doc[key]
                    for key in ("document_id", "source_file", "canonical_title")
                }
                for doc in matched_documents
            ],
            "bilingual": bilingual,
            "lexical_query": lexical_query,
            "channel_counts": {"dense": len(dense_rows), "lexical": len(lexical_rows)},
            "active_channels": [
                name
                for name, rows in (("dense", dense_rows), ("lexical", lexical_rows))
                if rows
            ],
            "fusion": (
                {
                    "method": "rrf",
                    "rrf_k": rrf_k,
                    "dense_weight": dense_weight,
                    "lexical_weight": lexical_weight,
                }
                if strategy == "hybrid" and actual_strategy == "hybrid"
                else None
            ),
            "elapsed_seconds": round(perf_counter() - started, 3),
            "results": results,
        }

    def _release_encoder(self) -> None:
        if self._encoder is not None:
            self._encoder.close()
        self._encoder = self._model_id = self._encoding_config = None

    def close(self) -> None:
        with self._lock:
            self._release_encoder()
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("检索器已经关闭")
        return self

    def __exit__(self, *_):
        self.close()


_shared_lock = threading.Lock()
_shared_engine: SearchEngine | None = None


def get_shared_engine() -> SearchEngine:
    """Return a lazy process-wide SearchEngine so BGE-M3 stays warm across queries."""
    global _shared_engine
    with _shared_lock:
        if _shared_engine is None or _shared_engine._closed:
            _shared_engine = SearchEngine()
        return _shared_engine


def close_shared_engine() -> None:
    """Release the shared SearchEngine and BGE-M3 memory on shutdown."""
    global _shared_engine
    with _shared_lock:
        if _shared_engine is not None:
            _shared_engine.close()
            _shared_engine = None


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
                from ...infra.llm_client import DeepSeekClient, DeepSeekConfig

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
    "CONTENT_TYPES",
    "RETRIEVAL_VERSION",
    "STRATEGIES",
    "VECTOR_MODES",
    "MaritimeHybridRetriever",
    "SearchEngine",
    "close_shared_engine",
    "document_to_hit",
    "get_shared_engine",
    "hit_to_document",
]
