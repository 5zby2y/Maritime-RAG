"""Orchestrate each search inside a single read-only database snapshot."""

from __future__ import annotations

import threading
from pathlib import Path
from time import perf_counter

from psycopg.rows import dict_row

from ..infra.db import DatabaseConfig
from .channels import fetch_neighbor_chunks, keyword_search, vector_search
from .encoding import EncoderCache
from .fusion import DEFAULT_RRF_K
from .neighbors import DEFAULT_NEIGHBOR_WINDOW, expand_neighbors, neighbor_pairs
from .query_rewrite import build_lexical_terms, format_lexical_terms
from .scope import auto_scope as resolve_scope
from .search_plan import CONTENT_TYPES, STRATEGIES, VECTOR_MODES, SearchPlan
from .search_results import RETRIEVAL_VERSION, ChannelResults, search_response
from .snapshot import open_snapshot, read_catalog, resolve_strategy

__all__ = [
    "CONTENT_TYPES",
    "RETRIEVAL_VERSION",
    "STRATEGIES",
    "VECTOR_MODES",
    "SearchEngine",
    "close_shared_engine",
    "get_shared_engine",
]


def _dense_search(
    cursor, run, vector: str, plan: SearchPlan, filters: dict, extversion: str
):
    mode = plan.mode
    if mode == "hnsw":
        cursor.execute(
            "SELECT set_config('hnsw.ef_search', %s, true)",
            (str(max(100, plan.pool)),),
        )
        version = tuple(int(x) for x in extversion.split(".")[:3])
        if version >= (0, 8, 0):
            cursor.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")
    dense_rows = vector_search(
        cursor, run, vector, plan.channel_k, mode=mode, **filters
    )
    if mode == "hnsw" and len(dense_rows) < plan.channel_k:
        dense_rows = vector_search(
            cursor, run, vector, plan.channel_k, mode="exact", **filters
        )
        mode = "exact_fallback"
    return dense_rows, mode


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
        self._encoders = EncoderCache(model_path, device)
        self._closed = False

    def _encode_query(self, run: dict, manifest: dict, query: str) -> str:
        return self._encoders.encode(run, manifest, query)

    def _search_channels(
        self, cursor, run, extension, plan: SearchPlan, filters: dict
    ) -> ChannelResults:
        strategy = resolve_strategy(cursor, plan.strategy)
        channels = ChannelResults(
            strategy, "lexical" if strategy == "lexical" else plan.mode
        )
        if plan.use_dense(strategy):
            vector = self._encode_query(run, run["manifest"], plan.query)
            channels.dense, channels.mode = _dense_search(
                cursor, run, vector, plan, filters, extension["extversion"]
            )
            if strategy != "hybrid" and plan.min_score is not None:
                channels.dense = [
                    row for row in channels.dense if row["score"] >= plan.min_score
                ]

        if plan.strategy != "dense":
            terms = build_lexical_terms(
                plan.query,
                scoped=bool(filters["document_id"] or filters["source_file"]),
                bilingual=plan.bilingual,
            )
            channels.lexical_query = format_lexical_terms(terms)
            if plan.use_lexical(strategy):
                channels.lexical = keyword_search(
                    cursor,
                    run,
                    channels.lexical_query,
                    plan.channel_k,
                    terms=terms,
                    **filters,
                )
        return channels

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
        plan = SearchPlan(
            query=query,
            top_k=top_k,
            content_type=content_type,
            document_id=document_id,
            source_file=source_file,
            min_score=min_score,
            mode=mode,
            strategy=strategy,
            candidate_k=candidate_k,
            dense_weight=dense_weight,
            lexical_weight=lexical_weight,
            rrf_k=rrf_k,
            auto_scope=auto_scope,
            bilingual=bilingual,
            neighbor_window=neighbor_window,
        )
        return self._search(plan)

    def _search(self, plan: SearchPlan) -> dict:
        started = perf_counter()
        filters = {
            "content_type": plan.content_type,
            "document_id": plan.document_id,
            "source_file": plan.source_file,
        }
        matched, reason = [], None
        with (
            self.config.connect() as connection,
            connection.cursor(row_factory=dict_row) as cursor,
        ):
            run, extension = open_snapshot(cursor)
            if plan.auto_scope and not plan.document_id and not plan.source_file:
                matched, version, reason = resolve_scope(
                    plan.query, read_catalog(cursor, run)
                )
                if version:
                    filters["document_id"] = version

            channels = self._search_channels(cursor, run, extension, plan, filters)
            results = channels.rank(plan)
            pairs = neighbor_pairs(results, plan.neighbor_window)
            if pairs:
                neighbors = fetch_neighbor_chunks(cursor, run, pairs)
                expand_neighbors(results, neighbors, plan.neighbor_window)

        return search_response(
            plan,
            run,
            channels,
            results,
            filters=filters,
            matched=matched,
            scope_reason=reason,
            started=started,
        )

    def close(self) -> None:
        self._closed = True
        self._encoders.close()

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
