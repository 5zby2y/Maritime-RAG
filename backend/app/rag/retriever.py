"""Plan, execute and report a search in one database snapshot."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from psycopg.rows import dict_row

from ..core.storage import resolve_source
from ..database.postgres import DatabaseConfig
from ..models.encoder import EncoderCache
from .channels import (
    fetch_neighbor_chunks,
    keyword_search,
    open_snapshot,
    read_catalog,
    resolve_strategy,
    vector_search,
)
from .fusion import (
    DEFAULT_NEIGHBOR_WINDOW,
    DEFAULT_RRF_K,
    MAX_NEIGHBOR_WINDOW,
    expand_neighbors,
    neighbor_pairs,
    rank_results,
)
from .query_rewrite import auto_scope as resolve_scope
from .query_rewrite import build_lexical_terms, format_lexical_terms

__all__ = [
    "CONTENT_TYPES",
    "RETRIEVAL_VERSION",
    "STRATEGIES",
    "VECTOR_MODES",
    "SearchEngine",
    "SearchPlan",
    "close_shared_engine",
    "get_shared_engine",
]


RETRIEVAL_VERSION = "hybrid-bm25-cjk-3"


CONTENT_TYPES = ("text", "table", "figure")
STRATEGIES = ("hybrid", "dense", "lexical")
VECTOR_MODES = ("exact", "hnsw")


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchPlan:
    query: str
    top_k: int
    content_type: str | None
    document_id: str | None
    source_file: str | None
    min_score: float | None
    mode: str
    strategy: str
    candidate_k: int | None
    dense_weight: float
    lexical_weight: float
    rrf_k: int
    auto_scope: bool
    bilingual: bool
    neighbor_window: int

    def __post_init__(self) -> None:
        if not self.query or not self.query.strip():
            raise ValueError("查询不能为空")
        if not 1 <= self.top_k <= 1000:
            raise ValueError("top_k 必须是 1 到 1000 的整数")
        if self.content_type is not None and self.content_type not in CONTENT_TYPES:
            raise ValueError("content_type 必须是 text、table 或 figure")
        if self.min_score is not None:
            if self.strategy == "lexical":
                raise ValueError("lexical 检索没有 dense 相似度，不能使用 min_score")
            if not -1 <= self.min_score <= 1:
                raise ValueError("min_score 必须在 -1 到 1 之间")
        if self.mode not in VECTOR_MODES:
            raise ValueError("mode 必须是 exact 或 hnsw")
        if self.strategy not in STRATEGIES:
            raise ValueError("strategy 必须是 hybrid、dense 或 lexical")
        if self.candidate_k is not None and not self.top_k <= self.candidate_k <= 1000:
            raise ValueError("candidate_k 必须是不小于 top_k、且不超过 1000 的整数")
        if self.dense_weight < 0 or self.lexical_weight < 0:
            raise ValueError("检索权重必须是非负数")
        if (
            self.strategy == "hybrid"
            and self.dense_weight == 0
            and self.lexical_weight == 0
        ):
            raise ValueError("hybrid 至少一个检索权重必须大于 0")
        if not 1 <= self.rrf_k <= 10000:
            raise ValueError("rrf_k 必须是 1 到 10000 的整数")
        if not 0 <= self.neighbor_window <= MAX_NEIGHBOR_WINDOW:
            raise ValueError(
                f"neighbor_window 必须是 0 到 {MAX_NEIGHBOR_WINDOW} 的整数"
            )

    @property
    def pool(self) -> int:
        return self.candidate_k or min(1000, max(20, self.top_k * 4))

    @property
    def channel_k(self) -> int:
        # Hybrid fallback keeps the original candidate pool.
        return self.pool if self.strategy == "hybrid" else self.top_k

    def use_dense(self, strategy: str) -> bool:
        return strategy in {"dense", "dense_fallback_no_lexical_index"} or (
            strategy == "hybrid" and self.dense_weight > 0
        )

    def use_lexical(self, strategy: str) -> bool:
        return strategy == "lexical" or (
            strategy == "hybrid" and self.lexical_weight > 0
        )


def _decorate_results(results: list[dict]) -> None:
    for row in results:
        row.setdefault("canonical_title", row["title"])
        metadata = row.get("chunk_metadata") or {}
        if metadata.get("source_url"):
            row["source_url"] = metadata["source_url"]
            row["pages"] = []  # Internal synthetic page 1 is not a real PDF page.
        for key in ("source_pdf", "source_json", "markdown_path"):
            resolved = resolve_source(row.get(key))
            row[key] = str(resolved) if resolved else None
        row["image_files"] = [
            str(resolved)
            for path in row.get("image_files", [])
            if (resolved := resolve_source(path)) is not None
        ]


@dataclass(slots=True)
class ChannelResults:
    strategy: str
    mode: str
    dense: list[dict] = field(default_factory=list)
    lexical: list[dict] = field(default_factory=list)
    lexical_query: str | None = None

    def rank(self, plan: SearchPlan) -> list[dict]:
        return rank_results(
            self.dense,
            self.lexical,
            strategy=self.strategy,
            top_k=plan.top_k,
            pool=plan.pool,
            min_score=plan.min_score,
            rrf_k=plan.rrf_k,
            dense_weight=plan.dense_weight,
            lexical_weight=plan.lexical_weight,
        )


def search_response(
    plan: SearchPlan,
    run: dict,
    channels: ChannelResults,
    results: list[dict],
    *,
    filters: dict,
    matched: list[dict],
    scope_reason: str | None,
    started: float,
) -> dict:
    _decorate_results(results)
    counts = {"dense": len(channels.dense), "lexical": len(channels.lexical)}
    return {
        "retrieval_version": RETRIEVAL_VERSION,
        "query": plan.query,
        "run_id": run["run_id"],
        "model_id": run["model_id"],
        "strategy": channels.strategy,
        "mode": channels.mode,
        "top_k": plan.top_k,
        "candidate_k": plan.channel_k,
        "neighbor_window": plan.neighbor_window,
        "min_score": plan.min_score,
        "filters": filters,
        "scope_reason": scope_reason,
        "matched_documents": [
            {key: doc[key] for key in ("document_id", "source_file", "canonical_title")}
            for doc in matched
        ],
        "bilingual": plan.bilingual,
        "lexical_query": channels.lexical_query,
        "channel_counts": counts,
        "active_channels": [name for name, count in counts.items() if count],
        "fusion": {
            "method": "rrf",
            "rrf_k": plan.rrf_k,
            "dense_weight": plan.dense_weight,
            "lexical_weight": plan.lexical_weight,
        }
        if channels.strategy == "hybrid"
        else None,
        "elapsed_seconds": round(perf_counter() - started, 3),
        "results": results,
    }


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
