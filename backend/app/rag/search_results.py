"""Rank channel hits and assemble the public search response."""

from dataclasses import dataclass, field
from time import perf_counter

from ..infra.storage import resolve_source
from .fusion import rank_results
from .search_plan import SearchPlan

RETRIEVAL_VERSION = "hybrid-bm25-cjk-3"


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
