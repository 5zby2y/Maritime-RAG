"""Combine ranked lists and retain per-channel scores and ranks."""

DEFAULT_RRF_K = 60


def rrf_fuse(
    dense: list[dict],
    lexical: list[dict],
    *,
    top_k: int,
    rrf_k: int = DEFAULT_RRF_K,
    dense_weight: float = 1.0,
    lexical_weight: float = 1.0,
) -> list[dict]:
    """Fuse ranked dense and lexical lists with Reciprocal Rank Fusion (RRF)."""
    candidates: dict[str, dict] = {}

    def add(rows: list[dict], channel: str, weight: float) -> None:
        if weight <= 0:
            return
        for rank, original in enumerate(rows, 1):
            cid = original["chunk_id"]
            if cid not in candidates:
                candidates[cid] = {"row": dict(original), "rrf_raw": 0.0}
            entry = candidates[cid]
            entry["rrf_raw"] += weight / (rrf_k + rank)
            if channel == "dense":
                entry["dense_rank"] = rank
                entry["dense_score"] = original.get("score")
            else:
                entry["lexical_rank"] = rank
                entry["lexical_score"] = original.get("lexical_score")

    add(dense, "dense", dense_weight)
    add(lexical, "lexical", lexical_weight)
    active_weight = (dense_weight if dense else 0.0) + (
        lexical_weight if lexical else 0.0
    )
    denominator = active_weight / (rrf_k + 1)
    ordered = sorted(
        candidates.values(),
        key=lambda item: (
            -item["rrf_raw"],
            item.get("dense_rank", 10**9),
            item.get("lexical_rank", 10**9),
            item["row"]["chunk_id"],
        ),
    )
    results = []
    for rank, item in enumerate(ordered[:top_k], 1):
        row = item["row"]
        row.update(
            rank=rank,
            dense_rank=item.get("dense_rank"),
            lexical_rank=item.get("lexical_rank"),
            dense_score=item.get("dense_score"),
            lexical_score=item.get("lexical_score"),
            fusion_score=(item["rrf_raw"] / denominator if denominator else 0.0),
            retrieval_method="hybrid",
        )
        row["score"] = row["fusion_score"]
        results.append(row)
    return results


def _mark_single_channel(rows: list[dict], channel: str) -> list[dict]:
    results = []
    for rank, original in enumerate(rows, 1):
        row = dict(original)
        if channel == "dense":
            row.update(
                rank=rank,
                dense_rank=rank,
                dense_score=row["score"],
                lexical_rank=None,
                lexical_score=None,
                fusion_score=None,
                retrieval_method="dense",
            )
        else:
            row.update(
                rank=rank,
                dense_rank=None,
                dense_score=None,
                lexical_rank=rank,
                fusion_score=None,
                retrieval_method="lexical",
                score=row["lexical_score"],
            )
        results.append(row)
    return results


def rank_results(
    dense: list[dict],
    lexical: list[dict],
    *,
    strategy: str,
    top_k: int,
    pool: int,
    min_score: float | None,
    rrf_k: int,
    dense_weight: float,
    lexical_weight: float,
) -> list[dict]:
    if strategy == "lexical":
        return _mark_single_channel(lexical[:top_k], "lexical")
    if strategy != "hybrid":
        return _mark_single_channel(dense[:top_k], "dense")

    rows = rrf_fuse(
        dense,
        lexical,
        top_k=pool,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        lexical_weight=lexical_weight,
    )
    if min_score is not None:
        rows = [
            row
            for row in rows
            if row["dense_score"] is not None and row["dense_score"] >= min_score
        ]
    return rows[:top_k]
