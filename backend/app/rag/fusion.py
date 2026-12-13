"""Rank search hits and expand adjacent chunks without duplicate text."""

from __future__ import annotations

DEFAULT_NEIGHBOR_WINDOW = 1
MAX_NEIGHBOR_WINDOW = 3
MAX_EXPANDED_CHARS = 4500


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


def dedupe_join(left: str, right: str) -> str:
    """Join adjacent chunk texts while removing exact chunk-boundary overlap."""
    left_s = left.rstrip()
    right_s = right.lstrip()
    if not left_s:
        return right_s
    if not right_s:
        return left_s
    min_overlap = 12
    max_overlap = min(len(left_s), len(right_s), 1000)
    if max_overlap >= min_overlap:
        anchor = right_s[:min_overlap]
        tail_start = len(left_s) - max_overlap
        pos = left_s.find(anchor, tail_start)
        while pos != -1:
            overlap_len = len(left_s) - pos
            if right_s.startswith(left_s[pos:]):
                return left_s + right_s[overlap_len:]
            pos = left_s.find(anchor, pos + 1)
    return left_s + "\n\n" + right_s


def _selected_chunks(results: list[dict]) -> set[tuple[str, int]]:
    return {
        (row["version_id"], int(row["chunk_index"]))
        for row in results
        if row.get("version_id") and row.get("chunk_index") is not None
    }


def neighbor_pairs(results: list[dict], window: int) -> list[tuple[str, int]]:
    if window <= 0 or not results:
        return []
    selected = _selected_chunks(results)
    pairs: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for row in results:
        vid = row.get("version_id")
        idx = row.get("chunk_index")
        if not vid or idx is None:
            continue
        base = int(idx)
        for delta in range(-window, window + 1):
            if delta == 0:
                continue
            target = base + delta
            if target < 0:
                continue
            key = (vid, target)
            if key not in selected and key not in seen:
                seen.add(key)
                pairs.append(key)
    return pairs


def expand_neighbors(
    results: list[dict],
    neighbors: dict[tuple[str, int], dict],
    window: int,
    *,
    max_chars: int = MAX_EXPANDED_CHARS,
) -> None:
    """Expand retrieved chunks with same-section adjacent text chunks (Small-to-Big)."""
    if window <= 0 or not results or not neighbors:
        return
    selected = _selected_chunks(results)
    claimed: set[tuple[str, int]] = set()

    for row in results:
        vid = row.get("version_id")
        idx = row.get("chunk_index")
        if not vid or idx is None:
            continue
        base = int(idx)
        section_path = list(row.get("section_path") or [])
        if row.get("content_type") != "text" and not section_path:
            continue

        left_chunks: list[dict] = []
        right_chunks: list[dict] = []
        current_text = row.get("text") or ""

        def can_merge(
            key: tuple[str, int], target_section: list = section_path
        ) -> dict | None:
            if key in selected or key in claimed:
                return None
            cand = neighbors.get(key)
            if (
                cand is None
                or cand.get("content_type") != "text"
                or list(cand.get("section_path") or []) != target_section
            ):
                return None
            return cand

        for step in range(1, window + 1):
            key = (vid, base - step)
            cand = can_merge(key)
            if cand is None:
                break
            proposed = dedupe_join(cand.get("text") or "", current_text)
            if len(proposed) > max_chars:
                break
            current_text = proposed
            left_chunks.append(cand)
            claimed.add(key)

        for step in range(1, window + 1):
            key = (vid, base + step)
            cand = can_merge(key)
            if cand is None:
                break
            proposed = dedupe_join(current_text, cand.get("text") or "")
            if len(proposed) > max_chars:
                break
            current_text = proposed
            right_chunks.append(cand)
            claimed.add(key)

        if not left_chunks and not right_chunks:
            continue

        merged = [*reversed(left_chunks), row, *right_chunks]
        row["text"] = current_text
        pages = sorted(
            {
                int(p)
                for item in merged
                for p in (item.get("pages") or [])
                if p is not None
            }
        )
        if pages:
            row["pages"] = pages
            row["page_start"] = pages[0]
            row["page_end"] = pages[-1]
        row["block_refs"] = [
            ref for item in merged for ref in (item.get("block_refs") or [])
        ]
        row["image_paths"] = list(
            dict.fromkeys(
                path for item in merged for path in (item.get("image_paths") or [])
            )
        )
        row["image_files"] = list(
            dict.fromkeys(
                path for item in merged for path in (item.get("image_files") or [])
            )
        )
        row["formula_group"] = bool(row.get("formula_group")) or any(
            bool(item.get("formula_group")) for item in merged
        )
        row["expanded_chunk_ids"] = [item["chunk_id"] for item in merged]
        row["neighbor_count"] = len(merged) - 1
