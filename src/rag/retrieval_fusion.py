"""Pure ranking helpers for retrieval; no database/model dependencies."""
from __future__ import annotations

import re

DEFAULT_RRF_K = 60


_QUESTION_STOPWORDS = frozenset({
    'a', 'an', 'and', 'are', 'between', 'compare', 'comparison', 'difference',
    'does', 'for', 'how', 'in', 'is', 'of', 'or', 'the', 'to', 'use', 'used',
    'uses', 'versus', 'vs', 'what', 'which', 'with',
})
_IDENTIFIER_RE = re.compile(r'[A-Za-z][A-Za-z0-9_.:/-]*|\d{4,}|\d+(?:[./:-][A-Za-z0-9]+)+')


def prepare_lexical_query(query: str) -> str:
    """Build a forgiving websearch query for mixed Chinese/domain identifiers.

    PostgreSQL ``websearch_to_tsquery`` ANDs plain whitespace-separated words.
    For questions such as ``GeoTrackNet使用了什么模型`` that can suppress the
    useful exact identifier. When Latin/number identifiers are present we OR
    those high-signal terms and let the dense channel handle surrounding prose.
    Pure Chinese questions keep the original text and rely mainly on Dense.
    """
    terms = []
    seen = set()
    for match in _IDENTIFIER_RE.finditer(query):
        term = match.group(0).strip('._:/-')
        if not term or term.lower() in _QUESTION_STOPWORDS:
            continue
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            terms.append(term)
    if not terms:
        return query.strip()
    return ' OR '.join(terms[:16])


def rrf_fuse(dense: list[dict], lexical: list[dict], *, top_k: int,
             rrf_k: int = DEFAULT_RRF_K, dense_weight: float = 1.0,
             lexical_weight: float = 1.0) -> list[dict]:
    """Fuse ranked lists with Reciprocal Rank Fusion (RRF).

    Raw dense and lexical scores have different scales, so they are never added
    directly. RRF only uses rank positions, while keeping both raw scores for
    observability and evaluation.
    """
    candidates: dict[str, dict] = {}

    def add(rows: list[dict], channel: str, weight: float) -> None:
        if weight <= 0:
            return
        for rank, original in enumerate(rows, 1):
            cid = original['chunk_id']
            if cid not in candidates:
                candidates[cid] = {'row': dict(original), 'rrf_raw': 0.0}
            entry = candidates[cid]
            entry['rrf_raw'] += weight / (rrf_k + rank)
            if channel == 'dense':
                entry['dense_rank'] = rank
                entry['dense_score'] = original.get('score')
            else:
                entry['lexical_rank'] = rank
                entry['lexical_score'] = original.get('lexical_score')

    add(dense, 'dense', dense_weight)
    add(lexical, 'lexical', lexical_weight)
    active_weight = (dense_weight if dense else 0.0) + (lexical_weight if lexical else 0.0)
    denominator = active_weight / (rrf_k + 1)
    ordered = sorted(
        candidates.values(),
        key=lambda item: (
            -item['rrf_raw'],
            item.get('dense_rank', 10**9),
            item.get('lexical_rank', 10**9),
            item['row']['chunk_id'],
        ),
    )
    results = []
    for rank, item in enumerate(ordered[:top_k], 1):
        row = item['row']
        row.update(
            rank=rank,
            dense_rank=item.get('dense_rank'),
            lexical_rank=item.get('lexical_rank'),
            dense_score=item.get('dense_score'),
            lexical_score=item.get('lexical_score'),
            fusion_score=(item['rrf_raw'] / denominator if denominator else 0.0),
            retrieval_method='hybrid',
        )
        row['score'] = row['fusion_score']  # Backward-compatible evidence field.
        results.append(row)
    return results
