"""Pure ranking helpers for retrieval; no database/model dependencies."""

from __future__ import annotations

import re

DEFAULT_RRF_K = 60
RETRIEVAL_VERSION = "hybrid-precision-2"


_QUESTION_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "between",
        "compare",
        "comparison",
        "difference",
        "does",
        "for",
        "how",
        "in",
        "is",
        "of",
        "or",
        "the",
        "to",
        "use",
        "used",
        "uses",
        "versus",
        "vs",
        "what",
        "which",
        "with",
    }
)
_IDENTIFIER_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.:/-]*|\d{4,}|\d+(?:[./:-][A-Za-z0-9]+)+")
_CLAUSE_RE = re.compile(
    r"\b(?:rule|regulation|article|chapter|section)\s+\d+(?:[./]\d+)*(?:\([a-z0-9]+\))*", re.I
)
_REFERENCE_RE = re.compile(r"\b(?:[A-Z]+(?:\.\d+)?[/-])?Circ\.\s*\d+|\b[A-Z]\.\d+\(\d+\)", re.I)
_BROAD_TERMS = frozenset(
    {
        "imo",
        "rule",
        "rules",
        "regulation",
        "regulations",
        "article",
        "chapter",
        "section",
        "colregs",
        "solas",
    }
)

# Query-side translations of concepts, never answers, thresholds or document IDs.
# Alternatives stay inside one concept group; different concepts are ANDed.
_BILINGUAL_TERMS = (
    (r"取代|替代|废止", ("supersedes", "replaces", "replaced", "superseded")),
    (r"航次计划|航行计划", ("voyage planning", "passage planning", "voyage plan", "passage plan")),
    (r"瞭望|了望", ("look-out", "lookout")),
    (r"安全航速", ("safe speed",)),
    (r"碰撞危险|碰撞风险", ("risk of collision", "collision risk")),
    (r"避碰行动", ("action to avoid collision",)),
    (r"能见度不良", ("restricted visibility",)),
    (r"船位", ("position",)),
    (r"监测|监控", ("monitoring", "monitor")),
    (r"评估|评价", ("appraisal", "assessment", "evaluate")),
    (r"进出港|引航水域", ("pilotage", "berth to berth")),
)


def normalize_document_name(value: str) -> str:
    """Compare titles/filenames across punctuation, case and PDF extensions."""
    return re.sub(r"[\W_]+", "", re.sub(r"\.pdf$", "", value, flags=re.I).casefold())


def match_query_documents(query: str, documents: list[dict]) -> list[dict]:
    """Match only document names and aliases explicitly present in the query."""
    normalized = normalize_document_name(query)
    matched = []
    for document in documents:
        names = [
            document.get("source_file", ""),
            document.get("title", ""),
            *document.get("aliases", []),
        ]
        if any(
            len(name := normalize_document_name(alias)) >= 5
            and re.search(re.escape(name) + (r"(?!\d)" if name[-1].isdigit() else ""), normalized)
            for alias in names
            if alias
        ):
            matched.append(document)
    return matched


def has_multiple_document_references(query: str) -> bool:
    return len({normalize_document_name(ref) for ref in _REFERENCE_RE.findall(query)}) > 1


def prepare_lexical_query(query: str, *, scoped: bool = False, bilingual: bool = True) -> str:
    """Keep numbered clauses as phrases and avoid ORing generic acronyms.

    A document reference is used as a body query only when no scope is known.
    A bounded bilingual glossary translates explicit concepts, without a model
    request. An empty scoped query tells callers to use semantic retrieval only.
    """
    clauses = _CLAUSE_RE.findall(query)
    if clauses:
        return " OR ".join(
            '"' + re.sub(r"\s+", " ", term.casefold()) + '"' for term in dict.fromkeys(clauses)
        )
    references = _REFERENCE_RE.findall(query)
    if references and not scoped:
        alternatives = ['"' + term + '"' for term in dict.fromkeys(references)]
        residual = _REFERENCE_RE.sub(" ", query)
        for clause in re.findall(r"\b[A-Z]+/\d+(?:\.\d+)*", residual):
            prefix = '"SOLAS" ' if re.search(r"\bSOLAS\b", residual, re.I) else ""
            alternatives.append(prefix + '"' + clause + '"')
        return " OR ".join(alternatives)
    # Remove a scoped document identifier from the body query: it may only occur
    # on the cover, whereas the requested provision lives elsewhere.
    residual = _REFERENCE_RE.sub(" ", query) if scoped else query
    groups = []
    if bilingual:
        for pattern, alternatives in _BILINGUAL_TERMS:
            match = re.search(pattern, residual)
            if match:
                groups.append([match.group(0), *alternatives])
    terms = []
    seen = set()
    for match in _IDENTIFIER_RE.finditer(residual):
        term = match.group(0).strip("._:/-")
        if not term or term.lower() in _QUESTION_STOPWORDS:
            continue
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            terms.append(term)
    specific = [term for term in terms if term.casefold() not in _BROAD_TERMS]
    if specific:
        return " OR ".join(
            '"' + term + '"' if re.search(r"[./:-]", term) else term for term in specific[:16]
        )
    if groups:
        # websearch_to_tsquery has no parentheses. Distribute AND over OR so
        # each alternative must contain every matched concept (bounded to 3).
        from itertools import product

        return " OR ".join(
            " ".join('"' + term + '"' for term in combination)
            for combination in product(*groups[:3])
        )
    if terms and not scoped:
        return " ".join(terms[:16])
    return "" if scoped else query.strip()


def rrf_fuse(
    dense: list[dict],
    lexical: list[dict],
    *,
    top_k: int,
    rrf_k: int = DEFAULT_RRF_K,
    dense_weight: float = 1.0,
    lexical_weight: float = 1.0,
) -> list[dict]:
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
    active_weight = (dense_weight if dense else 0.0) + (lexical_weight if lexical else 0.0)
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
        row["score"] = row["fusion_score"]  # Backward-compatible evidence field.
        results.append(row)
    return results
