"""Match document versions and extract weighted lexical terms."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise

from .lexicon import (
    BARE_YEAR_RE,
    BILINGUAL_TERMS,
    BOOK_TITLE_RE,
    BRACKETED_TAG_RE,
    BROAD_TERMS,
    CLAUSE_RE,
    CN_CLAUSE_RE,
    CN_DOC_NO_RE,
    CN_GENERIC_BIGRAMS,
    CN_STOPWORD_SPLIT_RE,
    COMPARISON_RE,
    IDENTIFIER_RE,
    QUESTION_STOPWORDS,
    REFERENCE_RE,
)


@dataclass(frozen=True)
class LexicalTerm:
    """One PostgreSQL to_tsquery('simple', ...) unit with its BM25 boost weight."""

    tsquery: str
    weight: float
    kind: str
    display: str


def _quote_ts_lexeme(token: str) -> str:
    cleaned = token.replace("'", "").replace("\\", "").strip().lower()
    if not cleaned:
        return ""
    return f"'{cleaned}'"


def _phrase_tsquery(tokens: list[str]) -> str:
    quoted = [_quote_ts_lexeme(t) for t in tokens]
    quoted = [q for q in quoted if q]
    if not quoted:
        return ""
    return " <-> ".join(quoted)


def tokenize_cjk_bigrams(text: str) -> list[str]:
    """Mirror PostgreSQL maritime_rag_v2_lite.fts_tokenize() for CJK runs."""
    if len(text) == 1:
        return [text]
    return [text[i : i + 2] for i in range(len(text) - 1)]


def _tokenize_mixed_phrase(phrase: str) -> list[str]:
    """Mirror PostgreSQL fts_tokenize() across mixed CJK + ASCII/digit phrases."""
    tokens: list[str] = []
    for match in re.finditer(
        r"[\u4e00-\u9fff]+|[A-Za-z0-9]+(?:[._:/-][A-Za-z0-9]+)*", phrase
    ):
        part = match.group(0)
        if "\u4e00" <= part[0] <= "\u9fff":
            tokens.extend(tokenize_cjk_bigrams(part))
        else:
            tokens.append(part.lower())
    return tokens


def normalize_document_name(value: str) -> str:
    """Compare titles/filenames across punctuation, case and PDF extensions."""
    return re.sub(
        r"[\W_]+", "", re.sub(r"\.pdf$", "", value, flags=re.IGNORECASE).casefold()
    )


def _candidate_document_names(document: dict) -> list[str]:
    """Build normalized full names + core names (stripping edition/language brackets)."""
    raw_names = [
        document.get("source_file", ""),
        document.get("title", ""),
        document.get("canonical_title", ""),
        *document.get("aliases", []),
    ]
    derived: list[str] = []
    for raw in raw_names:
        if not raw:
            continue
        derived.append(raw)
        # Extract explicit Chinese book title 《...》 (e.g. "《智能航运2030行动计划》").
        derived.extend(BOOK_TITLE_RE.findall(raw))
        # Strip trailing/bracketed edition/language markers like "（2026年）", "【英】".
        stripped = BRACKETED_TAG_RE.sub(
            "", re.sub(r"\.pdf$", "", raw, flags=re.IGNORECASE)
        )
        if stripped.strip():
            derived.append(stripped)
    seen: set[str] = set()
    normalized_list: list[str] = []
    for name in derived:
        norm = normalize_document_name(name)
        if len(norm) >= 5 and norm not in seen:
            seen.add(norm)
            normalized_list.append(norm)
    return normalized_list


def match_query_documents(query: str, documents: list[dict]) -> list[dict]:
    """Match document names, core book titles and aliases explicitly present in query."""
    normalized = normalize_document_name(query)
    matched = []
    for document in documents:
        if any(
            re.search(
                re.escape(name) + (r"(?!\d)" if name[-1].isdigit() else ""), normalized
            )
            for name in _candidate_document_names(document)
        ):
            matched.append(document)
    return matched


def has_multiple_document_references(query: str) -> bool:
    return (
        len({normalize_document_name(ref) for ref in REFERENCE_RE.findall(query)}) > 1
    )


_PRIORITY = {
    "doc_no": 0,
    "reference": 1,
    "clause": 2,
    "identifier": 3,
    "cn_phrase": 4,
    "en_phrase": 5,
    "bilingual": 6,
    "en_term": 7,
    "cn_bigram": 8,
    "broad": 9,
    "year": 10,
}


def _references(text: str, scoped: bool) -> Iterator[LexicalTerm]:
    # 1. Exact legal clauses & document reference numbers (highest precision).
    for pattern, kind, weight in (
        (CN_DOC_NO_RE, "doc_no", 2.4),
        (REFERENCE_RE, "reference", 2.2),
        (CLAUSE_RE, "clause", 2.0),
        (CN_CLAUSE_RE, "clause", 1.9),
    ):
        for match in pattern.finditer(text):
            raw = match.group(0).strip()
            if scoped and kind == "reference":
                continue
            toks = _tokenize_mixed_phrase(raw)
            tsq = _phrase_tsquery(toks)
            yield LexicalTerm(tsq, weight, kind, raw)


def _chinese_terms(residual: str) -> Iterator[LexicalTerm]:
    # 2. Chinese segments: contiguous proper-noun phrases + individual bigrams.
    for cn_run in re.findall(r"[\u4e00-\u9fff]+", residual):
        for seg in CN_STOPWORD_SPLIT_RE.split(cn_run):
            seg = seg.strip()
            if len(seg) < 2:
                continue
            bigrams = tokenize_cjk_bigrams(seg)
            # Compact proper-noun spans get an exact contiguous phrase boost.
            if 2 <= len(seg) <= 6 and seg not in CN_GENERIC_BIGRAMS:
                yield LexicalTerm(_phrase_tsquery(bigrams), 1.8, "cn_phrase", seg)
            for bg in bigrams:
                if bg in CN_GENERIC_BIGRAMS:
                    continue
                yield LexicalTerm(_quote_ts_lexeme(bg), 1.0, "cn_bigram", bg)


def _english_terms(residual: str) -> Iterator[LexicalTerm]:
    # 3. English tokens, acronyms, adjacent 2-word phrases & de-weighted bare years.
    en_words_in_order: list[str] = []
    for match in IDENTIFIER_RE.finditer(residual):
        raw = match.group(0).strip("._:/-")
        if not raw:
            continue
        low = raw.lower()
        if low in QUESTION_STOPWORDS:
            continue
        if BARE_YEAR_RE.fullmatch(raw):
            yield LexicalTerm(_quote_ts_lexeme(raw), 0.35, "year", raw)
            continue
        if low in BROAD_TERMS:
            yield LexicalTerm(_quote_ts_lexeme(raw), 0.6, "broad", raw)
            continue
        # Acronyms / structured codes (MARPOL, SOLAS, ISM, MGN610, 6.1.2) get stronger weight.
        is_code = bool(re.search(r"[./:-]|\d", raw)) or (
            raw.isupper() and len(raw) >= 2
        )
        if "/" in raw or "-" in raw:
            toks = _tokenize_mixed_phrase(raw)
            yield LexicalTerm(_phrase_tsquery(toks), 1.8, "identifier", raw)
        else:
            yield LexicalTerm(
                _quote_ts_lexeme(raw), 1.6 if is_code else 1.0, "en_term", raw
            )
        if raw.isalpha() and len(raw) >= 2:
            en_words_in_order.append(low)

    for first, second in pairwise(en_words_in_order):
        yield LexicalTerm(
            _phrase_tsquery([first, second]), 1.6, "en_phrase", f"{first} {second}"
        )


def _translations(residual: str) -> Iterator[LexicalTerm]:
    for pattern, alternatives in BILINGUAL_TERMS:
        if re.search(pattern, residual):
            for alt in alternatives:
                toks = _tokenize_mixed_phrase(alt)
                if toks:
                    yield LexicalTerm(_phrase_tsquery(toks), 1.3, "bilingual", alt)


def _candidates(text: str, scoped: bool, bilingual: bool) -> Iterator[LexicalTerm]:
    yield from _references(text, scoped)
    residual = REFERENCE_RE.sub(" ", text) if scoped else text
    yield from _chinese_terms(residual)
    yield from _english_terms(residual)
    if bilingual:
        yield from _translations(residual)


def build_lexical_terms(
    query: str,
    *,
    scoped: bool = False,
    bilingual: bool = True,
    max_terms: int = 36,
) -> list[LexicalTerm]:
    """Keep the first occurrence of each expression and rank by domain specificity."""
    text = (query or "").strip()
    if not text:
        return []
    unique: dict[str, LexicalTerm] = {}
    for term in _candidates(text, scoped, bilingual):
        if term.tsquery:
            unique.setdefault(term.tsquery, term)
    ranked = sorted(unique.values(), key=lambda t: (_PRIORITY[t.kind], -t.weight))
    if any(term.kind != "year" for term in ranked):
        return ranked[:max_terms]
    # Year-only queries deserve full weight even though years are weak context.
    return [LexicalTerm(t.tsquery, 1.0, t.kind, t.display) for t in ranked[:max_terms]]


def format_lexical_terms(terms: list[LexicalTerm]) -> str:
    """Summarize the very same terms supplied to PostgreSQL."""
    return " | ".join(f"{t.display}({t.kind}:{t.weight:g})" for t in terms[:12])


def prepare_lexical_query(
    query: str, *, scoped: bool = False, bilingual: bool = True
) -> str:
    """Build a standalone summary for callers outside the retrieval pipeline."""
    terms = build_lexical_terms(query, scoped=scoped, bilingual=bilingual)
    return format_lexical_terms(terms)


def is_comparison_question(question: str) -> bool:
    return isinstance(question, str) and bool(COMPARISON_RE.search(question))


def _matches_version_label(label: str, query: str) -> bool:
    escaped = re.escape(label.strip())
    if not escaped:
        return False
    # Avoid ASCII alphanumeric/dot prefix overlap (e.g. "202" matching "2020", "2.0" matching "2.0.1").
    return bool(
        re.search(rf"(?<![A-Za-z0-9.]){escaped}(?![A-Za-z0-9.])", query, re.IGNORECASE)
    )


def auto_scope(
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
        and _matches_version_label(str(d["version_label"]), query)
    ]
    if len(labels) == 1:
        return matched, labels[0]["version_id"], "explicit_version"
    if len(versions) == 1:
        return matched, versions[0]["version_id"], "explicit_document_name"
    current = [d for d in versions if d["publication_status"] == "current"]
    if len(current) == 1:
        return matched, current[0]["version_id"], "verified_current_version"
    return matched, next(iter(logical_ids)), "all_versions_status_uncertain"
