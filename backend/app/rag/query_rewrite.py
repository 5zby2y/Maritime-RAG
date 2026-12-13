"""rag: query_rewrite — bilingual proper-noun/BM25 query construction & document scoping."""

from __future__ import annotations

import re
from dataclasses import dataclass

_QUESTION_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "between",
        "by",
        "can",
        "compare",
        "comparison",
        "difference",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "use",
        "used",
        "uses",
        "versus",
        "vs",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
    }
)

_CN_STOPWORD_SPLIT_RE = re.compile(
    r"(?:什么|多少|哪些|哪几|如何|怎么|怎样|是否|能否|可否|可以|应该|应当|必须|不得|不能|"
    r"关于|有关|对于|按照|根据|依据|规定|要求|内容|之间|区别|对比|比较|异同|不同|"
    r"里面|当中|其中|时候|情况|问题|以及|或者|还是|但是|如果|那么|请问|帮我|一下|"
    r"[的了呢吗啊吧和与及或在把被对从向由为之])+"
)

_CN_GENERIC_BIGRAMS = frozenset(
    {
        "规定",
        "要求",
        "应当",
        "必须",
        "不得",
        "适用",
        "情况",
        "问题",
        "内容",
        "方式",
        "进行",
        "相关",
        "有关",
        "主要",
        "一般",
    }
)

_IDENTIFIER_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9_.:/-]*|\d{4,}|\d+(?:[./:-][A-Za-z0-9]+)+"
)

_CLAUSE_RE = re.compile(
    r"\b(?:rule|regulation|article|chapter|section|standard|guideline)\s+"
    r"[A-Z]?\d+(?:[./]\d+)*(?:\([a-z0-9]+\))*",
    re.IGNORECASE,
)

_CN_CLAUSE_RE = re.compile(
    r"第\s*(?:[\d一二三四五六七八九十百千万]+)\s*(?:编|章|节|条|号令|部分)"
)

_CN_DOC_NO_RE = re.compile(r"[\u4e00-\u9fff]{2,8}[〔\[（(]\d{4}[〕\]）)]\d+号")

_REFERENCE_RE = re.compile(
    r"\b(?:[A-Z]+(?:\.\d+)?[/-])?Circ\.\s*\d+|\b[A-Z]\.\d+\(\d+\)|\bMGN\s*\d+|\bCL\.\d+",
    re.IGNORECASE,
)

_BARE_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")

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
    }
)

_BILINGUAL_TERMS = (
    (r"取代|替代|废止", ("supersedes", "replaces", "replaced", "superseded")),
    (
        r"航次计划|航行计划",
        ("voyage planning", "passage planning", "voyage plan", "passage plan"),
    ),
    (r"瞭望|了望", ("look-out", "lookout")),
    (r"安全航速", ("safe speed",)),
    (r"碰撞危险|碰撞风险", ("risk of collision", "collision risk")),
    (r"避碰行动", ("action to avoid collision",)),
    (r"能见度不良", ("restricted visibility",)),
    (r"船位", ("position",)),
    (r"监测|监控", ("monitoring", "monitor")),
    (r"评估|评价", ("appraisal", "assessment", "evaluate")),
    (r"进出港|引航水域", ("pilotage", "berth to berth")),
    (r"指定人员", ("designated person",)),
    (r"船舶垃圾|垃圾排放", ("garbage", "discharge provisions")),
    (r"塑料垃圾|塑料", ("plastics", "plastic")),
    (r"食品废弃物|食物垃圾", ("food wastes", "food waste")),
    (r"特殊区域", ("special areas", "special area")),
    (r"工作时间", ("hours of work",)),
    (r"休息时间", ("hours of rest",)),
    (r"最低年龄", ("minimum age",)),
    (r"碳减排|温室气体", ("greenhouse gas", "ghg", "gfi")),
    (r"海上保安", ("maritime security",)),
    (r"船员值班|驾驶值班", ("watchkeeping",)),
    (r"危险货物", ("dangerous goods",)),
    (r"安全管理体系", ("safety management system", "sms")),
)

_BRACKETED_TAG_RE = re.compile(r"[（(【\[][^）)】\]]*[）)】\]]")
_BOOK_TITLE_RE = re.compile(r"《([^》]+)》")

COMPARISON_RE = re.compile(
    r"比较|对比|区别|差异|异同|不同(?:点)?|相同(?:点)?|共同点|优劣|如何配合|相互|"
    r"\bvs\.?\b|versus|compare|comparison|difference",
    re.IGNORECASE,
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
        derived.extend(_BOOK_TITLE_RE.findall(raw))
        # Strip trailing/bracketed edition/language markers like "（2026年）", "【英】".
        stripped = _BRACKETED_TAG_RE.sub(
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
        len({normalize_document_name(ref) for ref in _REFERENCE_RE.findall(query)}) > 1
    )


def build_lexical_terms(
    query: str,
    *,
    scoped: bool = False,
    bilingual: bool = True,
    max_terms: int = 36,
) -> list[LexicalTerm]:
    """Extract enterprise BM25 lexical units: exact codes, CJK phrases/bigrams & EN terms.

    - Preserves exact structured codes (MSC.1/Circ.1525, A.741(18), 第17号令, 交海发〔2026〕15号).
    - Emits contiguous CJK bigram phrases (`'智能' <-> '能航' <-> '航运'`) + individual bigrams
      so zero-dictionary Chinese proper nouns match precisely and rank by corpus IDF.
    - De-weights bare 4-digit years (e.g. 2030/2027) so generic years never overpower
      rare domain proper nouns.
    """
    text = (query or "").strip()
    if not text:
        return []

    terms: list[LexicalTerm] = []
    seen_tsq: set[str] = set()

    def add_term(tsq: str, weight: float, kind: str, display: str) -> None:
        if not tsq or tsq in seen_tsq:
            return
        seen_tsq.add(tsq)
        terms.append(
            LexicalTerm(tsquery=tsq, weight=weight, kind=kind, display=display)
        )

    # 1. Exact legal clauses & document reference numbers (highest precision).
    for pattern, kind, weight in (
        (_CN_DOC_NO_RE, "doc_no", 2.4),
        (_REFERENCE_RE, "reference", 2.2),
        (_CLAUSE_RE, "clause", 2.0),
        (_CN_CLAUSE_RE, "clause", 1.9),
    ):
        for match in pattern.finditer(text):
            raw = match.group(0).strip()
            if scoped and kind == "reference":
                continue
            toks = _tokenize_mixed_phrase(raw)
            tsq = _phrase_tsquery(toks)
            add_term(tsq, weight, kind, raw)

    residual = _REFERENCE_RE.sub(" ", text) if scoped else text

    # 2. Chinese segments: contiguous proper-noun phrases + individual bigrams.
    for cn_run in re.findall(r"[\u4e00-\u9fff]+", residual):
        for seg in _CN_STOPWORD_SPLIT_RE.split(cn_run):
            seg = seg.strip()
            if len(seg) < 2:
                continue
            bigrams = tokenize_cjk_bigrams(seg)
            # Compact proper-noun spans get an exact contiguous phrase boost.
            if 2 <= len(seg) <= 6 and seg not in _CN_GENERIC_BIGRAMS:
                add_term(_phrase_tsquery(bigrams), 1.8, "cn_phrase", seg)
            for bg in bigrams:
                if bg in _CN_GENERIC_BIGRAMS:
                    continue
                add_term(_quote_ts_lexeme(bg), 1.0, "cn_bigram", bg)

    # 3. English tokens, acronyms, adjacent 2-word phrases & de-weighted bare years.
    en_words_in_order: list[str] = []
    for match in _IDENTIFIER_RE.finditer(residual):
        raw = match.group(0).strip("._:/-")
        if not raw:
            continue
        low = raw.lower()
        if low in _QUESTION_STOPWORDS:
            continue
        if _BARE_YEAR_RE.fullmatch(raw):
            add_term(_quote_ts_lexeme(raw), 0.35, "year", raw)
            continue
        if low in _BROAD_TERMS:
            add_term(_quote_ts_lexeme(raw), 0.6, "broad", raw)
            continue
        # Acronyms / structured codes (MARPOL, SOLAS, ISM, MGN610, 6.1.2) get stronger weight.
        is_code = bool(re.search(r"[./:-]|\d", raw)) or (
            raw.isupper() and len(raw) >= 2
        )
        if "/" in raw or "-" in raw:
            toks = _tokenize_mixed_phrase(raw)
            add_term(_phrase_tsquery(toks), 1.8 if is_code else 1.2, "identifier", raw)
        else:
            add_term(_quote_ts_lexeme(raw), 1.6 if is_code else 1.0, "en_term", raw)
        if raw.isalpha() and len(raw) >= 2:
            en_words_in_order.append(low)

    # Adjacent 2-word English phrases (e.g. "designated person", "safe speed").
    for i in range(len(en_words_in_order) - 1):
        pair_tsq = _phrase_tsquery([en_words_in_order[i], en_words_in_order[i + 1]])
        add_term(
            pair_tsq,
            1.6,
            "en_phrase",
            f"{en_words_in_order[i]} {en_words_in_order[i + 1]}",
        )

    # 4. Cross-lingual maritime glossary boost (CN query -> EN convention exact terms).
    if bilingual:
        for pattern, alternatives in _BILINGUAL_TERMS:
            if re.search(pattern, residual):
                for alt in alternatives:
                    toks = _tokenize_mixed_phrase(alt)
                    if toks:
                        add_term(_phrase_tsquery(toks), 1.3, "bilingual", alt)

    # Sort by priority weight descending, capping to keep GIN bitmap lookup < 5ms.
    priority = {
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
    terms.sort(key=lambda t: (priority.get(t.kind, 99), -t.weight))

    # Drop bare years if we already have rich specific non-year terms (keeps BM25 laser-clean
    # while still keeping years when the user explicitly asks about a year with few other terms).
    non_year = [t for t in terms if t.kind != "year"]
    if non_year:
        kept = terms[:max_terms]
    else:
        kept = [
            LexicalTerm(t.tsquery, 1.0, t.kind, t.display) for t in terms[:max_terms]
        ]
    return kept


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
