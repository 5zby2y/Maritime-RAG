"""中英双语海事查询改写、BM25 词法单元提取与文档范围自动识别。"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

_QUESTION_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "between", "by", "can", "compare",
    "comparison", "difference", "do", "does", "for", "from", "how", "in", "is",
    "it", "of", "on", "or", "that", "the", "their", "this", "to", "use", "used",
    "uses", "versus", "vs", "what", "when", "where", "which", "who", "with",
})

_CN_STOPWORD_SPLIT_RE = re.compile(
    r"(?:什么|多少|哪些|哪几|如何|怎么|怎样|是否|能否|可否|可以|应该|应当|必须|不得|不能|"
    r"关于|有关|对于|按照|根据|依据|规定|要求|内容|之间|区别|对比|比较|异同|不同|"
    r"里面|当中|其中|时候|情况|问题|以及|或者|还是|但是|如果|那么|请问|帮我|一下|"
    r"[的了呢吗啊吧和与及或在把被对从向由为之])+"
)

_CN_GENERIC_BIGRAMS = frozenset({
    "规定", "要求", "应当", "必须", "不得", "适用", "情况", "问题",
    "内容", "方式", "进行", "相关", "有关", "主要", "一般",
})

_IDENTIFIER_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.:/-]*|\d{4,}|\d+(?:[./:-][A-Za-z0-9]+)+")
_CLAUSE_RE = re.compile(
    r"\b(?:rule|regulation|article|chapter|section|standard|guideline|annex)\s+"
    r"(?:[IVX]+(?![A-Za-z])(?:-\d+)?|[A-Z]?\d+)(?:[./-][A-Za-z0-9]+)*(?:\([a-z0-9]+\))*",
    re.IGNORECASE,
)
_EN_WORD_RUN_RE = re.compile(r"[A-Za-z]{2,}(?:\s+[A-Za-z]{2,})+")
_CN_CLAUSE_RE = re.compile(r"第\s*(?:[\d一二三四五六七八九十百千万]+)\s*(?:编|章|节|条|号令|部分)")
_CN_DOC_NO_RE = re.compile(r"[\u4e00-\u9fff]{2,8}[〔\[（(]\d{4}[〕\]）)]\d+号")
_REFERENCE_RE = re.compile(
    r"\b(?:[A-Z]+(?:\.\d+)?[/-])?Circ\.\s*\d+|\b[A-Z]\.\d+\(\d+\)|\bMGN\s*\d+|\bCL\.\d+",
    re.IGNORECASE,
)
_BARE_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")
_BROAD_TERMS = frozenset({"imo", "rule", "rules", "regulation", "regulations", "article", "chapter", "section"})

# 中译英高频海事术语对照表（用于中文提问命中英文国际公约）
_BILINGUAL_TERMS: tuple[tuple[str, tuple[str, ...]], ...] = (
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
_CATALOG_CODE_PREFIX_RE = re.compile(r"^[A-Za-z]\d{1,3}_+")
_TRAILING_YEAR_RE = re.compile(r"_(?:19|20)\d{2}$")
_TERM_PRIORITY = {
    "doc_no": 0, "reference": 1, "clause": 2, "identifier": 3, "cn_phrase": 4,
    "en_phrase": 5, "bilingual": 6, "en_term": 7, "cn_bigram": 8, "broad": 9, "year": 10,
}

COMPARISON_RE = re.compile(
    r"比较|对比|区别|差异|异同|不同(?:点)?|相同(?:点)?|共同点|优劣|如何配合|相互|"
    r"\bvs\.?\b|versus|compare|comparison|difference",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LexicalTerm:
    """单个 PostgreSQL to_tsquery('pg_catalog.simple', ...) 词法单元及 BM25 权重。"""

    tsquery: str
    weight: float
    kind: str
    display: str


def _quote_lexeme(token: str) -> str:
    cleaned = token.replace("'", "").replace("\\", "").strip().lower()
    return f"'{cleaned}'" if cleaned else ""


def _phrase_tsquery(tokens: list[str]) -> str:
    return " <-> ".join(q for t in tokens if (q := _quote_lexeme(t)))


def tokenize_cjk_bigrams(text: str) -> list[str]:
    """生成连续中文二元组，与 PostgreSQL knowledge.fts_tokenize() 保持一致。"""
    return [text] if len(text) == 1 else [text[i : i + 2] for i in range(len(text) - 1)]


def _tokenize_mixed_phrase(phrase: str) -> list[str]:
    tokens: list[str] = []
    for m in re.finditer(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+(?:[._:/-][A-Za-z0-9]+)*", phrase):
        part = m.group(0)
        tokens.extend(tokenize_cjk_bigrams(part) if "\u4e00" <= part[0] <= "\u9fff" else [part.lower()])
    return tokens


def normalize_document_name(value: str) -> str:
    """NFKC 规范化并忽略标点、大小写与 .pdf 后缀。"""
    norm = unicodedata.normalize("NFKC", value).casefold().strip()
    return re.sub(r"[\W_]+", "", re.sub(r"\.pdf$", "", norm, flags=re.IGNORECASE))


def _candidate_document_names(document: dict[str, Any]) -> tuple[list[str], list[str]]:
    """返回 (归一化长标题列表[>=5字符], 短缩写别名列表[2~4字符])。"""
    raws = [document.get("source_file", ""), document.get("title", ""), document.get("canonical_title", ""), *document.get("aliases", [])]
    derived: list[str] = []
    for raw in raws:
        if not raw:
            continue
        derived.append(raw)
        derived.extend(_BOOK_TITLE_RE.findall(raw))
        stem = re.sub(r"\.pdf$", "", raw, flags=re.IGNORECASE).strip()
        stripped = _BRACKETED_TAG_RE.sub("", stem).strip()
        if stripped:
            derived.append(stripped)
        cleaned_code = _TRAILING_YEAR_RE.sub("", _CATALOG_CODE_PREFIX_RE.sub("", stem)).strip()
        if cleaned_code and cleaned_code != stem:
            derived.append(cleaned_code)
            no_bracket = _BRACKETED_TAG_RE.sub("", cleaned_code).strip()
            if no_bracket:
                derived.append(no_bracket)

    long_names = list(dict.fromkeys(n for raw in derived if len(n := normalize_document_name(raw)) >= 5))
    short_aliases: list[str] = []
    seen_short: set[str] = set()
    for alias in document.get("aliases", []):
        if not alias:
            continue
        cleaned = unicodedata.normalize("NFKC", str(alias)).strip()
        norm = normalize_document_name(cleaned)
        if 2 <= len(norm) < 5 and norm not in seen_short:
            seen_short.add(norm)
            short_aliases.append(cleaned)
    return long_names, short_aliases


def _matches_short_alias(alias: str, raw_query_nfkc: str) -> bool:
    if alias.isascii():
        return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", raw_query_nfkc, re.IGNORECASE))
    return alias.casefold() in raw_query_nfkc.casefold()


def match_query_documents(query: str, documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """识别用户查询中明确提及的知识库文档。"""
    raw_nfkc = unicodedata.normalize("NFKC", query)
    normalized = normalize_document_name(query)
    matched: list[dict[str, Any]] = []
    for doc in documents:
        long_names, short_aliases = _candidate_document_names(doc)
        hit_long = any(re.search(re.escape(n) + (r"(?!\d)" if n[-1].isdigit() else ""), normalized) for n in long_names)
        if hit_long or any(_matches_short_alias(a, raw_nfkc) for a in short_aliases):
            matched.append(doc)
    return matched


def has_multiple_document_references(query: str) -> bool:
    return len({normalize_document_name(ref) for ref in _REFERENCE_RE.findall(query)}) > 1


def build_lexical_terms(query: str, *, scoped: bool = False, bilingual: bool = True) -> list[LexicalTerm]:
    """提取用于 PostgreSQL Okapi BM25 的加权词法单元。"""
    text = (query or "").strip()
    if not text:
        return []

    terms: list[LexicalTerm] = []
    seen: set[str] = set()

    def add(tsq: str, weight: float, kind: str, display: str) -> None:
        if tsq and tsq not in seen:
            seen.add(tsq)
            terms.append(LexicalTerm(tsquery=tsq, weight=weight, kind=kind, display=display))

    # 1. 公文字号、IMO 文号与中英文条款号
    for pattern, kind, weight in (
        (_CN_DOC_NO_RE, "doc_no", 2.4),
        (_REFERENCE_RE, "reference", 2.2),
        (_CLAUSE_RE, "clause", 2.0),
        (_CN_CLAUSE_RE, "clause", 1.9),
    ):
        for m in pattern.finditer(text):
            if not (scoped and kind == "reference"):
                raw = m.group(0).strip()
                add(_phrase_tsquery(_tokenize_mixed_phrase(raw)), weight, kind, raw)

    residual = _REFERENCE_RE.sub(" ", text) if scoped else text

    # 2. 中文短语与二元组
    for cn_run in re.findall(r"[\u4e00-\u9fff]+", residual):
        for seg in _CN_STOPWORD_SPLIT_RE.split(cn_run):
            seg = seg.strip()
            if len(seg) < 2:
                continue
            bigrams = tokenize_cjk_bigrams(seg)
            if 2 <= len(seg) <= 6 and seg not in _CN_GENERIC_BIGRAMS:
                add(_phrase_tsquery(bigrams), 1.8, "cn_phrase", seg)
            for bg in bigrams:
                if bg not in _CN_GENERIC_BIGRAMS:
                    add(_quote_lexeme(bg), 1.0, "cn_bigram", bg)

    # 3. 英文词条、缩写、相邻双词短语与年份降权
    for m in _IDENTIFIER_RE.finditer(residual):
        raw = m.group(0).strip("._:/-")
        low = raw.lower()
        if not raw or low in _QUESTION_STOPWORDS:
            continue
        if _BARE_YEAR_RE.fullmatch(raw):
            add(_quote_lexeme(raw), 0.35, "year", raw)
        elif low in _BROAD_TERMS:
            add(_quote_lexeme(raw), 0.6, "broad", raw)
        elif "/" in raw or "-" in raw:
            add(_phrase_tsquery(_tokenize_mixed_phrase(raw)), 1.8, "identifier", raw)
        else:
            is_code = bool(re.search(r"[.:]|\d", raw)) or (raw.isupper() and len(raw) >= 2)
            add(_quote_lexeme(raw), 1.6 if is_code else 1.0, "en_term", raw)

    for run in _EN_WORD_RUN_RE.finditer(residual):
        words = run.group(0).lower().split()
        for w1, w2 in zip(words, words[1:], strict=False):
            if w1 not in _QUESTION_STOPWORDS and w2 not in _QUESTION_STOPWORDS:
                add(_phrase_tsquery([w1, w2]), 1.6, "en_phrase", f"{w1} {w2}")

    # 4. 跨语种海事术语扩展
    if bilingual:
        for pattern, alts in _BILINGUAL_TERMS:
            if re.search(pattern, residual):
                for alt in alts:
                    if toks := _tokenize_mixed_phrase(alt):
                        add(_phrase_tsquery(toks), 1.3, "bilingual", alt)

    terms.sort(key=lambda t: (_TERM_PRIORITY.get(t.kind, 99), -t.weight))
    if any(t.kind != "year" for t in terms):
        return terms[:36]
    return [LexicalTerm(t.tsquery, 1.0, t.kind, t.display) for t in terms[:36]]


def prepare_lexical_query(
    query: str, *, scoped: bool = False, bilingual: bool = True, terms: list[LexicalTerm] | None = None
) -> str:
    """生成可读的 BM25 词法单元摘要。"""
    resolved = terms if terms is not None else build_lexical_terms(query, scoped=scoped, bilingual=bilingual)
    return " | ".join(f"{t.display}({t.kind}:{t.weight:g})" for t in resolved[:12])


def is_comparison_question(question: str) -> bool:
    return isinstance(question, str) and bool(COMPARISON_RE.search(question))
