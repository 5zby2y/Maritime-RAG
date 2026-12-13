"""Text normalization and structural patterns for document ingestion."""

from __future__ import annotations

import re

_MULTI_SPACE_RE = re.compile(r"[ \t\u00A0\u2000-\u200B\u3000\uFEFF]+")


_MANY_BLANK_LINES_RE = re.compile(r"\n{3,}")


_PAGE_NUM_RE = re.compile(r"\b\d+\b")


_ONLY_PAGE_RE = re.compile(
    r"(?:\d{1,3}|page\s+\d{1,4}(?:\s+of\s+\d{1,4})?|p\.\s*\d{1,4}|"
    r"\d{1,4}\s*/\s*\d{1,4}|-\s*\d{1,4}\s*-|第\s*\d{1,4}\s*页|[ivxlcdm]{2,8})",
    re.IGNORECASE,
)


_CAPTION_RE = re.compile(
    r"^(?:figure|fig\.?|table|tab\.?)\s+\d+(?:[.-]\d+)*(?:[a-z](?![a-z]))?(?=$|[\s.:：、])"
    r"|^(?:图|表)\s*\d+(?:[.-]\d+)*",
    re.IGNORECASE,
)


_MATH_SYMBOLS = set("=+-−×÷±∑∏√∞∈∉≤≥≈≠→←↔∂∫∆∇|")


def normalize_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")

    # 英文跨行断词：transpor-\ntation -> transportation
    text = re.sub(
        r"([A-Za-z])-\n([A-Za-z])",
        r"\1\2",
        text,
    )

    lines: list[str] = []

    for line in text.splitlines():
        line = _MULTI_SPACE_RE.sub(" ", line).strip()
        lines.append(line)

    text = "\n".join(lines)
    text = _MANY_BLANK_LINES_RE.sub("\n\n", text)

    return text.strip()


def safe_ratio(
    numerator: float,
    denominator: float,
) -> float:
    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


def replacement_ratio(text: str) -> float:
    if not text:
        return 0.0

    return safe_ratio(
        text.count("\ufffd"),
        len(text),
    )


def normalize_repeated_pattern(text: str) -> str:
    text = normalize_text(text).lower().replace("\n", " ")
    text = _PAGE_NUM_RE.sub("<num>", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()

    return text


def compact_letters(text: str) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "",
        text.lower(),
    )


def normalize_title_for_match(text: str) -> str:
    return " ".join(
        "".join(char if char.isalnum() else " " for char in text.casefold()).split()
    )


def looks_like_page_number(text: str) -> bool:
    return _ONLY_PAGE_RE.fullmatch(text.strip()) is not None


def looks_like_caption(text: str) -> bool:
    text = text.strip()
    if not text or len(text) > 500:
        return False
    match = _CAPTION_RE.match(text)
    if match is None:
        return False
    remainder = text[match.end() :].lstrip()
    # A label at the start of a sentence is not necessarily a caption.
    if re.match(
        r"^(?:shows?|lists?|presents?|illustrates?|compares?|describes?|"
        r"summari[sz]es?|depicts?|provides?|gives?|is|are|was|were)\b",
        remainder,
        re.IGNORECASE,
    ):
        return False
    return not re.match(r"^(?:的|所示|中(?:的|所示|显示|表明)|显示|表明)", remainder)


def alphabetic_ratio(text: str) -> float:
    if not text:
        return 0.0

    visible = [char for char in text if not char.isspace()]

    if not visible:
        return 0.0

    alpha = sum(char.isalpha() for char in visible)

    return alpha / len(visible)


def math_score(text: str) -> float:
    stripped = text.strip()

    if not stripped:
        return 0.0

    math_chars = sum(char in _MATH_SYMBOLS for char in stripped)

    digits = sum(char.isdigit() for char in stripped)

    alpha = sum(char.isalpha() for char in stripped)

    score = 2.0 * math_chars + 0.3 * digits - 0.15 * alpha

    return score / max(len(stripped), 1)


def is_han(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


_CN_ORD = r"[\d零〇一二三四五六七八九十百千万两壹贰叁肆伍陆柒捌玖拾佰仟]+"

TOC_LEADER_RE = re.compile(
    r"(?:\.{4,}|…{2,}|·{4,}|(?:\.\s){4,})\s*(?:\d{1,4}|[ivxlcdm]{1,8})\s*$",
    re.IGNORECASE,
)

BROWSER_STAMP_RE = re.compile(
    r"^(?:\d{1,4}[/-]\d{1,2}[/-]\d{1,4}[,\s]+\d{1,2}:\d{2}(?:\s*[AP]M)?|"
    r"\(?https?://\S+\)?|"
    r"[A-Za-z]:\\[^\s]+|"
    r"\d{1,4}\s*/\s*\d{1,4})$",
    re.IGNORECASE,
)

EXTRA_PAGE_NUM_RE = re.compile(
    r"^(?:annex,\s*page\s+\d{1,4}|page\s+\d{1,4}(?:\s+of\s+\d{1,4})?|"
    r"-\s*\d{1,4}\s*-|—\s*\d{1,4}\s*—|\d{1,4}\s*/\s*\d{1,4}|"
    r"第\s*\d{1,4}\s*页|[ivxlcdm]{1,6}|\d{1,4})$",
    re.IGNORECASE,
)

JUNK_METADATA_TITLE_RE = re.compile(
    r"^(?:untitled|document\d*|microsoft\s+word\b|word\s+document|"
    r".*\btemplate\b.*|rest\s+\d+\.\.\d+|"
    r"[A-Z]?\s*\d[\d\s._/-]{0,12})$",
    re.IGNORECASE,
)

MATH_FRAGMENT_ALLOWED_RE = re.compile(
    r"""^[\s
    A-Za-z0-9
    α-ωΑ-Ωˆ′″
    \(\)\[\]\{\}
    ,.;:_'
    =+\-−×÷±<>
    ∑∏√∞∈∉≤≥≈≠
    →←↔∂∫∆∇
    |/^*
    ]+$""",
    re.VERBOSE,
)

SENTENCE_END_CHARS = ("。", "；", ";", "，", ",", "：", ":", "!", "！", "?", "？")

MID_SENTENCE_PUNCT_RE = re.compile(r"[。；;]")

PROSE_CLAUSE_RE = re.compile(
    r"(?:是指|应当|必须|不得|禁止|适用于|符合下列|遵守下列|依照本|根据本|"
    r"按照本|由国务院|之日起施行|发布\s*自|修订\s*自|"
    r"\b(?:shall|must|means|applies\s+to|in\s+accordance\s+with|pursuant\s+to|"
    r"referred\s+to\s+in|is\s+intended\s+to|provides\s+that)\b)",
    re.IGNORECASE,
)

ENACTMENT_NOTE_RE = re.compile(
    r"^[（(]\s*(?:\d{4}\s*年|经\s*[A-Z]|adopted\s+on|entered\s+into\s+force|amended\s+by)",
    re.IGNORECASE,
)

MEASURE_START_RE = re.compile(
    r"^\d+(?:\.\d+)?\s*(?:米|毫米|厘米|海里|公里|km|mm|cm|m|nm|kt|kts|度|%|％|吨|元|秒|分钟|小时|kHz|Hz|kW|GT)\b",
    re.IGNORECASE,
)

BAD_LEGAL_REF_PREFIX_RE = re.compile(
    r"^(?:根据|按照|依照|违反|本法|本规定|本规则|本公约|前款|上述)\s*第"
)

BAD_LEGAL_TAIL_RE = re.compile(
    r"^(?:的|中|所|规定|要求|按照|根据|适用于|之|应当|必须|不得|禁止)"
)

CN_SECTION_RE = re.compile(
    rf"^\s*第\s*({_CN_ORD}|[IVXLCDM]+|[A-Z])\s*(编|章|节|条|部分)(?:\s*[：:、.．\-—]?\s*(.*))?$",
    re.IGNORECASE,
)

CN_PART_RE = re.compile(
    r"^\s*(?:第\s*)?([A-Z]|[IVXLCDM]+)\s*部分\s*[-—－:：]?\s*(.*)$", re.IGNORECASE
)

CN_APPENDIX_RE = re.compile(
    rf"^\s*附\s*录\s*({_CN_ORD}|[IVXLCDM]+|[A-Z])(?:\s*[-—－:：]?\s*(.*))?$",
    re.IGNORECASE,
)

BARE_STRUCTURAL_LABEL_RE = re.compile(
    rf"^(?:附\s*录\s*(?:{_CN_ORD}|[IVXLCDM]+|[A-Z])|"
    r"(?:PART|TITLE|BOOK|CHAPTER|SECTION|ANNEX|APPENDIX|REGULATION|ARTICLE|RULE|STANDARD|GUIDELINE)\s+"
    r"(?:[A-Z]?\d+(?:\.\d+)*[A-Za-z]?|[IVXLCDM]+|[A-Z]))\s*[:：\-—–.]?$",
    re.IGNORECASE,
)


CN_OUTLINE_L1_RE = re.compile(r"^\s*([一二三四五六七八九十百]+)[、.．]\s*(\S.*)$")


CN_OUTLINE_L2_RE = re.compile(r"^\s*（([一二三四五六七八九十]+)）\s*(\S.*)$")

EN_MAJOR_HEADING_RE = re.compile(
    r"^\s*(PART|TITLE|BOOK|CHAPTER|ANNEX|APPENDIX)\s+"
    r"([A-Z0-9]+(?:\.[0-9]+)*|[IVXLCDM]+)(?:\s*[-—–.:]\s*|\s+|$)(.*)$",
    re.IGNORECASE,
)

EN_SUB_HEADING_RE = re.compile(
    r"^\s*(SECTION|SUBSECTION|ARTICLE|REGULATION|STANDARD|GUIDELINE|RULE)\s+"
    r"([A-Z]?\d+(?:\.\d+)*[A-Za-z]?|[IVXLCDM]+)(?:\s*[-—–.:]\s*|\s+|$)(.*)$",
    re.IGNORECASE,
)

DECIMAL_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)+)\.?\s+([^\W\d_].*)$")

SINGLE_NUM_HEADING_RE = re.compile(r"^\s*([1-9]\d?)(?:[.．、]\s*|\s+)([^\W\d_].*)$")

PURE_ENUM_CHROME_RE = re.compile(
    r"^(?:[（(]\s*<num>\s*[）)]|\.?<num>(?:\.<num>)+|\.<num>)$"
)

SPECIAL_HEADINGS = {
    "abstract",
    "articleinfo",
    "keywords",
    "preamble",
    "foreword",
    "preface",
    "purpose",
    "scope",
    "general",
    "definitions",
    "introduction",
    "background",
    "summary",
    "executivesummary",
    "contents",
    "tableofcontents",
    "methods",
    "method",
    "methodology",
    "materialsandmethods",
    "results",
    "discussion",
    "conclusions",
    "conclusion",
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
    "funding",
    "dataavailability",
    "datavailability",
    "annex",
    "appendix",
    "前言",
    "引言",
    "目录",
    "总则",
    "附则",
    "附件",
    "附录",
    "参考文献",
}

LIST_ITEM_START_RE = re.compile(
    r"^(?:"
    rf"第\s*{_CN_ORD}\s*条(?:\s|$)|"
    r"[（(][a-zA-ZivxIVX一二三四五六七八九十\d]+[）)]|"
    r"[一二三四五六七八九十]+[、.．]\s*\S|"
    r"\d{1,3}(?:\.\d{1,3})*[.．、]\s*[^\d\s]|"
    r"\.\d{1,2}\s+\S|"
    r"[•●▪▫◦◆◇■□\-–—]\s+\S|"
    r"(?:Article|Regulation|Rule|Standard|Guideline)\s+[A-Z]?\d+\b"
    r")",
    re.IGNORECASE,
)

STANDALONE_ENUM_RE = re.compile(
    r"^(?:[（(][a-zA-ZivxIVX一二三四五六七八九十\d]+[）)]|\d{1,2}[.．、]|\.\d{1,2})$"
)
