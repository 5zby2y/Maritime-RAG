"""ingestion: cleaner."""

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
