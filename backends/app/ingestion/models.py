"""Typed ingestion data models and shared text cleaning/classification helpers."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# 1. Text Normalization & Pattern Helpers
# ---------------------------------------------------------------------------

_MULTI_SPACE_RE = re.compile(r"[ \t\u00A0\u2000-\u200B\u3000\uFEFF]+")
_MANY_BLANK_LINES_RE = re.compile(r"\n{3,}")
_PAGE_NUM_RE = re.compile(r"\b\d+\b")
_ONLY_PAGE_RE = re.compile(
    r"(?:\d{1,3}|page\s+\d{1,4}(?:\s+of\s+\d{1,4})?|p\.\s*\d{1,4}|"
    r"\d{1,4}\s*/\s*\d{1,4}|-\s*\d{1,4}\s*-|第\s*\d{1,4}\s*页|[ivxlcdm]{2,8})",
    re.IGNORECASE,
)
FIGURE_CAPTION_RE = re.compile(
    r"^(?:figure|fig\.?)\s*\d+(?:[.-]\d+)*(?:[a-z](?![a-z]))?(?=$|[\s.:：、])"
    r"|^图\s*\d+(?:[.-]\d+)*(?=$|[\s.:：、])",
    re.IGNORECASE,
)
TABLE_CAPTION_RE = re.compile(
    r"^(?:table|tab\.?)\s*(?:\d+(?:[.-]\d+)*|[ivxlcdm]+)(?:[a-z](?![a-z]))?(?=$|[\s.:：、])"
    r"|^表\s*\d+(?:[.-]\d+)*(?=$|[\s.:：、])",
    re.IGNORECASE,
)
_CAPTION_RE = re.compile(
    rf"(?:{FIGURE_CAPTION_RE.pattern})|(?:{TABLE_CAPTION_RE.pattern})",
    re.IGNORECASE,
)
_CAPTION_PROSE_EN_RE = re.compile(
    r"^(?:shows?|lists?|presents?|illustrates?|compares?|describes?|"
    r"summari[sz]es?|depicts?|provides?|gives?|is|are|was|were)\b",
    re.IGNORECASE,
)
_CAPTION_PROSE_ZH_RE = re.compile(r"^(?:的|所示|中(?:的|所示|显示|表明)|显示|表明)")
_MATH_SYMBOLS = set("=+-−×÷±∑∏√∞∈∉≤≥≈≠→←↔∂∫∆∇|")


def normalize_text(text: str) -> str:
    """Normalize line endings, unwrap English hyphenated line-breaks, and tidy whitespace."""
    if not text:
        return ""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    return _MANY_BLANK_LINES_RE.sub("\n\n", "\n".join(lines)).strip()


def safe_ratio(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else float(numerator / denominator)


def replacement_ratio(text: str) -> float:
    return safe_ratio(text.count("\ufffd"), len(text)) if text else 0.0


def normalize_repeated_pattern(text: str) -> str:
    cleaned = normalize_text(text).lower().replace("\n", " ")
    cleaned = _PAGE_NUM_RE.sub("<num>", cleaned)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def compact_letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def normalize_title_for_match(text: str) -> str:
    return " ".join(
        "".join(ch if ch.isalnum() else " " for ch in text.casefold()).split()
    )


def looks_like_page_number(text: str) -> bool:
    return _ONLY_PAGE_RE.fullmatch(text.strip()) is not None


def _matches_caption(text: str, pattern: re.Pattern[str]) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) > 500:
        return False
    match = pattern.match(stripped)
    if match is None:
        return False
    remainder = stripped[match.end() :].lstrip()
    if _CAPTION_PROSE_EN_RE.match(remainder):
        return False
    return not _CAPTION_PROSE_ZH_RE.match(remainder)


def looks_like_figure_caption(text: str) -> bool:
    return _matches_caption(text, FIGURE_CAPTION_RE)


def looks_like_table_caption(text: str) -> bool:
    return _matches_caption(text, TABLE_CAPTION_RE)


def looks_like_caption(text: str) -> bool:
    return _matches_caption(text, _CAPTION_RE)


def alphabetic_ratio(text: str) -> float:
    if not text:
        return 0.0
    visible = [ch for ch in text if not ch.isspace()]
    if not visible:
        return 0.0
    return sum(ch.isalpha() for ch in visible) / len(visible)


def math_score(text: str) -> float:
    stripped = text.strip()
    if not stripped:
        return 0.0
    math_chars = sum(ch in _MATH_SYMBOLS for ch in stripped)
    digits = sum(ch.isdigit() for ch in stripped)
    alpha = sum(ch.isalpha() for ch in stripped)
    return (2.0 * math_chars + 0.3 * digits - 0.15 * alpha) / max(len(stripped), 1)


# ---------------------------------------------------------------------------
# 2. Asset & Layout Domain Records
# ---------------------------------------------------------------------------


@dataclass
class ImageAsset:
    """Extracted or rendered figure/image/scan asset anchored to a PDF page."""

    page_num: int
    image_index: int
    bbox: tuple[float, float, float, float]
    image_path: str
    caption: str = ""
    caption_block_index: int | None = None
    kind: str = "image"
    extraction_method: str = "original"
    width: int = 0
    height: int = 0
    xref: int = 0
    transform: tuple[float, ...] | None = None
    error: str | None = None
    display_in_markdown: bool = True
    source_components: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class NativeTable:
    """Structured table extracted directly from a digital PDF page."""

    table_index: int
    bbox: tuple[float, float, float, float]
    headers: list[str]
    rows: list[list[str]]
    markdown: str


@dataclass
class TextBlock:
    """Reflowed text block with geometry, typography, reading order, and role metadata."""

    block_index: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    char_count: int
    max_font_size: float
    median_font_size: float
    bold_ratio: float
    role: str = "body"
    column: str = "full"
    region_index: int = -1
    source_lines: list[dict[str, Any]] = field(default_factory=list)
    section_level: int | None = None
    continued_from_previous_page: bool = False

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2.0


@dataclass
class LayoutRegion:
    region_index: int
    y0: float
    y1: float
    layout: str
    gutter_x0: float | None
    gutter_x1: float | None
    gutter_source: str | None
    block_count: int


@dataclass
class PageQuality:
    status: str
    text_length: int
    text_block_count: int
    image_count: int
    image_area_ratio: float
    printable_ratio: float
    replacement_char_ratio: float
    is_scanned: bool


@dataclass
class ParsedPage:
    page_num: int
    width: float
    height: float
    layout: str
    text: str
    blocks: list[TextBlock]
    regions: list[LayoutRegion]
    quality: PageQuality
    error: str | None = None
    route: str = "pymupdf"
    complexity_score: int = 0
    route_reasons: list[str] = field(default_factory=list)
    native_tables: list[NativeTable] = field(default_factory=list)
    image_assets: list[ImageAsset] = field(default_factory=list)


@dataclass
class ParsedDocument:
    parser_version: str
    file_name: str
    file_path: str
    file_size_bytes: int
    sha256: str
    page_count: int
    metadata: dict[str, Any]
    pages: list[ParsedPage]
    body_font_size: float
    repeated_header_footer_patterns: list[str]

    @property
    def scanned_page_count(self) -> int:
        return sum(page.quality.is_scanned for page in self.pages)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParserConfig:
    """Native PDF parsing and asset export settings."""

    min_text_chars: int = 40
    asset_dpi: int = 220
