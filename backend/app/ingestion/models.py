"""Typed intermediate document, page, block and parser configuration records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .parsing.images import ImageAsset
from .parsing.tables import NativeTable


@dataclass
class TextBlock:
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
    # Source line coordinates help split a PyMuPDF block without inventing page positions.
    source_lines: list[dict[str, Any]] = field(default_factory=list)
    # Optional semantic heading level used by the downstream Chunker.
    section_level: int | None = None
    # Last page ended in the same paragraph (per-source page provenance retained).
    continued_from_previous_page: bool = False

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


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

    # Routing and exported asset metadata.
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


@dataclass
class RouteDecision:
    page_num: int
    route: str
    complexity_score: int
    reasons: list[str]
