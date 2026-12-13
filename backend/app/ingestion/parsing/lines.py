"""Visual lines and page layout metrics used during PDF interpretation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class VisualLine:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    char_count: int
    max_font_size: float
    median_font_size: float
    bold_ratio: float
    raw_block_index: int = 0
    role: str = "body"
    column: str = "full"
    region_index: int = -1
    section_level: int | None = None
    in_table: bool = False
    is_toc_entry: bool = False
    source_lines: list[dict[str, Any]] = field(default_factory=list)

    @property
    def width(self) -> float:
        return max(self.x1 - self.x0, 0.0)

    @property
    def height(self) -> float:
        return max(self.y1 - self.y0, 0.0)

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2.0


@dataclass
class DocProfile:
    body_font_size: float
    median_line_gap: float
    repeated_chrome: set[str]
    toc_by_page: dict[int, list[tuple[int, str]]]
