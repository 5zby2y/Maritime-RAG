from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import argparse
import json
import logging
import re
import statistics
from time import perf_counter
from collections import Counter
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from threading import Lock, Thread
from typing import Any, Iterable

import pymupdf

from src.ingestion.image_ocr_paddle import (
    OCRConfig,
    OCRResult,
    PaddleOCREngine,
    is_ocr_result_acceptable,
    printable_ratio as _printable_ratio,
)
from src.ingestion.native_tables import NativeTable, extract_native_tables
from src.ingestion.image_assets import ImageAsset, export_document_assets, asset_insertions, image_markdown
from src.common.file_utils import sha256_file


PARSER_VERSION = "9.9.0-structure"
logger = logging.getLogger("maritime_rag.pdf_parser")


# ============================================================
# 数据结构
# ============================================================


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
    needs_ocr: bool


@dataclass
class ParsedPage:
    page_num: int
    width: float
    height: float
    layout: str
    text: str
    blocks: list[TextBlock]
    regions: list[LayoutRegion]
    ocr_results: list[OCRResult]
    quality: PageQuality
    error: str | None = None

    # Routing and exported asset metadata.
    route: str = "pymupdf"
    complexity_score: int = 0
    route_reasons: list[str] = field(default_factory=list)
    ocr_confidence: float | None = None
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
    def ocr_candidate_count(self) -> int:
        return sum(page.quality.needs_ocr for page in self.pages)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ============================================================
# 正则 / 常量
# ============================================================

_MULTI_SPACE_RE = re.compile(r"[ \t\u00A0\u3000]+")
_MANY_BLANK_LINES_RE = re.compile(r"\n{3,}")
_PAGE_NUM_RE = re.compile(r"\b\d+\b")
_ONLY_PAGE_RE = re.compile(
    r"(?:\d{1,3}|page\s+\d{1,4}(?:\s+of\s+\d{1,4})?|p\.\s*\d{1,4}|"
    r"\d{1,4}\s*/\s*\d{1,4}|-\s*\d{1,4}\s*-|第\s*\d{1,4}\s*页|[ivxlcdm]{2,8})",
    re.I,
)

_NUMBERED_HEADING_RE = re.compile(
    r"""^\s*
    (?:
        \(\d+(?:\.\d+)*\) |
        \d+(?:\.\d+)+\.? |
        \d+\.
    )
    \s*
    [^\W\d_].*
    $""",
    re.X,
)

_CAPTION_RE = re.compile(
    r"^(?:figure|fig\.?|table|tab\.?)\s+\d+(?:[.-]\d+)*(?:[a-z](?![a-z]))?(?=$|[\s.:：、])"
    r"|^(?:图|表)\s*\d+(?:[.-]\d+)*",
    re.I,
)

_SPECIAL_HEADINGS = {
    "abstract",
    "articleinfo",
    "keywords",
    "introduction",
    "methods",
    "method",
    "methodology",
    "materialsandmethods",
    "results",
    "discussion",
    "conclusions",
    "conclusion",
    "references",
    "acknowledgements",
    "acknowledgments",
    "funding",
    "dataavailability",
    "datavailability",
}

_MATH_SYMBOLS = set("=+-−×÷±∑∏√∞∈∉≤≥≈≠→←↔∂∫∆∇|")

_MATH_FRAGMENT_ALLOWED_RE = re.compile(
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
    re.X,
)


# ============================================================
# 文本工具
# ============================================================


def normalize_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")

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


def _safe_ratio(
    numerator: float,
    denominator: float,
) -> float:
    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


def _replacement_ratio(text: str) -> float:
    if not text:
        return 0.0

    return _safe_ratio(
        text.count("\ufffd"),
        len(text),
    )


def _normalize_repeated_pattern(text: str) -> str:
    text = normalize_text(text).lower().replace("\n", " ")
    text = _PAGE_NUM_RE.sub("<num>", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()

    return text


def _compact_letters(text: str) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "",
        text.lower(),
    )


def _normalize_title_for_match(text: str) -> str:
    return " ".join("".join(char if char.isalnum() else " " for char in text.casefold()).split())


def _looks_like_page_number(text: str) -> bool:
    return _ONLY_PAGE_RE.fullmatch(text.strip()) is not None


def _looks_like_caption(text: str) -> bool:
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
        re.I,
    ):
        return False
    if re.match(r"^(?:的|所示|中(?:的|所示|显示|表明)|显示|表明)", remainder):
        return False
    return True


def _alphabetic_ratio(text: str) -> float:
    if not text:
        return 0.0

    visible = [char for char in text if not char.isspace()]

    if not visible:
        return 0.0

    alpha = sum(char.isalpha() for char in visible)

    return alpha / len(visible)


def _math_score(text: str) -> float:
    stripped = text.strip()

    if not stripped:
        return 0.0

    math_chars = sum(char in _MATH_SYMBOLS for char in stripped)

    digits = sum(char.isdigit() for char in stripped)

    alpha = sum(char.isalpha() for char in stripped)

    score = 2.0 * math_chars + 0.3 * digits - 0.15 * alpha

    return score / max(len(stripped), 1)


# ============================================================
# PDF 原始结构提取
# ============================================================


def _extract_metadata(
    document: pymupdf.Document,
) -> dict[str, Any]:
    raw = document.metadata or {}

    return {
        "title": raw.get("title") or None,
        "author": raw.get("author") or None,
        "subject": raw.get("subject") or None,
        "keywords": raw.get("keywords") or None,
        "creator": raw.get("creator") or None,
        "producer": raw.get("producer") or None,
        "creation_date": raw.get("creationDate") or None,
        "modification_date": raw.get("modDate") or None,
        "format": raw.get("format") or None,
        "encryption": raw.get("encryption") or None,
    }


def _extract_text_blocks(
    page: pymupdf.Page,
) -> list[TextBlock]:
    raw = page.get_text(
        "dict",
        sort=False,
    )

    blocks: list[TextBlock] = []
    block_index = 0

    for raw_block in raw.get("blocks", []):
        if raw_block.get("type") != 0:
            continue

        bbox = raw_block.get("bbox")

        if not bbox:
            continue

        line_texts: list[str] = []
        source_lines: list[dict[str, Any]] = []
        font_sizes: list[float] = []

        bold_chars = 0
        total_chars = 0

        for line in raw_block.get("lines", []):
            span_texts: list[str] = []

            for span in line.get("spans", []):
                text = span.get("text", "")

                if not text:
                    continue

                span_texts.append(text)

                chars = max(
                    1,
                    len(text.strip()),
                )

                total_chars += chars

                size = float(span.get("size", 0.0) or 0.0)

                if size > 0:
                    font_sizes.extend([size] * chars)

                font_name = str(span.get("font", "")).lower()

                flags = int(span.get("flags", 0) or 0)

                if "bold" in font_name or bool(flags & 16):
                    bold_chars += chars

            line_text = "".join(span_texts).strip()

            if line_text:
                line_texts.append(line_text)
                bbox_line = line.get("bbox") or raw_block.get("bbox")
                if bbox_line:
                    source_lines.append({
                        "text": line_text,
                        "bbox": [round(float(v), 2) for v in bbox_line],
                    })

        text = normalize_text("\n".join(line_texts))

        if not text:
            continue

        x0, y0, x1, y1 = map(
            float,
            bbox,
        )

        blocks.append(
            TextBlock(
                block_index=block_index,
                x0=round(x0, 2),
                y0=round(y0, 2),
                x1=round(x1, 2),
                y1=round(y1, 2),
                text=text,
                char_count=len(text),
                max_font_size=round(
                    max(font_sizes) if font_sizes else 0.0,
                    2,
                ),
                median_font_size=round(
                    statistics.median(font_sizes) if font_sizes else 0.0,
                    2,
                ),
                bold_ratio=round(
                    _safe_ratio(
                        bold_chars,
                        total_chars,
                    ),
                    3,
                ),
                source_lines=source_lines,
            )
        )

        block_index += 1

    return blocks


def _image_stats(
    page: pymupdf.Page,
) -> tuple[int, float]:
    page_area = max(
        page.rect.width * page.rect.height,
        1.0,
    )

    try:
        infos = page.get_image_info(
            hashes=False,
            xrefs=False,
        )

    except Exception:
        logger.exception(
            "获取图片信息失败: page=%s",
            page.number + 1,
        )

        return 0, 0.0

    total_area = 0.0

    for info in infos:
        bbox = info.get("bbox")

        if not bbox:
            continue

        rect = pymupdf.Rect(bbox)

        if rect.width > 0 and rect.height > 0:
            total_area += rect.width * rect.height

    return (
        len(infos),
        round(
            min(total_area / page_area, 1.0),
            4,
        ),
    )


# ============================================================
# 文档级统计 / 页眉页脚
# ============================================================


def _estimate_body_font_size(
    all_blocks: list[list[TextBlock]],
) -> float:
    weighted_sizes: list[float] = []

    for blocks in all_blocks:
        for block in blocks:
            if block.median_font_size <= 0:
                continue

            repeat = min(
                max(block.char_count // 20, 1),
                50,
            )

            weighted_sizes.extend([block.median_font_size] * repeat)

    if not weighted_sizes:
        return 0.0

    return round(
        statistics.median(weighted_sizes),
        2,
    )


def _find_repeated_header_footer_patterns(
    pages_blocks: list[list[TextBlock]],
    page_heights: list[float],
    min_page_fraction: float = 0.30,
) -> set[str]:
    counter: Counter[str] = Counter()
    page_count = len(pages_blocks)

    for blocks, page_height in zip(
        pages_blocks,
        page_heights,
    ):
        seen: set[str] = set()

        for block in blocks:
            center_y = block.center_y

            in_header = center_y <= page_height * 0.10

            in_footer = center_y >= page_height * 0.90

            if not (in_header or in_footer):
                continue

            normalized = _normalize_repeated_pattern(block.text)

            if len(normalized) >= 3:
                seen.add(normalized)

        for pattern in seen:
            counter[pattern] += 1

    threshold = max(
        3,
        int(page_count * min_page_fraction),
    )

    return {pattern for pattern, count in counter.items() if count >= threshold}


def _mark_headers_footers(
    blocks: list[TextBlock],
    *,
    page_height: float,
    repeated_patterns: set[str],
) -> None:
    for block in blocks:
        normalized = _normalize_repeated_pattern(block.text)

        if normalized in repeated_patterns:
            if block.center_y <= page_height * 0.10:
                block.role = "header"

            elif block.center_y >= page_height * 0.90:
                block.role = "footer"

        elif block.center_y >= page_height * 0.90 and _looks_like_page_number(block.text):
            block.role = "footer"


# ============================================================
# 语义角色识别
# ============================================================


def _is_metadata_title_match(
    block_text: str,
    metadata_title: str | None,
) -> bool:
    if not metadata_title:
        return False

    a = _normalize_title_for_match(block_text)

    b = _normalize_title_for_match(metadata_title)

    if not a or not b:
        return False

    if len(a) < 20 and not (len(a) >= 4 and any("\u4e00" <= c <= "\u9fff" for c in a)):
        return False

    if a in b and len(a) >= len(b) * 0.55:
        return True

    if b in a and len(b) >= len(a) * 0.55:
        return True

    ratio = SequenceMatcher(
        None,
        a,
        b,
    ).ratio()

    return ratio >= 0.72


def _looks_like_numbered_heading(
    text: str,
) -> bool:
    stripped = text.strip().replace("\n", " ")

    if not _NUMBERED_HEADING_RE.match(stripped):
        return False

    if _alphabetic_ratio(stripped) < 0.45:
        return False

    if len(stripped) > 220:
        return False

    return True


def _looks_like_special_heading(
    text: str,
) -> bool:
    compact = _compact_letters(text)

    return compact in _SPECIAL_HEADINGS


def _mark_roles(
    blocks: list[TextBlock],
    *,
    body_font_size: float,
    page_num: int,
    metadata_title: str | None,
) -> None:
    for block in blocks:
        if block.role in {
            "header",
            "footer",
        }:
            continue

        text = block.text.strip()

        if not text:
            continue

        # 1. 真正论文标题优先使用 metadata
        if page_num == 1 and _is_metadata_title_match(
            text,
            metadata_title,
        ):
            block.role = "title"
            continue

        # 2. 图题 / 表题
        if _looks_like_caption(text):
            block.role = "caption"
            continue

        # 3. 编号章节标题
        if _looks_like_numbered_heading(text):
            block.role = "heading"
            continue

        # 4. 常见无编号章节标题
        if _looks_like_special_heading(text):
            block.role = "heading"
            continue

        # 5. 明确公式块
        if (
            len(text) <= 180
            and _math_score(text) >= 0.06
            and ("=" in text or any(char in text for char in "∑∏∫√"))
        ):
            block.role = "equation"
            continue

        # 6. 字号 / 粗体标题
        if (
            body_font_size > 0
            and len(text) <= 180
            and "\n" not in text
            and (block.max_font_size >= body_font_size * 1.18 or block.bold_ratio >= 0.72)
        ):
            if page_num == 1 and block.max_font_size >= body_font_size * 1.55:
                block.role = "masthead"
            else:
                block.role = "heading"

            continue

        block.role = "body"


# ============================================================
# Region 切分
# ============================================================


def _segment_vertical_regions(
    blocks: list[TextBlock],
    *,
    body_font_size: float,
) -> list[list[TextBlock]]:
    useful = sorted(
        [
            block
            for block in blocks
            if block.role
            not in {
                "header",
                "footer",
            }
        ],
        key=lambda block: (
            block.y0,
            block.x0,
        ),
    )

    if not useful:
        return []

    gap_threshold = max(
        12.0,
        body_font_size * 1.55,
    )

    regions: list[list[TextBlock]] = []

    current = [useful[0]]

    current_bottom = useful[0].y1

    for block in useful[1:]:
        gap = block.y0 - current_bottom

        if gap > gap_threshold:
            regions.append(current)

            current = [block]

            current_bottom = block.y1

        else:
            current.append(block)

            current_bottom = max(
                current_bottom,
                block.y1,
            )

    regions.append(current)

    return regions


# ============================================================
# Dense 双栏 gutter
# ============================================================


def _infer_dense_region_gutter(
    blocks: list[TextBlock],
    *,
    page_width: float,
) -> tuple[float, float] | None:
    candidates = [
        block for block in blocks if (block.width < page_width * 0.72 and block.char_count >= 3)
    ]

    if len(candidates) < 4:
        return None

    central_min = page_width * 0.20

    central_max = page_width * 0.80

    edges = sorted(
        set(
            [
                central_min,
                central_max,
            ]
            + [
                max(
                    central_min,
                    min(
                        central_max,
                        block.x0,
                    ),
                )
                for block in candidates
            ]
            + [
                max(
                    central_min,
                    min(
                        central_max,
                        block.x1,
                    ),
                )
                for block in candidates
            ]
        )
    )

    best_gap = None
    best_score = -1.0

    for left_edge, right_edge in zip(
        edges,
        edges[1:],
    ):
        if right_edge <= left_edge:
            continue

        midpoint = (left_edge + right_edge) / 2.0

        covered = any(block.x0 < midpoint < block.x1 for block in candidates)

        if covered:
            continue

        gap_width = right_edge - left_edge

        if gap_width < max(
            8.0,
            page_width * 0.012,
        ):
            continue

        left_blocks = [block for block in candidates if block.x1 <= right_edge]

        right_blocks = [block for block in candidates if block.x0 >= left_edge]

        if len(left_blocks) < 2 or len(right_blocks) < 2:
            continue

        left_chars = sum(block.char_count for block in left_blocks)

        right_chars = sum(block.char_count for block in right_blocks)

        if left_chars < 35 or right_chars < 35:
            continue

        balance = min(left_chars, right_chars) / max(left_chars, right_chars)

        score = gap_width + 12.0 * balance

        if score > best_score:
            best_score = score

            best_gap = (
                left_edge,
                right_edge,
            )

    return best_gap


# ============================================================
# Sparse 双栏 fallback + 图片页保护
# ============================================================


def _vertical_overlap_ratio(
    a: TextBlock,
    b: TextBlock,
) -> float:
    overlap = max(
        0.0,
        min(a.y1, b.y1) - max(a.y0, b.y0),
    )

    minimum_height = max(
        min(a.height, b.height),
        1.0,
    )

    return overlap / minimum_height


def _infer_sparse_region_gutter(
    blocks: list[TextBlock],
    *,
    page_width: float,
    image_area_ratio: float,
) -> tuple[
    tuple[float, float] | None,
    str | None,
]:
    """
    稀疏双栏 fallback。

    普通页：
      - 左右各至少一个较长正文块
      - 中央有明显 gutter
      - Y 方向有明显重叠

    高图片占比页：
      - 判定更严格
      - 避免“大图 + 零散文字”误判成双栏正文
    """

    high_image_page = image_area_ratio >= 0.35

    min_chars = 120 if high_image_page else 60

    min_overlap = 0.60 if high_image_page else 0.35

    min_column_width_ratio = 0.22 if high_image_page else 0.18

    text_blocks = [
        block
        for block in blocks
        if (
            block.role
            not in {
                "header",
                "footer",
                "masthead",
                "title",
                "caption",
            }
            and block.char_count >= min_chars
        )
    ]

    if len(text_blocks) < 2:
        return (
            None,
            None,
        )

    min_gap = max(
        10.0,
        page_width * 0.018,
    )

    min_column_width = page_width * min_column_width_ratio

    central_min = page_width * 0.20

    central_max = page_width * 0.80

    best_pair = None
    best_score = -1.0

    for i, first in enumerate(text_blocks):
        for second in text_blocks[i + 1 :]:
            if first.x0 <= second.x0:
                left = first
                right = second

            else:
                left = second
                right = first

            gap = right.x0 - left.x1

            if gap < min_gap:
                continue

            if left.width < min_column_width or right.width < min_column_width:
                continue

            gutter_mid = (left.x1 + right.x0) / 2.0

            if not (central_min <= gutter_mid <= central_max):
                continue

            overlap_ratio = _vertical_overlap_ratio(
                left,
                right,
            )

            if overlap_ratio < min_overlap:
                continue

            width_balance = min(
                left.width,
                right.width,
            ) / max(
                left.width,
                right.width,
            )

            char_balance = min(
                left.char_count,
                right.char_count,
            ) / max(
                left.char_count,
                right.char_count,
            )

            # 高图像页再额外要求较好的左右列宽平衡
            if high_image_page and width_balance < 0.70:
                continue

            score = gap + 20.0 * overlap_ratio + 8.0 * width_balance + 4.0 * char_balance

            if score > best_score:
                best_score = score

                best_pair = (
                    left,
                    right,
                )

    if best_pair is None:
        return (
            None,
            None,
        )

    left, right = best_pair

    source = "sparse_guarded" if high_image_page else "sparse"

    return (
        (
            left.x1,
            right.x0,
        ),
        source,
    )


def _infer_region_gutter(
    blocks: list[TextBlock],
    *,
    page_width: float,
    image_area_ratio: float,
) -> tuple[
    tuple[float, float] | None,
    str | None,
]:
    dense = _infer_dense_region_gutter(
        blocks,
        page_width=page_width,
    )

    if dense is not None:
        return (
            dense,
            "dense",
        )

    return _infer_sparse_region_gutter(
        blocks,
        page_width=page_width,
        image_area_ratio=(image_area_ratio),
    )


# ============================================================
# Region 列分配 / 阅读顺序
# ============================================================


def _assign_region_columns(
    blocks: list[TextBlock],
    *,
    gutter: tuple[
        float,
        float,
    ]
    | None,
    region_index: int,
) -> None:
    for block in blocks:
        block.region_index = region_index

        if gutter is None:
            block.column = "full"
            continue

        gutter_x0, gutter_x1 = gutter

        crosses_gutter = block.x0 < gutter_x0 and block.x1 > gutter_x1

        if crosses_gutter:
            block.column = "full"

        elif block.x1 <= gutter_x1:
            block.column = "left"

        elif block.x0 >= gutter_x0:
            block.column = "right"

        else:
            gutter_mid = (gutter_x0 + gutter_x1) / 2.0

            block.column = "left" if block.center_x < gutter_mid else "right"


def _order_column_band(
    blocks: Iterable[TextBlock],
) -> list[TextBlock]:
    blocks = list(blocks)

    left = sorted(
        [block for block in blocks if block.column == "left"],
        key=lambda block: (
            block.y0,
            block.x0,
        ),
    )

    right = sorted(
        [block for block in blocks if block.column == "right"],
        key=lambda block: (
            block.y0,
            block.x0,
        ),
    )

    return left + right


def _order_two_column_region(
    blocks: list[TextBlock],
) -> list[TextBlock]:
    full_blocks = sorted(
        [block for block in blocks if block.column == "full"],
        key=lambda block: (
            block.y0,
            block.x0,
        ),
    )

    column_blocks = [
        block
        for block in blocks
        if block.column
        in {
            "left",
            "right",
        }
    ]

    if not full_blocks:
        return _order_column_band(column_blocks)

    ordered: list[TextBlock] = []

    consumed: set[int] = set()

    band_top = float("-inf")

    for anchor in full_blocks:
        band = []

        for block in column_blocks:
            if id(block) in consumed:
                continue

            if band_top <= block.center_y < anchor.center_y:
                band.append(block)

                consumed.add(id(block))

        ordered.extend(_order_column_band(band))

        ordered.append(anchor)

        band_top = anchor.center_y

    tail = [block for block in column_blocks if id(block) not in consumed]

    ordered.extend(_order_column_band(tail))

    ordered_ids = {id(block) for block in ordered}

    missing = [block for block in blocks if id(block) not in ordered_ids]

    ordered.extend(
        sorted(
            missing,
            key=lambda block: (
                block.y0,
                block.x0,
            ),
        )
    )

    return ordered


def _analyze_and_order_regions(
    blocks: list[TextBlock],
    *,
    page_width: float,
    body_font_size: float,
    image_area_ratio: float,
) -> tuple[
    list[TextBlock],
    list[LayoutRegion],
    str,
]:
    raw_regions = _segment_vertical_regions(
        blocks,
        body_font_size=(body_font_size),
    )

    ordered_page: list[TextBlock] = []

    regions: list[LayoutRegion] = []

    layouts_seen: set[str] = set()

    for (
        region_index,
        region_blocks,
    ) in enumerate(raw_regions):
        (
            gutter,
            gutter_source,
        ) = _infer_region_gutter(
            region_blocks,
            page_width=(page_width),
            image_area_ratio=(image_area_ratio),
        )

        region_layout = "two_column" if gutter is not None else "single_column"

        layouts_seen.add(region_layout)

        _assign_region_columns(
            region_blocks,
            gutter=gutter,
            region_index=(region_index),
        )

        if region_layout == "two_column":
            ordered_region = _order_two_column_region(region_blocks)

        else:
            ordered_region = sorted(
                region_blocks,
                key=lambda block: (
                    block.y0,
                    block.x0,
                ),
            )

        ordered_page.extend(ordered_region)

        region_y0 = min(block.y0 for block in region_blocks)

        region_y1 = max(block.y1 for block in region_blocks)

        regions.append(
            LayoutRegion(
                region_index=(region_index),
                y0=round(
                    region_y0,
                    2,
                ),
                y1=round(
                    region_y1,
                    2,
                ),
                layout=(region_layout),
                gutter_x0=(
                    round(
                        gutter[0],
                        2,
                    )
                    if gutter
                    else None
                ),
                gutter_x1=(
                    round(
                        gutter[1],
                        2,
                    )
                    if gutter
                    else None
                ),
                gutter_source=(gutter_source),
                block_count=len(region_blocks),
            )
        )

    if not layouts_seen:
        page_layout = "single_column"

    elif layouts_seen == {"single_column"}:
        page_layout = "single_column"

    elif layouts_seen == {"two_column"}:
        page_layout = "two_column"

    else:
        page_layout = "mixed"

    return (
        ordered_page,
        regions,
        page_layout,
    )


# ============================================================
# V6：更严格的公式碎片识别 / 合并
# ============================================================


def _looks_like_math_fragment(
    block: TextBlock,
) -> bool:
    """
    判断一个 block 是否真的是数学碎片。

    目标：
    - 接受：∑、i=1、p(s|rk)、rk∈Rk、P(Ai|...)
    - 拒绝：The joint probability of multiple variables is
    """

    if block.role in {
        "heading",
        "title",
        "caption",
        "masthead",
        "header",
        "footer",
    }:
        return False

    text = block.text.replace("\n", " ").strip()

    if not text:
        return False

    # Standalone enumerators and ordinary measurement text are NOT equations.
    # E.g. Annex II's `1.` must be joined with `通则`, not isolated as a formula.
    if re.fullmatch(r"(?:[1-9]\d?[.．、]|[（(][a-zA-ZivxIVX0-9]+[）)])", text):
        return False
    if re.match(r"^\d+(?:\.\d+)?\s*(?:米|毫米|厘米|海里|吨|km|mm|cm)\b", text, re.I):
        return False

    if len(text) > 140:
        return False

    if len(re.findall(r"[A-Za-z]{3,}", text)) >= 3:
        return False

    if not _MATH_FRAGMENT_ALLOWED_RE.match(text):
        return False

    # 明确数学符号
    if any(char in text for char in ("=∑∏∫√∞∈∉≤≥≈≠±×÷")):
        return True

    # 函数式 / 概率式，如 p(s|rk), P(Ai|Pa(Ai))
    if re.search(
        r"\b[A-Za-z]{1,4}\s*\([^)]{1,60}\)",
        text,
    ):
        return True

    # 极短变量 / 下标碎片，如 i=1 已被上面捕捉；
    # s, rk 单独出现时需要同时具备很低 prose 特征
    if len(text) <= 18 and _alphabetic_ratio(text) <= 0.70:
        return True

    # 整体数学评分较高
    if _math_score(text) >= 0.04 and _alphabetic_ratio(text) < 0.65:
        return True

    return False


def _blocks_vertically_close(
    a: TextBlock,
    b: TextBlock,
    *,
    max_gap: float,
) -> bool:
    # 有 Y 重叠
    if a.y1 >= b.y0 and b.y1 >= a.y0:
        return True

    gap = max(
        0.0,
        b.y0 - a.y1,
        a.y0 - b.y1,
    )

    return gap <= max_gap


def _merge_math_cluster(
    cluster: list[TextBlock],
) -> TextBlock:
    # Put an overlapping left-hand expression before its right-hand cases.
    # Keep vertical stacks as separate lines rather than inventing LaTeX.
    spatial = sorted(cluster, key=lambda block: (block.y0, block.x0))
    if len(cluster) == 2:
        left, right = sorted(cluster, key=lambda block: block.x0)
        if left.x1 <= right.x0 + 5 and _vertical_overlap_ratio(left, right) > 0:
            spatial = [left, right]
    merged_text = normalize_text("\n".join(block.text for block in spatial))

    font_values = [block.median_font_size for block in cluster if block.median_font_size > 0]

    return TextBlock(
        block_index=min(block.block_index for block in cluster),
        x0=round(
            min(block.x0 for block in cluster),
            2,
        ),
        y0=round(
            min(block.y0 for block in cluster),
            2,
        ),
        x1=round(
            max(block.x1 for block in cluster),
            2,
        ),
        y1=round(
            max(block.y1 for block in cluster),
            2,
        ),
        text=merged_text,
        char_count=len(merged_text),
        max_font_size=max(block.max_font_size for block in cluster),
        median_font_size=round(
            statistics.median(font_values) if font_values else 0.0,
            2,
        ),
        bold_ratio=round(
            statistics.mean(block.bold_ratio for block in cluster),
            3,
        ),
        role="equation",
        column=cluster[0].column,
        region_index=(cluster[0].region_index),
    )


def _merge_equation_fragments(
    ordered_blocks: list[TextBlock],
    *,
    body_font_size: float,
) -> list[TextBlock]:
    """
    V6 公式合并原则：

    1. 只合并真正数学碎片；
    2. 普通英文解释句绝不吸入公式；
    3. 支持从“公式碎片”本身启动 cluster，
       不要求第一个 block 已被 role=equation；
    4. 只在相同 region + column 内合并。
    """

    if not ordered_blocks:
        return []

    max_gap = max(
        3.5,
        body_font_size * 0.85,
    )

    result: list[TextBlock] = []

    index = 0

    while index < len(ordered_blocks):
        current = ordered_blocks[index]

        if not _looks_like_math_fragment(current):
            result.append(current)

            index += 1
            continue

        cluster = [current]

        last = current
        next_index = index + 1

        while next_index < len(ordered_blocks):
            candidate = ordered_blocks[next_index]

            if candidate.region_index != current.region_index or candidate.column != current.column:
                break

            if not _looks_like_math_fragment(candidate):
                break

            if not _blocks_vertically_close(
                last,
                candidate,
                max_gap=max_gap,
            ):
                break

            cluster.append(candidate)

            last = candidate
            next_index += 1

        if len(cluster) == 1:
            current.role = "equation"

            result.append(current)

        else:
            result.append(_merge_math_cluster(cluster))

        index = next_index

    return result


# ============================================================
# 页面质量
# ============================================================


def _evaluate_quality(
    *,
    text: str,
    block_count: int,
    image_count: int,
    image_area_ratio: float,
    min_text_chars: int,
) -> PageQuality:
    text_length = len(text)

    printable_ratio = _printable_ratio(text)

    replacement_ratio = _replacement_ratio(text)

    if text_length == 0:
        # Scans often sit inside large white margins (e.g. 45% coverage).
        # With no native text, a meaningful image is sufficient OCR evidence.
        if image_count > 0 and image_area_ratio >= 0.05:
            status = "likely_scanned"
            needs_ocr = True

        else:
            status = "low_text"
            needs_ocr = False

    elif replacement_ratio >= 0.02:
        status = "suspicious"
        needs_ocr = True

    elif text_length < min_text_chars:
        if image_count > 0 and image_area_ratio >= 0.20:
            status = "likely_scanned"
            needs_ocr = True

        else:
            status = "low_text"
            needs_ocr = False

    else:
        status = "ok"
        needs_ocr = False

    return PageQuality(
        status=status,
        text_length=text_length,
        text_block_count=block_count,
        image_count=image_count,
        image_area_ratio=(image_area_ratio),
        printable_ratio=round(
            printable_ratio,
            4,
        ),
        replacement_char_ratio=round(
            replacement_ratio,
            4,
        ),
        needs_ocr=needs_ocr,
    )


# ============================================================
# 主解析
# ============================================================


def parse_pdf(pdf_path: str | Path, *, min_text_chars: int = 40) -> ParsedDocument:
    """Extract native text and reading order; OCR is handled only by the router."""
    started_at = perf_counter()
    path = Path(pdf_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF 不存在: {path}")
    if not path.is_file():
        raise ValueError(f"路径不是文件: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"不是 PDF 文件: {path.name}")
    file_hash = sha256_file(path)
    logger.info("开始解析: %s", path)
    try:
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                raise RuntimeError("PDF 已加密，暂不处理加密 PDF。")
            metadata = _extract_metadata(pdf)
            raw_blocks_by_page = []
            page_sizes = []
            image_stats_by_page = []
            for page in pdf:
                try:
                    blocks = _extract_text_blocks(page)
                except Exception:
                    logger.exception("提取文本块失败: page=%s", page.number + 1)
                    blocks = []
                raw_blocks_by_page.append(blocks)
                page_sizes.append((float(page.rect.width), float(page.rect.height)))
                image_stats_by_page.append(_image_stats(page))
            body_font_size = _estimate_body_font_size(raw_blocks_by_page)
            repeated_patterns = _find_repeated_header_footer_patterns(
                raw_blocks_by_page,
                [height for _, height in page_sizes],
            )
            parsed_pages = []
            for index, blocks in enumerate(raw_blocks_by_page):
                width, height = page_sizes[index]
                image_count, image_area_ratio = image_stats_by_page[index]
                try:
                    _mark_headers_footers(
                        blocks, page_height=height, repeated_patterns=repeated_patterns
                    )
                    _mark_roles(
                        blocks,
                        body_font_size=body_font_size,
                        page_num=index + 1,
                        metadata_title=metadata.get("title"),
                    )
                    ordered_blocks, regions, layout = _analyze_and_order_regions(
                        blocks,
                        page_width=width,
                        body_font_size=body_font_size,
                        image_area_ratio=image_area_ratio,
                    )
                    ordered_blocks = _merge_equation_fragments(
                        ordered_blocks, body_font_size=body_font_size
                    )
                    text = normalize_text(
                        "\n\n".join(b.text for b in ordered_blocks if b.text.strip())
                    )
                    quality = _evaluate_quality(
                        text=text,
                        block_count=len(ordered_blocks),
                        image_count=image_count,
                        image_area_ratio=image_area_ratio,
                        min_text_chars=min_text_chars,
                    )
                    parsed_pages.append(
                        ParsedPage(
                            page_num=index + 1,
                            width=round(width, 2),
                            height=round(height, 2),
                            layout=layout,
                            text=text,
                            blocks=ordered_blocks,
                            regions=regions,
                            ocr_results=[],
                            quality=quality,
                        )
                    )
                except Exception as exc:
                    logger.exception("页面后处理失败: page=%s", index + 1)
                    parsed_pages.append(
                        ParsedPage(
                            page_num=index + 1,
                            width=round(width, 2),
                            height=round(height, 2),
                            layout="unknown",
                            text="",
                            blocks=[],
                            regions=[],
                            ocr_results=[],
                            quality=PageQuality(
                                status="error",
                                text_length=0,
                                text_block_count=0,
                                image_count=image_count,
                                image_area_ratio=image_area_ratio,
                                printable_ratio=0.0,
                                replacement_char_ratio=0.0,
                                needs_ocr=False,
                            ),
                            error=str(exc),
                        )
                    )
            result = ParsedDocument(
                parser_version=PARSER_VERSION,
                file_name=path.name,
                file_path=str(path),
                file_size_bytes=path.stat().st_size,
                sha256=file_hash,
                page_count=len(pdf),
                metadata=metadata,
                pages=parsed_pages,
                body_font_size=body_font_size,
                repeated_header_footer_patterns=sorted(repeated_patterns),
            )
    except pymupdf.FileDataError as exc:
        raise RuntimeError(f"PDF 文件损坏或格式异常: {path}") from exc
    logger.info(
        "原生解析完成 | file=%s | pages=%s | OCR候选=%s | elapsed=%.3fs",
        result.file_name,
        result.page_count,
        result.ocr_candidate_count,
        perf_counter() - started_at,
    )
    return result


# ============================================================
# V9.4：PyMuPDF / PaddleOCR 智能路由 / OCR 单例复用 / Markdown
# ============================================================


@dataclass
class SmartRoutingConfig:
    """Routing policy for the final Maritime-RAG PDF ingestion pipeline."""

    min_text_chars: int = 40
    paddle_device: str = "gpu:0"
    paddle_warmup: bool = False
    paddle_local_only: bool = True
    paddle_model_root: str | Path | None = None
    paddle_detection_model: str = "PP-OCRv6_medium_det"
    paddle_recognition_model: str = "PP-OCRv6_medium_rec"
    paddle_recognition_batch_size: int | None = 1
    paddle_detection_limit_side_len: int = 960
    paddle_max_input_side: int = 1920
    paddle_accept_confidence: float = 50.0
    paddle_min_result_chars: int = 40

    ocr_language: str = "ch"
    ocr_dpi: int = 220
    ocr_min_confidence: float = 35.0


@dataclass
class RouteDecision:
    page_num: int
    route: str
    complexity_score: int
    reasons: list[str]
    confidence: float | None = None


class OCRManager:
    """One reusable model, optionally initialized and warmed in the background."""

    def __init__(self, config: SmartRoutingConfig | None = None) -> None:
        self.config = config or SmartRoutingConfig()
        self.ocr_config = OCRConfig(
            language=self.config.ocr_language,
            dpi=self.config.ocr_dpi,
            min_confidence=self.config.ocr_min_confidence,
        )
        self._paddle: PaddleOCREngine | None = None
        self._paddle_unavailable = False
        self.paddle_error: str | None = None
        self._initialization_lock = Lock()
        self._warmup_lock = Lock()
        self._warmup_thread: Thread | None = None

    def start_warmup(self) -> None:
        """Start once and return immediately; do not share PDF objects with workers."""
        with self._warmup_lock:
            if (
                self._warmup_thread is not None
                or self._paddle is not None
                or self._paddle_unavailable
            ):
                return
            logger.info("PaddleOCR 后台预热已启动，继续处理 PDF")
            self._warmup_thread = Thread(
                target=self._initialize_paddle,
                kwargs={"warmup": True},
                name="paddleocr-warmup",
                daemon=False,
            )
            self._warmup_thread.start()

    def wait_for_warmup(self) -> None:
        """Join before use or shutdown so model loading cannot outlive the batch."""
        with self._warmup_lock:
            worker = self._warmup_thread
        if worker is not None:
            worker.join()

    def get_paddle(self) -> PaddleOCREngine | None:
        with self._warmup_lock:
            worker = self._warmup_thread
        if worker is not None and worker.is_alive():
            logger.info("当前页面需要 OCR，等待后台预热完成")
        self.wait_for_warmup()
        return self._initialize_paddle()

    def _initialize_paddle(self, *, warmup: bool = False) -> PaddleOCREngine | None:
        with self._initialization_lock:
            if self._paddle is not None:
                return self._paddle
            if self._paddle_unavailable:
                return None

            started_at = perf_counter()
            logger.info("开始加载 PaddleOCR | mode=%s", "background" if warmup else "on_demand")
            try:
                engine = PaddleOCREngine(
                    self.ocr_config,
                    device=self.config.paddle_device,
                    engine="paddle",
                    detection_model=self.config.paddle_detection_model,
                    recognition_model=self.config.paddle_recognition_model,
                    recognition_batch_size=self.config.paddle_recognition_batch_size,
                    detection_limit_side_len=self.config.paddle_detection_limit_side_len,
                    max_input_side=self.config.paddle_max_input_side,
                    local_only=self.config.paddle_local_only,
                    model_root=self.config.paddle_model_root,
                )
            except Exception as exc:
                self._paddle_unavailable = True
                self.paddle_error = str(exc)
                logger.exception("PaddleOCR 初始化失败，后续不再重复初始化")
                return None

            if warmup:
                try:
                    engine.warmup()
                except Exception:
                    # A probe failure need not make a loaded model unavailable;
                    # real OCR keeps its existing error reporting and fallback.
                    logger.exception("PaddleOCR 试推理预热失败，已加载模型仍保留供实际页面使用")
            self._paddle = engine
            logger.info("PaddleOCR 单例就绪 | elapsed=%.3fs", perf_counter() - started_at)
            return self._paddle

    def close(self) -> None:
        self.wait_for_warmup()
        with self._initialization_lock:
            if self._paddle is not None:
                self._paddle.close()
                self._paddle = None
            self._paddle_unavailable = True


def _equation_count(page: ParsedPage) -> int:
    return sum(1 for block in page.blocks if block.role == "equation")


def evaluate_page_complexity(
    parsed_page: ParsedPage,
    *,
    detected_table_count: int | None = None,
) -> tuple[int, list[str]]:
    """Cheap page complexity score used before expensive OCR parsing."""

    score = 0
    reasons: list[str] = []

    if parsed_page.layout in {"two_column", "mixed"}:
        score += 1
        reasons.append(parsed_page.layout)

    image_ratio = parsed_page.quality.image_area_ratio
    if image_ratio >= 0.35:
        score += 1
        reasons.append("high_image_ratio")
    if image_ratio >= 0.55:
        score += 1
        reasons.append("image_dominant")

    image_count = parsed_page.quality.image_count
    if image_count >= 3:
        score += 1
        reasons.append(f"images={image_count}")

    region_count = len(parsed_page.regions)
    if region_count >= 4:
        score += 1
        reasons.append(f"regions={region_count}")

    tables = (
        detected_table_count if detected_table_count is not None else len(parsed_page.native_tables)
    )
    if tables > 0:
        score += 2
        reasons.append(f"tables={tables}")

    equations = _equation_count(parsed_page)
    if equations >= 2:
        score += 2
        reasons.append(f"equations={equations}")
    elif equations == 1:
        score += 1
        reasons.append("equation=1")

    if parsed_page.quality.status == "suspicious":
        score += 1
        reasons.append("suspicious_text_layer")

    return score, reasons


def _has_valid_native_text(page: ParsedPage, *, min_text_chars: int) -> bool:
    text = (page.text or "").strip()
    if len(text) < min_text_chars:
        return False
    if page.quality.status == "suspicious":
        return False
    return True


def _is_scanned_page(page: ParsedPage, *, min_text_chars: int) -> bool:
    quality = page.quality
    if quality.needs_ocr:
        return True
    return (
        quality.text_length < min_text_chars
        and quality.image_count > 0
        and quality.image_area_ratio >= 0.60
    )


def _refresh_page_quality(page: ParsedPage, *, min_text_chars: int) -> None:
    page.quality = _evaluate_quality(
        text=page.text,
        block_count=len(page.blocks),
        image_count=page.quality.image_count,
        image_area_ratio=page.quality.image_area_ratio,
        min_text_chars=min_text_chars,
    )


def _set_route(
    page: ParsedPage,
    *,
    route: str,
    complexity: int,
    reasons: list[str],
    confidence: float | None = None,
) -> RouteDecision:
    page.route = route
    page.complexity_score = complexity
    page.route_reasons = list(reasons)
    page.ocr_confidence = confidence
    return RouteDecision(
        page_num=page.page_num,
        route=route,
        complexity_score=complexity,
        reasons=list(reasons),
        confidence=confidence,
    )


def route_page_smart(
    manager: OCRManager,
    pdf_page: pymupdf.Page,
    parsed_page: ParsedPage,
) -> RouteDecision:
    """Route one page using only PyMuPDF + PaddleOCR.

    Digital PDFs always stay on the PyMuPDF path. Native tables are converted
    to Markdown when structure extraction succeeds; incomplete table structure
    falls back to the original native text instead of invoking another model.
    Scanned pages use one lazy, reusable PaddleOCR instance.
    """
    config = manager.config

    native_tables, detected_table_count = extract_native_tables(pdf_page)
    parsed_page.native_tables = native_tables

    complexity, reasons = evaluate_page_complexity(
        parsed_page,
        detected_table_count=detected_table_count,
    )

    if native_tables:
        reasons = reasons + [f"native_tables={len(native_tables)}"]
    failed_table_count = max(0, detected_table_count - len(native_tables))
    if failed_table_count:
        reasons = reasons + [f"table_structure_failed={failed_table_count}"]

    native_ok = _has_valid_native_text(
        parsed_page,
        min_text_chars=config.min_text_chars,
    )

    # 1) Digital PDF: keep the native PyMuPDF path.
    if native_ok:
        if detected_table_count > 0:
            if failed_table_count:
                logger.warning(
                    "表格检测到但部分结构化失败，保留 PyMuPDF 原始文本 | "
                    "page=%s | detected=%s | structured=%s",
                    parsed_page.page_num,
                    detected_table_count,
                    len(native_tables),
                )
                return _set_route(
                    parsed_page,
                    route=("pymupdf_table_fallback" if native_tables else "pymupdf_fallback"),
                    complexity=complexity,
                    reasons=reasons + ["keep_native_text"],
                )

            return _set_route(
                parsed_page,
                route="pymupdf_table",
                complexity=complexity,
                reasons=reasons + ["native_table_structure_ok"],
            )

        if complexity >= 5:
            reasons = reasons + ["complex_native_kept_pymupdf"]

        return _set_route(
            parsed_page,
            route="pymupdf",
            complexity=complexity,
            reasons=reasons,
        )

    # 2) Low-text non-scanned page: keep whatever PyMuPDF extracted.
    scanned = _is_scanned_page(
        parsed_page,
        min_text_chars=config.min_text_chars,
    )
    if not scanned:
        route = "pymupdf_table_fallback" if native_tables else "pymupdf"
        return _set_route(
            parsed_page,
            route=route,
            complexity=complexity,
            reasons=reasons + ["low_text_not_scanned"],
        )

    # 3) Scanned page: PaddleOCR only. The model is lazy and reused.
    paddle = manager.get_paddle()
    paddle_result: OCRResult | None = None

    if paddle is not None:
        started_at = perf_counter()
        try:
            paddle_result = paddle.ocr_full_page(pdf_page)
        except Exception:
            logger.exception(
                "PaddleOCR 页面识别失败 | page=%s",
                parsed_page.page_num,
            )
        logger.info(
            "PaddleOCR 页面处理完成 | page=%s | elapsed=%.3fs",
            parsed_page.page_num,
            perf_counter() - started_at,
        )

    if paddle_result is not None and is_ocr_result_acceptable(
        paddle_result,
        min_chars=config.paddle_min_result_chars,
        min_confidence=config.paddle_accept_confidence,
    ):
        parsed_page.text = paddle_result.text
        parsed_page.ocr_results = [paddle_result]
        parsed_page.native_tables = []
        _refresh_page_quality(
            parsed_page,
            min_text_chars=config.min_text_chars,
        )
        return _set_route(
            parsed_page,
            route="paddle",
            complexity=complexity,
            reasons=reasons + ["scanned", "paddle_quality_ok"],
            confidence=paddle_result.mean_confidence,
        )

    # Paddle produced text but quality gate failed: keep it and mark it.
    if paddle_result is not None and paddle_result.text.strip():
        parsed_page.text = paddle_result.text
        parsed_page.ocr_results = [paddle_result]
        parsed_page.native_tables = []
        _refresh_page_quality(
            parsed_page,
            min_text_chars=config.min_text_chars,
        )
        logger.warning(
            "PaddleOCR 结果质量较低，仍保留结果 | page=%s | confidence=%.2f",
            parsed_page.page_num,
            paddle_result.mean_confidence,
        )
        return _set_route(
            parsed_page,
            route="paddle_low_quality",
            complexity=complexity,
            reasons=reasons + ["scanned", "paddle_quality_low"],
            confidence=paddle_result.mean_confidence,
        )

    # OCR unavailable/failed. Preserve any tiny native text rather than delete it.
    if (parsed_page.text or "").strip():
        parsed_page.error = "扫描页 OCR 失败，仅保留少量原生文本：" + (
            manager.paddle_error or "未识别出文本"
        )
        return _set_route(
            parsed_page,
            route="pymupdf_fallback",
            complexity=complexity,
            reasons=reasons + ["scanned", "paddle_failed_keep_native_text"],
        )

    parsed_page.error = "扫描页 OCR 失败：" + (
        manager.paddle_error or "未识别出文本，请检查 PaddleOCR 日志"
    )
    parsed_page.quality.status = "ocr_failed"
    logger.error("页面未提取出内容 | page=%s | %s", parsed_page.page_num, parsed_page.error)
    return _set_route(
        parsed_page,
        route="failed",
        complexity=complexity,
        reasons=reasons + ["scanned", "paddle_failed"],
    )


def route_document_smart(
    document: ParsedDocument,
    pdf_path: str | Path,
    manager: OCRManager,
) -> list[RouteDecision]:
    decisions: list[RouteDecision] = []
    path = Path(pdf_path).expanduser().resolve()

    with pymupdf.open(path) as pdf:
        if len(pdf) != len(document.pages):
            raise RuntimeError("PDF 页数与初始解析结果不一致。")

        for index, parsed_page in enumerate(document.pages):
            decision = route_page_smart(
                manager,
                pdf[index],
                parsed_page,
            )
            decisions.append(decision)
            logger.info(
                "页面路由 | page=%s | route=%s | complexity=%s | reasons=%s",
                decision.page_num,
                decision.route,
                decision.complexity_score,
                ",".join(decision.reasons),
            )

    return decisions


def _yaml_escape(value: Any) -> str:
    text = str(value or "")
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").strip()


def _block_is_inside_table(
    block: TextBlock,
    table: NativeTable,
) -> bool:
    """Return True when a native text block belongs to a detected table.

    Captions are deliberately preserved because text-based table detection may
    include "Table N. ..." in the detected bbox.
    """

    if block.role == "caption":
        return False

    block_rect = pymupdf.Rect(block.x0, block.y0, block.x1, block.y1)
    table_rect = pymupdf.Rect(table.bbox)

    if table_rect.contains((block.center_x, block.center_y)):
        return True

    intersection = block_rect & table_rect
    if intersection.is_empty:
        return False

    block_area = max(float(block_rect.width * block_rect.height), 1.0)
    overlap_area = max(float(intersection.width * intersection.height), 0.0)
    return (overlap_area / block_area) >= 0.35


def _format_native_block_markdown(block: TextBlock) -> str:
    text = (block.text or "").strip()
    if not text:
        return ""

    role = block.role or "body"
    if role in {"header", "footer"}:
        return ""
    if role in {"title", "masthead"}:
        return f"## {text}"
    if role == "heading":
        level = block.section_level
        return f"{'#' * max(2, min(6, (level or 2) + 1))} {text}"
    if role == "caption":
        return f"*{text}*"

    # PyMuPDF equations are not guaranteed to be LaTeX. Preserve the source
    # text rather than wrapping it in $$ and pretending it is valid LaTeX.
    return text


def _native_page_to_markdown(page: ParsedPage) -> str:
    """Render native PDF content to Markdown with tables in reading order.

    ``page.blocks`` already contains the parser's region / two-column reading
    order. Keep that order and replace the first table-cell block encountered by
    one structured Markdown table. This avoids regressing two-column pages by
    globally sorting everything by Y coordinate.
    """

    parts: list[str] = []
    emitted_tables: set[int] = set()
    insertions = asset_insertions(page)

    for index, block in enumerate(page.blocks):
        parts.extend(image_markdown(asset) for asset in insertions.get(index, []))
        matching_tables = [
            table for table in page.native_tables if _block_is_inside_table(block, table)
        ]

        if matching_tables:
            for table in sorted(matching_tables, key=lambda item: item.table_index):
                if table.table_index not in emitted_tables:
                    parts.append(table.markdown)
                    emitted_tables.add(table.table_index)
            # Do not emit the flattened text block from inside the table.
            continue

        rendered = _format_native_block_markdown(block)
        if rendered:
            parts.append(rendered)

    parts.extend(image_markdown(asset) for asset in insertions.get(len(page.blocks), []))
    if not page.blocks and page.text:
        parts.append(page.text.strip())

    # Rare fallback: if PyMuPDF detected a table bbox but none of the extracted
    # text blocks intersected it, retain the table rather than losing data.
    for table in sorted(page.native_tables, key=lambda item: (item.bbox[1], item.bbox[0])):
        if table.table_index not in emitted_tables:
            parts.append(table.markdown)
            emitted_tables.add(table.table_index)

    markdown = "\n\n".join(part for part in parts if part.strip()).strip()
    return markdown or (page.text or "").strip()


def save_markdown(
    document: ParsedDocument,
    output_path: str | Path,
) -> None:
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    metadata = document.metadata or {}
    title = metadata.get("title") or Path(document.file_name).stem
    author = metadata.get("author") or ""

    parts: list[str] = [
        "---",
        f'title: "{_yaml_escape(title)}"',
        f'source_file: "{_yaml_escape(document.file_name)}"',
        f'author: "{_yaml_escape(author)}"',
        f"page_count: {document.page_count}",
        f'parser_version: "{_yaml_escape(document.parser_version)}"',
        "---",
        "",
        f"# {title}",
        "",
    ]

    for page in document.pages:
        reason_text = ",".join(page.route_reasons).replace("--", "-")
        scans = [asset for asset in page.image_assets if asset.kind == "scan"]
        scan_comment = f"; image={scans[0].image_path}" if scans else ""
        parts.append(
            f"<!-- page={page.page_num}; route={page.route}; "
            f"complexity={page.complexity_score}; reasons={reason_text}{scan_comment} -->"
        )
        parts.append("")
        if page.error:
            error_text = page.error.replace("--", "-").replace("\n", " ")
            parts.append(f"<!-- extraction_error: {error_text} -->")

        if page.route in {
            "pymupdf",
            "pymupdf_fallback",
            "pymupdf_table",
            "pymupdf_table_fallback",
        }:
            content = _native_page_to_markdown(page)
        else:
            # PaddleOCR returns plain text; embed it directly.
            content = (page.text or "").strip()
            # OCR has no block positions, so preserve remaining images on this page.
            other_images = [
                image_markdown(asset)
                for asset in page.image_assets
                if asset.display_in_markdown and asset.kind not in {"scan", "scan_source"}
            ]
            content = "\n\n".join([content, *other_images]).strip()

        if content:
            parts.append(content)
            parts.append("")
        for asset in scans:
            parts.append(image_markdown(asset))
            parts.append("")

    path.write_text("\n".join(parts).strip() + "\n", encoding="utf-8")
    logger.info("Markdown 已保存: %s", path)


def collect_pdfs(input_path: str | Path) -> list[Path]:
    path = Path(input_path).expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"输入文件不是 PDF: {path}")
        return [path]
    if not path.exists():
        raise FileNotFoundError(f"输入目录不存在: {path}")
    return sorted(path.rglob("*.pdf"))


def export_equation_sources(
    document: ParsedDocument, output_markdown: str | Path, *, dpi: int = 220
) -> None:
    """Preserve the visual structure of native complex display equations.

    Text remains searchable. A source crop conveys fractions/cases/subscripts
    without presenting reconstructed plain text as reliable LaTeX.
    """
    assets_dir = Path(output_markdown).resolve().parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(document.file_path) as pdf:
        for parsed in document.pages:
            if not parsed.route.startswith("pymupdf"):
                continue
            for block in parsed.blocks:
                if block.role != "equation" or any(
                    _block_is_inside_table(block, t) for t in parsed.native_tables
                ):
                    continue
                if "\n" not in block.text and not any(c in block.text for c in "∑∫′ˆ"):
                    continue
                rect = pymupdf.Rect(block.x0 - 2, block.y0 - 2, block.x1 + 2, block.y1 + 2)
                # Broad prose blocks should never become equation screenshots.
                if (
                    rect.height > parsed.height * 0.25
                    or len(re.findall(r"[A-Za-z]{3,}", block.text)) >= 3
                ):
                    continue
                rect &= pdf[parsed.page_num - 1].rect * pdf[parsed.page_num - 1].derotation_matrix
                name = f"page_{parsed.page_num:03d}_equation_{block.block_index:03d}.png"
                asset = ImageAsset(
                    parsed.page_num,
                    len(parsed.image_assets) + 1,
                    tuple(rect),
                    f"assets/{name}",
                    caption="公式原图（结构以原图为准）",
                    caption_block_index=block.block_index,
                    kind="equation",
                    extraction_method="rendered_equation",
                )
                try:
                    pix = pdf[parsed.page_num - 1].get_pixmap(
                        dpi=dpi, clip=rect * pdf[parsed.page_num - 1].rotation_matrix, alpha=False
                    )
                    pix.save(assets_dir / name)
                    asset.width, asset.height = pix.width, pix.height
                    parsed.image_assets.append(asset)
                except Exception:
                    logger.exception("公式原图导出失败 | page=%s", parsed.page_num)


def process_pdf_smart(
    pdf_path: str | Path,
    output_markdown: str | Path,
    *,
    manager: OCRManager,
    save_json_path: str | Path | None = None,
) -> ParsedDocument:
    path = Path(pdf_path).expanduser().resolve()
    started_at = perf_counter()

    # First pass is always cheap PyMuPDF only. OCR is deliberately disabled here.
    document = parse_pdf(
        path,
        min_text_chars=manager.config.min_text_chars,
    )

    # Save sources before OCR initialization / inference, including failed scans.
    export_document_assets(document, output_markdown, scan_dpi=manager.config.ocr_dpi)
    route_document_smart(document, path, manager)
    export_equation_sources(document, output_markdown, dpi=manager.config.ocr_dpi)
    # Canonical semantic blocks must be finalized before both Markdown and JSON.
    _reflow_native_document(document)
    save_markdown(document, output_markdown)
    # The colocated manifest keeps image metadata available even without --json-dir.
    save_json(document, Path(output_markdown).with_suffix(".json"))
    if (
        save_json_path is not None
        and Path(save_json_path).resolve() != Path(output_markdown).with_suffix(".json").resolve()
    ):
        save_json(document, save_json_path)

    logger.info(
        "智能 PDF 处理完成 | file=%s | elapsed=%.3fs",
        path.name,
        perf_counter() - started_at,
    )
    return document


def process_pdf_batch(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    config: SmartRoutingConfig | None = None,
    json_dir: str | Path | None = None,
) -> list[ParsedDocument]:
    pdfs = collect_pdfs(input_path)
    if not pdfs:
        raise ValueError(f"输入目录没有 PDF 文件：{input_path}")
    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    input_resolved = Path(input_path).expanduser().resolve()
    input_root = input_resolved if input_resolved.is_dir() else input_resolved.parent

    json_root = None
    if json_dir is not None:
        json_root = Path(json_dir).expanduser().resolve()
        json_root.mkdir(parents=True, exist_ok=True)

    # One manager for the entire batch -> PaddleOCR model initializes once only.
    manager = OCRManager(config)
    documents: list[ParsedDocument] = []
    failures: list[str] = []
    if pdfs and manager.config.paddle_warmup:
        manager.start_warmup()

    try:
        for index, pdf_path in enumerate(pdfs, start=1):
            logger.info("[%s/%s] %s", index, len(pdfs), pdf_path.name)
            relative = (
                pdf_path.relative_to(input_root) if input_resolved.is_dir() else Path(pdf_path.name)
            )
            md_path = output_root / relative.parent / relative.stem / f"{relative.stem}.md"
            json_path = (
                (json_root / relative).with_suffix(".json") if json_root is not None else None
            )
            try:
                documents.append(
                    process_pdf_smart(
                        pdf_path,
                        md_path,
                        manager=manager,
                        save_json_path=json_path,
                    )
                )
            except Exception:
                failures.append(pdf_path.name)
                logger.exception("PDF 处理失败: %s", pdf_path)
    finally:
        manager.close()

    if failures:
        raise RuntimeError(
            f"{len(failures)}/{len(pdfs)} 个 PDF 处理失败："
            + "、".join(failures)
            + "；已成功输出的文件保留，请修复失败文件后重试。"
        )
    return documents


# ============================================================
# V9.9: 保守的法律条款/段落后处理（不会调用 LLM）
# ============================================================

# Numbered law headings may have exactly the same font as body text.
# Recognize labels at the beginning of a *physical line*, not arbitrary
# mentions of "第X条" inside a sentence.
_CN_ORD = r"[\d零〇一二三四五六七八九十百千万两壹贰叁肆伍陆柒捌玖拾佰仟]+"
_LAW_SECTION_RE = re.compile(
    rf"^\s*第\s*({_CN_ORD}|[IVXLCDM]+|[A-Z])\s*(编|章|节|条|部分)(?:\s+([：:：、.．\-—]?\s*.*)|[：:：、.．\-—]\s*(.*))?$",
    re.I,
)
_LAW_PART_RE = re.compile(
    r"^\s*(?:第\s*)?([A-Z]|[IVXLCDM]+)\s*部分\s*[-—－:]?\s*(.*)$", re.I
)
_LAW_APPENDIX_RE = re.compile(
    rf"^\s*附\s*录\s*({_CN_ORD}|[IVXLCDM]+|[A-Z])\s*(.*)$", re.I
)
_EN_LAW_HEADING_RE = re.compile(
    r"^\s*(Article|Regulation|Chapter|Section|Part|Annex|Appendix)\s+"
    r"([0-9]+[A-Za-z]?|[IVXLCDM]+|[A-Z])(?:\s*[-—.:]\s*|\s+)?(.*)$", re.I
)
_APPENDIX_ITEM_RE = re.compile(r"^\s*([1-9]\d?)[.．、]\s*(.*)$")
_STANDALONE_ITEM_RE = re.compile(r"^\s*(?:[（(][a-zA-ZivxIVX一二三四五六七八九十0-9]+[）)]|[0-9]+[.．])\s*$")
_BAD_LEGAL_HEADING_TAIL_RE = re.compile(r"^(?:的|中|所|规定|要求|按照|根据|适用于|之)")
_MEASURE_PREFIX_RE = re.compile(
    r"^(?:米|毫米|厘米|海里|公里|km|mm|cm|m|度|%|％|吨|元|秒|分钟|小时|kHz|Hz)\b", re.I
)
_LAW_TITLE_RE = re.compile(
    r"^(?:\d{4}\s*年)?[^\n。；:：]{0,38}(?:国际海上避碰规则公约|国际海上避碰规则|"
    r"中华人民共和国.{0,18}(?:法|条例|规则))$"
)


def _legal_heading(line: str, *, appendix_context: bool = False) -> tuple[int, str] | None:
    """Return (nesting level, normalized heading) if this is a *standalone* heading.

    Keep false positives such as `4.5 米`, `根据第4条规定...` as body.
    """
    line = re.sub(r"[ \t\u3000]+", " ", line.strip())
    if not line or len(line) > 110 or line.endswith(("。", "；", ";", "，", ",")):
        return None

    m = _LAW_APPENDIX_RE.match(line)
    if m and len(m.group(2)) <= 55:
        return 2, line
    m = _LAW_SECTION_RE.match(line)
    if m:
        _, unit, spaced_tail, punct_tail = m.groups()
        tail = (spaced_tail or punct_tail or "").lstrip("：:、.．-— ").strip()
        if len(tail) > 45 or _BAD_LEGAL_HEADING_TAIL_RE.match(tail):
            return None
        level = {"编": 2, "章": 2, "部分": 2, "节": 3, "条": 4}[unit]
        return level, line
    m = _LAW_PART_RE.match(line)
    if m and len(m.group(2)) <= 50:
        return 2, line
    m = _EN_LAW_HEADING_RE.match(line)
    if m and len(m.group(3)) <= 65:
        level = 4 if m.group(1).lower() in {"article", "regulation"} else 2
        return level, line
    if _LAW_TITLE_RE.fullmatch(line):
        return 1, line
    if appendix_context:
        m = _APPENDIX_ITEM_RE.match(line)
        if m and m.group(2) and len(m.group(2)) <= 36 and not _MEASURE_PREFIX_RE.match(m.group(2)):
            # '4.5 米' is not a heading, nor a decimal number.
            if not re.match(r"^\d+(?:\.\d+)+", line):
                return 3, line
    return None


def _join_soft_lines(lines: list[str]) -> str:
    """Join visual line wraps, preserving genuine numbered paragraphs."""
    output = ""
    for item in lines:
        item = item.strip()
        if not item:
            continue
        if not output:
            output = item
            continue
        # A separate (a), (i), etc. is not a heading; attach to its content.
        # Never glue a separate numbered paragraph to the preceding sentence.
        if (re.match(r"^[（(][a-zA-ZivxIVX一二三四五六七八九十\d]+[）)]", item)
                and not _STANDALONE_ITEM_RE.fullmatch(output.strip())):
            output += "\n" + item
        elif (re.match(r"^[0-9]+[.．、]\s*[^0-9]", item)
              and not _STANDALONE_ITEM_RE.fullmatch(output.strip())):
            output += "\n" + item
        else:
            prev = output[-1]
            cur = item[0]
            # Chinese glyphs form continuous lines, but English needs a space.
            has_han = lambda c: "\u4e00" <= c <= "\u9fff"
            if (has_han(prev) or prev in "，。、；：）】」％") and (has_han(cur) or cur in "（(「【"):
                output += item
            elif prev in "（(" or cur in ",.;:)]" or (prev.isdigit() and cur in "%％"):
                output += item
            else:
                output += " " + item
    return output


def _semantic_split_block(
    block: TextBlock,
    *,
    appendix_context: bool,
    following_index: int,
) -> tuple[list[TextBlock], int, bool]:
    """Split headings embedded inside one block while preserving source bounding boxes."""
    if block.role in {"header", "footer", "caption", "equation", "masthead", "title"}:
        return [block], following_index, appendix_context

    source = block.source_lines or [
        {"text": t, "bbox": [block.x0, block.y0, block.x1, block.y1]}
        for t in block.text.splitlines() if t.strip()
    ]
    if not source:
        return [block], following_index, appendix_context

    groups: list[tuple[str, int | None, list[dict[str, Any]]]] = []
    pending: list[dict[str, Any]] = []

    def flush() -> None:
        if pending:
            groups.append(("body", None, pending.copy()))
            pending.clear()

    for ln in source:
        raw = normalize_text(str(ln.get("text", ""))).replace("\n", " ").strip()
        if not raw:
            continue
        candidate = _legal_heading(raw, appendix_context=appendix_context)
        if candidate:
            flush()
            level, title = candidate
            groups.append(("heading", level, [{**ln, "text": title}]))
            if "附录" in title.replace(" ", "") or re.match(r"^Annex|^Appendix", title, re.I):
                appendix_context = True
            elif level == 1:
                appendix_context = False
        else:
            pending.append({**ln, "text": raw})
    flush()

    result: list[TextBlock] = []
    for j, (role, level, lines) in enumerate(groups):
        txt = _join_soft_lines([str(ln["text"]) for ln in lines])
        if not txt:
            continue
        boxes = [ln.get("bbox") for ln in lines if ln.get("bbox")]
        bbox = (
            [min(b[0] for b in boxes), min(b[1] for b in boxes),
             max(b[2] for b in boxes), max(b[3] for b in boxes)]
            if boxes else [block.x0, block.y0, block.x1, block.y1]
        )
        # Preserve legitimate non-legal paper headings from the original
        # font/layout classifier. Only reject numbers that clearly denote a
        # measurement (e.g. `4.5 米`) or free prose.
        if (role == "body" and block.role == "heading"
                and len(groups) == 1 and len(txt) <= 180
                and not re.match(r"^\d+(?:\.\d+)?\s*(?:米|毫米|吨|%|％)\b", txt)
                and not txt.rstrip().endswith(("。", "，", "；", ";", ","))
                and len(txt) <= 100):
            role = "heading"
        # A unique ID is needed for newly split blocks; the original first
        # segment retains its ID for anchored figures/captions.
        if j == 0:
            bidx = block.block_index
        else:
            bidx = following_index
            following_index += 1
        from dataclasses import replace
        clone = replace(
            block,
            block_index=bidx,
            x0=round(float(bbox[0]), 2), y0=round(float(bbox[1]), 2),
            x1=round(float(bbox[2]), 2), y1=round(float(bbox[3]), 2),
            text=txt, char_count=len(txt),
            role=role if role == "heading" else ("body" if block.role == "heading" else block.role),
            source_lines=lines, section_level=level,
        )
        result.append(clone)
    return result or [block], following_index, appendix_context


def _merge_soft_body_neighbors(blocks: list[TextBlock]) -> list[TextBlock]:
    """Merge close, same-column fragments only if the first has no full stop.

    This repairs paragraph continuation when PyMuPDF made multiple TextBlocks;
    it does not merge across headings, list-item boundaries, figures or pages.
    """
    merged: list[TextBlock] = []
    for b in blocks:
        if not merged:
            merged.append(b)
            continue
        left = merged[-1]
        if (left.role != "body" or b.role != "body"
            or left.column != b.column or left.region_index != b.region_index
            or re.search(r"[。！？!?；;.:]\s*$", left.text)
            or re.match(r"^(?:[（(][a-zA-ZivxIVX一二三四五六七八九十0-9]+[）)]|\d+[.．、])", b.text)
            or b.y0 - left.y1 > max(11, left.median_font_size * 1.65)
            or b.y0 - left.y1 < -5
            or min(left.x1,b.x1) - max(left.x0,b.x0) < 0.45 * min(left.width,b.width)):
            merged.append(b)
            continue
        left.text = _join_soft_lines([left.text, b.text])
        left.char_count = len(left.text)
        left.x0, left.y0 = min(left.x0,b.x0), min(left.y0,b.y0)
        left.x1, left.y1 = max(left.x1,b.x1), max(left.y1,b.y1)
        left.source_lines.extend(b.source_lines)
    return merged


def _reflow_native_document(document: ParsedDocument) -> None:
    """Improve text segmentation after table/OCR routing and asset extraction.

    `pages[].blocks` remains the canonical JSON representation consumed by
    document_chunker. OCR and table/equation blocks are retained untouched.
    """
    appendix_context = False
    for page in document.pages:
        if not page.route.startswith("pymupdf"):
            continue
        old = page.blocks
        next_index = 1 + max((b.block_index for b in old), default=-1)
        refined: list[TextBlock] = []
        for block in old:
            # Do not interfere with formula source crops or structured tables.
            if any(_block_is_inside_table(block, t) for t in page.native_tables):
                refined.append(block)
                continue
            parts, next_index, appendix_context = _semantic_split_block(
                block, appendix_context=appendix_context, following_index=next_index
            )
            refined.extend(parts)
        # Merge split heading labels (e.g. '1.' + '通则') conservatively.
        for i in range(len(refined) - 1):
            cur, nxt = refined[i], refined[i + 1]
            if cur.role in {"equation", "header", "footer", "caption"} or nxt.role != "body":
                continue
            if not appendix_context and not any(
                re.search(r"附\s*录|appendix|annex", b.text, re.I) for b in refined[: i + 1]
            ):
                continue
            label = re.fullmatch(r"(?:#+\s*)?([1-9]\d?)[.．、]", cur.text.strip())
            if label and len(nxt.text) <= 42 and not re.search(r"[。；;，,:：]", nxt.text):
                if nxt.y0 - cur.y1 < max(15, page.height * 0.04):
                    cur.text = f"{label.group(1)}. {nxt.text}"
                    cur.role = "heading"
                    cur.section_level = 3
                    cur.x0, cur.y0 = min(cur.x0, nxt.x0), min(cur.y0, nxt.y0)
                    cur.x1, cur.y1 = max(cur.x1, nxt.x1), max(cur.y1, nxt.y1)
                    cur.char_count = len(cur.text)
                    nxt.text = ""
        page.blocks = _merge_soft_body_neighbors([b for b in refined if b.text.strip()])
        page.text = normalize_text("\n\n".join(
            b.text for b in page.blocks if b.role not in {"header", "footer"}
        ))

    # Mark likely cross-page continuations without misattributing page numbers.
    # document_chunker uses this flag to concatenate the fragments in a single
    # semantic unit with pages=[before_page, after_page].
    for before, after in zip(document.pages, document.pages[1:]):
        if not (before.route.startswith("pymupdf") and after.route.startswith("pymupdf")):
            continue
        prev = next((b for b in reversed(before.blocks)
                     if b.role not in {"header", "footer"}), None)
        curr = next((b for b in after.blocks
                     if b.role not in {"header", "footer"}), None)
        if not prev or not curr or prev.role != "body" or curr.role != "body":
            continue
        if (prev.y1 < before.height * 0.63 or curr.y0 > after.height * 0.37
                or re.search(r"[。；;！？!?：:]\s*$", prev.text)
                or re.match(r"^(?:[（(][a-zA-ZivxIVX一二三四五六七八九十0-9]+[）)]|\d+[.．、])", curr.text)):
            continue
        curr.continued_from_previous_page = True


# ============================================================
# JSON 输出
# ============================================================


def save_json(
    document: ParsedDocument,
    output_path: str | Path,
) -> None:
    path = Path(output_path).expanduser().resolve()

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            document.to_dict(),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info(
        "JSON 已保存: %s",
        path,
    )


# ============================================================
# CLI / 直接运行
# ============================================================


def main() -> None:
    """Run the final smart PDF -> Markdown pipeline.

    With no arguments:
        python src/run.py parse

    it reads ``data/pdfs`` and writes ``data/markdown``.
    A PDF file or directory can still be supplied as the first positional arg.
    """

    project_root = Path(__file__).resolve().parents[2]
    default_input = project_root / "data" / "pdfs"
    default_output = project_root / "data" / "markdown"

    parser = argparse.ArgumentParser(
        description=("Maritime-RAG PDF Parser V9.8: PyMuPDF + PaddleOCR -> Markdown + assets")
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=str(default_input),
        help="PDF 文件或 PDF 目录；省略时使用 data/pdfs",
    )
    parser.add_argument(
        "--output-dir",
        default=str(default_output),
        help="输出根目录；每篇 PDF 建立独立目录，默认 data/markdown",
    )
    parser.add_argument(
        "--json-dir",
        default=None,
        help="可选：额外保存 JSON 的目录；Markdown 同目录默认已有 JSON",
    )
    parser.add_argument(
        "--paddle-device",
        default="gpu:0",
        help="PaddleOCR 设备，例如 gpu:0 / cpu",
    )
    warmup_options = parser.add_mutually_exclusive_group()
    warmup_options.add_argument(
        "--paddle-warmup",
        dest="paddle_warmup",
        action="store_true",
        help="开启后台预热；默认按需加载，不预热",
    )
    warmup_options.add_argument(
        "--no-paddle-warmup",
        dest="paddle_warmup",
        action="store_false",
        help="按需加载 PaddleOCR（默认行为）",
    )
    parser.set_defaults(paddle_warmup=False)
    parser.add_argument(
        "--paddle-det-max-side",
        type=int,
        default=960,
        help="检测图像最长边限制；默认 960，2GB 显卡可降低为 736",
    )
    parser.add_argument(
        "--paddle-rec-batch-size",
        type=int,
        default=1,
        help="识别批量大小；默认 1，降低显存峰值",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format=("%(asctime)s | %(levelname)s | %(name)s | %(message)s"),
    )

    config = SmartRoutingConfig(
        paddle_device=args.paddle_device,
        paddle_warmup=args.paddle_warmup,
        paddle_detection_limit_side_len=args.paddle_det_max_side,
        paddle_recognition_batch_size=args.paddle_rec_batch_size,
    )

    started_at = perf_counter()
    documents = process_pdf_batch(
        args.input,
        args.output_dir,
        config=config,
        json_dir=args.json_dir,
    )

    logger.info(
        "全部完成 | documents=%s | elapsed=%.3fs",
        len(documents),
        perf_counter() - started_at,
    )


if __name__ == "__main__":
    main()
