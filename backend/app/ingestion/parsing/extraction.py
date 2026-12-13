"""Extract visual lines, page metrics and repeated headers and footers."""

from __future__ import annotations

import logging
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

import pymupdf

from ..cleaner import (
    looks_like_caption,
    looks_like_page_number,
    normalize_repeated_pattern,
    normalize_text,
    normalize_title_for_match,
    safe_ratio,
)
from ..models import TextBlock
from .layout import vertical_overlap_ratio_coords
from .lines import VisualLine
from .patterns import BROWSER_STAMP_RE, EXTRA_PAGE_NUM_RE, PURE_ENUM_CHROME_RE
from .tables import NativeTable, extract_native_tables

logger = logging.getLogger(__name__)


def extract_raw_lines(page: pymupdf.Page) -> list[VisualLine]:
    raw = page.get_text(
        "dict",
        flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES,
        sort=False,
    )
    lines: list[VisualLine] = []
    for block_idx, raw_block in enumerate(raw.get("blocks", [])):
        if raw_block.get("type") != 0:
            continue
        for raw_line in raw_block.get("lines", []):
            spans = raw_line.get("spans", [])
            if not spans:
                continue
            span_texts: list[str] = []
            font_sizes: list[float] = []
            bold_chars = 0
            total_chars = 0
            for span in spans:
                text = span.get("text", "")
                if not text:
                    continue
                span_texts.append(text)
                stripped_len = len(text.strip())
                if stripped_len == 0:
                    continue
                total_chars += stripped_len
                size = float(span.get("size", 0.0) or 0.0)
                if size > 0:
                    font_sizes.extend([size] * min(stripped_len, 40))
                font_name = str(span.get("font", "")).lower()
                flags = int(span.get("flags", 0) or 0)
                if (
                    "bold" in font_name
                    or "black" in font_name
                    or "heavy" in font_name
                    or "demi" in font_name
                    or bool(flags & 16)
                ):
                    bold_chars += stripped_len
            line_text = normalize_text("".join(span_texts)).replace("\n", " ").strip()
            if not line_text:
                continue
            bbox = raw_line.get("bbox") or raw_block.get("bbox")
            if not bbox:
                continue
            x0, y0, x1, y1 = (round(float(v), 2) for v in bbox)
            lines.append(
                VisualLine(
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    text=line_text,
                    char_count=len(line_text),
                    max_font_size=round(max(font_sizes) if font_sizes else 0.0, 2),
                    median_font_size=round(
                        statistics.median(font_sizes) if font_sizes else 0.0, 2
                    ),
                    bold_ratio=round(safe_ratio(bold_chars, total_chars), 3),
                    raw_block_index=block_idx,
                    source_lines=[{"text": line_text, "bbox": [x0, y0, x1, y1]}],
                )
            )
    return lines


def image_stats(page: pymupdf.Page) -> tuple[int, float]:
    page_area = max(float(page.rect.width * page.rect.height), 1.0)
    try:
        infos = page.get_image_info(hashes=False, xrefs=False)
    except (RuntimeError, ValueError):
        logger.exception("获取图片信息失败: page=%s", page.number + 1)
        return 0, 0.0
    total_area = 0.0
    for info in infos:
        bbox = info.get("bbox")
        if not bbox:
            continue
        rect = pymupdf.Rect(bbox)
        if rect.width > 0 and rect.height > 0:
            total_area += float(rect.width * rect.height)
    return len(infos), round(min(total_area / page_area, 1.0), 4)


def estimate_body_metrics(
    pages_lines: list[list[VisualLine]],
    page_heights: list[float],
) -> tuple[float, float]:
    """Estimate document-wide body font size and typical intra-paragraph line gap."""
    interior_counter: Counter[float] = Counter()
    fallback_counter: Counter[float] = Counter()
    gaps: list[float] = []

    for lines, page_h in zip(pages_lines, page_heights):
        if not lines:
            continue
        for ln in lines:
            if ln.median_font_size <= 0:
                continue
            bucket = round(ln.median_font_size * 2.0) / 2.0
            weight = min(max(ln.char_count, 1), 120)
            fallback_counter[bucket] += weight
            if (
                page_h * 0.12 <= ln.center_y <= page_h * 0.88
                and ln.char_count >= 12
                and not ln.in_table
            ):
                interior_counter[bucket] += weight

        body_sorted = sorted(
            (
                ln
                for ln in lines
                if page_h * 0.12 <= ln.center_y <= page_h * 0.88 and not ln.in_table
            ),
            key=lambda item: (item.y0, item.x0),
        )
        for prev, cur in pairwise(body_sorted):
            if abs(prev.x0 - cur.x0) <= 35.0 and prev.y1 <= cur.y0:
                gap = cur.y0 - prev.y1
                if 0.5 <= gap <= max(prev.height * 1.4, 24.0):
                    gaps.append(gap)

    chosen = interior_counter or fallback_counter
    body_font = float(chosen.most_common(1)[0][0]) if chosen else 0.0
    median_gap = (
        round(statistics.median(gaps), 2)
        if gaps
        else round(max(body_font * 0.35, 3.0), 2)
    )
    return round(body_font, 2), median_gap


def _normalize_chrome_pattern(text: str) -> str:
    norm = normalize_repeated_pattern(text)
    # Collapse standalone Roman page numbers (avoid parenthesized list labels like "(i)").
    norm = re.sub(r"(?<![(\[（])\b[ivxlcdm]{1,6}\b(?![)\]）])", "<num>", norm)
    norm = re.sub(r"\d{1,4}[/-]\d{1,2}[/-]\d{1,4}", "<date>", norm)
    norm = re.sub(r"\d{1,2}:\d{2}\s*(?:am|pm)?", "<time>", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _has_same_baseline_body(ln: VisualLine, lines: list[VisualLine]) -> bool:
    """True when another substantial text line sits on the exact same baseline."""
    return any(
        other is not ln
        and other.char_count >= 10
        and vertical_overlap_ratio_coords(ln.y0, ln.y1, other.y0, other.y1) >= 0.55
        for other in lines
    )


def detect_repeated_chrome(
    pages_lines: list[list[VisualLine]],
    page_heights: list[float],
) -> set[str]:
    page_count = len(pages_lines)
    if page_count < 2:
        return set()

    counter: Counter[str] = Counter()
    max_len_by_pattern: dict[str, int] = {}
    has_prose_stop: set[str] = set()

    for lines, page_h in zip(pages_lines, page_heights):
        seen: set[str] = set()
        for ln in lines:
            in_top = ln.center_y <= page_h * 0.13
            in_bot = ln.center_y >= page_h * 0.84
            if not (in_top or in_bot):
                continue
            # Never treat hanging-indent labels beside body lines as running chrome.
            if ln.char_count <= 14 and _has_same_baseline_body(ln, lines):
                continue
            pat = _normalize_chrome_pattern(ln.text)
            if len(pat) < 2 or PURE_ENUM_CHROME_RE.fullmatch(pat):
                continue
            seen.add(pat)
            max_len_by_pattern[pat] = max(max_len_by_pattern.get(pat, 0), ln.char_count)
            if "。" in ln.text and ln.char_count >= 50:
                has_prose_stop.add(pat)
        for pat in seen:
            counter[pat] += 1

    if page_count <= 3:
        threshold = page_count
    elif page_count <= 8:
        threshold = max(2, int(page_count * 0.45))
    else:
        threshold = max(3, int(page_count * 0.25))

    result: set[str] = set()
    for pat, count in counter.items():
        if count < threshold:
            continue
        if pat in has_prose_stop and count < max(3, int(page_count * 0.70)):
            continue
        if max_len_by_pattern.get(pat, 0) > 160 and count < max(
            3, int(page_count * 0.70)
        ):
            continue
        result.add(pat)
    return result


def mark_chrome_lines(
    lines: list[VisualLine],
    *,
    page_height: float,
    body_font_size: float,
    repeated_chrome: set[str],
    metadata_title: str | None,
) -> None:
    norm_meta = normalize_title_for_match(metadata_title) if metadata_title else ""
    for ln in lines:
        if ln.in_table:
            continue
        cy = ln.center_y
        in_top = cy <= page_height * 0.13
        in_bot = cy >= page_height * 0.84
        if not (in_top or in_bot):
            continue

        txt = ln.text.strip()
        if ln.char_count <= 14 and _has_same_baseline_body(ln, lines):
            continue

        pat = _normalize_chrome_pattern(txt)
        if pat in repeated_chrome:
            ln.role = "header" if in_top else "footer"
            continue

        if (cy <= page_height * 0.11 or cy >= page_height * 0.84) and (
            looks_like_page_number(txt) or EXTRA_PAGE_NUM_RE.fullmatch(txt)
        ):
            ln.role = "header" if in_top else "footer"
            continue

        if (
            cy <= page_height * 0.11 or cy >= page_height * 0.90
        ) and BROWSER_STAMP_RE.fullmatch(txt):
            ln.role = "header" if in_top else "footer"
            continue

        if (
            cy <= page_height * 0.045
            and norm_meta
            and ln.median_font_size <= max(body_font_size, 11.0)
            and normalize_title_for_match(txt) == norm_meta
        ):
            ln.role = "header"
            continue


def _rect_inside_table(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    table: NativeTable,
) -> bool:
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    tx0, ty0, tx1, ty1 = table.bbox
    if tx0 <= cx <= tx1 and ty0 <= cy <= ty1:
        return True
    inter_w = max(0.0, min(x1, tx1) - max(x0, tx0))
    inter_h = max(0.0, min(y1, ty1) - max(y0, ty0))
    if inter_w <= 0.0 or inter_h <= 0.0:
        return False
    area = max((x1 - x0) * (y1 - y0), 1.0)
    return (inter_w * inter_h) / area >= 0.40


def block_is_inside_table(block: TextBlock, table: NativeTable) -> bool:
    if block.role == "caption":
        return False
    return _rect_inside_table(block.x0, block.y0, block.x1, block.y1, table)


def tag_table_lines(lines: list[VisualLine], tables: list[NativeTable]) -> None:
    if not tables:
        return
    for ln in lines:
        if looks_like_caption(ln.text):
            continue
        if any(_rect_inside_table(ln.x0, ln.y0, ln.x1, ln.y1, t) for t in tables):
            ln.in_table = True


@dataclass
class ExtractedPage:
    page_num: int
    width: float
    height: float
    lines: list[VisualLine]
    image_count: int
    image_area_ratio: float
    tables: list[NativeTable]
    detected_tables: int


def extract_page(page: pymupdf.Page, *, extract_tables: bool) -> ExtractedPage:
    """Collect the inputs for a second pass that uses whole-document metrics."""
    try:
        lines = extract_raw_lines(page)
    except Exception:
        logger.exception("提取文本行失败: page=%s", page.number + 1)
        lines = []
    tables, detected = [], 0
    if extract_tables:
        tables, detected = extract_native_tables(page)
        tag_table_lines(lines, tables)
    count, ratio = image_stats(page)
    return ExtractedPage(
        page_num=page.number + 1,
        width=float(page.rect.width),
        height=float(page.rect.height),
        lines=lines,
        image_count=count,
        image_area_ratio=ratio,
        tables=tables,
        detected_tables=detected,
    )
