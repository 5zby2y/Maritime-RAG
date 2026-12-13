"""Detect native tables and normalize cells for Markdown export."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pymupdf

from .ruled_tables import (
    extract_grouped_rows,
    extract_ruled_rows,
    ruled_regions,
    text_lines,
)
from .table_rows import numeric_density, rows_to_markdown_table

logger = logging.getLogger("maritime_rag.native_tables")


@dataclass
class NativeTable:
    """Structured table extracted directly from a digital PDF page."""

    table_index: int
    bbox: tuple[float, float, float, float]
    headers: list[str]
    rows: list[list[str]]
    markdown: str


def _bbox_overlaps(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float]:
    """Calculate IoU and coverage of the smaller table from one intersection."""
    ra, rb = pymupdf.Rect(a), pymupdf.Rect(b)
    inter = ra & rb
    if inter.is_empty:
        return 0.0, 0.0
    area = max(float(inter.width * inter.height), 0.0)
    first, second = ra.width * ra.height, rb.width * rb.height
    return area / max(first + second - area, 1.0), area / max(min(first, second), 1.0)


def _same_table(candidate: NativeTable, existing: NativeTable) -> bool:
    iou, coverage = _bbox_overlaps(candidate.bbox, existing.bbox)
    return iou >= 0.60 or coverage >= 0.82


def _table_caption_rects(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Return likely table-caption rectangles on a digital PDF page.

    Borderless/text-based table detection is intentionally anchored to a real
    ``Table N`` / ``表 N`` caption. Running PyMuPDF's text/text strategy across
    the whole page can otherwise interpret ordinary article prose as a giant
    multi-column table (for example, splitting a title/abstract into 5-8 fake
    columns).
    """

    caption_re = re.compile(
        r"^\s*(?:table|tab\.?|表)\s*(?:\d+|[ivxlcdm]+)\b",
        re.IGNORECASE,
    )
    rects: list[pymupdf.Rect] = []

    try:
        blocks = text_lines(page)
    except (RuntimeError, ValueError):
        return rects

    for line_rect, text in blocks:
        flattened = re.sub(r"\s+", " ", str(text or "")).strip()
        if not flattened or not caption_re.match(flattened):
            continue
        rect = line_rect & page.rect
        if rect.is_empty or rect.is_infinite:
            continue
        rects.append(rect)

    return rects


def _caption_table_clips(
    page: pymupdf.Page, caption_rects: list[pymupdf.Rect]
) -> list[pymupdf.Rect]:
    """Search below captions, stopping at table rules or following prose."""

    captions = sorted(caption_rects, key=lambda r: (r.y0, r.x0))
    if not captions:
        return []

    clips: list[pymupdf.Rect] = []
    ruled = ruled_regions(page, captions)
    lines = text_lines(page)
    page_height = float(page.rect.height)
    max_height = max(page_height * 0.55, 120.0)

    for index, caption in enumerate(captions):
        y0 = min(float(caption.y1) + 1.0, float(page.rect.y1))
        next_y0 = (
            float(captions[index + 1].y0) - 2.0
            if index + 1 < len(captions)
            else float(page.rect.y1)
        )
        y1 = min(next_y0, y0 + max_height, float(page.rect.y1))
        matching = [r.rect for r in ruled if 0 <= r.rect.y0 - caption.y1 <= 30]
        if matching:
            # Actual bottom rules stop both table detection and prose absorption.
            clips.append(min(matching, key=lambda r: r.y0))
            continue
        # No physical table boundary: stop before a full prose line. Prefer
        # keeping unstructured source text to inventing cells from sentences.
        prose_starts = [
            r.y0
            for r, text in lines
            if r.y0 > y0
            and r.y0 < y1
            and r.width > page.rect.width * 0.50
            and len(text.split()) >= 12
        ]
        if prose_starts:
            y1 = min(y1, min(prose_starts) - 1)
        if y1 - y0 < 24.0:
            continue

        # Most journal tables can span nearly the full page width. Keep a small
        # horizontal margin only to avoid page-edge artefacts.
        margin = max(float(page.rect.width) * 0.015, 4.0)
        clip = pymupdf.Rect(
            float(page.rect.x0) + margin,
            y0,
            float(page.rect.x1) - margin,
            y1,
        )
        if not clip.is_empty and not clip.is_infinite:
            clips.append(clip)

    return clips


def _has_interior_table_rules(page: pymupdf.Page) -> bool:
    """Cheap geometric pre-filter before running PyMuPDF find_tables().

    Skips pure-text pages that only contain header/footer horizontal bars or a
    full-page decorative frame, avoiding unnecessary O(pages) table scans.
    """
    pw = max(float(page.rect.width), 1.0)
    ph = max(float(page.rect.height), 1.0)
    top_band, bot_band = ph * 0.11, ph * 0.89
    h_ys: list[float] = []
    v_xs: list[float] = []
    try:
        drawings = page.get_drawings()
    except (RuntimeError, ValueError):
        return True
    for drawing in drawings:
        rect = drawing.get("rect")
        if not rect:
            continue
        w, h = float(rect.width), float(rect.height)
        # Ignore full-page decorative borders / watermarks.
        if w >= pw * 0.90 and h >= ph * 0.80:
            continue
        cy = (float(rect.y0) + float(rect.y1)) / 2.0
        if cy < top_band or cy > bot_band:
            continue
        if w >= 36.0 and h <= 3.0:
            h_ys.append(round(cy, 1))
        elif h >= 16.0 and w <= 3.0:
            v_xs.append(round((float(rect.x0) + float(rect.x1)) / 2.0, 1))
        elif w >= 36.0 and h >= 10.0:
            h_ys.extend([round(float(rect.y0), 1), round(float(rect.y1), 1)])
            v_xs.extend([round(float(rect.x0), 1), round(float(rect.x1), 1)])
    distinct_h: list[float] = []
    for y in sorted(h_ys):
        if not distinct_h or y - distinct_h[-1] > 4.0:
            distinct_h.append(y)
    distinct_v: list[float] = []
    for x in sorted(v_xs):
        if not distinct_v or x - distinct_v[-1] > 4.0:
            distinct_v.append(x)
    return len(distinct_h) >= 3 or (len(distinct_h) >= 2 and len(distinct_v) >= 2)


_CAPTION_STRATEGIES = (
    (
        "text_text_caption",
        {
            "vertical_strategy": "text",
            "horizontal_strategy": "text",
            "min_words_vertical": 3,
            "min_words_horizontal": 1,
            "text_x_tolerance": 3,
            "text_y_tolerance": 3,
        },
    ),
    (
        "lines_text_caption",
        {
            "vertical_strategy": "lines",
            "horizontal_strategy": "text",
            "min_words_horizontal": 1,
        },
    ),
    (
        "text_lines_caption",
        {
            "vertical_strategy": "text",
            "horizontal_strategy": "lines",
            "min_words_vertical": 3,
        },
    ),
)

_RULED_SCORE = 1000.0
Candidate = tuple[float, NativeTable]


def _strategies(
    page: pymupdf.Page, has_rules: bool, captions: list[pymupdf.Rect]
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Only line-based detection can run outside a caption's bounding box."""
    if has_rules:
        yield "lines", {}
        yield (
            "lines_strict",
            {
                "vertical_strategy": "lines_strict",
                "horizontal_strategy": "lines_strict",
            },
        )
    for index, clip in enumerate(_caption_table_clips(page, captions), start=1):
        for name, options in _CAPTION_STRATEGIES:
            yield f"{name}_{index}", {**options, "clip": clip}


def _ruled_candidates(page, captions) -> list[Candidate]:
    if not captions:
        return []
    candidates = []
    for region in ruled_regions(page, captions):
        rows = extract_ruled_rows(page, region) or extract_grouped_rows(page, region)
        built = rows_to_markdown_table(rows) if rows else None
        if built:
            table = NativeTable(0, tuple(round(v, 2) for v in region.rect), *built)
            candidates.append((_RULED_SCORE, table))
    return candidates


def _looks_like_prose(
    width: int,
    counts: list[int],
    numeric: float,
    rect: pymupdf.Rect,
    page_rect: pymupdf.Rect,
) -> bool:
    """Text-derived grids need a header, two rows and a plausible page footprint."""
    if len(counts) < 3 or width < 2:
        return True
    strong_rows = sum(count >= max(2, width - 1) for count in counts)
    if strong_rows < max(2, int(len(counts) * 0.60)):
        return True
    if width >= 5 and numeric < 0.08:
        return True
    area = max(float(page_rect.width * page_rect.height), 1.0)
    return float(rect.width * rect.height) / area > 0.58


def _candidate(
    table, page_rect, strategy: str, candidates: list[Candidate]
) -> Candidate | None:
    header = getattr(table, "header", None)
    external = (
        list(getattr(header, "names", []) or [])
        if getattr(header, "external", False)
        else None
    )
    built = rows_to_markdown_table(table.extract() or [], external_headers=external)
    if not built or getattr(table, "bbox", None) is None:
        return None
    rect = pymupdf.Rect(table.bbox) & page_rect
    if rect.is_empty or rect.is_infinite:
        return None
    if any(
        score >= _RULED_SCORE and _bbox_overlaps(tuple(rect), native.bbox)[1] >= 0.5
        for score, native in candidates
    ):
        return None

    headers, data_rows, markdown = built
    width = len(headers)
    numeric = numeric_density(data_rows)
    counts = [
        sum(bool(str(cell or "").strip()) for cell in row)
        for row in [headers, *data_rows]
    ]
    ruled = strategy in {"lines", "lines_strict"}
    if not ruled and _looks_like_prose(width, counts, numeric, rect, page_rect):
        return None
    density = sum(counts) / max(width * len(counts), 1)
    score = (
        width * 2.0
        + min(len(data_rows), 20)
        + density * 5.0
        + numeric * 2.0
        + (1.5 if ruled else 0.0)
    )
    bounds = tuple(round(float(v), 2) for v in rect)
    return score, NativeTable(0, bounds, headers, data_rows, markdown)


def _select_tables(candidates: list[Candidate]) -> list[NativeTable]:
    """Keep the best detection per area, then number in page order."""
    selected: list[NativeTable] = []
    for _, candidate in sorted(candidates, key=lambda item: item[0], reverse=True):
        if not any(_same_table(candidate, other) for other in selected):
            selected.append(candidate)
    selected.sort(key=lambda table: (table.bbox[1], table.bbox[0]))
    for index, table in enumerate(selected, start=1):
        table.table_index = index
    return selected


def extract_native_tables(page: pymupdf.Page) -> tuple[list[NativeTable], int]:
    """Return selected tables and a raw detection count for the page quality check."""
    has_rules = _has_interior_table_rules(page)
    captions = _table_caption_rects(page)
    candidates = _ruled_candidates(page, captions)
    max_raw_detected = 0
    for strategy, options in _strategies(page, has_rules, captions):
        try:
            finder = page.find_tables(**options)
            detected = list(getattr(finder, "tables", []) or [])
        except Exception:
            logger.debug(
                "PyMuPDF 表格策略失败 | page=%s | strategy=%s",
                page.number + 1,
                strategy,
                exc_info=True,
            )
            continue
        max_raw_detected = max(max_raw_detected, len(detected))
        for table in detected:
            try:
                candidate = _candidate(table, page.rect, strategy, candidates)
            except Exception:
                logger.debug(
                    "PyMuPDF 表格候选结构化失败 | page=%s | strategy=%s",
                    page.number + 1,
                    strategy,
                    exc_info=True,
                )
                continue
            if candidate is not None:
                candidates.append(candidate)
    selected = _select_tables(candidates)
    return selected, len(selected) or max_raw_detected
