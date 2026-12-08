"""Visual-line extraction, running chrome detection, and region/column layout."""

from __future__ import annotations

import logging
import re
import statistics
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import pymupdf

from .cleaner import (
    _looks_like_caption,
    _looks_like_page_number,
    _normalize_repeated_pattern,
    _normalize_title_for_match,
    _safe_ratio,
    normalize_text,
)
from .models import TextBlock
from .tables import NativeTable

logger = logging.getLogger("maritime_rag.layout")

_TOC_LEADER_RE = re.compile(
    r"(?:\.{4,}|…{2,}|·{4,}|(?:\.\s){4,})\s*(?:\d{1,4}|[ivxlcdm]{1,8})\s*$",
    re.IGNORECASE,
)

_URL_STAMP_RE = re.compile(r"^\(?https?://\S+\)?$", re.IGNORECASE)

_PURE_ENUM_CHROME_RE = re.compile(
    r"^(?:[（(]\s*<num>\s*[）)]|\.?<num>(?:\.<num>)+|\.<num>)$"
)


@dataclass
class _VisualLine:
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
class _DocProfile:
    body_font_size: float
    median_line_gap: float
    repeated_chrome: set[str]
    toc_by_page: dict[int, list[tuple[int, str]]]


def _is_han(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


# ---------------------------------------------------------------------------
# Stage 1: Raw line extraction & document typography profiling
# ---------------------------------------------------------------------------


def _extract_raw_lines(page: pymupdf.Page) -> list[_VisualLine]:
    raw = page.get_text(
        "dict",
        flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES,
        sort=False,
    )
    lines: list[_VisualLine] = []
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
                _VisualLine(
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
                    bold_ratio=round(_safe_ratio(bold_chars, total_chars), 3),
                    raw_block_index=block_idx,
                    source_lines=[{"text": line_text, "bbox": [x0, y0, x1, y1]}],
                )
            )
    return lines


def _image_stats(page: pymupdf.Page) -> tuple[int, float]:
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


def _estimate_body_metrics(
    pages_lines: list[list[_VisualLine]],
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


# ---------------------------------------------------------------------------
# Stage 2: Universal running header / footer / print-chrome detection
# ---------------------------------------------------------------------------


def _vertical_overlap_ratio_coords(
    ay0: float, ay1: float, by0: float, by1: float
) -> float:
    overlap = max(0.0, min(ay1, by1) - max(ay0, by0))
    min_h = max(min(ay1 - ay0, by1 - by0), 1.0)
    return overlap / min_h


def _normalize_chrome_pattern(text: str) -> str:
    norm = _normalize_repeated_pattern(text)
    # Collapse standalone Roman page numbers (avoid parenthesized list labels like "(i)").
    norm = re.sub(r"(?<![(\[（])\b[ivxlcdm]{1,6}\b(?![)\]）])", "<num>", norm)
    norm = re.sub(r"\d{1,4}[/-]\d{1,2}[/-]\d{1,4}", "<date>", norm)
    norm = re.sub(r"\d{1,2}:\d{2}\s*(?:am|pm)?", "<time>", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _has_same_baseline_body(ln: _VisualLine, lines: list[_VisualLine]) -> bool:
    """True when another substantial text line sits on the exact same baseline."""
    return any(
        other is not ln
        and other.char_count >= 10
        and _vertical_overlap_ratio_coords(ln.y0, ln.y1, other.y0, other.y1) >= 0.55
        for other in lines
    )


def _detect_repeated_chrome(
    pages_lines: list[list[_VisualLine]],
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
            if len(pat) < 2 or _PURE_ENUM_CHROME_RE.fullmatch(pat):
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


def _mark_chrome_lines(
    lines: list[_VisualLine],
    *,
    page_height: float,
    body_font_size: float,
    repeated_chrome: set[str],
    metadata_title: str | None,
) -> None:
    norm_meta = _normalize_title_for_match(metadata_title) if metadata_title else ""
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

        if (
            cy <= page_height * 0.11 or cy >= page_height * 0.84
        ) and _looks_like_page_number(txt):
            ln.role = "header" if in_top else "footer"
            continue

        if (
            cy <= page_height * 0.11 or cy >= page_height * 0.90
        ) and _URL_STAMP_RE.fullmatch(txt):
            ln.role = "header" if in_top else "footer"
            continue

        if (
            cy <= page_height * 0.045
            and norm_meta
            and ln.median_font_size <= max(body_font_size, 11.0)
            and _normalize_title_for_match(txt) == norm_meta
        ):
            ln.role = "header"
            continue


# ---------------------------------------------------------------------------
# Stage 3: Table-aware region & column layout analysis
# ---------------------------------------------------------------------------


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


def _block_is_inside_table(block: TextBlock, table: NativeTable) -> bool:
    if block.role == "caption":
        return False
    return _rect_inside_table(block.x0, block.y0, block.x1, block.y1, table)


def _tag_table_lines(lines: list[_VisualLine], tables: list[NativeTable]) -> None:
    if not tables:
        return
    for ln in lines:
        if _looks_like_caption(ln.text):
            continue
        if any(_rect_inside_table(ln.x0, ln.y0, ln.x1, ln.y1, t) for t in tables):
            ln.in_table = True


def _segment_vertical_regions(
    lines: list[_VisualLine],
    *,
    body_font_size: float,
) -> list[list[_VisualLine]]:
    useful = sorted(
        [ln for ln in lines if ln.role not in {"header", "footer"}],
        key=lambda ln: (ln.y0, ln.x0),
    )
    if not useful:
        return []
    gap_threshold = max(14.0, body_font_size * 1.85)
    regions: list[list[_VisualLine]] = []
    current = [useful[0]]
    current_bottom = useful[0].y1
    for ln in useful[1:]:
        if ln.y0 - current_bottom > gap_threshold:
            regions.append(current)
            current = [ln]
            current_bottom = ln.y1
        else:
            current.append(ln)
            current_bottom = max(current_bottom, ln.y1)
    regions.append(current)
    return regions


def _infer_region_gutter(
    region_lines: list[_VisualLine],
    *,
    page_width: float,
    image_area_ratio: float,
) -> tuple[tuple[float, float] | None, str | None]:
    """Detect genuine two-column prose gutters without tripping on hanging indents or tables."""
    # Exclude table interiors and TOC dot-leader lines from column detection.
    candidates = [
        ln
        for ln in region_lines
        if not ln.in_table
        and not _TOC_LEADER_RE.search(ln.text)
        and ln.width < page_width * 0.62
        and ln.char_count >= 6
    ]
    if len(candidates) < 4:
        return None, None

    # A true two-column gutter sits in the middle 28%..72% band and both columns
    # must have substantial prose width (never a narrow hanging-indent label like "(a)" or "第七条").
    central_min = page_width * 0.28
    central_max = page_width * 0.72
    min_col_width = page_width * 0.20

    edges = sorted(
        {
            central_min,
            central_max,
            *(max(central_min, min(central_max, ln.x0)) for ln in candidates),
            *(max(central_min, min(central_max, ln.x1)) for ln in candidates),
        }
    )

    best_gap: tuple[float, float] | None = None
    best_score = -1.0
    for left_edge, right_edge in pairwise(edges):
        if right_edge <= left_edge:
            continue
        gap_width = right_edge - left_edge
        if gap_width < max(10.0, page_width * 0.015):
            continue
        midpoint = (left_edge + right_edge) / 2.0
        if any(ln.x0 < midpoint < ln.x1 for ln in candidates):
            continue

        left_side = [ln for ln in candidates if ln.x1 <= right_edge]
        right_side = [ln for ln in candidates if ln.x0 >= left_edge]
        if len(left_side) < 3 or len(right_side) < 3:
            continue

        left_span = max(ln.x1 for ln in left_side) - min(ln.x0 for ln in left_side)
        right_span = max(ln.x1 for ln in right_side) - min(ln.x0 for ln in right_side)
        if left_span < min_col_width or right_span < min_col_width:
            continue

        left_chars = sum(ln.char_count for ln in left_side)
        right_chars = sum(ln.char_count for ln in right_side)
        min_chars = 100 if image_area_ratio >= 0.35 else 55
        if left_chars < min_chars or right_chars < min_chars:
            continue

        # Require genuine vertical overlap between left and right columns.
        left_y0, left_y1 = (
            min(ln.y0 for ln in left_side),
            max(ln.y1 for ln in left_side),
        )
        right_y0, right_y1 = (
            min(ln.y0 for ln in right_side),
            max(ln.y1 for ln in right_side),
        )
        v_overlap = _vertical_overlap_ratio_coords(
            left_y0, left_y1, right_y0, right_y1
        )
        if v_overlap < (0.55 if image_area_ratio >= 0.35 else 0.35):
            continue

        width_balance = min(left_span, right_span) / max(left_span, right_span, 1.0)
        if image_area_ratio >= 0.35 and width_balance < 0.65:
            continue
        char_balance = min(left_chars, right_chars) / max(left_chars, right_chars, 1)
        score = (
            gap_width + 18.0 * v_overlap + 10.0 * width_balance + 6.0 * char_balance
        )
        if score > best_score:
            best_score = score
            best_gap = (left_edge, right_edge)

    if best_gap is None:
        return None, None
    source = "dense_guarded" if image_area_ratio >= 0.35 else "dense"
    return best_gap, source


def _assign_and_order_region_lines(
    region_lines: list[_VisualLine],
    *,
    gutter: tuple[float, float] | None,
    region_index: int,
) -> list[_VisualLine]:
    for ln in region_lines:
        ln.region_index = region_index
        if gutter is None or ln.in_table:
            ln.column = "full"
            continue
        gx0, gx1 = gutter
        if ln.x0 < gx0 and ln.x1 > gx1:
            ln.column = "full"
        elif ln.x1 <= gx1:
            ln.column = "left"
        elif ln.x0 >= gx0:
            ln.column = "right"
        else:
            ln.column = "left" if ln.center_x < (gx0 + gx1) / 2.0 else "right"

    if gutter is None:
        return sorted(region_lines, key=lambda ln: (ln.y0, ln.x0))

    full_lines = sorted(
        (ln for ln in region_lines if ln.column == "full"),
        key=lambda ln: (ln.y0, ln.x0),
    )
    col_lines = [ln for ln in region_lines if ln.column in {"left", "right"}]

    def order_band(band: Iterable[_VisualLine]) -> list[_VisualLine]:
        items = list(band)
        left = sorted(
            (x for x in items if x.column == "left"), key=lambda x: (x.y0, x.x0)
        )
        right = sorted(
            (x for x in items if x.column == "right"), key=lambda x: (x.y0, x.x0)
        )
        return left + right

    if not full_lines:
        return order_band(col_lines)

    ordered: list[_VisualLine] = []
    consumed: set[int] = set()
    band_top = float("-inf")
    for anchor in full_lines:
        band = [
            ln
            for ln in col_lines
            if id(ln) not in consumed and band_top <= ln.center_y < anchor.center_y
        ]
        for ln in band:
            consumed.add(id(ln))
        ordered.extend(order_band(band))
        ordered.append(anchor)
        band_top = anchor.center_y

    tail = [ln for ln in col_lines if id(ln) not in consumed]
    ordered.extend(order_band(tail))
    return ordered


# ---------------------------------------------------------------------------
# Stage 4: Visual-line merging & column margin estimation
# ---------------------------------------------------------------------------


def _join_inline_fragments(
    fragments: list[tuple[str, float, float]], body_font: float
) -> str:
    """Join horizontally co-linear fragments on the same visual baseline."""
    out = ""
    prev_x1 = 0.0
    for text, x0, x1 in fragments:
        part = text.strip()
        if not part:
            continue
        if not out:
            out = part
            prev_x1 = x1
            continue
        gap = x0 - prev_x1
        prev_ch = out[-1]
        cur_ch = part[0]
        # Tabbed / hanging-indent gap or Latin boundary gets a single space.
        wide_gap = gap >= max(body_font * 0.45, 4.0)
        if wide_gap:
            out += " " + part
        elif (
            (_is_han(prev_ch) or prev_ch in "，。、；：）】」％")
            and (_is_han(cur_ch) or cur_ch in "（(「【")
        ) or prev_ch in "（(" or cur_ch in ",.;:)]" or (
            prev_ch.isdigit() and cur_ch in "%％"
        ):
            out += part
        else:
            out += " " + part
        prev_x1 = x1
    return out


def _merge_same_baseline_lines(
    ordered_lines: list[_VisualLine],
    *,
    body_font_size: float,
) -> list[_VisualLine]:
    """Merge fragments sitting on the exact same visual line inside one column."""
    if not ordered_lines:
        return []
    merged: list[_VisualLine] = []
    idx = 0
    while idx < len(ordered_lines):
        head = ordered_lines[idx]
        if head.in_table or head.role in {"header", "footer"}:
            merged.append(head)
            idx += 1
            continue

        group = [head]
        nxt = idx + 1
        while nxt < len(ordered_lines):
            cand = ordered_lines[nxt]
            if (
                cand.in_table
                or cand.role in {"header", "footer"}
                or cand.region_index != head.region_index
                or cand.column != head.column
            ):
                break
            v_ov = _vertical_overlap_ratio_coords(head.y0, head.y1, cand.y0, cand.y1)
            if v_ov < 0.55:
                break
            # Only merge left-to-right or slightly overlapping fragments on the same baseline.
            group.append(cand)
            nxt += 1

        if len(group) == 1:
            merged.append(head)
            idx = nxt
            continue

        group.sort(key=lambda item: item.x0)
        combined_text = _join_inline_fragments(
            [(item.text, item.x0, item.x1) for item in group],
            body_font=max(body_font_size, head.median_font_size, 9.0),
        )
        total_chars = sum(max(item.char_count, 1) for item in group)
        weighted_bold = sum(
            item.bold_ratio * max(item.char_count, 1) for item in group
        ) / max(total_chars, 1)
        med_fonts = [
            item.median_font_size for item in group if item.median_font_size > 0
        ]
        merged.append(
            _VisualLine(
                x0=min(item.x0 for item in group),
                y0=min(item.y0 for item in group),
                x1=max(item.x1 for item in group),
                y1=max(item.y1 for item in group),
                text=combined_text,
                char_count=len(combined_text),
                max_font_size=max(item.max_font_size for item in group),
                median_font_size=(
                    round(statistics.median(med_fonts), 2) if med_fonts else 0.0
                ),
                bold_ratio=round(weighted_bold, 3),
                raw_block_index=min(item.raw_block_index for item in group),
                column=head.column,
                region_index=head.region_index,
                source_lines=[
                    {
                        "text": combined_text,
                        "bbox": [
                            min(item.x0 for item in group),
                            min(item.y0 for item in group),
                            max(item.x1 for item in group),
                            max(item.y1 for item in group),
                        ],
                    }
                ],
            )
        )
        idx = nxt
    return merged


def _estimate_column_bounds(
    lines: list[_VisualLine],
) -> dict[tuple[int, str], tuple[float, float]]:
    """Compute typical left/right margins per (region, column) for indent & short-line cues."""
    buckets: dict[tuple[int, str], list[_VisualLine]] = {}
    for ln in lines:
        if (
            ln.role == "body"
            and not ln.in_table
            and not ln.is_toc_entry
            and ln.char_count >= 12
        ):
            buckets.setdefault((ln.region_index, ln.column), []).append(ln)
    bounds: dict[tuple[int, str], tuple[float, float]] = {}
    for key, group in buckets.items():
        x0s = sorted(ln.x0 for ln in group)
        x1s = sorted(ln.x1 for ln in group)
        # 20th percentile of x0 avoids indented first lines; 85th percentile of x1 avoids short tail lines.
        left = x0s[max(0, int(len(x0s) * 0.20))]
        right = x1s[min(len(x1s) - 1, int(len(x1s) * 0.85))]
        bounds[key] = (left, right)
    return bounds
