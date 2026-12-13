"""Infer column geometry and reading order and merge inline fragments."""

from __future__ import annotations

import statistics
from collections.abc import Iterable
from itertools import pairwise

from ..cleaner import is_han
from ..models import LayoutRegion
from .lines import VisualLine
from .patterns import TOC_LEADER_RE


def vertical_overlap_ratio_coords(
    ay0: float, ay1: float, by0: float, by1: float
) -> float:
    overlap = max(0.0, min(ay1, by1) - max(ay0, by0))
    min_h = max(min(ay1 - ay0, by1 - by0), 1.0)
    return overlap / min_h


def segment_vertical_regions(
    lines: list[VisualLine],
    *,
    body_font_size: float,
) -> list[list[VisualLine]]:
    useful = sorted(
        [ln for ln in lines if ln.role not in {"header", "footer"}],
        key=lambda ln: (ln.y0, ln.x0),
    )
    if not useful:
        return []
    gap_threshold = max(14.0, body_font_size * 1.85)
    regions: list[list[VisualLine]] = []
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


def infer_region_gutter(
    region_lines: list[VisualLine],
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
        and not TOC_LEADER_RE.search(ln.text)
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
        v_overlap = vertical_overlap_ratio_coords(left_y0, left_y1, right_y0, right_y1)
        if v_overlap < (0.55 if image_area_ratio >= 0.35 else 0.35):
            continue

        width_balance = min(left_span, right_span) / max(left_span, right_span, 1.0)
        if image_area_ratio >= 0.35 and width_balance < 0.65:
            continue
        char_balance = min(left_chars, right_chars) / max(left_chars, right_chars, 1)
        score = gap_width + 18.0 * v_overlap + 10.0 * width_balance + 6.0 * char_balance
        if score > best_score:
            best_score = score
            best_gap = (left_edge, right_edge)

    if best_gap is None:
        return None, None
    source = "dense_guarded" if image_area_ratio >= 0.35 else "dense"
    return best_gap, source


def assign_and_order_region_lines(
    region_lines: list[VisualLine],
    *,
    gutter: tuple[float, float] | None,
    region_index: int,
) -> list[VisualLine]:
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

    def order_band(band: Iterable[VisualLine]) -> list[VisualLine]:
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

    ordered: list[VisualLine] = []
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
            (
                (is_han(prev_ch) or prev_ch in "，。、；：）】」％")
                and (is_han(cur_ch) or cur_ch in "（(「【")
            )
            or prev_ch in "（("
            or cur_ch in ",.;:)]"
            or (prev_ch.isdigit() and cur_ch in "%％")
        ):
            out += part
        else:
            out += " " + part
        prev_x1 = x1
    return out


def merge_same_baseline_lines(
    ordered_lines: list[VisualLine],
    *,
    body_font_size: float,
) -> list[VisualLine]:
    """Merge fragments sitting on the exact same visual line inside one column."""
    if not ordered_lines:
        return []
    merged: list[VisualLine] = []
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
            v_ov = vertical_overlap_ratio_coords(head.y0, head.y1, cand.y0, cand.y1)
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
            VisualLine(
                x0=min(item.x0 for item in group),
                y0=min(item.y0 for item in group),
                x1=max(item.x1 for item in group),
                y1=max(item.y1 for item in group),
                text=combined_text,
                char_count=len(combined_text),
                max_font_size=max(item.max_font_size for item in group),
                median_font_size=round(statistics.median(med_fonts), 2)
                if med_fonts
                else 0.0,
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


def estimate_column_bounds(
    lines: list[VisualLine],
) -> dict[tuple[int, str], tuple[float, float]]:
    """Compute typical left/right margins per (region, column) for indent & short-line cues."""
    buckets: dict[tuple[int, str], list[VisualLine]] = {}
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


def order_page_lines(
    lines: list[VisualLine],
    *,
    width: float,
    image_area_ratio: float,
    body_font_size: float,
) -> tuple[list[VisualLine], list[LayoutRegion], str]:
    """Order each vertical region and summarize the resulting page layout."""
    raw_regions = segment_vertical_regions(lines, body_font_size=body_font_size)
    ordered_lines: list[VisualLine] = []
    layout_regions: list[LayoutRegion] = []
    layouts_seen: set[str] = set()
    for r_idx, r_lines in enumerate(raw_regions):
        gutter, gutter_source = infer_region_gutter(
            r_lines,
            page_width=width,
            image_area_ratio=image_area_ratio,
        )
        region_layout = "two_column" if gutter is not None else "single_column"
        layouts_seen.add(region_layout)
        ordered_region = assign_and_order_region_lines(
            r_lines, gutter=gutter, region_index=r_idx
        )
        ordered_lines.extend(ordered_region)
        layout_regions.append(
            LayoutRegion(
                region_index=r_idx,
                y0=round(min(x.y0 for x in r_lines), 2),
                y1=round(max(x.y1 for x in r_lines), 2),
                layout=region_layout,
                gutter_x0=round(gutter[0], 2) if gutter else None,
                gutter_x1=round(gutter[1], 2) if gutter else None,
                gutter_source=gutter_source,
                block_count=len(r_lines),
            )
        )

    if not layouts_seen or layouts_seen == {"single_column"}:
        page_layout = "single_column"
    elif layouts_seen == {"two_column"}:
        page_layout = "two_column"
    else:
        page_layout = "mixed"

    visual_lines = merge_same_baseline_lines(
        ordered_lines, body_font_size=body_font_size
    )
    return visual_lines, layout_regions, page_layout
