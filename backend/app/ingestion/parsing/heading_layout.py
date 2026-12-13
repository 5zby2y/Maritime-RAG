"""Use line geometry and neighboring styles to distinguish headings from body text."""

from .lines import VisualLine
from .patterns import (
    CN_APPENDIX_RE,
    CN_OUTLINE_L1_RE,
    CN_PART_RE,
    CN_SECTION_RE,
    DECIMAL_HEADING_RE,
    EN_MAJOR_HEADING_RE,
    EN_SUB_HEADING_RE,
    LIST_ITEM_START_RE,
    SINGLE_NUM_HEADING_RE,
)


def _same_heading_style(a: VisualLine, b: VisualLine) -> bool:
    if a.region_index != b.region_index or a.column != b.column:
        return False
    if (
        a.in_table
        or b.in_table
        or a.role in {"header", "footer"}
        or b.role in {"header", "footer"}
    ):
        return False
    return abs(a.max_font_size - b.max_font_size) <= 1.0 and (a.bold_ratio >= 0.70) == (
        b.bold_ratio >= 0.70
    )


def isolated_heading(
    lines: list[VisualLine],
    idx: int,
    body_font: float,
    para_gap_thresh: float,
    gap_isolated: float,
) -> bool:
    ln = lines[idx]
    # Compute vertical isolation at the same-style run level so multi-line bold/large
    # titles both inherit the whitespace surrounding the heading group.
    run_start = idx
    while (
        run_start > 0
        and _same_heading_style(lines[run_start - 1], ln)
        and lines[run_start].y0 - lines[run_start - 1].y1 <= para_gap_thresh * 1.35
        and (ln.bold_ratio >= 0.70 or ln.max_font_size >= body_font * 1.15)
    ):
        run_start -= 1
    run_end = idx
    while (
        run_end + 1 < len(lines)
        and _same_heading_style(lines[run_end + 1], ln)
        and lines[run_end + 1].y0 - lines[run_end].y1 <= para_gap_thresh * 1.35
        and (ln.bold_ratio >= 0.70 or ln.max_font_size >= body_font * 1.15)
    ):
        run_end += 1

    prev_gap = (
        lines[run_start].y0 - lines[run_start - 1].y1
        if run_start > 0
        and lines[run_start - 1].region_index == ln.region_index
        and lines[run_start - 1].column == ln.column
        and lines[run_start - 1].role not in {"header", "footer"}
        else gap_isolated + 1.0
    )
    next_gap = (
        lines[run_end + 1].y0 - lines[run_end].y1
        if run_end + 1 < len(lines)
        and lines[run_end + 1].region_index == ln.region_index
        and lines[run_end + 1].column == ln.column
        and lines[run_end + 1].role not in {"header", "footer"}
        else gap_isolated + 1.0
    )
    return prev_gap >= gap_isolated or next_gap >= gap_isolated


def wraps_into_body(
    lines: list[VisualLine],
    idx: int,
    body_font: float,
    para_gap_thresh: float,
    col_bounds: dict,
    page_height: float,
) -> bool:
    ln = lines[idx]
    wrapped_into_body = False
    if ln.max_font_size < body_font * 1.12 and ln.bold_ratio < 0.65:
        col_left, col_right = col_bounds.get(
            (ln.region_index, ln.column), (ln.x0, ln.x1)
        )
        reaches_right = (
            ln.x0 <= col_left + body_font * 3.0
            and ln.x1 >= col_right - max(body_font * 1.8, 18.0)
        )
        if reaches_right and idx + 1 < len(lines):
            nxt = lines[idx + 1]
            if (
                not nxt.in_table
                and nxt.role not in {"header", "footer"}
                and nxt.region_index == ln.region_index
                and nxt.column == ln.column
                and nxt.max_font_size < body_font * 1.12
                and nxt.bold_ratio < 0.65
                and nxt.y0 - ln.y1 <= para_gap_thresh
                and nxt.x0 <= col_left + max(body_font * 0.9, 10.0)
                and not LIST_ITEM_START_RE.match(nxt.text)
                and not starts_new_structural_heading(nxt.text)
            ):
                wrapped_into_body = True
        elif reaches_right and idx + 1 == len(lines) and ln.y1 >= page_height * 0.72:
            wrapped_into_body = True

    return wrapped_into_body


def starts_new_structural_heading(text: str) -> bool:
    s = text.strip()
    return bool(
        CN_SECTION_RE.match(s)
        or CN_PART_RE.match(s)
        or CN_APPENDIX_RE.match(s)
        or CN_OUTLINE_L1_RE.match(s)
        or EN_MAJOR_HEADING_RE.match(s)
        or EN_SUB_HEADING_RE.match(s)
        or DECIMAL_HEADING_RE.match(s)
        or SINGLE_NUM_HEADING_RE.match(s)
    )
