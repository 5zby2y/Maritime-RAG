"""Classify headings using PDF bookmarks, typography and text patterns."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from ..cleaner import (
    alphabetic_ratio,
    compact_letters,
    is_han,
    looks_like_caption,
    math_score,
    normalize_title_for_match,
)
from .layout import estimate_column_bounds
from .lines import DocProfile, VisualLine
from .patterns import (
    BAD_LEGAL_REF_PREFIX_RE,
    BAD_LEGAL_TAIL_RE,
    BARE_STRUCTURAL_LABEL_RE,
    CN_APPENDIX_RE,
    CN_OUTLINE_L1_RE,
    CN_OUTLINE_L2_RE,
    CN_PART_RE,
    CN_SECTION_RE,
    DECIMAL_HEADING_RE,
    EN_MAJOR_HEADING_RE,
    EN_SUB_HEADING_RE,
    ENACTMENT_NOTE_RE,
    LIST_ITEM_START_RE,
    MATH_FRAGMENT_ALLOWED_RE,
    MEASURE_START_RE,
    MID_SENTENCE_PUNCT_RE,
    PROSE_CLAUSE_RE,
    SENTENCE_END_CHARS,
    SINGLE_NUM_HEADING_RE,
    SPECIAL_HEADINGS,
    STANDALONE_ENUM_RE,
    TOC_LEADER_RE,
)


def cjk_ratio(text: str) -> float:
    visible = [ch for ch in text if not ch.isspace()]
    if not visible:
        return 0.0
    return sum(is_han(ch) for ch in visible) / len(visible)


def _is_metadata_title_match(text: str, metadata_title: str | None) -> bool:
    if not metadata_title:
        return False
    a = normalize_title_for_match(text)
    b = normalize_title_for_match(metadata_title)
    if not a or not b:
        return False
    if len(a) < 16 and not (len(a) >= 4 and any(is_han(c) for c in a)):
        return False
    if (a in b and len(a) >= len(b) * 0.55) or (b in a and len(b) >= len(a) * 0.55):
        return True
    return SequenceMatcher(None, a, b).ratio() >= 0.72


def _match_pdf_toc(
    text: str,
    *,
    page_num: int,
    toc_by_page: dict[int, list[tuple[int, str]]],
) -> int | None:
    if not toc_by_page:
        return None
    norm = normalize_title_for_match(text)
    if len(norm) < 3:
        return None
    for p in (page_num, page_num - 1, page_num + 1):
        for level, toc_norm in toc_by_page.get(p, ()):
            if norm == toc_norm:
                return level
            if (
                len(norm) >= 8
                and len(toc_norm) >= 8
                and (
                    (norm in toc_norm and len(norm) >= len(toc_norm) * 0.75)
                    or (toc_norm in norm and len(toc_norm) >= len(norm) * 0.75)
                )
            ):
                return level
    return None


def violates_heading_guardrail(
    text: str, *, allow_trailing_comma: bool = False
) -> bool:
    """Ironclad negative guardrail: reject any prose/clause line from becoming a heading."""
    s = text.strip()
    if not s or len(s) < 2:
        return True
    if TOC_LEADER_RE.search(s):
        return True
    cjk_dominant = cjk_ratio(s) >= 0.30
    if len(s) > (80 if cjk_dominant else 145):
        return True
    # Allow bare structural labels like "附录一：" to pass before colon stripping.
    if s.endswith(("：", ":")) and BARE_STRUCTURAL_LABEL_RE.fullmatch(s):
        return False
    end_chars = (
        tuple(ch for ch in SENTENCE_END_CHARS if ch not in {",", "，"})
        if allow_trailing_comma
        else SENTENCE_END_CHARS
    )
    if s.endswith(end_chars):
        return True
    if MID_SENTENCE_PUNCT_RE.search(s):
        return True
    if ENACTMENT_NOTE_RE.match(s) or MEASURE_START_RE.match(s):
        return True
    if BAD_LEGAL_REF_PREFIX_RE.match(s):
        return True
    if PROSE_CLAUSE_RE.search(s):
        return True
    if ("，" in s or "," in s) and len(s) >= (26 if cjk_dominant else 55):
        return True
    if ("“" in s or "”" in s) and len(s) >= 24:
        return True
    return bool(STANDALONE_ENUM_RE.fullmatch(s))


def _looks_like_math_line(ln: VisualLine) -> bool:
    if ln.in_table or ln.role in {
        "header",
        "footer",
        "title",
        "masthead",
        "caption",
        "heading",
    }:
        return False
    text = ln.text.strip()
    if not text or len(text) > 140:
        return False
    if STANDALONE_ENUM_RE.fullmatch(text) or MEASURE_START_RE.match(text):
        return False
    if len(re.findall(r"[A-Za-z]{3,}", text)) >= 3:
        return False
    if not MATH_FRAGMENT_ALLOWED_RE.match(text):
        return False
    if any(ch in text for ch in "=∑∏∫√∞∈∉≤≥≈≠±×÷"):
        return True
    if re.search(r"\b[A-Za-z]{1,4}\s*\([^)]{1,60}\)", text):
        return True
    if (
        len(text) <= 18
        and alphabetic_ratio(text) <= 0.65
        and any(ch in text for ch in "+-−<>|/_^()[]")
    ):
        return True
    return math_score(text) >= 0.05 and alphabetic_ratio(text) < 0.60


def _classify_heading(
    ln: VisualLine,
    *,
    page_num: int,
    body_font_size: float,
    toc_by_page: dict[int, list[tuple[int, str]]],
    isolated_vertical: bool,
    wrapped_into_body: bool,
) -> int | None:
    """Unified heading classifier combining TOC, universal structure, and typography."""
    text = re.sub(r"[ \t\u3000]+", " ", ln.text.strip())
    if violates_heading_guardrail(text):
        return None

    # Signal A: Embedded PDF TOC bookmark match (highest precision).
    toc_level = _match_pdf_toc(text, page_num=page_num, toc_by_page=toc_by_page)
    if toc_level is not None:
        return toc_level

    # Universal geometric guard: a full-width body-font line that wraps directly into
    # a same-font continuation line below it is running prose, never a heading.
    if wrapped_into_body:
        return None

    is_larger = body_font_size > 0 and ln.max_font_size >= body_font_size * 1.15
    is_bold = ln.bold_ratio >= 0.70

    # Signal B1: Chinese legal hierarchy (编/章/部分/附录/节/短标题条).
    m = CN_APPENDIX_RE.match(text)
    if m and len((m.group(2) or "").strip()) <= 45:
        return 2
    m = CN_SECTION_RE.match(text)
    if m:
        _, unit, raw_tail = m.groups()
        tail = (raw_tail or "").lstrip("：:、.．-— ").strip()
        if BAD_LEGAL_TAIL_RE.match(tail):
            return None
        if unit == "条":
            if len(tail) <= 22 and not re.search(r"[，,。；;“”]", tail):
                return 4
            return None
        if len(tail) <= 40:
            return {"编": 2, "章": 2, "部分": 2, "节": 3}[unit]
        return None
    m = CN_PART_RE.match(text)
    if m and len(m.group(2).strip()) <= 45:
        return 2

    # Signal B2: Chinese general outline headings ("一、总体要求", standalone "（一）主要目标").
    m = CN_OUTLINE_L1_RE.match(text)
    if m and len(m.group(2).strip()) <= 36:
        return 2
    m = CN_OUTLINE_L2_RE.match(text)
    if (
        m
        and len(m.group(2).strip()) <= 28
        and (is_bold or is_larger or isolated_vertical)
    ):
        return 3

    # Signal B3: English legal / IMO / ILO hierarchy.
    m = EN_MAJOR_HEADING_RE.match(text)
    if m:
        tail = m.group(3).strip()
        if len(tail) <= 80 and not re.match(
            r"^(?:of|to|in|for|is|are|shall|requires)\b", tail, re.IGNORECASE
        ):
            return 2
    m = EN_SUB_HEADING_RE.match(text)
    if m:
        kw = m.group(1).lower()
        tail = m.group(3).strip()
        if re.match(
            r"^(?:of|to|in|for|is|are|was|were|shall|may|must|applies|requires|provides)\b",
            tail,
            re.IGNORECASE,
        ):
            return None
        if len(tail) <= 85 and (
            is_bold or is_larger or isolated_vertical or len(tail) <= 55
        ):
            return 3 if kw in {"section", "subsection", "standard", "guideline"} else 4

    # Signal B4: Universal special named headings.
    compact = compact_letters(text)
    if compact in SPECIAL_HEADINGS or text.replace(" ", "") in SPECIAL_HEADINGS:
        return 2

    # Signal B5: Decimal numbered sections ("1.2 Objectives", "3.1.2 Scope").
    m = DECIMAL_HEADING_RE.match(text)
    if m:
        num_str, tail = m.groups()
        if len(tail) <= 85 and alphabetic_ratio(tail) >= 0.45:
            starts_title = is_han(tail[0]) or tail[0].isupper()
            if starts_title and (
                is_bold or is_larger or (len(tail) <= 50 and isolated_vertical)
            ):
                return min(5, 1 + len(num_str.split(".")))

    # Signal B6: Single-level numbered heading ("1. General", "1 General", "2. 通则").
    m = SINGLE_NUM_HEADING_RE.match(text)
    if m:
        _, tail = m.groups()
        starts_title = is_han(tail[0]) or tail[0].isupper()
        if (
            starts_title
            and len(tail) <= 55
            and alphabetic_ratio(tail) >= 0.45
            and (is_bold or is_larger or (len(tail) <= 24 and isolated_vertical))
        ):
            return 3

    # Signal C: Adaptive typographic prominence.
    if body_font_size > 0 and len(text) <= 85:
        if ln.max_font_size >= body_font_size * 1.38:
            return 2
        if is_larger and alphabetic_ratio(text) >= 0.40:
            return 2
        if (
            is_bold
            and isolated_vertical
            and len(text) <= 72
            and alphabetic_ratio(text) >= 0.45
        ):
            return 3

    return None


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


def classify_page_lines(
    lines: list[VisualLine],
    *,
    page_num: int,
    page_height: float,
    profile: DocProfile,
    metadata_title: str | None,
) -> None:
    body_font = max(profile.body_font_size, 9.0)
    gap_isolated = max(body_font * 0.55, profile.median_line_gap * 1.45, 5.0)
    para_gap_thresh = max(body_font * 0.48, profile.median_line_gap * 1.40, 5.5)
    col_bounds = estimate_column_bounds(lines)

    for idx, ln in enumerate(lines):
        if ln.role in {"header", "footer"} or ln.in_table:
            continue
        text = ln.text.strip()
        if not text:
            continue

        if TOC_LEADER_RE.search(text):
            ln.is_toc_entry = True
            ln.role = "body"
            continue

        # 1. Document title / masthead on page 1.
        if page_num == 1 and ln.center_y <= page_height * 0.52:
            if _is_metadata_title_match(text, metadata_title):
                ln.role = "title"
                continue
            # Continuation line of a wrapped page-1 title (e.g. "计划》的通知").
            if (
                idx > 0
                and lines[idx - 1].role == "title"
                and abs(ln.max_font_size - lines[idx - 1].max_font_size) <= 1.2
                and ln.y0 - lines[idx - 1].y1 <= max(body_font * 1.2, 16.0)
                and len(text) <= 80
            ):
                ln.role = "title"
                continue
            if (
                profile.body_font_size > 0
                and ln.max_font_size >= profile.body_font_size * 1.35
                and not violates_heading_guardrail(text, allow_trailing_comma=True)
                and len(text) <= 95
            ):
                ln.role = "title"
                continue

        # 2. Figure / table caption.
        if looks_like_caption(text):
            ln.role = "caption"
            continue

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
        isolated_vertical = prev_gap >= gap_isolated or next_gap >= gap_isolated

        # Universal geometric guard: detect full-width body-font line wrapping into next line
        # (including the last line of a page wrapping onto the next page).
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
            elif (
                reaches_right and idx + 1 == len(lines) and ln.y1 >= page_height * 0.72
            ):
                wrapped_into_body = True

        # 3. Unified heading classification.
        level = _classify_heading(
            ln,
            page_num=page_num,
            body_font_size=profile.body_font_size,
            toc_by_page=profile.toc_by_page,
            isolated_vertical=isolated_vertical,
            wrapped_into_body=wrapped_into_body,
        )
        if level is not None:
            ln.role = "heading"
            ln.section_level = level
            if ln.text.endswith(("：", ":")) and BARE_STRUCTURAL_LABEL_RE.fullmatch(
                ln.text
            ):
                ln.text = ln.text.rstrip("：:").strip()
                ln.char_count = len(ln.text)
            continue

        # 4. Displayed mathematical formula fragment.
        if _looks_like_math_line(ln):
            ln.role = "equation"
            continue

        ln.role = "body"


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
