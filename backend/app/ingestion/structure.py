"""Structural classification, heading guardrails, paragraph reflow, and cross-page links."""

from __future__ import annotations

import re
import statistics
from difflib import SequenceMatcher
from itertools import pairwise

from .cleaner import (
    _alphabetic_ratio,
    _compact_letters,
    _looks_like_caption,
    _looks_like_page_number,
    _normalize_title_for_match,
    normalize_text,
)
from .layout import (
    _TOC_LEADER_RE,
    _block_is_inside_table,
    _DocProfile,
    _estimate_column_bounds,
    _is_han,
    _VisualLine,
)
from .models import ParsedPage, TextBlock

# ---------------------------------------------------------------------------
# Minimal structural & layout pattern table
# ---------------------------------------------------------------------------

_CN_ORD = r"[\d零〇一二三四五六七八九十百千万两]+|[IVXLCDM]+|[A-Z]"

# Chinese structural headings: 编/章/节/条/部分/附录
_CN_HEADING_RE = re.compile(
    rf"^\s*(?:"
    rf"第\s*(?:{_CN_ORD})\s*(编|章|节|条|部分)"
    rf"|(?:[A-Z]|[IVXLCDM]+)\s*(部分)"
    rf"|(附\s*录)\s*(?:{_CN_ORD})"
    rf")(?:\s*[：:、.．\-—－]?\s*(.*))?$",
    re.IGNORECASE,
)

# Chinese outline headings: "一、..." (L1) and "（一）..." (L2)
_CN_OUTLINE_RE = re.compile(
    r"^\s*(?:([一二三四五六七八九十百]+)[、.．]|（([一二三四五六七八九十]+)）)\s*(\S.*)$"
)

# English structural headings: require Capitalized or ALL-CAPS keyword and
# case-sensitive identifier so mid-sentence lowercase words never match.
_EN_HEADING_RE = re.compile(
    r"^\s*(?:PART|Part|TITLE|Title|BOOK|Book|CHAPTER|Chapter|ANNEX|Annex|APPENDIX|Appendix|"
    r"SECTION|Section|SUBSECTION|Subsection|ARTICLE|Article|REGULATION|Regulation|"
    r"STANDARD|Standard|GUIDELINE|Guideline|RULE|Rule)\s+"
    r"([A-Z]?\d+(?:\.\d+)*[A-Za-z]?|[IVXLCDM]+|[A-Z])(?:\s*[-—–.:]\s*|\s+|$)(.*)$"
)

# Numbered section headings: decimal ("1.2 Title") or single-level ("1. Title")
_NUMBERED_HEADING_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)+|[1-9]\d?)(?:[.．、]\s*|\s+)([^\W\d_].*)$"
)

_PAREN_ENUM = r"[（(](?:[a-zA-Z]|[ivxIVX]{1,4}|[一二三四五六七八九十]{1,3}|\d{1,3})[）)]"

# Paragraph / list item start markers (for reflow & cross-page boundaries)
_LIST_ITEM_START_RE = re.compile(
    rf"^(?:"
    rf"第\s*(?:{_CN_ORD})\s*条(?:\s|$)|"
    rf"{_PAREN_ENUM}|"
    r"[一二三四五六七八九十]+[、.．]\s*\S|"
    r"\d{1,3}(?:\.\d{1,3})*[.．、]\s*[^\d\s]|"
    r"\.\d{1,2}\s+\S|"
    r"[•●▪▫◦◆◇■□\-–—]\s+\S|"
    r"(?i:Article|Regulation|Rule|Standard|Guideline)\s+[A-Z]?\d+\b"
    r")"
)

_STANDALONE_ENUM_RE = re.compile(
    rf"^(?:{_PAREN_ENUM}|\d{{1,2}}[.．、]|\.\d{{1,2}})$"
)

_SENTENCE_END_CHARS = ("。", ".", "；", ";", "，", ",", "：", ":", "!", "！", "?", "？")
_STRONG_MATH_CHARS = set("=∑∏∫√∞∈∉≤≥≈≠±×÷∂∆∇→←↔")
_EN_MAJOR_KEYWORDS = {"part", "title", "book", "chapter", "annex", "appendix"}
_EN_PROSE_TAIL_WORDS = {
    "of",
    "to",
    "in",
    "for",
    "is",
    "are",
    "was",
    "were",
    "shall",
    "may",
    "must",
    "applies",
    "requires",
    "provides",
}
_CN_LEGAL_TAIL_STOP_PREFIXES = (
    "的",
    "中",
    "所",
    "规定",
    "要求",
    "按照",
    "根据",
    "适用于",
    "之",
    "应当",
    "必须",
    "不得",
    "禁止",
)

_SPECIAL_HEADINGS = {
    "abstract",
    "articleinfo",
    "keywords",
    "preamble",
    "foreword",
    "preface",
    "purpose",
    "scope",
    "general",
    "definitions",
    "introduction",
    "background",
    "summary",
    "executivesummary",
    "contents",
    "tableofcontents",
    "methods",
    "method",
    "methodology",
    "materialsandmethods",
    "results",
    "discussion",
    "conclusions",
    "conclusion",
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
    "funding",
    "dataavailability",
    "annex",
    "appendix",
    "前言",
    "引言",
    "目录",
    "总则",
    "附则",
    "附件",
    "附录",
    "参考文献",
}


# ---------------------------------------------------------------------------
# Stage 5: Unified semantic role & heading classification
# ---------------------------------------------------------------------------


def _cjk_ratio(text: str) -> float:
    visible = [ch for ch in text if not ch.isspace()]
    if not visible:
        return 0.0
    return sum(_is_han(ch) for ch in visible) / len(visible)


def _is_metadata_title_match(text: str, metadata_title: str | None) -> bool:
    if not metadata_title:
        return False
    a = _normalize_title_for_match(text)
    b = _normalize_title_for_match(metadata_title)
    if not a or not b:
        return False
    if len(a) < 16 and not (len(a) >= 4 and any(_is_han(c) for c in a)):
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
    norm = _normalize_title_for_match(text)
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


def _is_bare_structural_label(text: str) -> bool:
    """True for a standalone label like '附录一：', 'Regulation 3', or 'PART II' with no subtitle."""
    s = text.strip()
    m = _CN_HEADING_RE.match(s)
    if m:
        unit = (m.group(1) or m.group(2) or m.group(3) or "").replace(" ", "")
        tail = (m.group(4) or "").strip()
        return unit == "附录" and not tail
    m = _EN_HEADING_RE.match(s)
    if m:
        return not m.group(2).strip()
    return False


def _violates_heading_guardrail(
    text: str, *, allow_trailing_comma: bool = False
) -> bool:
    """Universal negative guardrail: reject obvious prose lines from becoming headings."""
    s = text.strip()
    if not s or len(s) < 2:
        return True
    if _TOC_LEADER_RE.search(s):
        return True
    cjk_dominant = _cjk_ratio(s) >= 0.30
    if len(s) > (80 if cjk_dominant else 145):
        return True
    # Allow bare structural labels like "附录一：" to pass before colon stripping.
    if s.endswith(("：", ":")) and _is_bare_structural_label(s):
        return False
    end_chars = (
        tuple(ch for ch in _SENTENCE_END_CHARS if ch not in {",", "，"})
        if allow_trailing_comma
        else _SENTENCE_END_CHARS
    )
    if s.endswith((*end_chars, ".)", ".”", "。）", ".’")):
        return True
    if any(ch in s for ch in "。；;"):
        return True
    if ("，" in s or "," in s) and len(s) >= (26 if cjk_dominant else 75):
        return True
    if ("“" in s or "”" in s) and len(s) >= 24:
        return True
    return bool(_STANDALONE_ENUM_RE.fullmatch(s))


def _looks_like_math_line(ln: _VisualLine) -> bool:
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
    if not text or len(text) < 3 or len(text) > 140:
        return False
    if any(_is_han(ch) for ch in text):
        return False
    if _STANDALONE_ENUM_RE.fullmatch(text) or _looks_like_page_number(text):
        return False
    if "http" in text.lower() or "@" in text:
        return False
    if len(re.findall(r"[A-Za-z]{3,}", text)) >= 3:
        return False
    return any(ch in _STRONG_MATH_CHARS for ch in text)


def _classify_heading(
    ln: _VisualLine,
    *,
    page_num: int,
    body_font_size: float,
    toc_by_page: dict[int, list[tuple[int, str]]],
    isolated_vertical: bool,
    wrapped_into_body: bool,
) -> int | None:
    """Unified heading classifier combining TOC, universal structure, and typography."""
    text = re.sub(r"[ \t\u3000]+", " ", ln.text.strip())
    if not text or len(text) < 2 or _TOC_LEADER_RE.search(text):
        return None

    # Signal A: Embedded PDF TOC bookmark match (highest precision — evaluate before
    # prose/comma heuristics so real multi-clause titles in PDF outlines are preserved).
    toc_level = _match_pdf_toc(text, page_num=page_num, toc_by_page=toc_by_page)
    if toc_level is not None and not text.endswith(
        ("。", "；", ";", "!", "！", "?", "？")
    ):
        return toc_level

    if _violates_heading_guardrail(text):
        return None

    # Universal geometric guard: a full-width body-font line that wraps directly into
    # a same-font continuation line below it is running prose, never a heading.
    if wrapped_into_body:
        return None

    is_larger = body_font_size > 0 and (
        ln.median_font_size >= body_font_size * 1.15
        or (isolated_vertical and ln.max_font_size >= body_font_size * 1.15)
    )
    is_bold = ln.bold_ratio >= 0.70

    # Signal B1: Chinese structural hierarchy (编/章/部分/附录/节/短标题条).
    m = _CN_HEADING_RE.match(text)
    if m:
        unit = (m.group(1) or m.group(2) or m.group(3) or "").replace(" ", "")
        tail = (m.group(4) or "").lstrip("：:、.．-—－ ").strip()
        if unit == "附录":
            return 2 if len(tail) <= 45 else None
        if tail.startswith(_CN_LEGAL_TAIL_STOP_PREFIXES):
            return None
        if unit == "条":
            if len(tail) <= 22 and not any(ch in tail for ch in "，,。；;“”"):
                return 4
            return None
        limit = 45 if unit == "部分" else 40
        if len(tail) <= limit:
            return {"编": 2, "章": 2, "部分": 2, "节": 3}[unit]
        return None

    # Signal B2: Chinese general outline headings ("一、总体要求", standalone "（一）主要目标").
    m = _CN_OUTLINE_RE.match(text)
    if m:
        l1, _, tail = m.groups()
        tail = tail.strip()
        if l1 is not None:
            if len(tail) <= 36:
                return 2
        elif len(tail) <= 28 and (is_bold or is_larger or isolated_vertical):
            return 3

    # Signal B3: English legal / IMO / ILO hierarchy.
    m = _EN_HEADING_RE.match(text)
    if m:
        kw = text.split(None, 1)[0].lower()
        tail = m.group(2).strip()
        first_word = tail.split(None, 1)[0].rstrip(".,:;").lower() if tail else ""
        if first_word in _EN_PROSE_TAIL_WORDS:
            return None
        if kw in _EN_MAJOR_KEYWORDS:
            if len(tail) <= 85:
                return 2
        elif len(tail) <= 85 and (
            is_bold or is_larger or isolated_vertical or len(tail) <= 55
        ):
            return (
                3
                if kw in {"section", "subsection", "standard", "guideline"}
                else 4
            )

    # Signal B4: Universal special named headings.
    compact = _compact_letters(text)
    if compact in _SPECIAL_HEADINGS or text.replace(" ", "") in _SPECIAL_HEADINGS:
        return 2

    # Signal B5: Decimal ("1.2 Objectives") or single-level ("1. General") numbered headings.
    m = _NUMBERED_HEADING_RE.match(text)
    if m:
        num_str, tail = m.groups()
        starts_title = _is_han(tail[0]) or tail[0].isupper()
        if starts_title and _alphabetic_ratio(tail) >= 0.45:
            if "." in num_str:
                if len(tail) <= 85 and (
                    is_bold
                    or is_larger
                    or (len(tail) <= 50 and isolated_vertical)
                ):
                    return min(5, 1 + len(num_str.split(".")))
            elif len(tail) <= 55 and (
                is_bold or is_larger or (len(tail) <= 24 and isolated_vertical)
            ):
                return 3

    # Signal C: Adaptive typographic prominence.
    if body_font_size > 0 and len(text) <= 85 and not text[0].islower():
        if ln.median_font_size >= body_font_size * 1.38:
            return 2
        if is_larger and _alphabetic_ratio(text) >= 0.40:
            return 2
        if (
            is_bold
            and isolated_vertical
            and len(text) <= 72
            and _alphabetic_ratio(text) >= 0.45
        ):
            return 3

    return None


def _same_heading_style(a: _VisualLine, b: _VisualLine) -> bool:
    if a.region_index != b.region_index or a.column != b.column:
        return False
    if (
        a.in_table
        or b.in_table
        or a.role in {"header", "footer"}
        or b.role in {"header", "footer"}
    ):
        return False
    return abs(a.max_font_size - b.max_font_size) <= 1.0 and (
        a.bold_ratio >= 0.70
    ) == (b.bold_ratio >= 0.70)


def _classify_page_lines(
    lines: list[_VisualLine],
    *,
    page_num: int,
    page_height: float,
    profile: _DocProfile,
    metadata_title: str | None,
) -> None:
    body_font = max(profile.body_font_size, 9.0)
    gap_isolated = max(body_font * 0.55, profile.median_line_gap * 1.45, 5.0)
    para_gap_thresh = max(body_font * 0.48, profile.median_line_gap * 1.40, 5.5)
    col_bounds = _estimate_column_bounds(lines)

    for idx, ln in enumerate(lines):
        if ln.role in {"header", "footer"} or ln.in_table:
            continue
        text = ln.text.strip()
        if not text:
            continue

        if _TOC_LEADER_RE.search(text):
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
                and not _violates_heading_guardrail(text, allow_trailing_comma=True)
                and len(text) <= 95
            ):
                ln.role = "title"
                continue

        # 2. Figure / table caption.
        if _looks_like_caption(text):
            ln.role = "caption"
            continue

        # Compute vertical isolation at the same-style run level so multi-line bold/large
        # titles both inherit the whitespace surrounding the heading group.
        run_start = idx
        while (
            run_start > 0
            and _same_heading_style(lines[run_start - 1], ln)
            and lines[run_start].y0 - lines[run_start - 1].y1
            <= para_gap_thresh * 1.35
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
        if ln.median_font_size < body_font * 1.12 and ln.bold_ratio < 0.65:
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
                    and nxt.median_font_size < body_font * 1.12
                    and nxt.bold_ratio < 0.65
                    and nxt.y0 - ln.y1 <= para_gap_thresh
                    and nxt.x0 <= col_left + max(body_font * 0.9, 10.0)
                    and not _LIST_ITEM_START_RE.match(nxt.text)
                    and not _starts_new_structural_heading(nxt.text)
                ):
                    wrapped_into_body = True
            elif (
                reaches_right
                and idx + 1 == len(lines)
                and ln.y1 >= page_height * 0.72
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
            if ln.text.endswith(("：", ":")) and _is_bare_structural_label(ln.text):
                ln.text = ln.text.rstrip("：:").strip()
                ln.char_count = len(ln.text)
            continue

        # 4. Displayed mathematical formula fragment.
        if _looks_like_math_line(ln):
            ln.role = "equation"
            continue

        ln.role = "body"


# ---------------------------------------------------------------------------
# Stage 6: Paragraph reflow, multi-line heading merge & cross-page links
# ---------------------------------------------------------------------------


def _join_wrapped_lines(lines: list[str]) -> str:
    """Join wrapped visual lines with CJK/Latin/hyphenation awareness."""
    out = ""
    for raw in lines:
        item = raw.strip()
        if not item:
            continue
        if not out:
            out = item
            continue
        # Repair English end-of-line hyphenation (e.g. "transpor-" + "tation").
        if (
            out.endswith("-")
            and len(out) >= 2
            and out[-2].isalpha()
            and item[0].islower()
        ):
            out = out[:-1] + item
            continue
        prev_ch = out[-1]
        cur_ch = item[0]
        if (
            (_is_han(prev_ch) or prev_ch in "，。、；：）】」％—")
            and (_is_han(cur_ch) or cur_ch in "（(「【—")
        ) or prev_ch in "（(" or cur_ch in ",.;:)]" or (
            prev_ch.isdigit() and cur_ch in "%％"
        ):
            out += item
        else:
            out += " " + item
    return out


def _starts_new_structural_heading(text: str) -> bool:
    s = text.strip()
    if (
        _CN_HEADING_RE.match(s)
        or _EN_HEADING_RE.match(s)
        or _NUMBERED_HEADING_RE.match(s)
    ):
        return True
    m = _CN_OUTLINE_RE.match(s)
    return bool(m and m.group(1) is not None)


def _lines_to_block(
    lines: list[_VisualLine],
    *,
    block_index: int,
    role: str,
    section_level: int | None = None,
    join_with_newline: bool = False,
) -> TextBlock:
    if join_with_newline:
        text = normalize_text("\n".join(ln.text for ln in lines))
    else:
        text = normalize_text(_join_wrapped_lines([ln.text for ln in lines]))

    total_chars = sum(max(ln.char_count, 1) for ln in lines)
    bold_ratio = sum(ln.bold_ratio * max(ln.char_count, 1) for ln in lines) / max(
        total_chars, 1
    )
    med_fonts = [ln.median_font_size for ln in lines if ln.median_font_size > 0]
    src_lines = [entry for ln in lines for entry in ln.source_lines]

    return TextBlock(
        block_index=block_index,
        x0=round(min(ln.x0 for ln in lines), 2),
        y0=round(min(ln.y0 for ln in lines), 2),
        x1=round(max(ln.x1 for ln in lines), 2),
        y1=round(max(ln.y1 for ln in lines), 2),
        text=text,
        char_count=len(text),
        max_font_size=round(max(ln.max_font_size for ln in lines), 2),
        median_font_size=(
            round(statistics.median(med_fonts), 2) if med_fonts else 0.0
        ),
        bold_ratio=round(bold_ratio, 3),
        role=role,
        column=lines[0].column,
        region_index=lines[0].region_index,
        source_lines=src_lines,
        section_level=section_level,
    )


def _reflow_page_blocks(
    ordered_lines: list[_VisualLine],
    *,
    profile: _DocProfile,
) -> list[TextBlock]:
    """Assemble classified visual lines into clean, canonical TextBlocks."""
    if not ordered_lines:
        return []

    body_font = max(profile.body_font_size, 9.0)
    para_gap_thresh = max(body_font * 0.48, profile.median_line_gap * 1.40, 5.5)
    heading_gap_thresh = max(body_font * 0.90, profile.median_line_gap * 1.60, 8.0)
    math_gap_thresh = max(body_font * 0.85, 4.0)
    col_bounds = _estimate_column_bounds(ordered_lines)

    blocks: list[TextBlock] = []
    idx = 0
    next_block_id = 0

    while idx < len(ordered_lines):
        cur = ordered_lines[idx]
        if cur.role in {"header", "footer"}:
            idx += 1
            continue

        # Table interior lines stay separate (not merged with prose) so reading-order
        # table replacement in Markdown/Chunker stays exact.
        if cur.in_table:
            blocks.append(
                _lines_to_block([cur], block_index=next_block_id, role="body")
            )
            next_block_id += 1
            idx += 1
            continue

        # Multi-line wrapped title / heading merging + bare label subtitle attachment.
        if cur.role in {"title", "masthead", "heading"}:
            group = [cur]
            nxt = idx + 1
            while nxt < len(ordered_lines):
                cand = ordered_lines[nxt]
                if (
                    cand.in_table
                    or cand.region_index != cur.region_index
                    or cand.column != cur.column
                ):
                    break
                if cand.y0 - group[-1].y1 > heading_gap_thresh:
                    break
                if _starts_new_structural_heading(cand.text):
                    break
                if sum(x.char_count for x in group) + cand.char_count > 140:
                    break
                same_role_merge = (
                    cand.role == cur.role
                    and cand.section_level == cur.section_level
                    and abs(cand.max_font_size - cur.max_font_size) <= 1.5
                )
                # Attach an immediately following title-like subtitle to a bare structural label
                # (e.g. "Regulation 3" + "Exceptions and exemptions", "附录一" + subtitle,
                # or all-caps continuation "PART II SEAFARERS' HOURS OF WORK" + "AND HOURS OF REST").
                cur_text_joined = " ".join(x.text for x in group).strip()
                is_bare_label = cur.role == "heading" and _is_bare_structural_label(
                    cur_text_joined
                )
                is_allcaps_cont = (
                    cur.role == "heading"
                    and cur_text_joined.isupper()
                    and cand.text.isupper()
                    and len(cand.text) <= 65
                )
                is_cn_wrapped_heading = (
                    cur.role == "heading"
                    and cur.section_level in {2, 3}
                    and len(group) == 1
                    and _cjk_ratio(cur_text_joined) >= 0.5
                    and len(cand.text) <= 18
                    and not re.search(r"[。！？!?；;，,：:]", cand.text)
                    and cand.x0 > cur.x0 + body_font * 1.5
                )
                _, col_right_h = col_bounds.get(
                    (cur.region_index, cur.column), (cand.x0, cand.x1)
                )
                cand_wraps_into_body = (
                    cand.median_font_size < body_font * 1.12
                    and cand.bold_ratio < 0.65
                    and cand.x1 >= col_right_h - max(body_font * 2.2, 20.0)
                    and nxt + 1 < len(ordered_lines)
                    and ordered_lines[nxt + 1].role == "body"
                    and ordered_lines[nxt + 1].region_index == cand.region_index
                    and ordered_lines[nxt + 1].column == cand.column
                    and ordered_lines[nxt + 1].y0 - cand.y1 <= para_gap_thresh
                    and not _LIST_ITEM_START_RE.match(ordered_lines[nxt + 1].text)
                )
                subtitle_attach = (
                    cand.role == "body"
                    and not cand.is_toc_entry
                    and not cand_wraps_into_body
                    and (is_bare_label or is_allcaps_cont or is_cn_wrapped_heading)
                    and not _violates_heading_guardrail(cand.text)
                    and not _LIST_ITEM_START_RE.match(cand.text)
                    and len(cand.text) <= 85
                )
                if same_role_merge:
                    group.append(cand)
                    nxt += 1
                elif subtitle_attach:
                    if is_bare_label and len(group) == 1:
                        cand_copy = _VisualLine(
                            **{**cand.__dict__, "text": f"- {cand.text}"}
                        )
                        group.append(cand_copy)
                    else:
                        group.append(cand)
                    nxt += 1
                    # Allow a 2nd wrapped subtitle line only if short & not starting prose.
                    if not is_allcaps_cont:
                        break
                else:
                    break
            blocks.append(
                _lines_to_block(
                    group,
                    block_index=next_block_id,
                    role=cur.role,
                    section_level=cur.section_level,
                )
            )
            next_block_id += 1
            idx = nxt
            continue

        # Captions can wrap onto 2–3 closely spaced lines.
        if cur.role == "caption":
            group = [cur]
            nxt = idx + 1
            while nxt < len(ordered_lines):
                cand = ordered_lines[nxt]
                if (
                    cand.in_table
                    or cand.role != "body"
                    or cand.region_index != cur.region_index
                    or cand.column != cur.column
                ):
                    break
                if cand.y0 - group[-1].y1 > para_gap_thresh * 0.85:
                    break
                if abs(cand.median_font_size - cur.median_font_size) > 1.2:
                    break
                if _LIST_ITEM_START_RE.match(cand.text):
                    break
                if sum(x.char_count for x in group) + cand.char_count > 420:
                    break
                group.append(cand)
                nxt += 1
            blocks.append(
                _lines_to_block(group, block_index=next_block_id, role="caption")
            )
            next_block_id += 1
            idx = nxt
            continue

        # Equation cluster merging.
        if cur.role == "equation":
            group = [cur]
            nxt = idx + 1
            while nxt < len(ordered_lines):
                cand = ordered_lines[nxt]
                if (
                    cand.in_table
                    or cand.role != "equation"
                    or cand.region_index != cur.region_index
                    or cand.column != cur.column
                ):
                    break
                if cand.y0 - group[-1].y1 > math_gap_thresh:
                    break
                group.append(cand)
                nxt += 1
            blocks.append(
                _lines_to_block(
                    group,
                    block_index=next_block_id,
                    role="equation",
                    join_with_newline=True,
                )
            )
            next_block_id += 1
            idx = nxt
            continue

        # TOC dot-leader entries: group consecutive TOC lines with newline separation.
        if cur.is_toc_entry:
            group = [cur]
            nxt = idx + 1
            while nxt < len(ordered_lines):
                cand = ordered_lines[nxt]
                if (
                    not cand.is_toc_entry
                    or cand.region_index != cur.region_index
                    or cand.column != cur.column
                ):
                    break
                group.append(cand)
                nxt += 1
            blocks.append(
                _lines_to_block(
                    group,
                    block_index=next_block_id,
                    role="body",
                    join_with_newline=True,
                )
            )
            next_block_id += 1
            idx = nxt
            continue

        # Ordinary body paragraph reflow.
        group = [cur]
        nxt = idx + 1
        col_left, col_right = col_bounds.get(
            (cur.region_index, cur.column), (cur.x0, cur.x1)
        )
        col_width = max(col_right - col_left, body_font * 8.0)

        while nxt < len(ordered_lines):
            cand = ordered_lines[nxt]
            prev = group[-1]
            if (
                cand.in_table
                or cand.role != "body"
                or cand.is_toc_entry
                or cand.region_index != cur.region_index
                or cand.column != cur.column
            ):
                break
            vgap = cand.y0 - prev.y1
            if vgap > para_gap_thresh or vgap < -body_font * 0.6:
                break
            # Explicit new article / list item always starts a new paragraph block.
            if _LIST_ITEM_START_RE.match(
                cand.text
            ) and not _STANDALONE_ENUM_RE.fullmatch(prev.text.strip()):
                break
            prev_ends_sentence = bool(re.search(r"[。！？!?；;：:.]\s*$", prev.text))
            prev_is_short = prev.x1 < col_right - max(
                body_font * 2.2, col_width * 0.14
            )
            cand_indented = cand.x0 - col_left >= max(body_font * 1.15, 14.0)
            # Short line ending with sentence punctuation or indented next line = clear paragraph end.
            if prev_ends_sentence and (prev_is_short or cand_indented):
                break
            group.append(cand)
            nxt += 1

        blocks.append(_lines_to_block(group, block_index=next_block_id, role="body"))
        next_block_id += 1
        idx = nxt

    return blocks


def _mark_cross_page_continuations(pages: list[ParsedPage]) -> None:
    """Flag genuine cross-page paragraph continuations for downstream chunking."""
    for before, after in pairwise(pages):
        if not (
            before.route.startswith("pymupdf") and after.route.startswith("pymupdf")
        ):
            continue
        prev = next(
            (b for b in reversed(before.blocks) if b.role not in {"header", "footer"}),
            None,
        )
        curr = next(
            (b for b in after.blocks if b.role not in {"header", "footer"}),
            None,
        )
        if not prev or not curr or prev.role != "body" or curr.role != "body":
            continue
        if any(_block_is_inside_table(prev, t) for t in before.native_tables):
            continue
        if any(_block_is_inside_table(curr, t) for t in after.native_tables):
            continue
        if prev.y1 < before.height * 0.62 or curr.y0 > after.height * 0.38:
            continue
        if re.search(r"[。；;！？!?：:.]\s*$", prev.text):
            continue
        if _LIST_ITEM_START_RE.match(curr.text):
            continue
        curr.continued_from_previous_page = True
