"""Reconstruct paragraphs, lists and cross-page continuations."""

from __future__ import annotations

import re
import statistics
from itertools import pairwise

from ..cleaner import is_han, normalize_text
from ..models import ParsedPage, TextBlock
from .extraction import block_is_inside_table
from .headings import (
    cjk_ratio,
    starts_new_structural_heading,
    violates_heading_guardrail,
)
from .layout import estimate_column_bounds
from .lines import DocProfile, VisualLine
from .patterns import BARE_STRUCTURAL_LABEL_RE, LIST_ITEM_START_RE, STANDALONE_ENUM_RE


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
            (
                (is_han(prev_ch) or prev_ch in "，。、；：）】」％—")
                and (is_han(cur_ch) or cur_ch in "（(「【—")
            )
            or prev_ch in "（("
            or cur_ch in ",.;:)]"
            or (prev_ch.isdigit() and cur_ch in "%％")
        ):
            out += item
        else:
            out += " " + item
    return out


def _lines_to_block(
    lines: list[VisualLine],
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
        median_font_size=round(statistics.median(med_fonts), 2) if med_fonts else 0.0,
        bold_ratio=round(bold_ratio, 3),
        role=role,
        column=lines[0].column,
        region_index=lines[0].region_index,
        source_lines=src_lines,
        section_level=section_level,
    )


def reflow_page_blocks(
    ordered_lines: list[VisualLine],
    *,
    profile: DocProfile,
) -> list[TextBlock]:
    """Assemble classified visual lines into clean, canonical TextBlocks."""
    if not ordered_lines:
        return []

    body_font = max(profile.body_font_size, 9.0)
    para_gap_thresh = max(body_font * 0.48, profile.median_line_gap * 1.40, 5.5)
    heading_gap_thresh = max(body_font * 0.90, profile.median_line_gap * 1.60, 8.0)
    math_gap_thresh = max(body_font * 0.85, 4.0)
    col_bounds = estimate_column_bounds(ordered_lines)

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
                if starts_new_structural_heading(cand.text):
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
                is_bare_label = cur.role == "heading" and bool(
                    BARE_STRUCTURAL_LABEL_RE.fullmatch(cur_text_joined)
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
                    and cjk_ratio(cur_text_joined) >= 0.5
                    and len(cand.text) <= 18
                    and not re.search(r"[。！？!?；;，,：:]", cand.text)
                    and cand.x0 > cur.x0 + body_font * 1.5
                )
                subtitle_attach = (
                    cand.role == "body"
                    and not cand.is_toc_entry
                    and (is_bare_label or is_allcaps_cont or is_cn_wrapped_heading)
                    and not violates_heading_guardrail(cand.text)
                    and not LIST_ITEM_START_RE.match(cand.text)
                    and len(cand.text) <= 85
                )
                if same_role_merge:
                    group.append(cand)
                    nxt += 1
                elif subtitle_attach:
                    if is_bare_label and len(group) == 1:
                        cand_copy = VisualLine(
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
                if LIST_ITEM_START_RE.match(cand.text):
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

        # Preserve line breaks in both equation clusters and TOC entries.
        if cur.role == "equation" or cur.is_toc_entry:
            equation = cur.role == "equation"
            nxt = idx + 1
            while nxt < len(ordered_lines):
                cand = ordered_lines[nxt]
                if cand.region_index != cur.region_index or cand.column != cur.column:
                    break
                if equation:
                    if cand.in_table or cand.role != "equation":
                        break
                    if cand.y0 - ordered_lines[nxt - 1].y1 > math_gap_thresh:
                        break
                elif not cand.is_toc_entry:
                    break
                nxt += 1
            blocks.append(
                _lines_to_block(
                    ordered_lines[idx:nxt],
                    block_index=next_block_id,
                    role="equation" if equation else "body",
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
            if LIST_ITEM_START_RE.match(cand.text) and not STANDALONE_ENUM_RE.fullmatch(
                prev.text.strip()
            ):
                break
            prev_ends_sentence = bool(re.search(r"[。！？!?；;：:.]\s*$", prev.text))
            prev_is_short = prev.x1 < col_right - max(body_font * 2.2, col_width * 0.14)
            cand_indented = cand.x0 - col_left >= max(body_font * 1.15, 14.0)
            # Short line ending with sentence punctuation = clear paragraph end.
            if prev_ends_sentence and (prev_is_short or cand_indented):
                break
            # First-line indent after a terminal-looking or noticeably shorter line.
            if (
                cand_indented
                and prev.x1 < col_right - body_font * 0.8
                and prev_ends_sentence
            ):
                break
            group.append(cand)
            nxt += 1

        blocks.append(_lines_to_block(group, block_index=next_block_id, role="body"))
        next_block_id += 1
        idx = nxt

    return blocks


def mark_cross_page_continuations(pages: list[ParsedPage]) -> None:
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
        if any(block_is_inside_table(prev, t) for t in before.native_tables):
            continue
        if any(block_is_inside_table(curr, t) for t in after.native_tables):
            continue
        if prev.y1 < before.height * 0.62 or curr.y0 > after.height * 0.38:
            continue
        if re.search(r"[。；;！？!?：:.]\s*$", prev.text):
            continue
        if LIST_ITEM_START_RE.match(curr.text):
            continue
        curr.continued_from_previous_page = True
