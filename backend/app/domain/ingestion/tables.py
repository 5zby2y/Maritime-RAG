"""Native PDF table detection, grid extraction, and Markdown rendering."""

from __future__ import annotations

import logging
import re
from bisect import bisect_right
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import pymupdf

logger = logging.getLogger("maritime_rag.native_tables")
_MULTI_SPACE_RE = re.compile(r"[ \t\u00A0\u3000]+")


@dataclass
class NativeTable:
    """Structured table extracted directly from a digital PDF page."""

    table_index: int
    bbox: tuple[float, float, float, float]
    headers: list[str]
    rows: list[list[str]]
    markdown: str


@dataclass
class TableLines:
    rect: pymupdf.Rect
    header_bottom: float


def text_lines(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    result = []
    raw = page.get_text(
        "dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    )
    for block in raw.get("blocks", []):
        for line in block.get("lines", []):
            text = "".join(
                span.get("text", "") for span in line.get("spans", [])
            ).strip()
            if text:
                result.append((pymupdf.Rect(line["bbox"]), text))
    return result


def ruled_regions(page: pymupdf.Page, captions: list[pymupdf.Rect]) -> list[TableLines]:
    rules = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l":
                a, b = item[1:3]
                if abs(a.y - b.y) <= 1 and abs(a.x - b.x) >= 72:
                    rules.append((min(a.x, b.x), max(a.x, b.x), (a.y + b.y) / 2))
            elif item[0] == "re":
                rect = item[1]
                if rect.height <= 2 and rect.width >= 72:
                    rules.append((rect.x0, rect.x1, (rect.y0 + rect.y1) / 2))
    regions = []
    for caption in captions:
        nearby = [
            r
            for r in rules
            if 0 <= r[2] - caption.y1 <= 30
            and r[0] <= caption.x0 + 4
            and r[1] >= caption.x0 + 40
        ]
        if not nearby:
            continue
        top = min(nearby, key=lambda r: r[2])
        # Collapse doubled rules (PDFs often stroke the same border twice).
        same_width = sorted(
            r[2]
            for r in rules
            if r[2] >= top[2] - 1 and abs(r[0] - top[0]) < 3 and abs(r[1] - top[1]) < 3
        )
        matching = []
        for y in same_width:
            if not matching or y - matching[-1] > 2:
                matching.append(y)
        if len(matching) < 2:
            continue
        y0 = matching[0]
        # A grouped header may have several overlapping partial rules.
        header_candidates = sorted(
            {
                r[2]
                for r in rules
                if 6 <= r[2] - y0 <= 70 and r[0] >= top[0] - 3 and r[1] <= top[1] + 3
            }
        )
        header_bottom = None
        for y in header_candidates:
            spans = sorted((r[0], r[1]) for r in rules if abs(r[2] - y) <= 1)
            edge = top[0]
            for left, right in spans:
                if left <= edge + 3:
                    edge = max(edge, right)
            if edge >= top[1] - 3:
                header_bottom = y
                break
        if header_bottom is None:
            continue
        bottoms = [y for y in matching if y > header_bottom + 8]
        if not bottoms:
            continue
        bottom = min(bottoms)
        # A later table's caption must not occur inside this proposed table.
        if any(c.y0 > caption.y1 and c.y0 < bottom for c in captions):
            continue
        regions.append(
            TableLines(pymupdf.Rect(top[0], y0, top[1], bottom), header_bottom)
        )
    return regions


def _column_groups(
    lines: list[tuple[pymupdf.Rect, str]],
) -> list[list[tuple[pymupdf.Rect, str]]]:
    groups = []
    for line in sorted(lines, key=lambda x: x[0].x0):
        if groups and line[0].x0 <= max(r.x1 for r, _ in groups[-1]) + 2:
            groups[-1].append(line)
        else:
            groups.append([line])
    return groups


def extract_ruled_rows(
    page: pymupdf.Page, region: TableLines
) -> list[list[str]] | None:
    lines = [
        (r, t)
        for r, t in text_lines(page)
        if region.rect.contains(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    ]
    header_lines = [
        (r, t) for r, t in lines if (r.y0 + r.y1) / 2 < region.header_bottom
    ]
    body_lines = [(r, t) for r, t in lines if (r.y0 + r.y1) / 2 >= region.header_bottom]
    groups = _column_groups(header_lines)
    if len(groups) < 2 or not body_lines:
        return None
    centers = [
        sum((r.x0 + r.x1) / 2 for r, _ in group) / len(group) for group in groups
    ]
    # Classification reports often have an unnamed first column (class 0/1).
    # Recover it from body text wholly to the left of the first named header.
    first_left = min(r.x0 for r, _ in groups[0])
    unnamed = [(r, t) for r, t in body_lines if r.x1 < first_left - 8]
    if unnamed:
        centers.insert(0, sum((r.x0 + r.x1) / 2 for r, _ in unnamed) / len(unnamed))
        groups.insert(0, [])
    columns = [[] for _ in centers]
    for r, t in body_lines:
        index = min(
            range(len(centers)), key=lambda i: abs(centers[i] - (r.x0 + r.x1) / 2)
        )
        columns[index].append((r, t))
    if any(not col for col in columns):
        return None
    # Envelopes of actual cell lines expose stable column whitespace. Do not
    # cut words based on the arbitrary alignment of numeric values.
    envelopes = [
        (min(r.x0 for r, _ in [*group, *col]), max(r.x1 for r, _ in [*group, *col]))
        for group, col in zip(groups, columns)
    ]
    if any(a[1] > b[0] + 2 for a, b in pairwise(envelopes)):
        return None
    # Use the column with the fewest baselines to anchor rows. Other columns
    # may wrap across multiple lines within the same row.
    anchors = []
    for col in columns:
        ys = []
        for r, _ in sorted(col, key=lambda x: x[0].y0):
            y = (r.y0 + r.y1) / 2
            if not ys or y - ys[-1] > 3:
                ys.append(y)
        anchors.append(ys)
    row_centers = min(anchors, key=len)
    if len(row_centers) < 2:
        return None
    row_edges = [(a + b) / 2 for a, b in pairwise(row_centers)]
    headers = [
        "\n".join(t for _, t in sorted(g, key=lambda x: (x[0].y0, x[0].x0)))
        for g in groups
    ]
    rows = [[[] for _ in columns] for _ in row_centers]
    for index, col in enumerate(columns):
        for r, t in sorted(col, key=lambda x: (x[0].y0, x[0].x0)):
            rows[bisect_right(row_edges, (r.y0 + r.y1) / 2)][index].append(t)
    data = [["\n".join(cell) for cell in row] for row in rows]
    # Reject prose-like or sparsely populated shapes rather than lose text.
    if any(sum(bool(cell) for cell in row) < max(2, len(columns) - 1) for row in data):
        return None
    return [headers, *data]


def extract_grouped_rows(
    page: pymupdf.Page, region: TableLines
) -> list[list[str]] | None:
    """Recover sparse rows beneath spanning headers using stable left edges.

    Only used for caption-anchored ruled tables after ordinary reconstruction
    fails. Physical header/bottom rules bound the search, never body prose.
    """
    lines = [
        (r, t)
        for r, t in text_lines(page)
        if region.rect.contains(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    ]
    head = [(r, t) for r, t in lines if (r.y0 + r.y1) / 2 < region.header_bottom]
    body = [(r, t) for r, t in lines if (r.y0 + r.y1) / 2 >= region.header_bottom]
    clusters = []
    for line in sorted(body, key=lambda z: z[0].x0):
        if (
            clusters
            and abs(line[0].x0 - sum(r.x0 for r, _ in clusters[-1]) / len(clusters[-1]))
            <= 3
        ):
            clusters[-1].append(line)
        else:
            clusters.append([line])
    # Do not silently drop rare column starts or assign them to neighbors.
    if not 3 <= len(clusters) <= 12 or any(len(c) < 2 for c in clusters):
        return None
    starts = [sum(r.x0 for r, _ in c) / len(c) for c in clusters]
    if any(b - a < 12 for a, b in pairwise(starts)):
        return None
    header_groups = _column_groups(head)
    if not 1 < len(header_groups) < len(clusters):
        return None
    group_lefts = [min(r.x0 for r, _ in g) for g in header_groups]
    assignments = [max(0, bisect_right(group_lefts, x + 3) - 1) for x in starts]
    titles = [
        " ".join(t for _, t in sorted(g, key=lambda z: z[0].y0)) for g in header_groups
    ]
    headers = []
    for i, g in enumerate(assignments):
        members = [j for j, v in enumerate(assignments) if v == g]
        headers.append(
            titles[g]
            if len(members) == 1
            else f"{titles[g]} / Column {members.index(i) + 1}"
        )
    # The most regularly populated column anchors rows; sparse group labels
    # must not combine many separate variable rows into a single cell.
    anchor = max(clusters, key=len)
    ys = []
    for r, _ in sorted(anchor, key=lambda z: z[0].y0):
        y = (r.y0 + r.y1) / 2
        if not ys or y - ys[-1] > 3:
            ys.append(y)
    if len(ys) < 3:
        return None
    edges = [(a + b) / 2 for a, b in pairwise(ys)]
    cells = [[[] for _ in clusters] for _ in ys]
    for i, c in enumerate(clusters):
        for r, t in sorted(c, key=lambda z: z[0].y0):
            cells[bisect_right(edges, (r.y0 + r.y1) / 2)][i].append(t)
    rows = [[" ".join(c) for c in row] for row in cells]
    if any(sum(bool(c) for c in row) < max(2, len(clusters) - 2) for row in rows):
        return None
    # Explicitly repeat a group label only for the first sparse column within
    # a spanning header; blank optional state columns remain blank.
    if assignments[0] == assignments[1] and len(clusters[0]) < len(ys):
        previous = ""
        for row in rows:
            previous = row[0] or previous
            row[0] = previous
    return [headers, *rows]


def _normalize_table_cell(value: Any) -> str:
    """Normalize a table cell without destroying its semantic content."""

    if value is None:
        return ""

    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    # A cell may contain wrapped PDF text. Keep it on one Markdown row while
    # preserving a visible line break marker for genuinely multi-line cells.
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]

    # Some PDFs store snake_case header underscores as separate glyphs on a
    # following baseline. PyMuPDF can then return e.g.
    # ``Total Behavior Points\n_ _``. Reconstruct the intended identifier when
    # the number of detached underscores exactly matches the word gaps.
    if len(lines) >= 2:
        first_words = lines[0].split()
        tail = " ".join(lines[1:])
        detached_underscores = re.findall(r"_", tail)
        tail_without_underscores = re.sub(r"[_\s]+", "", tail)
        if (
            len(first_words) >= 2
            and not tail_without_underscores
            and len(detached_underscores) == len(first_words) - 1
        ):
            return "_".join(first_words)

    return "<br>".join(lines).strip()


def _escape_markdown_table_cell(text: str) -> str:
    return str(text or "").replace("\\", "\\\\").replace("|", "\\|").strip()


def _looks_like_table_caption_row(row: list[str]) -> bool:
    nonempty = [str(cell or "").strip() for cell in row if str(cell or "").strip()]
    if not nonempty:
        return False
    joined = " ".join(nonempty).strip()
    return bool(re.match(r"^(?:table|tab\.?|表)\s*\d+\b", joined, re.IGNORECASE))


def _is_detached_underscore_row(row: list[str]) -> bool:
    cells = [str(cell or "").strip() for cell in row]
    nonempty = [cell for cell in cells if cell]
    if not nonempty:
        return False
    return all(re.fullmatch(r"[_\s]+", cell) for cell in nonempty)


def _merge_detached_header_underscores(
    header: list[str],
    underscore_row: list[str],
) -> list[str]:
    merged: list[str] = []
    width = max(len(header), len(underscore_row))
    for index in range(width):
        cell = header[index] if index < len(header) else ""
        marks = underscore_row[index] if index < len(underscore_row) else ""
        cell = str(cell or "").strip()
        marks = str(marks or "").strip()
        words = cell.split()
        underscore_count = marks.count("_")
        if len(words) >= 2 and underscore_count >= len(words) - 1:
            cell = "_".join(words)
        merged.append(cell)
    return merged


def _rows_to_markdown_table(
    rows: list[list[str]],
    *,
    external_headers: list[str] | None = None,
) -> tuple[list[str], list[list[str]], str] | None:
    """Convert PyMuPDF table rows into a stable Markdown table.

    This normalizes common scientific-paper layouts, including borderless /
    three-line tables where PyMuPDF's text strategy may emit blank separator
    rows, the table caption as the first row, or detached underscore glyphs.
    """

    cleaned_rows = [
        [_normalize_table_cell(cell) for cell in row] for row in rows if row is not None
    ]

    # Text-based table detection often creates blank separator rows.
    cleaned_rows = [
        row for row in cleaned_rows if any(str(cell or "").strip() for cell in row)
    ]
    if not cleaned_rows:
        return None

    width = max((len(row) for row in cleaned_rows), default=0)
    if width < 2:
        return None

    cleaned_rows = [row + [""] * (width - len(row)) for row in cleaned_rows]

    # Borderless detection can absorb "Table 6. ..." into the table bbox.
    # Keep the caption outside of the table structure.
    while len(cleaned_rows) >= 2 and _looks_like_table_caption_row(cleaned_rows[0]):
        cleaned_rows.pop(0)

    if not cleaned_rows:
        return None

    # Scientific PDFs sometimes store snake_case underscores on a separate
    # baseline. In text/text detection that becomes an entire underscore row.
    if len(cleaned_rows) >= 2 and _is_detached_underscore_row(cleaned_rows[1]):
        cleaned_rows[0] = _merge_detached_header_underscores(
            cleaned_rows[0],
            cleaned_rows[1],
        )
        cleaned_rows.pop(1)

    ext = [_normalize_table_cell(value) for value in (external_headers or [])]
    ext = ext + [""] * max(0, width - len(ext))
    ext = ext[:width]

    if ext and any(ext):
        headers = ext
        data_rows = cleaned_rows
        # Avoid duplicating a header row that also appears in extract().
        if data_rows and [str(x).strip() for x in data_rows[0]] == [
            str(x).strip() for x in headers
        ]:
            data_rows = data_rows[1:]
    else:
        if len(cleaned_rows) < 2:
            return None
        headers = cleaned_rows[0]
        data_rows = cleaned_rows[1:]

    if not data_rows:
        return None

    nonempty = sum(
        bool(str(cell or "").strip()) for row in [headers, *data_rows] for cell in row
    )
    total_cells = max(width * (1 + len(data_rows)), 1)
    density = nonempty / total_cells
    if nonempty < max(4, width + 1) or density < 0.45:
        return None

    headers = [
        value if value else f"Column_{index + 1}" for index, value in enumerate(headers)
    ]

    markdown_lines = [
        "| " + " | ".join(_escape_markdown_table_cell(cell) for cell in headers) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
    ]

    for row in data_rows:
        markdown_lines.append(
            "| " + " | ".join(_escape_markdown_table_cell(cell) for cell in row) + " |"
        )

    return headers, data_rows, "\n".join(markdown_lines)


def _table_numeric_density(rows: list[list[str]]) -> float:
    values = [
        str(cell or "").strip()
        for row in rows
        for cell in row
        if str(cell or "").strip()
    ]
    if not values:
        return 0.0
    numeric = sum(
        bool(re.fullmatch(r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)%?", value))
        for value in values
    )
    return numeric / len(values)


def _bbox_iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ra = pymupdf.Rect(a)
    rb = pymupdf.Rect(b)
    inter = ra & rb
    if inter.is_empty:
        return 0.0
    inter_area = max(float(inter.width * inter.height), 0.0)
    union = max(float(ra.width * ra.height + rb.width * rb.height - inter_area), 1.0)
    return inter_area / union


def _bbox_min_overlap_ratio(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Intersection divided by the smaller candidate area.

    Useful for de-duplicating one strategy's tight table bbox against another
    strategy's looser bbox for the same table.
    """

    ra = pymupdf.Rect(a)
    rb = pymupdf.Rect(b)
    inter = ra & rb
    if inter.is_empty:
        return 0.0
    inter_area = max(float(inter.width * inter.height), 0.0)
    smaller = max(
        min(
            float(ra.width * ra.height),
            float(rb.width * rb.height),
        ),
        1.0,
    )
    return inter_area / smaller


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


def _caption_table_clips(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Search below captions, stopping at table rules or following prose."""

    captions = sorted(_table_caption_rects(page), key=lambda r: (r.y0, r.x0))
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


def extract_native_tables(
    page: pymupdf.Page,
) -> tuple[list[NativeTable], int]:
    """Extract ruled and borderless tables from a digital PDF page.

    Safety rule:
    - line-based strategies may scan the whole page (only when interior ruling
      lines exist);
    - text-based strategies are *never* run globally. They are only run below
      an explicit table caption. This prevents normal title/author/abstract text
      from being misclassified as one giant table.
    """

    has_rules = _has_interior_table_rules(page)
    caption_rects = _table_caption_rects(page)
    if not has_rules and not caption_rects:
        return [], 0

    # Safe global strategies: these depend on actual vector ruling lines.
    global_strategies: list[tuple[str, dict[str, Any]]] = (
        [
            ("lines", {}),
            (
                "lines_strict",
                {
                    "vertical_strategy": "lines_strict",
                    "horizontal_strategy": "lines_strict",
                },
            ),
        ]
        if has_rules
        else []
    )

    # Borderless / three-line table strategies. These are deliberately scoped
    # to regions beneath a Table N / 表 N caption.
    caption_strategies: list[tuple[str, dict[str, Any]]] = [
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
    ]

    candidates: list[tuple[float, NativeTable]] = []
    if caption_rects:
        for region in ruled_regions(page, caption_rects):
            rows = extract_ruled_rows(page, region) or extract_grouped_rows(
                page, region
            )
            built = _rows_to_markdown_table(rows) if rows else None
            if built:
                headers, data_rows, markdown = built
                candidates.append(
                    (
                        1000.0,
                        NativeTable(
                            table_index=0,
                            bbox=tuple(round(v, 2) for v in region.rect),
                            headers=headers,
                            rows=data_rows,
                            markdown=markdown,
                        ),
                    )
                )
    max_raw_detected = 0

    runs: list[tuple[str, dict[str, Any]]] = list(global_strategies)
    if caption_rects:
        for clip_index, clip in enumerate(_caption_table_clips(page), start=1):
            for strategy_name, base_kwargs in caption_strategies:
                kwargs = dict(base_kwargs)
                kwargs["clip"] = clip
                runs.append((f"{strategy_name}_{clip_index}", kwargs))

    for strategy_name, kwargs in runs:
        try:
            finder = page.find_tables(**kwargs)
            detected = list(getattr(finder, "tables", []) or [])
        except Exception:
            logger.debug(
                "PyMuPDF 表格策略失败 | page=%s | strategy=%s",
                page.number + 1,
                strategy_name,
                exc_info=True,
            )
            continue

        max_raw_detected = max(max_raw_detected, len(detected))

        for table in detected:
            try:
                raw_rows = table.extract() or []
                header = getattr(table, "header", None)
                header_names = list(getattr(header, "names", []) or [])
                header_external = bool(getattr(header, "external", False))

                built = _rows_to_markdown_table(
                    raw_rows,
                    external_headers=(header_names if header_external else None),
                )
                if built is None:
                    continue

                headers, data_rows, markdown = built
                width = len(headers)
                row_count = len(data_rows)

                bbox_raw = getattr(table, "bbox", None)
                if bbox_raw is None:
                    continue

                rect = pymupdf.Rect(bbox_raw) & page.rect
                if rect.is_empty or rect.is_infinite:
                    continue
                if any(
                    score >= 1000
                    and _bbox_min_overlap_ratio(tuple(rect), native.bbox) >= 0.5
                    for score, native in candidates
                ):
                    continue

                is_text_based = "text_" in strategy_name or "_text_" in strategy_name
                numeric_density = _table_numeric_density(data_rows)

                # Text-derived candidates need stronger structural evidence.
                # This rejects paragraph-like grids while keeping typical
                # scientific borderless tables such as Table 6.
                if is_text_based:
                    if row_count < 2 or width < 2:
                        continue

                    nonempty_per_row = [
                        sum(bool(str(cell or "").strip()) for cell in row)
                        for row in [headers, *data_rows]
                    ]
                    strong_rows = sum(
                        count >= max(2, width - 1) for count in nonempty_per_row
                    )
                    if strong_rows < max(2, int(len(nonempty_per_row) * 0.60)):
                        continue

                    # A very wide, prose-like candidate with almost no numeric
                    # content is usually article text, not a scientific table.
                    if width >= 5 and numeric_density < 0.08:
                        continue

                    # Avoid candidates covering almost the entire page. A true
                    # full-page table is normally caught by line strategies; a
                    # text-only candidate this large is much more likely prose.
                    page_area = max(float(page.rect.width * page.rect.height), 1.0)
                    area_ratio = float(rect.width * rect.height) / page_area
                    if area_ratio > 0.58:
                        continue

                native = NativeTable(
                    table_index=0,
                    bbox=(
                        round(float(rect.x0), 2),
                        round(float(rect.y0), 2),
                        round(float(rect.x1), 2),
                        round(float(rect.y1), 2),
                    ),
                    headers=headers,
                    rows=data_rows,
                    markdown=markdown,
                )

                nonempty = sum(
                    bool(str(cell or "").strip())
                    for row in [headers, *data_rows]
                    for cell in row
                )
                density = nonempty / max(width * (1 + row_count), 1)
                score = (
                    width * 2.0
                    + min(row_count, 20)
                    + density * 5.0
                    + numeric_density * 2.0
                    + (1.5 if strategy_name in {"lines", "lines_strict"} else 0.0)
                )
                candidates.append((score, native))

            except Exception:
                logger.debug(
                    "PyMuPDF 表格候选结构化失败 | page=%s | strategy=%s",
                    page.number + 1,
                    strategy_name,
                    exc_info=True,
                )

    # Highest-scoring candidate wins when strategies detect the same table.
    selected: list[tuple[float, NativeTable]] = []
    for score, candidate in sorted(candidates, key=lambda item: item[0], reverse=True):
        duplicate = any(
            _bbox_iou(candidate.bbox, existing.bbox) >= 0.60
            or _bbox_min_overlap_ratio(candidate.bbox, existing.bbox) >= 0.82
            for _, existing in selected
        )
        if duplicate:
            continue
        selected.append((score, candidate))

    selected.sort(key=lambda item: (item[1].bbox[1], item[1].bbox[0]))
    out: list[NativeTable] = []
    for index, (_, table) in enumerate(selected, start=1):
        table.table_index = index
        out.append(table)

    detected_count = len(out) if out else max_raw_detected
    return out, detected_count
