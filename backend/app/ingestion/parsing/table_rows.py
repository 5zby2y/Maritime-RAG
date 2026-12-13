"""Clean extracted cells and build Markdown while preserving row boundaries."""

from __future__ import annotations

import re
from typing import Any

_MULTI_SPACE_RE = re.compile(r"[ \t\u00A0\u3000]+")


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


def rows_to_markdown_table(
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


def numeric_density(rows: list[list[str]]) -> float:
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
