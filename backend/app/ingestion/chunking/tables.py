"""Split large table rows within token budgets."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace

from ...infra.token_counter import TokenCounter
from .units import Unit, embedding_context, embedding_text


def table_markdown(headers, rows):
    def cell(x):
        return (
            re.sub(r"\s+", " ", str(x if x is not None else ""))
            .replace("|", "\\|")
            .strip()
        )

    out = [
        "| " + " | ".join(cell(x) for x in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    out += ["| " + " | ".join(cell(x) for x in row) + " |" for row in rows]
    return "\n".join(out)


def _fragment_end(
    text: str,
    start: int,
    label: str,
    prefix: str,
    counter: TokenCounter,
    max_tokens: int,
) -> int:
    """Find the longest header or cell fragment that fits with its context."""
    low, high = start, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if counter.count(embedding_text(prefix, label + text[start:mid])) <= max_tokens:
            low = mid
        else:
            high = mid - 1
    return low


def _header_fragments(
    header: str,
    column: int,
    row_index: int,
    label: str,
    prefix: str,
    counter: TokenCounter,
    max_tokens: int,
) -> Iterator[tuple[str, dict]]:
    start = 0
    while start < len(header):
        end = _fragment_end(header, start, label, prefix, counter, max_tokens)
        if end == start:
            raise ValueError(f"表格上下文超过预算：row={row_index}, column={column}")
        part = header[start:end]
        yield (
            label + part,
            {
                "column_index": column,
                "header": header,
                "fragment_kind": "header",
                "header_text": part,
                "header_char_start": start,
                "header_char_end": end,
            },
        )
        start = end


def _value_end(
    raw: str,
    start: int,
    label: str,
    prefix: str,
    counter: TokenCounter,
    max_tokens: int,
) -> int:
    if counter.count(embedding_text(prefix, label + raw[start:])) <= max_tokens:
        return len(raw)
    end = _fragment_end(raw, start, label, prefix, counter, max_tokens)
    # Prefer an intact HTML line boundary for extracted numeric cells.
    minimum = (end - start) * 0.65
    breaks = re.finditer(r"<br\s*/?>|\n", raw[start:end], re.IGNORECASE)
    end = max((start + m.end() for m in breaks if m.end() >= minimum), default=end)
    while (
        end > start
        and counter.count(embedding_text(prefix, label + raw[start:end])) > max_tokens
    ):
        end -= 1
    return end


def _cell_fragments(
    header: str,
    raw: str,
    *,
    row_index: int,
    column: int,
    prefix: str,
    caption: str,
    counter: TokenCounter,
    max_tokens: int,
) -> Iterator[tuple[str, dict]]:
    context = f"{caption}Extracted table row {row_index + 1}, column {column + 1}: "
    label = f"{context}{header}\nCell fragment; merged-cell values are not aligned to other columns.\n"
    if counter.count(embedding_text(prefix, label)) > max_tokens - 32:
        yield from _header_fragments(
            header,
            column,
            row_index,
            context + "HEADER fragment\n",
            prefix,
            counter,
            max_tokens,
        )
        label = (
            context
            + "VALUE fragment\nHeader is split separately; merged-cell values are not realigned.\n"
        )

    # An empty cell still has a column and must remain reconstructible.
    start = 0
    while True:
        end = _value_end(raw, start, label, prefix, counter, max_tokens)
        if end == start and (
            raw or counter.count(embedding_text(prefix, label)) > max_tokens
        ):
            raise ValueError(
                f"表格列标题或图注超过预算：row={row_index}, column={column}，请缩短上下文或增加 max_tokens"
            )
        yield (
            label + raw[start:end],
            {
                "column_index": column,
                "header": header,
                "fragment_kind": "value",
                "char_start": start,
                "char_end": end,
                "cell_text": raw[start:end],
            },
        )
        if end == len(raw):
            break
        start = end


def split_table_row(
    headers,
    row,
    *,
    row_index: int,
    prefix: str,
    caption: str,
    counter: TokenCounter,
    max_tokens: int,
):
    """Emit lossless cell fragments without inventing alignment within merged cells.

    Raw cell text and character offsets support exact reconstruction. One-based
    column labels disambiguate repeated headers; row metadata remains zero-based.
    Only oversized rows use this representation; ordinary tables keep Markdown.
    """
    fragments = []
    for column, value in enumerate(row):
        header = (
            str(headers[column]) if column < len(headers) else f"Column_{column + 1}"
        )
        fragments.extend(
            _cell_fragments(
                header,
                str(value if value is not None else ""),
                row_index=row_index,
                column=column,
                prefix=prefix,
                caption=caption,
                counter=counter,
                max_tokens=max_tokens,
            )
        )
    total = len(fragments)
    for index, (text, cell) in enumerate(fragments):
        yield (
            text,
            {
                "table_row_start": row_index,
                "table_row_end": row_index,
                "table_headers": headers,
                "table_row_fragment_index": index,
                "table_row_fragment_count": total,
                "table_cell_fragments": [cell],
                "table_structure_warning": "oversize_extracted_row; cell values not realigned",
            },
        )


def split_table(
    unit: Unit, title: str, counter: TokenCounter, max_tokens: int, text_budget: int
) -> Iterator[tuple[Unit, dict]]:
    """Repeat headers per group, preserving row offsets even for split cells."""
    table = unit.table or {}
    headers, rows = table.get("headers") or [], table.get("rows") or []
    if not headers or not rows:
        for part in counter.split(unit.text, text_budget):
            yield replace(unit, text=part, split_reason="unstructured_table"), {}
        return

    caption = f"{unit.caption}\n\n" if unit.caption else ""
    prefix = embedding_context(title, unit.section_path)

    def render(group):
        return caption + table_markdown(headers, group)

    def tokens(group):
        return counter.count(embedding_text(prefix, render(group)))

    def row_group(start, group):
        return replace(unit, text=render(group)), {
            "table_row_start": start,
            "table_row_end": start + len(group) - 1,
            "table_headers": headers,
        }

    oversized_header = tokens([]) >= max_tokens
    group = []
    for index, row in enumerate(rows):
        if tokens(group + [row]) <= max_tokens:
            group.append(row)
            continue
        if group:
            yield row_group(index - len(group), group)
            group = []
        if not oversized_header and tokens([row]) <= max_tokens:
            group = [row]
            continue
        for text, extra in split_table_row(
            headers,
            row,
            row_index=index,
            prefix=prefix,
            caption=caption,
            counter=counter,
            max_tokens=max_tokens,
        ):
            yield replace(unit, text=text, split_reason="oversize_table_row"), extra
    if group:
        yield row_group(len(rows) - len(group), group)
