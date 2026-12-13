"""Format embedding context and split large table rows within token budgets."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace

from ...infra.token_counter import TokenCounter
from .units import Unit


def embedding_context(title: str, path: tuple[str, ...]) -> str:
    # Metadata is complete; embedding context is capped to keep room for content.
    title = title[:240]
    section = " > ".join(path)[-300:]
    return "\n".join(
        x
        for x in (
            f"Title: {title}" if title else "",
            f"Section: {section}" if section else "",
        )
        if x
    )


def embedding_text(context: str, text: str) -> str:
    return f"{context}\n\n{text}" if context else text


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
        raw = str(value if value is not None else "")
        header = (
            str(headers[column]) if column < len(headers) else f"Column_{column + 1}"
        )
        full_label = (
            f"Extracted table row {row_index + 1}, column {column + 1}: {header}\n"
            "Cell fragment; merged-cell values are not aligned to other columns.\n"
        )
        long_header = (
            counter.count(embedding_text(prefix, caption + full_label))
            > max_tokens - 32
        )
        if long_header:
            # Abnormally merged headers can exceed the entire budget too.
            # Preserve their text as separately labeled fragments rather than
            # repeat it verbatim in each value fragment or discard it.
            header_label = f"Extracted table row {row_index + 1}, column {column + 1}: HEADER fragment\n"
            header_start = 0
            while header_start < len(header):
                end = _fragment_end(
                    header,
                    header_start,
                    caption + header_label,
                    prefix,
                    counter,
                    max_tokens,
                )
                if end == header_start:
                    raise ValueError(
                        f"表格上下文超过预算：row={row_index}, column={column}"
                    )
                part = header[header_start:end]
                fragments.append(
                    (
                        caption + header_label + part,
                        {
                            "column_index": column,
                            "header": header,
                            "fragment_kind": "header",
                            "header_text": part,
                            "header_char_start": header_start,
                            "header_char_end": end,
                        },
                    )
                )
                header_start = end
        start = 0
        while start < len(raw) or (not raw and start == 0):
            label = (
                (
                    f"Extracted table row {row_index + 1}, column {column + 1}: VALUE fragment\n"
                    "Header is split separately; merged-cell values are not realigned.\n"
                )
                if long_header
                else full_label
            )

            def render(end, *, _label=label, _raw=raw, _start=start):
                return caption + _label + _raw[_start:end]

            if counter.count(embedding_text(prefix, render(len(raw)))) <= max_tokens:
                end = len(raw)
            else:
                end = _fragment_end(
                    raw, start, caption + label, prefix, counter, max_tokens
                )
                # Prefer an intact HTML line boundary for extracted numeric cells.
                breaks = list(
                    re.finditer(r"<br\s*/?>|\n", raw[start:end], re.IGNORECASE)
                )
                suitable = [
                    start + m.end() for m in breaks if m.end() >= (end - start) * 0.65
                ]
                if suitable:
                    end = suitable[-1]
                while (
                    end > start
                    and counter.count(embedding_text(prefix, render(end))) > max_tokens
                ):
                    end -= 1
                if end == start:
                    raise ValueError(
                        f"表格列标题或图注超过预算：row={row_index}, column={column}，请缩短上下文或增加 max_tokens"
                    )
            fragments.append(
                (
                    render(end),
                    {
                        "column_index": column,
                        "header": header,
                        "fragment_kind": "value",
                        "char_start": start,
                        "char_end": end,
                        "cell_text": raw[start:end],
                    },
                )
            )
            if end == len(raw):
                break
            start = end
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
