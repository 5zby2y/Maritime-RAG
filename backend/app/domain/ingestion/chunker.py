"""Structure-aware chunks from Maritime-RAG PDF/text JSON sidecars.

Run without arguments: python -m backend.app.cli chunk
Public API: chunk_document(data, source_json, config, counter), chunk_directory().
Only stdlib is required; a cached BGE tokenizer gives exact token budgets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from ...core.settings import PROJECT_ROOT
from ...infra.embedding_client import MODEL_NAME
from ...infra.storage import portable_path
from ...infra.token_counter import TokenCounter

logger = logging.getLogger(__name__)
CHUNKER_VERSION = "1.4.0-structure"
MIN_ADAPTIVE_OVERLAP = 24


@dataclass
class ChunkerConfig:
    target_tokens: int = 450
    max_tokens: int = 750
    overlap_tokens: int = 90
    min_tokens: int = 60
    include_references: bool = False
    tokenizer_model: str = MODEL_NAME
    require_exact_tokens: bool = False

    def validate(self):
        if not 8 <= self.min_tokens <= self.target_tokens <= self.max_tokens:
            raise ValueError("需要 8 <= min_tokens <= target_tokens <= max_tokens")
        if not 0 <= self.overlap_tokens < self.target_tokens:
            raise ValueError("overlap_tokens 需要小于 target_tokens")


@dataclass
class Unit:
    text: str
    kind: str
    section_path: tuple[str, ...]
    pages: list[int]
    block_refs: list[dict[str, Any]] = field(default_factory=list)
    image_paths: list[str] = field(default_factory=list)
    table_ids: list[str] = field(default_factory=list)
    table: dict[str, Any] | None = None
    caption: str = ""
    formula_group: bool = False
    split_reason: str | None = None


def clean_text(text: str, *, equation: bool = False) -> str:
    text = str(text or "").replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\u00ad\s*\n\s*", "", text).replace("\u00ad", "")
    if equation:
        return re.sub(r"[ \t\u00a0]+", " ", text).strip()
    # Keep real hyphens, but join words split across PDF lines.
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def _unique(items):
    return list(dict.fromkeys(items))


def _merge(units: list[Unit], *, formula_group: bool = False) -> Unit:
    first = units[0]
    return Unit(
        "\n\n".join(u.text for u in units if u.text),
        first.kind,
        first.section_path,
        _unique(p for u in units for p in u.pages),
        [b for u in units for b in u.block_refs],
        _unique(p for u in units for p in u.image_paths),
        _unique(t for u in units for t in u.table_ids),
        formula_group=formula_group or any(u.formula_group for u in units),
        split_reason=next(
            (
                u.split_reason
                for u in units
                if u.split_reason and u.split_reason != "overlap"
            ),
            None,
        ),
    )


def _rect(block):
    return tuple(float(block[k]) for k in ("x0", "y0", "x1", "y1"))


def _in_table(block, table):
    a = _rect(block)
    b = table["bbox"]
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
        return True
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1)
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return overlap / area >= 0.35


def _heading_path(path: tuple[str, ...], heading: str) -> tuple[str, ...]:
    match = re.match(r"^\s*(\d+(?:\.\d+)*)\.?\s*(?=[^\W\d_])", heading)
    if match:
        level = len(match.group(1).split("."))
        # Numeric paths cannot nest under Abstract / Keywords front matter.
        numeric = [h for h in path if re.match(r"^\d", h)]
        return tuple(numeric[: level - 1] + [heading])
    return (heading,)


def _is_references(path):
    return bool(
        path
        and re.fullmatch(
            r"(?:\d+(?:\.\d+)*(?:\.\s*|\s+))?(?:references|bibliography|参考文献)\s*[:：]?",
            path[-1].strip(),
            re.IGNORECASE,
        )
    )


def _is_appendix(heading):
    # Explicit back-matter headings may follow a bibliography. A citation
    # mistakenly marked as a heading must never reset bibliography state.
    return bool(
        re.match(
            r"^(?:Appendix|Appendices|Annex|Supplementary (?:material|data|information)|附\s*录)(?:\s|[.:：]|$)",
            heading,
            re.IGNORECASE,
        )
    )


def _is_bare_appendix_label(heading: str) -> bool:
    return bool(
        re.fullmatch(
            r"(?:附\s*录|Appendix|Annex)\s*(?:[一二三四五六七八九十百千万\d]+|[IVXLCDM]+|[A-Z])",
            heading.strip(),
            re.IGNORECASE,
        )
    )


def _is_appendix_subtitle(text: str) -> bool:
    stripped = text.strip()
    return (
        2 <= len(stripped) <= 45
        and "\n" not in stripped
        and not re.search(r"[。；！？!?]", stripped)
        and not re.match(
            r"^(?:\d+[.．、]|[（(][a-zA-ZivxIVX一二三四五六七八九十\d]+[）)])",
            stripped,
        )
    )


def _table_caption(blocks, table):
    y0 = table["bbox"][1]
    captions = [
        b
        for b in blocks
        if re.match(r"^\s*(?:Table|Tab\.?|表)\s*\d+", b.get("text", ""), re.IGNORECASE)
        and -2 <= y0 - float(b.get("y1", 0)) <= 60
    ]
    if not captions:
        return ""
    return clean_text(
        min(captions, key=lambda b: abs(y0 - float(b.get("y1", 0))))["text"]
    )


def document_units(
    data: dict[str, Any], config: ChunkerConfig
) -> tuple[list[Unit], list[dict]]:
    units = []
    skipped = []
    path = ()
    heading_levels: dict[int, str] = {}
    pending_appendix_depth: int | None = None
    in_references = False
    doc_id = (
        data.get("sha256")
        or hashlib.sha256(
            json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
    )
    for page in data["pages"]:
        num = int(page["page_num"])
        route = page.get("route", "pymupdf")
        quality = page.get("quality", {})
        if (
            route == "failed"
            or ("scanned" in page.get("route_reasons", []) and page.get("error"))
            or quality.get("status") == "error"
            or not str(page.get("text", "")).strip()
        ):
            skipped.append(
                {
                    "page": num,
                    "reason": page.get("error")
                    or quality.get("status")
                    or "empty_text",
                }
            )
            continue
        assets = [
            a
            for a in page.get("image_assets", [])
            if not a.get("error") and a.get("display_in_markdown", True)
        ]
        blocks = page.get("blocks", [])
        tables = page.get("native_tables", [])
        if not blocks and not tables:
            scan_paths = [a["image_path"] for a in assets if a.get("kind") == "scan"]
            # Text-only sidecars do not provide geometric role labels.
            for paragraph in re.split(r"\n\s*\n", page["text"]):
                # Text-only inputs retain line breaks. Detect only
                # standalone bibliography/appendix headings, not prose mentions.
                kept = []
                for line in paragraph.splitlines():
                    heading = clean_text(line)
                    if _is_references((heading,)):
                        in_references = True
                        path = (heading,)
                        continue
                    if in_references and _is_appendix(heading):
                        in_references = False
                        path = (heading,)
                        continue
                    if not in_references or config.include_references:
                        kept.append(line)
                text = clean_text("\n".join(kept))
                if text:
                    units.append(
                        Unit(text, "text", path, [num], image_paths=scan_paths)
                    )
            continue
        emitted = set()
        emitted_figures = set()
        captions_by_block = {}
        equations_by_block = {}
        for a in assets:
            index = a.get("caption_block_index")
            if a.get("kind") == "equation":
                equations_by_block.setdefault(index, []).append(a)
            elif a.get("kind") == "figure" and a.get("caption"):
                captions_by_block.setdefault(index, []).append(a)

        def emit_table(
            table: dict[str, Any],
            *,
            emitted_ids: set[int] = emitted,
            page_num: int = num,
            page_blocks: list[dict[str, Any]] = blocks,
            section_path: tuple[str, ...],
        ) -> None:
            idx = int(table["table_index"])
            if idx in emitted_ids:
                return
            emitted_ids.add(idx)
            tid = f"{doc_id[:16]}:p{page_num}:table{idx}"
            units.append(
                Unit(
                    table.get("markdown", ""),
                    "table",
                    section_path,
                    [page_num],
                    table_ids=[tid],
                    table=table,
                    caption=_table_caption(page_blocks, table),
                )
            )

        for block in blocks:
            role = block.get("role", "body")
            index = block.get("block_index")
            text = clean_text(block.get("text", ""), equation=role == "equation")
            if not text:
                continue
            # A bibliography heading can be labeled as a page title by the
            # parser; detect it before discarding titles.
            if role not in {"header", "footer", "masthead"} and _is_references((text,)):
                in_references = True
                pending_appendix_depth = None
                path = (text,)
                continue
            if role in {"header", "footer", "masthead", "title"}:
                continue
            if in_references:
                if role == "heading" and _is_appendix(text):
                    in_references = False
                elif not config.include_references:
                    continue
                elif role == "heading":
                    # Keep misclassified citation text when explicitly including
                    # references, while preserving its bibliography attribution.
                    role = "body"
            if role == "heading":
                # PDF parser V9.9 supplies semantic legal-section depth.
                # Keep the parent headings (treaty -> part -> section -> article),
                # rather than losing them whenever a new Chinese title appears.
                pending_appendix_depth = None
                depth = block.get("section_level")
                if isinstance(depth, int) and 1 <= depth <= 6:
                    heading_levels = {
                        k: v for k, v in heading_levels.items() if k < depth
                    }
                    heading_levels[depth] = text
                    path = tuple(heading_levels[k] for k in sorted(heading_levels))
                    if _is_bare_appendix_label(text):
                        pending_appendix_depth = depth
                else:
                    num_match = re.match(
                        r"^\s*(\d+(?:\.\d+)*)\.?\s*(?=[^\W\d_])", text
                    )
                    parent_depths = [
                        k for k, v in heading_levels.items() if not re.match(r"^\d", v)
                    ]
                    if num_match and parent_depths:
                        eff_depth = max(parent_depths) + len(
                            num_match.group(1).split(".")
                        )
                        heading_levels = {
                            k: v for k, v in heading_levels.items() if k < eff_depth
                        }
                        heading_levels[eff_depth] = text
                        path = tuple(heading_levels[k] for k in sorted(heading_levels))
                    else:
                        heading_levels.clear()
                        path = _heading_path(path, text)
                        if _is_bare_appendix_label(text):
                            heading_levels[1] = text
                            pending_appendix_depth = 1
                continue
            if pending_appendix_depth is not None:
                target_depth = pending_appendix_depth
                pending_appendix_depth = None
                if (
                    role == "body"
                    and _is_appendix_subtitle(text)
                    and target_depth in heading_levels
                ):
                    heading_levels[target_depth] = (
                        f"{heading_levels[target_depth]} - {text}"
                    )
                    path = tuple(heading_levels[k] for k in sorted(heading_levels))
                    continue
            matched = [t for t in tables if role != "caption" and _in_table(block, t)]
            if matched:
                for t in matched:
                    emit_table(t, section_path=path)
                continue
            if index in captions_by_block:
                group = captions_by_block[index]
                emitted_figures.add(index)
                units.append(
                    Unit(
                        text,
                        "figure",
                        path,
                        [num],
                        image_paths=[a["image_path"] for a in group],
                        block_refs=[
                            {
                                "page": num,
                                "block_index": index,
                                "bbox": list(_rect(block)),
                            }
                        ],
                    )
                )
                continue
            if role == "caption" and any(
                _table_caption(blocks, t) == clean_text(text) for t in tables
            ):
                continue
            # Unassociated captions remain searchable text. Logos and decorative
            # image assets have no useful caption and are not separate chunks.
            unit = Unit(
                text,
                "text",
                path,
                [num],
                block_refs=[
                    {
                        "page": num,
                        "block_index": index,
                        "bbox": list(_rect(block)),
                        "role": role,
                        "column": block.get("column"),
                        "region_index": block.get("region_index"),
                    }
                ],
                image_paths=[
                    a["image_path"] for a in equations_by_block.get(index, [])
                ],
                formula_group=role == "equation",
            )
            # The PDF parser marks genuine paragraph continuations across
            # pages. Do not insert a paragraph break in the middle of a word.
            if (
                block.get("continued_from_previous_page")
                and units
                and units[-1].kind == "text"
                and units[-1].section_path == unit.section_path
                and units[-1].pages[-1] == num - 1
            ):
                previous = units[-1]
                last = previous.text.rstrip()
                first = unit.text.lstrip()

                def _is_han(ch: str) -> bool:
                    return "\u4e00" <= ch <= "\u9fff"

                sep = (
                    ""
                    if last
                    and first
                    and (_is_han(last[-1]) or last[-1] in "，、")
                    and _is_han(first[0])
                    else " "
                )
                previous.text = last + sep + first
                previous.pages = _unique([*previous.pages, num])
                previous.block_refs.extend(unit.block_refs)
                previous.image_paths = _unique(
                    [*previous.image_paths, *unit.image_paths]
                )
            else:
                units.append(unit)
        if not in_references or config.include_references:
            for t in tables:
                emit_table(t, section_path=path)
            for index, group in captions_by_block.items():
                if index not in emitted_figures:
                    units.append(
                        Unit(
                            clean_text(group[0]["caption"]),
                            "figure",
                            path,
                            [num],
                            image_paths=[a["image_path"] for a in group],
                        )
                    )
    # Keep the equation, preceding explanation, and following variable
    # definitions as one semantic unit, up to the next structural boundary.
    grouped = []
    i = 0
    while i < len(units):
        current = units[i]
        if current.kind == "text" and current.formula_group:
            cluster = []
            if (
                grouped
                and grouped[-1].kind == "text"
                and grouped[-1].section_path == current.section_path
            ):
                cluster.append(grouped.pop())
            cluster.append(current)
            i += 1
            following = 0
            while i < len(units) and following < 3:
                nxt = units[i]
                if nxt.kind != "text" or nxt.section_path != current.section_path:
                    break
                # Keep "where" and a following definitions paragraph. Do not
                # absorb a new displayed equation with unrelated context.
                if nxt.formula_group:
                    break
                cluster.append(nxt)
                i += 1
                following += 1
                if following >= 1 and not re.match(
                    r"^(where\b|式中|其中)", nxt.text, re.IGNORECASE
                ):
                    break
            grouped.append(_merge(cluster, formula_group=True))
        else:
            grouped.append(current)
            i += 1
    return grouped, skipped


def _context(title: str, path: tuple[str, ...]) -> str:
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


def _embedding_text(context: str, text: str) -> str:
    return f"{context}\n\n{text}" if context else text


def _table_markdown(headers, rows):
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
            counter.count(_embedding_text(prefix, caption + full_label))
            > max_tokens - 32
        )
        if long_header:
            # Abnormally merged headers can exceed the entire budget too.
            # Preserve their text as separately labeled fragments rather than
            # repeat it verbatim in each value fragment or discard it.
            header_label = f"Extracted table row {row_index + 1}, column {column + 1}: HEADER fragment\n"
            header_start = 0
            while header_start < len(header):
                low, high = header_start, len(header)
                while low < high:
                    mid = (low + high + 1) // 2
                    if (
                        counter.count(
                            _embedding_text(
                                prefix,
                                caption + header_label + header[header_start:mid],
                            )
                        )
                        <= max_tokens
                    ):
                        low = mid
                    else:
                        high = mid - 1
                end = low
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

            if counter.count(_embedding_text(prefix, render(len(raw)))) <= max_tokens:
                end = len(raw)
            else:
                low, high = start, len(raw)
                while low < high:
                    mid = (low + high + 1) // 2
                    if (
                        counter.count(_embedding_text(prefix, render(mid)))
                        <= max_tokens
                    ):
                        low = mid
                    else:
                        high = mid - 1
                end = low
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
                    and counter.count(_embedding_text(prefix, render(end))) > max_tokens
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


def _fit_adaptive_overlap(
    carry: Unit,
    atom: Unit,
    *,
    context: str,
    counter: TokenCounter,
    max_tokens: int,
) -> Unit | None:
    """Keep full overlap when possible; otherwise shrink to fit remaining budget."""
    if counter.count(_embedding_text(context, _merge([carry, atom]).text)) <= max_tokens:
        return carry
    atom_tokens = counter.count(_embedding_text(context, atom.text))
    remaining = max_tokens - atom_tokens - 4
    while remaining >= MIN_ADAPTIVE_OVERLAP:
        shrunk_tail = counter.tail(carry.text, remaining)
        if not shrunk_tail:
            break
        candidate = replace(carry, text=shrunk_tail)
        if (
            counter.count(_embedding_text(context, _merge([candidate, atom]).text))
            <= max_tokens
        ):
            return candidate
        remaining -= 8
    return None


def chunk_document(
    data: dict[str, Any],
    source_json: str | Path,
    config: ChunkerConfig | None = None,
    counter: TokenCounter | None = None,
) -> tuple[list[dict], dict]:
    config = config or ChunkerConfig()
    config.validate()
    counter = counter or TokenCounter.load(
        config.tokenizer_model,
        require_exact=config.require_exact_tokens,
    )
    if not isinstance(data.get("pages"), list) or not data.get("file_name"):
        raise ValueError("不是 PDF parser 的 JSON sidecar：需要 pages 和 file_name")
    source = Path(source_json).resolve()
    metadata = data.get("metadata") or {}
    title = clean_text(metadata.get("title") or Path(data["file_name"]).stem)
    doc_id = (
        data.get("sha256")
        or hashlib.sha256(
            json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
    )
    units, skipped = document_units(data, config)
    chunks = []
    pending = []
    carry = None

    def make(u: Unit, *, overlap: int = 0, extra: dict | None = None):
        context = _context(title, u.section_path)
        embedding = _embedding_text(context, u.text)
        tokens = counter.count(embedding)
        if tokens > config.max_tokens:
            raise ValueError(
                f"{data['file_name']} p{u.pages}: chunk 仍超过上限 ({tokens}>{config.max_tokens})"
            )
        index = len(chunks)
        signature = json.dumps(
            [
                CHUNKER_VERSION,
                doc_id,
                u.kind,
                u.section_path,
                u.pages,
                embedding,
                u.table_ids,
            ],
            ensure_ascii=False,
        )
        cid = f"{doc_id[:16]}_{index:06d}_{hashlib.sha256(signature.encode()).hexdigest()[:12]}"
        chunks.append(
            {
                "chunk_id": cid,
                "document_id": doc_id,
                "source_file": data["file_name"],
                "source_json": portable_path(source),
                "source_pdf": portable_path(data.get("file_path")),
                "title": title,
                "author": metadata.get("author", ""),
                "section": u.section_path[0] if u.section_path else "",
                "subsection": u.section_path[-1] if len(u.section_path) > 1 else "",
                "section_path": list(u.section_path),
                "page_start": min(u.pages),
                "page_end": max(u.pages),
                "pages": sorted(set(u.pages)),
                "chunk_index": index,
                "content_type": u.kind,
                "text": u.text,
                "embedding_text": embedding,
                "token_count": tokens,
                "token_count_mode": counter.mode,
                "tokenizer_model": counter.model_name,
                "short_chunk": tokens < config.min_tokens,
                "overlap_tokens": overlap,
                "formula_group": u.formula_group,
                "split_reason": u.split_reason,
                "image_paths": _unique(u.image_paths),
                "image_files": [
                    portable_path(source.parent / p) for p in _unique(u.image_paths)
                ],
                "table_ids": u.table_ids,
                "block_refs": u.block_refs,
                "parser_version": data.get("parser_version"),
                "chunker_version": CHUNKER_VERSION,
                **(extra or {}),
            }
        )

    def budget(u):
        # The exact combined length is checked again before emission.
        return config.max_tokens - counter.count(_context(title, u.section_path)) - 8

    def flush(*, continue_section=False):
        nonlocal pending, carry
        if not pending:
            return
        u = _merge(pending)
        overlap = counter.count(carry.text) if carry is not None else 0
        make(u, overlap=overlap)
        carry = None
        if continue_section and config.overlap_tokens and not u.formula_group:
            tail = counter.tail(u.text, config.overlap_tokens)
            if tail:
                # A tail can span source blocks/pages. Preserve provenance rather
                # than falsely attribute it only to the final page.
                carry = replace(u, text=tail, split_reason="overlap")
        pending = []

    for unit in units:
        if unit.kind != "text":
            flush()
            carry = None
            if unit.kind == "figure":
                parts = counter.split(unit.text, budget(unit))
                for part in parts:
                    make(replace(unit, text=part))
                continue
            table = unit.table or {}
            headers = table.get("headers") or []
            rows = table.get("rows") or []
            if not headers or not rows:
                # Preserve the extracted source when no usable grid is available.
                for part in counter.split(unit.text, budget(unit)):
                    make(replace(unit, text=part, split_reason="unstructured_table"))
                continue
            caption = f"{unit.caption}\n\n" if unit.caption else ""
            prefix = _context(title, unit.section_path)
            oversized_header = (
                counter.count(
                    _embedding_text(prefix, caption + _table_markdown(headers, []))
                )
                >= config.max_tokens
            )
            group = []
            start = 0
            for row_index, row in enumerate(rows):
                proposed = caption + _table_markdown(headers, group + [row])
                if (
                    counter.count(_embedding_text(prefix, proposed))
                    <= config.max_tokens
                ):
                    group.append(row)
                    continue
                if group:
                    make(
                        replace(unit, text=caption + _table_markdown(headers, group)),
                        extra={
                            "table_row_start": start,
                            "table_row_end": row_index - 1,
                            "table_headers": headers,
                        },
                    )
                    group = []
                    start = row_index
                lone = caption + _table_markdown(headers, [row])
                if (
                    oversized_header
                    or counter.count(_embedding_text(prefix, lone)) > config.max_tokens
                ):
                    for text, extra in split_table_row(
                        headers,
                        row,
                        row_index=row_index,
                        prefix=prefix,
                        caption=caption,
                        counter=counter,
                        max_tokens=config.max_tokens,
                    ):
                        make(
                            replace(unit, text=text, split_reason="oversize_table_row"),
                            extra=extra,
                        )
                    start = row_index + 1
                    continue
                group = [row]
            if group:
                make(
                    replace(unit, text=caption + _table_markdown(headers, group)),
                    extra={
                        "table_row_start": start,
                        "table_row_end": len(rows) - 1,
                        "table_headers": headers,
                    },
                )
            continue
        if pending and pending[-1].section_path != unit.section_path:
            flush()
            carry = None
        if carry is not None and carry.section_path != unit.section_path:
            carry = None
        text_parts = counter.split(unit.text, budget(unit))
        for part in text_parts:
            atom = replace(
                unit,
                text=part,
                split_reason="oversize_semantic_unit" if len(text_parts) > 1 else None,
            )
            proposed = _merge(pending + [atom]) if pending else atom
            if (
                pending
                and counter.count(
                    _embedding_text(_context(title, atom.section_path), proposed.text)
                )
                > config.max_tokens
            ):
                flush(continue_section=True)
            if not pending and carry is not None:
                carry = _fit_adaptive_overlap(
                    carry,
                    atom,
                    context=_context(title, atom.section_path),
                    counter=counter,
                    max_tokens=config.max_tokens,
                )
                if carry is not None:
                    pending = [carry]
            pending.append(atom)
            combined = _merge(pending)
            if (
                counter.count(
                    _embedding_text(_context(title, atom.section_path), combined.text)
                )
                >= config.target_tokens
            ):
                flush(continue_section=True)
    flush()
    report = {
        "source_file": data["file_name"],
        "document_id": doc_id,
        "chunk_count": len(chunks),
        "types": dict(Counter(c["content_type"] for c in chunks)),
        "skipped_pages": skipped,
        "short_chunks": sum(c["short_chunk"] for c in chunks),
        "token_count_mode": counter.mode,
        "split_table_row_chunks": sum(
            c["split_reason"] == "oversize_table_row" for c in chunks
        ),
        "missing_images": sorted(
            {
                p
                for c in chunks
                for p in c["image_files"]
                if not (PROJECT_ROOT / Path(p)).is_file()
            }
        ),
        "status": "ok" if chunks else "no_chunks",
    }
    return chunks, report


def chunk_files(
    json_paths: Iterable[str | Path],
    output_jsonl: str | Path,
    *,
    config: ChunkerConfig | None = None,
    counter: TokenCounter | None = None,
) -> dict:
    """Chunk an explicit list of parser sidecar JSON files atomically into JSONL."""
    config = config or ChunkerConfig()
    config.validate()
    counter = counter or TokenCounter.load(
        config.tokenizer_model,
        require_exact=config.require_exact_tokens,
    )
    paths = [Path(item).expanduser().resolve() for item in json_paths]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"解析结果不存在：{path}")
    output = Path(output_jsonl).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    reports = []
    seen = set()
    total = 0
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=output.parent, delete=False, suffix=".tmp"
        ) as f:
            temp = Path(f.name)
            for path in paths:
                try:
                    data = json.loads(path.read_text(encoding="utf-8-sig"))
                    if (
                        not isinstance(data, dict)
                        or not isinstance(data.get("pages"), list)
                        or not data.get("file_name")
                    ):
                        continue
                    doc_id = data.get("sha256")
                    if doc_id and doc_id in seen:
                        reports.append(
                            {"source_json": str(path), "status": "duplicate_document"}
                        )
                        continue
                    chunks, report = chunk_document(data, path, config, counter)
                    # Buffer one document so errors never publish half a paper.
                    for chunk in chunks:
                        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    if doc_id:
                        seen.add(doc_id)
                    total += len(chunks)
                    reports.append(report)
                except Exception as exc:
                    logger.exception("切块失败：%s", path)
                    reports.append(
                        {"source_json": str(path), "status": "error", "error": str(exc)}
                    )
            f.flush()
            os.fsync(f.fileno())
        failed = any(report["status"] == "error" for report in reports)
        summary = {
            "chunker_version": CHUNKER_VERSION,
            "config": asdict(config),
            "total_chunks": total,
            "token_count_mode": counter.mode,
            "documents": reports,
            "output": str(output),
            "published": False,
        }
        if failed or not total:
            output.with_suffix(".report.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            raise RuntimeError(
                "部分文档切块失败或没有可入库内容；原切块文件未替换，请查看 "
                + str(output.with_suffix(".report.json"))
            )
        temp.replace(output)
        summary["published"] = True
        output.with_suffix(".report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    logger.info("切块完成：%s chunks → %s", total, output)
    return summary


def chunk_directory(
    input_dir: str | Path,
    output_jsonl: str | Path,
    *,
    config: ChunkerConfig | None = None,
    counter: TokenCounter | None = None,
) -> dict:
    root = Path(input_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"解析结果不存在：{root}")
    paths = [root] if root.is_file() else sorted(root.rglob("*.json"))
    return chunk_files(paths, output_jsonl, config=config, counter=counter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", default=str(PROJECT_ROOT / "data" / "markdown")
    )
    parser.add_argument(
        "--output", default=str(PROJECT_ROOT / "data" / "chunks" / "chunks.jsonl")
    )
    parser.add_argument("--tokenizer", default=MODEL_NAME)
    parser.add_argument("--require-exact-tokens", action="store_true")
    parser.add_argument("--include-references", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    chunk_directory(
        args.input,
        args.output,
        config=ChunkerConfig(
            tokenizer_model=args.tokenizer,
            require_exact_tokens=args.require_exact_tokens,
            include_references=args.include_references,
        ),
    )


if __name__ == "__main__":
    main()
