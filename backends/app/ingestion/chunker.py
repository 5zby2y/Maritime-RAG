"""Structure-aware chunking from parsed PDF/text JSON sidecars into chunks.jsonl."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from ..client.embedding_client import MODEL_NAME, TokenCounter
from ..config.logging import configure_logging
from ..config.settings import DATA_DIR, PROJECT_ROOT
from ..repository.file_storage import atomic_json, portable_path

logger = logging.getLogger(__name__)
CHUNKER_VERSION = "1.4.0-structure"
MIN_ADAPTIVE_OVERLAP = 24

_REF_RE = re.compile(r"(?:\d+(?:\.\d+)*(?:\.\s*|\s+))?(?:references|bibliography|参考文献)\s*[:：]?", re.IGNORECASE)
_APPENDIX_RE = re.compile(r"^(?:Appendix|Appendices|Annex|Supplementary (?:material|data|information)|附\s*录)(?:\s|[.:：]|$)", re.IGNORECASE)
_BARE_APPENDIX_RE = re.compile(r"(?:附\s*录|Appendix|Annex)\s*(?:[一二三四五六七八九十百千万\d]+|[IVXLCDM]+|[A-Z])", re.IGNORECASE)
_NUM_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s*(?=[^\W\d_])")
_TABLE_CAP_RE = re.compile(r"^\s*(?:Table|Tab\.?|表)\s*\d+", re.IGNORECASE)


@dataclass
class ChunkerConfig:
    """Token budget and structural behavior for document chunking."""

    target_tokens: int = 450
    max_tokens: int = 750
    overlap_tokens: int = 90
    min_tokens: int = 60
    include_references: bool = False
    tokenizer_model: str = MODEL_NAME
    require_exact_tokens: bool = False

    def validate(self) -> None:
        if not 8 <= self.min_tokens <= self.target_tokens <= self.max_tokens:
            raise ValueError("需要 8 <= min_tokens <= target_tokens <= max_tokens")
        if not 0 <= self.overlap_tokens < self.target_tokens:
            raise ValueError("overlap_tokens 需要小于 target_tokens")


@dataclass
class DocumentUnit:
    """Atomic semantic unit (paragraph, formula group, table, or figure caption)."""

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
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def unique(items: Any) -> list[Any]:
    return list(dict.fromkeys(items))


def merge(units: list[DocumentUnit], *, formula_group: bool = False) -> DocumentUnit:
    first = units[0]
    return DocumentUnit(
        "\n\n".join(u.text for u in units if u.text),
        first.kind,
        first.section_path,
        unique(p for u in units for p in u.pages),
        [b for u in units for b in u.block_refs],
        unique(p for u in units for p in u.image_paths),
        unique(t for u in units for t in u.table_ids),
        formula_group=formula_group or any(u.formula_group for u in units),
        split_reason=next((u.split_reason for u in units if u.split_reason and u.split_reason != "overlap"), None),
    )


def rect(block: dict[str, Any]) -> tuple[float, float, float, float]:
    return float(block["x0"]), float(block["y0"]), float(block["x1"]), float(block["y1"])


def in_table(block: dict[str, Any], table: dict[str, Any]) -> bool:
    a, b = rect(block), table["bbox"]
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
        return True
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1.0)
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / area >= 0.35


def heading_path(path: tuple[str, ...], heading: str) -> tuple[str, ...]:
    if m := _NUM_HEADING_RE.match(heading):
        level = len(m.group(1).split("."))
        numeric = [h for h in path if re.match(r"^\d", h)]
        return tuple(numeric[: level - 1] + [heading])
    return (heading,)


def is_references(path: tuple[str, ...]) -> bool:
    return bool(path and _REF_RE.fullmatch(path[-1].strip()))


def is_appendix(heading: str) -> bool:
    return bool(_APPENDIX_RE.match(heading))


def is_bare_appendix_label(heading: str) -> bool:
    return bool(_BARE_APPENDIX_RE.fullmatch(heading.strip()))


def is_appendix_subtitle(text: str) -> bool:
    s = text.strip()
    return (
        2 <= len(s) <= 45
        and "\n" not in s
        and not re.search(r"[。；！？!?]", s)
        and not re.match(r"^(?:\d+[.．、]|[（(][a-zA-ZivxIVX一二三四五六七八九十\d]+[）)])", s)
    )


def table_caption(blocks: list[dict[str, Any]], table: dict[str, Any]) -> str:
    y0 = table["bbox"][1]
    caps = [b for b in blocks if _TABLE_CAP_RE.match(b.get("text", "")) and -2 <= y0 - float(b.get("y1", 0)) <= 60]
    return clean_text(min(caps, key=lambda b: abs(y0 - float(b.get("y1", 0))))["text"]) if caps else ""


def _doc_id(data: dict[str, Any]) -> str:
    return data.get("sha256") or hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def document_units(data: dict[str, Any], config: ChunkerConfig) -> tuple[list[DocumentUnit], list[dict[str, Any]]]:
    """Convert parsed page JSON into ordered semantic units and skipped-page diagnostics."""
    units: list[DocumentUnit] = []
    skipped: list[dict[str, Any]] = []
    path: tuple[str, ...] = ()
    heading_levels: dict[int, str] = {}
    pending_appendix_depth: int | None = None
    in_references = False
    doc_id = _doc_id(data)

    for page in data["pages"]:
        num = int(page["page_num"])
        quality = page.get("quality", {})
        if (
            page.get("route", "pymupdf") == "failed"
            or ("scanned" in page.get("route_reasons", []) and page.get("error"))
            or quality.get("status") == "error"
            or not str(page.get("text", "")).strip()
        ):
            skipped.append({"page": num, "reason": page.get("error") or quality.get("status") or "empty_text"})
            continue

        assets = [a for a in page.get("image_assets", []) if not a.get("error") and a.get("display_in_markdown", True)]
        blocks, tables = page.get("blocks", []), page.get("native_tables", [])

        if not blocks and not tables:
            scan_paths = [a["image_path"] for a in assets if a.get("kind") == "scan"]
            for para in re.split(r"\n\s*\n", page["text"]):
                kept: list[str] = []
                for line in para.splitlines():
                    heading = clean_text(line)
                    if is_references((heading,)):
                        in_references, path = True, (heading,)
                        continue
                    if in_references and is_appendix(heading):
                        in_references, path = False, (heading,)
                        continue
                    if not in_references or config.include_references:
                        kept.append(line)
                if text := clean_text("\n".join(kept)):
                    units.append(DocumentUnit(text, "text", path, [num], image_paths=scan_paths))
            continue

        emitted: set[int] = set()
        emitted_figures: set[int] = set()
        captions_by_block: dict[Any, list[dict[str, Any]]] = {}
        equations_by_block: dict[Any, list[dict[str, Any]]] = {}
        for asset in assets:
            idx = asset.get("caption_block_index")
            if asset.get("kind") == "equation":
                equations_by_block.setdefault(idx, []).append(asset)
            elif asset.get("kind") == "figure" and asset.get("caption"):
                captions_by_block.setdefault(idx, []).append(asset)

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
            units.append(DocumentUnit(
                table.get("markdown", ""), "table", section_path, [page_num],
                table_ids=[f"{doc_id[:16]}:p{page_num}:table{idx}"],
                table=table, caption=table_caption(page_blocks, table),
            ))

        for block in blocks:
            role = block.get("role", "body")
            index = block.get("block_index")
            text = clean_text(block.get("text", ""), equation=role == "equation")
            if not text:
                continue
            if role not in {"header", "footer"} and is_references((text,)):
                in_references, pending_appendix_depth, path = True, None, (text,)
                continue
            if role in {"header", "footer", "title"}:
                continue
            if in_references:
                if role == "heading" and is_appendix(text):
                    in_references = False
                elif not config.include_references:
                    continue
                elif role == "heading":
                    role = "body"

            if role == "heading":
                pending_appendix_depth = None
                depth = block.get("section_level")
                if isinstance(depth, int) and 1 <= depth <= 6:
                    heading_levels = {k: v for k, v in heading_levels.items() if k < depth}
                    heading_levels[depth] = text
                    path = tuple(heading_levels[k] for k in sorted(heading_levels))
                    if is_bare_appendix_label(text):
                        pending_appendix_depth = depth
                else:
                    num_match = _NUM_HEADING_RE.match(text)
                    parent_depths = [k for k, v in heading_levels.items() if not re.match(r"^\d", v)]
                    if num_match and parent_depths:
                        eff = max(parent_depths) + len(num_match.group(1).split("."))
                        heading_levels = {k: v for k, v in heading_levels.items() if k < eff}
                        heading_levels[eff] = text
                        path = tuple(heading_levels[k] for k in sorted(heading_levels))
                    else:
                        heading_levels.clear()
                        path = heading_path(path, text)
                        if is_bare_appendix_label(text):
                            heading_levels[1] = text
                            pending_appendix_depth = 1
                continue

            if pending_appendix_depth is not None:
                target_depth, pending_appendix_depth = pending_appendix_depth, None
                if role == "body" and is_appendix_subtitle(text) and target_depth in heading_levels:
                    heading_levels[target_depth] = f"{heading_levels[target_depth]} - {text}"
                    path = tuple(heading_levels[k] for k in sorted(heading_levels))
                    continue

            if matched := [t for t in tables if role != "caption" and in_table(block, t)]:
                for table in matched:
                    emit_table(table, section_path=path)
                continue
            if index in captions_by_block:
                group = captions_by_block[index]
                emitted_figures.add(index)
                units.append(DocumentUnit(
                    text, "figure", path, [num],
                    image_paths=[a["image_path"] for a in group],
                    block_refs=[{"page": num, "block_index": index, "bbox": list(rect(block))}],
                ))
                continue
            if role == "caption" and any(table_caption(blocks, t) == clean_text(text) for t in tables):
                continue

            unit = DocumentUnit(
                text, "text", path, [num],
                block_refs=[{
                    "page": num, "block_index": index, "bbox": list(rect(block)),
                    "role": role, "column": block.get("column"), "region_index": block.get("region_index"),
                }],
                image_paths=[a["image_path"] for a in equations_by_block.get(index, [])],
                formula_group=role == "equation",
            )
            if (
                block.get("continued_from_previous_page")
                and units
                and units[-1].kind == "text"
                and units[-1].section_path == unit.section_path
                and units[-1].pages[-1] == num - 1
            ):
                prev = units[-1]
                last, first = prev.text.rstrip(), unit.text.lstrip()
                is_han = lambda ch: "\u4e00" <= ch <= "\u9fff"  # noqa: E731
                sep = "" if last and first and (is_han(last[-1]) or last[-1] in "，、") and is_han(first[0]) else " "
                prev.text = last + sep + first
                prev.pages = unique([*prev.pages, num])
                prev.block_refs.extend(unit.block_refs)
                prev.image_paths = unique([*prev.image_paths, *unit.image_paths])
            else:
                units.append(unit)

        if not in_references or config.include_references:
            for table in tables:
                emit_table(table, section_path=path)
            for index, group in captions_by_block.items():
                if index not in emitted_figures:
                    units.append(DocumentUnit(
                        clean_text(group[0]["caption"]), "figure", path, [num],
                        image_paths=[a["image_path"] for a in group],
                    ))

    return _group_formulas(units), skipped


def _group_formulas(units: list[DocumentUnit]) -> list[DocumentUnit]:
    grouped: list[DocumentUnit] = []
    i = 0
    while i < len(units):
        cur = units[i]
        if cur.kind == "text" and cur.formula_group:
            cluster: list[DocumentUnit] = []
            if grouped and grouped[-1].kind == "text" and grouped[-1].section_path == cur.section_path:
                cluster.append(grouped.pop())
            cluster.append(cur)
            i += 1
            following = 0
            while i < len(units) and following < 3:
                nxt = units[i]
                if nxt.kind != "text" or nxt.section_path != cur.section_path or nxt.formula_group:
                    break
                cluster.append(nxt)
                i += 1
                following += 1
                if following >= 1 and not re.match(r"^(where\b|式中|其中)", nxt.text, re.IGNORECASE):
                    break
            grouped.append(merge(cluster, formula_group=True))
        else:
            grouped.append(cur)
            i += 1
    return grouped


def build_context(title: str, path: tuple[str, ...]) -> str:
    parts = [f"Title: {title[:240]}" if title else "", f"Section: {' > '.join(path)[-300:]}" if path else ""]
    return "\n".join(p for p in parts if p)


def embedding_text(context: str, text: str) -> str:
    return f"{context}\n\n{text}" if context else text


def table_markdown(headers: list[str], rows: list[list[Any]]) -> str:
    cell = lambda x: re.sub(r"\s+", " ", str(x if x is not None else "")).replace("|", "\\|").strip()  # noqa: E731
    lines = [
        "| " + " | ".join(cell(x) for x in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(cell(x) for x in row) + " |" for row in rows),
    ]
    return "\n".join(lines)


def _max_fit_end(start: int, limit: int, fits: Callable[[int], bool]) -> int:
    low, high = start, limit
    while low < high:
        mid = (low + high + 1) // 2
        if fits(mid):
            low = mid
        else:
            high = mid - 1
    return low


def split_table_row(
    headers: list[str],
    row: list[Any],
    *,
    row_index: int,
    prefix: str,
    caption: str,
    counter: TokenCounter,
    max_tokens: int,
):
    """Emit lossless cell fragments for oversized rows without fabricating alignment."""
    fragments: list[tuple[str, dict[str, Any]]] = []
    for col, value in enumerate(row):
        raw = str(value if value is not None else "")
        header = str(headers[col]) if col < len(headers) else f"Column_{col + 1}"
        full_label = (
            f"Extracted table row {row_index + 1}, column {col + 1}: {header}\n"
            "Cell fragment; merged-cell values are not aligned to other columns.\n"
        )
        long_header = counter.count(embedding_text(prefix, caption + full_label)) > max_tokens - 32
        if long_header:
            hlabel = f"Extracted table row {row_index + 1}, column {col + 1}: HEADER fragment\n"
            hstart = 0
            while hstart < len(header):
                hend = _max_fit_end(hstart, len(header), lambda m, s=hstart: counter.count(embedding_text(prefix, caption + hlabel + header[s:m])) <= max_tokens)
                if hend == hstart:
                    raise ValueError(f"表格上下文超过预算：row={row_index}, column={col}")
                part = header[hstart:hend]
                fragments.append((caption + hlabel + part, {
                    "column_index": col, "header": header, "fragment_kind": "header",
                    "header_text": part, "header_char_start": hstart, "header_char_end": hend,
                }))
                hstart = hend

        label = (
            f"Extracted table row {row_index + 1}, column {col + 1}: VALUE fragment\n"
            "Header is split separately; merged-cell values are not realigned.\n"
            if long_header else full_label
        )
        start = 0
        while start < len(raw) or (not raw and start == 0):
            render = lambda end, s=start: caption + label + raw[s:end]  # noqa: E731
            if counter.count(embedding_text(prefix, render(len(raw)))) <= max_tokens:
                end = len(raw)
            else:
                end = _max_fit_end(start, len(raw), lambda m: counter.count(embedding_text(prefix, render(m))) <= max_tokens)
                breaks = [start + m.end() for m in re.finditer(r"<br\s*/?>|\n", raw[start:end], re.IGNORECASE) if m.end() >= (end - start) * 0.65]
                if breaks:
                    end = breaks[-1]
                while end > start and counter.count(embedding_text(prefix, render(end))) > max_tokens:
                    end -= 1
                if end == start:
                    raise ValueError(f"表格列标题或图注超过预算：row={row_index}, column={col}，请缩短上下文或增加 max_tokens")
            fragments.append((render(end), {
                "column_index": col, "header": header, "fragment_kind": "value",
                "char_start": start, "char_end": end, "cell_text": raw[start:end],
            }))
            if end == len(raw):
                break
            start = end

    total = len(fragments)
    for idx, (text, cell) in enumerate(fragments):
        yield text, {
            "table_row_start": row_index,
            "table_row_end": row_index,
            "table_headers": headers,
            "table_row_fragment_index": idx,
            "table_row_fragment_count": total,
            "table_cell_fragments": [cell],
            "table_structure_warning": "oversize_extracted_row; cell values not realigned",
        }


def fit_adaptive_overlap(
    carry: DocumentUnit, atom: DocumentUnit, *, context: str, counter: TokenCounter, max_tokens: int
) -> DocumentUnit | None:
    if counter.count(embedding_text(context, merge([carry, atom]).text)) <= max_tokens:
        return carry
    remaining = max_tokens - counter.count(embedding_text(context, atom.text)) - 4
    while remaining >= MIN_ADAPTIVE_OVERLAP:
        if not (tail := counter.tail(carry.text, remaining)):
            break
        candidate = replace(carry, text=tail)
        if counter.count(embedding_text(context, merge([candidate, atom]).text)) <= max_tokens:
            return candidate
        remaining -= 8
    return None


def chunk_document(
    data: dict[str, Any],
    source_json: str | Path,
    config: ChunkerConfig | None = None,
    counter: TokenCounter | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Chunk one parsed document JSON sidecar into schema-compatible chunk records."""
    config = config or ChunkerConfig()
    config.validate()
    counter = counter or TokenCounter.load(config.tokenizer_model, require_exact=config.require_exact_tokens)
    if not isinstance(data.get("pages"), list) or not data.get("file_name"):
        raise ValueError("不是 PDF parser 的 JSON sidecar：需要 pages 和 file_name")

    source = Path(source_json).resolve()
    metadata = data.get("metadata") or {}
    title = clean_text(metadata.get("title") or Path(data["file_name"]).stem)
    doc_id = _doc_id(data)
    units, skipped = document_units(data, config)
    chunks: list[dict[str, Any]] = []
    pending: list[DocumentUnit] = []
    carry: DocumentUnit | None = None

    def make(u: DocumentUnit, *, overlap: int = 0, extra: dict[str, Any] | None = None) -> None:
        context = build_context(title, u.section_path)
        emb = embedding_text(context, u.text)
        tokens = counter.count(emb)
        if tokens > config.max_tokens:
            raise ValueError(f"{data['file_name']} p{u.pages}: chunk 仍超过上限 ({tokens}>{config.max_tokens})")
        index = len(chunks)
        sig = json.dumps([CHUNKER_VERSION, doc_id, u.kind, u.section_path, u.pages, emb, u.table_ids], ensure_ascii=False)
        cid = f"{doc_id[:16]}_{index:06d}_{hashlib.sha256(sig.encode()).hexdigest()[:12]}"
        imgs = unique(u.image_paths)
        chunks.append({
            "chunk_id": cid, "document_id": doc_id, "source_file": data["file_name"],
            "source_json": portable_path(source), "source_pdf": portable_path(data.get("file_path")),
            "title": title, "author": metadata.get("author", ""),
            "section": u.section_path[0] if u.section_path else "",
            "subsection": u.section_path[-1] if len(u.section_path) > 1 else "",
            "section_path": list(u.section_path),
            "page_start": min(u.pages), "page_end": max(u.pages), "pages": sorted(set(u.pages)),
            "chunk_index": index, "content_type": u.kind, "text": u.text, "embedding_text": emb,
            "token_count": tokens, "token_count_mode": counter.mode, "tokenizer_model": counter.model_name,
            "short_chunk": tokens < config.min_tokens, "overlap_tokens": overlap,
            "formula_group": u.formula_group, "split_reason": u.split_reason,
            "image_paths": imgs, "image_files": [portable_path(source.parent / p) for p in imgs],
            "table_ids": u.table_ids, "block_refs": u.block_refs,
            "parser_version": data.get("parser_version"), "chunker_version": CHUNKER_VERSION,
            **(extra or {}),
        })

    def budget(u: DocumentUnit) -> int:
        return config.max_tokens - counter.count(build_context(title, u.section_path)) - 8

    def flush(*, continue_section: bool = False) -> None:
        nonlocal pending, carry
        if not pending:
            return
        merged = merge(pending)
        make(merged, overlap=counter.count(carry.text) if carry is not None else 0)
        # 仅基于本块非 overlap 单元构造下一块 carry，保留直接来源页码同时避免多跳雪球式膨胀
        own_units = [u for u in pending if u.split_reason != "overlap"]
        carry = None
        if continue_section and config.overlap_tokens and not merged.formula_group and own_units:
            own_merged = merge(own_units)
            if tail := counter.tail(own_merged.text, config.overlap_tokens):
                last_unit = own_units[-1]
                carry = replace(
                    own_merged,
                    text=tail,
                    pages=last_unit.pages[-1:] if last_unit.pages else [],
                    block_refs=last_unit.block_refs[-1:] if last_unit.block_refs else [],
                    image_paths=[],
                    table_ids=[],
                    split_reason="overlap",
                )
        pending = []

    for unit in units:
        if unit.kind != "text":
            flush()
            carry = None
            if unit.kind == "figure":
                for part in counter.split(unit.text, budget(unit)):
                    make(replace(unit, text=part))
                continue
            table = unit.table or {}
            headers, rows = table.get("headers") or [], table.get("rows") or []
            if not headers or not rows:
                for part in counter.split(unit.text, budget(unit)):
                    make(replace(unit, text=part, split_reason="unstructured_table"))
                continue
            caption = f"{unit.caption}\n\n" if unit.caption else ""
            prefix = build_context(title, unit.section_path)
            oversized_header = counter.count(embedding_text(prefix, caption + table_markdown(headers, []))) >= config.max_tokens
            group: list[list[Any]] = []
            start = 0
            for ridx, row in enumerate(rows):
                if counter.count(embedding_text(prefix, caption + table_markdown(headers, [*group, row]))) <= config.max_tokens:
                    group.append(row)
                    continue
                if group:
                    make(replace(unit, text=caption + table_markdown(headers, group)), extra={"table_row_start": start, "table_row_end": ridx - 1, "table_headers": headers})
                    group, start = [], ridx
                if oversized_header or counter.count(embedding_text(prefix, caption + table_markdown(headers, [row]))) > config.max_tokens:
                    for text, extra in split_table_row(headers, row, row_index=ridx, prefix=prefix, caption=caption, counter=counter, max_tokens=config.max_tokens):
                        make(replace(unit, text=text, split_reason="oversize_table_row"), extra=extra)
                    start = ridx + 1
                else:
                    group = [row]
            if group:
                make(replace(unit, text=caption + table_markdown(headers, group)), extra={"table_row_start": start, "table_row_end": len(rows) - 1, "table_headers": headers})
            continue

        if pending and pending[-1].section_path != unit.section_path:
            flush()
            carry = None
        if carry is not None and carry.section_path != unit.section_path:
            carry = None
        parts = counter.split(unit.text, budget(unit))
        ctx = build_context(title, unit.section_path)
        for part in parts:
            atom = replace(unit, text=part, split_reason="oversize_semantic_unit" if len(parts) > 1 else None)
            if pending and counter.count(embedding_text(ctx, merge([*pending, atom]).text)) > config.max_tokens:
                flush(continue_section=True)
            if not pending and carry is not None:
                carry = fit_adaptive_overlap(carry, atom, context=ctx, counter=counter, max_tokens=config.max_tokens)
                if carry is not None:
                    pending = [carry]
            pending.append(atom)
            if counter.count(embedding_text(ctx, merge(pending).text)) >= config.target_tokens:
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
        "split_table_row_chunks": sum(c["split_reason"] == "oversize_table_row" for c in chunks),
        "missing_images": sorted({p for c in chunks for p in c["image_files"] if p and not (PROJECT_ROOT / Path(p)).is_file()}),
        "status": "ok" if chunks else "no_chunks",
    }
    return chunks, report


def chunk_directory(
    input_dir: str | Path,
    output_jsonl: str | Path,
    *,
    config: ChunkerConfig | None = None,
    counter: TokenCounter | None = None,
    include_paths: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Chunk parsed sidecar JSON files in input_dir (or explicit include_paths) atomically into output_jsonl."""
    config = config or ChunkerConfig()
    config.validate()
    counter = counter or TokenCounter.load(config.tokenizer_model, require_exact=config.require_exact_tokens)
    root, output = Path(input_dir).resolve(), Path(output_jsonl).resolve()
    if include_paths is not None:
        paths = [Path(p).resolve() for p in include_paths if Path(p).is_file()]
    else:
        if not root.exists():
            raise FileNotFoundError(f"解析结果不存在：{root}")
        paths = [root] if root.is_file() else sorted(root.rglob("*.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    seen: set[str] = set()
    total = 0
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False, suffix=".tmp") as stream:
            temp = Path(stream.name)
            for path in paths:
                try:
                    data = json.loads(path.read_text(encoding="utf-8-sig"))
                    if not isinstance(data, dict) or not isinstance(data.get("pages"), list) or not data.get("file_name"):
                        continue
                    doc_id = data.get("sha256")
                    if doc_id and doc_id in seen:
                        reports.append({"source_json": str(path), "status": "duplicate_document"})
                        continue
                    chunks, report = chunk_document(data, path, config, counter)
                    for chunk in chunks:
                        stream.write(json.dumps(chunk, ensure_ascii=False, allow_nan=False) + "\n")
                    if doc_id:
                        seen.add(doc_id)
                    total += len(chunks)
                    reports.append(report)
                except Exception as exc:
                    logger.exception("切块失败：%s", path)
                    reports.append({"source_json": str(path), "status": "error", "error": str(exc)})
            stream.flush()
            os.fsync(stream.fileno())

        summary = {
            "chunker_version": CHUNKER_VERSION,
            "config": asdict(config),
            "total_chunks": total,
            "token_count_mode": counter.mode,
            "documents": reports,
            "output": str(output),
            "published": False,
        }
        if any(r["status"] == "error" for r in reports) or not total:
            atomic_json(output.with_suffix(".report.json"), summary)
            raise RuntimeError(f"部分文档切块失败或没有可入库内容；原切块文件未替换，请查看 {output.with_suffix('.report.json')}")
        temp.replace(output)
        summary["published"] = True
        atomic_json(output.with_suffix(".report.json"), summary)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    logger.info("切块完成：%s chunks -> %s", total, output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default=str(DATA_DIR / "markdown"))
    parser.add_argument("--output", default=str(DATA_DIR / "chunks" / "chunks.jsonl"))
    parser.add_argument("--tokenizer", default=MODEL_NAME)
    parser.add_argument("--require-exact-tokens", action="store_true")
    parser.add_argument("--include-references", action="store_true")
    args = parser.parse_args()
    configure_logging()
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
