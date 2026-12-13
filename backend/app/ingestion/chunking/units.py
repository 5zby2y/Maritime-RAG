"""Convert a parsed document into structural text, figure and table units."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ...infra.embeddings.config import MODEL_NAME
from ...infra.storage import sha256_json
from ..cleaner import is_han
from .sections import SectionState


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


def clean_text(text: str, *, equation: bool = False) -> str:
    text = str(text or "").replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\u00ad\s*\n\s*", "", text).replace("\u00ad", "")
    if equation:
        return re.sub(r"[ \t\u00a0]+", " ", text).strip()
    # Keep real hyphens, but join words split across PDF lines.
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def unique_items(items):
    return list(dict.fromkeys(items))


def merge_units(units: list[Unit], *, formula_group: bool = False) -> Unit:
    first = units[0]
    return Unit(
        "\n\n".join(u.text for u in units if u.text),
        first.kind,
        first.section_path,
        unique_items(p for u in units for p in u.pages),
        [b for u in units for b in u.block_refs],
        unique_items(p for u in units for p in u.image_paths),
        unique_items(t for u in units for t in u.table_ids),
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


def _plain_page(page, assets, sections: SectionState, units: list[Unit]) -> None:
    paths = [a["image_path"] for a in assets if a.get("kind") == "scan"]
    for paragraph in re.split(r"\n\s*\n", page["text"]):
        kept = [
            line
            for line in paragraph.splitlines()
            if sections.keep_plain_line(clean_text(line))
        ]
        if text := clean_text("\n".join(kept)):
            units.append(
                Unit(
                    text,
                    "text",
                    sections.path,
                    [int(page["page_num"])],
                    image_paths=paths,
                )
            )


def _append_text(units: list[Unit], unit: Unit, continued: bool) -> None:
    """Only join continuations on consecutive pages of the same section."""
    previous = units[-1] if units else None
    if not (
        continued
        and previous
        and previous.kind == "text"
        and previous.section_path == unit.section_path
        and previous.pages[-1] == unit.pages[0] - 1
    ):
        units.append(unit)
        return
    last, first = previous.text.rstrip(), unit.text.lstrip()
    join = (
        last and first and (is_han(last[-1]) or last[-1] in "，、") and is_han(first[0])
    )
    previous.text = last + ("" if join else " ") + first
    previous.pages = unique_items(previous.pages + unit.pages)
    previous.block_refs.extend(unit.block_refs)
    previous.image_paths = unique_items(previous.image_paths + unit.image_paths)


def _page_assets(assets):
    figures, equations = {}, {}
    for asset in assets:
        index = asset.get("caption_block_index")
        if asset.get("kind") == "equation":
            equations.setdefault(index, []).append(asset["image_path"])
        elif asset.get("kind") == "figure" and asset.get("caption"):
            figures.setdefault(index, []).append(asset)
    return figures, equations


def _structured_page(
    page, assets, sections: SectionState, doc_id: str, units: list[Unit]
) -> None:
    num = int(page["page_num"])
    blocks = page.get("blocks", [])
    tables = page.get("native_tables", [])
    captions = {int(t["table_index"]): _table_caption(blocks, t) for t in tables}
    figures, equations = _page_assets(assets)
    emitted_tables, emitted_figures = set(), set()

    def emit_table(table):
        idx = int(table["table_index"])
        if idx in emitted_tables:
            return
        emitted_tables.add(idx)
        units.append(
            Unit(
                table.get("markdown", ""),
                "table",
                sections.path,
                [num],
                table_ids=[f"{doc_id[:16]}:p{num}:table{idx}"],
                table=table,
                caption=captions[idx],
            )
        )

    for block in blocks:
        role = block.get("role", "body")
        text = clean_text(block.get("text", ""), equation=role == "equation")
        if not text:
            continue
        role = sections.consume(text, role, block.get("section_level"))
        if role is None:
            continue
        matched = [t for t in tables if role != "caption" and _in_table(block, t)]
        if matched:
            for table in matched:
                emit_table(table)
            continue
        index = block.get("block_index")
        if index not in figures and role == "caption" and text in captions.values():
            continue
        ref = {"page": num, "block_index": index, "bbox": list(_rect(block))}
        if index in figures:
            emitted_figures.add(index)
            units.append(
                Unit(
                    text,
                    "figure",
                    sections.path,
                    [num],
                    block_refs=[ref],
                    image_paths=[a["image_path"] for a in figures[index]],
                )
            )
            continue
        ref.update(
            role=role,
            column=block.get("column"),
            region_index=block.get("region_index"),
        )
        unit = Unit(
            text,
            "text",
            sections.path,
            [num],
            block_refs=[ref],
            image_paths=equations.get(index, []),
            formula_group=role == "equation",
        )
        _append_text(units, unit, block.get("continued_from_previous_page", False))

    if not sections.visible:
        return
    for table in tables:
        emit_table(table)
    for index, group in figures.items():
        if index not in emitted_figures:
            units.append(
                Unit(
                    clean_text(group[0]["caption"]),
                    "figure",
                    sections.path,
                    [num],
                    image_paths=[a["image_path"] for a in group],
                )
            )


def document_id(data: dict[str, Any]) -> str:
    return data.get("sha256") or sha256_json(data)


def document_units(
    data: dict[str, Any], config: ChunkerConfig, doc_id: str | None = None
) -> tuple[list[Unit], list[dict]]:
    doc_id = doc_id or document_id(data)
    units = []
    skipped = []
    sections = SectionState(config.include_references)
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
        if page.get("blocks") or page.get("native_tables"):
            _structured_page(page, assets, sections, doc_id, units)
        else:
            _plain_page(page, assets, sections, units)
    return _group_equations(units), skipped


def _group_equations(units: list[Unit]) -> list[Unit]:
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
            grouped.append(merge_units(cluster, formula_group=True))
        else:
            grouped.append(current)
            i += 1
    return grouped
