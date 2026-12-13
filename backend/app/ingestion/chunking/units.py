"""Convert a parsed document into structural text, figure and table units."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ...infra.embedding_client import MODEL_NAME
from ..cleaner import is_han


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
    data: dict[str, Any], config: ChunkerConfig, doc_id: str
) -> tuple[list[Unit], list[dict]]:
    units = []
    skipped = []
    path = ()
    heading_levels: dict[int, str] = {}
    pending_appendix_depth: int | None = None
    in_references = False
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
                    num_match = re.match(r"^\s*(\d+(?:\.\d+)*)\.?\s*(?=[^\W\d_])", text)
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

                sep = (
                    ""
                    if last
                    and first
                    and (is_han(last[-1]) or last[-1] in "，、")
                    and is_han(first[0])
                    else " "
                )
                previous.text = last + sep + first
                previous.pages = unique_items([*previous.pages, num])
                previous.block_refs.extend(unit.block_refs)
                previous.image_paths = unique_items(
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
