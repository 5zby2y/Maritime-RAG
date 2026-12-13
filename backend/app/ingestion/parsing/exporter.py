"""Write Markdown, equation sources and JSON sidecars."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import pymupdf

from ..models import ParsedDocument, ParsedPage, TextBlock
from .extraction import block_is_inside_table
from .images import ImageAsset, asset_insertions, image_markdown

logger = logging.getLogger(__name__)


def _yaml_escape(value: Any) -> str:
    text = str(value or "")
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").strip()


def _format_native_block_markdown(block: TextBlock) -> str:
    text = (block.text or "").strip()
    if not text:
        return ""
    role = block.role or "body"
    if role in {"header", "footer"}:
        return ""
    if role in {"title", "masthead"}:
        return f"## {text}"
    if role == "heading":
        level = block.section_level
        return f"{'#' * max(2, min(6, (level or 2) + 1))} {text}"
    if role == "caption":
        return f"*{text}*"
    return text


def _native_page_to_markdown(page: ParsedPage) -> str:
    parts: list[str] = []
    emitted_tables: set[int] = set()
    insertions = asset_insertions(page)

    for index, block in enumerate(page.blocks):
        parts.extend(image_markdown(asset) for asset in insertions.get(index, []))
        matching_tables = [
            table for table in page.native_tables if block_is_inside_table(block, table)
        ]
        if matching_tables:
            for table in sorted(matching_tables, key=lambda item: item.table_index):
                if table.table_index not in emitted_tables:
                    parts.append(table.markdown)
                    emitted_tables.add(table.table_index)
            continue
        rendered = _format_native_block_markdown(block)
        if rendered:
            parts.append(rendered)

    parts.extend(
        image_markdown(asset) for asset in insertions.get(len(page.blocks), [])
    )
    if not page.blocks and page.text:
        parts.append(page.text.strip())

    for table in sorted(
        page.native_tables, key=lambda item: (item.bbox[1], item.bbox[0])
    ):
        if table.table_index not in emitted_tables:
            parts.append(table.markdown)
            emitted_tables.add(table.table_index)

    markdown = "\n\n".join(part for part in parts if part.strip()).strip()
    return markdown or (page.text or "").strip()


def save_markdown(document: ParsedDocument, output_path: str | Path) -> None:
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    metadata = document.metadata or {}
    title = metadata.get("title") or Path(document.file_name).stem
    author = metadata.get("author") or ""

    parts: list[str] = [
        "---",
        f'title: "{_yaml_escape(title)}"',
        f'source_file: "{_yaml_escape(document.file_name)}"',
        f'author: "{_yaml_escape(author)}"',
        f"page_count: {document.page_count}",
        f'parser_version: "{_yaml_escape(document.parser_version)}"',
        "---",
        "",
        f"# {title}",
        "",
    ]

    for page in document.pages:
        reason_text = ",".join(page.route_reasons).replace("--", "-")
        scans = [asset for asset in page.image_assets if asset.kind == "scan"]
        scan_comment = f"; image={scans[0].image_path}" if scans else ""
        parts.append(
            f"<!-- page={page.page_num}; route={page.route}; "
            f"complexity={page.complexity_score}; reasons={reason_text}{scan_comment} -->"
        )
        parts.append("")
        if page.error:
            error_text = page.error.replace("--", "-").replace("\n", " ")
            parts.append(f"<!-- extraction_error: {error_text} -->")

        if page.route in {
            "pymupdf",
            "pymupdf_fallback",
            "pymupdf_table",
            "pymupdf_table_fallback",
        }:
            content = _native_page_to_markdown(page)
        else:
            content = (page.text or "").strip()
            other_images = [
                image_markdown(asset)
                for asset in page.image_assets
                if asset.display_in_markdown
                and asset.kind not in {"scan", "scan_source"}
            ]
            content = "\n\n".join([content, *other_images]).strip()

        if content:
            parts.append(content)
            parts.append("")
        for asset in scans:
            parts.append(image_markdown(asset))
            parts.append("")

    path.write_text("\n".join(parts).strip() + "\n", encoding="utf-8")
    logger.info("Markdown 已保存: %s", path)


def export_equation_sources(
    document: ParsedDocument, output_markdown: str | Path, *, dpi: int = 220
) -> None:
    """Export visual crops for complex multi-line / symbol-heavy display equations."""
    has_equations = any(
        b.role == "equation"
        for p in document.pages
        if p.route.startswith("pymupdf")
        for b in p.blocks
    )
    if not has_equations:
        return

    assets_dir = Path(output_markdown).resolve().parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(document.file_path) as pdf:
        for parsed in document.pages:
            if not parsed.route.startswith("pymupdf"):
                continue
            for block in parsed.blocks:
                if block.role != "equation" or any(
                    block_is_inside_table(block, t) for t in parsed.native_tables
                ):
                    continue
                if "\n" not in block.text and not any(c in block.text for c in "∑∫′ˆ"):
                    continue
                rect = pymupdf.Rect(
                    block.x0 - 2, block.y0 - 2, block.x1 + 2, block.y1 + 2
                )
                if (
                    rect.height > parsed.height * 0.25
                    or len(re.findall(r"[A-Za-z]{3,}", block.text)) >= 3
                ):
                    continue
                pdf_page = pdf[parsed.page_num - 1]
                rect &= pdf_page.rect * pdf_page.derotation_matrix
                name = (
                    f"page_{parsed.page_num:03d}_equation_{block.block_index:03d}.png"
                )
                asset = ImageAsset(
                    parsed.page_num,
                    len(parsed.image_assets) + 1,
                    tuple(rect),
                    f"assets/{name}",
                    caption="公式原图（结构以原图为准）",
                    caption_block_index=block.block_index,
                    kind="equation",
                    extraction_method="rendered_equation",
                )
                try:
                    pix = pdf_page.get_pixmap(
                        dpi=dpi,
                        clip=rect * pdf_page.rotation_matrix,
                        alpha=False,
                    )
                    pix.save(assets_dir / name)
                    asset.width, asset.height = pix.width, pix.height
                    parsed.image_assets.append(asset)
                except Exception:
                    logger.exception("公式原图导出失败 | page=%s", parsed.page_num)


def save_json(document: ParsedDocument, output_path: str | Path) -> None:
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("JSON 已保存: %s", path)
