"""Universal fast native PDF parser (PyMuPDF -> structured blocks, Markdown & JSON).

Design principles:
1. Visual-line-first extraction: reconstruct same-baseline fragments (e.g. hanging
   indents like ``第七条  船员应当...``, ``(a)  本规则...``, ``.7  Auxiliary...``)
   before semantic classification or paragraph reflow.
2. Universal geometry + strict negative guardrails: typography statistics, embedded
   PDF TOC bookmarks, column/margin geometry, and ironclad anti-false-heading rules
   instead of per-document text hacks.
3. Table-aware single-pass pipeline: detect native tables up front (with cheap
   drawing pre-filtering), exclude table interiors from body layout/heading analysis,
   and keep per-page routing ready for scanned-page fallback.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from time import perf_counter
from typing import Any

import pymupdf

from ...core.settings import PROJECT_ROOT
from ...infra.storage import sha256_file
from .assets import (
    ImageAsset,
    asset_insertions,
    export_document_assets,
    image_markdown,
)
from .cleaner import (
    _normalize_title_for_match,
    _replacement_ratio,
    normalize_text,
)
from .layout import (
    _assign_and_order_region_lines,
    _block_is_inside_table,
    _detect_repeated_chrome,
    _DocProfile,
    _estimate_body_metrics,
    _extract_raw_lines,
    _image_stats,
    _infer_region_gutter,
    _mark_chrome_lines,
    _merge_same_baseline_lines,
    _segment_vertical_regions,
    _tag_table_lines,
    _VisualLine,
)
from .models import (
    LayoutRegion,
    PageQuality,
    ParsedDocument,
    ParsedPage,
    ParserConfig,
    RouteDecision,
    TextBlock,
)
from .structure import (
    _classify_page_lines,
    _mark_cross_page_continuations,
    _reflow_page_blocks,
)
from .tables import NativeTable, extract_native_tables

__all__ = [
    "PARSER_VERSION",
    "ImageAsset",
    "LayoutRegion",
    "NativeTable",
    "PageQuality",
    "ParsedDocument",
    "ParsedPage",
    "ParserConfig",
    "RouteDecision",
    "TextBlock",
    "asset_insertions",
    "collect_pdfs",
    "evaluate_page_complexity",
    "export_document_assets",
    "export_equation_sources",
    "extract_native_tables",
    "image_markdown",
    "main",
    "parse_pdf",
    "planned_json_path",
    "planned_markdown_path",
    "process_pdf",
    "process_pdf_batch",
    "process_pdf_batch_with_paths",
    "save_json",
    "save_markdown",
]

PARSER_VERSION = "11.0.0-native"

logger = logging.getLogger("maritime_rag.pdf_parser")

_JUNK_TITLE_SUBSTRINGS = ("microsoft word", "word document", "template")


# ---------------------------------------------------------------------------
# Basic file, path planning & metadata utilities
# ---------------------------------------------------------------------------


def collect_pdfs(input_path: str | Path) -> list[Path]:
    path = Path(input_path).expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"输入文件不是 PDF: {path}")
        return [path]
    if not path.exists():
        raise FileNotFoundError(f"输入目录不存在: {path}")
    return sorted(path.rglob("*.pdf"))


def planned_markdown_path(
    pdf_path: str | Path,
    input_path: str | Path,
    output_dir: str | Path,
) -> Path:
    """Compute the deterministic Markdown output path for a PDF."""
    pdf_resolved = Path(pdf_path).expanduser().resolve()
    input_resolved = Path(input_path).expanduser().resolve()
    output_root = Path(output_dir).expanduser().resolve()
    if input_resolved.is_dir():
        relative = pdf_resolved.relative_to(input_resolved)
    else:
        relative = Path(pdf_resolved.name)
    return output_root / relative.parent / relative.stem / f"{relative.stem}.md"


def planned_json_path(
    pdf_path: str | Path,
    input_path: str | Path,
    output_dir: str | Path,
) -> Path:
    """Compute the deterministic colocated JSON sidecar path for a PDF."""
    return planned_markdown_path(pdf_path, input_path, output_dir).with_suffix(".json")


def _is_usable_metadata_title(title: str | None) -> bool:
    if not title:
        return False
    cleaned = re.sub(r"\s+", " ", title).strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if lowered.startswith("untitled") or any(
        tok in lowered for tok in _JUNK_TITLE_SUBSTRINGS
    ):
        return False
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in cleaned)
    return has_cjk or len(cleaned) >= 12


def _extract_metadata(document: pymupdf.Document) -> dict[str, Any]:
    raw = document.metadata or {}
    raw_title = (raw.get("title") or "").strip() or None
    usable_title = raw_title if _is_usable_metadata_title(raw_title) else None
    meta: dict[str, Any] = {
        "title": usable_title,
        "author": raw.get("author") or None,
        "subject": raw.get("subject") or None,
        "keywords": raw.get("keywords") or None,
        "creator": raw.get("creator") or None,
        "producer": raw.get("producer") or None,
        "creation_date": raw.get("creationDate") or None,
        "modification_date": raw.get("modDate") or None,
        "format": raw.get("format") or None,
        "encryption": raw.get("encryption") or None,
    }
    if raw_title and raw_title != usable_title:
        meta["raw_title"] = raw_title
    return meta


def _extract_toc_index(document: pymupdf.Document) -> dict[int, list[tuple[int, str]]]:
    """Index embedded PDF outline bookmarks by 1-based page number."""
    by_page: dict[int, list[tuple[int, str]]] = {}
    try:
        entries = document.get_toc(simple=True) or []
    except (RuntimeError, ValueError):
        return by_page
    for entry in entries:
        if len(entry) < 3:
            continue
        level, title, page_num = int(entry[0]), str(entry[1] or ""), int(entry[2])
        norm = _normalize_title_for_match(title)
        if not norm or len(norm) < 3 or page_num < 1:
            continue
        by_page.setdefault(page_num, []).append((max(1, min(5, level)), norm))
    return by_page


# ---------------------------------------------------------------------------
# Quality evaluation, complexity scoring & routing
# ---------------------------------------------------------------------------


def _printable_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(ch.isprintable() or ch in "\n\t" for ch in text) / len(text)


def _evaluate_quality(
    *,
    text: str,
    block_count: int,
    image_count: int,
    image_area_ratio: float,
    min_text_chars: int,
) -> PageQuality:
    text_length = len(text)
    printable_ratio = _printable_ratio(text)
    replacement_ratio = _replacement_ratio(text)

    if text_length == 0:
        if image_count > 0 and image_area_ratio >= 0.05:
            status, is_scanned = "likely_scanned", True
        else:
            status, is_scanned = "low_text", False
    elif replacement_ratio >= 0.02:
        status, is_scanned = "suspicious", False
    elif text_length < min_text_chars:
        if image_count > 0 and image_area_ratio >= 0.20:
            status, is_scanned = "likely_scanned", True
        else:
            status, is_scanned = "low_text", False
    else:
        status, is_scanned = "ok", False

    return PageQuality(
        status=status,
        text_length=text_length,
        text_block_count=block_count,
        image_count=image_count,
        image_area_ratio=image_area_ratio,
        printable_ratio=round(printable_ratio, 4),
        replacement_char_ratio=round(replacement_ratio, 4),
        is_scanned=is_scanned,
    )


def _equation_count(page: ParsedPage) -> int:
    return sum(1 for block in page.blocks if block.role == "equation")


def evaluate_page_complexity(
    parsed_page: ParsedPage,
    *,
    detected_table_count: int | None = None,
) -> tuple[int, list[str]]:
    """Describe native page layout and table complexity."""
    score = 0
    reasons: list[str] = []

    if parsed_page.layout in {"two_column", "mixed"}:
        score += 1
        reasons.append(parsed_page.layout)

    image_ratio = parsed_page.quality.image_area_ratio
    if image_ratio >= 0.35:
        score += 1
        reasons.append("high_image_ratio")
    if image_ratio >= 0.55:
        score += 1
        reasons.append("image_dominant")

    image_count = parsed_page.quality.image_count
    if image_count >= 3:
        score += 1
        reasons.append(f"images={image_count}")

    region_count = len(parsed_page.regions)
    if region_count >= 4:
        score += 1
        reasons.append(f"regions={region_count}")

    tables = (
        detected_table_count
        if detected_table_count is not None
        else len(parsed_page.native_tables)
    )
    if tables > 0:
        score += 2
        reasons.append(f"tables={tables}")

    equations = _equation_count(parsed_page)
    if equations >= 2:
        score += 2
        reasons.append(f"equations={equations}")
    elif equations == 1:
        score += 1
        reasons.append("equation=1")

    if parsed_page.quality.status == "suspicious":
        score += 1
        reasons.append("suspicious_text_layer")

    return score, reasons


def _has_valid_native_text(page: ParsedPage, *, min_text_chars: int) -> bool:
    text = (page.text or "").strip()
    if len(text) < min_text_chars:
        return False
    return page.quality.status != "suspicious"


def _is_scanned_page(page: ParsedPage, *, min_text_chars: int) -> bool:
    quality = page.quality
    if quality.is_scanned:
        return True
    return (
        quality.text_length < min_text_chars
        and quality.image_count > 0
        and quality.image_area_ratio >= 0.60
    )


def _set_route(
    page: ParsedPage,
    *,
    route: str,
    complexity: int,
    reasons: list[str],
) -> RouteDecision:
    page.route = route
    page.complexity_score = complexity
    page.route_reasons = list(reasons)
    return RouteDecision(
        page_num=page.page_num,
        route=route,
        complexity_score=complexity,
        reasons=list(reasons),
    )


def _decide_page_route(
    config: ParserConfig,
    parsed_page: ParsedPage,
    *,
    detected_table_count: int,
) -> RouteDecision:
    native_tables = parsed_page.native_tables
    complexity, reasons = evaluate_page_complexity(
        parsed_page, detected_table_count=detected_table_count
    )
    if native_tables:
        reasons = reasons + [f"native_tables={len(native_tables)}"]
    failed_table_count = max(0, detected_table_count - len(native_tables))
    if failed_table_count:
        reasons = reasons + [f"table_structure_failed={failed_table_count}"]

    native_ok = _has_valid_native_text(
        parsed_page, min_text_chars=config.min_text_chars
    )
    if native_ok:
        if detected_table_count > 0:
            if failed_table_count:
                log_fn = logger.warning if native_tables else logger.debug
                log_fn(
                    "表格检测到但部分结构化失败，保留 PyMuPDF 原始文本 | "
                    "page=%s | detected=%s | structured=%s",
                    parsed_page.page_num,
                    detected_table_count,
                    len(native_tables),
                )
                return _set_route(
                    parsed_page,
                    route=(
                        "pymupdf_table_fallback"
                        if native_tables
                        else "pymupdf_fallback"
                    ),
                    complexity=complexity,
                    reasons=reasons + ["keep_native_text"],
                )
            return _set_route(
                parsed_page,
                route="pymupdf_table",
                complexity=complexity,
                reasons=reasons + ["native_table_structure_ok"],
            )
        if complexity >= 5:
            reasons = reasons + ["complex_native_kept_pymupdf"]
        return _set_route(
            parsed_page, route="pymupdf", complexity=complexity, reasons=reasons
        )

    scanned = _is_scanned_page(parsed_page, min_text_chars=config.min_text_chars)
    if not scanned:
        route = "pymupdf_table_fallback" if native_tables else "pymupdf"
        return _set_route(
            parsed_page,
            route=route,
            complexity=complexity,
            reasons=reasons + ["low_text_not_scanned"],
        )

    parsed_page.error = "扫描页没有可靠的文本层，已保留原图及可提取的原生文本。"
    logger.warning("扫描页保留原图 | page=%s", parsed_page.page_num)
    return _set_route(
        parsed_page,
        route="pymupdf_fallback" if parsed_page.text.strip() else "scanned",
        complexity=complexity,
        reasons=reasons + ["scanned", "image_text_not_extracted"],
    )


# ---------------------------------------------------------------------------
# Core PDF parsing orchestration
# ---------------------------------------------------------------------------


def parse_pdf(
    pdf_path: str | Path,
    *,
    min_text_chars: int = 40,
    extract_tables: bool = True,
) -> ParsedDocument:
    """Parse a PDF using the unified visual-line, table-aware, guardrail-driven pipeline."""
    started_at = perf_counter()
    path = Path(pdf_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF 不存在: {path}")
    if not path.is_file():
        raise ValueError(f"路径不是文件: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"不是 PDF 文件: {path.name}")

    file_hash = sha256_file(path)
    config = ParserConfig(min_text_chars=min_text_chars)
    logger.info("开始解析: %s", path)

    try:
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                raise RuntimeError("PDF 已加密，暂不处理加密 PDF。")

            metadata = _extract_metadata(pdf)
            toc_by_page = _extract_toc_index(pdf)

            raw_lines_by_page: list[list[_VisualLine]] = []
            page_sizes: list[tuple[float, float]] = []
            image_stats_by_page: list[tuple[int, float]] = []
            tables_by_page: list[tuple[list[NativeTable], int]] = []

            for page in pdf:
                try:
                    lines = _extract_raw_lines(page)
                except Exception:
                    logger.exception("提取文本行失败: page=%s", page.number + 1)
                    lines = []
                if extract_tables:
                    tables, detected_count = extract_native_tables(page)
                    _tag_table_lines(lines, tables)
                else:
                    tables, detected_count = [], 0
                raw_lines_by_page.append(lines)
                page_sizes.append((float(page.rect.width), float(page.rect.height)))
                image_stats_by_page.append(_image_stats(page))
                tables_by_page.append((tables, detected_count))

            page_heights = [h for _, h in page_sizes]
            body_font_size, median_line_gap = _estimate_body_metrics(
                raw_lines_by_page, page_heights
            )
            repeated_chrome = _detect_repeated_chrome(raw_lines_by_page, page_heights)
            profile = _DocProfile(
                body_font_size=body_font_size,
                median_line_gap=median_line_gap,
                repeated_chrome=repeated_chrome,
                toc_by_page=toc_by_page,
            )

            parsed_pages: list[ParsedPage] = []
            for idx, lines in enumerate(raw_lines_by_page):
                page_num = idx + 1
                width, height = page_sizes[idx]
                image_count, image_area_ratio = image_stats_by_page[idx]
                native_tables, detected_table_count = tables_by_page[idx]
                try:
                    _mark_chrome_lines(
                        lines,
                        page_height=height,
                        body_font_size=body_font_size,
                        repeated_chrome=repeated_chrome,
                        metadata_title=metadata.get("title")
                        or metadata.get("raw_title"),
                    )
                    raw_regions = _segment_vertical_regions(
                        lines, body_font_size=body_font_size
                    )
                    ordered_lines: list[_VisualLine] = []
                    layout_regions: list[LayoutRegion] = []
                    layouts_seen: set[str] = set()
                    for r_idx, r_lines in enumerate(raw_regions):
                        gutter, gutter_source = _infer_region_gutter(
                            r_lines,
                            page_width=width,
                            image_area_ratio=image_area_ratio,
                        )
                        region_layout = (
                            "two_column" if gutter is not None else "single_column"
                        )
                        layouts_seen.add(region_layout)
                        ordered_region = _assign_and_order_region_lines(
                            r_lines, gutter=gutter, region_index=r_idx
                        )
                        ordered_lines.extend(ordered_region)
                        layout_regions.append(
                            LayoutRegion(
                                region_index=r_idx,
                                y0=round(min(x.y0 for x in r_lines), 2),
                                y1=round(max(x.y1 for x in r_lines), 2),
                                layout=region_layout,
                                gutter_x0=round(gutter[0], 2) if gutter else None,
                                gutter_x1=round(gutter[1], 2) if gutter else None,
                                gutter_source=gutter_source,
                                block_count=len(r_lines),
                            )
                        )

                    if not layouts_seen or layouts_seen == {"single_column"}:
                        page_layout = "single_column"
                    elif layouts_seen == {"two_column"}:
                        page_layout = "two_column"
                    else:
                        page_layout = "mixed"

                    visual_lines = _merge_same_baseline_lines(
                        ordered_lines, body_font_size=body_font_size
                    )
                    _classify_page_lines(
                        visual_lines,
                        page_num=page_num,
                        page_height=height,
                        profile=profile,
                        metadata_title=metadata.get("title")
                        or metadata.get("raw_title"),
                    )
                    blocks = _reflow_page_blocks(visual_lines, profile=profile)
                    text = normalize_text(
                        "\n\n".join(b.text for b in blocks if b.text.strip())
                    )
                    quality = _evaluate_quality(
                        text=text,
                        block_count=len(blocks),
                        image_count=image_count,
                        image_area_ratio=image_area_ratio,
                        min_text_chars=min_text_chars,
                    )
                    parsed_page = ParsedPage(
                        page_num=page_num,
                        width=round(width, 2),
                        height=round(height, 2),
                        layout=page_layout,
                        text=text,
                        blocks=blocks,
                        regions=layout_regions,
                        quality=quality,
                        native_tables=native_tables,
                    )
                    _decide_page_route(
                        config,
                        parsed_page,
                        detected_table_count=detected_table_count,
                    )
                    parsed_pages.append(parsed_page)
                except Exception as exc:
                    logger.exception("页面后处理失败: page=%s", page_num)
                    parsed_pages.append(
                        ParsedPage(
                            page_num=page_num,
                            width=round(width, 2),
                            height=round(height, 2),
                            layout="unknown",
                            text="",
                            blocks=[],
                            regions=[],
                            quality=PageQuality(
                                status="error",
                                text_length=0,
                                text_block_count=0,
                                image_count=image_count,
                                image_area_ratio=image_area_ratio,
                                printable_ratio=0.0,
                                replacement_char_ratio=0.0,
                                is_scanned=False,
                            ),
                            error=str(exc),
                        )
                    )

            _mark_cross_page_continuations(parsed_pages)

            result = ParsedDocument(
                parser_version=PARSER_VERSION,
                file_name=path.name,
                file_path=str(path),
                file_size_bytes=path.stat().st_size,
                sha256=file_hash,
                page_count=len(pdf),
                metadata=metadata,
                pages=parsed_pages,
                body_font_size=body_font_size,
                repeated_header_footer_patterns=sorted(repeated_chrome),
            )
    except pymupdf.FileDataError as exc:
        raise RuntimeError(f"PDF 文件损坏或格式异常: {path}") from exc

    logger.info(
        "原生解析完成 | file=%s | pages=%s | tables=%s | 扫描候选=%s | elapsed=%.3fs",
        result.file_name,
        result.page_count,
        sum(len(p.native_tables) for p in result.pages),
        result.scanned_page_count,
        perf_counter() - started_at,
    )
    return result


# ---------------------------------------------------------------------------
# Markdown, JSON & Equation Asset Export
# ---------------------------------------------------------------------------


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
            table
            for table in page.native_tables
            if _block_is_inside_table(block, table)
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
                    _block_is_inside_table(block, t) for t in parsed.native_tables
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


def process_pdf(
    pdf_path: str | Path,
    output_markdown: str | Path,
    *,
    config: ParserConfig | None = None,
    save_json_path: str | Path | None = None,
) -> ParsedDocument:
    path = Path(pdf_path).expanduser().resolve()
    started_at = perf_counter()
    config = config or ParserConfig()

    document = parse_pdf(
        path, min_text_chars=config.min_text_chars, extract_tables=True
    )
    export_document_assets(document, output_markdown, scan_dpi=config.asset_dpi)
    export_equation_sources(document, output_markdown, dpi=config.asset_dpi)
    save_markdown(document, output_markdown)

    colocated_json = Path(output_markdown).with_suffix(".json")
    save_json(document, colocated_json)
    if (
        save_json_path is not None
        and Path(save_json_path).resolve() != colocated_json.resolve()
    ):
        save_json(document, save_json_path)

    logger.info(
        "智能 PDF 处理完成 | file=%s | elapsed=%.3fs",
        path.name,
        perf_counter() - started_at,
    )
    return document


def process_pdf_batch_with_paths(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    config: ParserConfig | None = None,
    json_dir: str | Path | None = None,
) -> tuple[list[ParsedDocument], list[Path]]:
    """Process one PDF or a directory of PDFs and return documents + colocated JSON paths."""
    pdfs = collect_pdfs(input_path)
    if not pdfs:
        raise ValueError(f"输入目录没有 PDF 文件：{input_path}")
    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    input_resolved = Path(input_path).expanduser().resolve()
    input_root = input_resolved if input_resolved.is_dir() else input_resolved.parent

    json_root = None
    if json_dir is not None:
        json_root = Path(json_dir).expanduser().resolve()
        json_root.mkdir(parents=True, exist_ok=True)

    config = config or ParserConfig()
    documents: list[ParsedDocument] = []
    json_paths: list[Path] = []
    failures: list[str] = []
    for index, pdf_path in enumerate(pdfs, start=1):
        logger.info("[%s/%s] %s", index, len(pdfs), pdf_path.name)
        relative = (
            pdf_path.relative_to(input_root)
            if input_resolved.is_dir()
            else Path(pdf_path.name)
        )
        md_path = planned_markdown_path(pdf_path, input_resolved, output_root)
        json_path = (
            (json_root / relative).with_suffix(".json")
            if json_root is not None
            else None
        )
        try:
            documents.append(
                process_pdf(
                    pdf_path,
                    md_path,
                    config=config,
                    save_json_path=json_path,
                )
            )
            json_paths.append(md_path.with_suffix(".json").resolve())
        except Exception:
            failures.append(pdf_path.name)
            logger.exception("PDF 处理失败: %s", pdf_path)

    if failures:
        raise RuntimeError(
            f"{len(failures)}/{len(pdfs)} 个 PDF 处理失败："
            + "、".join(failures)
            + "；已成功输出的文件保留，请修复失败文件后重试。"
        )
    return documents, json_paths


def process_pdf_batch(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    config: ParserConfig | None = None,
    json_dir: str | Path | None = None,
) -> list[ParsedDocument]:
    documents, _ = process_pdf_batch_with_paths(
        input_path,
        output_dir,
        config=config,
        json_dir=json_dir,
    )
    return documents


def main() -> None:
    """Run the native PDF -> Markdown + JSON parser pipeline."""
    default_input = PROJECT_ROOT / "data" / "pdfs"
    default_output = PROJECT_ROOT / "data" / "markdown"

    parser = argparse.ArgumentParser(
        description="Maritime-RAG Native PDF Parser: PyMuPDF -> Markdown + assets"
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=str(default_input),
        help="PDF 文件或 PDF 目录；省略时使用 data/pdfs",
    )
    parser.add_argument(
        "--output-dir",
        default=str(default_output),
        help="输出根目录；每篇 PDF 建立独立目录，默认 data/markdown",
    )
    parser.add_argument(
        "--json-dir",
        default=None,
        help="可选：额外保存 JSON 的目录；Markdown 同目录默认已有 JSON",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    started_at = perf_counter()
    documents = process_pdf_batch(
        args.input,
        args.output_dir,
        config=ParserConfig(),
        json_dir=args.json_dir,
    )
    logger.info(
        "全部完成 | documents=%s | elapsed=%.3fs",
        len(documents),
        perf_counter() - started_at,
    )


if __name__ == "__main__":
    main()
