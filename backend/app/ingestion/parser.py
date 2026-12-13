"""Parse a PDF or batch into structured pages, Markdown and JSON."""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from time import perf_counter
from typing import Any

import pymupdf

from ..core.config import PROJECT_ROOT
from ..infra.storage import sha256_file
from .cleaner import normalize_text, normalize_title_for_match
from .models import PageQuality, ParsedDocument, ParsedPage, ParserConfig
from .parsing.exporter import export_equation_sources, save_json, save_markdown
from .parsing.extraction import (
    ExtractedPage,
    detect_repeated_chrome,
    estimate_body_metrics,
    extract_page,
    mark_chrome_lines,
)
from .parsing.headings import classify_page_lines
from .parsing.images import export_document_assets
from .parsing.layout import order_page_lines
from .parsing.lines import DocProfile
from .parsing.patterns import JUNK_METADATA_TITLE_RE
from .parsing.quality import (
    decide_page_route,
    evaluate_page_complexity,
    evaluate_quality,
)
from .parsing.reflow import mark_cross_page_continuations, reflow_page_blocks

__all__ = [
    "PARSER_VERSION",
    "ParsedDocument",
    "ParsedPage",
    "ParserConfig",
    "collect_pdfs",
    "evaluate_page_complexity",
    "main",
    "parse_pdf",
    "process_pdf",
    "process_pdf_batch",
]

PARSER_VERSION = "11.0.0-native"


logger = logging.getLogger("maritime_rag.pdf_parser")


def collect_pdfs(input_path: str | Path) -> list[Path]:
    path = Path(input_path).expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"输入文件不是 PDF: {path}")
        return [path]
    if not path.exists():
        raise FileNotFoundError(f"输入目录不存在: {path}")
    return sorted(path.rglob("*.pdf"))


def _is_usable_metadata_title(title: str | None) -> bool:
    if not title:
        return False
    cleaned = re.sub(r"\s+", " ", title).strip()
    if not cleaned or JUNK_METADATA_TITLE_RE.match(cleaned):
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
        norm = normalize_title_for_match(title)
        if not norm or len(norm) < 3 or page_num < 1:
            continue
        by_page.setdefault(page_num, []).append((max(1, min(5, level)), norm))
    return by_page


def _parse_page(
    page: ExtractedPage,
    profile: DocProfile,
    config: ParserConfig,
    title: str | None,
) -> ParsedPage:
    """Apply document-wide typography and header detection to one page."""
    mark_chrome_lines(
        page.lines,
        page_height=page.height,
        body_font_size=profile.body_font_size,
        repeated_chrome=profile.repeated_chrome,
        metadata_title=title,
    )
    lines, regions, layout = order_page_lines(
        page.lines,
        width=page.width,
        image_area_ratio=page.image_area_ratio,
        body_font_size=profile.body_font_size,
    )
    classify_page_lines(
        lines,
        page_num=page.page_num,
        page_height=page.height,
        profile=profile,
        metadata_title=title,
    )
    blocks = reflow_page_blocks(lines, profile=profile)
    text = normalize_text("\n\n".join(b.text for b in blocks if b.text.strip()))
    parsed = ParsedPage(
        page_num=page.page_num,
        width=round(page.width, 2),
        height=round(page.height, 2),
        layout=layout,
        text=text,
        blocks=blocks,
        regions=regions,
        quality=evaluate_quality(
            text=text,
            block_count=len(blocks),
            image_count=page.image_count,
            image_area_ratio=page.image_area_ratio,
            min_text_chars=config.min_text_chars,
        ),
        native_tables=page.tables,
    )
    decide_page_route(config, parsed, detected_table_count=page.detected_tables)
    return parsed


def _failed_page(page: ExtractedPage, error: Exception) -> ParsedPage:
    return ParsedPage(
        page_num=page.page_num,
        width=round(page.width, 2),
        height=round(page.height, 2),
        layout="unknown",
        text="",
        blocks=[],
        regions=[],
        quality=PageQuality(
            status="error",
            text_length=0,
            text_block_count=0,
            image_count=page.image_count,
            image_area_ratio=page.image_area_ratio,
            printable_ratio=0.0,
            replacement_char_ratio=0.0,
            is_scanned=False,
        ),
        error=str(error),
    )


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

            pages = [extract_page(page, extract_tables=extract_tables) for page in pdf]
            raw_lines_by_page = [page.lines for page in pages]
            page_heights = [page.height for page in pages]
            body_font_size, median_line_gap = estimate_body_metrics(
                raw_lines_by_page, page_heights
            )
            repeated_chrome = detect_repeated_chrome(raw_lines_by_page, page_heights)
            profile = DocProfile(
                body_font_size=body_font_size,
                median_line_gap=median_line_gap,
                repeated_chrome=repeated_chrome,
                toc_by_page=toc_by_page,
            )

            parsed_pages: list[ParsedPage] = []
            title = metadata.get("title") or metadata.get("raw_title")
            for page in pages:
                try:
                    parsed = _parse_page(page, profile, config, title)
                except Exception as exc:
                    logger.exception("页面后处理失败: page=%s", page.page_num)
                    parsed = _failed_page(page, exc)
                parsed_pages.append(parsed)

            mark_cross_page_continuations(parsed_pages)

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


def process_pdf_batch(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    config: ParserConfig | None = None,
    json_dir: str | Path | None = None,
) -> list[ParsedDocument]:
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
    failures: list[str] = []
    for index, pdf_path in enumerate(pdfs, start=1):
        logger.info("[%s/%s] %s", index, len(pdfs), pdf_path.name)
        relative = (
            pdf_path.relative_to(input_root)
            if input_resolved.is_dir()
            else Path(pdf_path.name)
        )
        md_path = output_root / relative.parent / relative.stem / f"{relative.stem}.md"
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
        except Exception:
            failures.append(pdf_path.name)
            logger.exception("PDF 处理失败: %s", pdf_path)

    if failures:
        raise RuntimeError(
            f"{len(failures)}/{len(pdfs)} 个 PDF 处理失败："
            + "、".join(failures)
            + "；已成功输出的文件保留，请修复失败文件后重试。"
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
