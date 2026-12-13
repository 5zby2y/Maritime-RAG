"""Score page quality and choose the extraction route."""

from __future__ import annotations

import logging

from ..cleaner import replacement_ratio
from ..models import PageQuality, ParsedPage, ParserConfig, RouteDecision

logger = logging.getLogger(__name__)


def _printable_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(ch.isprintable() or ch in "\n\t" for ch in text) / len(text)


def evaluate_quality(
    *,
    text: str,
    block_count: int,
    image_count: int,
    image_area_ratio: float,
    min_text_chars: int,
) -> PageQuality:
    text_length = len(text)
    printable_ratio = _printable_ratio(text)
    ratio = replacement_ratio(text)

    if text_length == 0:
        if image_count > 0 and image_area_ratio >= 0.05:
            status, is_scanned = "likely_scanned", True
        else:
            status, is_scanned = "low_text", False
    elif ratio >= 0.02:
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
        replacement_char_ratio=round(ratio, 4),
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


def decide_page_route(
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
                    route="pymupdf_table_fallback"
                    if native_tables
                    else "pymupdf_fallback",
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
