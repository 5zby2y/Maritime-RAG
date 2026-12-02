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
import statistics
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import pairwise
from pathlib import Path
from time import perf_counter
from typing import Any

import pymupdf

from ..core.config import PROJECT_ROOT
from ..infra.storage import sha256_file
from .assets import (
    ImageAsset,
    NativeTable,
    asset_insertions,
    export_document_assets,
    extract_native_tables,
    image_markdown,
)
from .cleaner import (
    _alphabetic_ratio,
    _compact_letters,
    _looks_like_caption,
    _looks_like_page_number,
    _math_score,
    _normalize_repeated_pattern,
    _normalize_title_for_match,
    _replacement_ratio,
    _safe_ratio,
    normalize_text,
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

PARSER_VERSION = "11.0.0-native"

logger = logging.getLogger("maritime_rag.pdf_parser")

# ---------------------------------------------------------------------------
# Universal pattern tables (domain-agnostic structure + ironclad guardrails)
# ---------------------------------------------------------------------------

_CN_ORD = r"[\d零〇一二三四五六七八九十百千万两壹贰叁肆伍陆柒捌玖拾佰仟]+"

_TOC_LEADER_RE = re.compile(
    r"(?:\.{4,}|…{2,}|·{4,}|(?:\.\s){4,})\s*(?:\d{1,4}|[ivxlcdm]{1,8})\s*$",
    re.IGNORECASE,
)

_BROWSER_STAMP_RE = re.compile(
    r"^(?:\d{1,4}[/-]\d{1,2}[/-]\d{1,4}[,\s]+\d{1,2}:\d{2}(?:\s*[AP]M)?|"
    r"\(?https?://\S+\)?|"
    r"[A-Za-z]:\\[^\s]+|"
    r"\d{1,4}\s*/\s*\d{1,4})$",
    re.IGNORECASE,
)

_EXTRA_PAGE_NUM_RE = re.compile(
    r"^(?:annex,\s*page\s+\d{1,4}|page\s+\d{1,4}(?:\s+of\s+\d{1,4})?|"
    r"-\s*\d{1,4}\s*-|—\s*\d{1,4}\s*—|\d{1,4}\s*/\s*\d{1,4}|"
    r"第\s*\d{1,4}\s*页|[ivxlcdm]{1,6}|\d{1,4})$",
    re.IGNORECASE,
)

_JUNK_METADATA_TITLE_RE = re.compile(
    r"^(?:untitled|document\d*|microsoft\s+word\b|word\s+document|"
    r".*\btemplate\b.*|rest\s+\d+\.\.\d+|"
    r"[A-Z]?\s*\d[\d\s._/-]{0,12})$",
    re.IGNORECASE,
)

_MATH_FRAGMENT_ALLOWED_RE = re.compile(
    r"""^[\s
    A-Za-z0-9
    α-ωΑ-Ωˆ′″
    \(\)\[\]\{\}
    ,.;:_'
    =+\-−×÷±<>
    ∑∏√∞∈∉≤≥≈≠
    →←↔∂∫∆∇
    |/^*
    ]+$""",
    re.VERBOSE,
)

# Negative guardrails for heading rejection
_SENTENCE_END_CHARS = ("。", "；", ";", "，", ",", "：", ":", "!", "！", "?", "？")

_MID_SENTENCE_PUNCT_RE = re.compile(r"[。；;]")

_PROSE_CLAUSE_RE = re.compile(
    r"(?:是指|应当|必须|不得|禁止|适用于|符合下列|遵守下列|依照本|根据本|"
    r"按照本|由国务院|之日起施行|发布\s*自|修订\s*自|"
    r"\b(?:shall|must|means|applies\s+to|in\s+accordance\s+with|pursuant\s+to|"
    r"referred\s+to\s+in|is\s+intended\s+to|provides\s+that)\b)",
    re.IGNORECASE,
)

_ENACTMENT_NOTE_RE = re.compile(
    r"^[（(]\s*(?:\d{4}\s*年|经\s*[A-Z]|adopted\s+on|entered\s+into\s+force|amended\s+by)",
    re.IGNORECASE,
)

_MEASURE_START_RE = re.compile(
    r"^\d+(?:\.\d+)?\s*(?:米|毫米|厘米|海里|公里|km|mm|cm|m|nm|kt|kts|度|%|％|吨|元|秒|分钟|小时|kHz|Hz|kW|GT)\b",
    re.IGNORECASE,
)

_BAD_LEGAL_REF_PREFIX_RE = re.compile(
    r"^(?:根据|按照|依照|违反|本法|本规定|本规则|本公约|前款|上述)\s*第"
)

_BAD_LEGAL_TAIL_RE = re.compile(
    r"^(?:的|中|所|规定|要求|按照|根据|适用于|之|应当|必须|不得|禁止)"
)

# Universal structural heading patterns (checked AFTER negative guardrails)
_CN_SECTION_RE = re.compile(
    rf"^\s*第\s*({_CN_ORD}|[IVXLCDM]+|[A-Z])\s*(编|章|节|条|部分)(?:\s*[：:、.．\-—]?\s*(.*))?$",
    re.IGNORECASE,
)
_CN_PART_RE = re.compile(
    r"^\s*(?:第\s*)?([A-Z]|[IVXLCDM]+)\s*部分\s*[-—－:：]?\s*(.*)$", re.IGNORECASE
)
_CN_APPENDIX_RE = re.compile(
    rf"^\s*附\s*录\s*({_CN_ORD}|[IVXLCDM]+|[A-Z])(?:\s*[-—－:：]?\s*(.*))?$",
    re.IGNORECASE,
)
_BARE_STRUCTURAL_LABEL_RE = re.compile(
    rf"^(?:附\s*录\s*(?:{_CN_ORD}|[IVXLCDM]+|[A-Z])|"
    r"(?:PART|TITLE|BOOK|CHAPTER|SECTION|ANNEX|APPENDIX|REGULATION|ARTICLE|RULE|STANDARD|GUIDELINE)\s+"
    r"(?:[A-Z]?\d+(?:\.\d+)*[A-Za-z]?|[IVXLCDM]+|[A-Z]))\s*[:：\-—–.]?$",
    re.IGNORECASE,
)
_CN_OUTLINE_L1_RE = re.compile(r"^\s*([一二三四五六七八九十百]+)[、.．]\s*(\S.*)$")
_CN_OUTLINE_L2_RE = re.compile(r"^\s*（([一二三四五六七八九十]+)）\s*(\S.*)$")

_EN_MAJOR_HEADING_RE = re.compile(
    r"^\s*(PART|TITLE|BOOK|CHAPTER|ANNEX|APPENDIX)\s+"
    r"([A-Z0-9]+(?:\.[0-9]+)*|[IVXLCDM]+)(?:\s*[-—–.:]\s*|\s+|$)(.*)$",
    re.IGNORECASE,
)
_EN_SUB_HEADING_RE = re.compile(
    r"^\s*(SECTION|SUBSECTION|ARTICLE|REGULATION|STANDARD|GUIDELINE|RULE)\s+"
    r"([A-Z]?\d+(?:\.\d+)*[A-Za-z]?|[IVXLCDM]+)(?:\s*[-—–.:]\s*|\s+|$)(.*)$",
    re.IGNORECASE,
)
_DECIMAL_HEADING_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)+)\.?\s+([^\W\d_].*)$"
)
_SINGLE_NUM_HEADING_RE = re.compile(
    r"^\s*([1-9]\d?)(?:[.．、]\s*|\s+)([^\W\d_].*)$"
)
_PURE_ENUM_CHROME_RE = re.compile(
    r"^(?:[（(]\s*<num>\s*[）)]|\.?<num>(?:\.<num>)+|\.<num>)$"
)

_SPECIAL_HEADINGS = {
    "abstract",
    "articleinfo",
    "keywords",
    "preamble",
    "foreword",
    "preface",
    "purpose",
    "scope",
    "general",
    "definitions",
    "introduction",
    "background",
    "summary",
    "executivesummary",
    "contents",
    "tableofcontents",
    "methods",
    "method",
    "methodology",
    "materialsandmethods",
    "results",
    "discussion",
    "conclusions",
    "conclusion",
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
    "funding",
    "dataavailability",
    "datavailability",
    "annex",
    "appendix",
    "前言",
    "引言",
    "目录",
    "总则",
    "附则",
    "附件",
    "附录",
    "参考文献",
}

# Paragraph / list item start markers (for reflow boundaries)
_LIST_ITEM_START_RE = re.compile(
    r"^(?:"
    rf"第\s*{_CN_ORD}\s*条(?:\s|$)|"
    r"[（(][a-zA-ZivxIVX一二三四五六七八九十\d]+[）)]|"
    r"[一二三四五六七八九十]+[、.．]\s*\S|"
    r"\d{1,3}(?:\.\d{1,3})*[.．、]\s*[^\d\s]|"
    r"\.\d{1,2}\s+\S|"
    r"[•●▪▫◦◆◇■□\-–—]\s+\S|"
    r"(?:Article|Regulation|Rule|Standard|Guideline)\s+[A-Z]?\d+\b"
    r")",
    re.IGNORECASE,
)

_STANDALONE_ENUM_RE = re.compile(
    r"^(?:[（(][a-zA-ZivxIVX一二三四五六七八九十\d]+[）)]|\d{1,2}[.．、]|\.\d{1,2})$"
)


# ---------------------------------------------------------------------------
# Internal lightweight line record
# ---------------------------------------------------------------------------


@dataclass
class _VisualLine:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    char_count: int
    max_font_size: float
    median_font_size: float
    bold_ratio: float
    raw_block_index: int = 0
    role: str = "body"
    column: str = "full"
    region_index: int = -1
    section_level: int | None = None
    in_table: bool = False
    is_toc_entry: bool = False
    source_lines: list[dict[str, Any]] = field(default_factory=list)

    @property
    def width(self) -> float:
        return max(self.x1 - self.x0, 0.0)

    @property
    def height(self) -> float:
        return max(self.y1 - self.y0, 0.0)

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2.0


@dataclass
class _DocProfile:
    body_font_size: float
    median_line_gap: float
    repeated_chrome: set[str]
    toc_by_page: dict[int, list[tuple[int, str]]]


# ---------------------------------------------------------------------------
# Basic file & metadata utilities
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


def _is_usable_metadata_title(title: str | None) -> bool:
    if not title:
        return False
    cleaned = re.sub(r"\s+", " ", title).strip()
    if not cleaned or _JUNK_METADATA_TITLE_RE.match(cleaned):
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
# Stage 1: Raw line extraction & document typography profiling
# ---------------------------------------------------------------------------


def _extract_raw_lines(page: pymupdf.Page) -> list[_VisualLine]:
    raw = page.get_text(
        "dict",
        flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES,
        sort=False,
    )
    lines: list[_VisualLine] = []
    for block_idx, raw_block in enumerate(raw.get("blocks", [])):
        if raw_block.get("type") != 0:
            continue
        for raw_line in raw_block.get("lines", []):
            spans = raw_line.get("spans", [])
            if not spans:
                continue
            span_texts: list[str] = []
            font_sizes: list[float] = []
            bold_chars = 0
            total_chars = 0
            for span in spans:
                text = span.get("text", "")
                if not text:
                    continue
                span_texts.append(text)
                stripped_len = len(text.strip())
                if stripped_len == 0:
                    continue
                total_chars += stripped_len
                size = float(span.get("size", 0.0) or 0.0)
                if size > 0:
                    font_sizes.extend([size] * min(stripped_len, 40))
                font_name = str(span.get("font", "")).lower()
                flags = int(span.get("flags", 0) or 0)
                if (
                    "bold" in font_name
                    or "black" in font_name
                    or "heavy" in font_name
                    or "demi" in font_name
                    or bool(flags & 16)
                ):
                    bold_chars += stripped_len
            line_text = normalize_text("".join(span_texts)).replace("\n", " ").strip()
            if not line_text:
                continue
            bbox = raw_line.get("bbox") or raw_block.get("bbox")
            if not bbox:
                continue
            x0, y0, x1, y1 = (round(float(v), 2) for v in bbox)
            lines.append(
                _VisualLine(
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    text=line_text,
                    char_count=len(line_text),
                    max_font_size=round(max(font_sizes) if font_sizes else 0.0, 2),
                    median_font_size=round(
                        statistics.median(font_sizes) if font_sizes else 0.0, 2
                    ),
                    bold_ratio=round(_safe_ratio(bold_chars, total_chars), 3),
                    raw_block_index=block_idx,
                    source_lines=[{"text": line_text, "bbox": [x0, y0, x1, y1]}],
                )
            )
    return lines


def _image_stats(page: pymupdf.Page) -> tuple[int, float]:
    page_area = max(float(page.rect.width * page.rect.height), 1.0)
    try:
        infos = page.get_image_info(hashes=False, xrefs=False)
    except (RuntimeError, ValueError):
        logger.exception("获取图片信息失败: page=%s", page.number + 1)
        return 0, 0.0
    total_area = 0.0
    for info in infos:
        bbox = info.get("bbox")
        if not bbox:
            continue
        rect = pymupdf.Rect(bbox)
        if rect.width > 0 and rect.height > 0:
            total_area += float(rect.width * rect.height)
    return len(infos), round(min(total_area / page_area, 1.0), 4)


def _estimate_body_metrics(
    pages_lines: list[list[_VisualLine]],
    page_heights: list[float],
) -> tuple[float, float]:
    """Estimate document-wide body font size and typical intra-paragraph line gap."""
    interior_counter: Counter[float] = Counter()
    fallback_counter: Counter[float] = Counter()
    gaps: list[float] = []

    for lines, page_h in zip(pages_lines, page_heights):
        if not lines:
            continue
        for ln in lines:
            if ln.median_font_size <= 0:
                continue
            bucket = round(ln.median_font_size * 2.0) / 2.0
            weight = min(max(ln.char_count, 1), 120)
            fallback_counter[bucket] += weight
            if (
                page_h * 0.12 <= ln.center_y <= page_h * 0.88
                and ln.char_count >= 12
                and not ln.in_table
            ):
                interior_counter[bucket] += weight

        body_sorted = sorted(
            (ln for ln in lines if page_h * 0.12 <= ln.center_y <= page_h * 0.88 and not ln.in_table),
            key=lambda item: (item.y0, item.x0),
        )
        for prev, cur in pairwise(body_sorted):
            if abs(prev.x0 - cur.x0) <= 35.0 and prev.y1 <= cur.y0:
                gap = cur.y0 - prev.y1
                if 0.5 <= gap <= max(prev.height * 1.4, 24.0):
                    gaps.append(gap)

    chosen = interior_counter or fallback_counter
    body_font = float(chosen.most_common(1)[0][0]) if chosen else 0.0
    median_gap = (
        round(statistics.median(gaps), 2)
        if gaps
        else round(max(body_font * 0.35, 3.0), 2)
    )
    return round(body_font, 2), median_gap


# ---------------------------------------------------------------------------
# Stage 2: Universal running header / footer / print-chrome detection
# ---------------------------------------------------------------------------


def _normalize_chrome_pattern(text: str) -> str:
    norm = _normalize_repeated_pattern(text)
    # Collapse standalone Roman page numbers (avoid parenthesized list labels like "(i)").
    norm = re.sub(r"(?<![(\[（])\b[ivxlcdm]{1,6}\b(?![)\]）])", "<num>", norm)
    norm = re.sub(r"\d{1,4}[/-]\d{1,2}[/-]\d{1,4}", "<date>", norm)
    norm = re.sub(r"\d{1,2}:\d{2}\s*(?:am|pm)?", "<time>", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _has_same_baseline_body(ln: _VisualLine, lines: list[_VisualLine]) -> bool:
    """True when another substantial text line sits on the exact same baseline."""
    return any(
        other is not ln
        and other.char_count >= 10
        and _vertical_overlap_ratio_coords(ln.y0, ln.y1, other.y0, other.y1) >= 0.55
        for other in lines
    )


def _detect_repeated_chrome(
    pages_lines: list[list[_VisualLine]],
    page_heights: list[float],
) -> set[str]:
    page_count = len(pages_lines)
    if page_count < 2:
        return set()

    counter: Counter[str] = Counter()
    max_len_by_pattern: dict[str, int] = {}
    has_prose_stop: set[str] = set()

    for lines, page_h in zip(pages_lines, page_heights):
        seen: set[str] = set()
        for ln in lines:
            in_top = ln.center_y <= page_h * 0.13
            in_bot = ln.center_y >= page_h * 0.84
            if not (in_top or in_bot):
                continue
            # Never treat hanging-indent labels beside body lines as running chrome.
            if ln.char_count <= 14 and _has_same_baseline_body(ln, lines):
                continue
            pat = _normalize_chrome_pattern(ln.text)
            if len(pat) < 2 or _PURE_ENUM_CHROME_RE.fullmatch(pat):
                continue
            seen.add(pat)
            max_len_by_pattern[pat] = max(max_len_by_pattern.get(pat, 0), ln.char_count)
            if "。" in ln.text and ln.char_count >= 50:
                has_prose_stop.add(pat)
        for pat in seen:
            counter[pat] += 1

    if page_count <= 3:
        threshold = page_count
    elif page_count <= 8:
        threshold = max(2, int(page_count * 0.45))
    else:
        threshold = max(3, int(page_count * 0.25))

    result: set[str] = set()
    for pat, count in counter.items():
        if count < threshold:
            continue
        if pat in has_prose_stop and count < max(3, int(page_count * 0.70)):
            continue
        if max_len_by_pattern.get(pat, 0) > 160 and count < max(3, int(page_count * 0.70)):
            continue
        result.add(pat)
    return result


def _mark_chrome_lines(
    lines: list[_VisualLine],
    *,
    page_height: float,
    body_font_size: float,
    repeated_chrome: set[str],
    metadata_title: str | None,
) -> None:
    norm_meta = _normalize_title_for_match(metadata_title) if metadata_title else ""
    for ln in lines:
        if ln.in_table:
            continue
        cy = ln.center_y
        in_top = cy <= page_height * 0.13
        in_bot = cy >= page_height * 0.84
        if not (in_top or in_bot):
            continue

        txt = ln.text.strip()
        if ln.char_count <= 14 and _has_same_baseline_body(ln, lines):
            continue

        pat = _normalize_chrome_pattern(txt)
        if pat in repeated_chrome:
            ln.role = "header" if in_top else "footer"
            continue

        if (cy <= page_height * 0.11 or cy >= page_height * 0.84) and (
            _looks_like_page_number(txt) or _EXTRA_PAGE_NUM_RE.fullmatch(txt)
        ):
            ln.role = "header" if in_top else "footer"
            continue

        if (cy <= page_height * 0.11 or cy >= page_height * 0.90) and _BROWSER_STAMP_RE.fullmatch(txt):
            ln.role = "header" if in_top else "footer"
            continue

        if (
            cy <= page_height * 0.045
            and norm_meta
            and ln.median_font_size <= max(body_font_size, 11.0)
            and _normalize_title_for_match(txt) == norm_meta
        ):
            ln.role = "header"
            continue


# ---------------------------------------------------------------------------
# Stage 3: Table-aware region & column layout analysis
# ---------------------------------------------------------------------------


def _rect_inside_table(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    table: NativeTable,
) -> bool:
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    tx0, ty0, tx1, ty1 = table.bbox
    if tx0 <= cx <= tx1 and ty0 <= cy <= ty1:
        return True
    inter_w = max(0.0, min(x1, tx1) - max(x0, tx0))
    inter_h = max(0.0, min(y1, ty1) - max(y0, ty0))
    if inter_w <= 0.0 or inter_h <= 0.0:
        return False
    area = max((x1 - x0) * (y1 - y0), 1.0)
    return (inter_w * inter_h) / area >= 0.40


def _block_is_inside_table(block: TextBlock, table: NativeTable) -> bool:
    if block.role == "caption":
        return False
    return _rect_inside_table(block.x0, block.y0, block.x1, block.y1, table)


def _tag_table_lines(lines: list[_VisualLine], tables: list[NativeTable]) -> None:
    if not tables:
        return
    for ln in lines:
        if _looks_like_caption(ln.text):
            continue
        if any(_rect_inside_table(ln.x0, ln.y0, ln.x1, ln.y1, t) for t in tables):
            ln.in_table = True


def _vertical_overlap_ratio_coords(ay0: float, ay1: float, by0: float, by1: float) -> float:
    overlap = max(0.0, min(ay1, by1) - max(ay0, by0))
    min_h = max(min(ay1 - ay0, by1 - by0), 1.0)
    return overlap / min_h


def _segment_vertical_regions(
    lines: list[_VisualLine],
    *,
    body_font_size: float,
) -> list[list[_VisualLine]]:
    useful = sorted(
        [ln for ln in lines if ln.role not in {"header", "footer"}],
        key=lambda ln: (ln.y0, ln.x0),
    )
    if not useful:
        return []
    gap_threshold = max(14.0, body_font_size * 1.85)
    regions: list[list[_VisualLine]] = []
    current = [useful[0]]
    current_bottom = useful[0].y1
    for ln in useful[1:]:
        if ln.y0 - current_bottom > gap_threshold:
            regions.append(current)
            current = [ln]
            current_bottom = ln.y1
        else:
            current.append(ln)
            current_bottom = max(current_bottom, ln.y1)
    regions.append(current)
    return regions


def _infer_region_gutter(
    region_lines: list[_VisualLine],
    *,
    page_width: float,
    image_area_ratio: float,
) -> tuple[tuple[float, float] | None, str | None]:
    """Detect genuine two-column prose gutters without tripping on hanging indents or tables."""
    # Exclude table interiors and TOC dot-leader lines from column detection.
    candidates = [
        ln
        for ln in region_lines
        if not ln.in_table
        and not _TOC_LEADER_RE.search(ln.text)
        and ln.width < page_width * 0.62
        and ln.char_count >= 6
    ]
    if len(candidates) < 4:
        return None, None

    # A true two-column gutter sits in the middle 28%..72% band and both columns
    # must have substantial prose width (never a narrow hanging-indent label like "(a)" or "第七条").
    central_min = page_width * 0.28
    central_max = page_width * 0.72
    min_col_width = page_width * 0.20

    edges = sorted(
        {
            central_min,
            central_max,
            *(max(central_min, min(central_max, ln.x0)) for ln in candidates),
            *(max(central_min, min(central_max, ln.x1)) for ln in candidates),
        }
    )

    best_gap: tuple[float, float] | None = None
    best_score = -1.0
    for left_edge, right_edge in pairwise(edges):
        if right_edge <= left_edge:
            continue
        gap_width = right_edge - left_edge
        if gap_width < max(10.0, page_width * 0.015):
            continue
        midpoint = (left_edge + right_edge) / 2.0
        if any(ln.x0 < midpoint < ln.x1 for ln in candidates):
            continue

        left_side = [ln for ln in candidates if ln.x1 <= right_edge]
        right_side = [ln for ln in candidates if ln.x0 >= left_edge]
        if len(left_side) < 3 or len(right_side) < 3:
            continue

        left_span = max(ln.x1 for ln in left_side) - min(ln.x0 for ln in left_side)
        right_span = max(ln.x1 for ln in right_side) - min(ln.x0 for ln in right_side)
        if left_span < min_col_width or right_span < min_col_width:
            continue

        left_chars = sum(ln.char_count for ln in left_side)
        right_chars = sum(ln.char_count for ln in right_side)
        min_chars = 100 if image_area_ratio >= 0.35 else 55
        if left_chars < min_chars or right_chars < min_chars:
            continue

        # Require genuine vertical overlap between left and right columns.
        left_y0, left_y1 = min(ln.y0 for ln in left_side), max(ln.y1 for ln in left_side)
        right_y0, right_y1 = min(ln.y0 for ln in right_side), max(ln.y1 for ln in right_side)
        v_overlap = _vertical_overlap_ratio_coords(left_y0, left_y1, right_y0, right_y1)
        if v_overlap < (0.55 if image_area_ratio >= 0.35 else 0.35):
            continue

        width_balance = min(left_span, right_span) / max(left_span, right_span, 1.0)
        if image_area_ratio >= 0.35 and width_balance < 0.65:
            continue
        char_balance = min(left_chars, right_chars) / max(left_chars, right_chars, 1)
        score = gap_width + 18.0 * v_overlap + 10.0 * width_balance + 6.0 * char_balance
        if score > best_score:
            best_score = score
            best_gap = (left_edge, right_edge)

    if best_gap is None:
        return None, None
    source = "dense_guarded" if image_area_ratio >= 0.35 else "dense"
    return best_gap, source


def _assign_and_order_region_lines(
    region_lines: list[_VisualLine],
    *,
    gutter: tuple[float, float] | None,
    region_index: int,
) -> list[_VisualLine]:
    for ln in region_lines:
        ln.region_index = region_index
        if gutter is None or ln.in_table:
            ln.column = "full"
            continue
        gx0, gx1 = gutter
        if ln.x0 < gx0 and ln.x1 > gx1:
            ln.column = "full"
        elif ln.x1 <= gx1:
            ln.column = "left"
        elif ln.x0 >= gx0:
            ln.column = "right"
        else:
            ln.column = "left" if ln.center_x < (gx0 + gx1) / 2.0 else "right"

    if gutter is None:
        return sorted(region_lines, key=lambda ln: (ln.y0, ln.x0))

    full_lines = sorted(
        (ln for ln in region_lines if ln.column == "full"),
        key=lambda ln: (ln.y0, ln.x0),
    )
    col_lines = [ln for ln in region_lines if ln.column in {"left", "right"}]

    def order_band(band: Iterable[_VisualLine]) -> list[_VisualLine]:
        items = list(band)
        left = sorted((x for x in items if x.column == "left"), key=lambda x: (x.y0, x.x0))
        right = sorted((x for x in items if x.column == "right"), key=lambda x: (x.y0, x.x0))
        return left + right

    if not full_lines:
        return order_band(col_lines)

    ordered: list[_VisualLine] = []
    consumed: set[int] = set()
    band_top = float("-inf")
    for anchor in full_lines:
        band = [
            ln
            for ln in col_lines
            if id(ln) not in consumed and band_top <= ln.center_y < anchor.center_y
        ]
        for ln in band:
            consumed.add(id(ln))
        ordered.extend(order_band(band))
        ordered.append(anchor)
        band_top = anchor.center_y

    tail = [ln for ln in col_lines if id(ln) not in consumed]
    ordered.extend(order_band(tail))
    return ordered


# ---------------------------------------------------------------------------
# Stage 4: Visual-line merging (hanging indents & same-baseline fragments)
# ---------------------------------------------------------------------------


def _is_han(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _join_inline_fragments(fragments: list[tuple[str, float, float]], body_font: float) -> str:
    """Join horizontally co-linear fragments on the same visual baseline."""
    out = ""
    prev_x1 = 0.0
    for text, x0, x1 in fragments:
        part = text.strip()
        if not part:
            continue
        if not out:
            out = part
            prev_x1 = x1
            continue
        gap = x0 - prev_x1
        prev_ch = out[-1]
        cur_ch = part[0]
        # Tabbed / hanging-indent gap or Latin boundary gets a single space.
        wide_gap = gap >= max(body_font * 0.45, 4.0)
        if wide_gap:
            out += " " + part
        elif (
            (_is_han(prev_ch) or prev_ch in "，。、；：）】」％")
            and (_is_han(cur_ch) or cur_ch in "（(「【")
        ) or prev_ch in "（(" or cur_ch in ",.;:)]" or (
            prev_ch.isdigit() and cur_ch in "%％"
        ):
            out += part
        else:
            out += " " + part
        prev_x1 = x1
    return out


def _merge_same_baseline_lines(
    ordered_lines: list[_VisualLine],
    *,
    body_font_size: float,
) -> list[_VisualLine]:
    """Merge fragments sitting on the exact same visual line inside one column."""
    if not ordered_lines:
        return []
    merged: list[_VisualLine] = []
    idx = 0
    while idx < len(ordered_lines):
        head = ordered_lines[idx]
        if head.in_table or head.role in {"header", "footer"}:
            merged.append(head)
            idx += 1
            continue

        group = [head]
        nxt = idx + 1
        while nxt < len(ordered_lines):
            cand = ordered_lines[nxt]
            if (
                cand.in_table
                or cand.role in {"header", "footer"}
                or cand.region_index != head.region_index
                or cand.column != head.column
            ):
                break
            v_ov = _vertical_overlap_ratio_coords(head.y0, head.y1, cand.y0, cand.y1)
            if v_ov < 0.55:
                break
            # Only merge left-to-right or slightly overlapping fragments on the same baseline.
            group.append(cand)
            nxt += 1

        if len(group) == 1:
            merged.append(head)
            idx = nxt
            continue

        group.sort(key=lambda item: item.x0)
        combined_text = _join_inline_fragments(
            [(item.text, item.x0, item.x1) for item in group],
            body_font=max(body_font_size, head.median_font_size, 9.0),
        )
        total_chars = sum(max(item.char_count, 1) for item in group)
        weighted_bold = sum(item.bold_ratio * max(item.char_count, 1) for item in group) / max(
            total_chars, 1
        )
        med_fonts = [item.median_font_size for item in group if item.median_font_size > 0]
        merged.append(
            _VisualLine(
                x0=min(item.x0 for item in group),
                y0=min(item.y0 for item in group),
                x1=max(item.x1 for item in group),
                y1=max(item.y1 for item in group),
                text=combined_text,
                char_count=len(combined_text),
                max_font_size=max(item.max_font_size for item in group),
                median_font_size=round(statistics.median(med_fonts), 2) if med_fonts else 0.0,
                bold_ratio=round(weighted_bold, 3),
                raw_block_index=min(item.raw_block_index for item in group),
                column=head.column,
                region_index=head.region_index,
                source_lines=[
                    {
                        "text": combined_text,
                        "bbox": [
                            min(item.x0 for item in group),
                            min(item.y0 for item in group),
                            max(item.x1 for item in group),
                            max(item.y1 for item in group),
                        ],
                    }
                ],
            )
        )
        idx = nxt
    return merged


# ---------------------------------------------------------------------------
# Stage 5: Unified semantic role & heading classification
# ---------------------------------------------------------------------------


def _cjk_ratio(text: str) -> float:
    visible = [ch for ch in text if not ch.isspace()]
    if not visible:
        return 0.0
    return sum(_is_han(ch) for ch in visible) / len(visible)


def _is_metadata_title_match(text: str, metadata_title: str | None) -> bool:
    if not metadata_title:
        return False
    a = _normalize_title_for_match(text)
    b = _normalize_title_for_match(metadata_title)
    if not a or not b:
        return False
    if len(a) < 16 and not (len(a) >= 4 and any(_is_han(c) for c in a)):
        return False
    if (a in b and len(a) >= len(b) * 0.55) or (b in a and len(b) >= len(a) * 0.55):
        return True
    return SequenceMatcher(None, a, b).ratio() >= 0.72


def _match_pdf_toc(
    text: str,
    *,
    page_num: int,
    toc_by_page: dict[int, list[tuple[int, str]]],
) -> int | None:
    if not toc_by_page:
        return None
    norm = _normalize_title_for_match(text)
    if len(norm) < 3:
        return None
    for p in (page_num, page_num - 1, page_num + 1):
        for level, toc_norm in toc_by_page.get(p, ()):
            if norm == toc_norm:
                return level
            if (
                len(norm) >= 8
                and len(toc_norm) >= 8
                and (
                    (norm in toc_norm and len(norm) >= len(toc_norm) * 0.75)
                    or (toc_norm in norm and len(toc_norm) >= len(norm) * 0.75)
                )
            ):
                return level
    return None


def _violates_heading_guardrail(text: str, *, allow_trailing_comma: bool = False) -> bool:
    """Ironclad negative guardrail: reject any prose/clause line from becoming a heading."""
    s = text.strip()
    if not s or len(s) < 2:
        return True
    if _TOC_LEADER_RE.search(s):
        return True
    cjk_dominant = _cjk_ratio(s) >= 0.30
    if len(s) > (80 if cjk_dominant else 145):
        return True
    # Allow bare structural labels like "附录一：" to pass before colon stripping.
    if s.endswith(("：", ":")) and _BARE_STRUCTURAL_LABEL_RE.fullmatch(s):
        return False
    end_chars = (
        tuple(ch for ch in _SENTENCE_END_CHARS if ch not in {",", "，"})
        if allow_trailing_comma
        else _SENTENCE_END_CHARS
    )
    if s.endswith(end_chars):
        return True
    if _MID_SENTENCE_PUNCT_RE.search(s):
        return True
    if _ENACTMENT_NOTE_RE.match(s) or _MEASURE_START_RE.match(s):
        return True
    if _BAD_LEGAL_REF_PREFIX_RE.match(s):
        return True
    if _PROSE_CLAUSE_RE.search(s):
        return True
    if ("，" in s or "," in s) and len(s) >= (26 if cjk_dominant else 55):
        return True
    if ("“" in s or "”" in s) and len(s) >= 24:
        return True
    return bool(_STANDALONE_ENUM_RE.fullmatch(s))


def _looks_like_math_line(ln: _VisualLine) -> bool:
    if ln.in_table or ln.role in {"header", "footer", "title", "masthead", "caption", "heading"}:
        return False
    text = ln.text.strip()
    if not text or len(text) > 140:
        return False
    if _STANDALONE_ENUM_RE.fullmatch(text) or _MEASURE_START_RE.match(text):
        return False
    if len(re.findall(r"[A-Za-z]{3,}", text)) >= 3:
        return False
    if not _MATH_FRAGMENT_ALLOWED_RE.match(text):
        return False
    if any(ch in text for ch in "=∑∏∫√∞∈∉≤≥≈≠±×÷"):
        return True
    if re.search(r"\b[A-Za-z]{1,4}\s*\([^)]{1,60}\)", text):
        return True
    if len(text) <= 18 and _alphabetic_ratio(text) <= 0.65 and any(
        ch in text for ch in "+-−<>|/_^()[]"
    ):
        return True
    return _math_score(text) >= 0.05 and _alphabetic_ratio(text) < 0.60


def _classify_heading(
    ln: _VisualLine,
    *,
    page_num: int,
    body_font_size: float,
    toc_by_page: dict[int, list[tuple[int, str]]],
    isolated_vertical: bool,
    wrapped_into_body: bool,
) -> int | None:
    """Unified heading classifier combining TOC, universal structure, and typography."""
    text = re.sub(r"[ \t\u3000]+", " ", ln.text.strip())
    if _violates_heading_guardrail(text):
        return None

    # Signal A: Embedded PDF TOC bookmark match (highest precision).
    toc_level = _match_pdf_toc(text, page_num=page_num, toc_by_page=toc_by_page)
    if toc_level is not None:
        return toc_level

    # Universal geometric guard: a full-width body-font line that wraps directly into
    # a same-font continuation line below it is running prose, never a heading.
    if wrapped_into_body:
        return None

    is_larger = body_font_size > 0 and ln.max_font_size >= body_font_size * 1.15
    is_bold = ln.bold_ratio >= 0.70

    # Signal B1: Chinese legal hierarchy (编/章/部分/附录/节/短标题条).
    m = _CN_APPENDIX_RE.match(text)
    if m and len((m.group(2) or "").strip()) <= 45:
        return 2
    m = _CN_SECTION_RE.match(text)
    if m:
        _, unit, raw_tail = m.groups()
        tail = (raw_tail or "").lstrip("：:、.．-— ").strip()
        if _BAD_LEGAL_TAIL_RE.match(tail):
            return None
        if unit == "条":
            if len(tail) <= 22 and not re.search(r"[，,。；;“”]", tail):
                return 4
            return None
        if len(tail) <= 40:
            return {"编": 2, "章": 2, "部分": 2, "节": 3}[unit]
        return None
    m = _CN_PART_RE.match(text)
    if m and len(m.group(2).strip()) <= 45:
        return 2

    # Signal B2: Chinese general outline headings ("一、总体要求", standalone "（一）主要目标").
    m = _CN_OUTLINE_L1_RE.match(text)
    if m and len(m.group(2).strip()) <= 36:
        return 2
    m = _CN_OUTLINE_L2_RE.match(text)
    if m and len(m.group(2).strip()) <= 28 and (is_bold or is_larger or isolated_vertical):
        return 3

    # Signal B3: English legal / IMO / ILO hierarchy.
    m = _EN_MAJOR_HEADING_RE.match(text)
    if m:
        tail = m.group(3).strip()
        if len(tail) <= 80 and not re.match(
            r"^(?:of|to|in|for|is|are|shall|requires)\b", tail, re.IGNORECASE
        ):
            return 2
    m = _EN_SUB_HEADING_RE.match(text)
    if m:
        kw = m.group(1).lower()
        tail = m.group(3).strip()
        if re.match(
            r"^(?:of|to|in|for|is|are|was|were|shall|may|must|applies|requires|provides)\b",
            tail,
            re.IGNORECASE,
        ):
            return None
        if len(tail) <= 85 and (is_bold or is_larger or isolated_vertical or len(tail) <= 55):
            return 3 if kw in {"section", "subsection", "standard", "guideline"} else 4

    # Signal B4: Universal special named headings.
    compact = _compact_letters(text)
    if compact in _SPECIAL_HEADINGS or text.replace(" ", "") in _SPECIAL_HEADINGS:
        return 2

    # Signal B5: Decimal numbered sections ("1.2 Objectives", "3.1.2 Scope").
    m = _DECIMAL_HEADING_RE.match(text)
    if m:
        num_str, tail = m.groups()
        if len(tail) <= 85 and _alphabetic_ratio(tail) >= 0.45:
            starts_title = _is_han(tail[0]) or tail[0].isupper()
            if starts_title and (is_bold or is_larger or (len(tail) <= 50 and isolated_vertical)):
                return min(5, 1 + len(num_str.split(".")))

    # Signal B6: Single-level numbered heading ("1. General", "1 General", "2. 通则").
    m = _SINGLE_NUM_HEADING_RE.match(text)
    if m:
        _, tail = m.groups()
        starts_title = _is_han(tail[0]) or tail[0].isupper()
        if (
            starts_title
            and len(tail) <= 55
            and _alphabetic_ratio(tail) >= 0.45
            and (is_bold or is_larger or (len(tail) <= 24 and isolated_vertical))
        ):
            return 3

    # Signal C: Adaptive typographic prominence.
    if body_font_size > 0 and len(text) <= 85:
        if ln.max_font_size >= body_font_size * 1.38:
            return 2
        if is_larger and _alphabetic_ratio(text) >= 0.40:
            return 2
        if is_bold and isolated_vertical and len(text) <= 72 and _alphabetic_ratio(text) >= 0.45:
            return 3

    return None


def _same_heading_style(a: _VisualLine, b: _VisualLine) -> bool:
    if a.region_index != b.region_index or a.column != b.column:
        return False
    if a.in_table or b.in_table or a.role in {"header", "footer"} or b.role in {"header", "footer"}:
        return False
    return (
        abs(a.max_font_size - b.max_font_size) <= 1.0
        and (a.bold_ratio >= 0.70) == (b.bold_ratio >= 0.70)
    )


def _classify_page_lines(
    lines: list[_VisualLine],
    *,
    page_num: int,
    page_height: float,
    profile: _DocProfile,
    metadata_title: str | None,
) -> None:
    body_font = max(profile.body_font_size, 9.0)
    gap_isolated = max(body_font * 0.55, profile.median_line_gap * 1.45, 5.0)
    para_gap_thresh = max(body_font * 0.48, profile.median_line_gap * 1.40, 5.5)
    col_bounds = _estimate_column_bounds(lines)

    for idx, ln in enumerate(lines):
        if ln.role in {"header", "footer"} or ln.in_table:
            continue
        text = ln.text.strip()
        if not text:
            continue

        if _TOC_LEADER_RE.search(text):
            ln.is_toc_entry = True
            ln.role = "body"
            continue

        # 1. Document title / masthead on page 1.
        if page_num == 1 and ln.center_y <= page_height * 0.52:
            if _is_metadata_title_match(text, metadata_title):
                ln.role = "title"
                continue
            # Continuation line of a wrapped page-1 title (e.g. "计划》的通知").
            if (
                idx > 0
                and lines[idx - 1].role == "title"
                and abs(ln.max_font_size - lines[idx - 1].max_font_size) <= 1.2
                and ln.y0 - lines[idx - 1].y1 <= max(body_font * 1.2, 16.0)
                and len(text) <= 80
            ):
                ln.role = "title"
                continue
            if (
                profile.body_font_size > 0
                and ln.max_font_size >= profile.body_font_size * 1.35
                and not _violates_heading_guardrail(text, allow_trailing_comma=True)
                and len(text) <= 95
            ):
                ln.role = "title"
                continue

        # 2. Figure / table caption.
        if _looks_like_caption(text):
            ln.role = "caption"
            continue

        # Compute vertical isolation at the same-style run level so multi-line bold/large
        # titles both inherit the whitespace surrounding the heading group.
        run_start = idx
        while (
            run_start > 0
            and _same_heading_style(lines[run_start - 1], ln)
            and lines[run_start].y0 - lines[run_start - 1].y1 <= para_gap_thresh * 1.35
            and (ln.bold_ratio >= 0.70 or ln.max_font_size >= body_font * 1.15)
        ):
            run_start -= 1
        run_end = idx
        while (
            run_end + 1 < len(lines)
            and _same_heading_style(lines[run_end + 1], ln)
            and lines[run_end + 1].y0 - lines[run_end].y1 <= para_gap_thresh * 1.35
            and (ln.bold_ratio >= 0.70 or ln.max_font_size >= body_font * 1.15)
        ):
            run_end += 1

        prev_gap = (
            lines[run_start].y0 - lines[run_start - 1].y1
            if run_start > 0
            and lines[run_start - 1].region_index == ln.region_index
            and lines[run_start - 1].column == ln.column
            and lines[run_start - 1].role not in {"header", "footer"}
            else gap_isolated + 1.0
        )
        next_gap = (
            lines[run_end + 1].y0 - lines[run_end].y1
            if run_end + 1 < len(lines)
            and lines[run_end + 1].region_index == ln.region_index
            and lines[run_end + 1].column == ln.column
            and lines[run_end + 1].role not in {"header", "footer"}
            else gap_isolated + 1.0
        )
        isolated_vertical = prev_gap >= gap_isolated or next_gap >= gap_isolated

        # Universal geometric guard: detect full-width body-font line wrapping into next line
        # (including the last line of a page wrapping onto the next page).
        wrapped_into_body = False
        if ln.max_font_size < body_font * 1.12 and ln.bold_ratio < 0.65:
            col_left, col_right = col_bounds.get(
                (ln.region_index, ln.column), (ln.x0, ln.x1)
            )
            reaches_right = (
                ln.x0 <= col_left + body_font * 3.0
                and ln.x1 >= col_right - max(body_font * 1.8, 18.0)
            )
            if reaches_right and idx + 1 < len(lines):
                nxt = lines[idx + 1]
                if (
                    not nxt.in_table
                    and nxt.role not in {"header", "footer"}
                    and nxt.region_index == ln.region_index
                    and nxt.column == ln.column
                    and nxt.max_font_size < body_font * 1.12
                    and nxt.bold_ratio < 0.65
                    and nxt.y0 - ln.y1 <= para_gap_thresh
                    and nxt.x0 <= col_left + max(body_font * 0.9, 10.0)
                    and not _LIST_ITEM_START_RE.match(nxt.text)
                    and not _starts_new_structural_heading(nxt.text)
                ):
                    wrapped_into_body = True
            elif reaches_right and idx + 1 == len(lines) and ln.y1 >= page_height * 0.72:
                wrapped_into_body = True

        # 3. Unified heading classification.
        level = _classify_heading(
            ln,
            page_num=page_num,
            body_font_size=profile.body_font_size,
            toc_by_page=profile.toc_by_page,
            isolated_vertical=isolated_vertical,
            wrapped_into_body=wrapped_into_body,
        )
        if level is not None:
            ln.role = "heading"
            ln.section_level = level
            if ln.text.endswith(("：", ":")) and _BARE_STRUCTURAL_LABEL_RE.fullmatch(ln.text):
                ln.text = ln.text.rstrip("：:").strip()
                ln.char_count = len(ln.text)
            continue

        # 4. Displayed mathematical formula fragment.
        if _looks_like_math_line(ln):
            ln.role = "equation"
            continue

        ln.role = "body"


# ---------------------------------------------------------------------------
# Stage 6: Paragraph reflow, multi-line heading merge & cross-page links
# ---------------------------------------------------------------------------


def _join_wrapped_lines(lines: list[str]) -> str:
    """Join wrapped visual lines with CJK/Latin/hyphenation awareness."""
    out = ""
    for raw in lines:
        item = raw.strip()
        if not item:
            continue
        if not out:
            out = item
            continue
        # Repair English end-of-line hyphenation (e.g. "transpor-" + "tation").
        if (
            out.endswith("-")
            and len(out) >= 2
            and out[-2].isalpha()
            and item[0].islower()
        ):
            out = out[:-1] + item
            continue
        prev_ch = out[-1]
        cur_ch = item[0]
        if (
            (_is_han(prev_ch) or prev_ch in "，。、；：）】」％—")
            and (_is_han(cur_ch) or cur_ch in "（(「【—")
        ) or prev_ch in "（(" or cur_ch in ",.;:)]" or (
            prev_ch.isdigit() and cur_ch in "%％"
        ):
            out += item
        else:
            out += " " + item
    return out


def _starts_new_structural_heading(text: str) -> bool:
    s = text.strip()
    return bool(
        _CN_SECTION_RE.match(s)
        or _CN_PART_RE.match(s)
        or _CN_APPENDIX_RE.match(s)
        or _CN_OUTLINE_L1_RE.match(s)
        or _EN_MAJOR_HEADING_RE.match(s)
        or _EN_SUB_HEADING_RE.match(s)
        or _DECIMAL_HEADING_RE.match(s)
        or _SINGLE_NUM_HEADING_RE.match(s)
    )


def _lines_to_block(
    lines: list[_VisualLine],
    *,
    block_index: int,
    role: str,
    section_level: int | None = None,
    join_with_newline: bool = False,
) -> TextBlock:
    if join_with_newline:
        text = normalize_text("\n".join(ln.text for ln in lines))
    else:
        text = normalize_text(_join_wrapped_lines([ln.text for ln in lines]))

    total_chars = sum(max(ln.char_count, 1) for ln in lines)
    bold_ratio = sum(ln.bold_ratio * max(ln.char_count, 1) for ln in lines) / max(
        total_chars, 1
    )
    med_fonts = [ln.median_font_size for ln in lines if ln.median_font_size > 0]
    src_lines = [entry for ln in lines for entry in ln.source_lines]

    return TextBlock(
        block_index=block_index,
        x0=round(min(ln.x0 for ln in lines), 2),
        y0=round(min(ln.y0 for ln in lines), 2),
        x1=round(max(ln.x1 for ln in lines), 2),
        y1=round(max(ln.y1 for ln in lines), 2),
        text=text,
        char_count=len(text),
        max_font_size=round(max(ln.max_font_size for ln in lines), 2),
        median_font_size=round(statistics.median(med_fonts), 2) if med_fonts else 0.0,
        bold_ratio=round(bold_ratio, 3),
        role=role,
        column=lines[0].column,
        region_index=lines[0].region_index,
        source_lines=src_lines,
        section_level=section_level,
    )


def _estimate_column_bounds(lines: list[_VisualLine]) -> dict[tuple[int, str], tuple[float, float]]:
    """Compute typical left/right margins per (region, column) for indent & short-line cues."""
    buckets: dict[tuple[int, str], list[_VisualLine]] = {}
    for ln in lines:
        if ln.role == "body" and not ln.in_table and not ln.is_toc_entry and ln.char_count >= 12:
            buckets.setdefault((ln.region_index, ln.column), []).append(ln)
    bounds: dict[tuple[int, str], tuple[float, float]] = {}
    for key, group in buckets.items():
        x0s = sorted(ln.x0 for ln in group)
        x1s = sorted(ln.x1 for ln in group)
        # 20th percentile of x0 avoids indented first lines; 85th percentile of x1 avoids short tail lines.
        left = x0s[max(0, int(len(x0s) * 0.20))]
        right = x1s[min(len(x1s) - 1, int(len(x1s) * 0.85))]
        bounds[key] = (left, right)
    return bounds


def _reflow_page_blocks(
    ordered_lines: list[_VisualLine],
    *,
    profile: _DocProfile,
) -> list[TextBlock]:
    """Assemble classified visual lines into clean, canonical TextBlocks."""
    if not ordered_lines:
        return []

    body_font = max(profile.body_font_size, 9.0)
    para_gap_thresh = max(body_font * 0.48, profile.median_line_gap * 1.40, 5.5)
    heading_gap_thresh = max(body_font * 0.90, profile.median_line_gap * 1.60, 8.0)
    math_gap_thresh = max(body_font * 0.85, 4.0)
    col_bounds = _estimate_column_bounds(ordered_lines)

    blocks: list[TextBlock] = []
    idx = 0
    next_block_id = 0

    while idx < len(ordered_lines):
        cur = ordered_lines[idx]
        if cur.role in {"header", "footer"}:
            idx += 1
            continue

        # Table interior lines stay separate (not merged with prose) so reading-order
        # table replacement in Markdown/Chunker stays exact.
        if cur.in_table:
            blocks.append(
                _lines_to_block([cur], block_index=next_block_id, role="body")
            )
            next_block_id += 1
            idx += 1
            continue

        # Multi-line wrapped title / heading merging + bare label subtitle attachment.
        if cur.role in {"title", "masthead", "heading"}:
            group = [cur]
            nxt = idx + 1
            while nxt < len(ordered_lines):
                cand = ordered_lines[nxt]
                if (
                    cand.in_table
                    or cand.region_index != cur.region_index
                    or cand.column != cur.column
                ):
                    break
                if cand.y0 - group[-1].y1 > heading_gap_thresh:
                    break
                if _starts_new_structural_heading(cand.text):
                    break
                if sum(x.char_count for x in group) + cand.char_count > 140:
                    break
                same_role_merge = (
                    cand.role == cur.role
                    and cand.section_level == cur.section_level
                    and abs(cand.max_font_size - cur.max_font_size) <= 1.5
                )
                # Attach an immediately following title-like subtitle to a bare structural label
                # (e.g. "Regulation 3" + "Exceptions and exemptions", "附录一" + subtitle,
                # or all-caps continuation "PART II SEAFARERS' HOURS OF WORK" + "AND HOURS OF REST").
                cur_text_joined = " ".join(x.text for x in group).strip()
                is_bare_label = cur.role == "heading" and bool(
                    _BARE_STRUCTURAL_LABEL_RE.fullmatch(cur_text_joined)
                )
                is_allcaps_cont = (
                    cur.role == "heading"
                    and cur_text_joined.isupper()
                    and cand.text.isupper()
                    and len(cand.text) <= 65
                )
                is_cn_wrapped_heading = (
                    cur.role == "heading"
                    and cur.section_level in {2, 3}
                    and len(group) == 1
                    and _cjk_ratio(cur_text_joined) >= 0.5
                    and len(cand.text) <= 18
                    and not re.search(r"[。！？!?；;，,：:]", cand.text)
                    and cand.x0 > cur.x0 + body_font * 1.5
                )
                subtitle_attach = (
                    cand.role == "body"
                    and not cand.is_toc_entry
                    and (is_bare_label or is_allcaps_cont or is_cn_wrapped_heading)
                    and not _violates_heading_guardrail(cand.text)
                    and not _LIST_ITEM_START_RE.match(cand.text)
                    and len(cand.text) <= 85
                )
                if same_role_merge:
                    group.append(cand)
                    nxt += 1
                elif subtitle_attach:
                    if is_bare_label and len(group) == 1:
                        cand_copy = _VisualLine(**{**cand.__dict__, "text": f"- {cand.text}"})
                        group.append(cand_copy)
                    else:
                        group.append(cand)
                    nxt += 1
                    # Allow a 2nd wrapped subtitle line only if short & not starting prose.
                    if not is_allcaps_cont:
                        break
                else:
                    break
            blocks.append(
                _lines_to_block(
                    group,
                    block_index=next_block_id,
                    role=cur.role,
                    section_level=cur.section_level,
                )
            )
            next_block_id += 1
            idx = nxt
            continue

        # Captions can wrap onto 2–3 closely spaced lines.
        if cur.role == "caption":
            group = [cur]
            nxt = idx + 1
            while nxt < len(ordered_lines):
                cand = ordered_lines[nxt]
                if (
                    cand.in_table
                    or cand.role != "body"
                    or cand.region_index != cur.region_index
                    or cand.column != cur.column
                ):
                    break
                if cand.y0 - group[-1].y1 > para_gap_thresh * 0.85:
                    break
                if abs(cand.median_font_size - cur.median_font_size) > 1.2:
                    break
                if _LIST_ITEM_START_RE.match(cand.text):
                    break
                if sum(x.char_count for x in group) + cand.char_count > 420:
                    break
                group.append(cand)
                nxt += 1
            blocks.append(
                _lines_to_block(group, block_index=next_block_id, role="caption")
            )
            next_block_id += 1
            idx = nxt
            continue

        # Equation cluster merging.
        if cur.role == "equation":
            group = [cur]
            nxt = idx + 1
            while nxt < len(ordered_lines):
                cand = ordered_lines[nxt]
                if (
                    cand.in_table
                    or cand.role != "equation"
                    or cand.region_index != cur.region_index
                    or cand.column != cur.column
                ):
                    break
                if cand.y0 - group[-1].y1 > math_gap_thresh:
                    break
                group.append(cand)
                nxt += 1
            blocks.append(
                _lines_to_block(
                    group,
                    block_index=next_block_id,
                    role="equation",
                    join_with_newline=True,
                )
            )
            next_block_id += 1
            idx = nxt
            continue

        # TOC dot-leader entries: group consecutive TOC lines with newline separation.
        if cur.is_toc_entry:
            group = [cur]
            nxt = idx + 1
            while nxt < len(ordered_lines):
                cand = ordered_lines[nxt]
                if (
                    not cand.is_toc_entry
                    or cand.region_index != cur.region_index
                    or cand.column != cur.column
                ):
                    break
                group.append(cand)
                nxt += 1
            blocks.append(
                _lines_to_block(
                    group,
                    block_index=next_block_id,
                    role="body",
                    join_with_newline=True,
                )
            )
            next_block_id += 1
            idx = nxt
            continue

        # Ordinary body paragraph reflow.
        group = [cur]
        nxt = idx + 1
        col_left, col_right = col_bounds.get(
            (cur.region_index, cur.column), (cur.x0, cur.x1)
        )
        col_width = max(col_right - col_left, body_font * 8.0)

        while nxt < len(ordered_lines):
            cand = ordered_lines[nxt]
            prev = group[-1]
            if (
                cand.in_table
                or cand.role != "body"
                or cand.is_toc_entry
                or cand.region_index != cur.region_index
                or cand.column != cur.column
            ):
                break
            vgap = cand.y0 - prev.y1
            if vgap > para_gap_thresh or vgap < -body_font * 0.6:
                break
            # Explicit new article / list item always starts a new paragraph block.
            if _LIST_ITEM_START_RE.match(cand.text) and not _STANDALONE_ENUM_RE.fullmatch(
                prev.text.strip()
            ):
                break
            prev_ends_sentence = bool(re.search(r"[。！？!?；;：:.]\s*$", prev.text))
            prev_is_short = prev.x1 < col_right - max(body_font * 2.2, col_width * 0.14)
            cand_indented = cand.x0 - col_left >= max(body_font * 1.15, 14.0)
            # Short line ending with sentence punctuation = clear paragraph end.
            if prev_ends_sentence and (prev_is_short or cand_indented):
                break
            # First-line indent after a terminal-looking or noticeably shorter line.
            if cand_indented and prev.x1 < col_right - body_font * 0.8 and prev_ends_sentence:
                break
            group.append(cand)
            nxt += 1

        blocks.append(_lines_to_block(group, block_index=next_block_id, role="body"))
        next_block_id += 1
        idx = nxt

    return blocks


def _mark_cross_page_continuations(pages: list[ParsedPage]) -> None:
    """Flag genuine cross-page paragraph continuations for downstream chunking."""
    for before, after in pairwise(pages):
        if not (before.route.startswith("pymupdf") and after.route.startswith("pymupdf")):
            continue
        prev = next(
            (b for b in reversed(before.blocks) if b.role not in {"header", "footer"}),
            None,
        )
        curr = next(
            (b for b in after.blocks if b.role not in {"header", "footer"}),
            None,
        )
        if not prev or not curr or prev.role != "body" or curr.role != "body":
            continue
        if any(_block_is_inside_table(prev, t) for t in before.native_tables):
            continue
        if any(_block_is_inside_table(curr, t) for t in after.native_tables):
            continue
        if prev.y1 < before.height * 0.62 or curr.y0 > after.height * 0.38:
            continue
        if re.search(r"[。；;！？!?：:.]\s*$", prev.text):
            continue
        if _LIST_ITEM_START_RE.match(curr.text):
            continue
        curr.continued_from_previous_page = True


# ---------------------------------------------------------------------------
# Stage 7: Quality evaluation, routing, asset export & serialization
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

    native_ok = _has_valid_native_text(parsed_page, min_text_chars=config.min_text_chars)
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
                    route="pymupdf_table_fallback" if native_tables else "pymupdf_fallback",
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


def route_page(
    config: ParserConfig,
    pdf_page: pymupdf.Page,
    parsed_page: ParsedPage,
) -> RouteDecision:
    """Keep native text and tables; preserve scans as images without recognition."""
    native_tables, detected_table_count = extract_native_tables(pdf_page)
    parsed_page.native_tables = native_tables
    return _decide_page_route(
        config, parsed_page, detected_table_count=detected_table_count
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
                        metadata_title=metadata.get("title") or metadata.get("raw_title"),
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
                        region_layout = "two_column" if gutter is not None else "single_column"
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
                        metadata_title=metadata.get("title") or metadata.get("raw_title"),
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

    document = parse_pdf(path, min_text_chars=config.min_text_chars, extract_tables=True)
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
