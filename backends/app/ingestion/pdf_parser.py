"""Universal fast native PDF parser (PyMuPDF -> structured blocks, Markdown & JSON)."""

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

from ..repository.file_storage import sha256_file
from .asset_extractor import (
    asset_insertions,
    export_document_assets,
    extract_native_tables,
    image_markdown,
)
from .models import (
    ImageAsset,
    LayoutRegion,
    NativeTable,
    PageQuality,
    ParsedDocument,
    ParsedPage,
    ParserConfig,
    TextBlock,
    alphabetic_ratio,
    compact_letters,
    looks_like_caption,
    looks_like_page_number,
    math_score,
    normalize_repeated_pattern,
    normalize_text,
    normalize_title_for_match,
    replacement_ratio,
    safe_ratio,
)

PARSER_VERSION = "11.0.0-native"
logger = logging.getLogger("maritime_rag.pdf_parser")

# ---------------------------------------------------------------------------
# Universal pattern tables (domain-agnostic structure + negative guardrails)
# ---------------------------------------------------------------------------

_CN_ORD = r"[\d零〇一二三四五六七八九十百千万两壹贰叁肆伍陆柒捌玖拾佰仟]+"
_TOC_LEADER_RE = re.compile(r"(?:\.{4,}|…{2,}|·{4,}|(?:\.\s){4,})\s*(?:\d{1,4}|[ivxlcdm]{1,8})\s*$", re.IGNORECASE)
_BROWSER_STAMP_RE = re.compile(
    r"^(?:\d{1,4}[/-]\d{1,2}[/-]\d{1,4}[,\s]+\d{1,2}:\d{2}(?:\s*[AP]M)?|\(?https?://\S+\)?|[A-Za-z]:\\[^\s]+|\d{1,4}\s*/\s*\d{1,4})$",
    re.IGNORECASE,
)
_EXTRA_PAGE_NUM_RE = re.compile(
    r"^(?:annex,\s*page\s+\d{1,4}|page\s+\d{1,4}(?:\s+of\s+\d{1,4})?|-\s*\d{1,4}\s*-|—\s*\d{1,4}\s*—|\d{1,4}\s*/\s*\d{1,4}|第\s*\d{1,4}\s*页|[ivxlcdm]{1,6}|\d{1,4})$",
    re.IGNORECASE,
)
_JUNK_METADATA_TITLE_RE = re.compile(
    r"^(?:untitled|document\d*|microsoft\s+word\b|word\s+document|.*\btemplate\b.*|rest\s+\d+\.\.\d+|[A-Z]?\s*\d[\d\s._/-]{0,12})$",
    re.IGNORECASE,
)
_MATH_FRAGMENT_ALLOWED_RE = re.compile(r"^[\sA-Za-z0-9α-ωΑ-Ωˆ′″\(\)\[\]\{\},.;:_'\=+\-−×÷±<>∑∏√∞∈∉≤≥≈≠→←↔∂∫∆∇|/^*]+$")

_SENTENCE_END_CHARS = ("。", "；", ";", "，", ",", "：", ":", "!", "！", "?", "？")
_MID_SENTENCE_PUNCT_RE = re.compile(r"[。；;]")
_PROSE_CLAUSE_RE = re.compile(
    r"(?:是指|应当|必须|不得|禁止|适用于|符合下列|遵守下列|依照本|根据本|按照本|由国务院|之日起施行|发布\s*自|修订\s*自|"
    r"\b(?:shall|must|means|applies\s+to|in\s+accordance\s+with|pursuant\s+to|referred\s+to\s+in|is\s+intended\s+to|provides\s+that)\b)",
    re.IGNORECASE,
)
_ENACTMENT_NOTE_RE = re.compile(r"^[（(]\s*(?:\d{4}\s*年|经\s*[A-Z]|adopted\s+on|entered\s+into\s+force|amended\s+by)", re.IGNORECASE)
_MEASURE_START_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:米|毫米|厘米|海里|公里|km|mm|cm|m|nm|kt|kts|度|%|％|吨|元|秒|分钟|小时|kHz|Hz|kW|GT)\b", re.IGNORECASE)
_BAD_LEGAL_REF_PREFIX_RE = re.compile(r"^(?:根据|按照|依照|违反|本法|本规定|本规则|本公约|前款|上述)\s*第")
_BAD_LEGAL_TAIL_RE = re.compile(r"^(?:的|中|所|规定|要求|按照|根据|适用于|之|应当|必须|不得|禁止)")

_CN_SECTION_RE = re.compile(rf"^\s*第\s*({_CN_ORD}|[IVXLCDM]+|[A-Z])\s*(编|章|节|条|部分)(?:\s*[：:、.．\-—]?\s*(.*))?$", re.IGNORECASE)
_CN_PART_RE = re.compile(r"^\s*(?:第\s*)?([A-Z]|[IVXLCDM]+)\s*部分\s*[-—－:：]?\s*(.*)$", re.IGNORECASE)
_CN_APPENDIX_RE = re.compile(rf"^\s*附\s*录\s*({_CN_ORD}|[IVXLCDM]+|[A-Z])(?:\s*[-—－:：]?\s*(.*))?$", re.IGNORECASE)
_BARE_STRUCTURAL_LABEL_RE = re.compile(
    rf"^(?:附\s*录\s*(?:{_CN_ORD}|[IVXLCDM]+|[A-Z])|(?:PART|TITLE|BOOK|CHAPTER|SECTION|ANNEX|APPENDIX|REGULATION|ARTICLE|RULE|STANDARD|GUIDELINE)\s+(?:[A-Z]?\d+(?:\.\d+)*[A-Za-z]?|[IVXLCDM]+|[A-Z]))\s*[:：\-—–.]?$",
    re.IGNORECASE,
)
_CN_OUTLINE_L1_RE = re.compile(r"^\s*([一二三四五六七八九十百]+)[、.．]\s*(\S.*)$")
_CN_OUTLINE_L2_RE = re.compile(r"^\s*（([一二三四五六七八九十]+)）\s*(\S.*)$")
_EN_MAJOR_HEADING_RE = re.compile(r"^\s*(PART|TITLE|BOOK|CHAPTER|ANNEX|APPENDIX)\s+([A-Z0-9]+(?:\.[0-9]+)*|[IVXLCDM]+)(?:\s*[-—–.:]\s*|\s+|$)(.*)$", re.IGNORECASE)
_EN_SUB_HEADING_RE = re.compile(r"^\s*(SECTION|SUBSECTION|ARTICLE|REGULATION|STANDARD|GUIDELINE|RULE)\s+([A-Z]?\d+(?:\.\d+)*[A-Za-z]?|[IVXLCDM]+)(?:\s*[-—–.:]\s*|\s+|$)(.*)$", re.IGNORECASE)
_DECIMAL_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+)+)\.?\s+([^\W\d_].*)$")
_SINGLE_NUM_HEADING_RE = re.compile(r"^\s*([1-9]\d?)(?:[.．、]\s*|\s+)([^\W\d_].*)$")
_PURE_ENUM_CHROME_RE = re.compile(r"^(?:[（(]\s*<num>\s*[）)]|\.?<num>(?:\.<num>)+|\.<num>)$")
_LIST_ITEM_START_RE = re.compile(
    rf"^(?:第\s*{_CN_ORD}\s*条(?:\s|$)|[（(][a-zA-ZivxIVX一二三四五六七八九十\d]+[）)]|[一二三四五六七八九十]+[、.．]\s*\S|\d{{1,3}}(?:\.\d{{1,3}})*[.．、]\s*[^\d\s]|\.\d{{1,2}}\s+\S|[•●▪▫◦◆◇■□\-–—]\s+\S|(?:Article|Regulation|Rule|Standard|Guideline)\s+[A-Z]?\d+\b)",
    re.IGNORECASE,
)
_STANDALONE_ENUM_RE = re.compile(r"^(?:[（(][a-zA-ZivxIVX一二三四五六七八九十\d]+[）)]|\d{1,2}[.．、]|\.\d{1,2})$")

_SPECIAL_HEADINGS = {
    "abstract", "articleinfo", "keywords", "preamble", "foreword", "preface", "purpose", "scope",
    "general", "definitions", "introduction", "background", "summary", "executivesummary", "contents",
    "tableofcontents", "methods", "method", "methodology", "materialsandmethods", "results",
    "discussion", "conclusions", "conclusion", "references", "bibliography", "acknowledgements",
    "acknowledgments", "funding", "dataavailability", "datavailability", "annex", "appendix",
    "前言", "引言", "目录", "总则", "附则", "附件", "附录", "参考文献",
}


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


def is_han(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _tight_join_pair(prev_ch: str, cur_ch: str, *, include_emdash: bool = False) -> bool:
    left_punct = "，。、；：）】」％—" if include_emdash else "，。、；：）】」％"
    right_punct = "（(「【—" if include_emdash else "（(「【"
    return (
        ((is_han(prev_ch) or prev_ch in left_punct) and (is_han(cur_ch) or cur_ch in right_punct))
        or prev_ch in "（("
        or cur_ch in ",.;:)]"
        or (prev_ch.isdigit() and cur_ch in "%％")
    )


def collect_pdfs(input_path: str | Path) -> list[Path]:
    path = Path(input_path).expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"输入文件不是 PDF: {path}")
        return [path]
    if not path.exists():
        raise FileNotFoundError(f"输入目录不存在: {path}")
    return sorted(path.rglob("*.pdf"))


def is_usable_metadata_title(title: str | None) -> bool:
    if not title:
        return False
    cleaned = re.sub(r"\s+", " ", title).strip()
    if not cleaned or _JUNK_METADATA_TITLE_RE.match(cleaned):
        return False
    return any(is_han(ch) for ch in cleaned) or len(cleaned) >= 12


def extract_metadata(document: pymupdf.Document) -> dict[str, Any]:
    raw = document.metadata or {}
    raw_title = (raw.get("title") or "").strip() or None
    usable = raw_title if is_usable_metadata_title(raw_title) else None
    meta = {
        "title": usable,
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
    if raw_title and raw_title != usable:
        meta["raw_title"] = raw_title
    return meta


def extract_toc_index(document: pymupdf.Document) -> dict[int, list[tuple[int, str]]]:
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
        if len(norm) >= 3 and page_num >= 1:
            by_page.setdefault(page_num, []).append((max(1, min(5, level)), norm))
    return by_page


# ---------------------------------------------------------------------------
# Stage 1: Raw line extraction & document typography profiling
# ---------------------------------------------------------------------------


def extract_raw_lines(page: pymupdf.Page) -> list[_VisualLine]:
    raw = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES, sort=False)
    lines: list[_VisualLine] = []
    for raw_block in raw.get("blocks", []):
        if raw_block.get("type") != 0:
            continue
        for raw_line in raw_block.get("lines", []):
            spans = raw_line.get("spans", [])
            if not spans:
                continue
            span_texts: list[str] = []
            font_sizes: list[float] = []
            bold_chars = total_chars = 0
            for span in spans:
                text = span.get("text", "")
                if not text:
                    continue
                span_texts.append(text)
                slen = len(text.strip())
                if not slen:
                    continue
                total_chars += slen
                if (size := float(span.get("size", 0.0) or 0.0)) > 0:
                    font_sizes.extend([size] * min(slen, 40))
                fname = str(span.get("font", "")).lower()
                flags = int(span.get("flags", 0) or 0)
                if any(k in fname for k in ("bold", "black", "heavy", "demi")) or bool(flags & 16):
                    bold_chars += slen
            line_text = normalize_text("".join(span_texts)).replace("\n", " ").strip()
            bbox = raw_line.get("bbox") or raw_block.get("bbox")
            if not line_text or not bbox:
                continue
            x0, y0, x1, y1 = (round(float(v), 2) for v in bbox)
            lines.append(_VisualLine(
                x0=x0, y0=y0, x1=x1, y1=y1, text=line_text, char_count=len(line_text),
                max_font_size=round(max(font_sizes), 2) if font_sizes else 0.0,
                median_font_size=round(statistics.median(font_sizes), 2) if font_sizes else 0.0,
                bold_ratio=round(safe_ratio(bold_chars, total_chars), 3),
                source_lines=[{"text": line_text, "bbox": [x0, y0, x1, y1]}],
            ))
    return lines


def image_stats(page: pymupdf.Page) -> tuple[int, float]:
    page_area = max(float(page.rect.width * page.rect.height), 1.0)
    try:
        infos = page.get_image_info(hashes=False, xrefs=False)
    except (RuntimeError, ValueError):
        logger.exception("获取图片信息失败: page=%s", page.number + 1)
        return 0, 0.0
    total = sum(
        float(r.width * r.height)
        for info in infos
        if info.get("bbox") and (r := pymupdf.Rect(info["bbox"])).width > 0 and r.height > 0
    )
    return len(infos), round(min(total / page_area, 1.0), 4)


def estimate_body_metrics(pages_lines: list[list[_VisualLine]], page_heights: list[float]) -> tuple[float, float]:
    interior: Counter[float] = Counter()
    fallback: Counter[float] = Counter()
    gaps: list[float] = []
    for lines, ph in zip(pages_lines, page_heights):
        for ln in lines:
            if ln.median_font_size <= 0:
                continue
            bucket = round(ln.median_font_size * 2.0) / 2.0
            weight = min(max(ln.char_count, 1), 120)
            fallback[bucket] += weight
            if ph * 0.12 <= ln.center_y <= ph * 0.88 and ln.char_count >= 12 and not ln.in_table:
                interior[bucket] += weight
        body_sorted = sorted((ln for ln in lines if ph * 0.12 <= ln.center_y <= ph * 0.88 and not ln.in_table), key=lambda x: (x.y0, x.x0))
        for prev, cur in pairwise(body_sorted):
            if abs(prev.x0 - cur.x0) <= 35.0 and prev.y1 <= cur.y0:
                gap = cur.y0 - prev.y1
                if 0.5 <= gap <= max(prev.height * 1.4, 24.0):
                    gaps.append(gap)
    chosen = interior or fallback
    body_font = float(chosen.most_common(1)[0][0]) if chosen else 0.0
    median_gap = round(statistics.median(gaps), 2) if gaps else round(max(body_font * 0.35, 3.0), 2)
    return round(body_font, 2), median_gap


# ---------------------------------------------------------------------------
# Stage 2: Running header / footer / print-chrome detection
# ---------------------------------------------------------------------------


def vertical_overlap_ratio_coords(ay0: float, ay1: float, by0: float, by1: float) -> float:
    return max(0.0, min(ay1, by1) - max(ay0, by0)) / max(min(ay1 - ay0, by1 - by0), 1.0)


def normalize_chrome_pattern(text: str) -> str:
    norm = normalize_repeated_pattern(text)
    norm = re.sub(r"(?<![(\[（])\b[ivxlcdm]{1,6}\b(?![)\]）])", "<num>", norm)
    norm = re.sub(r"\d{1,4}[/-]\d{1,2}[/-]\d{1,4}", "<date>", norm)
    norm = re.sub(r"\d{1,2}:\d{2}\s*(?:am|pm)?", "<time>", norm)
    return re.sub(r"\s+", " ", norm).strip()


def has_same_baseline_body(ln: _VisualLine, lines: list[_VisualLine]) -> bool:
    return any(
        o is not ln and o.char_count >= 10 and vertical_overlap_ratio_coords(ln.y0, ln.y1, o.y0, o.y1) >= 0.55
        for o in lines
    )


def detect_repeated_chrome(pages_lines: list[list[_VisualLine]], page_heights: list[float]) -> set[str]:
    n = len(pages_lines)
    if n < 2:
        return set()
    counter: Counter[str] = Counter()
    max_len: dict[str, int] = {}
    prose_stop: set[str] = set()
    for lines, ph in zip(pages_lines, page_heights):
        seen: set[str] = set()
        for ln in lines:
            if not (ln.center_y <= ph * 0.13 or ln.center_y >= ph * 0.84):
                continue
            if ln.char_count <= 14 and has_same_baseline_body(ln, lines):
                continue
            pat = normalize_chrome_pattern(ln.text)
            if len(pat) < 2 or _PURE_ENUM_CHROME_RE.fullmatch(pat):
                continue
            seen.add(pat)
            max_len[pat] = max(max_len.get(pat, 0), ln.char_count)
            if "。" in ln.text and ln.char_count >= 50:
                prose_stop.add(pat)
        counter.update(seen)

    thresh = n if n <= 3 else (max(2, int(n * 0.45)) if n <= 8 else max(3, int(n * 0.25)))
    strict = max(3, int(n * 0.70))
    return {
        pat for pat, cnt in counter.items()
        if cnt >= thresh and not ((pat in prose_stop or max_len.get(pat, 0) > 160) and cnt < strict)
    }


def mark_chrome_lines(
    lines: list[_VisualLine], *, page_height: float, body_font_size: float, repeated_chrome: set[str], metadata_title: str | None
) -> None:
    norm_meta = normalize_title_for_match(metadata_title) if metadata_title else ""
    for ln in lines:
        if ln.in_table:
            continue
        cy = ln.center_y
        in_top, in_bot = cy <= page_height * 0.13, cy >= page_height * 0.84
        if not (in_top or in_bot) or (ln.char_count <= 14 and has_same_baseline_body(ln, lines)):
            continue
        txt = ln.text.strip()
        if (
            normalize_chrome_pattern(txt) in repeated_chrome
            or ((cy <= page_height * 0.11 or cy >= page_height * 0.84) and (looks_like_page_number(txt) or _EXTRA_PAGE_NUM_RE.fullmatch(txt)))
            or ((cy <= page_height * 0.11 or cy >= page_height * 0.90) and _BROWSER_STAMP_RE.fullmatch(txt))
        ):
            ln.role = "header" if in_top else "footer"
        elif cy <= page_height * 0.045 and norm_meta and ln.median_font_size <= max(body_font_size, 11.0) and normalize_title_for_match(txt) == norm_meta:
            ln.role = "header"


# ---------------------------------------------------------------------------
# Stage 3: Table-aware region & column layout analysis
# ---------------------------------------------------------------------------


def rect_inside_table(x0: float, y0: float, x1: float, y1: float, table: NativeTable) -> bool:
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    tx0, ty0, tx1, ty1 = table.bbox
    if tx0 <= cx <= tx1 and ty0 <= cy <= ty1:
        return True
    iw, ih = max(0.0, min(x1, tx1) - max(x0, tx0)), max(0.0, min(y1, ty1) - max(y0, ty0))
    return iw > 0.0 and ih > 0.0 and (iw * ih) / max((x1 - x0) * (y1 - y0), 1.0) >= 0.40


def block_is_inside_table(block: TextBlock, table: NativeTable) -> bool:
    return block.role != "caption" and rect_inside_table(block.x0, block.y0, block.x1, block.y1, table)


def tag_table_lines(lines: list[_VisualLine], tables: list[NativeTable]) -> None:
    if not tables:
        return
    for ln in lines:
        if not looks_like_caption(ln.text) and any(rect_inside_table(ln.x0, ln.y0, ln.x1, ln.y1, t) for t in tables):
            ln.in_table = True


def segment_vertical_regions(lines: list[_VisualLine], *, body_font_size: float) -> list[list[_VisualLine]]:
    useful = sorted((ln for ln in lines if ln.role not in {"header", "footer"}), key=lambda ln: (ln.y0, ln.x0))
    if not useful:
        return []
    gap_thresh = max(14.0, body_font_size * 1.85)
    regions, cur, bottom = [], [useful[0]], useful[0].y1
    for ln in useful[1:]:
        if ln.y0 - bottom > gap_thresh:
            regions.append(cur)
            cur, bottom = [ln], ln.y1
        else:
            cur.append(ln)
            bottom = max(bottom, ln.y1)
    regions.append(cur)
    return regions


def infer_region_gutter(
    region_lines: list[_VisualLine], *, page_width: float, image_area_ratio: float
) -> tuple[tuple[float, float] | None, str | None]:
    cands = [ln for ln in region_lines if not ln.in_table and not _TOC_LEADER_RE.search(ln.text) and ln.width < page_width * 0.62 and ln.char_count >= 6]
    if len(cands) < 4:
        return None, None
    cmin, cmax, min_w = page_width * 0.28, page_width * 0.72, page_width * 0.20
    edges = sorted({cmin, cmax, *(max(cmin, min(cmax, x)) for ln in cands for x in (ln.x0, ln.x1))})
    best_gap, best_score = None, -1.0
    guarded = image_area_ratio >= 0.35
    for left_e, right_e in pairwise(edges):
        gap = right_e - left_e
        if gap < max(10.0, page_width * 0.015):
            continue
        mid = (left_e + right_e) / 2.0
        if any(ln.x0 < mid < ln.x1 for ln in cands):
            continue
        left = [ln for ln in cands if ln.x1 <= right_e]
        right = [ln for ln in cands if ln.x0 >= left_e]
        if len(left) < 3 or len(right) < 3:
            continue
        lspan = max(ln.x1 for ln in left) - min(ln.x0 for ln in left)
        rspan = max(ln.x1 for ln in right) - min(ln.x0 for ln in right)
        lchars, rchars = sum(ln.char_count for ln in left), sum(ln.char_count for ln in right)
        min_chars = 100 if guarded else 55
        if lspan < min_w or rspan < min_w or lchars < min_chars or rchars < min_chars:
            continue
        v_ov = vertical_overlap_ratio_coords(
            min(ln.y0 for ln in left), max(ln.y1 for ln in left),
            min(ln.y0 for ln in right), max(ln.y1 for ln in right),
        )
        wbal = min(lspan, rspan) / max(lspan, rspan, 1.0)
        if v_ov < (0.55 if guarded else 0.35) or (guarded and wbal < 0.65):
            continue
        score = gap + 18.0 * v_ov + 10.0 * wbal + 6.0 * (min(lchars, rchars) / max(lchars, rchars, 1))
        if score > best_score:
            best_score, best_gap = score, (left_e, right_e)
    return (best_gap, "dense_guarded" if guarded else "dense") if best_gap else (None, None)


def assign_and_order_region_lines(
    region_lines: list[_VisualLine], *, gutter: tuple[float, float] | None, region_index: int
) -> list[_VisualLine]:
    for ln in region_lines:
        ln.region_index = region_index
        if gutter is None or ln.in_table:
            ln.column = "full"
        elif ln.x0 < gutter[0] and ln.x1 > gutter[1]:
            ln.column = "full"
        elif ln.x1 <= gutter[1]:
            ln.column = "left"
        elif ln.x0 >= gutter[0]:
            ln.column = "right"
        else:
            ln.column = "left" if ln.center_x < (gutter[0] + gutter[1]) / 2.0 else "right"

    if gutter is None:
        return sorted(region_lines, key=lambda ln: (ln.y0, ln.x0))

    full_lines = sorted((ln for ln in region_lines if ln.column == "full"), key=lambda ln: (ln.y0, ln.x0))
    col_lines = [ln for ln in region_lines if ln.column in {"left", "right"}]

    def order_band(band: Iterable[_VisualLine]) -> list[_VisualLine]:
        items = list(band)
        return sorted((x for x in items if x.column == "left"), key=lambda x: (x.y0, x.x0)) + sorted((x for x in items if x.column == "right"), key=lambda x: (x.y0, x.x0))

    if not full_lines:
        return order_band(col_lines)

    ordered: list[_VisualLine] = []
    consumed: set[int] = set()
    top = float("-inf")
    for anchor in full_lines:
        band = [ln for ln in col_lines if id(ln) not in consumed and top <= ln.center_y < anchor.center_y]
        consumed.update(id(ln) for ln in band)
        ordered.extend(order_band(band))
        ordered.append(anchor)
        top = anchor.center_y
    ordered.extend(order_band(ln for ln in col_lines if id(ln) not in consumed))
    return ordered


# ---------------------------------------------------------------------------
# Stage 4: Visual-line merging (same-baseline fragments & hanging indents)
# ---------------------------------------------------------------------------


def join_inline_fragments(fragments: list[tuple[str, float, float]], body_font: float) -> str:
    out, prev_x1 = "", 0.0
    for text, x0, x1 in fragments:
        part = text.strip()
        if not part:
            continue
        if not out:
            out, prev_x1 = part, x1
            continue
        wide_gap = (x0 - prev_x1) >= max(body_font * 0.45, 4.0)
        out += (" " + part) if wide_gap or not _tight_join_pair(out[-1], part[0]) else part
        prev_x1 = x1
    return out


def merge_same_baseline_lines(ordered_lines: list[_VisualLine], *, body_font_size: float) -> list[_VisualLine]:
    merged: list[_VisualLine] = []
    idx = 0
    while idx < len(ordered_lines):
        head = ordered_lines[idx]
        if head.in_table or head.role in {"header", "footer"}:
            merged.append(head)
            idx += 1
            continue
        group, nxt = [head], idx + 1
        while nxt < len(ordered_lines):
            cand = ordered_lines[nxt]
            if (
                cand.in_table or cand.role in {"header", "footer"}
                or cand.region_index != head.region_index or cand.column != head.column
                or vertical_overlap_ratio_coords(head.y0, head.y1, cand.y0, cand.y1) < 0.55
            ):
                break
            group.append(cand)
            nxt += 1
        if len(group) == 1:
            merged.append(head)
            idx = nxt
            continue
        group.sort(key=lambda x: x.x0)
        text = join_inline_fragments([(x.text, x.x0, x.x1) for x in group], max(body_font_size, head.median_font_size, 9.0))
        total_chars = sum(max(x.char_count, 1) for x in group)
        meds = [x.median_font_size for x in group if x.median_font_size > 0]
        x0, y0, x1, y1 = min(x.x0 for x in group), min(x.y0 for x in group), max(x.x1 for x in group), max(x.y1 for x in group)
        merged.append(_VisualLine(
            x0=x0, y0=y0, x1=x1, y1=y1, text=text, char_count=len(text),
            max_font_size=max(x.max_font_size for x in group),
            median_font_size=round(statistics.median(meds), 2) if meds else 0.0,
            bold_ratio=round(sum(x.bold_ratio * max(x.char_count, 1) for x in group) / max(total_chars, 1), 3),
            column=head.column, region_index=head.region_index,
            source_lines=[{"text": text, "bbox": [x0, y0, x1, y1]}],
        ))
        idx = nxt
    return merged


# ---------------------------------------------------------------------------
# Stage 5: Unified semantic role & heading classification
# ---------------------------------------------------------------------------


def cjk_ratio(text: str) -> float:
    vis = [ch for ch in text if not ch.isspace()]
    return sum(is_han(ch) for ch in vis) / len(vis) if vis else 0.0


def is_metadata_title_match(text: str, metadata_title: str | None) -> bool:
    if not metadata_title:
        return False
    a, b = normalize_title_for_match(text), normalize_title_for_match(metadata_title)
    if not a or not b or (len(a) < 16 and not (len(a) >= 4 and any(is_han(c) for c in a))):
        return False
    return (
        (a in b and len(a) >= len(b) * 0.55)
        or (b in a and len(b) >= len(a) * 0.55)
        or SequenceMatcher(None, a, b).ratio() >= 0.72
    )


def match_pdf_toc(text: str, *, page_num: int, toc_by_page: dict[int, list[tuple[int, str]]]) -> int | None:
    norm = normalize_title_for_match(text)
    if not toc_by_page or len(norm) < 3:
        return None
    for p in (page_num, page_num - 1, page_num + 1):
        for level, toc_norm in toc_by_page.get(p, ()):
            if norm == toc_norm or (
                len(norm) >= 8 and len(toc_norm) >= 8
                and ((norm in toc_norm and len(norm) >= len(toc_norm) * 0.75) or (toc_norm in norm and len(toc_norm) >= len(norm) * 0.75))
            ):
                return level
    return None


def violates_heading_guardrail(text: str, *, allow_trailing_comma: bool = False) -> bool:
    s = text.strip()
    if len(s) < 2 or _TOC_LEADER_RE.search(s):
        return True
    cjk_dom = cjk_ratio(s) >= 0.30
    if len(s) > (80 if cjk_dom else 145):
        return True
    if s.endswith(("：", ":")) and _BARE_STRUCTURAL_LABEL_RE.fullmatch(s):
        return False
    end_chars = tuple(c for c in _SENTENCE_END_CHARS if c not in {",", "，"}) if allow_trailing_comma else _SENTENCE_END_CHARS
    return (
        s.endswith(end_chars)
        or bool(_MID_SENTENCE_PUNCT_RE.search(s))
        or bool(_ENACTMENT_NOTE_RE.match(s) or _MEASURE_START_RE.match(s) or _BAD_LEGAL_REF_PREFIX_RE.match(s))
        or bool(_PROSE_CLAUSE_RE.search(s))
        or (("，" in s or "," in s) and len(s) >= (26 if cjk_dom else 55))
        or (("“" in s or "”" in s) and len(s) >= 24)
        or bool(_STANDALONE_ENUM_RE.fullmatch(s))
    )


def looks_like_math_line(ln: _VisualLine) -> bool:
    if ln.in_table or ln.role in {"header", "footer", "title", "caption", "heading"}:
        return False
    t = ln.text.strip()
    if not t or len(t) > 140 or _STANDALONE_ENUM_RE.fullmatch(t) or _MEASURE_START_RE.match(t):
        return False
    if len(re.findall(r"[A-Za-z]{3,}", t)) >= 3 or not _MATH_FRAGMENT_ALLOWED_RE.match(t):
        return False
    return (
        any(ch in t for ch in "=∑∏∫√∞∈∉≤≥≈≠±×÷")
        or bool(re.search(r"\b[A-Za-z]{1,4}\s*\([^)]{1,60}\)", t))
        or (len(t) <= 18 and alphabetic_ratio(t) <= 0.65 and any(ch in t for ch in "+-−<>|/_^()[]"))
        or (math_score(t) >= 0.05 and alphabetic_ratio(t) < 0.60)
    )


def classify_heading(
    ln: _VisualLine,
    *,
    page_num: int,
    body_font_size: float,
    toc_by_page: dict[int, list[tuple[int, str]]],
    isolated_vertical: bool,
    wrapped_into_body: bool,
) -> int | None:
    text = re.sub(r"[ \t\u3000]+", " ", ln.text.strip())
    if violates_heading_guardrail(text):
        return None
    if (toc_level := match_pdf_toc(text, page_num=page_num, toc_by_page=toc_by_page)) is not None:
        return toc_level
    if wrapped_into_body:
        return None

    is_larger = body_font_size > 0 and ln.max_font_size >= body_font_size * 1.15
    is_bold = ln.bold_ratio >= 0.70

    if (m := _CN_APPENDIX_RE.match(text)) and len((m.group(2) or "").strip()) <= 45:
        return 2
    if m := _CN_SECTION_RE.match(text):
        _, unit, raw_tail = m.groups()
        tail = (raw_tail or "").lstrip("：:、.．-— ").strip()
        if _BAD_LEGAL_TAIL_RE.match(tail):
            return None
        if unit == "条":
            return 4 if len(tail) <= 22 and not re.search(r"[，,。；;“”]", tail) else None
        return {"编": 2, "章": 2, "部分": 2, "节": 3}[unit] if len(tail) <= 40 else None
    if (m := _CN_PART_RE.match(text)) and len(m.group(2).strip()) <= 45:
        return 2
    if (m := _CN_OUTLINE_L1_RE.match(text)) and len(m.group(2).strip()) <= 36:
        return 2
    if (m := _CN_OUTLINE_L2_RE.match(text)) and len(m.group(2).strip()) <= 28 and (is_bold or is_larger or isolated_vertical):
        return 3
    if m := _EN_MAJOR_HEADING_RE.match(text):
        tail = m.group(3).strip()
        if len(tail) <= 80 and not re.match(r"^(?:of|to|in|for|is|are|shall|requires)\b", tail, re.IGNORECASE):
            return 2
    if m := _EN_SUB_HEADING_RE.match(text):
        kw, tail = m.group(1).lower(), m.group(3).strip()
        if re.match(r"^(?:of|to|in|for|is|are|was|were|shall|may|must|applies|requires|provides)\b", tail, re.IGNORECASE):
            return None
        if len(tail) <= 85 and (is_bold or is_larger or isolated_vertical or len(tail) <= 55):
            return 3 if kw in {"section", "subsection", "standard", "guideline"} else 4
    if compact_letters(text) in _SPECIAL_HEADINGS or text.replace(" ", "") in _SPECIAL_HEADINGS:
        return 2
    if m := _DECIMAL_HEADING_RE.match(text):
        num_str, tail = m.groups()
        if len(tail) <= 85 and alphabetic_ratio(tail) >= 0.45 and (is_han(tail[0]) or tail[0].isupper()) and (is_bold or is_larger or (len(tail) <= 50 and isolated_vertical)):
            return min(5, 1 + len(num_str.split(".")))
    if m := _SINGLE_NUM_HEADING_RE.match(text):
        tail = m.group(2)
        if len(tail) <= 55 and alphabetic_ratio(tail) >= 0.45 and (is_han(tail[0]) or tail[0].isupper()) and (is_bold or is_larger or (len(tail) <= 24 and isolated_vertical)):
            return 3
    if body_font_size > 0 and len(text) <= 85:
        if ln.max_font_size >= body_font_size * 1.38 or (is_larger and alphabetic_ratio(text) >= 0.40):
            return 2
        if is_bold and isolated_vertical and len(text) <= 72 and alphabetic_ratio(text) >= 0.45:
            return 3
    return None


def same_heading_style(a: _VisualLine, b: _VisualLine) -> bool:
    return (
        a.region_index == b.region_index and a.column == b.column
        and not a.in_table and not b.in_table
        and a.role not in {"header", "footer"} and b.role not in {"header", "footer"}
        and abs(a.max_font_size - b.max_font_size) <= 1.0
        and (a.bold_ratio >= 0.70) == (b.bold_ratio >= 0.70)
    )


def classify_page_lines(
    lines: list[_VisualLine], *, page_num: int, page_height: float, profile: _DocProfile, metadata_title: str | None
) -> None:
    body_font = max(profile.body_font_size, 9.0)
    gap_iso = max(body_font * 0.55, profile.median_line_gap * 1.45, 5.0)
    para_gap = max(body_font * 0.48, profile.median_line_gap * 1.40, 5.5)
    col_bounds = estimate_column_bounds(lines)

    for idx, ln in enumerate(lines):
        if ln.role in {"header", "footer"} or ln.in_table or not (text := ln.text.strip()):
            continue
        if _TOC_LEADER_RE.search(text):
            ln.is_toc_entry, ln.role = True, "body"
            continue

        if page_num == 1 and ln.center_y <= page_height * 0.52 and (
            is_metadata_title_match(text, metadata_title)
            or (idx > 0 and lines[idx - 1].role == "title" and abs(ln.max_font_size - lines[idx - 1].max_font_size) <= 1.2 and ln.y0 - lines[idx - 1].y1 <= max(body_font * 1.2, 16.0) and len(text) <= 80)
            or (profile.body_font_size > 0 and ln.max_font_size >= profile.body_font_size * 1.35 and not violates_heading_guardrail(text, allow_trailing_comma=True) and len(text) <= 95)
        ):
            ln.role = "title"
            continue

        if looks_like_caption(text):
            ln.role = "caption"
            continue

        styled = ln.bold_ratio >= 0.70 or ln.max_font_size >= body_font * 1.15
        rs = re_idx = idx
        if styled:
            while rs > 0 and same_heading_style(lines[rs - 1], ln) and lines[rs].y0 - lines[rs - 1].y1 <= para_gap * 1.35:
                rs -= 1
            while re_idx + 1 < len(lines) and same_heading_style(lines[re_idx + 1], ln) and lines[re_idx + 1].y0 - lines[re_idx].y1 <= para_gap * 1.35:
                re_idx += 1

        same_col = lambda other: other.region_index == ln.region_index and other.column == ln.column and other.role not in {"header", "footer"}  # noqa: E731
        prev_gap = lines[rs].y0 - lines[rs - 1].y1 if rs > 0 and same_col(lines[rs - 1]) else gap_iso + 1.0
        next_gap = lines[re_idx + 1].y0 - lines[re_idx].y1 if re_idx + 1 < len(lines) and same_col(lines[re_idx + 1]) else gap_iso + 1.0
        isolated = prev_gap >= gap_iso or next_gap >= gap_iso

        wrapped = False
        if ln.max_font_size < body_font * 1.12 and ln.bold_ratio < 0.65:
            col_l, col_r = col_bounds.get((ln.region_index, ln.column), (ln.x0, ln.x1))
            reaches_r = ln.x0 <= col_l + body_font * 3.0 and ln.x1 >= col_r - max(body_font * 1.8, 18.0)
            if reaches_r and idx + 1 < len(lines):
                nxt = lines[idx + 1]
                wrapped = (
                    not nxt.in_table and same_col(nxt) and nxt.max_font_size < body_font * 1.12 and nxt.bold_ratio < 0.65
                    and nxt.y0 - ln.y1 <= para_gap and nxt.x0 <= col_l + max(body_font * 0.9, 10.0)
                    and not _LIST_ITEM_START_RE.match(nxt.text) and not starts_new_structural_heading(nxt.text)
                )
            elif reaches_r and idx + 1 == len(lines) and ln.y1 >= page_height * 0.72:
                wrapped = True

        level = classify_heading(ln, page_num=page_num, body_font_size=profile.body_font_size, toc_by_page=profile.toc_by_page, isolated_vertical=isolated, wrapped_into_body=wrapped)
        if level is not None:
            ln.role, ln.section_level = "heading", level
            if ln.text.endswith(("：", ":")) and _BARE_STRUCTURAL_LABEL_RE.fullmatch(ln.text):
                ln.text = ln.text.rstrip("：:").strip()
                ln.char_count = len(ln.text)
        elif looks_like_math_line(ln):
            ln.role = "equation"
        else:
            ln.role = "body"


# ---------------------------------------------------------------------------
# Stage 6: Paragraph reflow, multi-line heading merge & cross-page links
# ---------------------------------------------------------------------------


def join_wrapped_lines(lines: list[str]) -> str:
    out = ""
    for raw in lines:
        item = raw.strip()
        if not item:
            continue
        if not out:
            out = item
        elif out.endswith("-") and len(out) >= 2 and out[-2].isalpha() and item[0].islower():
            out = out[:-1] + item
        elif _tight_join_pair(out[-1], item[0], include_emdash=True):
            out += item
        else:
            out += " " + item
    return out


def starts_new_structural_heading(text: str) -> bool:
    s = text.strip()
    return any(p.match(s) for p in (_CN_SECTION_RE, _CN_PART_RE, _CN_APPENDIX_RE, _CN_OUTLINE_L1_RE, _EN_MAJOR_HEADING_RE, _EN_SUB_HEADING_RE, _DECIMAL_HEADING_RE, _SINGLE_NUM_HEADING_RE))


def lines_to_block(
    lines: list[_VisualLine], *, block_index: int, role: str, section_level: int | None = None, join_with_newline: bool = False
) -> TextBlock:
    text = normalize_text("\n".join(ln.text for ln in lines) if join_with_newline else join_wrapped_lines([ln.text for ln in lines]))
    total_chars = sum(max(ln.char_count, 1) for ln in lines)
    meds = [ln.median_font_size for ln in lines if ln.median_font_size > 0]
    return TextBlock(
        block_index=block_index,
        x0=round(min(ln.x0 for ln in lines), 2), y0=round(min(ln.y0 for ln in lines), 2),
        x1=round(max(ln.x1 for ln in lines), 2), y1=round(max(ln.y1 for ln in lines), 2),
        text=text, char_count=len(text),
        max_font_size=round(max(ln.max_font_size for ln in lines), 2),
        median_font_size=round(statistics.median(meds), 2) if meds else 0.0,
        bold_ratio=round(sum(ln.bold_ratio * max(ln.char_count, 1) for ln in lines) / max(total_chars, 1), 3),
        role=role, column=lines[0].column, region_index=lines[0].region_index,
        source_lines=[e for ln in lines for e in ln.source_lines], section_level=section_level,
    )


def estimate_column_bounds(lines: list[_VisualLine]) -> dict[tuple[int, str], tuple[float, float]]:
    buckets: dict[tuple[int, str], list[_VisualLine]] = {}
    for ln in lines:
        if ln.role == "body" and not ln.in_table and not ln.is_toc_entry and ln.char_count >= 12:
            buckets.setdefault((ln.region_index, ln.column), []).append(ln)
    bounds: dict[tuple[int, str], tuple[float, float]] = {}
    for key, group in buckets.items():
        x0s, x1s = sorted(ln.x0 for ln in group), sorted(ln.x1 for ln in group)
        bounds[key] = (x0s[max(0, int(len(x0s) * 0.20))], x1s[min(len(x1s) - 1, int(len(x1s) * 0.85))])
    return bounds


def reflow_page_blocks(ordered_lines: list[_VisualLine], *, profile: _DocProfile) -> list[TextBlock]:
    if not ordered_lines:
        return []
    body_font = max(profile.body_font_size, 9.0)
    para_gap = max(body_font * 0.48, profile.median_line_gap * 1.40, 5.5)
    head_gap = max(body_font * 0.90, profile.median_line_gap * 1.60, 8.0)
    math_gap = max(body_font * 0.85, 4.0)
    col_bounds = estimate_column_bounds(ordered_lines)
    blocks: list[TextBlock] = []
    idx = 0

    def emit(group: list[_VisualLine], role: str, level: int | None = None, newline: bool = False) -> None:
        blocks.append(lines_to_block(group, block_index=len(blocks), role=role, section_level=level, join_with_newline=newline))

    while idx < len(ordered_lines):
        cur = ordered_lines[idx]
        if cur.role in {"header", "footer"}:
            idx += 1
            continue
        if cur.in_table:
            emit([cur], "body")
            idx += 1
            continue

        group, nxt = [cur], idx + 1
        same_slot = lambda c: c.region_index == cur.region_index and c.column == cur.column  # noqa: E731

        if cur.role in {"title", "heading"}:
            while nxt < len(ordered_lines):
                cand = ordered_lines[nxt]
                if cand.in_table or not same_slot(cand) or cand.y0 - group[-1].y1 > head_gap or starts_new_structural_heading(cand.text) or sum(x.char_count for x in group) + cand.char_count > 140:
                    break
                if cand.role == cur.role and cand.section_level == cur.section_level and abs(cand.max_font_size - cur.max_font_size) <= 1.5:
                    group.append(cand)
                    nxt += 1
                    continue
                joined = " ".join(x.text for x in group).strip()
                is_bare = cur.role == "heading" and bool(_BARE_STRUCTURAL_LABEL_RE.fullmatch(joined))
                is_allcaps = cur.role == "heading" and joined.isupper() and cand.text.isupper() and len(cand.text) <= 65
                is_cn_wrap = (
                    cur.role == "heading" and cur.section_level in {2, 3} and len(group) == 1
                    and cjk_ratio(joined) >= 0.5 and len(cand.text) <= 18
                    and not re.search(r"[。！？!?；;，,：:]", cand.text) and cand.x0 > cur.x0 + body_font * 1.5
                )
                if cand.role == "body" and not cand.is_toc_entry and (is_bare or is_allcaps or is_cn_wrap) and not violates_heading_guardrail(cand.text) and not _LIST_ITEM_START_RE.match(cand.text) and len(cand.text) <= 85:
                    group.append(_VisualLine(**{**cand.__dict__, "text": f"- {cand.text}"}) if is_bare and len(group) == 1 else cand)
                    nxt += 1
                    if not is_allcaps:
                        break
                else:
                    break
            emit(group, cur.role, cur.section_level)
        elif cur.role == "caption":
            while nxt < len(ordered_lines):
                cand = ordered_lines[nxt]
                if cand.in_table or cand.role != "body" or not same_slot(cand) or cand.y0 - group[-1].y1 > para_gap * 0.85 or abs(cand.median_font_size - cur.median_font_size) > 1.2 or _LIST_ITEM_START_RE.match(cand.text) or sum(x.char_count for x in group) + cand.char_count > 420:
                    break
                group.append(cand)
                nxt += 1
            emit(group, "caption")
        elif cur.role == "equation":
            while nxt < len(ordered_lines):
                cand = ordered_lines[nxt]
                if cand.in_table or cand.role != "equation" or not same_slot(cand) or cand.y0 - group[-1].y1 > math_gap:
                    break
                group.append(cand)
                nxt += 1
            emit(group, "equation", newline=True)
        elif cur.is_toc_entry:
            while nxt < len(ordered_lines) and ordered_lines[nxt].is_toc_entry and same_slot(ordered_lines[nxt]):
                group.append(ordered_lines[nxt])
                nxt += 1
            emit(group, "body", newline=True)
        else:
            col_l, col_r = col_bounds.get((cur.region_index, cur.column), (cur.x0, cur.x1))
            col_w = max(col_r - col_l, body_font * 8.0)
            while nxt < len(ordered_lines):
                cand, prev = ordered_lines[nxt], group[-1]
                vgap = cand.y0 - prev.y1
                if cand.in_table or cand.role != "body" or cand.is_toc_entry or not same_slot(cand) or vgap > para_gap or vgap < -body_font * 0.6:
                    break
                if _LIST_ITEM_START_RE.match(cand.text) and not _STANDALONE_ENUM_RE.fullmatch(prev.text.strip()):
                    break
                if re.search(r"[。！？!?；;：:.]\s*$", prev.text) and (prev.x1 < col_r - max(body_font * 2.2, col_w * 0.14) or cand.x0 - col_l >= max(body_font * 1.15, 14.0)):
                    break
                group.append(cand)
                nxt += 1
            emit(group, "body")
        idx = nxt
    return blocks


def mark_cross_page_continuations(pages: list[ParsedPage]) -> None:
    for before, after in pairwise(pages):
        if not (before.route.startswith("pymupdf") and after.route.startswith("pymupdf")):
            continue
        prev = next((b for b in reversed(before.blocks) if b.role not in {"header", "footer"}), None)
        curr = next((b for b in after.blocks if b.role not in {"header", "footer"}), None)
        if not prev or not curr or prev.role != "body" or curr.role != "body":
            continue
        if any(block_is_inside_table(prev, t) for t in before.native_tables) or any(block_is_inside_table(curr, t) for t in after.native_tables):
            continue
        if prev.y1 < before.height * 0.62 or curr.y0 > after.height * 0.38:
            continue
        if re.search(r"[。；;！？!?：:.]\s*$", prev.text) or _LIST_ITEM_START_RE.match(curr.text):
            continue
        curr.continued_from_previous_page = True


# ---------------------------------------------------------------------------
# Stage 7: Quality evaluation, routing, asset export & serialization
# ---------------------------------------------------------------------------


def evaluate_quality(*, text: str, block_count: int, image_count: int, image_area_ratio: float, min_text_chars: int) -> PageQuality:
    tlen = len(text)
    printable = sum(ch.isprintable() or ch in "\n\t" for ch in text) / tlen if tlen else 0.0
    repl = replacement_ratio(text)
    if tlen == 0:
        status, is_scan = ("likely_scanned", True) if image_count > 0 and image_area_ratio >= 0.05 else ("low_text", False)
    elif repl >= 0.02:
        status, is_scan = "suspicious", False
    elif tlen < min_text_chars:
        status, is_scan = ("likely_scanned", True) if image_count > 0 and image_area_ratio >= 0.20 else ("low_text", False)
    else:
        status, is_scan = "ok", False
    return PageQuality(status, tlen, block_count, image_count, image_area_ratio, round(printable, 4), round(repl, 4), is_scan)


def evaluate_page_complexity(page: ParsedPage, *, detected_table_count: int | None = None) -> tuple[int, list[str]]:
    score, reasons = 0, []
    if page.layout in {"two_column", "mixed"}:
        score += 1
        reasons.append(page.layout)
    ir = page.quality.image_area_ratio
    if ir >= 0.35:
        score += 1
        reasons.append("high_image_ratio")
    if ir >= 0.55:
        score += 1
        reasons.append("image_dominant")
    if page.quality.image_count >= 3:
        score += 1
        reasons.append(f"images={page.quality.image_count}")
    if len(page.regions) >= 4:
        score += 1
        reasons.append(f"regions={len(page.regions)}")
    tables = detected_table_count if detected_table_count is not None else len(page.native_tables)
    if tables > 0:
        score += 2
        reasons.append(f"tables={tables}")
    eqs = sum(1 for b in page.blocks if b.role == "equation")
    if eqs >= 2:
        score += 2
        reasons.append(f"equations={eqs}")
    elif eqs == 1:
        score += 1
        reasons.append("equation=1")
    if page.quality.status == "suspicious":
        score += 1
        reasons.append("suspicious_text_layer")
    return score, reasons


def decide_page_route(config: ParserConfig, page: ParsedPage, *, detected_table_count: int) -> None:
    nt = page.native_tables
    complexity, reasons = evaluate_page_complexity(page, detected_table_count=detected_table_count)
    if nt:
        reasons.append(f"native_tables={len(nt)}")
    failed = max(0, detected_table_count - len(nt))
    if failed:
        reasons.append(f"table_structure_failed={failed}")

    native_ok = len((page.text or "").strip()) >= config.min_text_chars and page.quality.status != "suspicious"
    if native_ok:
        if detected_table_count > 0:
            if failed:
                (logger.warning if nt else logger.debug)("表格检测到但部分结构化失败，保留 PyMuPDF 原始文本 | page=%s | detected=%s | structured=%s", page.page_num, detected_table_count, len(nt))
                route, extra = ("pymupdf_table_fallback" if nt else "pymupdf_fallback"), ["keep_native_text"]
            else:
                route, extra = "pymupdf_table", ["native_table_structure_ok"]
        else:
            route, extra = "pymupdf", (["complex_native_kept_pymupdf"] if complexity >= 5 else [])
    else:
        q = page.quality
        scanned = q.is_scanned or (q.text_length < config.min_text_chars and q.image_count > 0 and q.image_area_ratio >= 0.60)
        if not scanned:
            route, extra = ("pymupdf_table_fallback" if nt else "pymupdf"), ["low_text_not_scanned"]
        else:
            page.error = "扫描页没有可靠的文本层，已保留原图及可提取的原生文本。"
            logger.warning("扫描页保留原图 | page=%s", page.page_num)
            route, extra = ("pymupdf_fallback" if page.text.strip() else "scanned"), ["scanned", "image_text_not_extracted"]
    page.route, page.complexity_score, page.route_reasons = route, complexity, [*reasons, *extra]


def parse_pdf(pdf_path: str | Path, *, min_text_chars: int = 40, extract_tables: bool = True) -> ParsedDocument:
    """Parse a PDF using the unified visual-line, table-aware, guardrail-driven pipeline."""
    t0 = perf_counter()
    path = Path(pdf_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"PDF 不存在: {path}")
    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise ValueError(f"不是有效 PDF 文件: {path}")

    file_hash = sha256_file(path)
    config = ParserConfig(min_text_chars=min_text_chars)
    logger.info("开始解析: %s", path)

    try:
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                raise RuntimeError("PDF 已加密，暂不处理加密 PDF。")
            metadata, toc_by_page = extract_metadata(pdf), extract_toc_index(pdf)
            raw_by_page: list[list[_VisualLine]] = []
            page_sizes: list[tuple[float, float]] = []
            img_stats: list[tuple[int, float]] = []
            tables_by_page: list[tuple[list[NativeTable], int]] = []

            for page in pdf:
                try:
                    lines = extract_raw_lines(page)
                except Exception:
                    logger.exception("提取文本行失败: page=%s", page.number + 1)
                    lines = []
                tables, detected_count = [], 0
                if extract_tables:
                    try:
                        tables, detected_count = extract_native_tables(page)
                        tag_table_lines(lines, tables)
                    except Exception:
                        logger.exception("提取原生表格失败: page=%s", page.number + 1)
                raw_by_page.append(lines)
                unrotated = page.rect * page.derotation_matrix
                page_sizes.append((float(unrotated.width), float(unrotated.height)))
                img_stats.append(image_stats(page))
                tables_by_page.append((tables, detected_count))

            page_heights = [h for _, h in page_sizes]
            body_font, median_gap = estimate_body_metrics(raw_by_page, page_heights)
            repeated_chrome = detect_repeated_chrome(raw_by_page, page_heights)
            profile = _DocProfile(body_font, median_gap, repeated_chrome, toc_by_page)
            meta_title = metadata.get("title") or metadata.get("raw_title")

            parsed_pages: list[ParsedPage] = []
            for idx, lines in enumerate(raw_by_page):
                pnum = idx + 1
                width, height = page_sizes[idx]
                img_cnt, img_ratio = img_stats[idx]
                native_tables, det_cnt = tables_by_page[idx]
                try:
                    mark_chrome_lines(lines, page_height=height, body_font_size=body_font, repeated_chrome=repeated_chrome, metadata_title=meta_title)
                    ordered: list[_VisualLine] = []
                    regions: list[LayoutRegion] = []
                    layouts_seen: set[str] = set()
                    for r_idx, r_lines in enumerate(segment_vertical_regions(lines, body_font_size=body_font)):
                        gutter, gsrc = infer_region_gutter(r_lines, page_width=width, image_area_ratio=img_ratio)
                        rlayout = "two_column" if gutter else "single_column"
                        layouts_seen.add(rlayout)
                        ordered.extend(assign_and_order_region_lines(r_lines, gutter=gutter, region_index=r_idx))
                        regions.append(LayoutRegion(
                            r_idx, round(min(x.y0 for x in r_lines), 2), round(max(x.y1 for x in r_lines), 2),
                            rlayout, round(gutter[0], 2) if gutter else None, round(gutter[1], 2) if gutter else None, gsrc, len(r_lines),
                        ))
                    page_layout = "single_column" if not layouts_seen or layouts_seen == {"single_column"} else ("two_column" if layouts_seen == {"two_column"} else "mixed")
                    vlines = merge_same_baseline_lines(ordered, body_font_size=body_font)
                    classify_page_lines(vlines, page_num=pnum, page_height=height, profile=profile, metadata_title=meta_title)
                    blocks = reflow_page_blocks(vlines, profile=profile)
                    text = normalize_text("\n\n".join(b.text for b in blocks if b.text.strip()))
                    quality = evaluate_quality(text=text, block_count=len(blocks), image_count=img_cnt, image_area_ratio=img_ratio, min_text_chars=min_text_chars)
                    parsed_page = ParsedPage(pnum, round(width, 2), round(height, 2), page_layout, text, blocks, regions, quality, native_tables=native_tables)
                    decide_page_route(config, parsed_page, detected_table_count=det_cnt)
                    parsed_pages.append(parsed_page)
                except Exception as exc:
                    logger.exception("页面后处理失败: page=%s", pnum)
                    parsed_pages.append(ParsedPage(
                        pnum, round(width, 2), round(height, 2), "unknown", "", [], [],
                        PageQuality("error", 0, 0, img_cnt, img_ratio, 0.0, 0.0, False), error=str(exc), route="failed",
                    ))

            mark_cross_page_continuations(parsed_pages)
            result = ParsedDocument(
                PARSER_VERSION, path.name, str(path), path.stat().st_size, file_hash, len(pdf),
                metadata, parsed_pages, body_font, sorted(repeated_chrome),
            )
    except pymupdf.FileDataError as exc:
        raise RuntimeError(f"PDF 文件损坏或格式异常: {path}") from exc

    logger.info(
        "原生解析完成 | file=%s | pages=%s | tables=%s | 扫描候选=%s | elapsed=%.3fs",
        result.file_name, result.page_count, sum(len(p.native_tables) for p in result.pages),
        result.scanned_page_count, perf_counter() - t0,
    )
    return result


# ---------------------------------------------------------------------------
# Markdown, JSON & Equation Asset Export
# ---------------------------------------------------------------------------


def yaml_escape(value: Any) -> str:
    return str(value or "").replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").strip()


def format_native_block_markdown(block: TextBlock) -> str:
    text = (block.text or "").strip()
    role = block.role or "body"
    if not text or role in {"header", "footer"}:
        return ""
    if role == "title":
        return f"## {text}"
    if role == "heading":
        return f"{'#' * max(2, min(6, (block.section_level or 2) + 1))} {text}"
    return f"*{text}*" if role == "caption" else text


def native_page_to_markdown(page: ParsedPage) -> str:
    parts: list[str] = []
    emitted: set[int] = set()
    insertions = asset_insertions(page)
    for idx, block in enumerate(page.blocks):
        parts.extend(image_markdown(a) for a in insertions.get(idx, []))
        if matching := [t for t in page.native_tables if block_is_inside_table(block, t)]:
            for t in sorted(matching, key=lambda x: x.table_index):
                if t.table_index not in emitted:
                    parts.append(t.markdown)
                    emitted.add(t.table_index)
            continue
        if rendered := format_native_block_markdown(block):
            parts.append(rendered)
    parts.extend(image_markdown(a) for a in insertions.get(len(page.blocks), []))
    if not page.blocks and page.text:
        parts.append(page.text.strip())
    for t in sorted(page.native_tables, key=lambda x: (x.bbox[1], x.bbox[0])):
        if t.table_index not in emitted:
            parts.append(t.markdown)
    return "\n\n".join(p for p in parts if p.strip()).strip() or (page.text or "").strip()


def save_markdown(document: ParsedDocument, output_path: str | Path) -> None:
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = document.metadata or {}
    title = meta.get("title") or Path(document.file_name).stem
    parts = [
        "---",
        f'title: "{yaml_escape(title)}"',
        f'source_file: "{yaml_escape(document.file_name)}"',
        f'author: "{yaml_escape(meta.get("author") or "")}"',
        f"page_count: {document.page_count}",
        f'parser_version: "{yaml_escape(document.parser_version)}"',
        "---", "", f"# {title}", "",
    ]
    for page in document.pages:
        reasons = ",".join(page.route_reasons).replace("--", "-")
        scans = [a for a in page.image_assets if a.kind == "scan"]
        scan_note = f"; image={scans[0].image_path}" if scans else ""
        parts.extend([f"<!-- page={page.page_num}; route={page.route}; complexity={page.complexity_score}; reasons={reasons}{scan_note} -->", ""])
        if page.error:
            parts.append(f"<!-- extraction_error: {page.error.replace('--', '-').replace(chr(10), ' ')} -->")
        if page.route in {"pymupdf", "pymupdf_fallback", "pymupdf_table", "pymupdf_table_fallback"}:
            content = native_page_to_markdown(page)
        else:
            other = [image_markdown(a) for a in page.image_assets if a.display_in_markdown and a.kind not in {"scan", "scan_source"}]
            content = "\n\n".join([(page.text or "").strip(), *other]).strip()
        if content:
            parts.extend([content, ""])
        for a in scans:
            parts.extend([image_markdown(a), ""])
    path.write_text("\n".join(parts).strip() + "\n", encoding="utf-8")
    logger.info("Markdown 已保存: %s", path)


def export_equation_sources(document: ParsedDocument, output_markdown: str | Path, *, dpi: int = 220) -> None:
    if not any(b.role == "equation" for p in document.pages if p.route.startswith("pymupdf") for b in p.blocks):
        return
    assets_dir = Path(output_markdown).resolve().parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(document.file_path) as pdf:
        for parsed in document.pages:
            if not parsed.route.startswith("pymupdf"):
                continue
            pdf_page = pdf[parsed.page_num - 1]
            unrot = pdf_page.rect * pdf_page.derotation_matrix
            for block in parsed.blocks:
                if block.role != "equation" or any(block_is_inside_table(block, t) for t in parsed.native_tables):
                    continue
                if "\n" not in block.text and not any(c in block.text for c in "∑∫′ˆ"):
                    continue
                rect = pymupdf.Rect(block.x0 - 2, block.y0 - 2, block.x1 + 2, block.y1 + 2)
                if rect.height > parsed.height * 0.25 or len(re.findall(r"[A-Za-z]{3,}", block.text)) >= 3:
                    continue
                rect &= unrot
                name = f"page_{parsed.page_num:03d}_equation_{block.block_index:03d}.png"
                asset = ImageAsset(
                    parsed.page_num, max((a.image_index for a in parsed.image_assets), default=0) + 1,
                    tuple(rect), f"assets/{name}", caption="公式原图（结构以原图为准）",
                    caption_block_index=block.block_index, kind="equation", extraction_method="rendered_equation",
                )
                try:
                    pix = pdf_page.get_pixmap(dpi=dpi, clip=rect * pdf_page.rotation_matrix, alpha=False)
                    pix.save(assets_dir / name)
                    asset.width, asset.height = pix.width, pix.height
                    parsed.image_assets.append(asset)
                except Exception:
                    logger.exception("公式原图导出失败 | page=%s", parsed.page_num)


def save_json(document: ParsedDocument, output_path: str | Path) -> None:
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("JSON 已保存: %s", path)


def process_pdf(
    pdf_path: str | Path,
    output_markdown: str | Path,
    *,
    config: ParserConfig | None = None,
    save_json_path: str | Path | None = None,
) -> ParsedDocument:
    path = Path(pdf_path).expanduser().resolve()
    t0, config = perf_counter(), config or ParserConfig()
    doc = parse_pdf(path, min_text_chars=config.min_text_chars, extract_tables=True)
    export_document_assets(doc, output_markdown, scan_dpi=config.asset_dpi)
    export_equation_sources(doc, output_markdown, dpi=config.asset_dpi)
    save_markdown(doc, output_markdown)
    colocated = Path(output_markdown).with_suffix(".json")
    save_json(doc, colocated)
    if save_json_path is not None and Path(save_json_path).resolve() != colocated.resolve():
        save_json(doc, save_json_path)
    logger.info("智能 PDF 处理完成 | file=%s | elapsed=%.3fs", path.name, perf_counter() - t0)
    return doc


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
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    in_resolved = Path(input_path).expanduser().resolve()
    in_root = in_resolved if in_resolved.is_dir() else in_resolved.parent
    json_root = Path(json_dir).expanduser().resolve() if json_dir is not None else None
    if json_root is not None:
        json_root.mkdir(parents=True, exist_ok=True)

    config, docs, failures = config or ParserConfig(), [], []
    for idx, pdf_path in enumerate(pdfs, start=1):
        logger.info("[%s/%s] %s", idx, len(pdfs), pdf_path.name)
        rel = pdf_path.relative_to(in_root) if in_resolved.is_dir() else Path(pdf_path.name)
        md_path = out_root / rel.parent / rel.stem / f"{rel.stem}.md"
        j_path = (json_root / rel).with_suffix(".json") if json_root is not None else None
        try:
            docs.append(process_pdf(pdf_path, md_path, config=config, save_json_path=j_path))
        except Exception:
            failures.append(pdf_path.name)
            logger.exception("PDF 处理失败: %s", pdf_path)
    if failures:
        raise RuntimeError(f"{len(failures)}/{len(pdfs)} 个 PDF 处理失败：{'、'.join(failures)}；已成功输出的文件保留，请修复失败文件后重试。")
    return docs


def main() -> None:
    from ..config.logging import configure_logging
    from ..config.settings import DATA_DIR

    parser = argparse.ArgumentParser(description="Maritime-RAG Native PDF Parser: PyMuPDF -> Markdown + assets")
    parser.add_argument("input", nargs="?", default=str(DATA_DIR / "pdfs"), help="PDF 文件或 PDF 目录；省略时使用 data/pdfs")
    parser.add_argument("--output-dir", default=str(DATA_DIR / "markdown"), help="输出根目录；默认 data/markdown")
    parser.add_argument("--json-dir", default=None, help="可选：额外保存 JSON 的目录")
    args = parser.parse_args()
    configure_logging()
    t0 = perf_counter()
    docs = process_pdf_batch(args.input, args.output_dir, config=ParserConfig(), json_dir=args.json_dir)
    logger.info("全部完成 | documents=%s | elapsed=%.3fs", len(docs), perf_counter() - t0)


if __name__ == "__main__":
    main()
