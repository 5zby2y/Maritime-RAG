"""Native PDF image/vector figure export and ruled/borderless table extraction."""

from __future__ import annotations

import logging
import re
from bisect import bisect_right
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import pymupdf

from .models import (
    ImageAsset,
    NativeTable,
    looks_like_figure_caption,
    looks_like_table_caption,
)

image_logger = logging.getLogger("maritime_rag.image_assets")
table_logger = logging.getLogger("maritime_rag.native_tables")

_MULTI_SPACE_RE = re.compile(r"[ \t\u00A0\u3000]+")


def _unrotated_page_rect(page: pymupdf.Page) -> pymupdf.Rect:
    return page.rect * page.derotation_matrix


def _dedupe_sorted(values: list[float], min_gap: float) -> list[float]:
    out: list[float] = []
    for v in sorted(values):
        if not out or v - out[-1] > min_gap:
            out.append(v)
    return out


@dataclass
class TableLines:
    """Physical top/header/bottom horizontal rule bounds for a ruled table."""

    rect: pymupdf.Rect
    header_bottom: float


# ---------------------------------------------------------------------------
# 1. Image, Vector Figure & Complete-Figure Export
# ---------------------------------------------------------------------------


def block_rect(block: Any) -> pymupdf.Rect:
    return pymupdf.Rect(block.x0, block.y0, block.x1, block.y1)


def horizontal_overlap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) / max(1.0, min(a.width, b.width))


def associate_captions(assets: list[ImageAsset], blocks: list[Any]) -> None:
    captions = [b for b in blocks if looks_like_figure_caption(b.text)]
    for asset in assets:
        rect = pymupdf.Rect(asset.bbox)
        cands = sorted(
            (b for b in captions if -3 <= b.y0 - rect.y1 <= 80 and horizontal_overlap(rect, block_rect(b)) >= 0.25),
            key=lambda b: (max(0, b.y0 - rect.y1), abs(b.center_x - (rect.x0 + rect.x1) / 2)),
        )
        for cap in cands:
            blocked = any(
                b is not cap and b.role not in {"header", "footer"}
                and b.y0 >= rect.y1 + 2 and b.y1 <= cap.y0 - 2
                and horizontal_overlap(rect, block_rect(b)) >= 0.5
                for b in blocks
            )
            if not blocked:
                asset.caption, asset.caption_block_index, asset.kind, cap.role = cap.text.strip(), cap.block_index, "figure", "caption"
                break

    for _ in range(len(assets)):
        changed = False
        for asset in assets:
            if asset.caption:
                continue
            rect = pymupdf.Rect(asset.bbox)
            neighbors = [
                o for o in assets
                if o.caption and -2 <= o.bbox[1] - rect.y1 <= 4 and horizontal_overlap(rect, pymupdf.Rect(o.bbox)) >= 0.9
            ]
            if neighbors:
                nb = min(neighbors, key=lambda a: abs(a.bbox[1] - rect.y1))
                asset.caption, asset.caption_block_index, asset.kind = nb.caption, nb.caption_block_index, "figure"
                changed = True
        if not changed:
            break


def image_markdown(asset: ImageAsset) -> str:
    if asset.error:
        return f"<!-- image_export_error: {asset.error.replace('--', '-').replace(chr(10), ' ')} -->"
    label = f"第 {asset.page_num} 页扫描原图" if asset.kind == "scan" else (asset.caption or f"第 {asset.page_num} 页图片 {asset.image_index}")
    label = label.replace("\n", " ").replace("[", "\\[").replace("]", "\\]")
    return f"![{label}]({asset.image_path})"


def asset_insertions(page: Any) -> dict[int, list[ImageAsset]]:
    """Anchor displayable figures to ordered blocks without re-sorting multi-column prose."""
    insertions: dict[int, list[ImageAsset]] = {}
    for asset in page.image_assets:
        if not asset.display_in_markdown or asset.kind in {"scan", "scan_source"}:
            continue
        anchor = next((i for i, b in enumerate(page.blocks) if b.block_index == asset.caption_block_index), None)
        if anchor is None:
            rect = pymupdf.Rect(asset.bbox)
            aligned = [
                (i, b) for i, b in enumerate(page.blocks)
                if b.role not in {"header", "footer"} and horizontal_overlap(rect, block_rect(b)) >= 0.25
            ]
            following = [(i, b) for i, b in aligned if b.y0 >= rect.y1 - 2]
            if following:
                anchor = min(following, key=lambda x: (x[1].y0, abs(x[1].center_x - (rect.x0 + rect.x1) / 2)))[0]
            else:
                preceding = [(i, b) for i, b in aligned if b.y1 <= rect.y0 + 2]
                anchor = max(preceding, key=lambda x: x[1].y1)[0] + 1 if preceding else len(page.blocks)
        insertions.setdefault(anchor, []).append(asset)
    for group in insertions.values():
        group.sort(key=lambda a: (a.bbox[1], a.bbox[0], a.image_index))
    return insertions


def export_complete_figures(page: pymupdf.Page, parsed: Any, assets_dir: Path) -> None:
    """Compose tiled image fragments sharing a caption into one figure."""
    groups: dict[int, list[ImageAsset]] = {}
    for asset in parsed.image_assets:
        if asset.caption_block_index is not None and asset.kind == "figure":
            groups.setdefault(asset.caption_block_index, []).append(asset)
    for fig_idx, group in enumerate(groups.values(), start=1):
        if len(group) < 2 or any(a.error for a in group):
            continue
        bounds = pymupdf.Rect(group[0].bbox)
        for a in group[1:]:
            bounds |= pymupdf.Rect(a.bbox)
        scale = min(max(max(max(a.width / max(pymupdf.Rect(a.bbox).width, 1), a.height / max(pymupdf.Rect(a.bbox).height, 1)) for a in group), 1), 600 / 72)
        name = f"page_{parsed.page_num:03d}_fig_{fig_idx:02d}.png"
        merged = ImageAsset(
            parsed.page_num,
            max(a.image_index for a in parsed.image_assets) + 1,
            tuple(bounds),
            f"assets/{name}",
            caption=group[0].caption,
            caption_block_index=group[0].caption_block_index,
            kind="figure",
            extraction_method="rendered_complete_figure",
            source_components=[{"xref": a.xref, "bbox": a.bbox, "width": a.width, "height": a.height, "transform": a.transform} for a in group],
        )
        try:
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=bounds * page.rotation_matrix, alpha=False)
            pixmap.save(assets_dir / name)
            merged.width, merged.height = pixmap.width, pixmap.height
            verified = pymupdf.Pixmap(assets_dir / name)
            if (verified.width, verified.height) != (merged.width, merged.height) or verified.width <= 0 or verified.height <= 0:
                raise ValueError("完整图尺寸验证失败")
            if any(not bounds.contains(pymupdf.Rect(a.bbox)) for a in group):
                raise ValueError("完整图未覆盖全部分片")
        except Exception:
            (assets_dir / name).unlink(missing_ok=True)
            image_logger.exception("完整图导出失败，保留原始分片链接 | page=%s", parsed.page_num)
            continue

        parsed.image_assets.append(merged)
        for a in group:
            target = (assets_dir.parent / a.image_path).resolve()
            if target.parent != assets_dir.resolve():
                raise ValueError("分片清理路径超出 assets 目录")
            try:
                target.unlink(missing_ok=True)
            except OSError:
                image_logger.exception("冗余分片清理失败 | page=%s | image=%s", parsed.page_num, a.image_path)
            if not (assets_dir.parent / a.image_path).is_file():
                parsed.image_assets.remove(a)
            else:
                a.display_in_markdown = False
        image_logger.info("图片分片已恢复完整图 | page=%s | pieces=%s | image=%s", parsed.page_num, len(group), merged.image_path)


def export_vector_figures(page: pymupdf.Page, parsed: Any, assets_dir: Path, dpi: int) -> None:
    """Rasterize caption-anchored vector drawing clusters absent from get_image_info."""
    matched_caps = {a.caption_block_index for a in parsed.image_assets}
    unmatched = [b for b in parsed.blocks if looks_like_figure_caption(b.text) and b.block_index not in matched_caps]
    if not unmatched:
        return
    drawings = [pymupdf.Rect(d["rect"]) for d in page.get_drawings()]
    for cap in unmatched:
        x0, x1 = (0.0, parsed.width / 2) if cap.column == "left" else ((parsed.width / 2, parsed.width) if cap.column == "right" else (0.0, parsed.width))
        cands = [
            r for r in drawings
            if r.x0 >= x0 - 4 and r.x1 <= x1 + 4
            and cap.y0 - parsed.height * 0.7 <= r.y0 <= r.y1 <= cap.y0 + 1
            and (r.height > 1 or r.width < (x1 - x0) * 0.75)
        ]
        seeds = [r for r in cands if 0 <= cap.y0 - r.y1 <= 40 and horizontal_overlap(r, block_rect(cap)) >= 0.25 and r.width >= 20 and r.height >= 10]
        if not seeds:
            continue
        bounds = pymupdf.Rect(max(seeds, key=lambda r: r.y1))
        group, remaining = [], cands[:]
        while remaining:
            grown = False
            for r in remaining[:]:
                padded = pymupdf.Rect(bounds.x0 - 16, bounds.y0 - 16, bounds.x1 + 16, bounds.y1 + 16)
                if not (padded & pymupdf.Rect(r.x0 - 0.5, r.y0 - 0.5, r.x1 + 0.5, r.y1 + 0.5)).is_empty:
                    bounds |= r
                    group.append(r)
                    remaining.remove(r)
                    grown = True
            if not grown:
                break
        if len(group) < 3 and bounds.width * bounds.height < 4000:
            continue
        bounds = pymupdf.Rect(max(x0, bounds.x0 - 16), max(0.0, bounds.y0 - 16), min(x1, bounds.x1 + 16), min(cap.y0 - 2, bounds.y1 + 16))
        idx = max((a.image_index for a in parsed.image_assets), default=0) + 1
        name = f"page_{parsed.page_num:03d}_img_{idx:02d}.png"
        asset = ImageAsset(
            parsed.page_num, idx, tuple(bounds), f"assets/{name}",
            caption=cap.text.strip(), caption_block_index=cap.block_index,
            kind="figure", extraction_method="rendered_vector_figure",
        )
        parsed.image_assets.append(asset)
        cap.role = "caption"
        try:
            pixmap = page.get_pixmap(dpi=dpi, clip=bounds * page.rotation_matrix, alpha=False)
            pixmap.save(assets_dir / name)
            asset.width, asset.height = pixmap.width, pixmap.height
        except Exception as exc:
            asset.error = str(exc)
            image_logger.exception("矢量图导出失败 | page=%s", parsed.page_num)


def export_document_assets(document: Any, output_markdown: str | Path, *, scan_dpi: int = 220) -> None:
    """Extract all displayed raster images, vector figures, and complete scan pages."""
    assets_dir = Path(output_markdown).expanduser().resolve().parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(document.file_path) as pdf:
        for parsed in document.pages:
            page = pdf[parsed.page_num - 1]
            parsed.image_assets = []
            masks = {item[0]: item[1] for item in page.get_images(full=True)}
            inline_images = None
            is_scan = parsed.quality.is_scanned or "scanned" in parsed.route_reasons
            for idx, info in enumerate(page.get_image_info(xrefs=True), start=1):
                bbox = tuple(float(v) for v in info["bbox"])
                name = f"page_{parsed.page_num:03d}_img_{idx:02d}"
                asset = ImageAsset(
                    parsed.page_num, idx, bbox, f"assets/{name}.png",
                    kind="scan_source" if is_scan else "image",
                    xref=info.get("xref", 0), transform=tuple(info["transform"]),
                )
                parsed.image_assets.append(asset)
                try:
                    if asset.xref:
                        raw = pdf.extract_image(asset.xref)
                        if not raw or not raw.get("image"):
                            raise ValueError(f"Cannot extract xref {asset.xref}")
                    else:
                        if inline_images is None:
                            inline_images = {b["number"]: b for b in page.get_text("dict")["blocks"] if b["type"] == 1}
                        raw = inline_images[info["number"]]
                    pixmap = pymupdf.Pixmap(raw["image"])
                    if asset.xref and masks.get(asset.xref):
                        if pixmap.alpha:
                            pixmap = pymupdf.Pixmap(pixmap, 0)
                        pixmap = pymupdf.Pixmap(pixmap, pymupdf.Pixmap(pdf, masks[asset.xref]))
                    if pixmap.colorspace and pixmap.colorspace.n != 3:
                        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
                    pixmap.save(assets_dir / f"{name}.png")
                    asset.width, asset.height = pixmap.width, pixmap.height
                    pymupdf.Pixmap(assets_dir / f"{name}.png")
                except Exception as exc:  # noqa: BLE001
                    image_logger.warning("原始图片提取失败，使用区域截图 | page=%s | image=%s | %s", parsed.page_num, idx, exc)
                    asset.extraction_method = "rendered_crop"
                    try:
                        pixmap = page.get_pixmap(dpi=scan_dpi, clip=pymupdf.Rect(bbox) * page.rotation_matrix, alpha=False)
                        pixmap.save(assets_dir / f"{name}.png")
                        asset.width, asset.height = pixmap.width, pixmap.height
                    except Exception as fallback_exc:  # noqa: BLE001
                        asset.error = str(fallback_exc)
                        image_logger.exception("图片导出失败 | page=%s | image=%s", parsed.page_num, idx)
            if is_scan:
                name = f"page_{parsed.page_num:03d}_scan.png"
                scan = ImageAsset(
                    parsed.page_num, 0, tuple(_unrotated_page_rect(page)),
                    f"assets/{name}", kind="scan", extraction_method="rendered_page",
                )
                parsed.image_assets.append(scan)
                try:
                    pixmap = page.get_pixmap(dpi=scan_dpi, alpha=False)
                    pixmap.save(assets_dir / name)
                    scan.width, scan.height = pixmap.width, pixmap.height
                except Exception as exc:
                    scan.error = str(exc)
                    image_logger.exception("扫描页导出失败 | page=%s", parsed.page_num)
            else:
                associate_captions(parsed.image_assets, parsed.blocks)
                export_vector_figures(page, parsed, assets_dir, scan_dpi)
                export_complete_figures(page, parsed, assets_dir)
    image_logger.info(
        "图片资产已导出 | file=%s | count=%s | path=%s",
        document.file_name, sum(len(p.image_assets) for p in document.pages), assets_dir,
    )


# ---------------------------------------------------------------------------
# 2. Native Table Detection & Markdown Formatting
# ---------------------------------------------------------------------------


def text_lines(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    raw = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    return [
        (pymupdf.Rect(line["bbox"]), text)
        for block in raw.get("blocks", [])
        for line in block.get("lines", [])
        if (text := "".join(span.get("text", "") for span in line.get("spans", [])).strip())
    ]


def ruled_regions(
    page: pymupdf.Page,
    captions: list[pymupdf.Rect],
    *,
    drawings: list[dict[str, Any]] | None = None,
) -> list[TableLines]:
    rules: list[tuple[float, float, float]] = []
    for drawing in drawings if drawings is not None else page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l":
                a, b = item[1:3]
                if abs(a.y - b.y) <= 1 and abs(a.x - b.x) >= 72:
                    rules.append((min(a.x, b.x), max(a.x, b.x), (a.y + b.y) / 2))
            elif item[0] == "re" and item[1].height <= 2 and item[1].width >= 72:
                r = item[1]
                rules.append((r.x0, r.x1, (r.y0 + r.y1) / 2))

    regions: list[TableLines] = []
    for cap in captions:
        nearby = [r for r in rules if 0 <= r[2] - cap.y1 <= 30 and r[0] <= cap.x0 + 4 and r[1] >= cap.x0 + 40]
        if not nearby:
            continue
        top = min(nearby, key=lambda r: r[2])
        matching = _dedupe_sorted(
            [r[2] for r in rules if r[2] >= top[2] - 1 and abs(r[0] - top[0]) < 3 and abs(r[1] - top[1]) < 3], 2.0
        )
        if len(matching) < 2:
            continue
        y0 = matching[0]
        header_bottom = None
        for y in sorted({r[2] for r in rules if 6 <= r[2] - y0 <= 70 and r[0] >= top[0] - 3 and r[1] <= top[1] + 3}):
            edge = top[0]
            for left, right in sorted((r[0], r[1]) for r in rules if abs(r[2] - y) <= 1):
                if left <= edge + 3:
                    edge = max(edge, right)
            if edge >= top[1] - 3:
                header_bottom = y
                break
        if header_bottom is None:
            continue
        bottoms = [y for y in matching if y > header_bottom + 8]
        if not bottoms or any(cap.y1 < c.y0 < min(bottoms) for c in captions):
            continue
        regions.append(TableLines(pymupdf.Rect(top[0], y0, top[1], min(bottoms)), header_bottom))
    return regions


def column_groups(lines: list[tuple[pymupdf.Rect, str]]) -> list[list[tuple[pymupdf.Rect, str]]]:
    groups: list[list[tuple[pymupdf.Rect, str]]] = []
    for line in sorted(lines, key=lambda x: x[0].x0):
        if groups and line[0].x0 <= max(r.x1 for r, _ in groups[-1]) + 2:
            groups[-1].append(line)
        else:
            groups.append([line])
    return groups


def extract_ruled_rows(
    page: pymupdf.Page,
    region: TableLines,
    *,
    page_lines: list[tuple[pymupdf.Rect, str]] | None = None,
) -> list[list[str]] | None:
    lines = [(r, t) for r, t in (page_lines if page_lines is not None else text_lines(page)) if region.rect.contains(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))]
    header_lines = [(r, t) for r, t in lines if (r.y0 + r.y1) / 2 < region.header_bottom]
    body_lines = [(r, t) for r, t in lines if (r.y0 + r.y1) / 2 >= region.header_bottom]
    groups = column_groups(header_lines)
    if len(groups) < 2 or not body_lines:
        return None
    centers = [sum((r.x0 + r.x1) / 2 for r, _ in g) / len(g) for g in groups]
    first_left = min(r.x0 for r, _ in groups[0])
    if unnamed := [(r, t) for r, t in body_lines if r.x1 < first_left - 8]:
        centers.insert(0, sum((r.x0 + r.x1) / 2 for r, _ in unnamed) / len(unnamed))
        groups.insert(0, [])
    columns: list[list[tuple[pymupdf.Rect, str]]] = [[] for _ in centers]
    for r, t in body_lines:
        columns[min(range(len(centers)), key=lambda i: abs(centers[i] - (r.x0 + r.x1) / 2))].append((r, t))
    if any(not col for col in columns):
        return None
    envelopes = [(min(r.x0 for r, _ in [*g, *c]), max(r.x1 for r, _ in [*g, *c])) for g, c in zip(groups, columns)]
    if any(a[1] > b[0] + 2 for a, b in pairwise(envelopes)):
        return None
    anchors = [_dedupe_sorted([(r.y0 + r.y1) / 2 for r, _ in col], 3.0) for col in columns]
    row_centers = min(anchors, key=len)
    if len(row_centers) < 2:
        return None
    edges = [(a + b) / 2 for a, b in pairwise(row_centers)]
    headers = ["\n".join(t for _, t in sorted(g, key=lambda x: (x[0].y0, x[0].x0))) for g in groups]
    rows: list[list[list[str]]] = [[[] for _ in columns] for _ in row_centers]
    for ci, col in enumerate(columns):
        for r, t in sorted(col, key=lambda x: (x[0].y0, x[0].x0)):
            rows[bisect_right(edges, (r.y0 + r.y1) / 2)][ci].append(t)
    data = [["\n".join(cell) for cell in row] for row in rows]
    if any(sum(bool(cell) for cell in row) < max(2, len(columns) - 1) for row in data):
        return None
    return [headers, *data]


def extract_grouped_rows(
    page: pymupdf.Page,
    region: TableLines,
    *,
    page_lines: list[tuple[pymupdf.Rect, str]] | None = None,
) -> list[list[str]] | None:
    """Recover sparse rows beneath spanning headers using stable left edges."""
    lines = [(r, t) for r, t in (page_lines if page_lines is not None else text_lines(page)) if region.rect.contains(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))]
    head = [(r, t) for r, t in lines if (r.y0 + r.y1) / 2 < region.header_bottom]
    body = [(r, t) for r, t in lines if (r.y0 + r.y1) / 2 >= region.header_bottom]
    clusters: list[list[tuple[pymupdf.Rect, str]]] = []
    for line in sorted(body, key=lambda z: z[0].x0):
        if clusters and abs(line[0].x0 - sum(r.x0 for r, _ in clusters[-1]) / len(clusters[-1])) <= 3:
            clusters[-1].append(line)
        else:
            clusters.append([line])
    if not 3 <= len(clusters) <= 12 or any(len(c) < 2 for c in clusters):
        return None
    starts = [sum(r.x0 for r, _ in c) / len(c) for c in clusters]
    if any(b - a < 12 for a, b in pairwise(starts)):
        return None
    header_groups = column_groups(head)
    if not 1 < len(header_groups) < len(clusters):
        return None
    group_lefts = [min(r.x0 for r, _ in g) for g in header_groups]
    assignments = [max(0, bisect_right(group_lefts, x + 3) - 1) for x in starts]
    titles = [" ".join(t for _, t in sorted(g, key=lambda z: z[0].y0)) for g in header_groups]
    headers = [
        titles[g] if assignments.count(g) == 1 else f"{titles[g]} / Column {[j for j, v in enumerate(assignments) if v == g].index(i) + 1}"
        for i, g in enumerate(assignments)
    ]
    ys = _dedupe_sorted([(r.y0 + r.y1) / 2 for r, _ in max(clusters, key=len)], 3.0)
    if len(ys) < 3:
        return None
    edges = [(a + b) / 2 for a, b in pairwise(ys)]
    cells: list[list[list[str]]] = [[[] for _ in clusters] for _ in ys]
    for ci, c in enumerate(clusters):
        for r, t in sorted(c, key=lambda z: z[0].y0):
            cells[bisect_right(edges, (r.y0 + r.y1) / 2)][ci].append(t)
    rows = [[" ".join(c) for c in row] for row in cells]
    if any(sum(bool(c) for c in row) < max(2, len(clusters) - 2) for row in rows):
        return None
    if assignments[0] == assignments[1] and len(clusters[0]) < len(ys):
        prev = ""
        for row in rows:
            prev = row[0] or prev
            row[0] = prev
    return [headers, *rows]


def normalize_table_cell(value: Any) -> str:
    if value is None:
        return ""
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in str(value).replace("\r\n", "\n").replace("\r", "\n").splitlines()]
    lines = [ln for ln in lines if ln]
    if len(lines) >= 2:
        words, tail = lines[0].split(), " ".join(lines[1:])
        if len(words) >= 2 and not re.sub(r"[_\s]+", "", tail) and tail.count("_") == len(words) - 1:
            return "_".join(words)
    return "<br>".join(lines).strip()


def escape_markdown_table_cell(text: str) -> str:
    return str(text or "").replace("\\", "\\\\").replace("|", "\\|").strip()


def looks_like_table_caption_row(row: list[str]) -> bool:
    nonempty = [str(c or "").strip() for c in row if str(c or "").strip()]
    return bool(nonempty and re.match(r"^(?:table|tab\.?|表)\s*\d+\b", " ".join(nonempty), re.IGNORECASE))


def is_detached_underscore_row(row: list[str]) -> bool:
    nonempty = [str(c or "").strip() for c in row if str(c or "").strip()]
    return bool(nonempty) and all(re.fullmatch(r"[_\s]+", c) for c in nonempty)


def merge_detached_header_underscores(header: list[str], underscore_row: list[str]) -> list[str]:
    merged: list[str] = []
    for i in range(max(len(header), len(underscore_row))):
        cell = str(header[i] if i < len(header) else "").strip()
        marks = str(underscore_row[i] if i < len(underscore_row) else "").strip()
        words = cell.split()
        merged.append("_".join(words) if len(words) >= 2 and marks.count("_") >= len(words) - 1 else cell)
    return merged


def rows_to_markdown_table(
    rows: list[list[str]], *, external_headers: list[str] | None = None
) -> tuple[list[str], list[list[str]], str] | None:
    cleaned = [[normalize_table_cell(c) for c in row] for row in rows if row is not None]
    cleaned = [row for row in cleaned if any(c.strip() for c in row)]
    width = max((len(row) for row in cleaned), default=0)
    if width < 2:
        return None
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    while len(cleaned) >= 2 and looks_like_table_caption_row(cleaned[0]):
        cleaned.pop(0)
    if not cleaned:
        return None
    if len(cleaned) >= 2 and is_detached_underscore_row(cleaned[1]):
        cleaned[0] = merge_detached_header_underscores(cleaned[0], cleaned[1])
        cleaned.pop(1)

    ext = ([normalize_table_cell(v) for v in (external_headers or [])] + [""] * width)[:width]
    if any(ext):
        headers, data_rows = ext, cleaned
        if data_rows and [x.strip() for x in data_rows[0]] == [x.strip() for x in headers]:
            data_rows = data_rows[1:]
    else:
        if len(cleaned) < 2:
            return None
        headers, data_rows = cleaned[0], cleaned[1:]
    if not data_rows:
        return None

    nonempty = sum(bool(c.strip()) for row in [headers, *data_rows] for c in row)
    if nonempty < max(4, width + 1) or nonempty / max(width * (1 + len(data_rows)), 1) < 0.45:
        return None

    headers = [v or f"Column_{i + 1}" for i, v in enumerate(headers)]
    md = [
        "| " + " | ".join(escape_markdown_table_cell(c) for c in headers) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
        *("| " + " | ".join(escape_markdown_table_cell(c) for c in row) + " |" for row in data_rows),
    ]
    return headers, data_rows, "\n".join(md)


def table_numeric_density(rows: list[list[str]]) -> float:
    vals = [str(c or "").strip() for row in rows for c in row if str(c or "").strip()]
    if not vals:
        return 0.0
    return sum(bool(re.fullmatch(r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)%?", v)) for v in vals) / len(vals)


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ra, rb = pymupdf.Rect(a), pymupdf.Rect(b)
    inter = ra & rb
    if inter.is_empty:
        return 0.0
    ia = max(float(inter.width * inter.height), 0.0)
    return ia / max(float(ra.width * ra.height + rb.width * rb.height - ia), 1.0)


def bbox_min_overlap_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ra, rb = pymupdf.Rect(a), pymupdf.Rect(b)
    inter = ra & rb
    if inter.is_empty:
        return 0.0
    ia = max(float(inter.width * inter.height), 0.0)
    return ia / max(min(float(ra.width * ra.height), float(rb.width * rb.height)), 1.0)


def table_caption_rects(page: pymupdf.Page, *, page_lines: list[tuple[pymupdf.Rect, str]] | None = None) -> list[pymupdf.Rect]:
    try:
        blocks = page_lines if page_lines is not None else text_lines(page)
    except (RuntimeError, ValueError):
        return []
    page_rect = _unrotated_page_rect(page)
    rects: list[pymupdf.Rect] = []
    for line_rect, text in blocks:
        flat = re.sub(r"\s+", " ", str(text or "")).strip()
        if flat and looks_like_table_caption(flat):
            r = line_rect & page_rect
            if not r.is_empty and not r.is_infinite:
                rects.append(r)
    return rects


def caption_table_clips(
    page: pymupdf.Page,
    *,
    page_lines: list[tuple[pymupdf.Rect, str]] | None = None,
    drawings: list[dict[str, Any]] | None = None,
    captions: list[pymupdf.Rect] | None = None,
    ruled: list[TableLines] | None = None,
) -> list[pymupdf.Rect]:
    lines = page_lines if page_lines is not None else text_lines(page)
    caps = sorted(captions if captions is not None else table_caption_rects(page, page_lines=lines), key=lambda r: (r.y0, r.x0))
    if not caps:
        return []
    page_rect = _unrotated_page_rect(page)
    ruled_list = ruled if ruled is not None else ruled_regions(page, caps, drawings=drawings)
    max_h = max(float(page_rect.height) * 0.55, 120.0)
    margin = max(float(page_rect.width) * 0.015, 4.0)
    clips: list[pymupdf.Rect] = []
    for idx, cap in enumerate(caps):
        if matching := [r.rect for r in ruled_list if 0 <= r.rect.y0 - cap.y1 <= 30]:
            clips.append(min(matching, key=lambda r: r.y0))
            continue
        y0 = min(float(cap.y1) + 1.0, float(page_rect.y1))
        next_y0 = float(caps[idx + 1].y0) - 2.0 if idx + 1 < len(caps) else float(page_rect.y1)
        y1 = min(next_y0, y0 + max_h, float(page_rect.y1))
        if prose := [r.y0 for r, t in lines if y0 < r.y0 < y1 and r.width > page_rect.width * 0.50 and len(t.split()) >= 12]:
            y1 = min(y1, min(prose) - 1)
        if y1 - y0 >= 24.0:
            clip = pymupdf.Rect(float(page_rect.x0) + margin, y0, float(page_rect.x1) - margin, y1)
            if not clip.is_empty and not clip.is_infinite:
                clips.append(clip)
    return clips


def has_interior_table_rules(page: pymupdf.Page, *, drawings: list[dict[str, Any]] | None = None) -> bool:
    page_rect = _unrotated_page_rect(page)
    pw, ph = max(float(page_rect.width), 1.0), max(float(page_rect.height), 1.0)
    top_band, bot_band = ph * 0.11, ph * 0.89
    h_ys: list[float] = []
    v_xs: list[float] = []
    try:
        items = drawings if drawings is not None else page.get_drawings()
    except (RuntimeError, ValueError):
        return True
    for d in items:
        rect = d.get("rect")
        if not rect:
            continue
        w, h = float(rect.width), float(rect.height)
        cy = (float(rect.y0) + float(rect.y1)) / 2.0
        if (w >= pw * 0.90 and h >= ph * 0.80) or not (top_band <= cy <= bot_band):
            continue
        if w >= 36.0 and h <= 3.0:
            h_ys.append(round(cy, 1))
        elif h >= 16.0 and w <= 3.0:
            v_xs.append(round((float(rect.x0) + float(rect.x1)) / 2.0, 1))
        elif w >= 36.0 and h >= 10.0:
            h_ys.extend([round(float(rect.y0), 1), round(float(rect.y1), 1)])
            v_xs.extend([round(float(rect.x0), 1), round(float(rect.x1), 1)])
    dh, dv = _dedupe_sorted(h_ys, 4.0), _dedupe_sorted(v_xs, 4.0)
    return len(dh) >= 3 or (len(dh) >= 2 and len(dv) >= 2)


_CAPTION_STRATEGIES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("text_text_caption", {"vertical_strategy": "text", "horizontal_strategy": "text", "min_words_vertical": 3, "min_words_horizontal": 1, "text_x_tolerance": 3, "text_y_tolerance": 3}),
    ("lines_text_caption", {"vertical_strategy": "lines", "horizontal_strategy": "text", "min_words_horizontal": 1}),
    ("text_lines_caption", {"vertical_strategy": "text", "horizontal_strategy": "lines", "min_words_vertical": 3}),
)


def extract_native_tables(page: pymupdf.Page) -> tuple[list[NativeTable], int]:
    """Extract ruled and caption-anchored borderless tables from a digital PDF page."""
    try:
        drawings = page.get_drawings()
    except (RuntimeError, ValueError):
        drawings = None
    page_lines = text_lines(page)
    has_rules = has_interior_table_rules(page, drawings=drawings)
    caption_rects = table_caption_rects(page, page_lines=page_lines)
    if not has_rules and not caption_rects:
        return [], 0

    candidates: list[tuple[float, NativeTable]] = []
    ruled = ruled_regions(page, caption_rects, drawings=drawings) if caption_rects else []
    for region in ruled:
        rows = extract_ruled_rows(page, region, page_lines=page_lines) or extract_grouped_rows(page, region, page_lines=page_lines)
        if rows and (built := rows_to_markdown_table(rows)):
            headers, data_rows, md = built
            candidates.append((1000.0, NativeTable(0, tuple(round(v, 2) for v in region.rect), headers, data_rows, md)))

    runs: list[tuple[str, dict[str, Any]]] = (
        [("lines", {}), ("lines_strict", {"vertical_strategy": "lines_strict", "horizontal_strategy": "lines_strict"})]
        if has_rules else []
    )
    if caption_rects:
        for ci, clip in enumerate(caption_table_clips(page, page_lines=page_lines, drawings=drawings, captions=caption_rects, ruled=ruled), start=1):
            for sname, base_kw in _CAPTION_STRATEGIES:
                runs.append((f"{sname}_{ci}", {**base_kw, "clip": clip}))

    max_raw = 0
    page_area = max(float(page.rect.width * page.rect.height), 1.0)
    for sname, kwargs in runs:
        try:
            detected = list(getattr(page.find_tables(**kwargs), "tables", []) or [])
        except Exception:
            table_logger.debug("PyMuPDF 表格策略失败 | page=%s | strategy=%s", page.number + 1, sname, exc_info=True)
            continue
        max_raw = max(max_raw, len(detected))
        is_text_based = "text_" in sname or "_text_" in sname
        for table in detected:
            try:
                hdr = getattr(table, "header", None)
                ext_hdr = list(getattr(hdr, "names", []) or []) if getattr(hdr, "external", False) else None
                built = rows_to_markdown_table(table.extract() or [], external_headers=ext_hdr)
                bbox_raw = getattr(table, "bbox", None)
                if built is None or bbox_raw is None:
                    continue
                rect = pymupdf.Rect(bbox_raw) & page.rect
                if rect.is_empty or rect.is_infinite:
                    continue
                if any(sc >= 1000 and bbox_min_overlap_ratio(tuple(rect), nt.bbox) >= 0.5 for sc, nt in candidates):
                    continue

                headers, data_rows, md = built
                width, row_count = len(headers), len(data_rows)
                num_density = table_numeric_density(data_rows)
                if is_text_based:
                    if row_count < 2 or width < 2 or (width >= 5 and num_density < 0.08):
                        continue
                    strong = sum(sum(bool(c.strip()) for c in r) >= max(2, width - 1) for r in [headers, *data_rows])
                    if strong < max(2, int((1 + row_count) * 0.60)) or float(rect.width * rect.height) / page_area > 0.58:
                        continue

                nonempty = sum(bool(c.strip()) for r in [headers, *data_rows] for c in r)
                density = nonempty / max(width * (1 + row_count), 1)
                score = width * 2.0 + min(row_count, 20) + density * 5.0 + num_density * 2.0 + (1.5 if sname in {"lines", "lines_strict"} else 0.0)
                bbox = (round(float(rect.x0), 2), round(float(rect.y0), 2), round(float(rect.x1), 2), round(float(rect.y1), 2))
                candidates.append((score, NativeTable(0, bbox, headers, data_rows, md)))
            except Exception:
                table_logger.debug("PyMuPDF 表格候选结构化失败 | page=%s | strategy=%s", page.number + 1, sname, exc_info=True)

    selected: list[tuple[float, NativeTable]] = []
    for score, cand in sorted(candidates, key=lambda x: x[0], reverse=True):
        if not any(bbox_iou(cand.bbox, ex.bbox) >= 0.60 or bbox_min_overlap_ratio(cand.bbox, ex.bbox) >= 0.82 for _, ex in selected):
            selected.append((score, cand))

    selected.sort(key=lambda x: (x[1].bbox[1], x[1].bbox[0]))
    out = []
    for idx, (_, table) in enumerate(selected, start=1):
        table.table_index = idx
        out.append(table)
    return out, max(len(out), max_raw)
