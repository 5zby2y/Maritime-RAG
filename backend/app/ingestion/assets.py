"""Native PDF image assets and table extraction."""

from __future__ import annotations

import logging
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import pymupdf

# 图片与公式原图导出

logger = logging.getLogger("maritime_rag.image_assets")
_FIGURE_CAPTION = re.compile(
    r"^(?:fig(?:ure)?\.?\s*\d+[a-z]?|图\s*\d+)\s*[.:：、]", re.IGNORECASE
)


@dataclass
class ImageAsset:
    page_num: int
    image_index: int
    bbox: tuple[float, float, float, float]
    image_path: str
    caption: str = ""
    caption_block_index: int | None = None
    kind: str = "image"
    extraction_method: str = "original"
    width: int = 0
    height: int = 0
    xref: int = 0
    transform: tuple[float, ...] | None = None
    error: str | None = None
    display_in_markdown: bool = True
    source_components: list[dict[str, Any]] = field(default_factory=list)


def _rect(block: Any) -> pymupdf.Rect:
    return pymupdf.Rect(block.x0, block.y0, block.x1, block.y1)


def _horizontal_overlap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    return max(0, min(a.x1, b.x1) - max(a.x0, b.x0)) / max(1, min(a.width, b.width))


def _associate_captions(assets: list[ImageAsset], blocks: list[Any]) -> None:
    # Require punctuation after the figure number so "Figure 10 compares ..."
    # in running prose cannot become the caption.
    captions = [b for b in blocks if _FIGURE_CAPTION.match(b.text.strip())]
    for asset in assets:
        rect = pymupdf.Rect(asset.bbox)
        candidates = [
            b
            for b in captions
            if -3 <= b.y0 - rect.y1 <= 80
            and _horizontal_overlap(rect, _rect(b)) >= 0.25
        ]
        candidates.sort(
            key=lambda b: (
                max(0, b.y0 - rect.y1),
                abs(b.center_x - (rect.x0 + rect.x1) / 2),
            )
        )
        for caption in candidates:
            # Do not attach a later caption across an intervening paragraph.
            intervening = any(
                b is not caption
                and b.role not in {"header", "footer"}
                and b.y0 >= rect.y1 + 2
                and b.y1 <= caption.y0 - 2
                and _horizontal_overlap(rect, _rect(b)) >= 0.5
                for b in blocks
            )
            if not intervening:
                asset.caption = caption.text.strip()
                asset.caption_block_index = caption.block_index
                asset.kind = "figure"
                caption.role = "caption"
                break

    # A figure may consist of vertically stacked PDF image objects. Attach the
    # upper pieces to the same caption as their touching lower neighbor.
    for _ in range(len(assets)):
        changed = False
        for asset in assets:
            if asset.caption:
                continue
            rect = pymupdf.Rect(asset.bbox)
            neighbors = [
                other
                for other in assets
                if other.caption
                and -2 <= other.bbox[1] - rect.y1 <= 4
                and _horizontal_overlap(rect, pymupdf.Rect(other.bbox)) >= 0.9
            ]
            if neighbors:
                neighbor = min(neighbors, key=lambda a: abs(a.bbox[1] - rect.y1))
                asset.caption = neighbor.caption
                asset.caption_block_index = neighbor.caption_block_index
                asset.kind = "figure"
                changed = True
        if not changed:
            break


def image_markdown(asset: ImageAsset) -> str:
    if asset.error:
        message = asset.error.replace("--", "-").replace("\n", " ")
        return f"<!-- image_export_error: {message} -->"
    label = asset.caption or f"第 {asset.page_num} 页图片 {asset.image_index}"
    if asset.kind == "scan":
        label = f"第 {asset.page_num} 页扫描原图"
    label = label.replace("\n", " ").replace("[", "\\[").replace("]", "\\]")
    return f"![{label}]({asset.image_path})"


def asset_insertions(page: Any) -> dict[int, list[ImageAsset]]:
    """Anchor figures to ordered native blocks without re-sorting two columns."""
    insertions: dict[int, list[ImageAsset]] = {}
    for asset in page.image_assets:
        if not asset.display_in_markdown or asset.kind in {"scan", "scan_source"}:
            continue
        anchor = next(
            (
                i
                for i, block in enumerate(page.blocks)
                if block.block_index == asset.caption_block_index
            ),
            None,
        )
        if anchor is None:
            rect = pymupdf.Rect(asset.bbox)
            following = [
                (i, b)
                for i, b in enumerate(page.blocks)
                if b.role not in {"header", "footer"}
                and b.y0 >= rect.y1 - 2
                and _horizontal_overlap(rect, _rect(b)) >= 0.25
            ]
            if following:
                anchor = min(
                    following,
                    key=lambda item: (
                        item[1].y0,
                        abs(item[1].center_x - (rect.x0 + rect.x1) / 2),
                    ),
                )[0]
            else:
                preceding = [
                    (i, b)
                    for i, b in enumerate(page.blocks)
                    if b.role not in {"header", "footer"}
                    and b.y1 <= rect.y0 + 2
                    and _horizontal_overlap(rect, _rect(b)) >= 0.25
                ]
                anchor = (
                    max(preceding, key=lambda item: item[1].y1)[0] + 1
                    if preceding
                    else len(page.blocks)
                )
        insertions.setdefault(anchor, []).append(asset)
    for group in insertions.values():
        group.sort(key=lambda a: (a.bbox[1], a.bbox[0], a.image_index))
    return insertions


def _export_complete_figures(page: pymupdf.Page, parsed: Any, assets_dir: Path) -> None:
    """Keep a verified complete figure; remove its redundant extracted tiles."""
    groups: dict[int, list[ImageAsset]] = {}
    for asset in parsed.image_assets:
        if asset.caption_block_index is not None and asset.kind == "figure":
            groups.setdefault(asset.caption_block_index, []).append(asset)
    for figure_index, group in enumerate(groups.values(), start=1):
        if len(group) < 2 or any(asset.error for asset in group):
            continue
        bounds = pymupdf.Rect(group[0].bbox)
        for asset in group[1:]:
            bounds |= pymupdf.Rect(asset.bbox)
        # Render at the source pixel density so tiles, gaps, transforms, and
        # overlaid PDF drawing elements are preserved in one complete figure.
        scale = max(
            max(
                a.width / max(pymupdf.Rect(a.bbox).width, 1),
                a.height / max(pymupdf.Rect(a.bbox).height, 1),
            )
            for a in group
        )
        scale = min(max(scale, 1), 600 / 72)
        name = f"page_{parsed.page_num:03d}_fig_{figure_index:02d}.png"
        merged = ImageAsset(
            parsed.page_num,
            max(a.image_index for a in parsed.image_assets) + 1,
            tuple(bounds),
            f"assets/{name}",
            caption=group[0].caption,
            caption_block_index=group[0].caption_block_index,
            kind="figure",
            extraction_method="rendered_complete_figure",
            source_components=[
                {
                    "xref": a.xref,
                    "bbox": a.bbox,
                    "width": a.width,
                    "height": a.height,
                    "transform": a.transform,
                }
                for a in group
            ],
        )
        try:
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale),
                clip=bounds * page.rotation_matrix,
                alpha=False,
            )
            pixmap.save(assets_dir / name)
            merged.width, merged.height = pixmap.width, pixmap.height
            # Decode the written file before deleting any source. This confirms
            # it is readable, has the expected extent, and covers all fragments.
            verified = pymupdf.Pixmap(assets_dir / name)
            if (verified.width, verified.height) != (merged.width, merged.height):
                raise ValueError("完整图尺寸验证失败")
            if verified.width <= 0 or verified.height <= 0:
                raise ValueError("完整图为空")
            if any(not bounds.contains(pymupdf.Rect(a.bbox)) for a in group):
                raise ValueError("完整图未覆盖全部分片")
        except Exception:
            # Keep displaying originals if composition fails.
            logger.exception(
                "完整图导出失败，保留原始分片链接 | page=%s", parsed.page_num
            )
            continue
        parsed.image_assets.append(merged)
        for asset in group:
            # Restrict deletion to the generated fragment files in this bundle.
            paths = {asset.image_path}
            targets = [(assets_dir.parent / path).resolve() for path in paths]
            if any(target.parent != assets_dir.resolve() for target in targets):
                raise ValueError("分片清理路径超出 assets 目录")
            try:
                for target in targets:
                    target.unlink(missing_ok=True)
            except OSError:
                logger.exception(
                    "冗余分片清理失败 | page=%s | image=%s",
                    parsed.page_num,
                    asset.image_path,
                )
            if not (assets_dir.parent / asset.image_path).is_file():
                parsed.image_assets.remove(asset)
            else:
                asset.display_in_markdown = False
        logger.info(
            "图片分片已恢复完整图 | page=%s | pieces=%s | image=%s",
            parsed.page_num,
            len(group),
            merged.image_path,
        )


def _export_vector_figures(
    page: pymupdf.Page, parsed: Any, assets_dir: Path, dpi: int
) -> None:
    """Rasterize caption-anchored drawing clusters absent from get_image_info.

    These assets are marked as renderings, because a vector chart has no original
    raster stream to extract. Ignore prose references and isolated table rules.
    """
    captions = [b for b in parsed.blocks if _FIGURE_CAPTION.match(b.text.strip())]
    unmatched = [
        b
        for b in captions
        if not any(a.caption_block_index == b.block_index for a in parsed.image_assets)
    ]
    if not unmatched:
        return
    drawings = [pymupdf.Rect(d["rect"]) for d in page.get_drawings()]
    for caption in unmatched:
        if caption.column == "left":
            x0, x1 = 0, parsed.width / 2
        elif caption.column == "right":
            x0, x1 = parsed.width / 2, parsed.width
        else:
            x0, x1 = 0, parsed.width
        candidates = [
            r
            for r in drawings
            if r.x0 >= x0 - 4
            and r.x1 <= x1 + 4
            and caption.y0 - parsed.height * 0.7 <= r.y0 <= r.y1 <= caption.y0 + 1
            and (r.height > 1 or r.width < (x1 - x0) * 0.75)
        ]
        seeds = [
            r
            for r in candidates
            if 0 <= caption.y0 - r.y1 <= 40
            and _horizontal_overlap(r, _rect(caption)) >= 0.25
            and r.width >= 20
            and r.height >= 10
        ]
        if not seeds:
            continue
        bounds = pymupdf.Rect(max(seeds, key=lambda r: r.y1))
        group = []
        remaining = candidates[:]
        while remaining:
            grown = False
            for rect in remaining[:]:
                padded = pymupdf.Rect(
                    bounds.x0 - 16, bounds.y0 - 16, bounds.x1 + 16, bounds.y1 + 16
                )
                if not (
                    padded
                    & pymupdf.Rect(
                        rect.x0 - 0.5, rect.y0 - 0.5, rect.x1 + 0.5, rect.y1 + 0.5
                    )
                ).is_empty:
                    bounds |= rect
                    group.append(rect)
                    remaining.remove(rect)
                    grown = True
            if not grown:
                break
        if len(group) < 3 and bounds.width * bounds.height < 4000:
            continue
        bounds = pymupdf.Rect(
            max(x0, bounds.x0 - 16),
            max(0, bounds.y0 - 16),
            min(x1, bounds.x1 + 16),
            min(caption.y0 - 2, bounds.y1 + 16),
        )
        index = len(parsed.image_assets) + 1
        name = f"page_{parsed.page_num:03d}_img_{index:02d}.png"
        asset = ImageAsset(
            parsed.page_num,
            index,
            tuple(bounds),
            f"assets/{name}",
            caption=caption.text.strip(),
            caption_block_index=caption.block_index,
            kind="figure",
            extraction_method="rendered_vector_figure",
        )
        parsed.image_assets.append(asset)
        caption.role = "caption"
        try:
            pixmap = page.get_pixmap(
                dpi=dpi, clip=bounds * page.rotation_matrix, alpha=False
            )
            pixmap.save(assets_dir / name)
            asset.width, asset.height = pixmap.width, pixmap.height
        except Exception as exc:
            asset.error = str(exc)
            logger.exception("矢量图导出失败 | page=%s", parsed.page_num)


def export_document_assets(
    document: Any, output_markdown: str | Path, *, scan_dpi: int = 220
) -> None:
    """Extract all displayed raster occurrences and preserve complete scan pages.

    PNGs retain original pixel dimensions and composed alpha masks. Duplicate
    JPEG/JPX source files are not retained; the original PDF is the source archive.
    An unextractable raster is rendered at its placed bbox as an explicit fallback.
    """
    root = Path(output_markdown).expanduser().resolve().parent
    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(document.file_path) as pdf:
        for parsed in document.pages:
            page = pdf[parsed.page_num - 1]
            parsed.image_assets = []
            infos = page.get_image_info(xrefs=True)
            masks = {item[0]: item[1] for item in page.get_images(full=True)}
            inline_images = None
            is_scan = parsed.quality.is_scanned or "scanned" in parsed.route_reasons
            for index, info in enumerate(infos, start=1):
                bbox = tuple(float(v) for v in info["bbox"])
                name = f"page_{parsed.page_num:03d}_img_{index:02d}"
                asset = ImageAsset(
                    parsed.page_num,
                    index,
                    bbox,
                    f"assets/{name}.png",
                    kind="scan_source" if is_scan else "image",
                    xref=info.get("xref", 0),
                    transform=tuple(info["transform"]),
                )
                parsed.image_assets.append(asset)
                try:
                    if asset.xref:
                        raw = pdf.extract_image(asset.xref)
                        if not raw or not raw.get("image"):
                            raise ValueError(f"Cannot extract xref {asset.xref}")
                    else:
                        if inline_images is None:
                            inline_images = {
                                b["number"]: b
                                for b in page.get_text("dict")["blocks"]
                                if b["type"] == 1
                            }
                        raw = inline_images[info["number"]]
                    pixmap = pymupdf.Pixmap(raw["image"])
                    if asset.xref and masks.get(asset.xref):
                        mask = pymupdf.Pixmap(pdf, masks[asset.xref])
                        pixmap = pymupdf.Pixmap(pixmap, mask)
                    if pixmap.colorspace and pixmap.colorspace.n != 3:
                        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
                    pixmap.save(assets_dir / f"{name}.png")
                    asset.width, asset.height = pixmap.width, pixmap.height
                    # Clean only earlier source copies for this exact image,
                    # after confirming its replacement PNG is readable.
                    pymupdf.Pixmap(assets_dir / f"{name}.png")
                    for source_copy in assets_dir.glob(f"{name}_source.*"):
                        if source_copy.resolve().parent != assets_dir.resolve():
                            raise ValueError("原始副本清理路径超出 assets 目录")
                        source_copy.unlink()
                except (RuntimeError, ValueError, OSError, KeyError) as exc:
                    logger.warning(
                        "原始图片提取失败，使用区域截图 | page=%s | image=%s | %s",
                        parsed.page_num,
                        index,
                        exc,
                    )
                    asset.extraction_method = "rendered_crop"
                    try:
                        clip = pymupdf.Rect(bbox) * page.rotation_matrix
                        pixmap = page.get_pixmap(dpi=scan_dpi, clip=clip, alpha=False)
                        pixmap.save(assets_dir / f"{name}.png")
                        asset.width, asset.height = pixmap.width, pixmap.height
                    except (RuntimeError, ValueError, OSError) as fallback_exc:
                        asset.error = str(fallback_exc)
                        logger.exception(
                            "图片导出失败 | page=%s | image=%s", parsed.page_num, index
                        )
            if is_scan:
                name = f"page_{parsed.page_num:03d}_scan.png"
                scan = ImageAsset(
                    parsed.page_num,
                    0,
                    tuple(page.rect * page.derotation_matrix),
                    f"assets/{name}",
                    kind="scan",
                    extraction_method="rendered_page",
                )
                parsed.image_assets.append(scan)
                try:
                    pixmap = page.get_pixmap(dpi=scan_dpi, alpha=False)
                    pixmap.save(assets_dir / name)
                    scan.width, scan.height = pixmap.width, pixmap.height
                except Exception as exc:
                    scan.error = str(exc)
                    logger.exception("扫描页导出失败 | page=%s", parsed.page_num)
            else:
                _associate_captions(parsed.image_assets, parsed.blocks)
                _export_vector_figures(page, parsed, assets_dir, scan_dpi)
                _export_complete_figures(page, parsed, assets_dir)
    logger.info(
        "图片资产已导出 | file=%s | count=%s | path=%s",
        document.file_name,
        sum(len(p.image_assets) for p in document.pages),
        assets_dir,
    )


# 原生表格检测与结构提取

logger = logging.getLogger("maritime_rag.native_tables")
_MULTI_SPACE_RE = re.compile(r"[ \t\u00A0\u3000]+")


@dataclass
class NativeTable:
    """Structured table extracted directly from a digital PDF page."""

    table_index: int
    bbox: tuple[float, float, float, float]
    headers: list[str]
    rows: list[list[str]]
    markdown: str


@dataclass
class TableLines:
    rect: pymupdf.Rect
    header_bottom: float


def text_lines(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    result = []
    raw = page.get_text(
        "dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    )
    for block in raw.get("blocks", []):
        for line in block.get("lines", []):
            text = "".join(
                span.get("text", "") for span in line.get("spans", [])
            ).strip()
            if text:
                result.append((pymupdf.Rect(line["bbox"]), text))
    return result


def ruled_regions(page: pymupdf.Page, captions: list[pymupdf.Rect]) -> list[TableLines]:
    rules = []
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] == "l":
                a, b = item[1:3]
                if abs(a.y - b.y) <= 1 and abs(a.x - b.x) >= 72:
                    rules.append((min(a.x, b.x), max(a.x, b.x), (a.y + b.y) / 2))
            elif item[0] == "re":
                rect = item[1]
                if rect.height <= 2 and rect.width >= 72:
                    rules.append((rect.x0, rect.x1, (rect.y0 + rect.y1) / 2))
    regions = []
    for caption in captions:
        nearby = [
            r
            for r in rules
            if 0 <= r[2] - caption.y1 <= 30
            and r[0] <= caption.x0 + 4
            and r[1] >= caption.x0 + 40
        ]
        if not nearby:
            continue
        top = min(nearby, key=lambda r: r[2])
        # Collapse doubled rules (PDFs often stroke the same border twice).
        same_width = sorted(
            r[2]
            for r in rules
            if r[2] >= top[2] - 1 and abs(r[0] - top[0]) < 3 and abs(r[1] - top[1]) < 3
        )
        matching = []
        for y in same_width:
            if not matching or y - matching[-1] > 2:
                matching.append(y)
        if len(matching) < 2:
            continue
        y0 = matching[0]
        # A grouped header may have several overlapping partial rules.
        header_candidates = sorted(
            {
                r[2]
                for r in rules
                if 6 <= r[2] - y0 <= 70 and r[0] >= top[0] - 3 and r[1] <= top[1] + 3
            }
        )
        header_bottom = None
        for y in header_candidates:
            spans = sorted((r[0], r[1]) for r in rules if abs(r[2] - y) <= 1)
            edge = top[0]
            for left, right in spans:
                if left <= edge + 3:
                    edge = max(edge, right)
            if edge >= top[1] - 3:
                header_bottom = y
                break
        if header_bottom is None:
            continue
        bottoms = [y for y in matching if y > header_bottom + 8]
        if not bottoms:
            continue
        bottom = min(bottoms)
        # A later table's caption must not occur inside this proposed table.
        if any(c.y0 > caption.y1 and c.y0 < bottom for c in captions):
            continue
        regions.append(
            TableLines(pymupdf.Rect(top[0], y0, top[1], bottom), header_bottom)
        )
    return regions


def _column_groups(
    lines: list[tuple[pymupdf.Rect, str]],
) -> list[list[tuple[pymupdf.Rect, str]]]:
    groups = []
    for line in sorted(lines, key=lambda x: x[0].x0):
        if groups and line[0].x0 <= max(r.x1 for r, _ in groups[-1]) + 2:
            groups[-1].append(line)
        else:
            groups.append([line])
    return groups


def extract_ruled_rows(
    page: pymupdf.Page, region: TableLines
) -> list[list[str]] | None:
    lines = [
        (r, t)
        for r, t in text_lines(page)
        if region.rect.contains(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    ]
    header_lines = [
        (r, t) for r, t in lines if (r.y0 + r.y1) / 2 < region.header_bottom
    ]
    body_lines = [(r, t) for r, t in lines if (r.y0 + r.y1) / 2 >= region.header_bottom]
    groups = _column_groups(header_lines)
    if len(groups) < 2 or not body_lines:
        return None
    centers = [
        sum((r.x0 + r.x1) / 2 for r, _ in group) / len(group) for group in groups
    ]
    # Classification reports often have an unnamed first column (class 0/1).
    # Recover it from body text wholly to the left of the first named header.
    first_left = min(r.x0 for r, _ in groups[0])
    unnamed = [(r, t) for r, t in body_lines if r.x1 < first_left - 8]
    if unnamed:
        centers.insert(0, sum((r.x0 + r.x1) / 2 for r, _ in unnamed) / len(unnamed))
        groups.insert(0, [])
    columns = [[] for _ in centers]
    for r, t in body_lines:
        index = min(
            range(len(centers)), key=lambda i: abs(centers[i] - (r.x0 + r.x1) / 2)
        )
        columns[index].append((r, t))
    if any(not col for col in columns):
        return None
    # Envelopes of actual cell lines expose stable column whitespace. Do not
    # cut words based on the arbitrary alignment of numeric values.
    envelopes = [
        (min(r.x0 for r, _ in [*group, *col]), max(r.x1 for r, _ in [*group, *col]))
        for group, col in zip(groups, columns)
    ]
    if any(a[1] > b[0] + 2 for a, b in pairwise(envelopes)):
        return None
    # Use the column with the fewest baselines to anchor rows. Other columns
    # may wrap across multiple lines within the same row.
    anchors = []
    for col in columns:
        ys = []
        for r, _ in sorted(col, key=lambda x: x[0].y0):
            y = (r.y0 + r.y1) / 2
            if not ys or y - ys[-1] > 3:
                ys.append(y)
        anchors.append(ys)
    row_centers = min(anchors, key=len)
    if len(row_centers) < 2:
        return None
    row_edges = [(a + b) / 2 for a, b in pairwise(row_centers)]
    headers = [
        "\n".join(t for _, t in sorted(g, key=lambda x: (x[0].y0, x[0].x0)))
        for g in groups
    ]
    rows = [[[] for _ in columns] for _ in row_centers]
    for index, col in enumerate(columns):
        for r, t in sorted(col, key=lambda x: (x[0].y0, x[0].x0)):
            rows[bisect_right(row_edges, (r.y0 + r.y1) / 2)][index].append(t)
    data = [["\n".join(cell) for cell in row] for row in rows]
    # Reject prose-like or sparsely populated shapes rather than lose text.
    if any(sum(bool(cell) for cell in row) < max(2, len(columns) - 1) for row in data):
        return None
    return [headers, *data]


def extract_grouped_rows(
    page: pymupdf.Page, region: TableLines
) -> list[list[str]] | None:
    """Recover sparse rows beneath spanning headers using stable left edges.

    Only used for caption-anchored ruled tables after ordinary reconstruction
    fails. Physical header/bottom rules bound the search, never body prose.
    """
    lines = [
        (r, t)
        for r, t in text_lines(page)
        if region.rect.contains(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    ]
    head = [(r, t) for r, t in lines if (r.y0 + r.y1) / 2 < region.header_bottom]
    body = [(r, t) for r, t in lines if (r.y0 + r.y1) / 2 >= region.header_bottom]
    clusters = []
    for line in sorted(body, key=lambda z: z[0].x0):
        if (
            clusters
            and abs(line[0].x0 - sum(r.x0 for r, _ in clusters[-1]) / len(clusters[-1]))
            <= 3
        ):
            clusters[-1].append(line)
        else:
            clusters.append([line])
    # Do not silently drop rare column starts or assign them to neighbors.
    if not 3 <= len(clusters) <= 12 or any(len(c) < 2 for c in clusters):
        return None
    starts = [sum(r.x0 for r, _ in c) / len(c) for c in clusters]
    if any(b - a < 12 for a, b in pairwise(starts)):
        return None
    header_groups = _column_groups(head)
    if not 1 < len(header_groups) < len(clusters):
        return None
    group_lefts = [min(r.x0 for r, _ in g) for g in header_groups]
    assignments = [max(0, bisect_right(group_lefts, x + 3) - 1) for x in starts]
    titles = [
        " ".join(t for _, t in sorted(g, key=lambda z: z[0].y0)) for g in header_groups
    ]
    headers = []
    for i, g in enumerate(assignments):
        members = [j for j, v in enumerate(assignments) if v == g]
        headers.append(
            titles[g]
            if len(members) == 1
            else f"{titles[g]} / Column {members.index(i) + 1}"
        )
    # The most regularly populated column anchors rows; sparse group labels
    # must not combine many separate variable rows into a single cell.
    anchor = max(clusters, key=len)
    ys = []
    for r, _ in sorted(anchor, key=lambda z: z[0].y0):
        y = (r.y0 + r.y1) / 2
        if not ys or y - ys[-1] > 3:
            ys.append(y)
    if len(ys) < 3:
        return None
    edges = [(a + b) / 2 for a, b in pairwise(ys)]
    cells = [[[] for _ in clusters] for _ in ys]
    for i, c in enumerate(clusters):
        for r, t in sorted(c, key=lambda z: z[0].y0):
            cells[bisect_right(edges, (r.y0 + r.y1) / 2)][i].append(t)
    rows = [[" ".join(c) for c in row] for row in cells]
    if any(sum(bool(c) for c in row) < max(2, len(clusters) - 2) for row in rows):
        return None
    # Explicitly repeat a group label only for the first sparse column within
    # a spanning header; blank optional state columns remain blank.
    if assignments[0] == assignments[1] and len(clusters[0]) < len(ys):
        previous = ""
        for row in rows:
            previous = row[0] or previous
            row[0] = previous
    return [headers, *rows]


def _normalize_table_cell(value: Any) -> str:
    """Normalize a table cell without destroying its semantic content."""

    if value is None:
        return ""

    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    # A cell may contain wrapped PDF text. Keep it on one Markdown row while
    # preserving a visible line break marker for genuinely multi-line cells.
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]

    # Some PDFs store snake_case header underscores as separate glyphs on a
    # following baseline. PyMuPDF can then return e.g.
    # ``Total Behavior Points\n_ _``. Reconstruct the intended identifier when
    # the number of detached underscores exactly matches the word gaps.
    if len(lines) >= 2:
        first_words = lines[0].split()
        tail = " ".join(lines[1:])
        detached_underscores = re.findall(r"_", tail)
        tail_without_underscores = re.sub(r"[_\s]+", "", tail)
        if (
            len(first_words) >= 2
            and not tail_without_underscores
            and len(detached_underscores) == len(first_words) - 1
        ):
            return "_".join(first_words)

    return "<br>".join(lines).strip()


def _escape_markdown_table_cell(text: str) -> str:
    return str(text or "").replace("\\", "\\\\").replace("|", "\\|").strip()


def _looks_like_table_caption_row(row: list[str]) -> bool:
    nonempty = [str(cell or "").strip() for cell in row if str(cell or "").strip()]
    if not nonempty:
        return False
    joined = " ".join(nonempty).strip()
    return bool(re.match(r"^(?:table|tab\.?|表)\s*\d+\b", joined, re.IGNORECASE))


def _is_detached_underscore_row(row: list[str]) -> bool:
    cells = [str(cell or "").strip() for cell in row]
    nonempty = [cell for cell in cells if cell]
    if not nonempty:
        return False
    return all(re.fullmatch(r"[_\s]+", cell) for cell in nonempty)


def _merge_detached_header_underscores(
    header: list[str],
    underscore_row: list[str],
) -> list[str]:
    merged: list[str] = []
    width = max(len(header), len(underscore_row))
    for index in range(width):
        cell = header[index] if index < len(header) else ""
        marks = underscore_row[index] if index < len(underscore_row) else ""
        cell = str(cell or "").strip()
        marks = str(marks or "").strip()
        words = cell.split()
        underscore_count = marks.count("_")
        if len(words) >= 2 and underscore_count >= len(words) - 1:
            cell = "_".join(words)
        merged.append(cell)
    return merged


def _rows_to_markdown_table(
    rows: list[list[str]],
    *,
    external_headers: list[str] | None = None,
) -> tuple[list[str], list[list[str]], str] | None:
    """Convert PyMuPDF table rows into a stable Markdown table.

    This normalizes common scientific-paper layouts, including borderless /
    three-line tables where PyMuPDF's text strategy may emit blank separator
    rows, the table caption as the first row, or detached underscore glyphs.
    """

    cleaned_rows = [
        [_normalize_table_cell(cell) for cell in row] for row in rows if row is not None
    ]

    # Text-based table detection often creates blank separator rows.
    cleaned_rows = [
        row for row in cleaned_rows if any(str(cell or "").strip() for cell in row)
    ]
    if not cleaned_rows:
        return None

    width = max((len(row) for row in cleaned_rows), default=0)
    if width < 2:
        return None

    cleaned_rows = [row + [""] * (width - len(row)) for row in cleaned_rows]

    # Borderless detection can absorb "Table 6. ..." into the table bbox.
    # Keep the caption outside of the table structure.
    while len(cleaned_rows) >= 2 and _looks_like_table_caption_row(cleaned_rows[0]):
        cleaned_rows.pop(0)

    if not cleaned_rows:
        return None

    # Scientific PDFs sometimes store snake_case underscores on a separate
    # baseline. In text/text detection that becomes an entire underscore row.
    if len(cleaned_rows) >= 2 and _is_detached_underscore_row(cleaned_rows[1]):
        cleaned_rows[0] = _merge_detached_header_underscores(
            cleaned_rows[0],
            cleaned_rows[1],
        )
        cleaned_rows.pop(1)

    ext = [_normalize_table_cell(value) for value in (external_headers or [])]
    ext = ext + [""] * max(0, width - len(ext))
    ext = ext[:width]

    if ext and any(ext):
        headers = ext
        data_rows = cleaned_rows
        # Avoid duplicating a header row that also appears in extract().
        if data_rows and [str(x).strip() for x in data_rows[0]] == [
            str(x).strip() for x in headers
        ]:
            data_rows = data_rows[1:]
    else:
        if len(cleaned_rows) < 2:
            return None
        headers = cleaned_rows[0]
        data_rows = cleaned_rows[1:]

    if not data_rows:
        return None

    nonempty = sum(
        bool(str(cell or "").strip()) for row in [headers, *data_rows] for cell in row
    )
    total_cells = max(width * (1 + len(data_rows)), 1)
    density = nonempty / total_cells
    if nonempty < max(4, width + 1) or density < 0.45:
        return None

    headers = [
        value if value else f"Column_{index + 1}" for index, value in enumerate(headers)
    ]

    markdown_lines = [
        "| " + " | ".join(_escape_markdown_table_cell(cell) for cell in headers) + " |",
        "| " + " | ".join("---" for _ in range(width)) + " |",
    ]

    for row in data_rows:
        markdown_lines.append(
            "| " + " | ".join(_escape_markdown_table_cell(cell) for cell in row) + " |"
        )

    return headers, data_rows, "\n".join(markdown_lines)


def _table_numeric_density(rows: list[list[str]]) -> float:
    values = [
        str(cell or "").strip()
        for row in rows
        for cell in row
        if str(cell or "").strip()
    ]
    if not values:
        return 0.0
    numeric = sum(
        bool(re.fullmatch(r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)%?", value))
        for value in values
    )
    return numeric / len(values)


def _bbox_iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    ra = pymupdf.Rect(a)
    rb = pymupdf.Rect(b)
    inter = ra & rb
    if inter.is_empty:
        return 0.0
    inter_area = max(float(inter.width * inter.height), 0.0)
    union = max(float(ra.width * ra.height + rb.width * rb.height - inter_area), 1.0)
    return inter_area / union


def _bbox_min_overlap_ratio(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Intersection divided by the smaller candidate area.

    Useful for de-duplicating one strategy's tight table bbox against another
    strategy's looser bbox for the same table.
    """

    ra = pymupdf.Rect(a)
    rb = pymupdf.Rect(b)
    inter = ra & rb
    if inter.is_empty:
        return 0.0
    inter_area = max(float(inter.width * inter.height), 0.0)
    smaller = max(
        min(
            float(ra.width * ra.height),
            float(rb.width * rb.height),
        ),
        1.0,
    )
    return inter_area / smaller


def _table_caption_rects(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Return likely table-caption rectangles on a digital PDF page.

    Borderless/text-based table detection is intentionally anchored to a real
    ``Table N`` / ``表 N`` caption. Running PyMuPDF's text/text strategy across
    the whole page can otherwise interpret ordinary article prose as a giant
    multi-column table (for example, splitting a title/abstract into 5-8 fake
    columns).
    """

    caption_re = re.compile(
        r"^\s*(?:table|tab\.?|表)\s*(?:\d+|[ivxlcdm]+)\b",
        re.IGNORECASE,
    )
    rects: list[pymupdf.Rect] = []

    try:
        blocks = text_lines(page)
    except (RuntimeError, ValueError):
        return rects

    for line_rect, text in blocks:
        flattened = re.sub(r"\s+", " ", str(text or "")).strip()
        if not flattened or not caption_re.match(flattened):
            continue
        rect = line_rect & page.rect
        if rect.is_empty or rect.is_infinite:
            continue
        rects.append(rect)

    return rects


def _caption_table_clips(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Search below captions, stopping at table rules or following prose."""

    captions = sorted(_table_caption_rects(page), key=lambda r: (r.y0, r.x0))
    if not captions:
        return []

    clips: list[pymupdf.Rect] = []
    ruled = ruled_regions(page, captions)
    lines = text_lines(page)
    page_height = float(page.rect.height)
    max_height = max(page_height * 0.55, 120.0)

    for index, caption in enumerate(captions):
        y0 = min(float(caption.y1) + 1.0, float(page.rect.y1))
        next_y0 = (
            float(captions[index + 1].y0) - 2.0
            if index + 1 < len(captions)
            else float(page.rect.y1)
        )
        y1 = min(next_y0, y0 + max_height, float(page.rect.y1))
        matching = [r.rect for r in ruled if 0 <= r.rect.y0 - caption.y1 <= 30]
        if matching:
            # Actual bottom rules stop both table detection and prose absorption.
            clips.append(min(matching, key=lambda r: r.y0))
            continue
        # No physical table boundary: stop before a full prose line. Prefer
        # keeping unstructured source text to inventing cells from sentences.
        prose_starts = [
            r.y0
            for r, text in lines
            if r.y0 > y0
            and r.y0 < y1
            and r.width > page.rect.width * 0.50
            and len(text.split()) >= 12
        ]
        if prose_starts:
            y1 = min(y1, min(prose_starts) - 1)
        if y1 - y0 < 24.0:
            continue

        # Most journal tables can span nearly the full page width. Keep a small
        # horizontal margin only to avoid page-edge artefacts.
        margin = max(float(page.rect.width) * 0.015, 4.0)
        clip = pymupdf.Rect(
            float(page.rect.x0) + margin,
            y0,
            float(page.rect.x1) - margin,
            y1,
        )
        if not clip.is_empty and not clip.is_infinite:
            clips.append(clip)

    return clips


def _has_interior_table_rules(page: pymupdf.Page) -> bool:
    """Cheap geometric pre-filter before running PyMuPDF find_tables().

    Skips pure-text pages that only contain header/footer horizontal bars or a
    full-page decorative frame, avoiding unnecessary O(pages) table scans.
    """
    pw = max(float(page.rect.width), 1.0)
    ph = max(float(page.rect.height), 1.0)
    top_band, bot_band = ph * 0.11, ph * 0.89
    h_ys: list[float] = []
    v_xs: list[float] = []
    try:
        drawings = page.get_drawings()
    except (RuntimeError, ValueError):
        return True
    for drawing in drawings:
        rect = drawing.get("rect")
        if not rect:
            continue
        w, h = float(rect.width), float(rect.height)
        # Ignore full-page decorative borders / watermarks.
        if w >= pw * 0.90 and h >= ph * 0.80:
            continue
        cy = (float(rect.y0) + float(rect.y1)) / 2.0
        if cy < top_band or cy > bot_band:
            continue
        if w >= 36.0 and h <= 3.0:
            h_ys.append(round(cy, 1))
        elif h >= 16.0 and w <= 3.0:
            v_xs.append(round((float(rect.x0) + float(rect.x1)) / 2.0, 1))
        elif w >= 36.0 and h >= 10.0:
            h_ys.extend([round(float(rect.y0), 1), round(float(rect.y1), 1)])
            v_xs.extend([round(float(rect.x0), 1), round(float(rect.x1), 1)])
    distinct_h: list[float] = []
    for y in sorted(h_ys):
        if not distinct_h or y - distinct_h[-1] > 4.0:
            distinct_h.append(y)
    distinct_v: list[float] = []
    for x in sorted(v_xs):
        if not distinct_v or x - distinct_v[-1] > 4.0:
            distinct_v.append(x)
    return len(distinct_h) >= 3 or (len(distinct_h) >= 2 and len(distinct_v) >= 2)


def extract_native_tables(
    page: pymupdf.Page,
) -> tuple[list[NativeTable], int]:
    """Extract ruled and borderless tables from a digital PDF page.

    Safety rule:
    - line-based strategies may scan the whole page (only when interior ruling
      lines exist);
    - text-based strategies are *never* run globally. They are only run below
      an explicit table caption. This prevents normal title/author/abstract text
      from being misclassified as one giant table.
    """

    has_rules = _has_interior_table_rules(page)
    caption_rects = _table_caption_rects(page)
    if not has_rules and not caption_rects:
        return [], 0

    # Safe global strategies: these depend on actual vector ruling lines.
    global_strategies: list[tuple[str, dict[str, Any]]] = (
        [
            ("lines", {}),
            (
                "lines_strict",
                {
                    "vertical_strategy": "lines_strict",
                    "horizontal_strategy": "lines_strict",
                },
            ),
        ]
        if has_rules
        else []
    )

    # Borderless / three-line table strategies. These are deliberately scoped
    # to regions beneath a Table N / 表 N caption.
    caption_strategies: list[tuple[str, dict[str, Any]]] = [
        (
            "text_text_caption",
            {
                "vertical_strategy": "text",
                "horizontal_strategy": "text",
                "min_words_vertical": 3,
                "min_words_horizontal": 1,
                "text_x_tolerance": 3,
                "text_y_tolerance": 3,
            },
        ),
        (
            "lines_text_caption",
            {
                "vertical_strategy": "lines",
                "horizontal_strategy": "text",
                "min_words_horizontal": 1,
            },
        ),
        (
            "text_lines_caption",
            {
                "vertical_strategy": "text",
                "horizontal_strategy": "lines",
                "min_words_vertical": 3,
            },
        ),
    ]

    candidates: list[tuple[float, NativeTable]] = []
    if caption_rects:
        for region in ruled_regions(page, caption_rects):
            rows = extract_ruled_rows(page, region) or extract_grouped_rows(
                page, region
            )
            built = _rows_to_markdown_table(rows) if rows else None
            if built:
                headers, data_rows, markdown = built
                candidates.append(
                    (
                        1000.0,
                        NativeTable(
                            table_index=0,
                            bbox=tuple(round(v, 2) for v in region.rect),
                            headers=headers,
                            rows=data_rows,
                            markdown=markdown,
                        ),
                    )
                )
    max_raw_detected = 0

    runs: list[tuple[str, dict[str, Any]]] = list(global_strategies)
    if caption_rects:
        for clip_index, clip in enumerate(_caption_table_clips(page), start=1):
            for strategy_name, base_kwargs in caption_strategies:
                kwargs = dict(base_kwargs)
                kwargs["clip"] = clip
                runs.append((f"{strategy_name}_{clip_index}", kwargs))

    for strategy_name, kwargs in runs:
        try:
            finder = page.find_tables(**kwargs)
            detected = list(getattr(finder, "tables", []) or [])
        except Exception:
            logger.debug(
                "PyMuPDF 表格策略失败 | page=%s | strategy=%s",
                page.number + 1,
                strategy_name,
                exc_info=True,
            )
            continue

        max_raw_detected = max(max_raw_detected, len(detected))

        for table in detected:
            try:
                raw_rows = table.extract() or []
                header = getattr(table, "header", None)
                header_names = list(getattr(header, "names", []) or [])
                header_external = bool(getattr(header, "external", False))

                built = _rows_to_markdown_table(
                    raw_rows,
                    external_headers=(header_names if header_external else None),
                )
                if built is None:
                    continue

                headers, data_rows, markdown = built
                width = len(headers)
                row_count = len(data_rows)

                bbox_raw = getattr(table, "bbox", None)
                if bbox_raw is None:
                    continue

                rect = pymupdf.Rect(bbox_raw) & page.rect
                if rect.is_empty or rect.is_infinite:
                    continue
                if any(
                    score >= 1000
                    and _bbox_min_overlap_ratio(tuple(rect), native.bbox) >= 0.5
                    for score, native in candidates
                ):
                    continue

                is_text_based = "text_" in strategy_name or "_text_" in strategy_name
                numeric_density = _table_numeric_density(data_rows)

                # Text-derived candidates need stronger structural evidence.
                # This rejects paragraph-like grids while keeping typical
                # scientific borderless tables such as Table 6.
                if is_text_based:
                    if row_count < 2 or width < 2:
                        continue

                    nonempty_per_row = [
                        sum(bool(str(cell or "").strip()) for cell in row)
                        for row in [headers, *data_rows]
                    ]
                    strong_rows = sum(
                        count >= max(2, width - 1) for count in nonempty_per_row
                    )
                    if strong_rows < max(2, int(len(nonempty_per_row) * 0.60)):
                        continue

                    # A very wide, prose-like candidate with almost no numeric
                    # content is usually article text, not a scientific table.
                    if width >= 5 and numeric_density < 0.08:
                        continue

                    # Avoid candidates covering almost the entire page. A true
                    # full-page table is normally caught by line strategies; a
                    # text-only candidate this large is much more likely prose.
                    page_area = max(float(page.rect.width * page.rect.height), 1.0)
                    area_ratio = float(rect.width * rect.height) / page_area
                    if area_ratio > 0.58:
                        continue

                native = NativeTable(
                    table_index=0,
                    bbox=(
                        round(float(rect.x0), 2),
                        round(float(rect.y0), 2),
                        round(float(rect.x1), 2),
                        round(float(rect.y1), 2),
                    ),
                    headers=headers,
                    rows=data_rows,
                    markdown=markdown,
                )

                nonempty = sum(
                    bool(str(cell or "").strip())
                    for row in [headers, *data_rows]
                    for cell in row
                )
                density = nonempty / max(width * (1 + row_count), 1)
                score = (
                    width * 2.0
                    + min(row_count, 20)
                    + density * 5.0
                    + numeric_density * 2.0
                    + (1.5 if strategy_name in {"lines", "lines_strict"} else 0.0)
                )
                candidates.append((score, native))

            except Exception:
                logger.debug(
                    "PyMuPDF 表格候选结构化失败 | page=%s | strategy=%s",
                    page.number + 1,
                    strategy_name,
                    exc_info=True,
                )

    # Highest-scoring candidate wins when strategies detect the same table.
    selected: list[tuple[float, NativeTable]] = []
    for score, candidate in sorted(candidates, key=lambda item: item[0], reverse=True):
        duplicate = any(
            _bbox_iou(candidate.bbox, existing.bbox) >= 0.60
            or _bbox_min_overlap_ratio(candidate.bbox, existing.bbox) >= 0.82
            for _, existing in selected
        )
        if duplicate:
            continue
        selected.append((score, candidate))

    selected.sort(key=lambda item: (item[1].bbox[1], item[1].bbox[0]))
    out: list[NativeTable] = []
    for index, (_, table) in enumerate(selected, start=1):
        table.table_index = index
        out.append(table)

    detected_count = len(out) if out else max_raw_detected
    return out, detected_count
