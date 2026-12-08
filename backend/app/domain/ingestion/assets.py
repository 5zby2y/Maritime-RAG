"""Native PDF image, figure, vector diagram, and scanned-page asset export."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

from .tables import NativeTable, extract_native_tables

__all__ = [
    "ImageAsset",
    "NativeTable",
    "_associate_captions",
    "asset_insertions",
    "export_document_assets",
    "extract_native_tables",
    "image_markdown",
]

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
