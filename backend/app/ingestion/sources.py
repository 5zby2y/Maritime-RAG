"""Resolve document metadata and image assets from the parser's sidecar files."""

import json
import logging
import re

from ..infra.storage import portable_path, resolve_source

logger = logging.getLogger(__name__)


def documents_and_assets(chunks: list[dict]) -> tuple[list[dict], list[dict]]:
    documents = {}
    assets = {}
    for row in chunks:
        doc_id = row["document_id"]
        if doc_id in documents:
            if documents[doc_id]["source_file"] != row["source_file"]:
                raise ValueError(f"相同 document_id 对应不同来源文件：{doc_id}")
            continue
        source = row.get("source_json")
        path = resolve_source(source)
        sidecar = {}
        if path is not None and path.is_file():
            sidecar = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(sidecar, dict):
                raise ValueError(f"解析 JSON 非对象：{path}")
            if sidecar.get("sha256") and sidecar["sha256"] != doc_id:
                raise ValueError(f"解析 JSON 与向量文档版本不一致：{path}")
        else:
            logger.warning("解析 JSON 不存在，仅保存切块已有来源：%s", source)
        markdown = path.with_suffix(".md") if path else None
        documents[doc_id] = {
            "document_id": doc_id,
            "source_file": row["source_file"],
            "source_pdf": portable_path(resolve_source(row.get("source_pdf"))),
            "source_json": portable_path(path),
            "markdown_path": portable_path(markdown)
            if markdown and markdown.is_file()
            else None,
            "title": row.get("title") or "",
            "document_version": row.get("document_version"),
            "author": row.get("author") or "",
            "source_sha256": doc_id if re.fullmatch(r"[0-9a-f]{64}", doc_id) else None,
            "page_count": len(sidecar["pages"]) if sidecar.get("pages") else None,
            "parser_version": sidecar.get("parser_version")
            or row.get("parser_version"),
            "metadata": {
                "parser_metadata": sidecar.get("metadata", {}),
                "source_json_available": bool(sidecar),
            },
        }
        for page in sidecar.get("pages", []):
            for asset in page.get("image_assets", []):
                if asset.get("error") or not asset.get("image_path"):
                    continue
                relative = asset["image_path"]
                image_file = portable_path(path.parent / relative)
                assets[(doc_id, relative)] = {
                    "version_id": doc_id,
                    "page_num": asset.get("page_num") or page["page_num"],
                    "image_path": relative,
                    "image_file": image_file,
                    "kind": asset.get("kind", "image"),
                    "caption": asset.get("caption") or "",
                    "bbox": asset.get("bbox"),
                    "width": asset.get("width") or None,
                    "height": asset.get("height") or None,
                    "extraction_method": asset.get("extraction_method"),
                    "metadata": asset,
                }
    return list(documents.values()), list(assets.values())
