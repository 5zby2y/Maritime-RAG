"""LangChain BaseLoader wrapping Maritime-RAG's native PyMuPDF parser."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document


class MaritimePDFLoader(BaseLoader):
    """LangChain BaseLoader wrapping Maritime-RAG's native PyMuPDF parser.

    Yields standard `Document` instances (one per page by default, or one per block
    when ``mode="block"``) carrying full maritime parsing provenance metadata.
    """

    def __init__(
        self,
        file_path: str | Path,
        *,
        mode: Literal["page", "block"] = "page",
        min_text_chars: int = 40,
        extract_tables: bool = True,
        parser_fn: Callable[..., Any] | None = None,
    ):
        if mode not in ("page", "block"):
            raise ValueError("mode 必须为 'page' 或 'block'")
        self.file_path = Path(file_path).expanduser().resolve()
        self.mode = mode
        self.min_text_chars = min_text_chars
        self.extract_tables = extract_tables
        self._parser_fn = parser_fn

    def _parse(self) -> dict[str, Any]:
        if self._parser_fn is not None:
            parsed = self._parser_fn(
                self.file_path,
                min_text_chars=self.min_text_chars,
                extract_tables=self.extract_tables,
            )
        else:
            from .parser import parse_pdf

            parsed = parse_pdf(
                self.file_path,
                min_text_chars=self.min_text_chars,
                extract_tables=self.extract_tables,
            )
        if hasattr(parsed, "to_dict"):
            return parsed.to_dict()
        if isinstance(parsed, dict):
            return parsed
        raise TypeError("PDF 解析结果必须为 ParsedDocument 或 dict")

    def lazy_load(self) -> Iterator[Document]:
        parsed = self._parse()
        pages = parsed.get("pages") or []
        doc_meta = parsed.get("metadata") or {}
        base_meta = {
            "source_file": parsed.get("file_name") or self.file_path.name,
            "file_path": parsed.get("file_path") or str(self.file_path),
            "sha256": parsed.get("sha256") or "",
            "parser_version": parsed.get("parser_version") or "",
            "page_count": int(parsed.get("page_count") or len(pages)),
            "title": doc_meta.get("title") or "",
            "author": doc_meta.get("author") or "",
            "document_metadata": dict(doc_meta),
        }

        for page in pages:
            page_num = int(page["page_num"])
            native_tables = page.get("native_tables") or []
            image_assets = page.get("image_assets") or []
            page_meta = {
                **base_meta,
                "page_num": page_num,
                "layout": page.get("layout") or "unknown",
                "route": page.get("route") or "pymupdf",
                "native_tables_count": len(native_tables),
                "image_assets_count": len(image_assets),
                "quality": page.get("quality") or {},
            }
            if self.mode == "block" and page.get("blocks"):
                for block in page["blocks"]:
                    block_text = str(block.get("text") or "").strip()
                    if not block_text:
                        continue
                    block_index = block.get("block_index")
                    yield Document(
                        id=(
                            f"{base_meta['sha256'][:16]}:p{page_num}:b{block_index}"
                            if base_meta["sha256"]
                            else None
                        ),
                        page_content=block_text,
                        metadata={
                            **page_meta,
                            "block_index": block_index,
                            "role": block.get("role", "body"),
                            "section_level": block.get("section_level"),
                            "parsed_page": page,
                        },
                    )
            else:
                yield Document(
                    id=(
                        f"{base_meta['sha256'][:16]}:p{page_num}"
                        if base_meta["sha256"]
                        else None
                    ),
                    page_content=str(page.get("text") or ""),
                    metadata={
                        **page_meta,
                        "parsed_page": page,
                    },
                )


__all__ = [
    "MaritimePDFLoader",
]
