"""LangChain BaseDocumentTransformer wrapping Maritime-RAG's structure-aware chunker."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.documents import BaseDocumentTransformer, Document

from ...infra.token_counter import TokenCounter
from .chunker import ChunkerConfig, chunk_document


class MaritimeChunkTransformer(BaseDocumentTransformer):
    """LangChain BaseDocumentTransformer wrapping Maritime-RAG's structure-aware chunker.

    Accepts either:
    - Page/block `Document` objects produced by `MaritimePDFLoader`,
    - `Document` objects carrying a full parser dict in `metadata["parsed_document"]`, or
    - `Document` objects referencing a parser sidecar path in `metadata["source_json"]`.

    Produces standard `Document` chunks preserving `chunk_id`, `section_path`,
    `pages`, `source_file`, `token_count`, `embedding_text`, and provenance metadata.
    """

    def __init__(
        self,
        *,
        config: ChunkerConfig | None = None,
        counter: TokenCounter | None = None,
    ):
        self.config = config or ChunkerConfig()
        self.config.validate()
        self.counter = counter

    def _get_counter(self) -> TokenCounter:
        if self.counter is None:
            self.counter = TokenCounter.load(
                self.config.tokenizer_model,
                require_exact=self.config.require_exact_tokens,
            )
        return self.counter

    @staticmethod
    def _group_documents(
        documents: Sequence[Document],
    ) -> list[tuple[dict[str, Any], Path]]:
        grouped: list[tuple[dict[str, Any], Path]] = []
        by_key: dict[tuple[str, str], dict[str, Any]] = {}
        sources_by_key: dict[tuple[str, str], Path] = {}
        seen_pages_by_key: dict[tuple[str, str], set[int]] = {}
        ordered_keys: list[tuple[str, str]] = []

        for doc in documents:
            meta = dict(doc.metadata or {})
            if isinstance(meta.get("parsed_document"), dict):
                data = meta["parsed_document"]
                source_json = Path(
                    meta.get("source_json")
                    or data.get("file_path")
                    or data.get("file_name")
                    or "memory.json"
                )
                grouped.append((data, source_json))
                continue

            if meta.get("source_json") and Path(str(meta["source_json"])).is_file():
                json_path = Path(str(meta["source_json"])).expanduser().resolve()
                data = json.loads(json_path.read_text(encoding="utf-8-sig"))
                grouped.append((data, json_path))
                continue

            source_file = str(
                meta.get("source_file") or meta.get("file_name") or "document.pdf"
            )
            file_path = str(meta.get("file_path") or source_file)
            sha256 = str(meta.get("sha256") or "")
            if not sha256:
                sha256 = hashlib.sha256(
                    f"{source_file}:{file_path}".encode()
                ).hexdigest()
            key = (sha256, source_file)
            if key not in by_key:
                ordered_keys.append(key)
                doc_metadata = dict(meta.get("document_metadata") or {})
                if meta.get("title") and "title" not in doc_metadata:
                    doc_metadata["title"] = meta["title"]
                if meta.get("author") and "author" not in doc_metadata:
                    doc_metadata["author"] = meta["author"]
                by_key[key] = {
                    "parser_version": meta.get("parser_version") or "lc-loader",
                    "file_name": source_file,
                    "file_path": file_path,
                    "sha256": sha256,
                    "metadata": doc_metadata,
                    "pages": [],
                }
                sources_by_key[key] = Path(file_path).with_suffix(".json")
                seen_pages_by_key[key] = set()

            parsed_page = meta.get("parsed_page")
            if isinstance(parsed_page, dict) and "page_num" in parsed_page:
                page_num = int(parsed_page["page_num"])
                if page_num not in seen_pages_by_key[key]:
                    seen_pages_by_key[key].add(page_num)
                    by_key[key]["pages"].append(parsed_page)
            else:
                page_num = int(
                    meta.get("page_num") or (len(by_key[key]["pages"]) + 1)
                )
                if page_num not in seen_pages_by_key[key]:
                    seen_pages_by_key[key].add(page_num)
                    by_key[key]["pages"].append(
                        {
                            "page_num": page_num,
                            "layout": meta.get("layout", "single_column"),
                            "route": meta.get("route", "pymupdf"),
                            "text": doc.page_content,
                            "blocks": [],
                            "native_tables": [],
                            "image_assets": [],
                            "quality": meta.get("quality") or {"status": "ok"},
                        }
                    )

        for key in ordered_keys:
            data = by_key[key]
            data["pages"] = sorted(
                data["pages"], key=lambda p: int(p.get("page_num", 0))
            )
            grouped.append((data, sources_by_key[key]))
        return grouped

    def transform_documents(
        self, documents: Sequence[Document], **kwargs: Any
    ) -> list[Document]:
        counter = self._get_counter()
        result: list[Document] = []
        for sidecar_data, source_json in self._group_documents(documents):
            chunks, _report = chunk_document(
                sidecar_data, source_json, config=self.config, counter=counter
            )
            for chunk in chunks:
                metadata = {k: v for k, v in chunk.items() if k != "text"}
                result.append(
                    Document(
                        id=str(chunk["chunk_id"]),
                        page_content=str(chunk["text"]),
                        metadata=metadata,
                    )
                )
        return result


MaritimeStructureSplitter = MaritimeChunkTransformer

__all__ = [
    "ChunkerConfig",
    "MaritimeChunkTransformer",
    "MaritimeStructureSplitter",
]
