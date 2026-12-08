"""LangChain BaseLoader/BaseDocumentTransformer and LangGraph IngestionStateGraph."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, TypedDict

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import BaseDocumentTransformer, Document
from langgraph.graph import END, START, StateGraph

from ..infra.token_counter import TokenCounter
from .chunker import ChunkerConfig, chunk_document, chunk_files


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


class IngestionState(TypedDict, total=False):
    """LangGraph state for explicit-scope offline ingestion."""

    input_path: str
    output_root: str
    publish: bool
    parsed_json_paths: list[str]
    document_count: int
    chunk_report: dict[str, Any]
    embed_report: dict[str, Any]
    index_report: dict[str, Any] | None
    stage_timings: dict[str, float]


def _default_parse_batch(
    input_path: str | Path, markdown_dir: str | Path
) -> list[Path]:
    """Parse PDFs under input_path and return the exact sidecar JSON paths created."""
    from .parser import process_pdf_batch_with_paths

    _documents, json_paths = process_pdf_batch_with_paths(input_path, markdown_dir)
    return json_paths


def build_ingestion_graph(
    *,
    parse_fn: Callable[[str | Path, str | Path], Sequence[str | Path]] | None = None,
    chunk_fn: Callable[[Sequence[str | Path], Path], dict[str, Any]] | None = None,
    embed_fn: Callable[[Path, Path], dict[str, Any]] | None = None,
    index_fn: Callable[[Path], dict[str, Any]] | None = None,
    checkpointer=None,
):
    """Build and compile the LangGraph StateGraph for parse -> chunk -> embed -> (index).

    Explicitly threads ``parsed_json_paths`` from ``parse_node`` into ``chunk_node``
    so stale JSON files previously written to ``output_root/markdown`` can never leak
    into a single-file or scoped ingestion run (fixes review.md P1 #4).
    """

    def parse_node(state: IngestionState) -> IngestionState:
        started = perf_counter()
        output_root = Path(state["output_root"]).expanduser().resolve()
        markdown_dir = output_root / "markdown"
        runner = parse_fn or _default_parse_batch
        raw_paths = runner(state["input_path"], markdown_dir)
        json_paths = [str(Path(p).expanduser().resolve()) for p in raw_paths]
        timings = dict(state.get("stage_timings") or {})
        timings["parse"] = round(perf_counter() - started, 4)
        return {
            "parsed_json_paths": json_paths,
            "document_count": len(json_paths),
            "stage_timings": timings,
        }

    def chunk_node(state: IngestionState) -> IngestionState:
        started = perf_counter()
        output_root = Path(state["output_root"]).expanduser().resolve()
        chunks_jsonl = output_root / "chunks" / "chunks.jsonl"
        explicit_paths = list(state.get("parsed_json_paths") or [])
        if chunk_fn is not None:
            report = chunk_fn(explicit_paths, chunks_jsonl)
        else:
            report = chunk_files(explicit_paths, chunks_jsonl)
        timings = dict(state.get("stage_timings") or {})
        timings["chunk"] = round(perf_counter() - started, 4)
        return {
            "chunk_report": report,
            "stage_timings": timings,
        }

    def embed_node(state: IngestionState) -> IngestionState:
        started = perf_counter()
        output_root = Path(state["output_root"]).expanduser().resolve()
        chunks_jsonl = output_root / "chunks" / "chunks.jsonl"
        embeddings_dir = output_root / "embeddings"
        if embed_fn is not None:
            report = embed_fn(chunks_jsonl, embeddings_dir)
        else:
            from .embedder import build_embeddings

            report = build_embeddings(chunks_jsonl, embeddings_dir)
        timings = dict(state.get("stage_timings") or {})
        timings["embed"] = round(perf_counter() - started, 4)
        return {
            "embed_report": report,
            "index_report": None,
            "stage_timings": timings,
        }

    def route_after_embed(state: IngestionState) -> Literal["index_node", "end"]:
        return "index_node" if state.get("publish") else "end"

    def index_node(state: IngestionState) -> IngestionState:
        started = perf_counter()
        output_root = Path(state["output_root"]).expanduser().resolve()
        embeddings_dir = output_root / "embeddings"
        if index_fn is not None:
            report = index_fn(embeddings_dir)
        else:
            from .indexer import import_vectors

            report = import_vectors(embeddings_dir)
        timings = dict(state.get("stage_timings") or {})
        timings["index"] = round(perf_counter() - started, 4)
        return {
            "index_report": report,
            "stage_timings": timings,
        }

    builder = StateGraph(IngestionState)
    builder.add_node("parse_node", parse_node)
    builder.add_node("chunk_node", chunk_node)
    builder.add_node("embed_node", embed_node)
    builder.add_node("index_node", index_node)

    builder.add_edge(START, "parse_node")
    builder.add_edge("parse_node", "chunk_node")
    builder.add_edge("chunk_node", "embed_node")
    builder.add_conditional_edges(
        "embed_node",
        route_after_embed,
        {
            "index_node": "index_node",
            "end": END,
        },
    )
    builder.add_edge("index_node", END)
    return builder.compile(checkpointer=checkpointer)


__all__ = [
    "IngestionState",
    "MaritimeChunkTransformer",
    "MaritimePDFLoader",
    "build_ingestion_graph",
]
