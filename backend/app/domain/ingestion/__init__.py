"""Domain ingestion package: parser, chunker, embedder, indexer, BaseLoader, and BaseDocumentTransformer."""

from __future__ import annotations

from .assets import (
    ImageAsset,
    asset_insertions,
    export_document_assets,
    image_markdown,
)
from .chunker import (
    CHUNKER_VERSION,
    MIN_ADAPTIVE_OVERLAP,
    ChunkerConfig,
    Unit,
    chunk_directory,
    chunk_document,
    chunk_files,
    clean_text,
    document_units,
    split_table_row,
)
from .cleaner import normalize_text
from .embedder import build_embeddings
from .indexer import import_vectors
from .loader import MaritimePDFLoader
from .models import PageQuality, ParsedDocument, ParsedPage, TextBlock
from .parser import (
    PARSER_VERSION,
    collect_pdfs,
    evaluate_page_complexity,
    export_equation_sources,
    parse_pdf,
    planned_json_path,
    planned_markdown_path,
    process_pdf,
    process_pdf_batch,
    process_pdf_batch_with_paths,
    save_json,
    save_markdown,
)
from .splitter import MaritimeChunkTransformer, MaritimeStructureSplitter
from .tables import NativeTable, extract_native_tables

__all__ = [
    "CHUNKER_VERSION",
    "MIN_ADAPTIVE_OVERLAP",
    "PARSER_VERSION",
    "ChunkerConfig",
    "ImageAsset",
    "MaritimeChunkTransformer",
    "MaritimePDFLoader",
    "MaritimeStructureSplitter",
    "NativeTable",
    "PageQuality",
    "ParsedDocument",
    "ParsedPage",
    "TextBlock",
    "Unit",
    "asset_insertions",
    "build_embeddings",
    "chunk_directory",
    "chunk_document",
    "chunk_files",
    "clean_text",
    "collect_pdfs",
    "document_units",
    "evaluate_page_complexity",
    "export_document_assets",
    "export_equation_sources",
    "extract_native_tables",
    "image_markdown",
    "import_vectors",
    "normalize_text",
    "parse_pdf",
    "planned_json_path",
    "planned_markdown_path",
    "process_pdf",
    "process_pdf_batch",
    "process_pdf_batch_with_paths",
    "save_json",
    "save_markdown",
    "split_table_row",
]
