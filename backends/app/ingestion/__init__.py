"""离线 PDF 解析、图表提取、结构化切块、向量化与入库流水线。"""

from .chunker import ChunkerConfig, chunk_directory, chunk_document
from .indexer import VectorCache, build_embeddings, import_vectors, validated_generation
from .models import (
    ImageAsset,
    LayoutRegion,
    NativeTable,
    PageQuality,
    ParsedDocument,
    ParsedPage,
    ParserConfig,
    TextBlock,
)
from .pdf_parser import parse_pdf, process_pdf, process_pdf_batch
from .pipeline import ingest

__all__ = [
    "ChunkerConfig",
    "ImageAsset",
    "LayoutRegion",
    "NativeTable",
    "PageQuality",
    "ParsedDocument",
    "ParsedPage",
    "ParserConfig",
    "TextBlock",
    "VectorCache",
    "build_embeddings",
    "chunk_directory",
    "chunk_document",
    "import_vectors",
    "ingest",
    "parse_pdf",
    "process_pdf",
    "process_pdf_batch",
    "validated_generation",
]
