"""离线全流程入库入口：解析 -> 切块 -> 向量化 -> PostgreSQL 原子入库。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from ..client.embedding_client import EmbeddingConfig
from ..config.logging import configure_logging
from ..config.settings import DATA_DIR
from ..repository.postgres_repo import DatabaseConfig
from .chunker import ChunkerConfig, chunk_directory
from .indexer import build_embeddings, import_vectors
from .models import ParserConfig
from .pdf_parser import collect_pdfs, process_pdf_batch

logger = logging.getLogger(__name__)


def ingest(
    input_path: str | Path,
    *,
    output_root: str | Path = DATA_DIR,
    publish: bool = False,
    parser_config: ParserConfig | None = None,
    chunker_config: ChunkerConfig | None = None,
    embedding_config: EmbeddingConfig | None = None,
    db_config: DatabaseConfig | None = None,
) -> dict[str, Any]:
    """执行完整离线入库流程：PDF 解析 → 结构化切块 → 向量化 → 可选发布入库。"""
    root = Path(output_root).expanduser().resolve()
    markdown_dir = root / "markdown"
    chunks_jsonl = root / "chunks" / "chunks.jsonl"
    embeddings_dir = root / "embeddings"

    in_resolved = Path(input_path).expanduser().resolve()
    in_root = in_resolved if in_resolved.is_dir() else in_resolved.parent
    pdfs = collect_pdfs(in_resolved)
    batch_sidecars = [
        markdown_dir / (p.relative_to(in_root).parent if in_resolved.is_dir() else Path()) / p.stem / f"{p.stem}.json"
        for p in pdfs
    ]

    parsed = process_pdf_batch(in_resolved, markdown_dir, config=parser_config or ParserConfig())
    chunked = chunk_directory(
        markdown_dir, chunks_jsonl, config=chunker_config or ChunkerConfig(), include_paths=batch_sidecars
    )
    embedded = build_embeddings(chunks_jsonl, embeddings_dir, config=embedding_config or EmbeddingConfig())
    indexed = import_vectors(embeddings_dir, config=db_config) if publish else None
    return {
        "documents": len(parsed),
        "chunks": chunked,
        "embeddings": embedded,
        "index": indexed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DATA_DIR / "pdfs")
    parser.add_argument("--output-root", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--publish",
        action="store_true",
        help="将生成的向量批次写入 PostgreSQL 知识库",
    )
    args = parser.parse_args()
    configure_logging()
    result = ingest(args.input, output_root=args.output_root, publish=args.publish)
    logger.info("离线入库流程完成：%s", result)


if __name__ == "__main__":
    main()
