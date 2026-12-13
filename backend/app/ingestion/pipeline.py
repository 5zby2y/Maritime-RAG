"""Run the existing parse -> chunk -> embed -> index stages in order."""

import argparse
import logging
from pathlib import Path

from ..core.config import DATA_DIR, configure_logging


def ingest(input_path, *, output_root=DATA_DIR, publish=False):
    from .chunker import chunk_directory
    from .embedder import build_embeddings
    from .indexer import import_vectors
    from .parser import process_pdf_batch

    root = Path(output_root)
    markdown = root / "markdown"
    chunks = root / "chunks" / "chunks.jsonl"
    embeddings = root / "embeddings"
    parsed = process_pdf_batch(input_path, markdown)
    chunked = chunk_directory(markdown, chunks)
    embedded = build_embeddings(chunks, embeddings)
    indexed = (
        import_vectors(embeddings, expected_run=embedded["output_run"])
        if publish
        else None
    )
    return {
        "documents": len(parsed),
        "chunks": chunked,
        "embeddings": embedded,
        "index": indexed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DATA_DIR / "pdfs")
    parser.add_argument("--output-root", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--publish", action="store_true", help="Write the generated batch to PostgreSQL"
    )
    args = parser.parse_args()
    configure_logging()
    result = ingest(args.input, output_root=args.output_root, publish=args.publish)
    logging.getLogger(__name__).info("离线入库流程完成：%s", result)


if __name__ == "__main__":
    main()
