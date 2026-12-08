"""Run the parse -> chunk -> embed -> index stages via LangGraph IngestionStateGraph."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..core.config import DATA_DIR, configure_logging
from .lc_pipeline import build_ingestion_graph


def ingest(input_path, *, output_root=DATA_DIR, publish=False):
    graph = build_ingestion_graph()
    final_state = graph.invoke(
        {
            "input_path": str(Path(input_path)),
            "output_root": str(Path(output_root)),
            "publish": bool(publish),
            "stage_timings": {},
        }
    )
    return {
        "documents": final_state["document_count"],
        "parsed_files": final_state.get("parsed_json_paths", []),
        "chunks": final_state["chunk_report"],
        "embeddings": final_state["embed_report"],
        "index": final_state.get("index_report"),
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
