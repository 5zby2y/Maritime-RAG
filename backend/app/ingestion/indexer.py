"""Import the published embedding generation into PostgreSQL atomically.

Run via CLI: python -m backend.app.cli import
Existing identical runs are verified and reused. No embedding model is loaded.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..core.config import ENV_FILE, PROJECT_ROOT
from ..infra.db import DatabaseConfig, inspect_database
from ..infra.document_repo import read_catalog
from ..infra.embedding_store import published_run
from ..infra.index_repo import import_generation
from .sources import documents_and_assets
from .validation import read_validated_chunks, validate_manifest, validate_vectors

logger = logging.getLogger(__name__)


@contextmanager
def validated_generation(
    root: str | Path, *, expected_run: str | Path | None = None
) -> Iterator[tuple[Path, dict, list[dict], np.ndarray]]:
    """Pin current.json once and keep its mapped vectors alive through the transaction."""
    run, manifest = published_run(root)
    if expected_run is not None and Path(expected_run).resolve() != run:
        raise RuntimeError("已发布的向量批次已切换，未导入其他任务的结果")
    validate_manifest(run, manifest)
    vectors = np.load(run / "vectors.npy", mmap_mode="r", allow_pickle=False)
    try:
        validate_vectors(vectors, manifest)
        chunks = read_validated_chunks(run, manifest)
        logger.info(
            "文件校验完成 | run=%s | chunks=%s | dimension=1024", run.name, len(chunks)
        )
        yield run, manifest, chunks, vectors
    finally:
        vectors._mmap.close()


def import_vectors(
    embedding_dir: str | Path = PROJECT_ROOT / "data/embeddings",
    *,
    config: DatabaseConfig | None = None,
    expected_run: str | Path | None = None,
) -> dict:
    with validated_generation(embedding_dir, expected_run=expected_run) as (
        run,
        manifest,
        chunks,
        vectors,
    ):
        config = config or DatabaseConfig.load()
        if not inspect_database(config)["ready"]:
            raise RuntimeError(
                "数据库未初始化，请先运行 python -m backend.app.cli database --init"
            )
        documents, assets = documents_and_assets(chunks)
        catalog = read_catalog()
        with config.connect() as connection, connection.cursor() as cursor:
            reused = import_generation(
                cursor,
                run=run,
                manifest=manifest,
                chunks=chunks,
                vectors=vectors,
                documents=documents,
                assets=assets,
                catalog=catalog,
            )
        logger.info(
            "入库事务提交成功 | documents=%s | chunks=%s | vectors=%s | assets=%s | run=%s",
            len(documents),
            len(chunks),
            len(chunks),
            len(assets),
            run.name,
        )
        return {
            "run_id": run.name,
            "documents": len(documents),
            "chunks": len(chunks),
            "vectors": len(chunks),
            "assets": len(assets),
            "reused": reused,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedding-dir", type=Path, default=PROJECT_ROOT / "data/embeddings"
    )
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    try:
        import_vectors(args.embedding_dir, config=DatabaseConfig.load(args.env_file))
    except KeyboardInterrupt:
        logger.warning("导入中断，未提交的事务已回滚。")
        raise SystemExit(130)
    except Exception as exc:
        if isinstance(exc, (ValueError, RuntimeError, OSError)):
            logger.error("入库未完成：%s", exc)
        else:
            logger.error(
                "入库未完成：%s；请检查数据库约束、权限和配置。", type(exc).__name__
            )
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
