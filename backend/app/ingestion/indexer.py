"""Validate the published generation, resolve sources and import it atomically."""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..core.config import ENV_FILE, PROJECT_ROOT
from ..core.storage import portable_path, resolve_source, sha256_file, sha256_json
from ..database.documents import read_catalog
from ..database.index import import_generation
from ..database.postgres import DatabaseConfig, inspect_database
from ..models.batch import published_run, read_chunks

logger = logging.getLogger(__name__)


def _validate_json(value) -> None:
    # PostgreSQL cannot store NaN or embedded NUL characters in JSON/text.
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if "\\u0000" in encoded or "\x00" in encoded:
        raise ValueError("入库数据包含 NUL 字符")


def _validate_chunk(row: dict) -> None:
    required = (
        "document_id",
        "source_file",
        "chunker_version",
        "text",
        "token_count_mode",
    )
    for key in required:
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{row['chunk_id']} 缺少 {key}")
    for key, minimum in (
        ("chunk_index", 0),
        ("page_start", 1),
        ("page_end", 1),
        ("token_count", 1),
    ):
        if type(row.get(key)) is not int or row[key] < minimum:
            raise ValueError(f"{row['chunk_id']} 的 {key} 不合法")
    if row["page_end"] < row["page_start"] or row.get("content_type") not in {
        "text",
        "table",
        "figure",
    }:
        raise ValueError(f"{row['chunk_id']} 页码或类型不合法")
    for key in (
        "section_path",
        "pages",
        "image_paths",
        "image_files",
        "table_ids",
        "block_refs",
    ):
        if not isinstance(row.get(key, []), list):
            raise ValueError(f"{row['chunk_id']} 的 {key} 必须为列表")  # noqa: TRY004
    _validate_json(row)


def validate_manifest(run: Path, manifest: dict) -> None:
    # Read the pinned run directly to avoid a concurrent current.json switch.
    for filename, key in (
        ("chunks.jsonl", "chunks_sha256"),
        ("vectors.npy", "vectors_sha256"),
    ):
        if sha256_file(run / filename) != manifest[key]:
            raise ValueError(f"{filename} 校验失败，未导入")
    if (
        manifest.get("dimension") != 1024
        or manifest.get("dtype") != "float32"
        or manifest.get("normalized") is not True
        or manifest.get("metric") != "inner_product"
    ):
        raise ValueError("数据库要求归一化 float32 1024 维 inner_product 向量")
    identity = manifest.get("model_identity")
    if not isinstance(identity, dict) or sha256_json(identity) != manifest.get(
        "cache_namespace"
    ):
        raise ValueError("模型身份与 cache_namespace 不一致")
    _validate_json(manifest)


def read_validated_chunks(run: Path, manifest: dict) -> list[dict]:
    chunks, ids, positions = [], set(), set()
    for index, row in enumerate(read_chunks(run / "chunks.jsonl")):
        if row.get("vector_row") != index or index >= manifest["rows"]:
            raise ValueError("文本与向量行号不一致")
        position = (
            row.get("document_id"),
            row.get("chunker_version"),
            row.get("chunk_index"),
        )
        if row["chunk_id"] in ids or position in positions:
            raise ValueError("切块 ID 或文档内索引重复")
        _validate_chunk(row)
        ids.add(row["chunk_id"])
        positions.add(position)
        chunks.append(row)
    if len(chunks) != manifest["rows"]:
        raise ValueError("文本数量与向量数量不一致")
    return chunks


def validate_vectors(vectors: np.ndarray, manifest: dict) -> None:
    if vectors.shape != (manifest["rows"], 1024) or vectors.dtype != np.dtype(
        "float32"
    ):
        raise ValueError("向量 shape/dtype 与 manifest 不一致")
    for start in range(0, len(vectors), 1000):
        block = vectors[start : start + 1000]
        norms = np.linalg.norm(block.astype(np.float64), axis=1)
        if not np.all(np.isfinite(block)) or not np.all(
            (norms >= 0.99) & (norms <= 1.01)
        ):
            raise ValueError("向量包含异常值或未归一化")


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
