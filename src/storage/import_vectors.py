"""Import the published embedding generation into PostgreSQL atomically.

Run directly in PyCharm, or: python src/run.py import
Existing identical runs are verified and reused. No embedding model is loaded.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import PROJECT_ROOT


import argparse
from contextlib import contextmanager
import hashlib
import json
import logging
import re
from typing import Iterator

import numpy as np
from psycopg import sql
from psycopg.types.json import Jsonb

from database import DatabaseConfig, inspect_database
from embeddings import _published_run, _hash_file, read_chunks
from source_paths import portable_path, resolve_source

logger = logging.getLogger(__name__)
CHUNK_COLUMNS = (
    "chunk_id",
    "document_id",
    "chunk_index",
    "chunker_version",
    "content_type",
    "text",
    "embedding_text",
    "embedding_text_sha256",
    "section",
    "subsection",
    "section_path",
    "page_start",
    "page_end",
    "pages",
    "token_count",
    "token_count_mode",
    "tokenizer_model",
    "overlap_tokens",
    "short_chunk",
    "formula_group",
    "split_reason",
    "image_paths",
    "image_files",
    "table_ids",
    "table_row_start",
    "table_row_end",
    "table_headers",
    "block_refs",
    "metadata",
)
JSON_COLUMNS = {
    "section_path",
    "pages",
    "image_paths",
    "image_files",
    "table_ids",
    "table_headers",
    "block_refs",
    "metadata",
}


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json(value) -> Jsonb:
    # PostgreSQL cannot store NaN or embedded NUL characters in JSON/text.
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if "\\u0000" in encoded or "\x00" in encoded:
        raise ValueError("入库数据包含 NUL 字符")
    return Jsonb(value)


def _chunk_values(row: dict) -> tuple:
    required = ("document_id", "source_file", "chunker_version", "text", "token_count_mode")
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
    values = {
        **row,
        "embedding_text_sha256": _hash_text(row["embedding_text"]),
        "section": row.get("section") or "",
        "subsection": row.get("subsection") or "",
        "overlap_tokens": row.get("overlap_tokens", 0),
        "short_chunk": row.get("short_chunk", False),
        "formula_group": row.get("formula_group", False),
        # Preserve source, parser version and any future fields without schema loss.
        "metadata": {key: value for key, value in row.items() if key not in CHUNK_COLUMNS},
    }
    for key in JSON_COLUMNS - {"metadata", "table_headers"}:
        values[key] = row.get(key, [])
        if not isinstance(values[key], list):
            raise ValueError(f"{row['chunk_id']} 的 {key} 必须为列表")
    result = tuple(
        _json(values[key])
        if key in JSON_COLUMNS and values.get(key) is not None
        else values.get(key)
        for key in CHUNK_COLUMNS
    )
    _json(row)
    return result


@contextmanager
def validated_generation(root: str | Path) -> Iterator[tuple]:
    """Pin current.json once; validate every row before opening a write transaction."""
    run, manifest = _published_run(root)
    # Read the pinned run directly to avoid a concurrent current.json switch.
    for filename, key in (("chunks.jsonl", "chunks_sha256"), ("vectors.npy", "vectors_sha256")):
        if _hash_file(run / filename) != manifest[key]:
            raise ValueError(f"{filename} 校验失败，未导入")
    if (
        manifest.get("dimension") != 1024
        or manifest.get("dtype") != "float32"
        or manifest.get("normalized") is not True
        or manifest.get("metric") != "inner_product"
    ):
        raise ValueError("数据库要求归一化 float32 1024 维 inner_product 向量")
    identity = manifest.get("model_identity")
    model_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    if not isinstance(identity, dict) or model_id != manifest.get("cache_namespace"):
        raise ValueError("模型身份与 cache_namespace 不一致")
    vectors = np.load(run / "vectors.npy", mmap_mode="r", allow_pickle=False)
    try:
        if vectors.shape != (manifest["rows"], 1024) or vectors.dtype != np.dtype("float32"):
            raise ValueError("向量 shape/dtype 与 manifest 不一致")
        chunks, ids, positions = [], set(), set()
        for index, row in enumerate(read_chunks(run / "chunks.jsonl")):
            if row.get("vector_row") != index or index >= manifest["rows"]:
                raise ValueError("文本与向量行号不一致")
            position = (row.get("document_id"), row.get("chunker_version"), row.get("chunk_index"))
            if row["chunk_id"] in ids or position in positions:
                raise ValueError("切块 ID 或文档内索引重复")
            _chunk_values(row)
            ids.add(row["chunk_id"])
            positions.add(position)
            chunks.append(row)
        if len(chunks) != manifest["rows"]:
            raise ValueError("文本数量与向量数量不一致")
        for start in range(0, len(vectors), 1000):
            block = vectors[start : start + 1000]
            norms = np.linalg.norm(block.astype(np.float64), axis=1)
            if not np.all(np.isfinite(block)) or not np.all((norms >= 0.99) & (norms <= 1.01)):
                raise ValueError("向量包含异常值或未归一化")
        _json(manifest)
        logger.info("文件校验完成 | run=%s | chunks=%s | dimension=1024", run.name, len(chunks))
        yield run, manifest, chunks, vectors
    finally:
        vectors._mmap.close()


def _documents_and_assets(chunks: list[dict]) -> tuple[list[dict], list[dict]]:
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
            "markdown_path": portable_path(markdown) if markdown and markdown.is_file() else None,
            "title": row.get("title") or "",
            "author": row.get("author") or "",
            "source_sha256": doc_id if re.fullmatch(r"[0-9a-f]{64}", doc_id) else None,
            "page_count": len(sidecar["pages"]) if sidecar.get("pages") else None,
            "parser_version": sidecar.get("parser_version") or row.get("parser_version"),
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
                    "document_id": doc_id,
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


def _write_objects(cursor, table: str, rows: list[dict], columns: tuple, conflict: str) -> None:
    if not rows:
        return
    query = sql.SQL(
        "INSERT INTO maritime_rag.{} ({}) VALUES ({}) ON CONFLICT {} DO NOTHING"
    ).format(
        sql.Identifier(table),
        sql.SQL(",").join(map(sql.Identifier, columns)),
        sql.SQL(",").join(sql.Placeholder() for _ in columns),
        sql.SQL(conflict),
    )
    cursor.executemany(
        query,
        [
            tuple(
                _json(row.get(key))
                if key in {"metadata", "bbox"} and row.get(key) is not None
                else row.get(key)
                for key in columns
            )
            for row in rows
        ],
    )


def _verify_run(cursor, run_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
    cursor.execute(
        """SELECT count(*),min(vector_row),max(vector_row) FROM
        maritime_rag.chunk_embeddings WHERE run_id=%s""",
        (run_id,),
    )
    if cursor.fetchone() != (len(chunks), 0, len(chunks) - 1):
        raise RuntimeError("入库向量数量或行号不完整，事务回滚")
    cursor.execute(
        """SELECT e.chunk_id,e.embedding_text_sha256,e.vector_row,e.embedding::text FROM
        maritime_rag.chunk_embeddings e WHERE e.run_id=%s ORDER BY e.vector_row""",
        (run_id,),
    )
    for actual, row in zip(cursor.fetchall(), chunks):
        if actual[:3] != (row["chunk_id"], _hash_text(row["embedding_text"]), row["vector_row"]):
            raise RuntimeError("数据库切块与文件行对应不一致，事务回滚")
        stored = np.fromstring(actual[3].strip("[]"), sep=",", dtype=np.float32)
        if not np.array_equal(stored, vectors[row["vector_row"]]):
            raise RuntimeError("数据库向量与文件内容不同，事务回滚")


def import_vectors(
    embedding_dir: str | Path = PROJECT_ROOT / "data/embeddings",
    *,
    config: DatabaseConfig | None = None,
) -> dict:
    # Report missing local prerequisites before attempting a DB connection.
    _published_run(embedding_dir)
    config = config or DatabaseConfig.load()
    if not inspect_database(config)["ready"]:
        raise RuntimeError("数据库未初始化，请先运行 database.py")
    with validated_generation(embedding_dir) as (run, manifest, chunks, vectors):
        documents, assets = _documents_and_assets(chunks)
        run_id, model_id = run.name, manifest["cache_namespace"]
        with config.connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT pg_advisory_xact_lock(%s)", (7181945602,))
                cursor.execute(
                    "SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid=e.extnamespace WHERE e.extname='vector'"
                )
                extension_schema = cursor.fetchone()[0]
                cursor.execute(
                    sql.SQL("SET LOCAL search_path TO maritime_rag, {}, pg_catalog").format(
                        sql.Identifier(extension_schema)
                    )
                )
                cursor.execute(
                    """SELECT model_id,expected_rows,chunks_sha256,vectors_sha256,status
                    FROM maritime_rag.embedding_runs WHERE run_id=%s FOR UPDATE""",
                    (run_id,),
                )
                existing = cursor.fetchone()
                expected = (
                    model_id,
                    len(chunks),
                    manifest["chunks_sha256"],
                    manifest["vectors_sha256"],
                    "ready",
                )
                if existing:
                    if existing != expected:
                        raise RuntimeError("该 run_id 已存在但数据或状态不同，未覆盖原批次")
                    _verify_run(cursor, run_id, chunks, vectors)
                    logger.info("该批次已完整入库，跳过重复写入。")
                else:
                    _write_objects(
                        cursor,
                        "documents",
                        documents,
                        (
                            "document_id",
                            "source_file",
                            "source_pdf",
                            "source_json",
                            "markdown_path",
                            "title",
                            "author",
                            "source_sha256",
                            "page_count",
                            "parser_version",
                            "metadata",
                        ),
                        "(document_id)",
                    )
                    _write_objects(
                        cursor,
                        "document_assets",
                        assets,
                        (
                            "document_id",
                            "page_num",
                            "image_path",
                            "image_file",
                            "kind",
                            "caption",
                            "bbox",
                            "width",
                            "height",
                            "extraction_method",
                            "metadata",
                        ),
                        "(document_id,image_path)",
                    )
                    cursor.execute(
                        "CREATE TEMP TABLE import_chunks (LIKE maritime_rag.chunks INCLUDING DEFAULTS) ON COMMIT DROP"
                    )
                    columns = sql.SQL(",").join(map(sql.Identifier, CHUNK_COLUMNS))
                    with cursor.copy(
                        sql.SQL("COPY import_chunks ({}) FROM STDIN").format(columns)
                    ) as copy:
                        for row in chunks:
                            copy.write_row(_chunk_values(row))
                    # Never overwrite historical chunks or mutate their text.
                    cursor.execute(
                        sql.SQL(
                            "INSERT INTO maritime_rag.chunks ({}) SELECT {} FROM import_chunks ON CONFLICT (chunk_id) DO NOTHING"
                        ).format(columns, columns)
                    )
                    cursor.execute("""SELECT count(*) FROM import_chunks i JOIN maritime_rag.chunks c
                        USING (chunk_id) WHERE c.document_id<>i.document_id
                        OR c.embedding_text_sha256<>i.embedding_text_sha256
                        OR c.chunk_index<>i.chunk_index OR c.chunker_version<>i.chunker_version
                        OR c.text<>i.text OR c.page_start<>i.page_start OR c.page_end<>i.page_end""")
                    if cursor.fetchone()[0]:
                        raise RuntimeError("已有 chunk_id 对应不同正文或来源，事务回滚")
                    cursor.execute(
                        """INSERT INTO maritime_rag.embedding_models
                        (model_id,model_name,embedding_version,model_identity) VALUES (%s,%s,%s,%s)
                        ON CONFLICT (model_id) DO NOTHING""",
                        (
                            model_id,
                            manifest["model"],
                            manifest["embedding_version"],
                            _json(manifest["model_identity"]),
                        ),
                    )
                    cursor.execute(
                        "SELECT model_identity FROM maritime_rag.embedding_models WHERE model_id=%s",
                        (model_id,),
                    )
                    if cursor.fetchone()[0] != manifest["model_identity"]:
                        raise RuntimeError("已保存的模型身份不一致，事务回滚")
                    cursor.execute(
                        """INSERT INTO maritime_rag.embedding_runs
                        (run_id,model_id,source_run_path,expected_rows,chunks_sha256,vectors_sha256,manifest)
                        VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                        (
                            run_id,
                            model_id,
                            str(run),
                            len(chunks),
                            manifest["chunks_sha256"],
                            manifest["vectors_sha256"],
                            _json(manifest),
                        ),
                    )
                    with (
                        cursor.copy("""COPY maritime_rag.chunk_embeddings
                        (run_id,model_id,chunk_id,embedding_text_sha256,vector_row,embedding) FROM STDIN""") as copy
                    ):
                        for index, row in enumerate(chunks):
                            # pgvector accepts its textual representation with exact float32 values.
                            vector = (
                                "[" + ",".join(str(float(value)) for value in vectors[index]) + "]"
                            )
                            copy.write_row(
                                (
                                    run_id,
                                    model_id,
                                    row["chunk_id"],
                                    _hash_text(row["embedding_text"]),
                                    index,
                                    vector,
                                )
                            )
                            if (index + 1) % 500 == 0:
                                logger.info(
                                    "写入向量 %s/%s（事务尚未提交）", index + 1, len(chunks)
                                )
                    _verify_run(cursor, run_id, chunks, vectors)
                    cursor.execute(
                        "UPDATE maritime_rag.embedding_runs SET status='ready',completed_at=now() WHERE run_id=%s",
                        (run_id,),
                    )
                cursor.execute(
                    "UPDATE maritime_rag.embedding_runs SET is_current=false WHERE is_current AND run_id<>%s",
                    (run_id,),
                )
                cursor.execute(
                    "UPDATE maritime_rag.embedding_runs SET is_current=true WHERE run_id=%s",
                    (run_id,),
                )
        logger.info(
            "入库事务提交成功 | documents=%s | chunks=%s | vectors=%s | assets=%s | run=%s",
            len(documents),
            len(chunks),
            len(chunks),
            len(assets),
            run_id,
        )
        return {
            "run_id": run_id,
            "documents": len(documents),
            "chunks": len(chunks),
            "vectors": len(chunks),
            "assets": len(assets),
            "reused": bool(existing),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", type=Path, default=PROJECT_ROOT / "data/embeddings")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    try:
        import_vectors(args.embedding_dir, config=DatabaseConfig.load(args.env_file))
    except KeyboardInterrupt:
        logger.warning("导入中断，未提交的事务已回滚。")
        raise SystemExit(130)
    except Exception as exc:
        if isinstance(exc, (ValueError, RuntimeError, OSError)):
            logger.error("入库未完成：%s", exc)
        else:
            logger.error("入库未完成：%s；请检查数据库约束、权限和配置。", type(exc).__name__)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
