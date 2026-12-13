"""Write one validated batch through the caller's PostgreSQL transaction."""

import logging
from pathlib import Path

import numpy as np
from psycopg import sql
from psycopg.types.json import Jsonb

from ..core.storage import sha256_text
from .documents import lock_catalog, register_version

logger = logging.getLogger(__name__)

CHUNK_COLUMNS = (
    "chunk_id",
    "version_id",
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


def _chunk_values(row: dict) -> tuple:
    """Map a validated chunk to the COPY column order without revalidating it."""
    values = {
        **row,
        "version_id": row["document_id"],
        "embedding_text_sha256": sha256_text(row["embedding_text"]),
        "section": row.get("section") or "",
        "subsection": row.get("subsection") or "",
        "overlap_tokens": row.get("overlap_tokens", 0),
        "short_chunk": row.get("short_chunk", False),
        "formula_group": row.get("formula_group", False),
        # Preserve source, parser version and any future fields without schema loss.
        "metadata": {
            key: value for key, value in row.items() if key not in CHUNK_COLUMNS
        },
    }
    for key in JSON_COLUMNS - {"metadata", "table_headers"}:
        values[key] = row.get(key, [])
    return tuple(
        Jsonb(values[key])
        if key in JSON_COLUMNS and values.get(key) is not None
        else values.get(key)
        for key in CHUNK_COLUMNS
    )


def _write_assets(cursor, rows: list[dict]) -> None:
    columns = (
        "version_id",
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
    )
    if not rows:
        return
    query = sql.SQL(
        "INSERT INTO maritime_rag_v2_lite.document_assets ({}) VALUES ({}) ON CONFLICT (version_id,image_path) DO NOTHING"
    ).format(
        sql.SQL(",").join(map(sql.Identifier, columns)),
        sql.SQL(",").join(sql.Placeholder() for _ in columns),
    )
    cursor.executemany(
        query,
        [
            tuple(
                Jsonb(row.get(key))
                if key in {"metadata", "bbox"} and row.get(key) is not None
                else row.get(key)
                for key in columns
            )
            for row in rows
        ],
    )


def _write_chunks(cursor, chunks: list[dict]) -> None:
    cursor.execute(
        "CREATE TEMP TABLE import_chunks (LIKE maritime_rag_v2_lite.chunks INCLUDING DEFAULTS) ON COMMIT DROP"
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
            "INSERT INTO maritime_rag_v2_lite.chunks ({}) SELECT {} FROM import_chunks WHERE true ON CONFLICT (chunk_id) DO NOTHING"
        ).format(columns, columns)
    )
    cursor.execute("""SELECT count(*) FROM import_chunks i JOIN maritime_rag_v2_lite.chunks c
        USING (chunk_id) WHERE c.version_id<>i.version_id
        OR c.embedding_text_sha256<>i.embedding_text_sha256
        OR c.chunk_index<>i.chunk_index OR c.chunker_version<>i.chunker_version
        OR c.text<>i.text OR c.page_start<>i.page_start OR c.page_end<>i.page_end""")
    if cursor.fetchone()[0]:
        raise RuntimeError("已有 chunk_id 对应不同正文或来源，事务回滚")


def _register_run(cursor, run: Path, manifest: dict) -> None:
    run_id, model_id = run.name, manifest["cache_namespace"]
    cursor.execute(
        """INSERT INTO maritime_rag_v2_lite.embedding_models
        (model_id,model_name,embedding_version,model_identity) VALUES (%s,%s,%s,%s)
        ON CONFLICT (model_id) DO NOTHING""",
        (
            model_id,
            manifest["model"],
            manifest["embedding_version"],
            Jsonb(manifest["model_identity"]),
        ),
    )
    cursor.execute(
        "SELECT model_identity FROM maritime_rag_v2_lite.embedding_models WHERE model_id=%s",
        (model_id,),
    )
    if cursor.fetchone()[0] != manifest["model_identity"]:
        raise RuntimeError("已保存的模型身份不一致，事务回滚")
    cursor.execute(
        """INSERT INTO maritime_rag_v2_lite.embedding_runs
        (run_id,model_id,source_run_path,expected_rows,chunks_sha256,vectors_sha256,manifest)
        VALUES (%s,%s,%s,%s,%s,%s,%s)""",
        (
            run_id,
            model_id,
            str(run),
            manifest["rows"],
            manifest["chunks_sha256"],
            manifest["vectors_sha256"],
            Jsonb(manifest),
        ),
    )


def _write_vectors(
    cursor, run_id: str, model_id: str, chunks: list[dict], vectors: np.ndarray
) -> None:
    with (
        cursor.copy("""COPY maritime_rag_v2_lite.chunk_embeddings
        (run_id,model_id,chunk_id,embedding_text_sha256,vector_row,embedding) FROM STDIN""") as copy
    ):
        for index, row in enumerate(chunks):
            # pgvector accepts its textual representation with exact float32 values.
            vector = "[" + ",".join(str(float(value)) for value in vectors[index]) + "]"
            copy.write_row(
                (
                    run_id,
                    model_id,
                    row["chunk_id"],
                    sha256_text(row["embedding_text"]),
                    index,
                    vector,
                )
            )
            if (index + 1) % 500 == 0:
                logger.info(
                    "写入向量 %s/%s（事务尚未提交）",
                    index + 1,
                    len(chunks),
                )


def _verify_run(cursor, run_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
    cursor.execute(
        """SELECT count(*),min(vector_row),max(vector_row) FROM
        maritime_rag_v2_lite.chunk_embeddings WHERE run_id=%s""",
        (run_id,),
    )
    if cursor.fetchone() != (len(chunks), 0, len(chunks) - 1):
        raise RuntimeError("入库向量数量或行号不完整，事务回滚")
    cursor.execute(
        """SELECT e.chunk_id,e.embedding_text_sha256,e.vector_row,e.embedding::text FROM
        maritime_rag_v2_lite.chunk_embeddings e WHERE e.run_id=%s ORDER BY e.vector_row""",
        (run_id,),
    )
    for actual, row in zip(cursor, chunks, strict=True):
        if actual[:3] != (
            row["chunk_id"],
            sha256_text(row["embedding_text"]),
            row["vector_row"],
        ):
            raise RuntimeError("数据库切块与文件行对应不一致，事务回滚")
        stored = np.fromstring(actual[3].strip("[]"), sep=",", dtype=np.float32)
        if not np.array_equal(stored, vectors[row["vector_row"]]):
            raise RuntimeError("数据库向量与文件内容不同，事务回滚")


def _check_existing(cursor, run_id: str, manifest: dict) -> bool:
    model_id = manifest["cache_namespace"]
    cursor.execute(
        """SELECT model_id,expected_rows,chunks_sha256,vectors_sha256,status
        FROM maritime_rag_v2_lite.embedding_runs WHERE run_id=%s FOR UPDATE""",
        (run_id,),
    )
    existing = cursor.fetchone()
    expected = (
        model_id,
        manifest["rows"],
        manifest["chunks_sha256"],
        manifest["vectors_sha256"],
        "ready",
    )
    if existing and existing != expected:
        raise RuntimeError("该 run_id 已存在但数据或状态不同，未覆盖原批次")
    return bool(existing)


def _activate(cursor, run_id: str, *, reused: bool) -> None:
    if not reused:
        cursor.execute(
            "UPDATE maritime_rag_v2_lite.embedding_runs SET status='ready',completed_at=now() WHERE run_id=%s",
            (run_id,),
        )
    cursor.execute(
        "UPDATE maritime_rag_v2_lite.embedding_runs SET is_current=false WHERE is_current AND run_id<>%s",
        (run_id,),
    )
    cursor.execute(
        "UPDATE maritime_rag_v2_lite.embedding_runs SET is_current=true WHERE run_id=%s",
        (run_id,),
    )


def import_generation(
    cursor,
    *,
    run: Path,
    manifest: dict,
    chunks: list[dict],
    vectors: np.ndarray,
    documents: list[dict],
    assets: list[dict],
    catalog: dict,
) -> bool:
    """Verify both reused and new runs before switching the active pointer."""
    lock_catalog(cursor)
    cursor.execute(
        "SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid=e.extnamespace WHERE e.extname='vector'"
    )
    extension_schema = cursor.fetchone()[0]
    cursor.execute(
        sql.SQL("SET LOCAL search_path TO maritime_rag_v2_lite, {}, pg_catalog").format(
            sql.Identifier(extension_schema)
        )
    )
    reused = _check_existing(cursor, run.name, manifest)
    if not reused:
        for document in documents:
            register_version(cursor, document, catalog)
        _write_assets(cursor, assets)
        _write_chunks(cursor, chunks)
        _register_run(cursor, run, manifest)
        _write_vectors(cursor, run.name, manifest["cache_namespace"], chunks, vectors)
    _verify_run(cursor, run.name, chunks, vectors)
    _activate(cursor, run.name, reused=reused)
    return reused
