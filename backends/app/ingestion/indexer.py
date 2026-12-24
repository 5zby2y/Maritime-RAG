"""Resumable embedding batch builder and atomic PostgreSQL vector importer."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import sqlite3
import tempfile
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from filelock import FileLock, Timeout

from ..client.embedding_client import (
    EMBEDDING_VERSION,
    MODEL_NAME,
    BGEBackend,
    EmbeddingConfig,
    TokenCounter,
    close_matrix,
    iter_batches,
    model_identity,
    normalize_vectors,
    published_run,
    read_chunks,
    resolve_model,
    runtime_environment,
)
from ..config.logging import configure_logging
from ..config.settings import DATA_DIR, ENV_FILE
from ..repository.file_storage import (
    atomic_json,
    portable_path,
    resolve_source,
    sha256_file,
    sha256_text,
)
from ..repository.postgres_repo import (
    SCHEMA,
    DatabaseConfig,
    inspect_database,
    read_catalog,
    register_version,
)

logger = logging.getLogger(__name__)

CHUNK_COLUMNS = (
    "chunk_id", "version_id", "chunk_index", "chunker_version", "content_type",
    "text", "embedding_text", "embedding_text_sha256", "section", "subsection",
    "section_path", "page_start", "page_end", "pages", "token_count",
    "token_count_mode", "tokenizer_model", "overlap_tokens", "short_chunk",
    "formula_group", "split_reason", "image_paths", "image_files", "table_ids",
    "table_row_start", "table_row_end", "table_headers", "block_refs", "metadata",
)
JSON_COLUMNS = {
    "section_path", "pages", "image_paths", "image_files",
    "table_ids", "table_headers", "block_refs", "metadata",
}
_ASSET_COLUMNS = (
    "version_id", "page_num", "image_path", "image_file", "kind", "caption",
    "bbox", "width", "height", "extraction_method", "metadata",
)


class VectorCache:
    """Persistent, namespaced SQLite cache so interrupted embedding runs resume cleanly."""

    def __init__(self, path: Path, namespace: str, dimension: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=30)
        try:
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("PRAGMA synchronous=NORMAL")
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS vectors ("
                "namespace TEXT, text_hash TEXT, dim INTEGER, data BLOB, PRIMARY KEY(namespace,text_hash))"
            )
        except Exception:
            self.connection.close()
            raise
        self.namespace = namespace
        self.dimension = dimension

    def decode(self, dimension: int, data: Any) -> np.ndarray | None:
        if dimension != self.dimension or not isinstance(data, bytes) or len(data) != self.dimension * 4:
            return None
        vec = np.frombuffer(data, dtype="<f4").copy()
        return vec if np.all(np.isfinite(vec)) and 0.99 < float(np.linalg.norm(vec)) < 1.01 else None

    def get_many(self, texts: Iterable[str]) -> dict[str, np.ndarray]:
        digests = {sha256_text(text): text for text in texts}
        keys = list(digests)
        result: dict[str, np.ndarray] = {}
        for start in range(0, len(keys), 900):
            group = keys[start : start + 900]
            placeholders = ",".join("?" for _ in group)
            rows = self.connection.execute(
                f"SELECT text_hash,dim,data FROM vectors WHERE namespace=? AND text_hash IN ({placeholders})",
                [self.namespace, *group],
            )
            for digest, dim, data in rows:
                if (vec := self.decode(dim, data)) is not None:
                    result[digests[digest]] = vec
        return result

    def put_many(self, items: Iterable[tuple[str, np.ndarray]]) -> None:
        self.connection.executemany(
            "INSERT OR REPLACE INTO vectors VALUES (?,?,?,?)",
            ((self.namespace, sha256_text(t), self.dimension, np.asarray(v, dtype="<f4").tobytes()) for t, v in items),
        )

    def commit(self) -> None:
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()


def snapshot_input(source: Path, destination: Path) -> int:
    seen: set[str] = set()
    with destination.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(read_chunks(source)):
            cid = row["chunk_id"]
            if cid in seen:
                raise ValueError(f"重复 chunk_id：{cid}")
            seen.add(cid)
            row["vector_row"] = index
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    if not seen:
        raise ValueError("chunks.jsonl 没有内容，未加载 embedding 模型")
    return len(seen)


def validate_lengths(chunks: Path, counter: TokenCounter, config: EmbeddingConfig) -> dict[str, int]:
    lengths: dict[str, int] = {}
    for row in read_chunks(chunks):
        length = counter.count(row["embedding_text"])
        if length > config.max_length:
            raise ValueError(f"{row['chunk_id']}: {length} tokens > {config.max_length}；请用同一 tokenizer 重新切块，未截断文本。")
        lengths[row["chunk_id"]] = length
    logger.info("文本长度校验通过 | 最大 %s tokens | 上限 %s", max(lengths.values(), default=0), config.max_length)
    return lengths


def build_locked(input_path: Path, root: Path, config: EmbeddingConfig) -> dict[str, Any]:
    started = perf_counter()
    staging = Path(tempfile.mkdtemp(prefix=".building-", dir=root))
    matrix = cache = backend = None
    try:
        chunks = staging / "chunks.jsonl"
        count = snapshot_input(input_path, chunks)
        logger.info("开始向量化 | %s chunks | batch=%s | device=%s", count, config.batch_size, config.device)
        resolved = resolve_model(config)
        lengths = validate_lengths(chunks, TokenCounter.load(str(resolved), require_exact=True), config)
        identity = model_identity(resolved, config)
        namespace = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if config.cache_enabled:
            cache = VectorCache(root / "cache.sqlite3", namespace, config.dimension)
        matrix = np.lib.format.open_memmap(staging / "vectors.npy", mode="w+", dtype=np.float32, shape=(count, config.dimension))

        processed = hits = computed = 0
        inference_seconds = 0.0
        for batch in iter_batches(read_chunks(chunks), config.work_window):
            texts = list(dict.fromkeys(row["embedding_text"] for row in batch))
            vectors = cache.get_many(texts) if cache is not None else {}
            hits += sum(row["embedding_text"] in vectors for row in batch)
            text_lengths = {row["embedding_text"]: lengths[row["chunk_id"]] for row in batch}
            missing = sorted((t for t in texts if t not in vectors), key=text_lengths.__getitem__)
            if missing:
                backend = backend or BGEBackend(resolved, config)
                for pending in iter_batches(missing, config.batch_size):
                    t0 = perf_counter()
                    encoded = normalize_vectors(backend.encode(pending), len(pending), config.dimension)
                    inference_seconds += perf_counter() - t0
                    vectors.update(zip(pending, encoded))
                    computed += len(pending)
                    if cache is not None:
                        cache.put_many(zip(pending, encoded))
                        cache.commit()
            for row in batch:
                matrix[row["vector_row"]] = vectors[row["embedding_text"]]
            processed += len(batch)
            logger.info(
                "向量化 %s/%s | 缓存命中 %s | 新计算 %s | %.2f rows/s",
                processed, count, hits, computed, processed / max(perf_counter() - started, 0.001),
            )
        close_matrix(matrix)
        matrix = None

        manifest = {
            "embedding_version": EMBEDDING_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
            "model": config.model_name,
            "resolved_model": str(resolved),
            "model_identity": identity,
            "cache_namespace": namespace,
            "config": asdict(config),
            "runtime_environment": runtime_environment(resolved, config),
            "rows": count,
            "dimension": config.dimension,
            "dtype": "float32",
            "normalized": True,
            "metric": "inner_product",
            "cache_hits": hits,
            "new_vectors": computed,
            "inference_seconds": round(inference_seconds, 3),
            "elapsed_seconds": round(perf_counter() - started, 3),
            "input_jsonl": str(input_path),
            "chunks_sha256": sha256_file(chunks),
            "vectors_sha256": sha256_file(staging / "vectors.npy"),
        }
        atomic_json(staging / "manifest.json", manifest)
        runs = root / "runs"
        runs.mkdir(exist_ok=True)
        final = runs / f"run_{uuid.uuid4().hex[:16]}"
        staging.replace(final)
        atomic_json(
            root / "current.json",
            {"run": final.relative_to(root).as_posix(), "manifest": "manifest.json", "rows": count, "dimension": config.dimension},
        )
        return {**manifest, "output_run": str(final)}
    finally:
        close_matrix(matrix)
        if cache is not None:
            cache.close()
        if backend is not None:
            backend.close()
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def build_embeddings(
    input_jsonl: str | Path,
    output_dir: str | Path,
    *,
    config: EmbeddingConfig | None = None,
) -> dict[str, Any]:
    """发布完整向量批次；中途中断的批次仍保留在本地 SQLite 缓存中可断点续跑。"""
    config = config or EmbeddingConfig()
    config.validate()
    input_path = Path(input_jsonl).expanduser().resolve()
    root = Path(output_dir).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"切块文件不存在：{input_path}")
    root.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(root / ".build.lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise RuntimeError(f"该目录已有向量化任务运行：{root}") from exc
    try:
        return build_locked(input_path, root, config)
    finally:
        lock.release()


def _validate_json_safe(value: Any) -> None:
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if "\\u0000" in encoded or "\x00" in encoded:
        raise ValueError("入库数据包含 NUL 字符")


def json_value(value: Any):
    from psycopg.types.json import Jsonb

    _validate_json_safe(value)
    return Jsonb(value)


def _validate_chunk_dict(row: dict[str, Any]) -> dict[str, Any]:
    cid = row["chunk_id"]
    for key in ("document_id", "source_file", "chunker_version", "text", "token_count_mode"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{cid} 缺少 {key}")
    for key, minimum in (("chunk_index", 0), ("page_start", 1), ("page_end", 1), ("token_count", 1)):
        if type(row.get(key)) is not int or row[key] < minimum:
            raise ValueError(f"{cid} 的 {key} 不合法")
    overlap = row.get("overlap_tokens", 0)
    if type(overlap) is not int or overlap < 0:
        raise ValueError(f"{cid} 的 overlap_tokens 不合法")
    if row["page_end"] < row["page_start"] or row.get("content_type") not in {"text", "table", "figure"}:
        raise ValueError(f"{cid} 页码或类型不合法")
    if row.get("table_headers") is not None and not isinstance(row["table_headers"], list):
        raise ValueError(f"{cid} 的 table_headers 必须为列表")

    values: dict[str, Any] = {
        **row,
        "version_id": row["document_id"],
        "embedding_text_sha256": sha256_text(row["embedding_text"]),
        "section": row.get("section") or "",
        "subsection": row.get("subsection") or "",
        "overlap_tokens": overlap,
        "short_chunk": row.get("short_chunk", False),
        "formula_group": row.get("formula_group", False),
        "metadata": {k: v for k, v in row.items() if k not in CHUNK_COLUMNS},
    }
    for key in JSON_COLUMNS - {"metadata", "table_headers"}:
        values[key] = row.get(key, [])
        if not isinstance(values[key], list):
            raise ValueError(f"{cid} 的 {key} 必须为列表")  # noqa: TRY004
    _validate_json_safe(row)
    return values


def chunk_values(row: dict[str, Any]) -> tuple[Any, ...]:
    values = _validate_chunk_dict(row)
    return tuple(
        json_value(values[k]) if k in JSON_COLUMNS and values.get(k) is not None else values.get(k)
        for k in CHUNK_COLUMNS
    )


@contextmanager
def validated_generation(root: str | Path) -> Iterator[tuple[Path, dict[str, Any], list[dict[str, Any]], np.ndarray]]:
    """Pin current.json and validate every chunk and vector before opening a DB transaction."""
    run, manifest = published_run(root)
    for filename, key in (("chunks.jsonl", "chunks_sha256"), ("vectors.npy", "vectors_sha256")):
        if sha256_file(run / filename) != manifest[key]:
            raise ValueError(f"{filename} 校验失败，未导入")
    if (manifest.get("dimension"), manifest.get("dtype"), manifest.get("normalized"), manifest.get("metric")) != (1024, "float32", True, "inner_product"):
        raise ValueError("数据库要求归一化 float32 1024 维 inner_product 向量")

    vectors = np.load(run / "vectors.npy", mmap_mode="r", allow_pickle=False)
    try:
        if vectors.shape != (manifest["rows"], 1024) or vectors.dtype != np.dtype("float32"):
            raise ValueError("向量 shape/dtype 与 manifest 不一致")
        chunks: list[dict[str, Any]] = []
        ids: set[str] = set()
        for index, row in enumerate(read_chunks(run / "chunks.jsonl")):
            if row.get("vector_row") != index or index >= manifest["rows"]:
                raise ValueError("文本与向量行号不一致")
            if row["chunk_id"] in ids:
                raise ValueError(f"切块 ID 重复：{row['chunk_id']}")
            _validate_chunk_dict(row)
            ids.add(row["chunk_id"])
            chunks.append(row)
        if len(chunks) != manifest["rows"]:
            raise ValueError("文本数量与向量数量不一致")
        for start in range(0, len(vectors), 1000):
            block = vectors[start : start + 1000]
            norms = np.linalg.norm(block.astype(np.float64), axis=1)
            if not np.all(np.isfinite(block)) or not np.all((norms >= 0.99) & (norms <= 1.01)):
                raise ValueError("向量包含异常值或未归一化")
        _validate_json_safe(manifest)
        logger.info("文件校验完成 | run=%s | chunks=%s | dimension=1024", run.name, len(chunks))
        yield run, manifest, chunks, vectors
    finally:
        close_matrix(vectors)


def documents_and_assets(chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    documents: dict[str, dict[str, Any]] = {}
    assets: dict[tuple[str, str], dict[str, Any]] = {}
    for row in chunks:
        doc_id = row["document_id"]
        if doc_id in documents:
            if documents[doc_id]["source_file"] != row["source_file"]:
                raise ValueError(f"相同 document_id 对应不同来源文件：{doc_id}")
            continue
        path = resolve_source(row.get("source_json"))
        sidecar: dict[str, Any] = {}
        if path is not None and path.is_file():
            sidecar = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(sidecar, dict):
                raise ValueError(f"解析 JSON 非对象：{path}")
            if sidecar.get("sha256") and sidecar["sha256"] != doc_id:
                raise ValueError(f"解析 JSON 与向量文档版本不一致：{path}")
        else:
            logger.warning("解析 JSON 不存在，仅保存切块已有来源：%s", row.get("source_json"))

        md = path.with_suffix(".md") if path else None
        documents[doc_id] = {
            "document_id": doc_id,
            "source_file": row["source_file"],
            "source_pdf": portable_path(resolve_source(row.get("source_pdf"))),
            "source_json": portable_path(path),
            "markdown_path": portable_path(md) if md and md.is_file() else None,
            "title": row.get("title") or "",
            "document_version": row.get("document_version"),
            "author": row.get("author") or "",
            "source_sha256": doc_id if re.fullmatch(r"[0-9a-f]{64}", doc_id) else None,
            "page_count": len(sidecar["pages"]) if sidecar.get("pages") else None,
            "parser_version": sidecar.get("parser_version") or row.get("parser_version"),
            "metadata": {"parser_metadata": sidecar.get("metadata", {}), "source_json_available": bool(sidecar)},
        }
        for page in sidecar.get("pages", []):
            for asset in page.get("image_assets", []):
                if asset.get("error") or not asset.get("image_path"):
                    continue
                rel = asset["image_path"]
                assets[(doc_id, rel)] = {
                    "version_id": doc_id,
                    "page_num": asset.get("page_num") or page["page_num"],
                    "image_path": rel,
                    "image_file": portable_path(path.parent / rel) if path else None,
                    "kind": asset.get("kind", "image"),
                    "caption": asset.get("caption") or "",
                    "bbox": asset.get("bbox"),
                    "width": asset.get("width") or None,
                    "height": asset.get("height") or None,
                    "extraction_method": asset.get("extraction_method"),
                    "metadata": asset,
                }
    return list(documents.values()), list(assets.values())


def write_objects(cursor: Any, table: str, rows: list[dict[str, Any]], columns: tuple[str, ...], conflict: str) -> None:
    if not rows:
        return
    from psycopg import sql

    query = sql.SQL(f"INSERT INTO {SCHEMA}.{{}} ({{}}) VALUES ({{}}) ON CONFLICT {{}} DO NOTHING").format(
        sql.Identifier(table),
        sql.SQL(",").join(map(sql.Identifier, columns)),
        sql.SQL(",").join(sql.Placeholder() for _ in columns),
        sql.SQL(conflict),
    )
    cursor.executemany(
        query,
        [
            tuple(json_value(row.get(k)) if k in {"metadata", "bbox"} and row.get(k) is not None else row.get(k) for k in columns)
            for row in rows
        ],
    )


def verify_run(cursor: Any, run_id: str, expected_rows: int) -> None:
    cursor.execute(f"SELECT count(*),min(vector_row),max(vector_row) FROM {SCHEMA}.chunk_embeddings WHERE run_id=%s", (run_id,))
    if cursor.fetchone() != (expected_rows, 0, expected_rows - 1):
        raise RuntimeError("入库向量数量或行号不完整，事务回滚")


def import_vectors(embedding_dir: str | Path = DATA_DIR / "embeddings", *, config: DatabaseConfig | None = None) -> dict[str, Any]:
    """Import a published embedding generation into PostgreSQL atomically."""
    from psycopg import sql

    config = config or DatabaseConfig.load()
    if not inspect_database(config)["ready"]:
        raise RuntimeError("数据库未初始化，请先运行 python -m backends.app.cli database --init")

    with validated_generation(embedding_dir) as (run, manifest, chunks, vectors):
        documents, assets = documents_and_assets(chunks)
        catalog = read_catalog()
        run_id, model_id = run.name, manifest["cache_namespace"]

        with config.connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(%s)", (7181945602,))
            cur.execute("SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid=e.extnamespace WHERE e.extname='vector'")
            ext_row = cur.fetchone()
            if ext_row is None:
                raise RuntimeError("数据库缺少 pgvector 扩展，请先初始化数据库")
            cur.execute(sql.SQL(f"SET LOCAL search_path TO {SCHEMA}, {{}}, pg_catalog").format(sql.Identifier(ext_row[0])))

            cur.execute(
                f"SELECT model_id,expected_rows,chunks_sha256,vectors_sha256,status FROM {SCHEMA}.embedding_runs WHERE run_id=%s FOR UPDATE",
                (run_id,),
            )
            existing = cur.fetchone()
            expected = (model_id, len(chunks), manifest["chunks_sha256"], manifest["vectors_sha256"], "ready")
            if existing:
                if existing != expected:
                    raise RuntimeError("该 run_id 已存在但数据或状态不同，未覆盖原批次")
                verify_run(cur, run_id, len(chunks))
                logger.info("该批次已完整入库，跳过重复写入。")
            else:
                for doc in documents:
                    register_version(cur, doc, catalog)
                write_objects(cur, "document_assets", assets, _ASSET_COLUMNS, "(version_id,image_path)")

                cur.execute(f"CREATE TEMP TABLE import_chunks (LIKE {SCHEMA}.chunks INCLUDING DEFAULTS) ON COMMIT DROP")
                cols = sql.SQL(",").join(map(sql.Identifier, CHUNK_COLUMNS))
                with cur.copy(sql.SQL("COPY import_chunks ({}) FROM STDIN").format(cols)) as copy:
                    for row in chunks:
                        copy.write_row(chunk_values(row))
                cur.execute(sql.SQL(f"INSERT INTO {SCHEMA}.chunks ({{}}) SELECT {{}} FROM import_chunks WHERE true ON CONFLICT (chunk_id) DO NOTHING").format(cols, cols))

                cur.execute(
                    f"INSERT INTO {SCHEMA}.embedding_models (model_id,model_name,embedding_version,model_identity) VALUES (%s,%s,%s,%s) ON CONFLICT (model_id) DO NOTHING",
                    (model_id, manifest["model"], manifest["embedding_version"], json_value(manifest["model_identity"])),
                )
                cur.execute(
                    f"INSERT INTO {SCHEMA}.embedding_runs (run_id,model_id,source_run_path,expected_rows,chunks_sha256,vectors_sha256,manifest) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                    (run_id, model_id, str(run), len(chunks), manifest["chunks_sha256"], manifest["vectors_sha256"], json_value(manifest)),
                )
                with cur.copy(f"COPY {SCHEMA}.chunk_embeddings (run_id,model_id,chunk_id,embedding_text_sha256,vector_row,embedding) FROM STDIN") as copy:
                    for index, row in enumerate(chunks):
                        vec_literal = "[" + ",".join(str(float(v)) for v in vectors[index]) + "]"
                        copy.write_row((run_id, model_id, row["chunk_id"], sha256_text(row["embedding_text"]), index, vec_literal))
                verify_run(cur, run_id, len(chunks))
                cur.execute(f"UPDATE {SCHEMA}.embedding_runs SET status='ready',completed_at=now() WHERE run_id=%s", (run_id,))

            cur.execute(f"UPDATE {SCHEMA}.embedding_runs SET is_current=false WHERE is_current AND run_id<>%s", (run_id,))
            cur.execute(f"UPDATE {SCHEMA}.embedding_runs SET is_current=true WHERE run_id=%s", (run_id,))

        logger.info("入库事务提交成功 | documents=%s | chunks=%s | vectors=%s | assets=%s | run=%s", len(documents), len(chunks), len(chunks), len(assets), run_id)
        return {"run_id": run_id, "documents": len(documents), "chunks": len(chunks), "vectors": len(chunks), "assets": len(assets), "reused": bool(existing)}


def embed_main() -> None:
    parser = argparse.ArgumentParser(description="Build and publish BGE-M3 embeddings.")
    parser.add_argument("input", nargs="?", default=str(DATA_DIR / "chunks" / "chunks.jsonl"))
    parser.add_argument("--output-dir", default=str(DATA_DIR / "embeddings"))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--device", default="cpu", help="cpu、cuda 或 cuda:0；默认 cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--work-window", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    configure_logging(logging.DEBUG if args.debug else logging.INFO)
    config = EmbeddingConfig(
        model_name=args.model, device=args.device, batch_size=args.batch_size,
        max_length=args.max_length, use_fp16=args.fp16, cache_enabled=not args.no_cache,
        cpu_threads=args.cpu_threads, work_window=args.work_window,
    )
    try:
        config.validate()
        res = build_embeddings(args.input, args.output_dir, config=config)
        logger.info("向量化完成 | %s × %s | 新计算 %s | 缓存命中 %s | %s", res["rows"], res["dimension"], res["new_vectors"], res["cache_hits"], res["output_run"])
    except KeyboardInterrupt:
        logger.warning("任务已中断；成功批次已缓存，再次运行可复用。")
        raise SystemExit(130)
    except Exception as exc:
        logger.error("向量化未完成：%s", exc, exc_info=args.debug)
        raise SystemExit(1) from exc


def import_main() -> None:
    parser = argparse.ArgumentParser(description="Import published embeddings into PostgreSQL.")
    parser.add_argument("--embedding-dir", type=Path, default=DATA_DIR / "embeddings")
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    configure_logging(logging.DEBUG if args.debug else logging.INFO)
    try:
        import_vectors(args.embedding_dir, config=DatabaseConfig.load(args.env_file))
    except KeyboardInterrupt:
        logger.warning("导入中断，未提交的事务已回滚。")
        raise SystemExit(130)
    except Exception as exc:
        logger.error("入库未完成：%s", exc, exc_info=args.debug)
        raise SystemExit(1) from exc
