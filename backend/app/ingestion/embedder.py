"""ingestion: embedding."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sqlite3
import tempfile
import uuid
from collections.abc import Iterable
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from time import perf_counter

import numpy as np
from filelock import FileLock, Timeout

from ..core.config import PROJECT_ROOT
from ..infra.embedding_client import (
    EMBEDDING_VERSION,
    MODEL_NAME,
    BGEBackend,
    EmbeddingBackend,
    EmbeddingConfig,
    model_identity,
    normalize_vectors,
    resolve_model,
    runtime_environment,
)
from ..infra.embedding_store import read_chunks
from ..infra.storage import atomic_json, sha256_file, sha256_json, sha256_text
from ..infra.token_counter import TokenCounter

logger = logging.getLogger(__name__)


class VectorCache:
    """Persistent, namespaced cache. Each successful batch is resumable."""

    def __init__(self, path: Path, namespace: str, dimension: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=30)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS vectors ("
            "namespace TEXT, text_hash TEXT, dim INTEGER, data BLOB, "
            "PRIMARY KEY(namespace,text_hash))"
        )
        self.namespace = namespace
        self.dimension = dimension

    def _decode(self, dimension, data) -> np.ndarray | None:
        if (
            dimension != self.dimension
            or not isinstance(data, bytes)
            or len(data) != self.dimension * 4
        ):
            return None
        vector = np.frombuffer(data, dtype="<f4").copy()
        if (
            not np.all(np.isfinite(vector))
            or not 0.99 < float(np.linalg.norm(vector)) < 1.01
        ):
            return None
        return vector

    def get_many(self, texts: Iterable[str]) -> dict[str, np.ndarray]:
        digests = {sha256_text(text): text for text in texts}
        keys = list(digests)
        result = {}
        for start in range(0, len(keys), 900):
            group = keys[start : start + 900]
            placeholders = ",".join("?" for _ in group)
            rows = self.connection.execute(
                f"SELECT text_hash,dim,data FROM vectors WHERE namespace=? AND text_hash IN ({placeholders})",
                [self.namespace, *group],
            )
            for digest, dimension, data in rows:
                vector = self._decode(dimension, data)
                if vector is not None:
                    result[digests[digest]] = vector
        return result

    def put_many(self, items: Iterable[tuple[str, np.ndarray]]) -> None:
        self.connection.executemany(
            "INSERT OR REPLACE INTO vectors VALUES (?,?,?,?)",
            (
                (
                    self.namespace,
                    sha256_text(text),
                    self.dimension,
                    np.asarray(vector, dtype="<f4").tobytes(),
                )
                for text, vector in items
            ),
        )

    def commit(self) -> None:
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()


def _close_matrix(matrix) -> None:
    if matrix is not None:
        try:
            matrix.flush()
        finally:
            matrix._mmap.close()


def _snapshot_input(source: Path, destination: Path) -> int:
    seen = set()
    with destination.open("w", encoding="utf-8") as stream:
        for index, row in enumerate(read_chunks(source)):
            chunk_id = row["chunk_id"]
            if chunk_id in seen:
                raise ValueError(f"重复 chunk_id：{chunk_id}")
            seen.add(chunk_id)
            row["vector_row"] = index
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    if not seen:
        raise ValueError("chunks.jsonl 没有内容，未加载 embedding 模型")
    return len(seen)


def _validate_lengths(
    chunks: Path, counter: TokenCounter, config: EmbeddingConfig
) -> dict[str, int]:
    maximum = 0
    lengths = {}
    for row in read_chunks(chunks):
        length = counter.count(row["embedding_text"])
        lengths[row["chunk_id"]] = length
        maximum = max(maximum, length)
        if length > config.max_length:
            raise ValueError(
                f"{row['chunk_id']}: {length} tokens > {config.max_length}；"
                "请用同一 tokenizer 重新切块，未截断文本。"
            )
    logger.info(
        "文本长度校验通过 | 最大 %s tokens | 上限 %s", maximum, config.max_length
    )
    return lengths


def _build_locked(
    input_path: Path,
    root: Path,
    config: EmbeddingConfig,
    *,
    backend: EmbeddingBackend | None,
    counter: TokenCounter | None,
    identity: dict | None,
) -> dict:
    started = perf_counter()
    staging = Path(tempfile.mkdtemp(prefix=".building-", dir=root))
    matrix = cache = owned_backend = None
    resolved = None
    try:
        chunks = staging / "chunks.jsonl"
        count = _snapshot_input(input_path, chunks)
        logger.info(
            "开始向量化 | %s chunks | batch=%s | device=%s",
            count,
            config.batch_size,
            config.device,
        )
        if identity is None or counter is None:
            resolved = resolve_model(config)
        if counter is None:
            counter = TokenCounter.load(str(resolved), require_exact=True)
        if backend is None and counter.tokenizer is None:
            raise ValueError("真实向量化必须使用模型 tokenizer 精确计数")
        lengths = _validate_lengths(chunks, counter, config)
        if identity is None:
            identity = model_identity(resolved, config)
        namespace = sha256_json(identity)
        if config.cache_enabled:
            cache = VectorCache(root / "cache.sqlite3", namespace, config.dimension)
        matrix = np.lib.format.open_memmap(
            staging / "vectors.npy",
            mode="w+",
            dtype=np.float32,
            shape=(count, config.dimension),
        )
        processed = hits = computed = 0
        inference_seconds = 0.0
        for batch in batched(read_chunks(chunks), config.work_window):
            texts = list(dict.fromkeys(row["embedding_text"] for row in batch))
            vectors = cache.get_many(texts) if cache is not None else {}
            hits += sum(row["embedding_text"] in vectors for row in batch)
            missing = [text for text in texts if text not in vectors]
            text_lengths = {
                row["embedding_text"]: lengths[row["chunk_id"]] for row in batch
            }
            missing.sort(key=text_lengths.__getitem__)
            if missing:
                if backend is None:
                    if resolved is None:
                        resolved = resolve_model(config)
                    owned_backend = backend = BGEBackend(resolved, config)
                # Group similar lengths to reduce padding, but commit every
                # inference batch so interruption never loses a whole window.
                for pending in batched(missing, config.batch_size):
                    inference_started = perf_counter()
                    encoded = normalize_vectors(
                        backend.encode(list(pending)), len(pending), config.dimension
                    )
                    inference_seconds += perf_counter() - inference_started
                    vectors.update(zip(pending, encoded))
                    computed += len(pending)
                    if cache is not None:
                        cache.put_many(zip(pending, encoded))
                        cache.commit()
                    logger.info(
                        "已缓存新向量 %s | 推理 %.2f vectors/s",
                        computed,
                        computed / max(inference_seconds, 0.001),
                    )
            for row in batch:
                matrix[row["vector_row"]] = vectors[row["embedding_text"]]
            processed += len(batch)
            # SQLite holds completed batches for recovery; flush the matrix once
            # at publication rather than forcing disk writes for every batch.
            elapsed = perf_counter() - started
            logger.info(
                "向量化 %s/%s | 缓存命中 %s | 新计算 %s | %.2f rows/s",
                processed,
                count,
                hits,
                computed,
                processed / max(elapsed, 0.001),
            )
        _close_matrix(matrix)
        matrix = None
        manifest = {
            "embedding_version": EMBEDDING_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
            "model": config.model_name,
            "resolved_model": str(resolved) if resolved else None,
            "model_identity": identity,
            "cache_namespace": namespace,
            "config": asdict(config),
            "runtime_environment": runtime_environment(resolved, config)
            if resolved
            else None,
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
            {
                "run": final.relative_to(root).as_posix(),
                "manifest": "manifest.json",
                "rows": count,
                "dimension": config.dimension,
            },
        )
        return {**manifest, "output_run": str(final)}
    finally:
        try:
            _close_matrix(matrix)
        finally:
            if cache is not None:
                cache.close()
            if owned_backend is not None:
                owned_backend.close()
            if staging.exists():
                shutil.rmtree(staging)


def build_embeddings(
    input_jsonl: str | Path,
    output_dir: str | Path,
    *,
    config: EmbeddingConfig | None = None,
    backend: EmbeddingBackend | None = None,
    counter: TokenCounter | None = None,
    identity: dict | None = None,
) -> dict:
    """Publish one complete generation; interrupted batches remain cached.

    Backend/counter/identity injection supports offline integration tests.
    Readers can use the last generation while this writer builds a new one.
    """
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
        return _build_locked(
            input_path,
            root,
            config,
            backend=backend,
            counter=counter,
            identity=identity,
        )
    finally:
        lock.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", default=str(PROJECT_ROOT / "data/chunks/chunks.jsonl")
    )
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "data/embeddings"))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--device", default="cpu", help="cpu、cuda 或 cuda:0；默认 cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--cpu-threads", type=int, help="CPU 推理线程数；未指定时使用 PyTorch 默认值"
    )
    parser.add_argument(
        "--work-window", type=int, default=256, help="缓存读取及长度分组窗口，默认 256"
    )
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--fp16", action="store_true", help="仅用于 CUDA")
    parser.add_argument("--no-cache", action="store_true", help="不复用或写入向量缓存")
    parser.add_argument("--debug", action="store_true", help="显示完整异常堆栈")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    config = EmbeddingConfig(
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        use_fp16=args.fp16,
        cache_enabled=not args.no_cache,
        cpu_threads=args.cpu_threads,
        work_window=args.work_window,
    )
    try:
        config.validate()
        result = build_embeddings(args.input, args.output_dir, config=config)
        logger.info(
            "向量化完成 | %s × %s | 新计算 %s | 缓存命中 %s | %s",
            result["rows"],
            result["dimension"],
            result["new_vectors"],
            result["cache_hits"],
            result["output_run"],
        )
    except KeyboardInterrupt:
        logger.warning("任务已中断；成功批次已缓存，再次运行可复用。")
        raise SystemExit(130)
    except Exception as exc:
        logger.error("向量化未完成：%s", exc, exc_info=args.debug)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
