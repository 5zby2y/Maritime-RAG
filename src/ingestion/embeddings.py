"""BGE-M3 dense vector generation for Maritime-RAG.

Input: structure-aware chunks.jsonl; this module never splits documents.
Output: immutable runs/{id}/{vectors.npy,chunks.jsonl,manifest.json}, published
through current.json. Model downloads use the shared D-drive cache.

Run: python src/run.py embed --local-only
API: build_embeddings(), QueryEncoder().
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import PROJECT_ROOT


import argparse
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import os
import shutil
import sqlite3
import tempfile
from time import perf_counter
from typing import Any, Protocol
from urllib.parse import urlsplit
import uuid

import numpy as np
from filelock import FileLock, Timeout

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
from model_cache import BGE_MODEL_FILES, CACHE_HUB, missing_model_files
from model_download import download_public_snapshot, error_details
from token_counter import TokenCounter

logger = logging.getLogger(__name__)
EMBEDDING_VERSION = "2.1.0"
LOCAL_MODEL = PROJECT_ROOT / "models" / "bge-m3"
MODEL_NAME = str(LOCAL_MODEL) if LOCAL_MODEL.is_dir() else "BAAI/bge-m3"
MODEL_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")


@dataclass
class EmbeddingConfig:
    model_name: str = MODEL_NAME
    device: str = "cpu"
    batch_size: int = 4
    max_length: int = 1024
    dimension: int = 1024
    use_fp16: bool = False
    local_files_only: bool = False
    revision: str | None = None
    cache_enabled: bool = True
    hf_endpoint: str = MODEL_ENDPOINT
    direct_download: bool = False
    cpu_threads: int | None = None
    work_window: int = 256

    def validate(self) -> None:
        if self.cpu_threads is not None and self.cpu_threads < 1:
            raise ValueError("cpu_threads 必须为正整数")
        if self.work_window < self.batch_size:
            raise ValueError("work_window 必须不小于 batch_size")
        if self.batch_size < 1 or not 8 <= self.max_length <= 8192 or self.dimension < 1:
            raise ValueError("batch_size / max_length / dimension 参数不合法")
        if (
            self.device != "cpu"
            and self.device != "cuda"
            and not (self.device.startswith("cuda:") and self.device[5:].isdigit())
        ):
            raise ValueError("device 必须是 cpu、cuda 或 cuda:设备编号")
        if self.device == "cpu" and self.use_fp16:
            raise ValueError("CPU 不支持本项目的 fp16 模式")
        endpoint = urlsplit(self.hf_endpoint)
        if (
            endpoint.scheme != "https"
            or not endpoint.hostname
            or endpoint.username
            or endpoint.password
        ):
            raise ValueError("模型下载地址必须是有效的 HTTPS 地址")
        if not self.model_name.strip():
            raise ValueError("模型名称或目录不能为空")


class EmbeddingBackend(Protocol):
    def encode(self, texts: list[str]) -> Any: ...


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_json(path: Path, data: dict) -> None:
    """Publish only a flushed file; clean up temporary files on any failure."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _close_matrix(matrix) -> None:
    if matrix is not None:
        try:
            matrix.flush()
        finally:
            matrix._mmap.close()


def read_chunks(path: str | Path) -> Iterator[dict[str, Any]]:
    """Preserve all provenance fields, use embedding_text before plain text."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL 第 {line_number} 行格式错误") from exc
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("chunk_id"), str)
                or not row["chunk_id"].strip()
            ):
                raise ValueError(f"JSONL 第 {line_number} 行缺少 chunk_id")
            text = row.get("embedding_text")
            if text is None or text == "":
                text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"chunk {row['chunk_id']} 文本为空或不是字符串")
            row["embedding_text"] = text.strip()
            yield row


def _batches(rows: Iterable[dict], size: int) -> Iterator[list[dict]]:
    batch = []
    for row in rows:
        batch.append(row)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def normalize_vectors(vectors, rows: int, dimension: int) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float32)
    if values.shape != (rows, dimension):
        raise ValueError(f"模型向量维度异常：{values.shape}，预期 {(rows, dimension)}")
    if not np.all(np.isfinite(values)):
        raise ValueError("模型产生 NaN/Inf 向量")
    # Accumulate in float64 to avoid overflow when checking faulty output.
    norms = np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("模型产生零向量")
    return np.ascontiguousarray(values / norms, dtype=np.float32)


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
        if not np.all(np.isfinite(vector)) or not 0.99 < float(np.linalg.norm(vector)) < 1.01:
            return None
        return vector

    def get_many(self, texts: Iterable[str]) -> dict[str, np.ndarray]:
        digests = {_text_hash(text): text for text in texts}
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
                    _text_hash(text),
                    self.dimension,
                    np.asarray(vector, dtype="<f4").tobytes(),
                )
                for text, vector in items
            ),
        )

    def get(self, text: str) -> np.ndarray | None:
        return self.get_many([text]).get(text)

    def put(self, text: str, vector) -> None:
        self.put_many([(text, vector)])

    def commit(self) -> None:
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()


def resolve_model(config: EmbeddingConfig) -> Path:
    """Resolve one complete snapshot shared by tokenizer and embedding model."""
    config.validate()
    local = Path(config.model_name).expanduser()
    if local.is_dir():
        missing = missing_model_files(local)
        if missing:
            raise RuntimeError(f"本地 BGE-M3 模型不完整：{local}；缺少 " + ", ".join(missing))
        logger.info("使用本地模型：%s", local.resolve())
        return local.resolve()
    if local.is_absolute() or config.model_name.startswith((".", "~")):
        raise FileNotFoundError(f"本地模型目录不存在：{local}")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("请运行 pip install -r requirements.txt 安装模型依赖。") from exc
    bge_m3 = config.model_name == "BAAI/bge-m3"
    mirror = config.hf_endpoint.rstrip("/") == "https://hf-mirror.com"
    direct_mode = config.direct_download or (bge_m3 and mirror)
    if direct_mode and not bge_m3:
        raise ValueError("--direct-download 当前只支持 BAAI/bge-m3")
    options = dict(
        repo_id=config.model_name,
        revision=config.revision,
        endpoint=config.hf_endpoint,
        cache_dir=str(CACHE_HUB),
        allow_patterns=list(BGE_MODEL_FILES)
        if bge_m3
        else ["*.json", "*.txt", "*.model", "*.safetensors", "*.bin", "*.pt"],
        ignore_patterns=["onnx/*", "*.onnx", "*.onnx_data", "openvino/*"],
        max_workers=2,
    )
    # Never forward a locally configured Hugging Face token to a public mirror.
    if mirror:
        options["token"] = False
    try:
        cached = Path(snapshot_download(**options, local_files_only=True)).resolve()
        if not missing_model_files(cached, bge_m3=bge_m3):
            logger.info("复用已完成的本地模型缓存：%s", cached)
            return cached
    except (OSError, ValueError):
        pass
    if config.local_files_only:
        raise RuntimeError(f"本地模型缓存不完整：{CACHE_HUB}；先运行 --download-only 下载模型。")
    logger.info(
        "下载模型 | model=%s | endpoint=%s | cache=%s",
        config.model_name,
        config.hf_endpoint,
        CACHE_HUB,
    )
    logger.info("复用已有文件和未完成下载；首次权重下载可能需要较长时间。")

    def download_direct() -> Path:
        logger.info("使用镜像直接下载模式，跳过 Hub 下载接口。")
        try:
            return Path(
                download_public_snapshot(
                    config.model_name,
                    BGE_MODEL_FILES,
                    endpoint=config.hf_endpoint,
                    revision=config.revision,
                    cache_dir=CACHE_HUB,
                )
            ).resolve()
        except Exception as exc:
            raise RuntimeError("模型直接下载失败：" + error_details(exc)) from exc

    if direct_mode:
        downloaded = download_direct()
    else:
        try:
            downloaded = Path(snapshot_download(**options, local_files_only=False)).resolve()
            missing = missing_model_files(downloaded, bge_m3=bge_m3)
            if missing:
                raise RuntimeError("Hub 返回不完整缓存，缺少 " + ", ".join(missing))
        except Exception as exc:
            logger.warning("Hub 下载失败，底层原因：%s", error_details(exc))
            if not bge_m3:
                raise
            downloaded = download_direct()
    missing = missing_model_files(downloaded, bge_m3=bge_m3)
    if missing:
        raise RuntimeError(
            "模型下载未完成，缺少 "
            + ", ".join(missing)
            + "；请检查镜像网络后重新运行 --download-only。"
        )
    return downloaded


def model_identity(path: Path, config: EmbeddingConfig) -> dict:
    """Content identity independent of location, timestamps and runtime device.

    Hash weights as well as tokenizer/configuration files. Copying or touching
    a model preserves identity; changing even same-size weights invalidates it.
    """
    files = []
    for item in sorted(path.rglob("*"), key=lambda item: item.relative_to(path).as_posix()):
        if item.is_file() and item.suffix in {
            ".json",
            ".txt",
            ".model",
            ".safetensors",
            ".bin",
            ".pt",
        }:
            files.append(
                {
                    "name": item.relative_to(path).as_posix(),
                    "size": item.stat().st_size,
                    "sha256": _hash_file(item),
                }
            )
    if not files:
        raise ValueError("模型目录没有可校验的模型文件")
    return {
        "identity_version": 2,
        "files": files,
        "normalized": True,
        "dimension": config.dimension,
        "encoder": "BGE-M3:dense",
        "embedding_version": EMBEDDING_VERSION,
    }


def runtime_environment(path: Path, config: EmbeddingConfig) -> dict:
    packages = {}
    for name in ("FlagEmbedding", "transformers", "torch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not_installed"
    return {
        "path": str(path),
        "packages": packages,
        "device": config.device,
        "fp16": config.use_fp16,
    }


class BGEBackend:
    """One local BGE-M3 model on one device; corpus and query encoding match."""

    def __init__(self, model_path: Path, config: EmbeddingConfig):
        try:
            import torch
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:
            raise RuntimeError("缺少 FlagEmbedding/PyTorch 模型依赖") from exc
        if config.dimension != 1024:
            raise ValueError("BGE-M3 dense 向量维度必须为 1024")
        if config.device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA 不可用，请使用 --device cpu")
            index = int(config.device.split(":")[1]) if ":" in config.device else 0
            if index >= torch.cuda.device_count():
                raise ValueError(f"CUDA 设备不存在：{config.device}")
        self.config = config
        if config.device == "cpu" and config.cpu_threads is not None:
            torch.set_num_threads(config.cpu_threads)
        logger.info("推理线程数：%s", torch.get_num_threads())
        started = perf_counter()
        logger.info(
            "加载 BGE-M3 | device=%s | fp16=%s | batch=%s",
            config.device,
            config.use_fp16,
            config.batch_size,
        )
        self.model = BGEM3FlagModel(
            str(model_path),
            devices=config.device,
            use_fp16=config.use_fp16,
            normalize_embeddings=True,
            pooling_method="cls",
            trust_remote_code=False,
            cache_dir=str(CACHE_HUB),
            batch_size=config.batch_size,
            query_max_length=config.max_length,
            passage_max_length=config.max_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        # Keep the same FlagEmbedding model/pooling/normalization, but avoid
        # encode_single_device's discarded first-batch memory probe on every
        # call. Our outer loop already controls batch size and checkpoints.
        self.model.model.to(config.device)
        self.model.model.eval()
        logger.info("BGE-M3 已加载 | %.2f s", perf_counter() - started)

    def encode(self, texts: list[str]) -> np.ndarray:
        import torch

        if not texts:
            return np.empty((0, self.config.dimension), dtype=np.float32)
        result = []
        for batch in _batches(texts, self.config.batch_size):
            result.append(self._encode_batch(batch, torch))
        return np.concatenate(result, axis=0)

    def _encode_batch(self, texts: list[str], torch) -> np.ndarray:
        inputs = self.model.tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        if inputs["input_ids"].shape[1] > self.config.max_length:
            raise ValueError("文本超过 max_length，未截断文本")
        try:
            with torch.no_grad():
                outputs = self.model.model(
                    inputs.to(self.config.device),
                    return_dense=True,
                    return_sparse=False,
                    return_colbert_vecs=False,
                )
                return outputs["dense_vecs"].detach().float().cpu().numpy()
        except torch.cuda.OutOfMemoryError as exc:
            if not self.config.device.startswith("cuda"):
                raise
            if len(texts) == 1:
                raise RuntimeError(
                    "单条文本也超过显存容量，请改用 --device cpu；已完成批次可从缓存续算"
                ) from exc
        # Release the failed forward's traceback before retrying smaller halves.
        del inputs
        torch.cuda.empty_cache()
        middle = len(texts) // 2
        logger.warning("显存不足，将批次 %s 拆成 %s + %s", len(texts), middle, len(texts) - middle)
        return np.concatenate(
            [self._encode_batch(texts[:middle], torch), self._encode_batch(texts[middle:], torch)],
            axis=0,
        )

    def close(self) -> None:
        # Release only this owned model; injected backends remain caller-owned.
        model, self.model = self.model, None
        del model
        if self.config.device.startswith("cuda"):
            import torch

            with torch.cuda.device(self.config.device):
                torch.cuda.empty_cache()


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
    logger.info("文本长度校验通过 | 最大 %s tokens | 上限 %s", maximum, config.max_length)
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
            "开始向量化 | %s chunks | batch=%s | device=%s", count, config.batch_size, config.device
        )
        if identity is None or counter is None:
            resolved = resolve_model(config)
        if counter is None:
            counter = TokenCounter.load(str(resolved), local_files_only=True, require_exact=True)
        if backend is None and counter.tokenizer is None:
            raise ValueError("真实向量化必须使用模型 tokenizer 精确计数")
        lengths = _validate_lengths(chunks, counter, config)
        if identity is None:
            identity = model_identity(resolved, config)
        namespace = hashlib.sha256(
            json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        if config.cache_enabled:
            cache = VectorCache(root / "cache.sqlite3", namespace, config.dimension)
        matrix = np.lib.format.open_memmap(
            staging / "vectors.npy", mode="w+", dtype=np.float32, shape=(count, config.dimension)
        )
        processed = hits = computed = 0
        inference_seconds = 0.0
        for batch in _batches(read_chunks(chunks), config.work_window):
            texts = list(dict.fromkeys(row["embedding_text"] for row in batch))
            vectors = cache.get_many(texts) if cache is not None else {}
            hits += sum(row["embedding_text"] in vectors for row in batch)
            missing = [text for text in texts if text not in vectors]
            text_lengths = {row["embedding_text"]: lengths[row["chunk_id"]] for row in batch}
            missing.sort(key=text_lengths.__getitem__)
            if missing:
                if backend is None:
                    if resolved is None:
                        resolved = resolve_model(config)
                    owned_backend = backend = BGEBackend(resolved, config)
                # Group similar lengths to reduce padding, but commit every
                # inference batch so interruption never loses a whole window.
                for pending in _batches(missing, config.batch_size):
                    inference_started = perf_counter()
                    encoded = normalize_vectors(
                        backend.encode(pending), len(pending), config.dimension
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
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": config.model_name,
            "resolved_model": str(resolved) if resolved else None,
            "model_identity": identity,
            "cache_namespace": namespace,
            "config": asdict(config),
            "runtime_environment": runtime_environment(resolved, config) if resolved else None,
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
            "chunks_sha256": _hash_file(chunks),
            "vectors_sha256": _hash_file(staging / "vectors.npy"),
        }
        _atomic_json(staging / "manifest.json", manifest)
        runs = root / "runs"
        runs.mkdir(exist_ok=True)
        final = runs / f"run_{uuid.uuid4().hex[:16]}"
        staging.replace(final)
        _atomic_json(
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
            input_path, root, config, backend=backend, counter=counter, identity=identity
        )
    finally:
        lock.release()


def _published_run(output_dir: str | Path) -> tuple[Path, dict]:
    root = Path(output_dir).expanduser().resolve()
    if not (root / "current.json").is_file():
        raise RuntimeError(
            f"尚无完整发布的向量批次：{root / 'current.json'} 不存在。"
            "请先运行 python src/run.py embed --local-only，成功后再运行 "
            "python src/run.py import。cache.sqlite3 只是计算缓存，不能直接入库；"
            "current.json 仅在整批向量生成成功后自动创建，请勿手动创建。"
        )
    pointer = json.loads((root / "current.json").read_text(encoding="utf-8"))
    run = (root / pointer["run"]).resolve()
    if run.parent != root / "runs":
        raise ValueError("非法 embedding generation 路径")
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if (
        not isinstance(manifest.get("rows"), int)
        or manifest["rows"] < 1
        or not isinstance(manifest.get("dimension"), int)
        or manifest["dimension"] < 1
    ):
        raise ValueError("manifest 中的向量数量或维度不合法")
    if pointer.get("rows") != manifest["rows"] or pointer.get("dimension") != manifest["dimension"]:
        raise ValueError("current.json 与 manifest 的向量数量或维度不一致")
    return run, manifest


class QueryEncoder:
    """Reusable query encoder pinned to one corpus generation.

    Keep one instance for a retrieval service instead of reloading BGE per query.
    Create a new instance after publishing a different corpus/model generation.
    """

    def __init__(
        self,
        output_dir: str | Path | None = None,
        *,
        manifest: dict | None = None,
        model_path: str | Path | None = None,
        device: str | None = None,
    ):
        if manifest is None:
            if output_dir is None:
                raise ValueError("需要 embedding 输出目录或已固定的 manifest")
            _, manifest = _published_run(output_dir)
        elif output_dir is not None:
            raise ValueError("output_dir 与 manifest 不能同时指定")
        # A database reader can supply its transaction-pinned manifest without
        # consulting current.json, which may refer to a different generation.
        self.manifest = json.loads(json.dumps(manifest))
        self.config = EmbeddingConfig(**self.manifest["config"])
        if device is not None:
            self.config.device = device
            if device == "cpu":
                self.config.use_fp16 = False
        self.config.validate()
        # Retrieval never initiates a surprise network download.
        self.config.local_files_only = True
        saved = self.manifest.get("resolved_model")
        if model_path is not None:
            self.resolved = Path(model_path).expanduser().resolve()
            if not self.resolved.is_dir():
                raise ValueError("指定的本地模型目录不存在")
        else:
            self.resolved = (
                Path(saved) if saved and Path(saved).is_dir() else resolve_model(self.config)
            )
        expected = self.manifest["model_identity"]
        if expected.get("identity_version") != 2:
            raise ValueError("不支持旧版模型身份，请重新生成并导入向量")
        actual = model_identity(self.resolved, self.config)
        if actual != expected:
            raise ValueError("模型文件内容与入库批次不一致，请使用对应模型")
        self.counter = TokenCounter.load(
            str(self.resolved), local_files_only=True, require_exact=True
        )
        self.backend = None
        self.closed = False

    def encode(self, texts: str | list[str]) -> np.ndarray:
        if self.closed:
            raise RuntimeError("查询编码器已经关闭")
        single = isinstance(texts, str)
        values = [texts] if single else list(texts)
        if not values:
            return np.empty((0, self.config.dimension), dtype=np.float32)
        for text in values:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("查询为空或不是字符串")
            if self.counter.count(text) > self.config.max_length:
                raise ValueError("查询超过 max_length，未截断文本")
        if self.backend is None:
            self.backend = BGEBackend(self.resolved, self.config)
        vectors = normalize_vectors(self.backend.encode(values), len(values), self.config.dimension)
        return vectors[0] if single else vectors

    def close(self) -> None:
        if self.backend is not None:
            self.backend.close()
            self.backend = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default=str(PROJECT_ROOT / "data/chunks/chunks.jsonl"))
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
    parser.add_argument("--local-only", action="store_true", help="只使用本地模型，不联网")
    parser.add_argument("--fp16", action="store_true", help="仅用于 CUDA")
    parser.add_argument("--no-cache", action="store_true", help="不复用或写入向量缓存")
    parser.add_argument("--revision", help="固定模型版本或 commit")
    parser.add_argument("--hf-endpoint", default=MODEL_ENDPOINT)
    parser.add_argument("--download-only", action="store_true", help="只准备模型，不生成向量")
    parser.add_argument("--direct-download", action="store_true", help="跳过 Hub 的 HEAD 接口")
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
        local_files_only=args.local_only,
        cache_enabled=not args.no_cache,
        revision=args.revision,
        hf_endpoint=args.hf_endpoint,
        direct_download=args.direct_download,
        cpu_threads=args.cpu_threads,
        work_window=args.work_window,
    )
    try:
        config.validate()
        if args.download_only:
            logger.info("模型已准备：%s", resolve_model(config))
            return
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
