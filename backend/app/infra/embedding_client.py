"""rag: encoder."""

from __future__ import annotations

import importlib.metadata
import json
import logging
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, Self

import numpy as np
from langchain_core.embeddings import Embeddings

from ..core.settings import PROJECT_ROOT, read_settings
from .model_cache import CACHE_HUB, local_model_path, missing_model_files
from .storage import sha256_file
from .token_counter import TokenCounter

EMBEDDING_VERSION = "2.1.0"


LOCAL_MODEL = PROJECT_ROOT / "models" / "bge-m3"
MODEL_NAME = str(LOCAL_MODEL) if LOCAL_MODEL.is_dir() else "BAAI/bge-m3"
logger = logging.getLogger(__name__)
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")


@dataclass
class EmbeddingConfig:
    model_name: str = MODEL_NAME
    device: str = "cpu"
    batch_size: int = 4
    max_length: int = 1024
    dimension: int = 1024
    use_fp16: bool = False
    cache_enabled: bool = True
    cpu_threads: int | None = None
    work_window: int = 256

    def validate(self) -> None:
        if self.cpu_threads is not None and self.cpu_threads < 1:
            raise ValueError("cpu_threads 必须为正整数")
        if self.work_window < self.batch_size:
            raise ValueError("work_window 必须不小于 batch_size")
        if (
            self.batch_size < 1
            or not 8 <= self.max_length <= 8192
            or self.dimension < 1
        ):
            raise ValueError("batch_size / max_length / dimension 参数不合法")
        if (
            self.device != "cpu"
            and self.device != "cuda"
            and not (self.device.startswith("cuda:") and self.device[5:].isdigit())
        ):
            raise ValueError("device 必须是 cpu、cuda 或 cuda:设备编号")
        if self.device == "cpu" and self.use_fp16:
            raise ValueError("CPU 不支持本项目的 fp16 模式")
        if not self.model_name.strip():
            raise ValueError("模型名称或目录不能为空")


def config_from_manifest(values: dict) -> EmbeddingConfig:
    """Keep previously published vector batches readable."""
    values = dict(values)
    for retired in ("local_files_only", "revision", "hf_endpoint", "direct_download"):
        values.pop(retired, None)
    return EmbeddingConfig(**values)


class EmbeddingBackend(Protocol):
    def encode(self, texts: list[str]) -> Any: ...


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
            if not row.get("chunk_id"):
                raise ValueError(f"JSONL 第 {line_number} 行缺少 chunk_id")
            text = (row.get("embedding_text") or row.get("text") or "").strip()
            if not text:
                raise ValueError(f"chunk {row['chunk_id']} 文本为空")
            row["embedding_text"] = text
            yield row


def _batches(rows: Iterable[Any], size: int) -> Iterator[list[Any]]:
    batch: list[Any] = []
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


def resolve_model(config: EmbeddingConfig) -> Path:
    """Locate and validate an existing model without network access."""
    config.validate()
    local = local_model_path(config.model_name)
    missing = missing_model_files(local)
    if missing:
        raise RuntimeError(
            f"本地 BGE-M3 模型不完整：{local}；缺少 " + ", ".join(missing)
        )
    logger.info("使用本地模型：%s", local)
    return local


def model_identity(path: Path, config: EmbeddingConfig) -> dict:
    """Content identity independent of location, timestamps and runtime device.

    Hash weights as well as tokenizer/configuration files. Copying or touching
    a model preserves identity; changing even same-size weights invalidates it.
    """
    files = []
    for item in sorted(
        path.rglob("*"), key=lambda item: item.relative_to(path).as_posix()
    ):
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
                    "sha256": sha256_file(item),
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
        inputs = self.model.tokenizer(
            texts, padding=True, truncation=False, return_tensors="pt"
        )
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
        logger.warning(
            "显存不足，将批次 %s 拆成 %s + %s", len(texts), middle, len(texts) - middle
        )
        return np.concatenate(
            [
                self._encode_batch(texts[:middle], torch),
                self._encode_batch(texts[middle:], torch),
            ],
            axis=0,
        )

    def close(self) -> None:
        # Release only this owned model; injected backends remain caller-owned.
        import gc

        model, self.model = self.model, None
        del model
        gc.collect()
        if self.config.device.startswith("cuda"):
            import torch

            with torch.cuda.device(self.config.device):
                torch.cuda.empty_cache()


def _published_run(output_dir: str | Path) -> tuple[Path, dict]:
    root = Path(output_dir).expanduser().resolve()
    if not (root / "current.json").is_file():
        raise RuntimeError(
            f"尚无完整发布的向量批次：{root / 'current.json'} 不存在。"
            "请先运行 python -m backend.app.cli embed --local-only，成功后再运行 "
            "python -m backend.app.cli import。cache.sqlite3 只是计算缓存，不能直接入库；"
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
    if (
        pointer.get("rows") != manifest["rows"]
        or pointer.get("dimension") != manifest["dimension"]
    ):
        raise ValueError("current.json 与 manifest 的向量数量或维度不一致")
    return run, manifest


DEFAULT_EMBEDDING_API_URL = "https://api.siliconflow.cn/v1/embeddings"
DEFAULT_EMBEDDING_API_MODEL = "BAAI/bge-m3"
EMBEDDING_API_RETRY_STATUS = frozenset((429, 500, 502, 503, 504))


class RemoteEmbeddingBackend:
    """OpenAI 兼容云端向量后端（如硅基流动 BAAI/bge-m3），适配无 GPU / 低内存服务器。"""

    def __init__(self, api_url: str, api_key: str, model: str, dimension: int):
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.dimension = dimension

    def encode(self, texts: list[str]) -> np.ndarray:
        import time

        import requests

        payload = {
            "model": self.model,
            "input": texts,
            "encoding_format": "float",
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        delay = 1.0
        for attempt in range(3):
            try:
                resp = requests.post(
                    self.api_url, json=payload, headers=headers, timeout=(10, 30)
                )
            except requests.RequestException:
                if attempt == 2:
                    raise RuntimeError("云端 Embedding API 请求失败或超时，请检查网络") from None
                time.sleep(delay)
                delay *= 2
                continue
            if resp.status_code == 200:
                try:
                    raw = resp.json()
                    items = sorted(raw["data"], key=lambda x: x.get("index", 0))
                    vectors = np.asarray([item["embedding"] for item in items], dtype=np.float32)
                except (ValueError, KeyError, TypeError):
                    raise RuntimeError("云端 Embedding API 返回格式无效") from None
                if vectors.shape != (len(texts), self.dimension):
                    raise RuntimeError(
                        f"云端向量维度不匹配：期望 {(len(texts), self.dimension)}，实际 {vectors.shape}"
                    )
                return vectors
            if resp.status_code not in EMBEDDING_API_RETRY_STATUS or attempt == 2:
                raise RuntimeError(
                    f"云端 Embedding API HTTP {resp.status_code}；请检查密钥、余额与模型名"
                )
            time.sleep(delay)
            delay *= 2
        raise RuntimeError("云端 Embedding API 请求失败或超时")

    def close(self) -> None:
        return None


def _remote_embedding_settings() -> tuple[str, str, str] | None:
    """若配置了 EMBEDDING_API_KEY，则返回 (api_url, api_key, model)，启用云端向量编码。"""
    settings = read_settings()
    api_key = (settings.get("EMBEDDING_API_KEY") or "").strip()
    if not api_key:
        return None
    api_url = (settings.get("EMBEDDING_API_URL") or DEFAULT_EMBEDDING_API_URL).strip()
    model = (settings.get("EMBEDDING_API_MODEL") or DEFAULT_EMBEDDING_API_MODEL).strip()
    return api_url, api_key, model


class QueryEncoder:
    """Reusable query encoder pinned to one corpus generation.

    若配置了 EMBEDDING_API_KEY，则直连云端 OpenAI 兼容 BGE-M3 接口（零本地模型内存占用）；
    否则按入库 manifest 校验并加载本机 BGE-M3 模型。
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
        # Published batches may contain settings from the former downloader.
        self.config = config_from_manifest(self.manifest["config"])
        if device is not None:
            self.config.device = device
            if device == "cpu":
                self.config.use_fp16 = False
        self.config.validate()

        remote = _remote_embedding_settings() if model_path is None else None
        if remote is not None:
            api_url, api_key, api_model = remote
            self.resolved = None
            self.counter = None
            self.backend = RemoteEmbeddingBackend(
                api_url, api_key, api_model, self.config.dimension
            )
            self.closed = False
            logger.info("查询编码已启用云端 Embedding API: %s (%s)", api_url, api_model)
            return

        saved = self.manifest.get("resolved_model")
        if model_path is not None:
            self.resolved = Path(model_path).expanduser().resolve()
            if not self.resolved.is_dir():
                raise ValueError("指定的本地模型目录不存在")
        else:
            self.resolved = (
                Path(saved)
                if saved and Path(saved).is_dir()
                else resolve_model(self.config)
            )
        expected = self.manifest["model_identity"]
        if expected.get("identity_version") != 2:
            raise ValueError("不支持旧版模型身份，请重新生成并导入向量")
        actual = model_identity(self.resolved, self.config)
        if actual != expected:
            raise ValueError("模型文件内容与入库批次不一致，请使用对应模型")
        self.counter = TokenCounter.load(str(self.resolved), require_exact=True)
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
            if self.counter is not None and self.counter.count(text) > self.config.max_length:
                raise ValueError("查询超过 max_length，未截断文本")
        if self.backend is None:
            self.backend = BGEBackend(self.resolved, self.config)
        vectors = normalize_vectors(
            self.backend.encode(values), len(values), self.config.dimension
        )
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


class MaritimeEmbeddings(Embeddings):
    """LangChain Embeddings adapter over Maritime-RAG's BGE-M3 / remote backends.

    Supports dependency-injected `EmbeddingBackend` instances for offline unit
    testing, and lazily resolves either `RemoteEmbeddingBackend` or local
    `BGEBackend` according to `EmbeddingConfig`.
    """

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        *,
        backend: EmbeddingBackend | None = None,
        model_path: str | Path | None = None,
        prefer_remote: bool = True,
    ):
        self.config = config or EmbeddingConfig()
        self.config.validate()
        self._backend: EmbeddingBackend | None = backend
        self._owns_backend = False
        self.model_path = model_path
        self.prefer_remote = prefer_remote
        self._closed = False

    def _ensure_backend(self) -> EmbeddingBackend:
        if self._closed:
            raise RuntimeError("Embedding 客户端已经关闭")
        if self._backend is not None:
            return self._backend
        remote = (
            _remote_embedding_settings()
            if self.prefer_remote and self.model_path is None
            else None
        )
        if remote is not None:
            api_url, api_key, api_model = remote
            self._backend = RemoteEmbeddingBackend(
                api_url, api_key, api_model, self.config.dimension
            )
            self._owns_backend = True
            logger.info(
                "MaritimeEmbeddings 已启用云端 Embedding API: %s (%s)",
                api_url,
                api_model,
            )
            return self._backend
        if self.model_path is not None:
            resolved = Path(self.model_path).expanduser().resolve()
            if not resolved.is_dir():
                raise ValueError("指定的本地模型目录不存在")
        else:
            resolved = resolve_model(self.config)
        self._backend = BGEBackend(resolved, self.config)
        self._owns_backend = True
        return self._backend

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a sequence of texts in configured batches into normalized dense vectors."""
        if self._closed:
            raise RuntimeError("Embedding 客户端已经关闭")
        values = list(texts)
        if not values:
            return []
        for text in values:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("待编码文本为空或不是字符串")
        backend = self._ensure_backend()
        vectors: list[list[float]] = []
        for batch in _batches(values, self.config.batch_size):
            normalized = normalize_vectors(
                backend.encode(batch), len(batch), self.config.dimension
            )
            vectors.extend(row.tolist() for row in normalized)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string into a normalized dense vector."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("查询为空或不是字符串")
        return self.embed_documents([text])[0]

    def close(self) -> None:
        if self._backend is not None and self._owns_backend:
            close_fn = getattr(self._backend, "close", None)
            if callable(close_fn):
                close_fn()
            self._backend = None
            self._owns_backend = False
        self._closed = True

    def __enter__(self) -> Self:
        if self._closed:
            raise RuntimeError("Embedding 客户端已经关闭")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
