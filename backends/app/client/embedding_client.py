"""本地 BGE-M3 向量编码客户端、模型缓存定位与精确 Token 计数切分工具。"""

from __future__ import annotations

import gc
import importlib.metadata
import json
import logging
import os
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, Self

import numpy as np

from ..config.settings import PROJECT_ROOT, Settings
from ..repository.file_storage import sha256_file

logger = logging.getLogger(__name__)

EMBEDDING_VERSION = "2.1.0"
LOCAL_MODEL = PROJECT_ROOT / "models" / "bge-m3"
MODEL_NAME = str(LOCAL_MODEL) if LOCAL_MODEL.is_dir() else "BAAI/bge-m3"

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

BGE_MODEL_FILES = (
    "config.json",
    "pytorch_model.bin",
    "sentencepiece.bpe.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "colbert_linear.pt",
    "sparse_linear.pt",
)


def _resolve_cache_home() -> Path:
    try:
        configured = Settings.load().model_cache_dir.strip()
    except Exception:  # noqa: BLE001
        configured = ""
    return Path(configured).expanduser() if configured else PROJECT_ROOT / "models" / "huggingface"


CACHE_HOME = _resolve_cache_home()
CACHE_HUB = CACHE_HOME / "hub"


def configure_model_cache() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(CACHE_HOME)
    os.environ["HF_HUB_CACHE"] = str(CACHE_HUB)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_HUB)
    if "TRANSFORMERS_CACHE" in os.environ:
        os.environ["TRANSFORMERS_CACHE"] = str(CACHE_HUB)


def missing_model_files(path: Path, *, bge_m3: bool = True) -> list[str]:
    required = BGE_MODEL_FILES if bge_m3 else ("config.json",)
    return [n for n in required if not (path / n).is_file() or (path / n).stat().st_size == 0]


def local_model_path(model_name: str, *, cache_dir: Path | None = None) -> Path:
    direct = Path(model_name).expanduser()
    if direct.is_dir():
        return direct.resolve()
    parts = model_name.split("/")
    if (
        direct.is_absolute()
        or model_name.startswith((".", "~"))
        or len(parts) != 2
        or any(not p or p in (".", "..") or "\\" in p or ":" in p for p in parts)
    ):
        raise FileNotFoundError(f"本地模型目录不存在：{model_name}")
    model_cache = (cache_dir or CACHE_HUB) / ("models--" + "--".join(parts))
    ref = model_cache / "refs" / "main"
    if ref.is_file():
        commit = ref.read_text(encoding="utf-8").strip()
        snapshot = model_cache / "snapshots" / commit
        if commit and snapshot.is_dir():
            return snapshot.resolve()
    raise FileNotFoundError(f"未找到已下载的本地模型：{model_name}；请通过 --model 或 --tokenizer 指定完整模型目录")


class TokenCounter:
    """基于本地 BGE Tokenizer 的精确计数与切分器（不可用时降级为 UTF-8 保守估算）。"""

    _MAX_CACHE_SIZE = 8192

    def __init__(self, tokenizer: Any = None, model_name: str = "BAAI/bge-m3") -> None:
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.mode = "bge_tokenizer" if tokenizer is not None else "utf8_conservative"
        self._cache: dict[str, int] = {}
        self._lock = threading.Lock()

    @classmethod
    def load(cls, model_name: str = "BAAI/bge-m3", *, require_exact: bool = False) -> TokenCounter:
        configure_model_cache()
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                str(local_model_path(model_name)),
                local_files_only=True,
                trust_remote_code=False,
                cache_dir=str(CACHE_HUB),
            )
            return cls(tokenizer, model_name)
        except (ImportError, OSError) as exc:
            if require_exact:
                raise RuntimeError("BGE tokenizer 无法加载，请检查依赖并提供完整的本地模型目录。") from exc
            logger.warning("没有可用的 BGE tokenizer，降级为 UTF-8 保守计数：%s", exc)
            return cls(None, model_name)

    def count(self, text: str) -> int:
        with self._lock:
            if (cached := self._cache.get(text)) is not None:
                return cached
            value = (
                len(text.encode("utf-8")) + 2
                if self.tokenizer is None
                else len(self.tokenizer.encode(text, add_special_tokens=True, truncation=False))
            )
            if len(self._cache) >= self._MAX_CACHE_SIZE:
                self._cache.pop(next(iter(self._cache)))
            self._cache[text] = value
            return value

    def prefix_length(self, text: str, budget: int) -> int:
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if self.count(text[:mid]) <= budget:
                low = mid
            else:
                high = mid - 1
        return low

    def split(self, text: str, budget: int) -> list[str]:
        if budget < 8:
            raise ValueError("切块内容预算过小，请增大 max_tokens 或减少标题上下文。")
        result: list[str] = []
        remaining = text.strip()
        while remaining:
            if self.count(remaining) <= budget:
                result.append(remaining)
                break
            end = self.prefix_length(remaining, budget)
            if end == 0:
                raise ValueError("单个字符超过 token 预算。")
            floor = max(1, int(end * 0.65))
            breaks = [i + 1 for i, c in enumerate(remaining[:end]) if i + 1 >= floor and c in "\n。！？.!?;； "]
            if breaks:
                end = breaks[-1]
            if part := remaining[:end].strip():
                result.append(part)
            remaining = remaining[end:].lstrip()
        return result

    def tail(self, text: str, budget: int) -> str:
        if budget <= 2:
            return ""
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if self.count(text[-mid:]) <= budget:
                low = mid
            else:
                high = mid - 1
        result = text[-low:].strip() if low else ""
        while result and self.count(result) > budget:
            result = result[1:]
        return result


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
        if self.batch_size < 1 or not 8 <= self.max_length <= 8192 or self.dimension < 1:
            raise ValueError("batch_size / max_length / dimension 参数不合法")
        valid_device = self.device in ("cpu", "cuda") or (
            self.device.startswith("cuda:") and self.device[5:].isdigit()
        )
        if not valid_device:
            raise ValueError("device 必须是 cpu、cuda 或 cuda:设备编号")
        if self.device == "cpu" and self.use_fp16:
            raise ValueError("CPU 不支持本项目的 fp16 模式")
        if not self.model_name.strip():
            raise ValueError("模型名称或目录不能为空")


class EmbeddingBackend(Protocol):
    def encode(self, texts: list[str]) -> Any: ...


def close_matrix(matrix: Any) -> None:
    if matrix is not None:
        try:
            matrix.flush()
        finally:
            matrix._mmap.close()


def read_chunks(path: str | Path) -> Iterator[dict[str, Any]]:
    """逐行读取 chunks.jsonl，优先使用 embedding_text 作为待编码文本。"""
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL 第 {line_no} 行格式错误") from exc
            if not row.get("chunk_id"):
                raise ValueError(f"JSONL 第 {line_no} 行缺少 chunk_id")
            text = (row.get("embedding_text") or row.get("text") or "").strip()
            if not text:
                raise ValueError(f"chunk {row['chunk_id']} 文本为空")
            row["embedding_text"] = text
            yield row


def iter_batches(rows: Iterable[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    for row in rows:
        batch.append(row)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def normalize_vectors(vectors: Any, rows: int, dimension: int) -> np.ndarray:
    """校验维度与有限性，并执行 L2 归一化。"""
    values = np.asarray(vectors, dtype=np.float32)
    if values.shape != (rows, dimension):
        raise ValueError(f"模型向量维度异常：{values.shape}，预期 {(rows, dimension)}")
    if not np.all(np.isfinite(values)):
        raise ValueError("模型产生 NaN/Inf 向量")
    norms = np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("模型产生零向量")
    return np.ascontiguousarray(values / norms, dtype=np.float32)


def resolve_model(config: EmbeddingConfig) -> Path:
    config.validate()
    local = local_model_path(config.model_name)
    if missing := missing_model_files(local):
        raise RuntimeError(f"本地 BGE-M3 模型不完整：{local}；缺少 {', '.join(missing)}")
    logger.info("使用本地模型：%s", local)
    return local


def model_identity(path: Path, config: EmbeddingConfig) -> dict[str, Any]:
    """计算模型目录权重与词表的确定性 SHA-256 指纹。"""
    suffixes = {".json", ".txt", ".model", ".safetensors", ".bin", ".pt"}
    files = [
        {"name": p.relative_to(path).as_posix(), "size": p.stat().st_size, "sha256": sha256_file(p)}
        for p in sorted(path.rglob("*"), key=lambda x: x.relative_to(path).as_posix())
        if p.is_file() and p.suffix in suffixes
    ]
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


def runtime_environment(path: Path, config: EmbeddingConfig) -> dict[str, Any]:
    packages = {}
    for name in ("FlagEmbedding", "transformers", "torch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not_installed"
    return {"path": str(path), "packages": packages, "device": config.device, "fp16": config.use_fp16}


def published_run(output_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    """读取并校验 embeddings/current.json 指向的已发布向量批次。"""
    root = Path(output_dir).expanduser().resolve()
    current = root / "current.json"
    if not current.is_file():
        raise RuntimeError(f"尚无完整发布的向量批次：{current} 不存在，请先执行离线向量生成。")
    pointer = json.loads(current.read_text(encoding="utf-8"))
    run = (root / pointer["run"]).resolve()
    if run.parent != root / "runs":
        raise ValueError("非法 embedding generation 路径")
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if pointer.get("rows") != manifest.get("rows") or pointer.get("dimension") != manifest.get("dimension"):
        raise ValueError("current.json 与 manifest 的向量数量或维度不一致")
    return run, manifest


class BGEBackend:
    """本机 BGE-M3 稠密向量编码后端。"""

    def __init__(self, model_path: Path, config: EmbeddingConfig) -> None:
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
            idx = int(config.device.split(":")[1]) if ":" in config.device else 0
            if idx >= torch.cuda.device_count():
                raise ValueError(f"CUDA 设备不存在：{config.device}")

        self.config = config
        configure_model_cache()
        if config.device == "cpu" and config.cpu_threads is not None:
            torch.set_num_threads(config.cpu_threads)
        t0 = perf_counter()
        logger.info("加载 BGE-M3 | device=%s | fp16=%s | batch=%s", config.device, config.use_fp16, config.batch_size)
        self.model: Any = BGEM3FlagModel(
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
        self.model.model.to(config.device)
        self.model.model.eval()
        logger.info("BGE-M3 已加载 | %.2f s", perf_counter() - t0)

    def encode(self, texts: list[str]) -> np.ndarray:
        import torch

        if not texts:
            return np.empty((0, self.config.dimension), dtype=np.float32)
        return np.concatenate(
            [self._encode_batch(texts[i : i + self.config.batch_size], torch) for i in range(0, len(texts), self.config.batch_size)],
            axis=0,
        )

    def _encode_batch(self, texts: list[str], torch: Any) -> np.ndarray:
        inputs = self.model.tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        if inputs["input_ids"].shape[1] > self.config.max_length:
            raise ValueError("文本超过 max_length，未截断文本")
        try:
            with torch.no_grad():
                out = self.model.model(
                    inputs.to(self.config.device),
                    return_dense=True, return_sparse=False, return_colbert_vecs=False,
                )
                return out["dense_vecs"].detach().float().cpu().numpy()
        except torch.cuda.OutOfMemoryError as exc:
            if not self.config.device.startswith("cuda"):
                raise
            if len(texts) == 1:
                raise RuntimeError("单条文本超过显存容量，请改用 --device cpu") from exc
        del inputs
        torch.cuda.empty_cache()
        mid = len(texts) // 2
        logger.warning("显存不足，将批次 %s 拆成 %s + %s", len(texts), mid, len(texts) - mid)
        return np.concatenate([self._encode_batch(texts[:mid], torch), self._encode_batch(texts[mid:], torch)], axis=0)

    def close(self) -> None:
        model, self.model = self.model, None
        del model
        gc.collect()
        if self.config.device.startswith("cuda"):
            import torch

            with torch.cuda.device(self.config.device):
                torch.cuda.empty_cache()


class QueryEncoder:
    """绑定入库批次指纹的本地 BGE-M3 查询编码器（线程安全延迟加载）。"""

    def __init__(
        self,
        output_dir: str | Path | None = None,
        *,
        manifest: dict[str, Any] | None = None,
        model_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        if manifest is None:
            if output_dir is None:
                raise ValueError("需要 embedding 输出目录或 manifest")
            _, manifest = published_run(output_dir)
        elif output_dir is not None:
            raise ValueError("output_dir 与 manifest 不能同时指定")

        self.manifest = json.loads(json.dumps(manifest))
        self.config = EmbeddingConfig(**self.manifest["config"])
        if device is not None:
            self.config.device = device
            if device == "cpu":
                self.config.use_fp16 = False
        self.config.validate()

        saved = self.manifest.get("resolved_model")
        if model_path is not None:
            self.resolved = Path(model_path).expanduser().resolve()
            if not self.resolved.is_dir():
                raise ValueError("指定的本地模型目录不存在")
        else:
            self.resolved = Path(saved) if saved and Path(saved).is_dir() else resolve_model(self.config)

        expected = self.manifest["model_identity"]
        if expected.get("identity_version") != 2 or model_identity(self.resolved, self.config) != expected:
            raise ValueError("模型文件内容与入库批次不一致，请使用对应模型")

        self.counter = TokenCounter.load(str(self.resolved), require_exact=True)
        self.backend: BGEBackend | None = None
        self._lock = threading.Lock()
        self.closed = False

    def encode(self, texts: str | list[str]) -> np.ndarray:
        single = isinstance(texts, str)
        values = [texts] if single else list(texts)
        if not values:
            return np.empty((0, self.config.dimension), dtype=np.float32)
        if any(not isinstance(t, str) or not t.strip() for t in values):
            raise ValueError("查询为空或不是字符串")

        with self._lock:
            if self.closed:
                raise RuntimeError("查询编码器已经关闭")
            if any(self.counter.count(t) > self.config.max_length for t in values):
                raise ValueError("查询超过 max_length，未截断文本")
            if self.backend is None:
                self.backend = BGEBackend(self.resolved, self.config)
            raw = self.backend.encode(values)
        vectors = normalize_vectors(raw, len(values), self.config.dimension)
        return vectors[0] if single else vectors

    def close(self) -> None:
        with self._lock:
            if self.backend is not None:
                self.backend.close()
                self.backend = None
            self.closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
