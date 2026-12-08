"""Shared offline HuggingFace model cache configuration."""

from __future__ import annotations

import os
from pathlib import Path

from ..core.settings import PROJECT_ROOT

CACHE_HOME = Path(
    os.environ.get(
        "MARITIME_MODEL_CACHE",
        r"D:\Maritime-RAG\huggingface"
        if os.name == "nt"
        else str(PROJECT_ROOT / "models" / "huggingface"),
    )
)
CACHE_HUB = CACHE_HOME / "hub"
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
    return [
        name
        for name in required
        if not (path / name).is_file() or (path / name).stat().st_size == 0
    ]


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
        if commit and all(char in "0123456789abcdefABCDEF" for char in commit):
            snapshot = model_cache / "snapshots" / commit
            if snapshot.is_dir():
                return snapshot.resolve()
    raise FileNotFoundError(
        f"未找到已下载的本地模型：{model_name}；请通过 --model 或 --tokenizer 指定完整模型目录"
    )


configure_model_cache()
