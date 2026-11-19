"""Shared model cache configuration and required-file validation."""

from __future__ import annotations


import os
from pathlib import Path

CACHE_HOME = Path(
    os.environ.get(
        "MARITIME_MODEL_CACHE",
        r"D:\Maritime-RAG\huggingface"
        if os.name == "nt"
        else str(Path(__file__).resolve().parents[2] / "models" / "huggingface"),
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
    # This project's explicit cache setting also replaces old C-drive settings.
    # Must run before importing Transformers / huggingface_hub.
    os.environ["HF_HOME"] = str(CACHE_HOME)
    os.environ["HF_HUB_CACHE"] = str(CACHE_HUB)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_HUB)
    if "TRANSFORMERS_CACHE" in os.environ:
        os.environ["TRANSFORMERS_CACHE"] = str(CACHE_HUB)


def missing_model_files(path: Path, *, bge_m3: bool = True) -> list[str]:
    """Check usable configuration, tokenizer and complete weight files."""
    required = BGE_MODEL_FILES if bge_m3 else ("config.json",)
    return [
        name
        for name in required
        if not (path / name).is_file() or (path / name).stat().st_size == 0
    ]


configure_model_cache()
