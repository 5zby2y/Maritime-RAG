"""Validate an immutable batch before opening a database transaction."""

import json
from pathlib import Path

import numpy as np

from ..infra.embedding_store import read_chunks
from ..infra.storage import sha256_file, sha256_json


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
