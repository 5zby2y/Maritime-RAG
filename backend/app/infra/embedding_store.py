"""Read published vector batches without importing any model backends."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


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
            if not isinstance(row, dict) or not row.get("chunk_id"):
                raise ValueError(f"JSONL 第 {line_number} 行缺少 chunk_id")
            text = (row.get("embedding_text") or row.get("text") or "").strip()
            if not text:
                raise ValueError(f"chunk {row['chunk_id']} 文本为空")
            row["embedding_text"] = text
            yield row


def published_run(output_dir: str | Path) -> tuple[Path, dict]:
    root = Path(output_dir).expanduser().resolve()
    if not (root / "current.json").is_file():
        raise RuntimeError(
            f"尚无完整发布的向量批次：{root / 'current.json'} 不存在。"
            "请先运行 python -m backend.app.cli embed，成功后再运行 "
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
