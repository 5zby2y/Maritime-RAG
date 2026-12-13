"""Serialize, sample and export AIS results."""

import csv
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any


def serialize(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {k: serialize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [serialize(v) for v in value]
    return value


def uniform_sample_indices(total: int, limit: int) -> list[int]:
    """0-based uniform indices across [0, total - 1], always keeping start & end."""
    if total <= 0:
        return []
    if total <= limit:
        return list(range(total))
    if limit == 1:
        return [total - 1]
    return [round(i * (total - 1) / (limit - 1)) for i in range(limit)]


def resolve_export_path(filename: str, workspace: Path) -> Path:
    name = Path(filename.strip()).name
    if not name or name in (".", "..") or not name.lower().endswith(".csv"):
        raise ValueError(
            "export_csv 必须是以 .csv 结尾的文件名（如 track_212654000.csv）"
        )
    workspace.mkdir(parents=True, exist_ok=True)
    root = workspace.resolve()
    target = workspace / name
    if target.is_symlink():
        raise ValueError("export_csv 不允许写入符号链接文件")
    path = target.resolve()
    if not path.is_relative_to(root):
        raise ValueError("export_csv 路径超出 workspace 工作区")
    return path


def write_csv(path: Path, rows: list[dict]) -> dict[str, Any]:
    columns = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        if columns:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    return {
        "exported_csv": str(path),
        "exported_rows": len(rows),
        "exported_columns": columns,
    }
