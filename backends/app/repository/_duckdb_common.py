"""AIS 与海洋气象仓储共用的只读 DuckDB 连接、安全超时中断、时间戳规范化与结果序列化辅助。"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb

STATEMENT_TIMEOUT_SEC = 15.0


def escape_like(value: str) -> str:
    """转义 SQL ILIKE 通配符（配合 ESCAPE '\\' 使用）。"""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def serialize_value(value: Any) -> Any:
    """将 DuckDB/Python 查询结果递归转为严格 JSON 兼容值（NaN/Inf 统一转为 None）。"""
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (float, Decimal)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, dict):
        return {k: serialize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [serialize_value(v) for v in value]
    return value


def parse_utc_timestamp(value: str | None, field: str) -> datetime | None:
    """将 ISO 8601（含 T/Z/时区偏移）或 'YYYY-MM-DD HH:MM:SS' 统一解析为 UTC 无时区 datetime。"""
    cleaned = str(value).strip() if value is not None else ""
    if not cleaned:
        return None
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"{field} 时间格式无效（应为 UTC ISO 8601 或 YYYY-MM-DD HH:MM:SS）"
        ) from exc
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(UTC).replace(tzinfo=None)
    return parsed


def find_parquet_files(directory: Path) -> list[Path]:
    """递归发现目录下所有非隐藏的 Parquet 文件（已 resolve 且排序）。"""
    if not directory.is_dir():
        return []
    root = directory.resolve()
    return sorted(
        p.resolve()
        for p in root.rglob("*.parquet")
        if p.is_file()
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )


@contextmanager
def open_duckdb_views(
    views: Mapping[str, Sequence[Path]],
    *,
    timeout_seconds: float = STATEMENT_TIMEOUT_SEC,
    timeout_message: str = "查询超时，请缩小时间或区域范围",
) -> Iterator[duckdb.DuckDBPyConnection]:
    """打开隔离的内存 DuckDB 连接，注册 Parquet 只读视图，并带线程安全的超时中断与扩展锁定。"""
    conn = duckdb.connect(":memory:")
    lock = threading.Lock()
    closed = False
    timed_out = False

    def _interrupt() -> None:
        nonlocal timed_out
        with lock:
            if closed:
                return
            timed_out = True
            try:
                conn.interrupt()
            except duckdb.ConnectionException:
                pass

    timer = threading.Timer(timeout_seconds, _interrupt)
    timer.daemon = True
    try:
        conn.execute("SET TimeZone = 'UTC'")
        conn.execute("SET autoinstall_known_extensions = false")
        conn.execute("SET autoload_known_extensions = false")
        for view_name, files in views.items():
            file_list = ", ".join(
                "'" + fp.as_posix().replace("'", "''") + "'" for fp in files
            )
            conn.execute(
                f"CREATE VIEW {view_name} AS "
                f"SELECT * FROM read_parquet([{file_list}], "
                "union_by_name=true, hive_partitioning=false)"
            )
        timer.start()
        yield conn
    except duckdb.InterruptException as exc:
        if timed_out:
            raise TimeoutError(timeout_message) from exc
        raise
    finally:
        timer.cancel()
        with lock:
            closed = True
            conn.close()


def exec_duckdb(
    conn: duckdb.DuckDBPyConnection,
    sql: str,
    params: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """执行 DuckDB SQL 并将结果转为严格 JSON 兼容的字典列表。"""
    rel = conn.execute(sql, params) if params is not None else conn.execute(sql)
    cols = [desc[0] for desc in (rel.description or ())]
    return [
        {col: serialize_value(val) for col, val in zip(cols, row, strict=False)}
        for row in rel.fetchall()
    ]
