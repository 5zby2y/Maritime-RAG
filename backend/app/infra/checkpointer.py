"""Enterprise persistent LangGraph checkpointers (SQLite WAL & PostgreSQL) and factory."""

from __future__ import annotations

import asyncio
import random
import re
import sqlite3
import threading
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Self

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.memory import MemorySaver

from ..core.settings import DATA_DIR, read_settings
from .db import SCHEMA, DatabaseConfig

_SCHEMA_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DEFAULT_SQLITE_CHECKPOINT_PATH = DATA_DIR / "chat" / "checkpoints.sqlite3"


def _to_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, str):
        return value.encode("utf-8")
    return bytes(value)


def _next_checkpoint_version(current: str | int | None) -> str:
    if current is None:
        current_v = 0
    elif isinstance(current, int):
        current_v = current
    else:
        current_v = int(str(current).split(".")[0])
    next_v = current_v + 1
    next_h = random.random()
    return f"{next_v:032}.{next_h:016}"


def _matches_metadata_filter(
    metadata: dict[str, Any], filter_dict: dict[str, Any] | None
) -> bool:
    if not filter_dict:
        return True
    return all(metadata.get(k) == v for k, v in filter_dict.items())


class SqliteCheckpointSaver(BaseCheckpointSaver[str]):
    """Zero-extra-dependency SQLite (WAL mode) persistent LangGraph checkpointer."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_SQLITE_CHECKPOINT_PATH,
        *,
        serde: Any = None,
    ) -> None:
        super().__init__(serde=serde)
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._closed = False
        self.setup()

    def setup(self) -> None:
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT NOT NULL,
                    checkpoint BLOB NOT NULL,
                    metadata_type TEXT NOT NULL,
                    metadata BLOB NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_checkpoint_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    type TEXT NOT NULL,
                    value BLOB NOT NULL,
                    task_path TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_lg_checkpoints_lookup
                ON lg_checkpoints (thread_id, checkpoint_ns, checkpoint_id DESC)
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.close()

    def _load_writes(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> list[tuple[str, str, Any]]:
        rows = self._conn.execute(
            """
            SELECT task_id, channel, type, value
            FROM lg_checkpoint_writes
            WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
            ORDER BY task_id ASC, idx ASC
            """,
            (thread_id, checkpoint_ns, checkpoint_id),
        ).fetchall()
        return [
            (
                str(row["task_id"]),
                str(row["channel"]),
                self.serde.loads_typed((str(row["type"]), _to_bytes(row["value"]))),
            )
            for row in rows
        ]

    def _row_to_tuple(
        self, row: sqlite3.Row, *, override_config: RunnableConfig | None = None
    ) -> CheckpointTuple:
        thread_id = str(row["thread_id"])
        checkpoint_ns = str(row["checkpoint_ns"])
        checkpoint_id = str(row["checkpoint_id"])
        parent_checkpoint_id = row["parent_checkpoint_id"]
        checkpoint: Checkpoint = self.serde.loads_typed(
            (str(row["type"]), _to_bytes(row["checkpoint"]))
        )
        metadata: CheckpointMetadata = self.serde.loads_typed(
            (str(row["metadata_type"]), _to_bytes(row["metadata"]))
        )
        pending_writes = self._load_writes(thread_id, checkpoint_ns, checkpoint_id)
        effective_config: RunnableConfig = (
            override_config
            if override_config is not None
            else {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            }
        )
        parent_config: RunnableConfig | None = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": str(parent_checkpoint_id),
                }
            }
            if parent_checkpoint_id
            else None
        )
        return CheckpointTuple(
            config=effective_config,
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config.get("configurable") or {}
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)
        with self._lock:
            if checkpoint_id:
                row = self._conn.execute(
                    """
                    SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                           type, checkpoint, metadata_type, metadata
                    FROM lg_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
                if row is None:
                    return None
                return self._row_to_tuple(row, override_config=config)

            row = self._conn.execute(
                """
                SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                       type, checkpoint, metadata_type, metadata
                FROM lg_checkpoints
                WHERE thread_id = ? AND checkpoint_ns = ?
                ORDER BY checkpoint_id DESC
                LIMIT 1
                """,
                (thread_id, checkpoint_ns),
            ).fetchone()
            if row is None:
                return None
            return self._row_to_tuple(row)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        clauses: list[str] = []
        params: list[Any] = []
        if config:
            configurable = config.get("configurable") or {}
            if "thread_id" in configurable:
                clauses.append("thread_id = ?")
                params.append(str(configurable["thread_id"]))
            if configurable.get("checkpoint_ns") is not None:
                clauses.append("checkpoint_ns = ?")
                params.append(str(configurable["checkpoint_ns"]))
            if checkpoint_id := get_checkpoint_id(config):
                clauses.append("checkpoint_id = ?")
                params.append(str(checkpoint_id))
        if before and (before_id := get_checkpoint_id(before)):
            clauses.append("checkpoint_id < ?")
            params.append(str(before_id))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                   type, checkpoint, metadata_type, metadata
            FROM lg_checkpoints
            {where_sql}
            ORDER BY checkpoint_id DESC
        """

        results: list[CheckpointTuple] = []
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
            remaining = limit
            for row in rows:
                if remaining is not None and remaining <= 0:
                    break
                metadata = self.serde.loads_typed(
                    (str(row["metadata_type"]), _to_bytes(row["metadata"]))
                )
                if not _matches_metadata_filter(metadata, filter):
                    continue
                results.append(self._row_to_tuple(row))
                if remaining is not None:
                    remaining -= 1
        yield from results

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        del new_versions
        configurable = config.get("configurable") or {}
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        parent_checkpoint_id = configurable.get("checkpoint_id")
        checkpoint_id = str(checkpoint["id"])
        ckpt_type, ckpt_bytes = self.serde.dumps_typed(checkpoint)
        meta_payload = get_checkpoint_metadata(config, metadata)
        meta_type, meta_bytes = self.serde.dumps_typed(meta_payload)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO lg_checkpoints (
                    thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                    type, checkpoint, metadata_type, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                    str(parent_checkpoint_id) if parent_checkpoint_id else None,
                    ckpt_type,
                    sqlite3.Binary(ckpt_bytes),
                    meta_type,
                    sqlite3.Binary(meta_bytes),
                ),
            )
            self._conn.commit()
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config.get("configurable") or {}
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = str(configurable["checkpoint_id"])
        with self._lock:
            for idx, (channel, value) in enumerate(writes):
                write_idx = WRITES_IDX_MAP.get(channel, idx)
                val_type, val_bytes = self.serde.dumps_typed(value)
                verb = "INSERT OR IGNORE" if write_idx >= 0 else "INSERT OR REPLACE"
                self._conn.execute(
                    f"""
                    {verb} INTO lg_checkpoint_writes (
                        thread_id, checkpoint_ns, checkpoint_id,
                        task_id, idx, channel, type, value, task_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        write_idx,
                        channel,
                        val_type,
                        sqlite3.Binary(val_bytes),
                        task_path,
                    ),
                )
            self._conn.commit()

    def delete_thread(self, thread_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM lg_checkpoint_writes WHERE thread_id = ?", (thread_id,)
            )
            self._conn.execute(
                "DELETE FROM lg_checkpoints WHERE thread_id = ?", (thread_id,)
            )
            self._conn.commit()

    def get_next_version(self, current: str | None, channel: None) -> str:
        del channel
        return _next_checkpoint_version(current)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(
            self.put, config, checkpoint, metadata, new_versions
        )

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


class PostgresCheckpointSaver(BaseCheckpointSaver[str]):
    """Zero-extra-dependency PostgreSQL (psycopg3) persistent LangGraph checkpointer."""

    def __init__(
        self,
        *,
        dsn: str | None = None,
        db_config: DatabaseConfig | None = None,
        connect_fn: Callable[[], Any] | None = None,
        schema: str = SCHEMA,
        auto_setup: bool = True,
        serde: Any = None,
    ) -> None:
        super().__init__(serde=serde)
        if not _SCHEMA_IDENT_RE.fullmatch(schema):
            raise ValueError(f"非法的 PostgreSQL schema 名称：{schema}")
        self.schema = schema
        self.dsn = dsn
        self.db_config = db_config
        self._connect_fn = connect_fn
        self._lock = threading.RLock()
        self.checkpoints_table = f"{self.schema}.lg_checkpoints"
        self.writes_table = f"{self.schema}.lg_checkpoint_writes"
        if auto_setup:
            self.setup()

    def _connect(self):
        if self._connect_fn is not None:
            return self._connect_fn()
        if self.dsn:
            try:
                import psycopg
            except ImportError as exc:
                raise RuntimeError("缺少 psycopg 依赖，请先安装 psycopg") from exc
            return psycopg.connect(self.dsn, application_name="maritime-rag")
        cfg = self.db_config or DatabaseConfig.load()
        return cfg.connect()

    def setup(self) -> None:
        with self._lock, self._connect() as conn, conn.cursor() as cur:
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {self.schema}")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.checkpoints_table} (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT NOT NULL,
                    checkpoint BYTEA NOT NULL,
                    metadata_type TEXT NOT NULL,
                    metadata BYTEA NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.writes_table} (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    type TEXT NOT NULL,
                    value BYTEA NOT NULL,
                    task_path TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                )
                """
            )
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_lg_checkpoints_lookup
                ON {self.checkpoints_table} (thread_id, checkpoint_ns, checkpoint_id DESC)
                """
            )

    def _load_writes(
        self, cur: Any, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> list[tuple[str, str, Any]]:
        cur.execute(
            f"""
            SELECT task_id, channel, type, value
            FROM {self.writes_table}
            WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s
            ORDER BY task_id ASC, idx ASC
            """,
            (thread_id, checkpoint_ns, checkpoint_id),
        )
        rows = cur.fetchall()
        return [
            (
                str(row[0]),
                str(row[1]),
                self.serde.loads_typed((str(row[2]), _to_bytes(row[3]))),
            )
            for row in rows
        ]

    def _row_to_tuple(
        self,
        cur: Any,
        row: Sequence[Any],
        *,
        override_config: RunnableConfig | None = None,
    ) -> CheckpointTuple:
        thread_id = str(row[0])
        checkpoint_ns = str(row[1])
        checkpoint_id = str(row[2])
        parent_checkpoint_id = row[3]
        checkpoint: Checkpoint = self.serde.loads_typed(
            (str(row[4]), _to_bytes(row[5]))
        )
        metadata: CheckpointMetadata = self.serde.loads_typed(
            (str(row[6]), _to_bytes(row[7]))
        )
        pending_writes = self._load_writes(cur, thread_id, checkpoint_ns, checkpoint_id)
        effective_config: RunnableConfig = (
            override_config
            if override_config is not None
            else {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            }
        )
        parent_config: RunnableConfig | None = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": str(parent_checkpoint_id),
                }
            }
            if parent_checkpoint_id
            else None
        )
        return CheckpointTuple(
            config=effective_config,
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config.get("configurable") or {}
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)
        with self._lock, self._connect() as conn, conn.cursor() as cur:
            if checkpoint_id:
                cur.execute(
                    f"""
                    SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                           type, checkpoint, metadata_type, metadata
                    FROM {self.checkpoints_table}
                    WHERE thread_id = %s AND checkpoint_ns = %s AND checkpoint_id = %s
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                )
                row = cur.fetchone()
                if row is None:
                    return None
                return self._row_to_tuple(cur, row, override_config=config)

            cur.execute(
                f"""
                SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                       type, checkpoint, metadata_type, metadata
                FROM {self.checkpoints_table}
                WHERE thread_id = %s AND checkpoint_ns = %s
                ORDER BY checkpoint_id DESC
                LIMIT 1
                """,
                (thread_id, checkpoint_ns),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return self._row_to_tuple(cur, row)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        clauses: list[str] = []
        params: list[Any] = []
        if config:
            configurable = config.get("configurable") or {}
            if "thread_id" in configurable:
                clauses.append("thread_id = %s")
                params.append(str(configurable["thread_id"]))
            if configurable.get("checkpoint_ns") is not None:
                clauses.append("checkpoint_ns = %s")
                params.append(str(configurable["checkpoint_ns"]))
            if checkpoint_id := get_checkpoint_id(config):
                clauses.append("checkpoint_id = %s")
                params.append(str(checkpoint_id))
        if before and (before_id := get_checkpoint_id(before)):
            clauses.append("checkpoint_id < %s")
            params.append(str(before_id))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                   type, checkpoint, metadata_type, metadata
            FROM {self.checkpoints_table}
            {where_sql}
            ORDER BY checkpoint_id DESC
        """

        results: list[CheckpointTuple] = []
        with self._lock, self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()
            remaining = limit
            for row in rows:
                if remaining is not None and remaining <= 0:
                    break
                metadata = self.serde.loads_typed(
                    (str(row[6]), _to_bytes(row[7]))
                )
                if not _matches_metadata_filter(metadata, filter):
                    continue
                results.append(self._row_to_tuple(cur, row))
                if remaining is not None:
                    remaining -= 1
        yield from results

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        del new_versions
        configurable = config.get("configurable") or {}
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        parent_checkpoint_id = configurable.get("checkpoint_id")
        checkpoint_id = str(checkpoint["id"])
        ckpt_type, ckpt_bytes = self.serde.dumps_typed(checkpoint)
        meta_payload = get_checkpoint_metadata(config, metadata)
        meta_type, meta_bytes = self.serde.dumps_typed(meta_payload)
        with self._lock, self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {self.checkpoints_table} (
                    thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                    type, checkpoint, metadata_type, metadata
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id)
                DO UPDATE SET
                    parent_checkpoint_id = EXCLUDED.parent_checkpoint_id,
                    type = EXCLUDED.type,
                    checkpoint = EXCLUDED.checkpoint,
                    metadata_type = EXCLUDED.metadata_type,
                    metadata = EXCLUDED.metadata
                """,
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                    str(parent_checkpoint_id) if parent_checkpoint_id else None,
                    ckpt_type,
                    ckpt_bytes,
                    meta_type,
                    meta_bytes,
                ),
            )
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config.get("configurable") or {}
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = str(configurable["checkpoint_id"])
        with self._lock, self._connect() as conn, conn.cursor() as cur:
            for idx, (channel, value) in enumerate(writes):
                write_idx = WRITES_IDX_MAP.get(channel, idx)
                val_type, val_bytes = self.serde.dumps_typed(value)
                conflict_action = (
                    "DO NOTHING"
                    if write_idx >= 0
                    else (
                        "DO UPDATE SET channel = EXCLUDED.channel, "
                        "type = EXCLUDED.type, value = EXCLUDED.value, "
                        "task_path = EXCLUDED.task_path"
                    )
                )
                cur.execute(
                    f"""
                    INSERT INTO {self.writes_table} (
                        thread_id, checkpoint_ns, checkpoint_id,
                        task_id, idx, channel, type, value, task_path
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                    {conflict_action}
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        write_idx,
                        channel,
                        val_type,
                        val_bytes,
                        task_path,
                    ),
                )

    def delete_thread(self, thread_id: str) -> None:
        with self._lock, self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {self.writes_table} WHERE thread_id = %s", (thread_id,)
            )
            cur.execute(
                f"DELETE FROM {self.checkpoints_table} WHERE thread_id = %s",
                (thread_id,),
            )

    def get_next_version(self, current: str | None, channel: None) -> str:
        del channel
        return _next_checkpoint_version(current)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(
            self.put, config, checkpoint, metadata, new_versions
        )

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)


def create_checkpointer(
    kind: str | None = None,
    *,
    sqlite_path: str | Path | None = None,
    dsn: str | None = None,
    conn_string: str | None = None,
    db_config: DatabaseConfig | None = None,
    connect_fn: Callable[[], Any] | None = None,
    **kwargs: Any,
) -> BaseCheckpointSaver | None:
    """Unified factory for LangGraph checkpointers.

    Supported kinds:
    - ``"memory"``: in-process ``MemorySaver`` (default when ``MARITIME_CHECKPOINTER`` is unset).
    - ``"sqlite"``: persistent WAL-mode ``SqliteCheckpointSaver``.
    - ``"postgres"``: persistent psycopg3 ``PostgresCheckpointSaver``.
    - ``"auto"`` / ``None``: read ``MARITIME_CHECKPOINTER`` env var (default ``"memory"``).
    - ``"none"``: stateless execution without checkpoint persistence.
    """
    settings = read_settings()
    if kind is None:
        normalized = (settings.get("MARITIME_CHECKPOINTER") or "memory").strip().lower()
    else:
        normalized = str(kind).strip().lower()
        if normalized == "auto":
            normalized = (
                (settings.get("MARITIME_CHECKPOINTER") or "memory").strip().lower()
            )

    if normalized in ("", "none"):
        return None
    if normalized == "memory":
        return MemorySaver()
    if normalized == "sqlite":
        path = (
            sqlite_path
            or settings.get("MARITIME_CHECKPOINT_SQLITE_PATH")
            or DEFAULT_SQLITE_CHECKPOINT_PATH
        )
        return SqliteCheckpointSaver(path, **kwargs)
    if normalized == "postgres":
        effective_dsn = (
            dsn
            or conn_string
            or settings.get("MARITIME_CHECKPOINT_POSTGRES_DSN")
            or None
        )
        return PostgresCheckpointSaver(
            dsn=effective_dsn,
            db_config=db_config,
            connect_fn=connect_fn,
            **kwargs,
        )
    raise ValueError(
        f"不支持的 checkpointer 类型：{kind}（支持 memory / sqlite / postgres / auto / none）"
    )


__all__ = [
    "DEFAULT_SQLITE_CHECKPOINT_PATH",
    "PostgresCheckpointSaver",
    "SqliteCheckpointSaver",
    "create_checkpointer",
]
