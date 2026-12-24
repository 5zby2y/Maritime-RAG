"""SQLite 会话与历史问答轮次持久化仓储。"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..common.exceptions import AppError, ErrorCode
from ..config.settings import DEFAULT_SESSIONS_DB


def _parse_turn_result(raw: Any) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


@contextmanager
def _sqlite_session(path: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    """打开 SQLite 连接；写事务采用 BEGIN IMMEDIATE 避免 WAL 读升写瞬时锁冲突。"""
    conn = sqlite3.connect(
        path,
        timeout=20,
        isolation_level=None if write else "",
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        if write:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        else:
            with conn:
                yield conn
    finally:
        conn.close()


class SessionRepository:
    """聊天会话与多轮问答记录仓储（sessions / turns 表）。"""

    def __init__(self, path: str | Path = DEFAULT_SESSIONS_DB) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """CREATE TABLE IF NOT EXISTS sessions(
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    updated TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS turns(
                    id INTEGER PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    result TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_turns_session_id
                    ON turns(session_id, id);"""
            )

    def _connect(self, *, write: bool = False):
        return _sqlite_session(self.path, write=write)

    @staticmethod
    def _require_session(conn: sqlite3.Connection, sid: str) -> None:
        if not conn.execute("SELECT id FROM sessions WHERE id = ?", (sid,)).fetchone():
            raise AppError(ErrorCode.NOT_FOUND, "会话不存在")

    def create(self, title: str = "新会话") -> str:
        """创建新会话并返回 32 位十六进制 session_id。"""
        sid = uuid.uuid4().hex
        with self._connect(write=True) as conn:
            conn.execute(
                "INSERT INTO sessions(id, title) VALUES (?, ?)", (sid, title[:100])
            )
        return sid

    def list(self) -> list[dict[str, Any]]:
        """按最近更新时间倒序列出全部会话。"""
        with self._connect() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM sessions ORDER BY updated DESC, rowid DESC"
                )
            ]

    def exists(self, sid: str) -> bool:
        """判断指定会话是否存在。"""
        with self._connect() as conn:
            return (
                conn.execute("SELECT 1 FROM sessions WHERE id = ?", (sid,)).fetchone()
                is not None
            )

    def turns(self, sid: str) -> list[dict[str, Any]]:
        """读取指定会话下按时间升序排列的全部问答轮次。"""
        with self._connect() as conn:
            self._require_session(conn, sid)
            return [
                {**_parse_turn_result(row["result"]), "question": row["question"]}
                for row in conn.execute(
                    "SELECT question, result FROM turns WHERE session_id = ? ORDER BY id",
                    (sid,),
                )
            ]

    def history(self, sid: str, *, max_turns: int = 6) -> list[dict[str, str]]:
        """按索引倒序提取最近 max_turns 轮有效对话（不在此处硬截断，交由 ContextManager 预算裁剪）。"""
        with self._connect() as conn:
            self._require_session(conn, sid)
            selected: list[tuple[str, str]] = []
            for row in conn.execute(
                "SELECT question, result FROM turns WHERE session_id = ? ORDER BY id DESC",
                (sid,),
            ):
                parsed = _parse_turn_result(row["result"])
                if not parsed or parsed.get("status") == "invalid":
                    continue
                question = str(row["question"] or "")
                answer = str(parsed.get("answer") or "")
                if not question and not answer:
                    continue
                selected.append((question, answer))
                if len(selected) >= max_turns:
                    break

        history: list[dict[str, str]] = []
        for question, answer in reversed(selected):
            history.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            )
        return history

    def append(self, sid: str, question: str, result: dict[str, Any]) -> None:
        """向指定会话追加一轮问答，并在首轮提问时自动更新会话标题。"""
        data = {k: v for k, v in result.items() if k != "question"}
        with self._connect(write=True) as conn:
            self._require_session(conn, sid)
            count = conn.execute(
                "SELECT count(*) FROM turns WHERE session_id = ?", (sid,)
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO turns(session_id, question, result) VALUES (?, ?, ?)",
                (sid, question, json.dumps(data, ensure_ascii=False)),
            )
            if count == 0:
                conn.execute(
                    "UPDATE sessions SET title = ?, updated = CURRENT_TIMESTAMP WHERE id = ?",
                    (question[:60], sid),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET updated = CURRENT_TIMESTAMP WHERE id = ?",
                    (sid,),
                )

    def clear(self, sid: str) -> None:
        """清空指定会话的历史轮次并重置默认标题。"""
        with self._connect(write=True) as conn:
            self._require_session(conn, sid)
            conn.execute("DELETE FROM turns WHERE session_id = ?", (sid,))
            conn.execute(
                "UPDATE sessions SET title = ?, updated = CURRENT_TIMESTAMP WHERE id = ?",
                ("新会话", sid),
            )

    def delete(self, sid: str) -> None:
        """删除指定会话（外键级联删除其全部轮次）。"""
        with self._connect(write=True) as conn:
            if conn.execute("DELETE FROM sessions WHERE id = ?", (sid,)).rowcount == 0:
                raise AppError(ErrorCode.NOT_FOUND, "会话不存在")
