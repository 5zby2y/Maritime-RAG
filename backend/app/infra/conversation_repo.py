"""SQLite persistence for chat sessions and turns."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from ..core.config import DATA_DIR
from ..core.exceptions import NotFoundError

DEFAULT_PATH = DATA_DIR / "chat" / "sessions.sqlite3"
HISTORY_TURNS = 6


@contextmanager
def _sqlite_session(path: Path):
    conn = sqlite3.connect(path, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _decode_turn(row: sqlite3.Row) -> dict:
    try:
        result = json.loads(row["result"])
    except (TypeError, ValueError):
        result = {}
    if not isinstance(result, dict):
        result = {}
    # SQLite is authoritative even for older JSON that includes these fields.
    result.update(question=row["question"], turn_id=str(row["id"]))
    return result


class ConversationRepository:
    def __init__(self, path=DEFAULT_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(
                """CREATE TABLE IF NOT EXISTS sessions(
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, updated TEXT DEFAULT CURRENT_TIMESTAMP);
                CREATE TABLE IF NOT EXISTS turns(id INTEGER PRIMARY KEY, session_id TEXT NOT NULL,
                    question TEXT NOT NULL, result TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE);
                CREATE INDEX IF NOT EXISTS turns_by_session ON turns(session_id, id);"""
            )

    def connect(self):
        return _sqlite_session(self.path)

    def create(self, title="新会话"):
        sid = uuid.uuid4().hex
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO sessions(id,title) VALUES (?,?)", (sid, title[:100])
            )
        return sid

    def list(self):
        with self.connect() as conn:
            return [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM sessions ORDER BY updated DESC,rowid DESC"
                )
            ]

    def exists(self, sid) -> bool:
        with self.connect() as conn:
            return (
                conn.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone()
                is not None
            )

    @contextmanager
    def _session(self, sid):
        with self.connect() as conn:
            if not conn.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone():
                raise NotFoundError("会话不存在")
            yield conn

    def turns(self, sid):
        with self._session(sid) as conn:
            rows = conn.execute(
                "SELECT id,question,result FROM turns WHERE session_id=? ORDER BY id",
                (sid,),
            )
            return [_decode_turn(row) for row in rows]

    def history(self, sid):
        # A SQL LIMIT would count invalid results towards the context window.
        recent = []
        with self._session(sid) as conn:
            for row in conn.execute(
                "SELECT id,question,result FROM turns WHERE session_id=? ORDER BY id DESC",
                (sid,),
            ):
                turn = _decode_turn(row)
                if turn.get("status") == "invalid":
                    continue
                recent.append(turn)
                if len(recent) == HISTORY_TURNS:
                    break
        history = []
        for turn in reversed(recent):
            question = str(turn.get("question") or "")[:2000]
            answer = str(turn.get("answer") or "")[:4000]
            if not question and not answer:
                continue
            history.extend(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            )
        return history

    def append(self, sid, question, result) -> str:
        data = {k: v for k, v in result.items() if k not in ("question", "turn_id")}
        with self._session(sid) as conn:
            conn.execute(
                """UPDATE sessions SET updated=CURRENT_TIMESTAMP,
                   title=CASE WHEN EXISTS (SELECT 1 FROM turns WHERE session_id=?)
                              THEN title ELSE ? END
                   WHERE id=?""",
                (sid, question[:60], sid),
            )
            insert = conn.execute(
                "INSERT INTO turns(session_id,question,result) VALUES (?,?,?)",
                (sid, question, json.dumps(data, ensure_ascii=False)),
            )
            return str(insert.lastrowid)

    def clear(self, sid):
        with self._session(sid) as conn:
            conn.execute("DELETE FROM turns WHERE session_id=?", (sid,))
            conn.execute(
                "UPDATE sessions SET title=?,updated=CURRENT_TIMESTAMP WHERE id=?",
                ("新会话", sid),
            )

    def delete(self, sid):
        with self.connect() as conn:
            if conn.execute("DELETE FROM sessions WHERE id=?", (sid,)).rowcount == 0:
                raise NotFoundError("会话不存在")
