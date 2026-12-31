"""SQLite 持久化仓储：存储 S-100 候选航线方案（route_plans）与 Safety Shield 审批决策单（safety_decisions）。"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..config.settings import DATA_DIR

DEFAULT_VTS_STATE_DB = DATA_DIR / "chat" / "vts_state.sqlite3"


def _parse_json(raw: Any) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


@contextmanager
def _sqlite_session(path: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    """打开 SQLite 连接；写事务采用 BEGIN IMMEDIATE 避免 WAL 并发升级锁冲突。"""
    conn = sqlite3.connect(
        path,
        timeout=20,
        isolation_level=None if write else "",
    )
    conn.row_factory = sqlite3.Row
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


def _extract_batch_token(plan_id: str) -> str:
    parts = plan_id.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else plan_id


class PlanStore:
    """持久化存储生成的候选方案与 Safety Shield 决策单，避免后端重启丢失 plan_id 与审批记录。"""

    def __init__(self, path: str | Path = DEFAULT_VTS_STATE_DB) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _sqlite_session(self.path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS route_plans (
                    plan_id TEXT PRIMARY KEY,
                    batch_token TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_route_plans_created
                    ON route_plans(created_at DESC);

                CREATE TABLE IF NOT EXISTS safety_decisions (
                    decision_id TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL,
                    session_id TEXT,
                    status TEXT NOT NULL,
                    shield_passed INTEGER NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_safety_decisions_created
                    ON safety_decisions(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_safety_decisions_session
                    ON safety_decisions(session_id, created_at DESC);
                """
            )

    def save_plan(self, plan_dict: dict[str, Any]) -> None:
        plan_id = str(plan_dict.get("plan_id") or "").strip()
        if not plan_id:
            return
        strategy = str(plan_dict.get("strategy") or "")
        created_at = float(plan_dict.get("created_at") or time.time())
        batch_token = _extract_batch_token(plan_id)
        payload = json.dumps(plan_dict, ensure_ascii=False, default=str)
        with _sqlite_session(self.path, write=True) as conn:
            conn.execute(
                """INSERT INTO route_plans(plan_id, batch_token, strategy, created_at, payload)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(plan_id) DO UPDATE SET
                       batch_token=excluded.batch_token,
                       strategy=excluded.strategy,
                       created_at=excluded.created_at,
                       payload=excluded.payload""",
                (plan_id, batch_token, strategy, created_at, payload),
            )

    def get_plan(self, plan_id: str) -> dict[str, Any] | None:
        with _sqlite_session(self.path) as conn:
            row = conn.execute(
                "SELECT payload FROM route_plans WHERE plan_id = ?",
                (plan_id.strip(),),
            ).fetchone()
        if not row:
            return None
        parsed = _parse_json(row["payload"])
        return parsed or None

    def list_recent_plans(self, limit: int = 12) -> list[dict[str, Any]]:
        safe_limit = max(1, min(100, int(limit)))
        with _sqlite_session(self.path) as conn:
            rows = conn.execute(
                "SELECT payload FROM route_plans ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            parsed = _parse_json(row["payload"])
            if parsed:
                out.append(parsed)
        return out

    def save_decision(self, decision_dict: dict[str, Any], *, session_id: str | None = None) -> None:
        decision_id = str(decision_dict.get("decision_id") or "").strip()
        if not decision_id:
            return
        plan_id = str(decision_dict.get("selected_plan_id") or decision_dict.get("plan_id") or "")
        status = str(decision_dict.get("status") or "")
        shield_passed = 1 if decision_dict.get("shield_passed") else 0
        record = dict(decision_dict)
        if session_id is not None:
            record["session_id"] = session_id
        payload = json.dumps(record, ensure_ascii=False, default=str)
        with _sqlite_session(self.path, write=True) as conn:
            conn.execute(
                """INSERT INTO safety_decisions(decision_id, plan_id, session_id, status, shield_passed, payload)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(decision_id) DO UPDATE SET
                       plan_id=excluded.plan_id,
                       session_id=excluded.session_id,
                       status=excluded.status,
                       shield_passed=excluded.shield_passed,
                       payload=excluded.payload""",
                (decision_id, plan_id, session_id, status, shield_passed, payload),
            )

    def get_decision(self, decision_id: str) -> dict[str, Any] | None:
        with _sqlite_session(self.path) as conn:
            row = conn.execute(
                "SELECT created_at, session_id, payload FROM safety_decisions WHERE decision_id = ?",
                (decision_id.strip(),),
            ).fetchone()
        if not row:
            return None
        parsed = _parse_json(row["payload"])
        if not parsed:
            return None
        parsed.setdefault("created_at", row["created_at"])
        if row["session_id"] is not None:
            parsed.setdefault("session_id", row["session_id"])
        return parsed

    def _decision_where(
        self,
        *,
        session_id: str | None = None,
        status_filter: str | None = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id.strip())
        if status_filter == "passed":
            clauses.append("shield_passed = 1 AND status != 'REJECTED'")
        elif status_filter == "pending":
            clauses.append("status = 'PENDING_HUMAN_APPROVAL'")
        elif status_filter == "approved":
            clauses.append("status IN ('APPROVED', 'READY_FOR_DISPATCH')")
        elif status_filter == "blocked":
            clauses.append("(shield_passed = 0 OR status = 'REJECTED')")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    def count_decisions(
        self,
        *,
        session_id: str | None = None,
        status_filter: str | None = None,
    ) -> int:
        where_sql, params = self._decision_where(session_id=session_id, status_filter=status_filter)
        with _sqlite_session(self.path) as conn:
            row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM safety_decisions {where_sql}",
                tuple(params),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def list_decisions(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        session_id: str | None = None,
        status_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(100, int(limit)))
        safe_offset = max(0, int(offset))
        where_sql, params = self._decision_where(session_id=session_id, status_filter=status_filter)
        with _sqlite_session(self.path) as conn:
            rows = conn.execute(
                f"""SELECT created_at, session_id, payload FROM safety_decisions
                    {where_sql}
                    ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?""",
                (*params, safe_limit, safe_offset),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            parsed = _parse_json(row["payload"])
            if parsed:
                parsed.setdefault("created_at", row["created_at"])
                if row["session_id"] is not None:
                    parsed.setdefault("session_id", row["session_id"])
                out.append(parsed)
        return out

    def delete_decision(self, decision_id: str) -> bool:
        with _sqlite_session(self.path, write=True) as conn:
            cur = conn.execute(
                "DELETE FROM safety_decisions WHERE decision_id = ?",
                (decision_id.strip(),),
            )
            return cur.rowcount > 0

    def clear_decisions(
        self,
        *,
        session_id: str | None = None,
        status_filter: str | None = None,
    ) -> int:
        where_sql, params = self._decision_where(session_id=session_id, status_filter=status_filter)
        with _sqlite_session(self.path, write=True) as conn:
            cur = conn.execute(f"DELETE FROM safety_decisions {where_sql}", tuple(params))
            return int(cur.rowcount)

    def review_decision(
        self,
        decision_id: str,
        *,
        action: str,
        reviewer: str = "VTS值班员",
        comment: str = "",
    ) -> dict[str, Any] | None:
        """人工复核批准或驳回审批决策单并持久化更新。"""
        with _sqlite_session(self.path, write=True) as conn:
            row = conn.execute(
                "SELECT created_at, session_id, shield_passed, payload FROM safety_decisions WHERE decision_id = ?",
                (decision_id.strip(),),
            ).fetchone()
            if not row:
                return None
            record = _parse_json(row["payload"])
            if not record:
                return None
            if action == "approve" and not record.get("shield_passed"):
                raise ValueError("安全护栏未通过的决策单禁止直接人工批准，请修改约束后重新规划")
            new_status = "APPROVED" if action == "approve" else "REJECTED"
            record["status"] = new_status
            record["approval_status"] = new_status
            record["requires_human_approval"] = action != "approve"
            record["human_review"] = {
                "action": action,
                "reviewer": reviewer.strip() or "VTS值班员",
                "comment": comment.strip(),
                "reviewed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            record.setdefault("created_at", row["created_at"])
            if row["session_id"] is not None:
                record.setdefault("session_id", row["session_id"])
            payload = json.dumps(record, ensure_ascii=False, default=str)
            conn.execute(
                "UPDATE safety_decisions SET status = ?, payload = ? WHERE decision_id = ?",
                (new_status, payload, decision_id.strip()),
            )
            return record
