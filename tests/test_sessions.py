from __future__ import annotations

import json
import sqlite3
from unittest.mock import Mock

import pytest

from backend.app.core.exceptions import NotFoundError
from backend.app.infra import conversation_repo
from backend.app.infra.conversation_repo import ConversationRepository
from backend.app.services.job_manager import ChatWorker


def test_conversation_repo_exists_and_corrupt_turn_resilience(tmp_path):
    repo = ConversationRepository(tmp_path / "sessions.sqlite3")
    sid = repo.create("测试会话")
    assert repo.exists(sid) is True
    assert repo.exists("nonexistent") is False

    # Inject legacy/dirty rows directly into sqlite:
    # 1) result JSON containing its own "question" key
    # 2) corrupted non-JSON result
    # 3) result missing "answer"
    conn = sqlite3.connect(repo.path)
    try:
        with conn:
            conn.execute(
                "INSERT INTO turns(session_id, question, result) VALUES (?,?,?)",
                (
                    sid,
                    "真实问题1",
                    json.dumps(
                        {"question": "重复键", "answer": "回答1", "status": "answered"}
                    ),
                ),
            )
            conn.execute(
                "INSERT INTO turns(session_id, question, result) VALUES (?,?,?)",
                (sid, "脏数据问题", "{not valid json"),
            )
            conn.execute(
                "INSERT INTO turns(session_id, question, result) VALUES (?,?,?)",
                (sid, "无答案问题", json.dumps({"status": "answered"})),
            )
    finally:
        conn.close()

    turns = repo.turns(sid)
    assert len(turns) == 3
    assert turns[0]["question"] == "真实问题1"
    assert turns[1]["question"] == "脏数据问题"

    hist = repo.history(sid)
    assert hist[0] == {"role": "user", "content": "真实问题1"}
    assert hist[1] == {"role": "assistant", "content": "回答1"}


def test_history_stops_after_six_usable_turns(tmp_path, monkeypatch):
    repo = ConversationRepository(tmp_path / "sessions.db")
    sid, other = repo.create(), repo.create()
    for idx in range(12):
        repo.append(sid, f"q{idx}", {"answer": f"a{idx}"})
        repo.append(other, "other", {"answer": "other"})
        if idx % 2:
            repo.append(sid, "invalid", {"status": "invalid"})
    decoded = Mock(wraps=conversation_repo._decode_turn)
    monkeypatch.setattr(conversation_repo, "_decode_turn", decoded)
    assert repo.history(sid) == [
        message
        for idx in range(6, 12)
        for message in (
            {"role": "user", "content": f"q{idx}"},
            {"role": "assistant", "content": f"a{idx}"},
        )
    ]
    assert decoded.call_count == 9
    assert len(repo.turns(sid)) == 18


def test_clear_and_append_reset_title_and_keep_turn_metadata_authoritative(tmp_path):
    repo = ConversationRepository(tmp_path / "sessions.db")
    sid = repo.create()
    first = repo.append(sid, "initial", {"turn_id": "stale", "question": "stale"})
    repo.append(sid, "later", {})
    assert repo.list()[0]["title"] == "initial"
    assert repo.turns(sid)[0] == {"turn_id": first, "question": "initial"}
    repo.clear(sid)
    assert not repo.turns(sid)
    repo.append(sid, "new", {})
    assert repo.list()[0]["title"] == "new"
    repo.delete(sid)
    for method in (repo.turns, repo.history, repo.clear, repo.delete):
        with pytest.raises(NotFoundError):
            method(sid)
    with pytest.raises(NotFoundError):
        repo.append(sid, "missing", {})


def test_job_manager_caps_finished_jobs_to_15():
    class DummyAnswers:
        async def answer(self, sid, question, *, options=None, on_event=None):
            return {"answer": "ok"}

    worker = ChatWorker(DummyAnswers())
    for i in range(25):
        worker.jobs[f"done_{i}"] = {
            "session": f"s_{i}",
            "question": "q",
            "options": {},
            "request_id": None,
            "status": "complete",
            "events": [],
            "result": {"answer": "ok"},
            "error": None,
            "loop": None,
            "task": None,
            "cancel_requested": False,
        }
    jid = worker.start("s_new", "新问题")
    # Wait briefly for daemon thread to finish
    import time

    for _ in range(50):
        if worker.snapshot(jid)["status"] == "complete":
            break
        time.sleep(0.02)
    # 15 retained prior finished jobs + 1 newly added job = 16
    assert len(worker.jobs) <= 16
