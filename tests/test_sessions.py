from __future__ import annotations

import json
import sqlite3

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
