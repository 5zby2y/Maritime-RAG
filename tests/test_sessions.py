from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from unittest.mock import AsyncMock, Mock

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


def finished_job(worker, jid):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = worker.snapshot(jid)
        if job["status"] not in ("running", "cancelling"):
            return job
        time.sleep(0.01)
    pytest.fail("Job did not finish")


@pytest.mark.parametrize("saved", [True, False])
def test_cancel_respects_already_persisted_answer(saved):
    started = threading.Event()

    async def answer(*_args, **_kwargs):
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            if saved:
                return {"turn_id": "1", "answer": "ok"}
            raise

    worker = ChatWorker(Mock(answer=answer))
    jid = worker.start("s", "q", request_id="req")
    assert started.wait(timeout=5)
    assert worker.find_job_by_request("s", "req")["id"] == jid
    worker.cancel(jid)
    job = finished_job(worker, jid)
    assert job["status"] == ("complete" if saved else "cancelled")
    assert job["result"] == ({"turn_id": "1", "answer": "ok"} if saved else None)
    assert not worker.active_jobs("s")


@pytest.mark.parametrize("failure", [asyncio.CancelledError(), ValueError("oops")])
def test_interrupted_provider_is_not_a_user_cancellation(failure):
    worker = ChatWorker(Mock(answer=AsyncMock(side_effect=failure)))
    job = finished_job(worker, worker.start("s", "q"))
    assert job["status"] == "failed"
    assert job["error"]
    assert not worker.active_jobs("s")


def test_job_manager_caps_finished_jobs_to_15():
    class DummyAnswers:
        async def answer(self, sid, question, *, options=None, on_event=None):
            return {"answer": "ok"}

    worker = ChatWorker(DummyAnswers())
    for i in range(25):
        assert finished_job(worker, worker.start(f"s_{i}", "q"))["status"] == "complete"
    jid = worker.start("s_new", "新问题")
    assert finished_job(worker, jid)["status"] == "complete"
    assert len(worker.jobs) <= 16


def test_failed_thread_start_leaves_session_available(monkeypatch):
    worker = ChatWorker(Mock(answer=AsyncMock(return_value={"answer": "ok"})))
    with monkeypatch.context() as patch:
        patch.setattr(
            threading.Thread, "start", Mock(side_effect=RuntimeError("cannot start"))
        )
        with pytest.raises(RuntimeError, match="cannot start"):
            worker.start("s", "q", request_id="request")
    assert not worker.active_jobs("s")
    assert worker.find_job_by_request("s", "request") is None
    jid = worker.start("s", "q", request_id="request")
    assert finished_job(worker, jid)["status"] == "complete"
