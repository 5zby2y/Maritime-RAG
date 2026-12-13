"""Run the HTTP, worker, agent harness and SQLite layers with an offline answer."""

import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.agent.loop import AgentLoop
from backend.app.agent.runtime import AgentHarness
from backend.app.api.chat_router import router
from backend.app.api.exception_handlers import install_exception_handlers
from backend.app.core.options import AnswerOptions
from backend.app.infra.conversation_repo import ConversationRepository
from backend.app.services.chat_service import ChatService


@pytest.fixture
def client(tmp_path, monkeypatch):
    @asynccontextmanager
    async def tools(_config):
        yield SimpleNamespace(errors={})

    repo = ConversationRepository(tmp_path / "test.sqlite3")
    runtime = AgentHarness(
        repo, models=Mock(), tools_factory=tools, client_factory=Mock()
    )
    monkeypatch.setattr(
        AgentLoop,
        "answer",
        AsyncMock(side_effect=lambda q: {"answer": q, "question": q}),
    )
    app = FastAPI()
    install_exception_handlers(app)
    app.include_router(router)
    app.state.chat = ChatService(repository=repo, answers=runtime)
    with TestClient(app) as http:
        yield http
    app.state.chat.shutdown()


def wait_for_job(client, jid):
    for _ in range(200):
        job = client.get(f"/api/jobs/{jid}").json()
        if job["status"] != "running":
            assert job["status"] == "complete", job
            return job
        time.sleep(0.01)
    pytest.fail("Offline job did not complete")


def test_idempotent_retry_and_identical_new_turns(client):
    sid = client.post("/api/sessions").json()["id"]
    payload = {
        "session": sid,
        "question": "测试",
        "request_id": "r1",
        "options": {"skills": [" skill ", "skill", " "], "web_search": False},
    }
    jid = client.post("/api/ask", json=payload).json()["job"]
    first = wait_for_job(client, jid)
    payload["options"]["skills"] = ["skill"]
    assert client.post("/api/ask", json=payload).json()["job"] == jid
    different = dict(payload, question="changed")
    assert client.post("/api/ask", json=different).status_code == 409
    payload["request_id"] = "r2"
    second = wait_for_job(client, client.post("/api/ask", json=payload).json()["job"])
    ids = [job["result"]["turn_id"] for job in (first, second)]
    assert ids[0] != ids[1]
    assert [row["turn_id"] for row in client.get(f"/api/sessions/{sid}").json()] == ids
    options = client.app.state.chat.answers.models.select.call_args.args[0]
    assert options == AnswerOptions(skills=["skill"], web_search=False)
    assert client.post("/api/clear", json={"session": sid}).status_code == 200
    assert client.get(f"/api/sessions/{sid}").json() == []


@pytest.mark.parametrize(
    ("options", "status"),
    [
        ({"model": "unknown"}, 400),
        ({"thinking": "false"}, 422),
        ({"skills": ["a", "b", "c", "d"]}, 422),
        ({"unsupported": True}, 422),
    ],
)
def test_invalid_options_rejected_before_job_creation(client, options, status):
    sid = client.post("/api/sessions").json()["id"]
    result = client.post(
        "/api/ask", json={"session": sid, "question": "Q", "options": options}
    )
    assert result.status_code == status
    assert not client.app.state.chat.jobs.jobs
