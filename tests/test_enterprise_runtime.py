"""Enterprise runtime tests: SQLite/PostgreSQL checkpointers, SSE streaming, HITL interrupt(), and job sandbox."""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from backend.app.domain.tools.policy import ToolPolicy, ToolPolicyGuard
from backend.app.domain.tools.registry import ToolRegistry, ToolSpec
from backend.app.domain.tools.shell_tool import (
    ShellExecutor,
    build_docker_sandbox_command,
    create_job_workspace,
)
from backend.app.graphs.supervisor.graph import (
    build_maritime_graph,
    resume_maritime_graph,
    run_maritime_graph,
)
from backend.app.graphs.supervisor.runtime import AgentHarness
from backend.app.infra.checkpointer import (
    PostgresCheckpointSaver,
    SqliteCheckpointSaver,
    create_checkpointer,
)
from backend.app.infra.conversation_repo import ConversationRepository
from backend.app.main import create_app
from backend.app.services.chat_service import ChatService

# ── Helpers ──────────────────────────────────────────────────────────────────


@pytest.fixture
def tmp_path():
    """Workspace-local temporary directory avoiding restricted Windows system temp ACLs."""
    cache_root = Path(".pytest_cache")
    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="maritime_runtime_", dir=cache_root) as raw:
        yield Path(raw)


def _parse_sse_frames(raw_text: str) -> list[dict[str, Any]]:
    """Parse standard SSE text into structured frame dicts."""
    frames: list[dict[str, Any]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        frame: dict[str, Any] = {}
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("id:"):
                frame["id"] = int(line.split(":", 1)[1].strip())
            elif line.startswith("event:"):
                frame["event"] = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            frame["data"] = json.loads("\n".join(data_lines))
        frames.append(frame)
    return frames


class _ShellArgs(BaseModel):
    command: str


class _ScriptedClient:
    """Deterministic async fake LLM client for HITL & API tests."""

    def __init__(self, *, tool_turns: list[dict] | None = None, json_replies: list[dict] | None = None):
        self.config = SimpleNamespace(model="deepseek-v4-pro", thinking=False)
        self._tool_turns = list(tool_turns or [])
        self._json_replies = list(json_replies or [])

    async def ainvoke_with_tools(self, messages, tools, *, thinking: bool = False):
        del messages, tools, thinking
        if not self._tool_turns:
            return {"content": "已完成处理。", "tool_calls": [], "raw_tool_calls": [], "usage": {}}
        return self._tool_turns.pop(0)

    async def ainvoke_json(self, system: str, inputs: dict, *, thinking=None):
        del system, inputs, thinking
        if not self._json_replies:
            return {"data": {"answer": "你好，这是海事助手回复。"}}
        return self._json_replies.pop(0)

    async def ainvoke_planning_json(self, system: str, inputs: dict):
        return await self.ainvoke_json(system, inputs, thinking=False)


class _DummyMCP:
    def __init__(self, _config=None):
        self.errors: dict[str, str] = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, _exc_type, _exc_val, _exc_tb):
        return None

    async def ensure_tools(self, *_args, **_kwargs):
        return None

    def catalog(self):
        return []


class _DummyModels:
    def prepare(self):
        return True

    def select(self, _options):
        return SimpleNamespace(model="deepseek-v4-pro", thinking=False)


# ── Test 1: SqliteCheckpointSaver Cross-Restart Persistence ──────────────────


def test_sqlite_checkpoint_saver_cross_restart_persistence_and_interrupt_resume(
    tmp_path: Path, monkeypatch
):
    db_file = tmp_path / "state" / "checkpoints.sqlite3"

    # Factory checks: default auto -> memory; explicit env -> sqlite
    monkeypatch.delenv("MARITIME_CHECKPOINTER", raising=False)
    assert isinstance(create_checkpointer(), MemorySaver)
    assert isinstance(create_checkpointer("auto"), MemorySaver)

    monkeypatch.setenv("MARITIME_CHECKPOINTER", "sqlite")
    monkeypatch.setenv("MARITIME_CHECKPOINT_SQLITE_PATH", str(db_file))
    saver1 = create_checkpointer("auto")
    assert isinstance(saver1, SqliteCheckpointSaver)
    assert db_file.is_file()

    class ApprovalState(TypedDict, total=False):
        step: str
        decision: dict[str, Any]
        result: str

    def build_mini_graph(checkpointer):
        def before_node(state: ApprovalState) -> ApprovalState:
            return {"step": f"prepared:{state.get('step', '')}"}

        def approval_node(state: ApprovalState) -> ApprovalState:
            decision = interrupt({"type": "tool_approval", "action": state["step"]})
            return {
                "decision": decision,
                "result": "executed" if decision.get("approved") else "skipped",
            }

        g = StateGraph(ApprovalState)
        g.add_node("before", before_node)
        g.add_node("approval", approval_node)
        g.add_edge(START, "before")
        g.add_edge("before", "approval")
        g.add_edge("approval", END)
        return g.compile(checkpointer=checkpointer)

    cfg = {"configurable": {"thread_id": "restart-thread-1"}}
    graph1 = build_mini_graph(saver1)
    first_out = graph1.invoke({"step": "job42"}, config=cfg)
    assert "__interrupt__" in first_out
    st1 = graph1.get_state(cfg)
    assert st1.next == ("approval",)
    assert st1.values["step"] == "prepared:job42"
    assert len(list(saver1.list(cfg))) >= 2

    # Simulate process restart: close instance 1 completely
    saver1.close()

    # Instance 2 points to the exact same SQLite file
    saver2 = SqliteCheckpointSaver(db_file)
    try:
        graph2 = build_mini_graph(saver2)
        st2 = graph2.get_state(cfg)
        assert st2.next == ("approval",)
        assert st2.values["step"] == "prepared:job42"
        assert st2.tasks and st2.tasks[0].interrupts[0].value["action"] == "prepared:job42"

        # Resume asynchronously via ainvoke + Command(resume=...) across restart
        resumed = asyncio.run(
            graph2.ainvoke(Command(resume={"approved": True, "reason": "ok"}), config=cfg)
        )
        assert resumed["result"] == "executed"
        assert resumed["decision"] == {"approved": True, "reason": "ok"}

        final_state = graph2.get_state(cfg)
        assert final_state.next == ()
        assert final_state.values["result"] == "executed"

        # Async aget_tuple / alist / adelete_thread roundtrip
        async def _verify_async_ops():
            tup = await saver2.aget_tuple(cfg)
            assert tup is not None
            listed = [item async for item in saver2.alist(cfg, limit=2)]
            assert len(listed) == 2
            await saver2.adelete_thread("restart-thread-1")
            assert await saver2.aget_tuple(cfg) is None

        asyncio.run(_verify_async_ops())
    finally:
        saver2.close()


# ── Test 2: PostgresCheckpointSaver Contract with In-Memory Mock psycopg ─────


class _FakePsycopgStore:
    """Minimal in-memory SQL store simulating psycopg3 for PostgresCheckpointSaver tests."""

    def __init__(self):
        self.executed_sql: list[str] = []
        self.checkpoints: dict[tuple[str, str, str], tuple[Any, ...]] = {}
        self.writes: dict[tuple[str, str, str, str, int], tuple[Any, ...]] = {}


class _FakePsycopgCursor:
    def __init__(self, store: _FakePsycopgStore):
        self.store = store
        self._rows: list[tuple[Any, ...]] = []

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        return None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        normalized = " ".join(sql.split())
        self.store.executed_sql.append(normalized)
        self._rows = []

        if normalized.startswith(("CREATE SCHEMA", "CREATE TABLE", "CREATE INDEX")):
            return

        if normalized.startswith("INSERT INTO") and "lg_checkpoints" in normalized:
            (
                thread_id,
                checkpoint_ns,
                checkpoint_id,
                parent_id,
                ctype,
                cbytes,
                mtype,
                mbytes,
            ) = params
            self.store.checkpoints[(thread_id, checkpoint_ns, checkpoint_id)] = (
                thread_id,
                checkpoint_ns,
                checkpoint_id,
                parent_id,
                ctype,
                bytes(cbytes),
                mtype,
                bytes(mbytes),
            )
            return

        if normalized.startswith("INSERT INTO") and "lg_checkpoint_writes" in normalized:
            (
                thread_id,
                checkpoint_ns,
                checkpoint_id,
                task_id,
                idx,
                channel,
                wtype,
                wbytes,
                task_path,
            ) = params
            key = (thread_id, checkpoint_ns, checkpoint_id, task_id, int(idx))
            if "DO NOTHING" in normalized and key in self.store.writes:
                return
            self.store.writes[key] = (
                thread_id,
                checkpoint_ns,
                checkpoint_id,
                task_id,
                int(idx),
                channel,
                wtype,
                bytes(wbytes),
                task_path,
            )
            return

        if normalized.startswith("SELECT task_id, channel, type, value FROM"):
            thread_id, checkpoint_ns, checkpoint_id = params
            matched = [
                (r[3], r[5], r[6], r[7])
                for r in sorted(
                    self.store.writes.values(), key=lambda x: (x[3], x[4])
                )
                if r[0] == thread_id and r[1] == checkpoint_ns and r[2] == checkpoint_id
            ]
            self._rows = matched
            return

        if normalized.startswith("SELECT thread_id, checkpoint_ns, checkpoint_id"):
            rows = list(self.store.checkpoints.values())
            param_idx = 0
            if "thread_id = %s" in normalized:
                val = params[param_idx]
                param_idx += 1
                rows = [r for r in rows if r[0] == val]
            if "checkpoint_ns = %s" in normalized:
                val = params[param_idx]
                param_idx += 1
                rows = [r for r in rows if r[1] == val]
            if re.search(r"\bcheckpoint_id = %s", normalized):
                val = params[param_idx]
                param_idx += 1
                rows = [r for r in rows if r[2] == val]
            if "checkpoint_id < %s" in normalized:
                val = params[param_idx]
                param_idx += 1
                rows = [r for r in rows if r[2] < val]
            rows.sort(key=lambda r: r[2], reverse=True)
            if "LIMIT 1" in normalized:
                rows = rows[:1]
            self._rows = rows
            return

        if normalized.startswith("DELETE FROM") and "lg_checkpoint_writes" in normalized:
            (thread_id,) = params
            for k in [k for k in self.store.writes if k[0] == thread_id]:
                del self.store.writes[k]
            return

        if normalized.startswith("DELETE FROM") and "lg_checkpoints" in normalized:
            (thread_id,) = params
            for k in [k for k in self.store.checkpoints if k[0] == thread_id]:
                del self.store.checkpoints[k]
            return

        raise AssertionError(f"Unexpected SQL in mock psycopg store: {normalized}")

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class _FakePsycopgConnection:
    def __init__(self, store: _FakePsycopgStore):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        return None

    def cursor(self):
        return _FakePsycopgCursor(self.store)


def test_postgres_checkpoint_saver_contract_with_mock_psycopg():
    store = _FakePsycopgStore()
    saver = create_checkpointer(
        "postgres",
        connect_fn=lambda: _FakePsycopgConnection(store),
    )
    assert isinstance(saver, PostgresCheckpointSaver)

    # Verify DDL emitted by setup()
    joined_ddl = "\n".join(store.executed_sql)
    assert "CREATE SCHEMA IF NOT EXISTS maritime_rag_v2_lite" in joined_ddl
    assert "CREATE TABLE IF NOT EXISTS maritime_rag_v2_lite.lg_checkpoints" in joined_ddl
    assert "CREATE TABLE IF NOT EXISTS maritime_rag_v2_lite.lg_checkpoint_writes" in joined_ddl

    ckpt1: Checkpoint = {
        "v": 1,
        "id": "0001-ckpt",
        "ts": "2026-01-01T00:00:00Z",
        "channel_values": {"msg": "hello"},
        "channel_versions": {"msg": "000001"},
        "versions_seen": {},
        "updated_channels": ["msg"],
    }
    meta1: CheckpointMetadata = {"source": "loop", "step": 1, "writes": {}}
    cfg1 = saver.put(
        {"configurable": {"thread_id": "pg-t1", "checkpoint_ns": ""}},
        ckpt1,
        meta1,
        {},
    )
    assert cfg1["configurable"]["checkpoint_id"] == "0001-ckpt"

    # put_writes: normal write is idempotent (DO NOTHING), special write (__interrupt__) updates
    saver.put_writes(cfg1, [("msg", "first")], task_id="task-1")
    saver.put_writes(cfg1, [("msg", "ignored_dup")], task_id="task-1")
    saver.put_writes(cfg1, [("__interrupt__", {"tool": "native__shell"})], task_id="task-1")

    loaded = saver.get_tuple({"configurable": {"thread_id": "pg-t1"}})
    assert loaded is not None
    assert loaded.checkpoint["id"] == "0001-ckpt"
    assert loaded.checkpoint["channel_values"]["msg"] == "hello"
    writes_by_ch = {ch: val for _tid, ch, val in loaded.pending_writes}
    assert writes_by_ch["msg"] == "first"
    assert writes_by_ch["__interrupt__"] == {"tool": "native__shell"}

    # Second checkpoint with parent chain + list(before=..., filter=...)
    ckpt2: Checkpoint = {**ckpt1, "id": "0002-ckpt", "channel_values": {"msg": "world"}}
    meta2: CheckpointMetadata = {"source": "loop", "step": 2, "writes": {}}
    cfg2 = saver.put(cfg1, ckpt2, meta2, {})
    assert cfg2["configurable"]["checkpoint_id"] == "0002-ckpt"

    latest = saver.get_tuple({"configurable": {"thread_id": "pg-t1"}})
    assert latest is not None
    assert latest.checkpoint["id"] == "0002-ckpt"
    assert latest.parent_config is not None
    assert latest.parent_config["configurable"]["checkpoint_id"] == "0001-ckpt"

    listed_all = list(saver.list({"configurable": {"thread_id": "pg-t1"}}))
    assert [item.checkpoint["id"] for item in listed_all] == ["0002-ckpt", "0001-ckpt"]
    listed_before = list(
        saver.list({"configurable": {"thread_id": "pg-t1"}}, before=cfg2, limit=1)
    )
    assert [item.checkpoint["id"] for item in listed_before] == ["0001-ckpt"]
    listed_filtered = list(
        saver.list({"configurable": {"thread_id": "pg-t1"}}, filter={"step": 2})
    )
    assert [item.checkpoint["id"] for item in listed_filtered] == ["0002-ckpt"]

    # Async methods + delete_thread
    async def _verify_pg_async():
        assert (await saver.aget_tuple({"configurable": {"thread_id": "pg-t1"}})) is not None
        items = [x async for x in saver.alist({"configurable": {"thread_id": "pg-t1"}})]
        assert len(items) == 2
        await saver.adelete_thread("pg-t1")
        assert (await saver.aget_tuple({"configurable": {"thread_id": "pg-t1"}})) is None

    asyncio.run(_verify_pg_async())


# ── Test 3: HITL interrupt() Approval Allow & Reject Branches ────────────────


def test_hitl_interrupt_approval_allow_and_reject_branches(tmp_path: Path, monkeypatch):
    # Policy environment flags
    monkeypatch.setenv("MARITIME_REQUIRE_SHELL_APPROVAL", "true")
    monkeypatch.setenv("MARITIME_ENABLE_SHELL", "true")
    env_policy = ToolPolicy.from_env()
    assert env_policy.require_approval_for_high_risk is True
    assert env_policy.requires_approval("native__shell") is True
    assert env_policy.requires_approval("native__knowledge_search") is False

    monkeypatch.delenv("MARITIME_REQUIRE_SHELL_APPROVAL", raising=False)
    monkeypatch.setenv("MARITIME_ENV", "production")
    prod_policy = ToolPolicy.from_env()
    assert prod_policy.require_approval_for_high_risk is True

    # Build real Maritime LangGraph with HITL policy + SQLite persistence
    guard = ToolPolicyGuard(
        ToolPolicy(allow_shell=True, require_approval_for_high_risk=True)
    )
    executed_commands: list[str] = []

    def _make_shell_registry() -> ToolRegistry:
        registry = ToolRegistry(policy_guard=guard)

        async def _fake_shell(args: _ShellArgs):
            executed_commands.append(args.command)
            return {
                "exit_code": 0,
                "stdout": f"output:{args.command}",
                "stderr": "",
                "artifacts": [],
            }

        registry.register(
            ToolSpec(
                name="native__shell",
                description="Run shell command",
                arguments=_ShellArgs,
                handler=_fake_shell,
                source="native",
                risk_level="high",
                read_only=False,
            )
        )
        return registry

    saver = SqliteCheckpointSaver(tmp_path / "hitl.sqlite3")
    try:
        # Branch 1: Approved -> pauses before shell, executes after resume
        client_allow = _ScriptedClient(
            tool_turns=[
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_sh_1",
                            "name": "native__shell",
                            "arguments": {"command": "echo approved_run"},
                        }
                    ],
                    "raw_tool_calls": [
                        {
                            "id": "call_sh_1",
                            "type": "function",
                            "function": {
                                "name": "native__shell",
                                "arguments": '{"command":"echo approved_run"}',
                            },
                        }
                    ],
                    "usage": {},
                },
                {
                    "content": "命令已审批并成功执行。",
                    "tool_calls": [],
                    "raw_tool_calls": [],
                    "usage": {},
                },
            ]
        )
        events_allow: list[dict[str, Any]] = []
        graph_allow = build_maritime_graph(
            _make_shell_registry(),
            client_allow,
            web_search=False,
            list_documents=list,
            checkpointer=saver,
            policy_guard=guard,
            on_event=events_allow.append,
        )
        paused = asyncio.run(
            run_maritime_graph(
                graph_allow,
                "执行统计脚本",
                thread_id="hitl-allow-1",
                on_event=events_allow.append,
            )
        )
        assert paused["status"] == "awaiting_approval"
        assert paused["approval_request"]["type"] == "tool_approval"
        assert paused["approval_request"]["tool_name"] == "native__shell"
        assert paused["approval_request"]["risk_level"] == "high"
        assert executed_commands == []  # Shell has NOT run yet!

        resumed_ok = asyncio.run(
            resume_maritime_graph(
                graph_allow,
                thread_id="hitl-allow-1",
                approved=True,
                reason="操作员已确认安全",
                on_event=events_allow.append,
            )
        )
        assert executed_commands == ["echo approved_run"]
        assert resumed_ok["status"] == "answered"
        assert resumed_ok["answer"] == "命令已审批并成功执行。"
        assert any(e.get("stage") == "tool_approved" for e in events_allow)
        assert any(e.get("type") == "node_update" for e in events_allow)

        # Branch 2: Rejected -> pauses before shell, NEVER runs command, finishes gracefully
        executed_commands.clear()
        client_deny = _ScriptedClient(
            tool_turns=[
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_sh_2",
                            "name": "native__shell",
                            "arguments": {"command": "rm -rf /tmp/demo"},
                        }
                    ],
                    "raw_tool_calls": [
                        {
                            "id": "call_sh_2",
                            "type": "function",
                            "function": {
                                "name": "native__shell",
                                "arguments": '{"command":"rm -rf /tmp/demo"}',
                            },
                        }
                    ],
                    "usage": {},
                },
                {
                    "content": "已按要求取消执行高风险命令。",
                    "tool_calls": [],
                    "raw_tool_calls": [],
                    "usage": {},
                },
            ]
        )
        events_deny: list[dict[str, Any]] = []
        graph_deny = build_maritime_graph(
            _make_shell_registry(),
            client_deny,
            web_search=False,
            list_documents=list,
            checkpointer=saver,
            policy_guard=guard,
            on_event=events_deny.append,
        )
        paused_deny = asyncio.run(
            run_maritime_graph(
                graph_deny,
                "清理临时文件",
                thread_id="hitl-deny-1",
                on_event=events_deny.append,
            )
        )
        assert paused_deny["status"] == "awaiting_approval"
        assert executed_commands == []

        resumed_deny = asyncio.run(
            resume_maritime_graph(
                graph_deny,
                thread_id="hitl-deny-1",
                approved=False,
                reason="禁止删除文件",
                on_event=events_deny.append,
            )
        )
        assert executed_commands == []  # Strictly never executed!
        assert resumed_deny["answer"] == "已按要求取消执行高风险命令。"
        assert any(
            obs.get("rejected") is True
            and "用户拒绝执行高风险工具 native__shell" in str(obs.get("error", ""))
            for obs in resumed_deny["tool_calls"]
        )
        assert any(e.get("stage") == "tool_rejected" for e in events_deny)
    finally:
        saver.close()


# ── Test 4: Job-Isolated Sandbox Workspace, Publish Security & Docker Cmd ────


def test_job_isolated_shell_sandbox_publish_security_and_docker_command(
    tmp_path: Path, monkeypatch
):
    base_ws = tmp_path / "workspace"
    artifacts_out = tmp_path / "published_artifacts"

    # Job workspace isolation under <workspace>/jobs/<job_id>/
    executor = ShellExecutor(workspace=base_ws, job_id="job_123", max_publish_bytes=1024)
    expected_job_dir = (base_ws / "jobs" / "job_123").resolve()
    assert executor.work_dir == expected_job_dir
    assert expected_job_dir.is_dir()

    # Path traversal job_id rejected
    with pytest.raises(ValueError, match="非法"):
        create_job_workspace(base_ws, "../escape")

    # Whitelisted file inside job dir publishes cleanly
    csv_file = executor.work_dir / "report.csv"
    csv_file.write_text("mmsi,speed\n413000001,12.5\n", encoding="utf-8")
    pub = executor.publish("report.csv", output_dir=artifacts_out)
    assert pub["name"] == "report.csv"
    assert (artifacts_out / pub["id"] / "report.csv").is_file()

    # Sensitive .env rejected
    env_file = executor.work_dir / ".env"
    env_file.write_text("SECRET_KEY=topsecret\n", encoding="utf-8")
    with pytest.raises(ValueError, match="隐藏或敏感"):
        executor.publish(".env", output_dir=artifacts_out)

    # Disallowed extensions (.py, .sqlite3, .key) rejected
    for bad_name in ("script.py", "db.sqlite3", "private.key"):
        bad_file = executor.work_dir / bad_name
        bad_file.write_text("sensitive", encoding="utf-8")
        with pytest.raises(ValueError, match="白名单"):
            executor.publish(bad_name, output_dir=artifacts_out)

    # Out-of-bounds traversal rejected
    outside = base_ws / "outside.txt"
    outside.write_text("other job data", encoding="utf-8")
    with pytest.raises(ValueError, match="工作区内"):
        executor.publish("../../outside.txt", output_dir=artifacts_out)
    with pytest.raises(ValueError, match="工作区内"):
        executor.publish(outside, output_dir=artifacts_out)

    # Oversized file rejected
    big_file = executor.work_dir / "huge.txt"
    big_file.write_bytes(b"x" * 2048)
    with pytest.raises(ValueError, match="大小超限"):
        executor.publish("huge.txt", output_dir=artifacts_out)

    # Symlink rejection (real symlink when OS permits, deterministic monkeypatch fallback on Windows)
    link_path = executor.work_dir / "escape_link.txt"
    try:
        os.symlink(outside, link_path)
        with pytest.raises(ValueError, match="符号链接"):
            executor.publish("escape_link.txt", output_dir=artifacts_out)
    except OSError:
        normal_file = executor.work_dir / "fake_link.txt"
        normal_file.write_text("placeholder", encoding="utf-8")
        real_is_symlink = Path.is_symlink

        def _fake_is_symlink(self: Path) -> bool:
            if self.name == "fake_link.txt":
                return True
            return real_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
        with pytest.raises(ValueError, match="符号链接"):
            executor.publish("fake_link.txt", output_dir=artifacts_out)

    # Hardened Docker sandbox command builder assertions
    docker_cmd = build_docker_sandbox_command(
        "python3 plot.py",
        job_dir=executor.work_dir,
        image="python:3.12-slim",
    )
    assert docker_cmd[:3] == ["docker", "run", "--rm"]
    assert "--network=none" in docker_cmd
    assert "--read-only" in docker_cmd
    assert "--cap-drop=ALL" in docker_cmd
    assert "--pids-limit=64" in docker_cmd
    assert "--memory=512m" in docker_cmd
    assert "--cpus=1" in docker_cmd
    assert f"{executor.work_dir}:/workspace:rw" in docker_cmd
    assert docker_cmd[-3:] == ["/bin/sh", "-c", "python3 plot.py"]


# ── Test 5: FastAPI SSE Streaming, Last-Event-ID Replay, 404 & HITL Approve ──


def test_sse_streaming_last_event_id_replay_404_and_approve_api_end_to_end(
    tmp_path: Path, monkeypatch
):
    # Ensure shell tool is registered and routed to tmp_path job workspace without touching repo data/
    monkeypatch.setenv("MARITIME_ENABLE_SHELL", "true")
    repo = ConversationRepository(tmp_path / "chat.sqlite3")
    saver = SqliteCheckpointSaver(tmp_path / "api_checkpoints.sqlite3")
    guard = ToolPolicyGuard(
        ToolPolicy(allow_shell=True, require_approval_for_high_risk=True)
    )

    # Scripted responses across two requests:
    # Request 1 ("你好"): direct greeting shortcut
    # Request 2 ("请运行统计"): calls native__shell -> pauses -> approves -> completes
    client_queue = [
        _ScriptedClient(json_replies=[{"data": {"answer": "你好！请问有什么海事问题？"}}]),
        _ScriptedClient(
            tool_turns=[
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "api_sh_1",
                            "name": "native__shell",
                            "arguments": {"command": "echo api_hitl_ok"},
                        }
                    ],
                    "raw_tool_calls": [
                        {
                            "id": "api_sh_1",
                            "type": "function",
                            "function": {
                                "name": "native__shell",
                                "arguments": '{"command":"echo api_hitl_ok"}',
                            },
                        }
                    ],
                    "usage": {},
                }
            ]
        ),
        _ScriptedClient(
            tool_turns=[
                {
                    "content": "API 审批后执行完成。",
                    "tool_calls": [],
                    "raw_tool_calls": [],
                    "usage": {},
                }
            ]
        ),
    ]

    # Patch execute_shell inside native_tools/shell_tool to avoid launching OS shell subprocess in API test
    executed_api_cmds: list[str] = []

    async def _mock_execute_shell(arguments):
        executed_api_cmds.append(arguments.command)
        return {
            "exit_code": 0,
            "timed_out": False,
            "stdout": "api_hitl_ok\n",
            "stderr": "",
            "truncated": False,
            "work_dir": str(tmp_path),
            "sandbox_mode": "local",
            "artifacts": [],
            "file_errors": [],
        }

    import backend.app.domain.tools.native_tools as native_tools_mod

    monkeypatch.setattr(native_tools_mod, "execute_shell", _mock_execute_shell)

    harness = AgentHarness(
        repo,
        models=_DummyModels(),
        tools_factory=_DummyMCP,
        client_factory=lambda _cfg: client_queue.pop(0),
        checkpointer=saver,
        policy_guard=guard,
    )
    service = ChatService(repository=repo, answers=harness)
    app = create_app(service=service)

    try:
        with TestClient(app) as client:
            # 1) Non-existent job returns 404
            missing_resp = client.get("/api/jobs/nonexistent_job_id/stream")
            assert missing_resp.status_code == 404

            # 2) Normal SSE stream + Last-Event-ID replay
            sid = client.post("/api/sessions").json()["id"]
            ask_resp = client.post(
                "/api/ask",
                json={"session": sid, "question": "你好", "options": {"web_search": False}},
            )
            assert ask_resp.status_code == 200
            jid1 = ask_resp.json()["job"]

            stream_resp = client.get(f"/api/jobs/{jid1}/stream")
            assert stream_resp.status_code == 200
            assert "text/event-stream" in stream_resp.headers["content-type"]
            frames = _parse_sse_frames(stream_resp.text)
            assert len(frames) >= 2
            assert [f["id"] for f in frames] == sorted(f["id"] for f in frames)
            assert frames[-1]["event"] == "done"
            assert frames[-1]["data"]["status"] == "complete"

            # Breakpoint replay via Last-Event-ID header
            pivot_seq = frames[0]["id"]
            replay_resp = client.get(
                f"/api/jobs/{jid1}/stream",
                headers={"Last-Event-ID": str(pivot_seq)},
            )
            assert replay_resp.status_code == 200
            replay_frames = _parse_sse_frames(replay_resp.text)
            assert all(f["id"] > pivot_seq for f in replay_frames)
            assert len(replay_frames) == len(frames) - 1

            # Breakpoint replay via query param ?last_event_id=
            replay_q = client.get(
                f"/api/jobs/{jid1}/stream",
                params={"last_event_id": frames[-1]["id"]},
            )
            assert replay_q.status_code == 200
            assert _parse_sse_frames(replay_q.text) == []

            # Backward-compatible polling endpoint still works
            poll = client.get(f"/api/jobs/{jid1}")
            assert poll.status_code == 200
            assert poll.json()["status"] == "complete"

            # 3) End-to-end HITL approval via /api/ask -> /stream -> /approve -> /stream
            ask_hitl = client.post(
                "/api/ask",
                json={
                    "session": sid,
                    "question": "请帮我运行海事数据统计脚本",
                    "options": {"web_search": False},
                },
            )
            assert ask_hitl.status_code == 200
            jid2 = ask_hitl.json()["job"]

            stream_pause = client.get(f"/api/jobs/{jid2}/stream")
            assert stream_pause.status_code == 200
            pause_frames = _parse_sse_frames(stream_pause.text)
            assert pause_frames[-1]["event"] == "awaiting_approval"
            assert (
                pause_frames[-1]["data"]["approval_request"]["tool_name"]
                == "native__shell"
            )
            assert executed_api_cmds == []

            paused_snapshot = client.get(f"/api/jobs/{jid2}").json()
            assert paused_snapshot["status"] == "awaiting_approval"
            assert paused_snapshot["approval_request"]["tool_name"] == "native__shell"
            last_pause_seq = pause_frames[-1]["id"]

            # Invalid approval payload rejected with 422
            bad_approve = client.post(
                f"/api/jobs/{jid2}/approve",
                json={"approved": "yes"},
            )
            assert bad_approve.status_code == 422

            # Approve and stream resumed execution to completion
            approve_resp = client.post(
                f"/api/jobs/{jid2}/approve",
                json={"approved": True, "reason": "人工核验通过"},
            )
            assert approve_resp.status_code == 200
            assert approve_resp.json()["ok"] is True

            resumed_stream = client.get(
                f"/api/jobs/{jid2}/stream",
                headers={"Last-Event-ID": str(last_pause_seq)},
            )
            assert resumed_stream.status_code == 200
            resumed_frames = _parse_sse_frames(resumed_stream.text)
            event_names = [f["event"] for f in resumed_frames]
            assert "approval_decision" in event_names
            assert resumed_frames[-1]["event"] == "done"
            assert executed_api_cmds == ["echo api_hitl_ok"]

            # Wait briefly if needed and verify final job state & persisted conversation turn
            for _ in range(20):
                snap = client.get(f"/api/jobs/{jid2}").json()
                if snap["status"] == "complete":
                    break
                time.sleep(0.05)
            assert snap["status"] == "complete"
            assert snap["result"]["answer"] == "API 审批后执行完成。"

            # Approving a completed job returns 409 Conflict
            dup_approve = client.post(
                f"/api/jobs/{jid2}/approve",
                json={"approved": True, "reason": "duplicate"},
            )
            assert dup_approve.status_code == 409

            turns = client.get(f"/api/sessions/{sid}").json()
            assert any(
                t.get("answer") == "API 审批后执行完成。" for t in turns
            )
    finally:
        saver.close()
