"""Comprehensive tests for enterprise multi-graph layer, AsyncRunManager (P2 #15), lifespan, and CLI eval."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from backend.app import cli
from backend.app.core.exceptions import ConflictError
from backend.app.domain.tools.policy import ToolPolicy, ToolPolicyGuard
from backend.app.domain.tools.registry import ToolRegistry, ToolSpec
from backend.app.graphs.citation import (
    DeterministicVerifier,
    SemanticConsistencyVerifier,
    build_citation_subgraph,
)
from backend.app.graphs.config import (
    build_enterprise_config,
    extract_runtime_config,
)
from backend.app.graphs.ingestion import (
    IngestionManifest,
    IngestMode,
    build_ingestion_graph,
    plan_ingestion_manifest,
)
from backend.app.graphs.supervisor import (
    ToolLedgerEntry,
    _merge_evidence,
    _merge_ledger,
    advance_budget,
    build_supervisor_graph,
    evaluate_budget,
    guard_budget_node,
    init_budget,
    make_tool_call_key,
    record_tool_attempt,
    resume_supervisor_graph,
    run_supervisor_graph,
    should_skip_tool_call,
)
from backend.app.main import create_app
from backend.app.services.run_manager import AsyncRunManager

# ── Workspace-local tmp_path avoiding Windows temp ACL issues ────────────────


@pytest.fixture
def tmp_path():
    cache_root = Path(".pytest_cache")
    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="maritime_enterprise_", dir=cache_root
    ) as raw:
        yield Path(raw)


class _DummyArgs(BaseModel):
    query: str


class _ScriptedSupervisorClient:
    def __init__(
        self,
        *,
        tool_turns: list[dict[str, Any]] | None = None,
        json_replies: list[dict[str, Any]] | None = None,
    ) -> None:
        self.config = SimpleNamespace(model="deepseek-v4-pro", thinking=False)
        self._tool_turns = list(tool_turns or [])
        self._json_replies = list(json_replies or [])

    async def ainvoke_with_tools(self, messages, tools, *, thinking: bool = False):
        del messages, tools, thinking
        if not self._tool_turns:
            return {
                "content": "任务已全部完成。",
                "tool_calls": [],
                "raw_tool_calls": [],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
            }
        return self._tool_turns.pop(0)

    async def ainvoke_json(self, system: str, inputs: dict, *, thinking=None):
        del system, inputs, thinking
        if not self._json_replies:
            return {"data": {"answer": "你好，海事助手已就绪。"}}
        return self._json_replies.pop(0)


class _FakeChatService:
    def __init__(self) -> None:
        self.prepared = False
        self.shutdown_called = False

    def prepare(self) -> bool:
        self.prepared = True
        return True

    def shutdown(self) -> None:
        self.shutdown_called = True


# ── 1. graphs.config ─────────────────────────────────────────────────────────


def test_enterprise_runtime_config_builder():
    sentinel_cb = [object()]
    cfg = build_enterprise_config(
        thread_id="thread-42",
        session_id="sess-1",
        run_id="run-99",
        tenant_id="tenant-a",
        user_id="captain-1",
        tags=["maritime", "prod"],
        metadata={"route": "supervisor"},
        callbacks=sentinel_cb,
        recursion_limit=64,
        job_workspace="/tmp/ws",
        deadline_monotonic=1234.5,
    )
    assert cfg["recursion_limit"] == 64
    assert cfg["tags"] == ["maritime", "prod"]
    assert cfg["callbacks"] is sentinel_cb
    assert cfg["metadata"]["tenant_id"] == "tenant-a"
    assert cfg["metadata"]["route"] == "supervisor"

    runtime_cfg = extract_runtime_config(cfg)
    assert runtime_cfg["thread_id"] == "thread-42"
    assert runtime_cfg["session_id"] == "sess-1"
    assert runtime_cfg["run_id"] == "run-99"
    assert runtime_cfg["tenant_id"] == "tenant-a"
    assert runtime_cfg["user_id"] == "captain-1"
    assert runtime_cfg["job_workspace"] == "/tmp/ws"
    assert runtime_cfg["deadline_monotonic"] == 1234.5


# ── 2. graphs.supervisor ─────────────────────────────────────────────────────


def test_supervisor_budget_four_dimensions():
    budget = init_budget(max_wall_seconds=100.0, now_monotonic=1000.0)
    ok = evaluate_budget(
        budget,
        max_rounds=16,
        max_tool_calls=32,
        max_prompt_tokens=200_000,
        now_monotonic=1050.0,
    )
    assert not ok.exceeded
    assert ok.violations == ()

    # Dimension 1: max_rounds
    b_rounds = advance_budget(budget, rounds_delta=16)
    res_rounds = evaluate_budget(b_rounds, max_rounds=16, now_monotonic=1010.0)
    assert res_rounds.exceeded
    assert "max_rounds" in res_rounds.violations

    # Dimension 2: max_tool_calls
    b_tools = advance_budget(budget, tool_calls_delta=32)
    res_tools = evaluate_budget(b_tools, max_tool_calls=32, now_monotonic=1010.0)
    assert res_tools.exceeded
    assert "max_tool_calls" in res_tools.violations

    # Dimension 3: max_prompt_tokens
    b_tokens = advance_budget(budget, prompt_tokens_delta=200_000)
    res_tokens = evaluate_budget(
        b_tokens, max_prompt_tokens=200_000, now_monotonic=1010.0
    )
    assert res_tokens.exceeded
    assert "max_prompt_tokens" in res_tokens.violations

    # Dimension 4: deadline_monotonic
    res_deadline = evaluate_budget(budget, now_monotonic=1100.1)
    assert res_deadline.exceeded
    assert "deadline" in res_deadline.violations

    # Pure guard node reflects exceeded budget
    guarded = guard_budget_node({"budget": b_rounds}, max_rounds=16)
    assert guarded["halted"] is True
    assert guarded["halt_reason"]


def test_supervisor_tool_ledger_four_states_and_merge():
    key = make_tool_call_key("native__knowledge_search", {"query": "COLREGs Rule 15"})
    ledger: dict[str, ToolLedgerEntry] = {}

    assert not should_skip_tool_call(ledger, key)

    # in_flight -> retryable_failed must remain retryable (P2 #14)
    ledger = record_tool_attempt(ledger, key, "in_flight")
    assert ledger[key]["attempts"] == 1
    assert not should_skip_tool_call(ledger, key)

    ledger = record_tool_attempt(ledger, key, "retryable_failed", error="timeout")
    assert ledger[key]["status"] == "retryable_failed"
    assert ledger[key]["attempts"] == 1
    assert not should_skip_tool_call(ledger, key)

    # Retry succeeds -> now terminal and must be skipped
    ledger = record_tool_attempt(ledger, key, "in_flight")
    ledger = record_tool_attempt(ledger, key, "succeeded")
    assert ledger[key]["status"] == "succeeded"
    assert ledger[key]["attempts"] == 2
    assert ledger[key]["last_error"] == ""
    assert should_skip_tool_call(ledger, key)

    # Merging an older retryable_failed cannot downgrade succeeded
    merged = _merge_ledger(
        ledger,
        {
            key: ToolLedgerEntry(
                status="retryable_failed", attempts=1, last_error="stale"
            )
        },
    )
    assert merged[key]["status"] == "succeeded"
    assert merged[key]["attempts"] == 2

    # permanent_failed must also be skipped
    perm_key = make_tool_call_key("ais__run_readonly_sql", {"sql": "DROP TABLE x"})
    perm_ledger = record_tool_attempt(
        {}, perm_key, "permanent_failed", error="policy_denied"
    )
    assert should_skip_tool_call(perm_ledger, perm_key)


def test_supervisor_merge_evidence_dedup_and_char_caps():
    existing = [
        {"id": "S1", "chunk_id": "c1", "text": "COLREGs Rule 15 crossing.", "url": "doc://1"},
        {"id": "S2", "chunk_id": "c2", "text": "SOLAS Chapter II-2.", "url": "doc://2"},
    ]
    incoming = [
        # Duplicate by text + url
        {"text": "COLREGs Rule 15 crossing.", "url": "doc://1"},
        # Duplicate by chunk_id
        {"chunk_id": "c2", "text": "Different text same chunk.", "url": "doc://2"},
        # New valid item
        {"chunk_id": "c3", "text": "A" * 80, "url": "doc://3"},
        # New valid item that exceeds remaining char cap
        {"chunk_id": "c4", "text": "B" * 80, "url": "doc://4"},
    ]

    merged = _merge_evidence(existing, incoming, max_items=10, max_chars=120)
    assert len(merged) == 3
    assert [m["chunk_id"] for m in merged] == ["c1", "c2", "c3"]
    total_chars = sum(len(m["text"]) for m in merged)
    assert total_chars <= 120
    assert merged[2].get("truncated") is True


def test_supervisor_graph_end_to_end_and_hitl_resume():
    async def _run():
        registry = ToolRegistry()
        executed: list[str] = []

        async def _shell_tool(args: _DummyArgs) -> dict[str, Any]:
            executed.append(args.query)
            return {"ok": True, "stdout": f"executed:{args.query}"}

        registry.register(
            ToolSpec(
                name="native__shell",
                description="Execute shell command",
                arguments=_DummyArgs,
                handler=_shell_tool,
                risk_level="high",
                read_only=False,
            )
        )
        client = _ScriptedSupervisorClient(
            tool_turns=[
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": "native__shell",
                            "arguments": {"query": "echo ok"},
                        }
                    ],
                    "raw_tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "native__shell",
                                "arguments": '{"query": "echo ok"}',
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                },
                {
                    "content": "命令已批准并执行完成。",
                    "tool_calls": [],
                    "raw_tool_calls": [],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 15},
                },
            ]
        )
        checkpointer = MemorySaver()
        policy_guard = ToolPolicyGuard(ToolPolicy(require_approval_for_high_risk=True))
        graph = build_supervisor_graph(
            registry,
            client,
            web_search=False,
            list_documents=list,
            checkpointer=checkpointer,
            policy_guard=policy_guard,
        )

        # Greeting shortcut works directly on the shared compiled graph
        greeting = await run_supervisor_graph(
            graph,
            "你好",
            thread_id="thread-greet",
            tenant_id="tenant-alpha",
        )
        assert greeting["route"] == "direct"

        # High-risk tool triggers HITL interrupt, then resumes via resume_supervisor_graph
        paused = await run_supervisor_graph(
            graph,
            "请运行诊断脚本",
            thread_id="thread-hitl-1",
            tenant_id="tenant-alpha",
        )
        assert paused["status"] == "awaiting_approval"
        assert paused["approval_request"]["tool_name"] == "native__shell"
        assert executed == []

        resumed = await resume_supervisor_graph(
            graph,
            thread_id="thread-hitl-1",
            approved=True,
            reason="approved by operator",
            tenant_id="tenant-alpha",
        )
        assert resumed["status"] == "answered"
        assert executed == ["echo ok"]

    asyncio.run(_run())


# ── 3. graphs.citation ───────────────────────────────────────────────────────


def test_deterministic_verifier_error_classification():
    verifier = DeterministicVerifier()
    evidence = [
        {
            "id": "S1",
            "text": "船舶在狭水道航行时安全航速不得超过 12 节。严禁在该海域抛锚。",
        }
    ]

    # 1. NUMERIC_MISMATCH
    numeric_bad = {
        "status": "answered",
        "claims": [
            {
                "text": "船舶在狭水道航行时最高航速为 18 节。",
                "citations": ["S1"],
                "support": [
                    {"source": "S1", "quote": "船舶在狭水道航行时安全航速不得超过 12 节。"}
                ],
            }
        ],
        "limitations": "",
    }
    numeric_findings = verifier.verify(numeric_bad, evidence)
    assert any(f["code"] == "NUMERIC_MISMATCH" for f in numeric_findings)
    assert numeric_findings[0]["claim_index"] == 0

    # 2. POLARITY_CONTRADICTION
    polarity_bad = {
        "status": "answered",
        "claims": [
            {
                "text": "船舶可以在该海域抛锚。",
                "citations": ["S1"],
                "support": [{"source": "S1", "quote": "严禁在该海域抛锚。"}],
            }
        ],
        "limitations": "",
    }
    polarity_findings = verifier.verify(polarity_bad, evidence)
    assert any(f["code"] == "POLARITY_CONTRADICTION" for f in polarity_findings)

    # 3. NON_VERBATIM_QUOTE
    non_verbatim = {
        "status": "answered",
        "claims": [
            {
                "text": "狭水道安全航速不超过 12 节。",
                "citations": ["S1"],
                "support": [{"source": "S1", "quote": "这是改写后的不存在引文"}],
            }
        ],
        "limitations": "",
    }
    quote_findings = verifier.verify(non_verbatim, evidence)
    assert any(f["code"] == "NON_VERBATIM_QUOTE" for f in quote_findings)
    assert quote_findings[0]["source_id"] == "S1"

    # 4. SCHEMA_ERROR
    schema_findings = verifier.verify({"status": "unknown"}, evidence)
    assert any(f["code"] == "SCHEMA_ERROR" for f in schema_findings)


def test_citation_subgraph_integration_with_semantic_verifier():
    async def _run():
        evidence = [
            {
                "id": "S1",
                "text": "Discharge of all plastics into the sea is prohibited under MARPOL Annex V.",
            }
        ]
        # Client returns a polarity-reversed draft first, then repairs on attempt 1
        client = _ScriptedSupervisorClient(
            json_replies=[
                {
                    "data": {
                        "status": "answered",
                        "claims": [
                            {
                                "text": "MARPOL 附则 V 允许向海洋排放塑料。",
                                "citations": ["S1"],
                                "support": [
                                    {
                                        "source": "S1",
                                        "quote": "Discharge of all plastics into the sea is prohibited under MARPOL Annex V.",
                                    }
                                ],
                            }
                        ],
                        "limitations": "",
                    }
                },
                {
                    "data": {
                        "status": "answered",
                        "claims": [
                            {
                                "text": "MARPOL 附则 V 禁止向海洋排放任何塑料。",
                                "citations": ["S1"],
                                "support": [{"source": "S1", "quote_index": 0}],
                            }
                        ],
                        "limitations": "",
                    }
                },
            ]
        )
        sem_calls: list[str] = []

        async def _semantic_check(draft_data, ev, question):
            del draft_data, ev
            sem_calls.append(question)
            return []

        graph = build_citation_subgraph(
            client,
            default_max_repairs=2,
            semantic_verifier=SemanticConsistencyVerifier(_semantic_check),
        )
        res = await graph.ainvoke(
            {
                "question": "MARPOL 附则 V 对塑料排放的规定？",
                "evidence": evidence,
                "history": [],
            }
        )
        assert res["status"] == "answered"
        assert res["is_valid"] is True
        assert res["findings"] == []
        assert len(res["citations"]) == 1
        assert sem_calls == ["MARPOL 附则 V 对塑料排放的规定？"]

        # Exhausted failure emits structured findings and empty citations
        bad_client = _ScriptedSupervisorClient(
            json_replies=[
                {
                    "data": {
                        "status": "answered",
                        "claims": [
                            {
                                "text": "允许向海洋排放塑料。",
                                "citations": ["S1"],
                                "support": [
                                    {
                                        "source": "S1",
                                        "quote": "Discharge of all plastics into the sea is prohibited under MARPOL Annex V.",
                                    }
                                ],
                            }
                        ],
                        "limitations": "",
                    }
                }
            ]
        )
        fail_graph = build_citation_subgraph(bad_client, default_max_repairs=0)
        fail_res = await fail_graph.ainvoke(
            {
                "question": "塑料能排放吗？",
                "evidence": evidence,
                "history": [],
            }
        )
        assert fail_res["status"] == "validation_failed"
        assert fail_res["citations"] == []
        assert any(
            f["code"] == "POLARITY_CONTRADICTION" for f in fail_res["findings"]
        )

    asyncio.run(_run())


# ── 4. graphs.ingestion ──────────────────────────────────────────────────────


def test_ingestion_manifest_modes_and_serialization(tmp_path: Path):
    pdf_a = tmp_path / "colregs.pdf"
    pdf_b = tmp_path / "solas.pdf"
    pdf_a.write_bytes(b"%PDF-1.4 colregs content v1")
    pdf_b.write_bytes(b"%PDF-1.4 solas content v1")
    sha_a = hashlib.sha256(pdf_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(pdf_b.read_bytes()).hexdigest()

    # 1. FULL_REBUILD ingests all files
    m_full = plan_ingestion_manifest(tmp_path, mode=IngestMode.FULL_REBUILD)
    assert m_full.mode == IngestMode.FULL_REBUILD
    assert len(m_full.ingest_entries) == 2
    assert len(m_full.skipped_entries) == 0

    # Round-trip serialization + immutability check
    restored = IngestionManifest.from_dict(m_full.to_dict())
    assert restored == m_full
    with pytest.raises(dataclasses.FrozenInstanceError):
        m_full.mode = IngestMode.DELETE  # type: ignore[misc]

    # 2. INCREMENTAL_UPSERT skips unchanged SHA-256 and ingests new/changed
    m_inc = plan_ingestion_manifest(
        tmp_path,
        mode=IngestMode.INCREMENTAL_UPSERT,
        existing_versions={sha_a},
        base_run_id="run-base-1",
    )
    assert [e.version_id for e in m_inc.skipped_entries] == [sha_a]
    assert [e.version_id for e in m_inc.ingest_entries] == [sha_b]
    assert m_inc.base_run_id == "run-base-1"

    # 3. DELETE creates deterministic deletion manifest without touching files
    m_del = plan_ingestion_manifest(
        None,
        mode=IngestMode.DELETE,
        delete_version_ids=["ver-z", "ver-a", "ver-z"],
    )
    assert m_del.mode == IngestMode.DELETE
    assert [e.version_id for e in m_del.delete_entries] == ["ver-a", "ver-z"]
    assert m_del.ingest_entries == ()


def test_ingestion_graph_full_incremental_and_delete(tmp_path: Path):
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "outputs"
    input_dir.mkdir()
    pdf_a = input_dir / "a.pdf"
    pdf_b = input_dir / "b.pdf"
    pdf_a.write_bytes(b"doc-a-bytes")
    pdf_b.write_bytes(b"doc-b-bytes")
    sha_a = hashlib.sha256(pdf_a.read_bytes()).hexdigest()

    parsed_inputs: list[str] = []

    def fake_parse(src: str | Path, md_dir: str | Path) -> list[Path]:
        parsed_inputs.append(str(Path(src).resolve()))
        md_path = Path(md_dir)
        md_path.mkdir(parents=True, exist_ok=True)
        out = md_path / f"{Path(src).stem}.json"
        out.write_text("{}", encoding="utf-8")
        return [out]

    def fake_chunk(json_paths, chunks_jsonl: Path) -> dict[str, Any]:
        chunks_jsonl.parent.mkdir(parents=True, exist_ok=True)
        chunks_jsonl.write_text('{"chunk_id":"1"}\n', encoding="utf-8")
        return {"document_count": len(json_paths), "chunk_count": len(json_paths)}

    def fake_embed(chunks_jsonl: Path, embeddings_dir: Path) -> dict[str, Any]:
        del chunks_jsonl
        embeddings_dir.mkdir(parents=True, exist_ok=True)
        return {"chunk_count": 1}

    # Incremental upsert: only pdf_b should be parsed!
    inc_graph = build_ingestion_graph(
        mode=IngestMode.INCREMENTAL_UPSERT,
        parse_fn=fake_parse,
        chunk_fn=fake_chunk,
        embed_fn=fake_embed,
    )
    inc_res = inc_graph.invoke(
        {
            "input_path": str(input_dir),
            "output_root": str(output_dir),
            "existing_versions": [sha_a],
            "publish": False,
        }
    )
    assert parsed_inputs == [str(pdf_b.resolve())]
    assert inc_res["skipped_files"] == [str(pdf_a.resolve())]
    assert inc_res["document_count"] == 1

    # Delete mode: must NEVER invoke parse_fn!
    parse_called_on_delete = False

    def forbidden_parse(*_args, **_kwargs):
        nonlocal parse_called_on_delete
        parse_called_on_delete = True
        raise AssertionError("DELETE 模式绝不应触发解析")

    del_graph = build_ingestion_graph(
        mode=IngestMode.DELETE,
        parse_fn=forbidden_parse,
    )
    del_res = del_graph.invoke(
        {
            "delete_version_ids": ["v2", "v1"],
        }
    )
    assert not parse_called_on_delete
    assert del_res["deleted_version_ids"] == ["v1", "v2"]
    assert del_res["delete_report"] == {
        "mode": "delete",
        "deleted_version_ids": ["v1", "v2"],
        "count": 2,
    }


# ── 5. AsyncRunManager (P2 #15, Tenant Limits, SSE Replay, HITL) ─────────────


def test_async_run_manager_p2_15_cancellation_slot_release():
    """Verify cancel_run does NOT release concurrency slot until async on_cleanup completes."""

    async def _run():
        manager = AsyncRunManager(max_concurrent=1, max_per_tenant=1)
        started_ev = asyncio.Event()
        cleanup_entered = asyncio.Event()
        release_cleanup = asyncio.Event()

        async def blocking_runner(emit):
            emit({"stage": "working", "detail": "long sleep"})
            started_ev.set()
            await asyncio.sleep(30.0)
            return {"answer": "unreachable"}

        async def slow_cleanup(_run_id: str) -> None:
            cleanup_entered.set()
            await release_cleanup.wait()

        run_id = await manager.start_run(
            blocking_runner,
            tenant_id="tenant-1",
            on_cleanup=slow_cleanup,
        )
        await asyncio.wait_for(started_ev.wait(), timeout=2.0)
        assert manager.active_count == 1
        assert manager.tenant_active_count("tenant-1") == 1

        # Issue cancel_run: status becomes "cancelling", slot MUST remain held during cleanup
        snap_cancelling = await manager.cancel_run(run_id)
        assert snap_cancelling["status"] == "cancelling"
        await asyncio.wait_for(cleanup_entered.wait(), timeout=2.0)

        mid_snap = manager.get_run(run_id)
        assert mid_snap["status"] == "cancelling"
        assert mid_snap["slot_held"] is True
        assert manager.active_count == 1
        assert manager.tenant_active_count("tenant-1") == 1

        # Attempting to start another run MUST be rejected while cleanup is still running
        with pytest.raises(ConflictError):
            await manager.start_run(
                lambda: asyncio.sleep(0),
                tenant_id="tenant-1",
            )

        # Allow cleanup to finish -> status becomes "cancelled" and slot is released
        release_cleanup.set()
        final_snap = await manager.wait_for_run(run_id, timeout=2.0)
        assert final_snap["status"] == "cancelled"
        assert final_snap["slot_held"] is False
        assert manager.active_count == 0
        assert manager.tenant_active_count("tenant-1") == 0

        # New run now succeeds immediately
        next_id = await manager.start_run(
            lambda: asyncio.sleep(0),
            tenant_id="tenant-1",
        )
        next_snap = await manager.wait_for_run(next_id, timeout=2.0)
        assert next_snap["status"] == "complete"

    asyncio.run(_run())


def test_async_run_manager_tenant_limits_sse_replay_and_hitl():
    async def _run():
        manager = AsyncRunManager(max_concurrent=3, max_per_tenant=1)
        gate = asyncio.Event()

        async def hold_runner(emit):
            emit({"stage": "step1"})
            await gate.wait()
            emit({"stage": "step2"})
            return {"answer": "done"}

        r1 = await manager.start_run(hold_runner, tenant_id="tenant-a")
        # Same tenant hits max_per_tenant=1
        with pytest.raises(ConflictError):
            await manager.start_run(hold_runner, tenant_id="tenant-a")

        # Different tenant succeeds under global max_concurrent=3
        r2 = await manager.start_run(hold_runner, tenant_id="tenant-b")
        assert manager.active_count == 2

        # Collect live SSE events for r1 while letting it complete
        async def _consume(rid: str, last_event_id: int = 0) -> list[dict[str, Any]]:
            items: list[dict[str, Any]] = []
            async for evt in manager.stream_events(rid, last_event_id=last_event_id):
                items.append(evt)
            return items

        consumer = asyncio.create_task(_consume(r1, last_event_id=0))
        await asyncio.sleep(0.02)
        gate.set()
        all_events = await asyncio.wait_for(consumer, timeout=2.0)
        await manager.wait_for_run(r2, timeout=2.0)

        seqs = [e["seq"] for e in all_events]
        assert seqs == sorted(seqs)
        assert len(set(seqs)) == len(seqs)
        assert all_events[-1]["type"] == "done"

        # Disconnect / reconnect replay from last_event_id=1
        replayed = await _consume(r1, last_event_id=1)
        assert all(e["seq"] > 1 for e in replayed)
        assert replayed == [e for e in all_events if e["seq"] > 1]

        # HITL pause -> approve_run -> complete
        async def hitl_runner(emit):
            emit({"stage": "planning"})
            return {
                "status": "awaiting_approval",
                "thread_id": "t-hitl",
                "approval_request": {"tool_name": "native__shell"},
            }

        async def hitl_resume(approved: bool, reason: str, emit):
            emit({"stage": "resumed", "approved": approved})
            return {"status": "answered", "answer": f"ok:{approved}:{reason}"}

        hitl_id = await manager.start_run(
            hitl_runner,
            tenant_id="tenant-c",
            resume_runner=hitl_resume,
        )
        paused = await manager.wait_for_run(hitl_id, timeout=2.0)
        assert paused["status"] == "awaiting_approval"
        assert manager.active_count == 0

        await manager.approve_run(hitl_id, approved=True, reason="lgtm")
        finished = await manager.wait_for_run(hitl_id, timeout=2.0)
        assert finished["status"] == "complete"
        assert finished["result"]["answer"] == "ok:True:lgtm"
        assert any(e["type"] == "approval_decision" for e in finished["events"])

        await manager.shutdown()

    asyncio.run(_run())


# ── 6. main.py lifespan & cli.py eval subcommand ─────────────────────────────


def test_main_lifespan_mounts_and_cleans_up_enterprise_state(tmp_path: Path):
    fake_chat = _FakeChatService()
    app = create_app(service=fake_chat, frontend_dist=tmp_path)

    with TestClient(app) as client:
        assert fake_chat.prepared is True
        assert app.state.checkpointer is not None
        assert isinstance(app.state.run_manager, AsyncRunManager)
        assert app.state.ingestion_graph is not None
        # Existing API route remains operational
        resp = client.get("/docs")
        assert resp.status_code == 200

    assert fake_chat.shutdown_called is True


def test_cli_help_and_eval_subcommand(monkeypatch, capsys):
    cli.main(["--help"])
    help_out = capsys.readouterr().out
    assert "eval" in help_out
    for cmd in ("ingest", "parse", "chunk", "embed", "import", "database", "catalog-sync", "serve"):
        assert cmd in help_out

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["eval", "--help"])
    assert exc_info.value.code == 0
    eval_help = capsys.readouterr().out
    assert "--json" in eval_help

    # Verify lazy import & JSON/gate output with mocked evaluation module
    fake_eval_mod = types.ModuleType("backend.app.observability.evaluation")
    fake_eval_mod.run_evaluation_suite = lambda: {
        "passed": True,
        "summary": {"total": 5, "passed": 5},
    }
    monkeypatch.setitem(
        sys.modules, "backend.app.observability.evaluation", fake_eval_mod
    )

    rc = cli.main(["eval", "--json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["passed"] is True
    assert parsed["summary"]["total"] == 5

    # Gate failure exits non-zero
    fake_eval_mod.run_evaluation_suite = lambda: {
        "passed": False,
        "summary": {"total": 5, "passed": 2},
    }
    with pytest.raises(SystemExit) as fail_exc:
        cli.main(["eval"])
    assert fail_exc.value.code == 1
    assert "FAILED" in capsys.readouterr().out
