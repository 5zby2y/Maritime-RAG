"""Comprehensive regression tests for main branch P0 & P1 fixes."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from backend.app.agent.context import AgentContextManager
from backend.app.agent.loop import AgentLoop
from backend.app.agent.skills import SkillLoader
from backend.app.infra import ais_db, storage
from backend.app.infra.conversation_repo import ConversationRepository
from backend.app.infra.llm_client import DeepSeekClient, DeepSeekConfig
from backend.app.rag.citation import general_answer_text, validate_answer
from backend.app.rag.comparison import (
    _llm_rerank,
    _rerank_comparison_candidates,
    retrieve_evidence,
)
from backend.app.rag.writer import AnswerWriter
from backend.app.services.job_manager import ChatWorker
from backend.app.tools.registry import ToolRegistry, ToolSpec, tool_sources
from backend.app.tools.shell_tool import ShellArgs, _sanitized_env


@pytest.fixture
def work_tmp():
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as td:
        yield Path(td)


# ---------------------------------------------------------------------------
# 1. Citation regex & AnswerWriter fixes
# ---------------------------------------------------------------------------


def test_citation_regex_allows_maritime_brackets_and_blocks_s_numbers():
    evidence = [
        {
            "id": "S1",
            "text": "SOLAS Chapter II-2 requires fire safety systems on cargo ships.",
        }
    ]
    data = {
        "status": "answered",
        "claims": [
            {
                "text": "根据 [SOLAS]、[STCW]、[SMS] 和 [Section 1] 的相关规定，货船须配备消防系统。",
                "citations": ["S1"],
                "support": [
                    {
                        "source": "S1",
                        "quote": "SOLAS Chapter II-2 requires fire safety systems on cargo ships.",
                    }
                ],
            }
        ],
        "limitations": "",
    }
    validated, used = validate_answer(data, evidence)
    assert used == ["S1"]
    assert validated["status"] == "answered"

    # general_answer_text should accept [SOLAS] / [Section 1]
    assert general_answer_text({"answer": "参考 [SOLAS] 与 [Section 1] 要求。"}) == (
        "参考 [SOLAS] 与 [Section 1] 要求。"
    )

    # Genuine citation tags [S1] / [S1, S2] must still be rejected
    with pytest.raises(ValueError):
        general_answer_text({"answer": "结论见 [S1] 与 [S2]。"})
    with pytest.raises(ValueError):
        validate_answer(
            {
                "status": "insufficient",
                "claims": [],
                "limitations": "缺少 [S1, S2] 的原文。",
            },
            evidence,
        )


def test_writer_reply_strips_ids_and_residual_s_tags_preserving_newlines():
    captured_inputs: dict = {}

    class StubClient:
        def complete_json(self, system, inputs, *, thinking=None):
            captured_inputs.update(inputs)
            return {
                "data": {
                    "answer": "第一行结论 [S1]\n第二行结论 [S1, S2] 以及 [SOLAS] 规定。"
                }
            }

    writer = AnswerWriter(StubClient(), history=[], on_event=lambda *a, **kw: None)
    result = asyncio.run(
        writer.reply(
            "请总结",
            evidence=[{"id": "S1", "title": "COLREGs", "text": "Rule 5 look-out"}],
        )
    )
    assert "id" not in captured_inputs["evidence_excerpts"][0]
    assert "[S1]" not in result["answer"]
    assert "[SOLAS]" in result["answer"]
    assert "\n" in result["answer"]


def test_writer_generate_degrades_on_runtime_error_in_repair_loop():
    calls = {"n": 0}

    class FlakyRepairClient:
        def complete_json(self, system, inputs, *, thinking=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "data": {
                        "status": "answered",
                        "claims": [
                            {
                                "text": "错误引用",
                                "citations": ["S1"],
                                "support": [{"source": "S1", "quote": "不存在的原文"}],
                            }
                        ],
                        "limitations": "",
                    }
                }
            raise RuntimeError("DeepSeek 返回了不完整或无效的 JSON 回答")

    writer = AnswerWriter(FlakyRepairClient(), history=[], on_event=lambda *a, **kw: None)
    produced, errors = asyncio.run(
        writer.generate("问题", [{"id": "S1", "text": "Rule 5 look-out"}])
    )
    assert produced is None
    assert len(errors) == 2
    assert "不完整或无效" in errors[-1]


# ---------------------------------------------------------------------------
# 2. AgentLoop & AgentContextManager fixes
# ---------------------------------------------------------------------------


def test_loop_insufficient_evidence_returns_honest_refusal_without_reply():
    reply_called = {"flag": False}

    class StubClient:
        config = SimpleNamespace(model="deepseek-v4-pro", thinking=False)

        def complete_with_tools(self, messages, tools, *, thinking=False):
            if not any(m.get("role") == "tool" for m in messages):
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "name": "native__knowledge_search",
                            "arguments": {"query": "MARPOL"},
                        }
                    ],
                    "raw_tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "native__knowledge_search",
                                "arguments": '{"query":"MARPOL"}',
                            },
                        }
                    ],
                    "finish_reason": "tool_calls",
                    "usage": {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 600},
                }
            return {
                "content": "模型想编造的回答",
                "tool_calls": [],
                "raw_tool_calls": [],
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 800},
            }

        def complete_json(self, system, inputs, *, thinking=None):
            if "evidence" in inputs:
                return {
                    "data": {
                        "status": "insufficient",
                        "claims": [],
                        "limitations": "资料中未包含该年度修订的具体数值。",
                    }
                }
            reply_called["flag"] = True
            return {"data": {"answer": "不应调用 reply"}}

    class StubTools:
        def catalog(self):
            return [
                {
                    "name": "native__knowledge_search",
                    "description": "search",
                    "input_schema": {"type": "object"},
                }
            ]

        async def call(self, name, arguments):
            return {
                "sources": [
                    {
                        "title": "MARPOL",
                        "source_file": "MARPOL.pdf",
                        "source_type": "pdf",
                        "text": "General MARPOL scope text.",
                    }
                ]
            }

    loop = AgentLoop(StubTools(), StubClient(), web_search=False)
    res = asyncio.run(loop.answer("MARPOL 2099 年修订数值是多少？"))
    assert not reply_called["flag"]
    assert res["status"] == "insufficient"
    assert res["validation"] == "insufficient"
    assert res["citations"] == []
    assert "资料中未包含该年度修订的具体数值" in res["answer"]
    assert res["context_stats"]["prompt_tokens"] == 2000
    assert res["context_stats"]["cache_hit_tokens"] == 1400
    assert res["context_stats"]["cache_hit_rate"] == 0.7


def test_loop_per_round_failure_counting_and_length_truncation_fallback():
    state = {"round": 0, "reply_called": False}

    class StubClient:
        config = SimpleNamespace(model="deepseek-v4-pro", thinking=False)

        def complete_with_tools(self, messages, tools, *, thinking=False):
            state["round"] += 1
            if state["round"] == 1:
                # 5 parallel invalid calls in ONE round -> should only count as 1 failed round, NOT halt!
                return {
                    "content": "",
                    "tool_calls": [
                        {"id": f"c{i}", "name": "missing_tool", "arguments": {}}
                        for i in range(5)
                    ],
                    "raw_tool_calls": [],
                    "finish_reason": "tool_calls",
                    "usage": {"prompt_tokens": 500},
                }
            # Second round returns truncated direct reply (finish_reason == "length")
            return {
                "content": "这是一段被截断的半截回",
                "tool_calls": [],
                "raw_tool_calls": [],
                "finish_reason": "length",
                "usage": {"prompt_tokens": 600},
            }

        def complete_json(self, system, inputs, *, thinking=None):
            state["reply_called"] = True
            return {"data": {"answer": "这是 writer.reply 补全后的完整回答。"}}

    class EmptyTools:
        def catalog(self):
            return []

        async def call(self, name, arguments):
            raise ValueError("not found")

    loop = AgentLoop(EmptyTools(), StubClient(), web_search=False)
    res = asyncio.run(loop.answer("请分析避碰规则"))
    assert state["round"] == 2
    assert state["reply_called"] is True
    assert res["answer"] == "这是 writer.reply 补全后的完整回答。"


def test_context_compaction_aligned_with_notes_and_tool_turns():
    ctx = AgentContextManager.create("长任务测试", compact_trigger_tokens=10, recent_window=2)
    for t in range(4):
        card = ctx.record_step("ais__query", {"i": t}, output={"ok": t}, track_failure=False)
        ctx.append_tool_turn(
            "",
            [{"id": f"call_{t}", "type": "function", "function": {"name": "ais__query", "arguments": "{}"}}],
            [(f"call_{t}", card)],
        )
        if t == 1:
            ctx.record_note("网络波动重试说明", is_failure=False)
    ctx.record_note("尾部提示", is_failure=False)

    class CompactClient:
        def complete_planning_json(self, system, inputs):
            return {
                "data": {
                    "goal_progress": "已压缩前两轮",
                    "verified_facts": ["t=0", "t=1"],
                    "artifacts_and_files": [],
                    "failed_attempts": [],
                    "open_items": [],
                }
            }

    compacted = asyncio.run(ctx.maybe_compact(CompactClient(), []))
    assert compacted is True
    # Only turns 2 and 3 remain in tool_turns; working_steps starts at turn_index 2 and keeps trailing note
    assert len(ctx.tool_turns) == 2
    assert ctx.working_steps[0]["turn_index"] == 2
    assert ctx.working_steps[1]["turn_index"] == 3
    assert ctx.working_steps[2]["note"] == "尾部提示"


# ---------------------------------------------------------------------------
# 3. AIS DB fixes
# ---------------------------------------------------------------------------


def test_ais_db_serialize_date_and_datetime():
    assert ais_db._serialize(date(2025, 7, 1)) == "2025-07-01"
    assert ais_db._serialize(datetime(2025, 7, 1, 12, 30, 0)) == "2025-07-01 12:30:00"


def test_ais_db_forbidden_sql_and_trailing_comment():
    executed_sql: list[str] = []

    class FakeAIS(ais_db.AISDatabase):
        def __init__(self):
            pass

        def _run_query(self, sql, params=None):
            executed_sql.append(sql)
            return [{"n": 1}]

    db = FakeAIS()
    for bad in (
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT pg_sleep(10)",
        "SELECT * FROM pg_shadow",
        "SELECT * FROM pg_authid",
        "SELECT dblink('host=127.0.0.1', 'select 1')",
        "SELECT lo_get(12345)",
    ):
        with pytest.raises(ValueError, match="不允许"):
            db.run_readonly_sql(bad)

    res = db.run_readonly_sql("SELECT 1 AS n -- trailing comment")
    assert res["row_count"] == 1
    assert "\n) AS _ais_q LIMIT 50" in executed_sql[0]


def test_ais_db_export_csv_blocks_symlink(work_tmp, monkeypatch):
    monkeypatch.setattr(ais_db, "WORKSPACE_DIR", work_tmp)
    outside = work_tmp.parent / "_outside_target_test.csv"
    outside.write_text("secret", encoding="utf-8")
    link = work_tmp / "escape.csv"
    try:
        try:
            link.symlink_to(outside)
        except OSError:
            # Windows without developer mode / symlink privilege: simulate is_symlink
            monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "escape.csv")
        with pytest.raises(ValueError, match="符号链接"):
            ais_db._export_csv_file("escape.csv", [{"a": 1}])
    finally:
        outside.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 4. Shell tool fixes
# ---------------------------------------------------------------------------


def test_shell_tool_sanitized_env_and_timeout_cap():
    sample = {
        "PATH": "/usr/bin",
        "DEEPSEEK_API_KEY": "sk-secret",
        "EMBEDDING_API_KEY": "emb-secret",
        "PGPASSWORD": "pg-secret",
        "DATABASE_URL": "postgres://u:p@h/db",
        "DB_HOST": "localhost",
        "CUSTOM_TOKEN": "tok-123",
        "MY_API_SECRET": "sec-456",
        "SAFE_VAR": "ok",
    }
    cleaned = _sanitized_env(sample)
    assert cleaned == {"PATH": "/usr/bin", "SAFE_VAR": "ok"}

    with pytest.raises(ValidationError):
        ShellArgs(command="echo hi", timeout=181)
    assert ShellArgs(command="echo hi", timeout=180).timeout == 180


# ---------------------------------------------------------------------------
# 5. Comparison retrieval fixes
# ---------------------------------------------------------------------------


def test_comparison_section_path_none_and_exception_fallback():
    class BoomClient:
        def complete_planning_json(self, system, inputs):
            raise RuntimeError("LLM 临时超时")

    rows = [
        {"chunk_id": "1", "source_file": "A.pdf", "section_path": None, "text": "X" * 2000, "rank": 1},
        {"chunk_id": "2", "source_file": "B.pdf", "section_path": ["Ch1"], "text": "Y" * 2000, "rank": 2},
    ]
    reranked, changed = _llm_rerank(BoomClient(), "比较 A 和 B", rows, top_k=1)
    assert changed is False
    assert len(reranked) == 1

    candidates = {r["chunk_id"]: {"row": r, "rrf": 1.0} for r in rows}
    ordered, comp_changed = _rerank_comparison_candidates(
        BoomClient(),
        "比较 A 和 B",
        candidates,
        ["1", "2"],
        [{"source_file": "A.pdf"}, {"source_file": "B.pdf"}],
        top_k=2,
    )
    assert comp_changed is False
    assert ordered == ["1", "2"]


def test_comparison_fallback_refetches_candidates_and_truncates_text():
    seen_top_k: list[int] = []
    seen_text_lens: list[int] = []

    class FakeEngine:
        class _Cfg:
            def connect(self):
                raise RuntimeError("skip db")

        config = _Cfg()

        def search(self, query, **options):
            k = options.get("top_k", 5)
            seen_top_k.append(k)
            return {
                "run_id": "r1",
                "results": [
                    {
                        "chunk_id": f"c{i}",
                        "source_file": "doc.pdf",
                        "section_path": None,
                        "text": "A" * 2500,
                        "rank": i + 1,
                    }
                    for i in range(k)
                ],
            }

    class SpyClient:
        def complete_planning_json(self, system, inputs):
            if "candidates" in inputs:
                for c in inputs["candidates"]:
                    seen_text_lens.append(len(c["text"]))
                return {"data": {"ids": ["C2", "C1"]}}
            return {"data": {"queries": []}}

    # Patch _plan_comparison_queries to return None so it triggers rerank fallback
    from backend.app.rag import comparison as comp_mod

    orig_plan = comp_mod._plan_comparison_queries
    comp_mod._plan_comparison_queries = lambda *a, **kw: None
    try:
        res = retrieve_evidence(
            FakeEngine(),
            "对比规则A与规则B的不同",
            SpyClient(),
            rerank=True,
            top_k=2,
        )
    finally:
        comp_mod._plan_comparison_queries = orig_plan

    assert seen_top_k == [2, 12]
    assert res["reranked"] is True
    assert all(length <= 1200 for length in seen_text_lens)


# ---------------------------------------------------------------------------
# 6. LLM client & ToolRegistry fixes
# ---------------------------------------------------------------------------


def test_llm_client_isolates_malformed_tool_call_arguments():
    client = DeepSeekClient(DeepSeekConfig(api_key="test-key"))

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "model": "deepseek-v4-pro",
                "usage": {"prompt_tokens": 100},
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "ok_1",
                                    "type": "function",
                                    "function": {"name": "a", "arguments": '{"x": 1}'},
                                },
                                {
                                    "id": "bad_json",
                                    "type": "function",
                                    "function": {"name": "b", "arguments": "{broken"},
                                },
                                {
                                    "id": "bad_type",
                                    "type": "function",
                                    "function": {"name": "c", "arguments": "[1, 2]"},
                                },
                            ],
                        },
                    }
                ],
            }

    client._post = lambda payload: FakeResponse()
    out = client.complete_with_tools([{"role": "user", "content": "hi"}], [])
    assert len(out["tool_calls"]) == 3
    assert out["tool_calls"][0]["arguments"] == {"x": 1}
    assert "invalid_error" not in out["tool_calls"][0]
    assert "invalid_error" in out["tool_calls"][1]
    assert "invalid_error" in out["tool_calls"][2]


def test_registry_sorted_catalog_compact_schema_error_and_tool_sources():
    reg = ToolRegistry()

    async def noop(args):
        return args

    reg.register(
        ToolSpec(
            name="native__zeta",
            description="z",
            handler=noop,
            schema={"type": "object", "required": ["x"], "properties": {"x": {"type": "integer"}}},
        )
    )
    reg.register(
        ToolSpec(
            name="native__alpha",
            description="a",
            handler=noop,
            schema={"type": "object"},
        )
    )
    assert [item["name"] for item in reg.catalog()] == ["native__alpha", "native__zeta"]

    with pytest.raises(ValueError, match="工具参数无效"):
        asyncio.run(reg.call("native__zeta", {"x": "not-an-int"}))

    assert tool_sources({"sources": [{"text": "ok"}, "bad-item", 123]}, "native__alpha") == [
        {"text": "ok"}
    ]
    ais_src = tool_sources({"when": date(2025, 1, 1)}, "ais__test")
    assert "2025-01-01" in ais_src[0]["text"]


# ---------------------------------------------------------------------------
# 7. Storage, Skills, ConversationRepository, JobManager fixes
# ---------------------------------------------------------------------------


def test_storage_unc_rejection_and_artifact_size_limit(work_tmp, monkeypatch):
    with pytest.raises(ValueError, match="网络共享"):
        storage.resolve_source(r"\\192.168.1.10\share\secret.pdf")
    with pytest.raises(ValueError, match="网络共享"):
        storage.resolve_source("//192.168.1.10/share/secret.pdf")

    monkeypatch.setattr(storage, "MAX_ARTIFACT_BYTES", 10)
    monkeypatch.setattr(storage, "GENERATED_DIR", work_tmp / "gen")
    big = work_tmp / "big.txt"
    big.write_bytes(b"0123456789abcdef")
    with pytest.raises(ValueError, match="50MB"):
        storage.LocalFileStorage().publish(big, allowed_root=work_tmp)


def test_skills_loader_handles_utf8_boundary_truncation(work_tmp):
    skill_dir = work_tmp / "cjk-skill"
    skill_dir.mkdir()
    # Header + CJK text pushing past 8192 bytes so byte 8192 splits a 3-byte UTF-8 char
    header = "---\nname: cjk-skill\ndescription: 中文技能描述\n---\n"
    pad_needed = 8190 - len(header.encode("utf-8"))
    body = "a" * pad_needed + "海事测试" * 20
    (skill_dir / "SKILL.md").write_text(header + body, encoding="utf-8")

    found = SkillLoader(work_tmp).discover()
    assert len(found) == 1
    assert found[0].name == "cjk-skill"


def test_conversation_repo_exists_and_corrupt_turn_resilience(work_tmp):
    repo = ConversationRepository(work_tmp / "sessions.sqlite3")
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
                (sid, "真实问题1", json.dumps({"question": "重复键", "answer": "回答1", "status": "answered"})),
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
