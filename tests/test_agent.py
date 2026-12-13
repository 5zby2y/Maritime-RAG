from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from backend.app.agent.context import AgentContextManager
from backend.app.agent.executor import ToolExecutor
from backend.app.agent.loop import AgentLoop
from backend.app.agent.skills import SkillLoader


def test_writes_separate_parallel_reads_and_cards_follow_request_order():
    events = []

    class Tools:
        async def call(self, name, arguments):
            i = arguments["i"]
            events.append(("start", i))
            await asyncio.sleep(0)
            events.append(("end", i))
            return {"sources": [{"text": str(i)}]}

    calls = [{"name": "lookup", "id": f"c{i}", "arguments": {"i": i}} for i in range(4)]
    calls[2]["arguments"]["export_csv"] = "output.csv"
    ctx = AgentContextManager.create("test")
    evidence = []
    executor = ToolExecutor(Tools(), lambda *args, **kwargs: None, web_search=False)
    cards = asyncio.run(
        executor.execute(
            calls + [calls[0]], {"lookup"}, ctx, [], evidence, remaining_seconds=10
        )
    )
    assert events == [
        ("start", 0),
        ("start", 1),
        ("end", 0),
        ("end", 1),
        ("start", 2),
        ("end", 2),
        ("start", 3),
        ("end", 3),
    ]
    assert [key for key, _ in cards] == ["c0", "c1", "c2", "c3", "c0"]
    assert [e["text"] for e in evidence] == ["0", "1", "2", "3"]
    assert "重复" in cards[-1][1]["error"]
    assert ctx.consecutive_failures == 0


@pytest.mark.parametrize(("seconds", "expected"), [(0, []), (0.1, [0])])
def test_deadline_prevents_queued_reads_and_later_writes(
    monkeypatch, seconds, expected
):
    monkeypatch.setattr("backend.app.agent.executor.MAX_CONCURRENT_CALLS", 1)
    started = []
    running = []

    class Tools:
        async def call(self, name, arguments):
            started.append(arguments["i"])
            await asyncio.Event().wait()

    def event(stage, **details):
        if stage == "tool_running":
            running.append(details["arguments"]["i"])

    calls = [
        {"name": "lookup", "arguments": {"i": 0}},
        {"name": "lookup", "arguments": {"i": 1}},
        {"name": "lookup", "arguments": {"i": 2, "export_csv": "file.csv"}},
        {"name": "native__shell", "arguments": {"i": 3}},
    ]
    executor = ToolExecutor(Tools(), event, web_search=False)
    ctx = AgentContextManager.create("test")
    cards = asyncio.run(
        executor.execute(
            calls, {"lookup", "native__shell"}, ctx, [], [], remaining_seconds=seconds
        )
    )
    assert running == started == expected
    assert [key for key, _ in cards] == [f"call_{i}" for i in range(4)]
    assert all("超时" in card["error"] for _, card in cards)
    assert not ctx.readonly_called
    assert ctx.consecutive_failures == 1


def test_cancelling_tool_batch_propagates_to_caller():
    started = asyncio.Event()

    class Tools:
        async def call(self, name, arguments):
            started.set()
            await asyncio.Event().wait()

    async def cancel_running_batch():
        executor = ToolExecutor(Tools(), lambda *args, **kwargs: None, web_search=False)
        ctx = AgentContextManager.create("test")
        task = asyncio.create_task(
            executor.execute(
                [{"name": "lookup", "arguments": {}}],
                {"lookup"},
                ctx,
                [],
                [],
                remaining_seconds=10,
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not ctx.working_steps

    asyncio.run(cancel_running_batch())


def test_failed_lookup_can_be_retried_once_before_deduplication():
    from unittest.mock import AsyncMock

    tools = SimpleNamespace(
        call=AsyncMock(side_effect=[RuntimeError("failed"), {"ok": True}])
    )
    executor = ToolExecutor(tools, lambda *args, **kwargs: None, web_search=False)
    ctx = AgentContextManager.create("test")
    observations = []
    for _ in range(3):
        asyncio.run(
            executor.execute(
                [{"name": "lookup", "arguments": {}}],
                {"lookup"},
                ctx,
                observations,
                [],
                remaining_seconds=10,
            )
        )
    assert tools.call.await_count == 2
    assert ["error" in o for o in observations] == [True, False, True]


def test_compaction_does_not_reset_planning_limit(monkeypatch):
    from backend.app.agent import loop

    monkeypatch.setattr(loop, "MAX_PLANNER_ROUNDS", 3)
    ctx = AgentContextManager.create("test", compact_trigger_tokens=1, recent_window=1)
    rounds = []

    class Planner:
        def complete_with_tools(self, *args, **kwargs):
            if len(rounds) > 3:
                pytest.fail("Loop exceeded round limit")
            return {"tool_calls": [{"name": "lookup", "arguments": {"i": len(rounds)}}]}

    class Tools:
        async def call(self, name, arguments):
            return {"sources": [{"text": str(arguments["i"])}]}

    def on_event(event):
        if event["stage"] == "planning":
            rounds.append(event["round"])

    agent = AgentLoop(Tools(), Planner(), on_event=on_event)
    asyncio.run(
        agent._run_tool_loop(
            ctx,
            planner_prompt="test",
            extra_planner_ctx=None,
            catalog=[{"name": "lookup", "description": "", "input_schema": {}}],
            observations=[],
            evidence=[],
        )
    )
    assert ctx.compaction_count > 0
    assert ctx.compacted_memory["verified_facts"]
    assert rounds == [1, 2, 3]


def test_planning_errors_consume_the_round_limit(monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr("backend.app.agent.loop.MAX_PLANNER_ROUNDS", 2)
    events = []
    planner = Mock()
    planner.complete_with_tools.side_effect = ValueError("retry")
    planner.complete_json.return_value = {"data": {"answer": "no progress"}}
    agent = AgentLoop(Mock(catalog=list), planner, on_event=events.append)
    asyncio.run(agent.answer("plan"))
    assert [e["round"] for e in events if e["stage"] == "planning"] == [1, 2]
    assert planner.complete_with_tools.call_count == 2


def test_long_sources_keep_one_id_across_rounds():
    from backend.app.agent.observations import append_evidence

    evidence = []
    source = {"url": "a", "text": "x" * 19000}
    append_evidence(evidence, [source], "search")
    append_evidence(evidence, [{"text": "b" * 15000}, {"text": "c" * 15000}], "search")
    assert not append_evidence(evidence, [source], "search")
    assert len(evidence) == 3


@pytest.fixture(autouse=True)
def offline_catalog(monkeypatch):
    monkeypatch.setattr("backend.app.agent.loop.list_local_knowledge_documents", list)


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
    ctx = AgentContextManager.create(
        "长任务测试", compact_trigger_tokens=10, recent_window=2
    )
    for t in range(4):
        card = ctx.record_step(
            "ais__query", {"i": t}, output={"ok": t}, track_failure=False
        )
        ctx.append_tool_turn(
            "",
            [
                {
                    "id": f"call_{t}",
                    "type": "function",
                    "function": {"name": "ais__query", "arguments": "{}"},
                }
            ],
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


def test_skills_loader_handles_utf8_boundary_truncation(tmp_path):
    skill_dir = tmp_path / "cjk-skill"
    skill_dir.mkdir()
    # Header + CJK text pushing past 8192 bytes so byte 8192 splits a 3-byte UTF-8 char
    header = "---\nname: cjk-skill\ndescription: 中文技能描述\n---\n"
    pad_needed = 8190 - len(header.encode("utf-8"))
    body = "a" * pad_needed + "海事测试" * 20
    (skill_dir / "SKILL.md").write_text(header + body, encoding="utf-8")

    found = SkillLoader(tmp_path).discover()
    assert len(found) == 1
    assert found[0].name == "cjk-skill"
