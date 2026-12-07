"""Automated tests for the LangChain + LangGraph refactored Maritime-RAG Agent."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from backend.app.agent.context import AgentContextManager
from backend.app.agent.graph import MaritimeLangGraphAgent
from backend.app.agent.loop import AgentLoop
from backend.app.infra.llm_client import (
    DeepSeekClient,
    DeepSeekConfig,
    to_langchain_messages,
)
from backend.app.rag.comparison import (
    _llm_rerank,
    _plan_comparison_queries,
    _rerank_comparison_candidates,
    retrieve_evidence,
)
from backend.app.rag.writer import AnswerWriter
from backend.app.tools.ais_mcp import server as ais_mcp_server
from backend.app.tools.registry import ToolRegistry, ToolSpec, tool_sources


class SearchArgs(BaseModel):
    query: str


class ShellArgsMock(BaseModel):
    command: str


class FakeAsyncClient:
    """Async LangChain-shaped fake LLM client for deterministic LangGraph tests."""

    def __init__(self, *, thinking: bool = False, tool_turns=None, json_replies=None):
        self.config = SimpleNamespace(model="deepseek-v4-pro", thinking=thinking)
        self.tool_turns = list(tool_turns or [])
        self.json_replies = list(json_replies or [])
        self.tool_invocations: list[tuple[list, list]] = []
        self.json_invocations: list[tuple[str, dict]] = []

    async def ainvoke_with_tools(self, messages, tools, *, thinking: bool = False):
        self.tool_invocations.append((messages, tools))
        if not self.tool_turns:
            return {"content": "默认回答", "tool_calls": [], "raw_tool_calls": [], "usage": {}}
        return self.tool_turns.pop(0)

    async def ainvoke_json(self, system: str, inputs: dict, *, thinking=None):
        self.json_invocations.append((system, inputs))
        if not self.json_replies:
            return {"data": {"answer": "通用回复"}}
        return self.json_replies.pop(0)

    async def ainvoke_planning_json(self, system: str, inputs: dict):
        return await self.ainvoke_json(system, inputs, thinking=False)


def _make_registry(*, slow_log: list[str] | None = None, fail_once: dict | None = None):
    registry = ToolRegistry()

    async def search_handler(args: SearchArgs):
        if slow_log is not None:
            slow_log.append(f"start:{args.query}")
            await asyncio.sleep(0.05)
            slow_log.append(f"end:{args.query}")
        if fail_once is not None and not fail_once.get("done"):
            fail_once["done"] = True
            raise RuntimeError("瞬时检索超时")
        return {
            "sources": [
                {
                    "text": f"Rule 9: A vessel proceeding along the course of a narrow channel shall keep as near to the outer limit as is safe ({args.query}).",
                    "source_file": "COLREGs.pdf",
                    "title": "COLREGs",
                    "pages": [9],
                }
            ]
        }

    async def shell_handler(args: ShellArgsMock):
        if slow_log is not None:
            slow_log.append(f"start:shell:{args.command}")
            await asyncio.sleep(0.03)
            slow_log.append(f"end:shell:{args.command}")
        return {"exit_code": 0, "stdout": f"ran {args.command}", "stderr": "", "artifacts": []}

    async def web_handler(args: dict):
        return {"sources": [{"text": "web content", "url": "https://example.com", "source_type": "webpage"}]}

    registry.register(
        ToolSpec(
            name="native__knowledge_search",
            description="Search maritime rules",
            arguments=SearchArgs,
            handler=search_handler,
            source="native",
        )
    )
    registry.register(
        ToolSpec(
            name="native__shell",
            description="Run shell",
            arguments=ShellArgsMock,
            handler=shell_handler,
            source="native",
        )
    )
    registry.register(
        ToolSpec(
            name="deepseek__web_search",
            description="Web search",
            schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            handler=web_handler,
            source="mcp",
        )
    )
    return registry


def test_graph_compiles_and_exports_mermaid():
    agent = MaritimeLangGraphAgent(
        _make_registry(),
        FakeAsyncClient(),
        list_documents=lambda: [],
    )
    mermaid = agent.mermaid_diagram()
    for node in (
        "load_skills_and_route",
        "direct_reply",
        "discover_context",
        "guard_and_compact",
        "plan_step",
        "execute_tools",
        "synthesize",
    ):
        assert node in mermaid


def test_langchain_tool_binding_and_message_conversion():
    registry = _make_registry()
    lc_tools = registry.as_langchain_tools(allowed_names={"native__knowledge_search", "deepseek__web_search"})
    assert {t.name for t in lc_tools} == {"native__knowledge_search", "deepseek__web_search"}

    client = DeepSeekClient(DeepSeekConfig(api_key="sk-test-placeholder", model="deepseek-v4-pro"))
    model = client.as_chat_model(thinking=False, json_mode=False)
    bound = model.bind_tools(lc_tools, tool_choice="auto")
    assert bound is not None

    msgs = to_langchain_messages(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "native__knowledge_search", "arguments": '{"query":"Rule 9"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"ok":true}'},
        ]
    )
    assert isinstance(msgs[0], SystemMessage)
    assert isinstance(msgs[1], HumanMessage)
    assert isinstance(msgs[2], AIMessage) and msgs[2].tool_calls[0]["id"] == "call_1"
    assert isinstance(msgs[3], ToolMessage) and msgs[3].tool_call_id == "call_1"


def test_greeting_shortcut_skips_tools():
    client = FakeAsyncClient(json_replies=[{"data": {"answer": "你好！请问有什么海事问题需要协助？"}}])
    agent = AgentLoop(_make_registry(), client, web_search=False)
    res = asyncio.run(agent.answer("你好"))
    assert res["route"] == "direct"
    assert res["answer_mode"] == "general_knowledge"
    assert res["context_stats"]["orchestrator"] == "langgraph"
    assert client.tool_invocations == []


def test_parallel_readonly_vs_serial_shell_and_citation_validation():
    log: list[str] = []
    registry = _make_registry(slow_log=log)
    client = FakeAsyncClient(
        tool_turns=[
            {
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "native__knowledge_search", "arguments": {"query": "q1"}},
                    {"id": "c2", "name": "native__knowledge_search", "arguments": {"query": "q2"}},
                ],
                "raw_tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "native__knowledge_search", "arguments": '{"query":"q1"}'}},
                    {"id": "c2", "type": "function", "function": {"name": "native__knowledge_search", "arguments": '{"query":"q2"}'}},
                ],
                "usage": {"prompt_tokens": 1200, "prompt_cache_hit_tokens": 900},
            },
            {"content": "done", "tool_calls": [], "raw_tool_calls": [], "usage": {"prompt_tokens": 1500}},
        ],
        json_replies=[
            {
                "data": {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "狭水道航行应尽量靠外缘行驶。",
                            "citations": ["S1"],
                            "support": [
                                {
                                    "source": "S1",
                                    "quote": "Rule 9: A vessel proceeding along the course of a narrow channel shall keep as near to the outer limit as is safe (q1).",
                                }
                            ],
                        }
                    ],
                    "limitations": "",
                }
            }
        ],
    )
    agent = MaritimeLangGraphAgent(registry, client, web_search=False, list_documents=lambda: [])
    res = asyncio.run(agent.answer("狭水道第9条有什么规定？"))
    # Both read-only searches started before either ended -> true concurrency.
    assert log[:2] == ["start:q1", "start:q2"]
    assert res["validation"] == "passed"
    assert res["answer_mode"] == "evidence"
    assert len(res["citations"]) == 1
    # Verify web tool was excluded from bound tools when web_search=False.
    bound_names = {t.name for t in client.tool_invocations[0][1]}
    assert "deepseek__web_search" not in bound_names

    # Now verify batch containing native__shell runs strictly serially.
    serial_log: list[str] = []
    registry2 = _make_registry(slow_log=serial_log)
    client2 = FakeAsyncClient(
        tool_turns=[
            {
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "native__knowledge_search", "arguments": {"query": "q1"}},
                    {"id": "c2", "name": "native__shell", "arguments": {"command": "echo hi"}},
                ],
                "raw_tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "native__knowledge_search", "arguments": '{"query":"q1"}'}},
                    {"id": "c2", "type": "function", "function": {"name": "native__shell", "arguments": '{"command":"echo hi"}'}},
                ],
                "usage": {},
            },
            {"content": "脚本执行完成", "tool_calls": [], "raw_tool_calls": [], "usage": {}},
        ]
    )
    agent2 = MaritimeLangGraphAgent(registry2, client2, web_search=False, list_documents=lambda: [])
    res2 = asyncio.run(agent2.answer("执行脚本"))
    assert serial_log == ["start:q1", "end:q1", "start:shell:echo hi", "end:shell:echo hi"]
    assert res2["route"] == "agent_execution"
    assert res2["answer"] == "脚本执行完成"


def test_transient_error_is_retryable_and_thinking_forwards_local_docs():
    fail_state = {"done": False}
    registry = _make_registry(fail_once=fail_state)
    client = FakeAsyncClient(
        thinking=True,
        tool_turns=[
            {
                "content": "",
                "tool_calls": [{"id": "c1", "name": "native__knowledge_search", "arguments": {"query": "retry_me"}}],
                "raw_tool_calls": [{"id": "c1", "type": "function", "function": {"name": "native__knowledge_search", "arguments": '{"query":"retry_me"}'}}],
                "usage": {},
            },
            {
                "content": "",
                "tool_calls": [{"id": "c2", "name": "native__knowledge_search", "arguments": {"query": "retry_me"}}],
                "raw_tool_calls": [{"id": "c2", "type": "function", "function": {"name": "native__knowledge_search", "arguments": '{"query":"retry_me"}'}}],
                "usage": {},
            },
            {"content": "planner reply", "tool_calls": [], "raw_tool_calls": [], "usage": {}},
        ],
        json_replies=[
            {"data": {"status": "insufficient", "claims": [], "limitations": "证据不足"}},
            {"data": {"answer": "已结合本地文档清单作答"}},
        ],
    )
    agent = MaritimeLangGraphAgent(
        registry,
        client,
        web_search=False,
        list_documents=lambda: [{"source_file": "COLREGs.pdf", "title": "COLREGs"}],
    )
    res = asyncio.run(agent.answer("测试重试与深度思考"))
    assert fail_state["done"] is True
    # First call failed, second call with SAME arguments succeeded (not blocked by dedup!).
    assert "瞬时检索超时" in res["tool_calls"][0]["error"]
    assert res["tool_calls"][1]["sources"] == 1
    # Insufficient evidence must NOT be marked evidence-grounded and must clear citations.
    assert res["status"] == "insufficient"
    assert res["validation"] == "insufficient"
    assert res["citations"] == []
    # Fallback writer.reply received local_knowledge_documents.
    assert client.json_invocations[-1][1]["local_knowledge_documents"] == ["COLREGs.pdf"]


def test_deepseek_client_wire_protocol_invalid_tool_calls_and_cross_loop():
    captured_bodies: list[dict] = []
    responses = [
        # 1) Tool call with broken JSON + cache hit tokens -> AIMessage.invalid_tool_calls
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "deepseek-v4-pro",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_bad_json",
                                "type": "function",
                                "function": {
                                    "name": "native__knowledge_search",
                                    "arguments": "{broken",
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 50,
                "total_tokens": 1050,
                "prompt_cache_hit_tokens": 800,
            },
        },
        # 2) Non-dict JSON tool arguments -> PydanticValidationError classified as invalid format RuntimeError
        {
            "id": "chatcmpl-2",
            "object": "chat.completion",
            "created": 1700000001,
            "model": "deepseek-v4-pro",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_list_args",
                                "type": "function",
                                "function": {
                                    "name": "native__knowledge_search",
                                    "arguments": '["not", "a", "dict"]',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135},
        },
        # 3) JSON mode response with thinking=True (verifies thinking_max_tokens in extra_body)
        {
            "id": "chatcmpl-3",
            "object": "chat.completion",
            "created": 1700000002,
            "model": "deepseek-v4-pro",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": '{"answer":"ok"}'},
                }
            ],
            "usage": {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        return httpx.Response(200, json=responses.pop(0))

    async def run_wire_check():
        transport = httpx.MockTransport(handler)
        async_http = httpx.AsyncClient(transport=transport)
        client = DeepSeekClient(
            DeepSeekConfig(
                api_key="sk-test-wire",
                model="deepseek-v4-pro",
                max_tokens=4096,
                thinking_max_tokens=16384,
            ),
            http_async_client=async_http,
        )
        registry = _make_registry()
        lc_tools = registry.as_langchain_tools(allowed_names={"native__knowledge_search"})
        turn = await client.ainvoke_with_tools(
            [{"role": "user", "content": "查避碰规则"}],
            lc_tools,
            thinking=False,
        )
        with pytest.raises(RuntimeError, match="DeepSeek 工具调用返回格式无效"):
            await client.ainvoke_with_tools(
                [{"role": "user", "content": "查避碰规则2"}],
                lc_tools,
                thinking=False,
            )
        json_res = await client.ainvoke_json("sys", {"q": 1}, thinking=True)
        await client.aclose()
        assert async_http.is_closed
        return turn, json_res

    turn, json_res = asyncio.run(run_wire_check())
    # Wire payload assertions: max_tokens sent, max_completion_tokens absent!
    assert captured_bodies[0]["max_tokens"] == 4096
    assert "max_completion_tokens" not in captured_bodies[0]
    assert captured_bodies[0]["thinking"] == {"type": "disabled"}
    assert captured_bodies[2]["max_tokens"] == 16384
    assert "max_completion_tokens" not in captured_bodies[2]
    assert captured_bodies[2]["thinking"] == {"type": "enabled"}
    assert captured_bodies[2]["response_format"] == {"type": "json_object"}
    assert json_res["data"] == {"answer": "ok"}

    # Cache hit tokens parsed and malformed JSON invalid_tool_calls preserved (never silently dropped).
    assert turn["usage"]["prompt_cache_hit_tokens"] == 800
    assert len(turn["tool_calls"]) == 1
    assert len(turn["invalid_tool_calls"]) == 1
    assert turn["tool_calls"][0].get("invalid_error")

    # to_langchain_messages parses string arguments in `name` branch cleanly.
    lc_msgs = to_langchain_messages(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c9", "name": "native__knowledge_search", "arguments": '{"query":"SOLAS"}'}
                ],
            }
        ]
    )
    assert isinstance(lc_msgs[0], AIMessage)
    assert lc_msgs[0].tool_calls[0]["args"] == {"query": "SOLAS"}

    # Cross-asyncio.run() isolation: distinct ChatOpenAI per event loop, no closed-loop error.
    shared_client = DeepSeekClient(DeepSeekConfig(api_key="sk-test-loop"))
    m1 = asyncio.run(_get_model_in_loop(shared_client))
    m2 = asyncio.run(_get_model_in_loop(shared_client))
    assert m1 is not m2
    asyncio.run(shared_client.aclose())
    assert shared_client._models == {}

    # Narrow exception wrapping: network errors become RuntimeError, programming errors propagate.
    def failing_transport(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network down", request=request)

    async def run_network_error():
        net_http = httpx.AsyncClient(transport=httpx.MockTransport(failing_transport))
        net_client = DeepSeekClient(
            DeepSeekConfig(api_key="sk-test-err"),
            http_async_client=net_http,
        )
        try:
            with pytest.raises(RuntimeError, match="DeepSeek 请求失败或超时"):
                await net_client.ainvoke_json("sys", {"a": 1})
        finally:
            await net_client.aclose()

    asyncio.run(run_network_error())


async def _get_model_in_loop(client: DeepSeekClient):
    model = client.as_chat_model(thinking=False, json_mode=False)
    assert model is client.as_chat_model(thinking=False, json_mode=False)
    return model


def test_invalid_tool_calls_trigger_self_correction_not_silent_exit():
    registry = _make_registry()
    client = FakeAsyncClient(
        tool_turns=[
            {
                "content": "",
                "tool_calls": [],
                "raw_tool_calls": [],
                "invalid_tool_calls": [
                    {
                        "id": "bad_1",
                        "name": "native__knowledge_search",
                        "args": "{broken",
                        "error": "JSON decode error",
                    }
                ],
                "usage": {"prompt_tokens": 500, "prompt_cache_hit_tokens": 250},
            },
            {
                "content": "",
                "tool_calls": [
                    {"id": "good_2", "name": "native__knowledge_search", "arguments": {"query": "Rule 9"}}
                ],
                "raw_tool_calls": [
                    {
                        "id": "good_2",
                        "type": "function",
                        "function": {"name": "native__knowledge_search", "arguments": '{"query":"Rule 9"}'},
                    }
                ],
                "usage": {"prompt_tokens": 700, "prompt_cache_hit_tokens": 500},
            },
            {
                "content": "完成",
                "tool_calls": [],
                "raw_tool_calls": [],
                "usage": {"prompt_tokens": 900, "prompt_cache_hit_tokens": 700},
            },
        ],
        json_replies=[
            {
                "data": {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "狭水道航行应尽量靠外缘行驶。",
                            "citations": ["S1"],
                            "support": [
                                {
                                    "source": "S1",
                                    "quote": "Rule 9: A vessel proceeding along the course of a narrow channel shall keep as near to the outer limit as is safe (Rule 9).",
                                }
                            ],
                        }
                    ],
                    "limitations": "",
                }
            }
        ],
    )
    agent = MaritimeLangGraphAgent(registry, client, web_search=False, list_documents=lambda: [])
    res = asyncio.run(agent.answer("狭水道第9条是什么？"))
    assert "工具调用参数解析失败" in res["tool_calls"][0]["error"]
    assert res["tool_calls"][1]["sources"] == 1
    assert res["validation"] == "passed"
    assert res["context_stats"]["prompt_tokens"] == 2100
    assert res["context_stats"]["cache_hit_tokens"] == 1450
    assert res["context_stats"]["cache_hit_rate"] == round(1450 / 2100, 4)


def test_concurrent_same_instance_isolation_and_memory_saver_checkpoint():
    registry = ToolRegistry()

    async def delayed_search(args: SearchArgs):
        await asyncio.sleep(0.04 if "A" in args.query else 0.01)
        return {
            "sources": [
                {
                    "text": f"Evidence for {args.query}: verified maritime clause.",
                    "source_file": f"{args.query}.pdf",
                    "title": args.query,
                    "pages": [1],
                }
            ]
        }

    registry.register(
        ToolSpec(
            name="native__knowledge_search",
            description="Search",
            arguments=SearchArgs,
            handler=delayed_search,
            source="native",
        )
    )

    class RoutingClient:
        config = SimpleNamespace(model="deepseek-v4-pro", thinking=False)

        async def ainvoke_with_tools(self, messages, tools, *, thinking=False):
            has_tool_msg = any(isinstance(m, ToolMessage) for m in messages)
            user_text = next(m.content for m in messages if isinstance(m, HumanMessage))
            tag = "TOPIC_A" if "TOPIC_A" in user_text else "TOPIC_B"
            if not has_tool_msg:
                await asyncio.sleep(0.02 if tag == "TOPIC_A" else 0.0)
                return {
                    "content": "",
                    "tool_calls": [
                        {"id": f"c_{tag}", "name": "native__knowledge_search", "arguments": {"query": tag}}
                    ],
                    "raw_tool_calls": [],
                    "usage": {"prompt_tokens": 100, "prompt_cache_hit_tokens": 50},
                }
            return {"content": f"done {tag}", "tool_calls": [], "raw_tool_calls": [], "usage": {"prompt_tokens": 150}}

        async def ainvoke_json(self, system: str, inputs: dict, *, thinking=None):
            q = inputs["question"]
            tag = "TOPIC_A" if "TOPIC_A" in q else "TOPIC_B"
            return {
                "data": {
                    "status": "answered",
                    "claims": [
                        {
                            "text": f"{tag} 已核实。",
                            "citations": ["S1"],
                            "support": [
                                {
                                    "source": "S1",
                                    "quote": f"Evidence for {tag}: verified maritime clause.",
                                }
                            ],
                        }
                    ],
                    "limitations": "",
                }
            }

    # 1) Same instance concurrent execution has zero cross-request contamination.
    agent = MaritimeLangGraphAgent(registry, RoutingClient(), web_search=False, list_documents=lambda: [])

    async def run_concurrent():
        return await asyncio.gather(
            agent.answer("请查 TOPIC_A"),
            agent.answer("请查 TOPIC_B"),
        )

    res_a, res_b = asyncio.run(run_concurrent())
    assert "TOPIC_A" in res_a["answer"] and "TOPIC_B" not in res_a["answer"]
    assert "TOPIC_B" in res_b["answer"] and "TOPIC_A" not in res_b["answer"]
    assert res_a["evidence"][0]["title"] == "TOPIC_A"
    assert res_b["evidence"][0]["title"] == "TOPIC_B"

    # 2) Explicit MemorySaver + thread_id preserves full state snapshot via graph.get_state().
    saver = MemorySaver()
    ckpt_agent = MaritimeLangGraphAgent(
        registry,
        RoutingClient(),
        web_search=False,
        list_documents=lambda: [],
        checkpointer=saver,
        thread_id="session-42",
    )
    res_ckpt = asyncio.run(ckpt_agent.answer("请查 TOPIC_A"))
    snapshot = ckpt_agent.graph.get_state({"configurable": {"thread_id": "session-42"}})
    assert snapshot.values["final_result"]["answer"] == res_ckpt["answer"]
    assert snapshot.values["context_state"]["step_count"] == 1
    assert snapshot.values["context_state"]["total_prompt_tokens"] == 250
    assert snapshot.values["context_state"]["total_cache_hit_tokens"] == 50


def test_compaction_deterministic_fallback_and_loop_guard_stagnation():
    # 1) Rolling compaction + deterministic merge fallback + to_state/from_state roundtrip
    ctx = AgentContextManager.create(
        "长任务测试", compact_trigger_tokens=10, recent_window=2
    )
    for i in range(4):
        card = ctx.record_step(
            "native__knowledge_search",
            {"query": f"q{i}"},
            sources=[{"id": f"S{i + 1}", "title": "doc", "text": "body text " * 20}],
        )
        ctx.append_tool_turn(
            "",
            [
                {
                    "id": f"c{i}",
                    "type": "function",
                    "function": {"name": "native__knowledge_search", "arguments": f'{{"query":"q{i}"}}'},
                }
            ],
            [(f"c{i}", card)],
        )

    class BrokenCompactor:
        async def ainvoke_planning_json(self, system, inputs):
            raise RuntimeError("compactor timeout")

    compacted = asyncio.run(ctx.maybe_compact(BrokenCompactor(), []))
    assert compacted is True
    assert ctx.compaction_count == 1
    assert ctx.compacted_memory is not None
    assert len(ctx.working_steps) == 2
    assert len(ctx.tool_turns) == 2

    restored = AgentContextManager.from_state(ctx.to_state())
    assert restored.compaction_count == 1
    assert restored.compacted_memory == ctx.compacted_memory
    assert restored.step_count == ctx.step_count

    # 2) Five consecutive tool failures trigger loop_guard halt cleanly.
    registry = _make_registry()
    events: list[dict] = []
    failing_turns = [
        {
            "content": "",
            "tool_calls": [{"id": f"bad_{i}", "name": "nonexistent_tool", "arguments": {"x": i}}],
            "raw_tool_calls": [],
            "usage": {},
        }
        for i in range(6)
    ]
    client = FakeAsyncClient(
        tool_turns=failing_turns,
        json_replies=[{"data": {"answer": "连续失败后已停止并整理结果。"}}],
    )
    agent = MaritimeLangGraphAgent(
        registry,
        client,
        web_search=False,
        list_documents=lambda: [],
        on_event=events.append,
    )
    res = asyncio.run(agent.answer("触发熔断测试"))
    assert any(e["stage"] == "loop_guard" for e in events)
    assert res["context_stats"]["total_steps"] == 5
    assert "连续多次调用失败" in res["tool_calls"][-1]["assessment"]
    assert res["answer"] == "连续失败后已停止并整理结果。"


def test_writer_quote_repair_runtime_fallback_and_reply_sanitization():
    evidence = [
        {
            "id": "S1",
            "title": "COLREGs",
            "text": "Rule 15: When two power-driven vessels are crossing so as to involve risk of collision, the vessel which has the other on her own starboard side shall keep out of the way.",
        }
    ]
    # 1) First draft paraphrased quote -> second repair uses quote_index=0 -> passes validation
    client = FakeAsyncClient(
        json_replies=[
            {
                "data": {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "交叉相遇时，他船在本船右舷的机动船应让路。",
                            "citations": ["S1"],
                            "support": [{"source": "S1", "quote": "paraphrased invalid quote"}],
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
                            "text": "交叉相遇时，他船在本船右舷的机动船应让路。",
                            "citations": ["S1"],
                            "support": [{"source": "S1", "quote_index": 0}],
                        }
                    ],
                    "limitations": "",
                }
            },
        ]
    )
    writer = AnswerWriter(client, history=[], on_event=lambda *_a, **_kw: None)
    produced, errors = asyncio.run(writer.generate("交叉相遇谁让路？", evidence))
    assert produced is not None
    assert len(errors) == 1
    data, ids = produced
    assert ids == ["S1"]
    assert "starboard side" in data["claims"][0]["support"][0]["quote"]

    # 2) Repair raising RuntimeError degrades cleanly instead of crashing.
    class FailingRepairClient(FakeAsyncClient):
        async def ainvoke_json(self, system: str, inputs: dict, *, thinking=None):
            if "repair_instruction" in inputs:
                raise RuntimeError("DeepSeek HTTP 500")
            return await super().ainvoke_json(system, inputs, thinking=thinking)

    repair_fail_client = FailingRepairClient(
        json_replies=[
            {
                "data": {
                    "status": "answered",
                    "claims": [
                        {
                            "text": "结论",
                            "citations": ["S1"],
                            "support": [{"source": "S1", "quote": "wrong quote"}],
                        }
                    ],
                    "limitations": "",
                }
            }
        ]
    )
    writer2 = AnswerWriter(repair_fail_client, history=[], on_event=lambda *_a, **_kw: None)
    produced2, errors2 = asyncio.run(writer2.generate("问题", evidence))
    assert produced2 is None
    assert any("DeepSeek HTTP 500" in err for err in errors2)

    # 3) Fallback reply strips [S1] safely and omits `id` from evidence_excerpts.
    reply_client = FakeAsyncClient(
        json_replies=[{"data": {"answer": "他船在右舷时本船应让路 [S1]。\n请参考规则第 15 条 [S2]。"}}]
    )
    writer3 = AnswerWriter(reply_client, history=[], on_event=lambda *_a, **_kw: None)
    rep = asyncio.run(writer3.reply("交叉相遇", evidence=evidence))
    assert "[S1]" not in rep["answer"] and "[S2]" not in rep["answer"]
    assert "\n" in rep["answer"]
    assert "id" not in reply_client.json_invocations[0][1]["evidence_excerpts"][0]


def test_real_ais_mcp_schema_binding_deterministic_sorting_and_tool_sources():
    tools = asyncio.run(ais_mcp_server.list_tools())
    registry = ToolRegistry()
    # Register in reverse order to verify deterministic alphabetical sorting.
    for tool in reversed(tools):
        registry.register(
            ToolSpec(
                name=f"ais__{tool.name}",
                description=tool.description or "",
                schema=tool.input_schema,
                handler=lambda args: args,
                source="mcp",
            )
        )

    catalog_names = [item["name"] for item in registry.catalog()]
    lc_tools = registry.as_langchain_tools()
    lc_names = [t.name for t in lc_tools]
    assert catalog_names == sorted(catalog_names)
    assert lc_names == catalog_names

    client = DeepSeekClient(DeepSeekConfig(api_key="sk-test-ais"))
    bound = client.as_chat_model().bind_tools(lc_tools, tool_choice="auto")
    bound_by_name = {
        item["function"]["name"]: item["function"]["parameters"]
        for item in bound.kwargs["tools"]
    }
    assert bound_by_name["ais__list_datasets"]["properties"] == {}
    assert "anyOf" in bound_by_name["ais__get_vessel_track"]["properties"]["start_time"]
    asyncio.run(client.aclose())

    # tool_sources ignores non-dict entries safely.
    sources = tool_sources({"sources": ["not_a_dict", 123, {"text": "valid"}]}, "native__knowledge_search")
    assert sources == [{"text": "valid"}]

    # Truncated planner reply (finish_reason='length') does NOT bypass writer.reply().
    trunc_client = FakeAsyncClient(
        tool_turns=[
            {
                "content": "半截截断回答...",
                "tool_calls": [],
                "raw_tool_calls": [],
                "finish_reason": "length",
                "usage": {},
            }
        ],
        json_replies=[{"data": {"answer": "完整重新生成的回答"}}],
    )
    agent = MaritimeLangGraphAgent(_make_registry(), trunc_client, web_search=False, list_documents=lambda: [])
    res = asyncio.run(agent.answer("解释国际避碰规则"))
    assert res["answer"] == "完整重新生成的回答"


def test_comparison_section_path_none_and_runtime_error_degradation():
    class FailingFastClient:
        def complete_planning_json(self, system, inputs):
            raise RuntimeError("DeepSeek timeout")

    class DummyCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, *args):
            pass

        def fetchall(self):
            return [
                {"source_file": "A.pdf", "title": "A"},
                {"source_file": "B.pdf", "title": "B"},
            ]

    class DummyConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def cursor(self, row_factory=None):
            return DummyCursor()

    class DummyEngine:
        def __init__(self):
            self.calls: list[int] = []
            self.config = SimpleNamespace(connect=lambda: DummyConn())

        def search(self, question, **options):
            top_k = options.get("top_k", 5)
            self.calls.append(top_k)
            return {
                "run_id": "run-1",
                "results": [
                    {
                        "chunk_id": f"c{i}",
                        "source_file": "A.pdf",
                        "section_path": None,
                        "text": f"content {i}",
                        "rank": i,
                    }
                    for i in range(1, top_k + 1)
                ],
            }

    # 1) _llm_rerank degrades cleanly on RuntimeError.
    rows = [
        {"source_file": "A.pdf", "section_path": None, "text": f"t{i}", "rank": i}
        for i in range(1, 5)
    ]
    reranked, changed = _llm_rerank(FailingFastClient(), "q", rows, 2)
    assert changed is False and len(reranked) == 2

    # 2) _plan_comparison_queries degrades cleanly on RuntimeError.
    engine = DummyEngine()
    assert _plan_comparison_queries(engine, FailingFastClient(), "对比 A 和 B", "run-1") is None

    # 3) _rerank_comparison_candidates tolerates section_path=None & degrades on RuntimeError.
    candidates = {
        "c1": {"row": {"source_file": "A.pdf", "section_path": None, "text": "a"}},
        "c2": {"row": {"source_file": "B.pdf", "section_path": None, "text": "b"}},
    }
    ordered, ok = _rerank_comparison_candidates(
        FailingFastClient(),
        "对比 A 和 B",
        candidates,
        ["c1", "c2"],
        [{"source_file": "A.pdf", "query": "a"}, {"source_file": "B.pdf", "query": "b"}],
        2,
    )
    assert ok is False and ordered == ["c1", "c2"]

    # 4) comparison=True + rerank=True when planner returns None expands candidates before reranking.
    class EmptyPlanThenRerankClient:
        def complete_planning_json(self, system, inputs):
            if "documents" in inputs:
                return {"data": {"queries": []}}
            return {"data": {"ids": ["C2", "C1"]}}

    engine2 = DummyEngine()
    out = retrieve_evidence(
        engine2,
        "比较 COLREGs 和 SOLAS 的区别",
        EmptyPlanThenRerankClient(),
        rerank=True,
        rerank_candidates=6,
        top_k=2,
    )
    assert engine2.calls == [2, 6]
    assert out["reranked"] is True
    assert [r["chunk_id"] for r in out["results"]] == ["c2", "c1"]
