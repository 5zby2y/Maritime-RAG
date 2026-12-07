"""Automated tests for the LangChain + LangGraph refactored Maritime-RAG Agent."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

from backend.app.agent.graph import MaritimeLangGraphAgent
from backend.app.agent.loop import AgentLoop
from backend.app.infra.llm_client import (
    DeepSeekClient,
    DeepSeekConfig,
    to_langchain_messages,
)
from backend.app.tools.registry import ToolRegistry, ToolSpec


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
