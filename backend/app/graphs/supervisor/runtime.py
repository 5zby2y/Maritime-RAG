"""One question: load history, run or resume the agent, then persist the answer."""

from __future__ import annotations

import asyncio
import uuid

from ...core.exceptions import error_message
from ...core.settings import CONFIG_DIR
from ...domain.tools.native_tools import register_native_tools
from ...domain.tools.policy import ToolPolicyGuard
from ...domain.tools.registry import MCPToolAdapter, ToolRegistry
from ...domain.tools.shell_tool import reset_current_job_id, set_current_job_id
from ...infra.checkpointer import create_checkpointer
from ...infra.llm_client import DeepSeekClient, ModelProvider
from ...infra.mcp_client import MCPManager
from .graph import AgentLoop

_DEFAULT_CHECKPOINTER = object()


class AgentHarness:
    """单次问答运行时外壳：负责读取历史、管理 MCP 连接生命周期、装配工具/策略/模型并落盘回答。"""

    def __init__(
        self,
        repository,
        config=CONFIG_DIR / "mcp.json",
        *,
        models=None,
        tools_factory=MCPManager,
        client_factory=DeepSeekClient,
        checkpointer=_DEFAULT_CHECKPOINTER,
        policy_guard: ToolPolicyGuard | None = None,
    ):
        self.repository = repository
        self.config = config
        self.models = models if models is not None else ModelProvider()
        self.tools_factory = tools_factory
        self.client_factory = client_factory
        self.checkpointer = (
            create_checkpointer("auto")
            if checkpointer is _DEFAULT_CHECKPOINTER
            else checkpointer
        )
        self.policy_guard = policy_guard

    def prepare(self):
        """启动预热：校验 DeepSeek 本地配置是否可用。"""
        return self.models.prepare()

    async def answer(
        self,
        sid,
        question,
        *,
        options=None,
        on_event=None,
        job_id: str | None = None,
    ):
        """完整执行一轮问答；若触发高风险工具 HITL 审批则暂停并返回 awaiting_approval。"""
        # 延迟导入以规避 services.chat_service <-> agent.runtime 循环依赖
        from ...services.chat_service import answer_options

        options = answer_options(options)
        emit = on_event or (lambda _event: None)
        history = self.repository.history(sid)
        run_id = uuid.uuid4().hex
        effective_thread_id = f"{sid}:{job_id}" if job_id else str(sid)
        guard = (
            self.policy_guard
            if self.policy_guard is not None
            else ToolPolicyGuard.from_env()
        )
        saved = False
        result = None
        job_token = set_current_job_id(job_id or run_id)
        try:
            async with self.tools_factory(self.config) as mcp_tools:
                tools = ToolRegistry(policy_guard=guard)
                register_native_tools(tools, policy_guard=guard)
                mcp = MCPToolAdapter(tools, mcp_tools)
                client = self.client_factory(self.models.select(options))
                try:
                    agent = AgentLoop(
                        tools,
                        client,
                        history=history,
                        on_event=emit,
                        web_search=options["web_search"],
                        skills=options["skills"],
                        discover_tools=mcp.discover,
                        checkpointer=self.checkpointer,
                        thread_id=effective_thread_id,
                    )
                    result = await agent.answer(
                        question,
                        thread_id=effective_thread_id,
                        session_id=sid,
                        run_id=run_id,
                        tags=["maritime-rag", "chat-runtime"],
                        metadata={
                            "session_id": sid,
                            "run_id": run_id,
                            "job_id": job_id,
                            "web_search": options["web_search"],
                            "tool_role": guard.policy.role,
                        },
                    )
                    result["service_warnings"] = dict(mcp_tools.errors)
                    if result.get("status") == "awaiting_approval":
                        result.setdefault("thread_id", effective_thread_id)
                        return result
                    self.repository.append(sid, question, result)
                    saved = True
                    emit({"stage": "complete"})
                finally:
                    aclose = getattr(client, "aclose", None)
                    if callable(aclose):
                        await aclose()
        except asyncio.CancelledError:
            if not saved:
                raise
        except Exception as exc:
            if not saved:
                raise
            emit({"stage": "service_failed", "error": error_message(exc)})
        finally:
            reset_current_job_id(job_token)
        return result

    async def resume(
        self,
        sid,
        question,
        *,
        thread_id: str,
        approved: bool,
        reason: str = "",
        options=None,
        on_event=None,
        job_id: str | None = None,
    ):
        """恢复因 LangGraph interrupt() 暂停的高风险工具审批任务并落盘最终结果。"""
        from ...services.chat_service import answer_options

        options = answer_options(options)
        emit = on_event or (lambda _event: None)
        history = self.repository.history(sid)
        run_id = uuid.uuid4().hex
        guard = (
            self.policy_guard
            if self.policy_guard is not None
            else ToolPolicyGuard.from_env()
        )
        saved = False
        result = None
        job_token = set_current_job_id(job_id or run_id)
        try:
            async with self.tools_factory(self.config) as mcp_tools:
                tools = ToolRegistry(policy_guard=guard)
                register_native_tools(tools, policy_guard=guard)
                mcp = MCPToolAdapter(tools, mcp_tools)
                client = self.client_factory(self.models.select(options))
                try:
                    agent = AgentLoop(
                        tools,
                        client,
                        history=history,
                        on_event=emit,
                        web_search=options["web_search"],
                        skills=options["skills"],
                        discover_tools=mcp.discover,
                        checkpointer=self.checkpointer,
                        thread_id=thread_id,
                    )
                    result = await agent.resume(
                        thread_id=thread_id,
                        approved=approved,
                        reason=reason,
                        session_id=sid,
                        run_id=run_id,
                        tags=["maritime-rag", "chat-runtime", "hitl-resume"],
                        metadata={
                            "session_id": sid,
                            "run_id": run_id,
                            "job_id": job_id,
                            "approved": bool(approved),
                            "tool_role": guard.policy.role,
                        },
                    )
                    result["service_warnings"] = dict(mcp_tools.errors)
                    if result.get("status") == "awaiting_approval":
                        result.setdefault("thread_id", thread_id)
                        return result
                    self.repository.append(sid, question, result)
                    saved = True
                    emit({"stage": "complete"})
                finally:
                    aclose = getattr(client, "aclose", None)
                    if callable(aclose):
                        await aclose()
        except asyncio.CancelledError:
            if not saved:
                raise
        except Exception as exc:
            if not saved:
                raise
            emit({"stage": "service_failed", "error": error_message(exc)})
        finally:
            reset_current_job_id(job_token)
        return result
