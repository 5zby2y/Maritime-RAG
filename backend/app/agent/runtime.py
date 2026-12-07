"""One question: load history, run the agent, then persist the answer."""

import asyncio

from ..core.config import CONFIG_DIR
from ..core.exceptions import error_message
from ..infra.llm_client import DeepSeekClient, ModelProvider
from ..infra.mcp_client import MCPManager
from ..tools.native_tools import register_native_tools
from ..tools.registry import MCPToolAdapter, ToolRegistry
from .loop import AgentLoop


class AgentHarness:
    """单次问答运行时外壳：负责读取历史、管理 MCP 连接生命周期、装配工具/模型并落盘回答。"""

    def __init__(
        self,
        repository,
        config=CONFIG_DIR / "mcp.json",
        *,
        models=None,
        tools_factory=MCPManager,
        client_factory=DeepSeekClient,
    ):
        self.repository = repository
        self.config = config
        self.models = models if models is not None else ModelProvider()
        self.tools_factory = tools_factory
        self.client_factory = client_factory

    def prepare(self):
        """启动预热：校验 DeepSeek 本地配置是否可用。"""
        return self.models.prepare()

    async def answer(self, sid, question, *, options=None, on_event=None):
        """完整执行一轮问答；结果落盘后若清理 MCP 偶发异常，不会丢弃已保存的回答。"""
        # 延迟导入以规避 services.chat_service <-> agent.runtime 循环依赖
        from ..services.chat_service import answer_options

        options = answer_options(options)
        emit = on_event or (lambda _event: None)
        history = self.repository.history(sid)
        saved = False
        result = None
        try:
            async with self.tools_factory(self.config) as mcp_tools:
                tools = ToolRegistry()
                register_native_tools(tools)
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
                        thread_id=sid,
                    )
                    result = await agent.answer(question)
                    result["service_warnings"] = dict(mcp_tools.errors)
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
        return result
