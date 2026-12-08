"""In-process LangChain StructuredTool factory for DeepSeek web search and page fetch."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any

from langchain_core.tools import StructuredTool
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from ...infra.deepseek_web import DeepSeekWeb
from .policy import ToolMetadata, wrap_untrusted_output

server = MCPServer("DeepSeek web tools")
mcp = server


@server.tool()
def web_search(query: str, limit: int = 3) -> dict:
    """使用 DeepSeek 搜索网页；返回摘要和链接，须读取网页正文后才可据此核实事实。limit为1到10。"""
    try:
        return DeepSeekWeb().search(query, limit)
    except (ValueError, RuntimeError) as exc:
        raise ToolError(str(exc)) from None


@server.tool()
def web_fetch(urls: list[str]) -> dict:
    """使用 DeepSeek 读取1到3个 HTTP/HTTPS 网页，返回标题、URL和正文。"""
    try:
        return DeepSeekWeb().fetch(urls)
    except (ValueError, RuntimeError) as exc:
        raise ToolError(str(exc)) from None

WEB_TOOL_METADATA = ToolMetadata(
    risk_level="medium",
    required_roles=(),
    requires_hitl=False,
    retry_safe=True,
    queue_timeout_s=5.0,
    exec_timeout_s=30.0,
    max_concurrency_per_service=4,
    read_only=True,
    service="deepseek_web",
    untrusted_output=True,
    data_type="web_content",
)


class WebSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, description="联网检索关键词")
    limit: int = Field(default=3, ge=1, le=10, description="返回结果数量（1-10）")


class WebFetchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    urls: list[str] = Field(min_length=1, max_length=3, description="待抓取的 1-3 个 HTTP/HTTPS URL")


async def _call_client(fn: Any, *args: Any, **kwargs: Any) -> Any:
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    result = await asyncio.to_thread(fn, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def _fence_web_sources(payload: Any, *, source_name: str) -> Any:
    if not isinstance(payload, dict) or not isinstance(payload.get("sources"), list):
        return payload
    fenced_sources = []
    for item in payload["sources"]:
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            fenced = dict(item)
            fenced["text"] = wrap_untrusted_output(
                item["text"],
                source=str(item.get("url") or source_name),
                data_type=str(item.get("source_type") or "web_content"),
            )
            fenced_sources.append(fenced)
        else:
            fenced_sources.append(item)
    return {**payload, "sources": fenced_sources}


def create_web_tools(
    client: Any | None = None,
    *,
    metadata: ToolMetadata | None = None,
    wrap_untrusted: bool = False,
) -> list[StructuredTool]:
    """Create in-process async LangChain StructuredTools backed by `DeepSeekWeb` (or an injected mock)."""
    tool_meta = metadata or WEB_TOOL_METADATA
    meta_dict = {**tool_meta.to_policy_dict(), "source": "native", "tool_metadata": tool_meta}

    def _resolve_client() -> Any:
        return client if client is not None else DeepSeekWeb()

    async def _web_search(query: str, limit: int = 3) -> dict[str, Any]:
        result = await _call_client(_resolve_client().search, query, limit)
        if wrap_untrusted:
            return _fence_web_sources(result, source_name="deepseek__web_search")
        return result

    async def _web_fetch(urls: list[str]) -> dict[str, Any]:
        result = await _call_client(_resolve_client().fetch, urls)
        if wrap_untrusted:
            return _fence_web_sources(result, source_name="deepseek__web_fetch")
        return result

    return [
        StructuredTool.from_function(
            coroutine=_web_search,
            name="deepseek__web_search",
            description="使用 DeepSeek 搜索网页，返回摘要和链接，须读取网页正文后才可据此核实事实。",
            args_schema=WebSearchInput,
            metadata=dict(meta_dict),
        ),
        StructuredTool.from_function(
            coroutine=_web_fetch,
            name="deepseek__web_fetch",
            description="使用 DeepSeek 读取 1 到 3 个 HTTP/HTTPS 网页，返回标题、URL 和正文。",
            args_schema=WebFetchInput,
            metadata=dict(meta_dict),
        ),
    ]


__all__ = [
    "WEB_TOOL_METADATA",
    "WebFetchInput",
    "WebSearchInput",
    "create_web_tools",
    "mcp",
    "server",
    "web_fetch",
    "web_search",
]
