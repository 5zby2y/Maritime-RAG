"""统一工具注册中心、MCP 工具适配、证据归一化与内置原生工具注册。"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

from jsonschema import ValidationError as JsonSchemaValidationError
from jsonschema.validators import validator_for
from pydantic import BaseModel, ValidationError

from ..common.exceptions import AppError, ErrorCode
from ..config.settings import WORKSPACE_DIR
from ..rag.retriever import HybridRetriever

ToolHandler = Callable[[Any], Awaitable[Any]]
ToolSource = Literal["native", "mcp"]
ToolCategory = Literal[
    "skill",
    "shell",
    "knowledge",
    "files",
    "ais",
    "spatial",
    "analytics",
    "avoidance",
    "weather",
    "chart",
    "routing",
    "web",
    "general",
]

_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_EVIDENCE_CATEGORIES: frozenset[str] = frozenset({"knowledge", "web", "ais", "spatial", "analytics", "avoidance", "weather"})
_NON_EVIDENCE_TOOLS: frozenset[str] = frozenset(
    {"load_skill", "shell", "list_files", "read_file", "search_knowledge_documents"}
)


def _infer_mcp_category(name: str, server: str | None) -> ToolCategory:
    if server == "ais" or name.startswith("ais__"):
        return "ais"
    if server == "spatial" or name.startswith("spatial__"):
        return "spatial"
    if server == "analytics" or name.startswith("analytics__"):
        return "analytics"
    if server == "avoidance" or name.startswith("avoidance__"):
        return "avoidance"
    if server == "weather" or name.startswith("weather__"):
        return "weather"
    if server == "chart" or name.startswith("chart__"):
        return "chart"
    if server == "routing" or name.startswith("routing__"):
        return "routing"
    if server == "deepseek" or name.endswith(("__web_search", "__web_fetch")):
        return "web"
    return "general"


def _remote_server(remote: dict[str, Any]) -> str | None:
    name = remote["name"]
    return remote.get("server") or (name.split("__", 1)[0] if "__" in name else None)


@dataclass(frozen=True)
class ToolSpec:
    """统一工具元数据与异步执行句柄（默认 read_only=False 强制串行）。"""

    name: str
    description: str
    handler: ToolHandler
    source: ToolSource = "native"
    category: ToolCategory = "general"
    server_name: str | None = None
    args_model: type[BaseModel] | None = None
    json_schema: dict[str, Any] | None = None
    read_only: bool = False

    def __post_init__(self) -> None:
        if not _TOOL_NAME_RE.fullmatch(self.name):
            raise ValueError(f"工具名称 '{self.name}' 不合法")
        if (self.args_model is None) == (self.json_schema is None):
            raise ValueError("工具必须且只能提供 args_model 或 json_schema 之一")

    def input_schema(self) -> dict[str, Any]:
        return self.json_schema if self.json_schema is not None else self.args_model.model_json_schema()  # type: ignore[union-attr]

    def to_catalog_entry(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema(),
            "source": self.source,
            "category": self.category,
            "server_name": self.server_name,
            "read_only": self.read_only,
        }


class ToolRegistry:
    """集中式工具注册表：固定排序目录、强参数校验与白名单分发。"""

    def __init__(self) -> None:
        self.tools: dict[str, ToolSpec] = {}
        self._validators: dict[str, Any] = {}

    def register(self, tool: ToolSpec, *, replace: bool = False) -> None:
        existing = self.tools.get(tool.name)
        if existing is not None:
            if not replace:
                raise ValueError(f"工具重名：{tool.name}")
            if (existing.source, existing.server_name) != (tool.source, tool.server_name):
                raise ValueError(f"禁止跨来源或跨服务覆盖工具：{tool.name}")

        self.tools[tool.name] = tool
        if tool.args_model is None:
            schema = tool.input_schema()
            v_cls = validator_for(schema)
            v_cls.check_schema(schema)
            self._validators[tool.name] = v_cls(schema)
        else:
            self._validators.pop(tool.name, None)

    def unregister(self, name: str) -> bool:
        self._validators.pop(name, None)
        return self.tools.pop(name, None) is not None

    def get(self, name: str) -> ToolSpec | None:
        return self.tools.get(name)

    def is_web_tool(self, name: str) -> bool:
        tool = self.tools.get(name)
        return tool.category == "web" if tool is not None else name.endswith(("__web_search", "__web_fetch"))

    def is_concurrency_safe(self, name: str, arguments: dict[str, Any] | None = None) -> bool:
        tool = self.tools.get(name)
        return bool(tool and tool.read_only)

    def catalog(self, *, include_web: bool = True) -> list[dict[str, Any]]:
        """按名称排序返回目录，保持 KV-Cache 前缀稳定。"""
        return [
            t.to_catalog_entry()
            for t in sorted(self.tools.values(), key=lambda x: x.name)
            if include_web or t.category != "web"
        ]

    async def call(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        allowed_tools: AbstractSet[str],
        timeout: float | None = None,
    ) -> Any:
        if name not in allowed_tools:
            raise PermissionError(f"当前任务未授权调用工具：{name}")
        tool = self.tools.get(name)
        if tool is None:
            raise ValueError("工具不存在或未被允许")

        if tool.args_model is not None:
            try:
                parsed: Any = tool.args_model.model_validate(arguments)
            except ValidationError as exc:
                fields = [".".join(map(str, e["loc"])) or "arguments" for e in exc.errors()]
                raise ValueError("工具参数无效：" + ", ".join(fields)) from None
        else:
            try:
                self._validators[name].validate(arguments)
            except JsonSchemaValidationError as exc:
                path = ".".join(map(str, exc.absolute_path))
                detail = f"{path}: {exc.message}" if path else exc.message
                raise ValueError(f"工具参数无效：{detail[:240]}") from None
            parsed = arguments

        coro = tool.handler(parsed)
        return await asyncio.wait_for(coro, timeout=timeout) if timeout is not None else await coro


class MCPToolAdapter:
    """将动态发现或缓存的 MCP 远端工具适配进 ToolRegistry，支持按需懒连接。"""

    def __init__(self, registry: ToolRegistry, mcp_client: Any) -> None:
        self.registry = registry
        self.mcp_client = mcp_client

    def _register_remote(self, remote: dict[str, Any], handler: ToolHandler) -> tuple[str, str | None]:
        name = remote["name"]
        server = _remote_server(remote)
        self.registry.register(
            ToolSpec(
                name=name,
                description=remote["description"],
                json_schema=remote["input_schema"],
                handler=handler,
                source="mcp",
                category=remote.get("category") or _infer_mcp_category(name, server),
                server_name=server,
                read_only=remote.get("read_only") is True,
            ),
            replace=True,
        )
        return name, server

    def register_cached(
        self,
        remotes: list[dict[str, Any]],
        *,
        exclude_servers: set[str] | None = None,
        on_event: Any = None,
        on_connect: Callable[[str], None] | None = None,
        on_connect_ms: Callable[[float], None] | None = None,
        on_schema_refresh: Callable[[str, list[dict[str, Any]]], None] | None = None,
    ) -> None:
        """零网络连接注册缓存的 MCP Schema，首次调用时按服务懒连接。"""
        excluded = set(exclude_servers or ())
        locks: dict[str, asyncio.Lock] = {}

        for remote in remotes:
            name, server = remote["name"], _remote_server(remote)
            if server and server in excluded:
                continue

            async def _lazy_call(
                arguments: dict[str, Any], *, _name: str = name, _server: str | None = server
            ) -> Any:
                if _server:
                    async with locks.setdefault(_server, asyncio.Lock()):
                        if _name not in self.mcp_client.tools:
                            t0 = time.perf_counter()
                            await self.mcp_client.ensure_tools(
                                server_names={_server}, exclude_servers=excluded, on_event=on_event
                            )
                            if on_connect_ms:
                                on_connect_ms((time.perf_counter() - t0) * 1000.0)
                            if _server in self.mcp_client.errors:
                                raise AppError(ErrorCode.SERVICE_UNAVAILABLE, str(self.mcp_client.errors[_server]))
                            if on_connect:
                                on_connect(_server)
                            if on_schema_refresh:
                                fresh = [
                                    dict(i)
                                    for i in self.mcp_client.catalog(exclude_servers=excluded)
                                    if _remote_server(i) == _server
                                ]
                                if fresh:
                                    on_schema_refresh(_server, fresh)
                return await self.mcp_client.call(_name, arguments, exclude_servers=excluded)

            self._register_remote(remote, _lazy_call)

    async def discover(
        self,
        *,
        server_names: set[str] | None = None,
        exclude_servers: set[str] | None = None,
        on_event: Any = None,
    ) -> list[dict[str, Any]]:
        """连接指定 MCP 服务并同步最新工具目录。"""
        await self.mcp_client.ensure_tools(
            server_names=server_names, exclude_servers=exclude_servers, on_event=on_event
        )
        remotes = self.mcp_client.catalog(exclude_servers=exclude_servers)
        if server_names is not None:
            remotes = [i for i in remotes if _remote_server(i) in server_names]

        seen: dict[str, set[str]] = {}
        for remote in remotes:
            name, server = self._register_remote(remote, partial(self.mcp_client.call, remote["name"]))
            if server:
                seen.setdefault(server, set()).add(name)

        failed = set(self.mcp_client.errors)
        for server, active in seen.items():
            if server in failed:
                continue
            for t_name, spec in list(self.registry.tools.items()):
                if spec.source == "mcp" and spec.server_name == server and t_name not in active:
                    self.registry.unregister(t_name)
        return [dict(i) for i in remotes]


def tool_sources(output: Any, name: str, *, category: ToolCategory | None = None) -> list[dict[str, Any]]:
    """仅将可信检索/网页/AIS/气象正常输出归一化为证据。"""
    if isinstance(output, dict) and (
        output.get("error") or output.get("ok") is False or output.get("status") == "error"
    ):
        return []
    if category in {"skill", "shell", "files", "chart", "routing"} or name in _NON_EVIDENCE_TOOLS:
        return []

    if isinstance(output, dict) and isinstance(output.get("sources"), list):
        if category is None or category in _EVIDENCE_CATEGORIES:
            return [dict(i) for i in output["sources"] if isinstance(i, dict)]
        return []

    if category == "ais" or name.startswith("ais__"):
        prefix, title, src_type = "ais__", "AIS 数据库查询", "ais_database"
    elif category == "spatial" or name.startswith("spatial__"):
        prefix, title, src_type = "spatial__", "空间交通统计分析", "spatial_analytics"
    elif category == "analytics" or name.startswith("analytics__"):
        prefix, title, src_type = "analytics__", "海事科研分析引擎", "research_analytics"
    elif category == "avoidance" or name.startswith("avoidance__"):
        prefix, title, src_type = "avoidance__", "远海台风多策略避台规划", "typhoon_avoidance"
    elif category == "weather" or name.startswith("weather__"):
        prefix, title, src_type = "weather__", "海洋气象与台风查询", "weather_data"
    else:
        return []

    serialized = json.dumps(output, ensure_ascii=False, default=str)
    truncated = len(serialized) > 14000
    text = f"{serialized[:9000]}\n...[已省略中间 {len(serialized) - 14000} 字符]...\n{serialized[-5000:]}" if truncated else serialized
    return [
        {
            "text": text,
            "truncated": truncated,
            "title": f"{title} ({name.removeprefix(prefix)})",
            "source_type": src_type,
        }
    ]


def register_native_tools(
    registry: ToolRegistry,
    *,
    retriever: HybridRetriever,
    comparison_retriever: Callable[..., Awaitable[dict[str, Any]]],
    file_storage: Any | None = None,
    skill_loader: Any | None = None,
    loaded_skills: dict[str, str] | None = None,
    on_skill_loaded: Callable[[str, str], None] | None = None,
    default_strategy: str = "hybrid",
    enable_shell: bool = True,
    workspace_dir: Path = WORKSPACE_DIR,
    extra_read_roots: tuple[Path, ...] = (),
) -> None:
    """批量注册全部进程内原生工具。"""
    from .native.file_tool import make_list_files_tool, make_read_file_tool
    from .native.knowledge_tool import make_knowledge_documents_tool, make_knowledge_tool
    from .native.shell_tool import make_shell_tool
    from .native.skill_tool import make_skill_tool

    registry.register(
        make_knowledge_tool(retriever, comparison_retriever=comparison_retriever, default_strategy=default_strategy)
    )
    registry.register(make_knowledge_documents_tool(retriever))
    registry.register(make_list_files_tool(workspace_dir=workspace_dir))
    registry.register(make_read_file_tool(workspace_dir=workspace_dir, extra_read_roots=extra_read_roots))
    if skill_loader is not None:
        registry.register(
            make_skill_tool(skill_loader, loaded_skills=loaded_skills, on_skill_loaded=on_skill_loaded)
        )
    if enable_shell and file_storage is not None:
        registry.register(make_shell_tool(file_storage, workspace_dir=workspace_dir))
