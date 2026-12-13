"""Register built-in and MCP tools and dispatch validated calls."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

from jsonschema import ValidationError as JsonSchemaValidationError
from jsonschema import validate
from pydantic import BaseModel, ValidationError

from ..core.config import shell_enabled
from .knowledge_tool import KnowledgeSearchArgs, knowledge_search
from .shell_tool import ShellArgs, execute_shell

ToolHandler = Callable[[Any], Awaitable[Any]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    handler: ToolHandler
    source: Literal["native", "mcp"] = "native"
    arguments: type[BaseModel] | None = None
    schema: dict[str, Any] | None = None  # 参数列表

    def __post_init__(self):
        if (self.arguments is None) == (self.schema is None):
            raise ValueError("工具必须且只能提供参数模型或 JSON Schema 之一")

    def input_schema(self) -> dict[str, Any]:
        return (
            self.schema
            if self.schema is not None
            else self.arguments.model_json_schema()
        )


class ToolRegistry:
    """Register native or MCP tools as ToolSpec, then validate and dispatch."""

    def __init__(self):
        self.tools: dict[str, ToolSpec] = {}

    def register(self, tool: ToolSpec):
        if tool.name in self.tools:
            raise ValueError(f"工具重名：{tool.name}")
        if tool.source == "native" and not tool.name.startswith("native__"):
            raise ValueError("本地工具名称必须以 native__ 开头")
        tool.input_schema()
        self.tools[tool.name] = tool

    def catalog(self):
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema(),
                "source": tool.source,
            }
            for tool in sorted(self.tools.values(), key=lambda item: item.name)
        ]

    async def call(self, name, arguments):
        tool = self.tools.get(name)
        if tool is None:
            raise ValueError("工具不存在或未被允许")
        if tool.arguments is not None:
            try:
                parsed = tool.arguments.model_validate(arguments)
            except ValidationError as exc:
                fields = [".".join(map(str, error["loc"])) for error in exc.errors()]
                raise ValueError("工具参数无效：" + ", ".join(fields)) from None
        else:
            try:
                validate(arguments, tool.input_schema())
            except JsonSchemaValidationError as exc:
                path = ".".join(map(str, exc.absolute_path))
                detail = f"{path}: {exc.message}" if path else exc.message
                raise ValueError(f"工具参数无效：{detail[:240]}") from None
            parsed = arguments
        return await tool.handler(parsed)


class MCPToolAdapter:
    """Register discovered MCP tools without coupling ToolRegistry to MCP."""

    def __init__(self, registry: ToolRegistry, client):
        self.registry = registry
        self.client = client
        self.registered: set[str] = set()

    async def discover(self, suffixes=None, *, exclude_servers=None, on_event=None):
        await self.client.ensure_tools(
            suffixes, exclude_servers=exclude_servers, on_event=on_event
        )
        for remote in self.client.catalog():
            name = remote["name"]
            if name in self.registered:
                continue
            self.registry.register(
                ToolSpec(
                    name=name,
                    description=remote["description"],
                    schema=remote["input_schema"],
                    handler=partial(self.client.call, name),
                    source="mcp",
                )
            )
            self.registered.add(name)


def tool_sources(output, name: str) -> list[dict]:
    """Normalize tool output into source records used by RAG citation validation."""
    if isinstance(output, dict) and isinstance(output.get("sources"), list):
        return [
            dict(source) for source in output["sources"] if isinstance(source, dict)
        ]
    if name.startswith("ais__"):
        return [
            {
                "text": json.dumps(output, ensure_ascii=False, default=str)[:14000],
                "title": f"AIS 数据库查询 ({name.removeprefix('ais__')})",
                "source_type": "ais_database",
            }
        ]
    return [
        {
            "text": json.dumps(output, ensure_ascii=False, default=str)[:12000],
            "title": name,
            "source_type": "tool_result",
        }
    ]


def register_native_tools(registry: ToolRegistry) -> None:
    """向工具注册表注册进程内原生工具；公网共享部署可通过 MARITIME_ENABLE_SHELL=false 关闭 Shell。"""
    registry.register(
        ToolSpec(
            name="native__knowledge_search",
            description=(
                "检索本地海事知识库（支持中英文 BM25 词法 + BGE-M3 语义混合检索与邻块扩展）；"
                "可结合 local_knowledge_documents 传入 source_file 精准限定单份文档，"
                "复杂/多条件问题可设 rerank=true 启用精排。"
            ),
            arguments=KnowledgeSearchArgs,
            handler=knowledge_search,
        )
    )
    if not shell_enabled():
        return
    registry.register(
        ToolSpec(
            name="native__shell",
            description=(
                "执行本地 Shell 命令（Windows PowerShell / Unix sh）。可读写文件、执行代码、运行测试和系统命令。"
                "以服务进程账号权限执行，无命令白名单；默认工作目录为项目的 workspace 文件夹，生成文件放在该目录，"
                "除非用户指定其他位置。根据退出码及输出判断结果。"
            ),
            arguments=ShellArgs,
            handler=execute_shell,
        )
    )
