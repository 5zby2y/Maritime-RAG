"""Tool specification, validation/dispatch registry, MCP adapter, and result normalization."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

from jsonschema import validate
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ValidationError

ToolHandler = Callable[[Any], Awaitable[Any]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    handler: ToolHandler
    source: Literal["native", "mcp"] = "native"
    arguments: type[BaseModel] | None = None
    schema: dict[str, Any] | None = None   #参数列表

    def __post_init__(self):
        if (self.arguments is None) == (self.schema is None):
            raise ValueError("工具必须且只能提供参数模型或 JSON Schema 之一")

    def input_schema(self) -> dict[str, Any]:
        return (
            self.schema
            if self.schema is not None
            else self.arguments.model_json_schema()
        )

    def validate_arguments(self, arguments: Any) -> Any:
        if self.arguments is not None:
            try:
                return self.arguments.model_validate(arguments)
            except ValidationError as exc:
                fields = [".".join(map(str, error["loc"])) for error in exc.errors()]
                raise ValueError("工具参数无效：" + ", ".join(fields)) from None
        validate(arguments, self.input_schema())
        return arguments

    async def invoke(self, arguments: Any) -> Any:
        parsed = self.validate_arguments(arguments)
        return await self.handler(parsed)

    def to_langchain_tool(self) -> StructuredTool:
        """Wrap this ToolSpec as a LangChain StructuredTool for bind_tools()."""
        async def _invoke(**kwargs: Any) -> Any:
            return await self.invoke(kwargs)

        return StructuredTool.from_function(
            coroutine=_invoke,
            name=self.name,
            description=self.description,
            args_schema=self.arguments if self.arguments is not None else self.schema,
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
            for tool in sorted(self.tools.values(), key=lambda t: t.name)
        ]

    def as_langchain_tools(
        self, *, allowed_names: set[str] | None = None
    ) -> list[StructuredTool]:
        """Return LangChain StructuredTool objects for ChatOpenAI.bind_tools()."""
        return [
            tool.to_langchain_tool()
            for name, tool in sorted(self.tools.items(), key=lambda item: item[0])
            if allowed_names is None or name in allowed_names
        ]

    async def call(self, name, arguments):
        tool = self.tools.get(name)
        if tool is None:
            raise ValueError("工具不存在或未被允许")
        return await tool.invoke(arguments)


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
        return [dict(source) for source in output["sources"] if isinstance(source, dict)]
    if name.startswith("ais__"):
        return [
            {
                "text": json.dumps(output, ensure_ascii=False)[:14000],
                "title": f"AIS 数据库查询 ({name.removeprefix('ais__')})",
                "source_type": "ais_database",
            }
        ]
    return [
        {
            "text": json.dumps(output, ensure_ascii=False)[:12000],
            "title": name,
            "source_type": "tool_result",
        }
    ]
