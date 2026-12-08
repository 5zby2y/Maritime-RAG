"""Tool specification, validation/dispatch registry, policy enforcement, MCP adapter, and result normalization."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

from jsonschema import validate
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ValidationError

from .policy import RiskLevel, ToolPolicyGuard

ToolHandler = Callable[[Any], Awaitable[Any]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    handler: ToolHandler
    source: Literal["native", "mcp"] = "native"
    arguments: type[BaseModel] | None = None
    schema: dict[str, Any] | None = None  # JSON Schema fallback for MCP tools
    risk_level: RiskLevel = "low"
    read_only: bool = True
    metadata: dict[str, Any] | None = None

    def __post_init__(self):
        if (self.arguments is None) == (self.schema is None):
            raise ValueError("工具必须且只能提供参数模型或 JSON Schema 之一")

    def input_schema(self) -> dict[str, Any]:
        return (
            self.schema
            if self.schema is not None
            else self.arguments.model_json_schema()
        )

    def effective_metadata(self) -> dict[str, Any]:
        return {
            "risk_level": self.risk_level,
            "read_only": self.read_only,
            "source": self.source,
            **(self.metadata or {}),
        }

    def validate_arguments(self, arguments: Any) -> Any:
        if self.arguments is not None:
            if isinstance(arguments, self.arguments):
                return arguments
            try:
                return self.arguments.model_validate(arguments)
            except ValidationError as exc:
                fields = [".".join(map(str, error["loc"])) for error in exc.errors()]
                raise ValueError("工具参数无效：" + ", ".join(fields)) from None
        validate(arguments, self.input_schema())
        return arguments

    async def invoke(self, arguments: Any) -> Any:
        parsed = self.validate_arguments(arguments)
        result = self.handler(parsed)
        if inspect.isawaitable(result):
            return await result
        return result

    def to_langchain_tool(
        self, *, policy_guard: ToolPolicyGuard | None = None
    ) -> StructuredTool:
        """Wrap this ToolSpec as a LangChain StructuredTool with enterprise metadata."""
        meta = self.effective_metadata()

        async def _invoke(**kwargs: Any) -> Any:
            if policy_guard is not None:
                policy_guard.enforce(self.name, kwargs, metadata=meta)
            return await self.invoke(kwargs)

        return StructuredTool.from_function(
            coroutine=_invoke,
            name=self.name,
            description=self.description,
            args_schema=self.arguments if self.arguments is not None else self.schema,
            metadata=meta,
        )


class ToolRegistry:
    """Register native or MCP tools as ToolSpec, then validate, authorize, and dispatch."""

    def __init__(self, *, policy_guard: ToolPolicyGuard | None = None):
        self.tools: dict[str, ToolSpec] = {}
        self.policy_guard: ToolPolicyGuard | None = policy_guard

    def register(self, tool: ToolSpec):
        if tool.name in self.tools:
            raise ValueError(f"工具重名：{tool.name}")
        if tool.source == "native" and not tool.name.startswith("native__"):
            raise ValueError("本地工具名称必须以 native__ 开头")
        tool.input_schema()
        self.tools[tool.name] = tool

    def register_langchain_tool(
        self,
        tool: BaseTool,
        *,
        source: Literal["native", "mcp"] = "native",
    ) -> None:
        """Register an existing LangChain BaseTool / StructuredTool into the registry."""
        meta = dict(tool.metadata) if isinstance(tool.metadata, dict) else {}
        risk_level: RiskLevel = meta.get("risk_level", "low")
        read_only = bool(meta.get("read_only", True))
        args_schema = getattr(tool, "args_schema", None)

        async def _handler(parsed_args: Any) -> Any:
            payload = (
                parsed_args.model_dump()
                if isinstance(parsed_args, BaseModel)
                else parsed_args
            )
            return await tool.ainvoke(payload)

        if isinstance(args_schema, type) and issubclass(args_schema, BaseModel):
            spec = ToolSpec(
                name=tool.name,
                description=tool.description,
                handler=_handler,
                source=source,
                arguments=args_schema,
                risk_level=risk_level,
                read_only=read_only,
                metadata=meta,
            )
        else:
            schema = (
                dict(args_schema)
                if isinstance(args_schema, dict)
                else {"type": "object", "properties": {}}
            )
            spec = ToolSpec(
                name=tool.name,
                description=tool.description,
                handler=_handler,
                source=source,
                schema=schema,
                risk_level=risk_level,
                read_only=read_only,
                metadata=meta,
            )
        self.register(spec)

    def _is_visible(self, tool: ToolSpec) -> bool:
        if self.policy_guard is None:
            return True
        return self.policy_guard.is_visible(
            tool.name, metadata=tool.effective_metadata()
        )

    def catalog(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema(),
                "source": tool.source,
                "risk_level": tool.risk_level,
                "read_only": tool.read_only,
            }
            for tool in sorted(self.tools.values(), key=lambda t: t.name)
            if self._is_visible(tool)
        ]

    def list_tools(self) -> list[dict[str, Any]]:
        """Return policy-filtered tool descriptors (backward-compatible alias of catalog())."""
        return self.catalog()

    def list_langchain_tools(
        self,
        *,
        allowed_names: set[str] | None = None,
        include_hidden: bool = False,
    ) -> list[BaseTool]:
        """Export native and MCP tools uniformly as LangChain StructuredTool instances."""
        result: list[BaseTool] = []
        for name, tool in sorted(self.tools.items(), key=lambda item: item[0]):
            if allowed_names is not None and name not in allowed_names:
                continue
            if not include_hidden and not self._is_visible(tool):
                continue
            result.append(tool.to_langchain_tool(policy_guard=self.policy_guard))
        return result

    def as_langchain_tools(
        self, *, allowed_names: set[str] | None = None
    ) -> list[StructuredTool]:
        """Return LangChain StructuredTool objects for ChatOpenAI.bind_tools()."""
        return [
            tool
            for tool in self.list_langchain_tools(allowed_names=allowed_names)
            if isinstance(tool, StructuredTool)
        ]

    async def call(self, name: str, arguments: Any) -> Any:
        tool = self.tools.get(name)
        if tool is None:
            raise ValueError("工具不存在或未被允许")
        if self.policy_guard is not None:
            self.policy_guard.enforce(
                tool.name, arguments, metadata=tool.effective_metadata()
            )
        return await tool.invoke(arguments)

    async def call_tool(self, name: str, arguments: Any) -> Any:
        """Backward-compatible alias of call()."""
        return await self.call(name, arguments)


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
                    risk_level="low",
                    read_only=True,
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


__all__ = [
    "MCPToolAdapter",
    "ToolHandler",
    "ToolRegistry",
    "ToolSpec",
    "tool_sources",
]
