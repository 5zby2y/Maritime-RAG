"""Generic MCP tool specification -> LangChain StructuredTool adapter."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, create_model

from .policy import ToolMetadata
from .registry import ToolSpec

_JSON_TYPE_MAP: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
}


def _json_schema_to_pydantic_model(
    tool_name: str, schema: Mapping[str, Any] | None
) -> type[BaseModel]:
    """Synthesize a Pydantic v2 input model from an MCP JSON Schema object."""
    props = (schema or {}).get("properties") or {}
    required = set((schema or {}).get("required") or [])
    fields: dict[str, tuple[Any, Any]] = {}

    for field_name, prop_schema in props.items():
        if not isinstance(prop_schema, Mapping):
            fields[field_name] = (Any, None)
            continue
        raw_type = prop_schema.get("type")
        py_type: Any = _JSON_TYPE_MAP.get(str(raw_type), Any)
        description = str(prop_schema.get("description") or "")
        if field_name in required and "default" not in prop_schema:
            fields[field_name] = (py_type, Field(..., description=description))
        else:
            default_val = prop_schema.get("default", None)
            field_type = py_type if default_val is not None else (py_type | None)
            fields[field_name] = (
                field_type,
                Field(default=default_val, description=description),
            )

    safe_cls_name = "".join(
        ch if ch.isalnum() else "_" for ch in f"{tool_name}_Input"
    )
    return create_model(
        safe_cls_name,
        __config__=ConfigDict(extra="allow"),
        **fields,
    )


def _caller_takes_single_arg(caller: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(caller)
    except (TypeError, ValueError):
        return False
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    return not has_varargs and len(positional) == 1


def adapt_mcp_tool_to_langchain(
    spec: Mapping[str, Any] | ToolSpec,
    caller: Callable[..., Any],
    *,
    metadata: ToolMetadata | Mapping[str, Any] | None = None,
) -> StructuredTool:
    """Adapt an MCP tool specification dict or `ToolSpec` into a LangChain `StructuredTool`.

    Propagates risk/timeout/RBAC `ToolMetadata` onto `tool.metadata` and supports
    both async and sync `caller(name, arguments)` (or single-arg `caller(arguments)`).
    """
    if isinstance(spec, ToolSpec):
        name = spec.name
        description = spec.description
        args_schema: type[BaseModel] = (
            spec.arguments
            if spec.arguments is not None
            else _json_schema_to_pydantic_model(name, spec.schema)
        )
        base_meta = spec.effective_metadata()
    elif isinstance(spec, Mapping):
        name = str(spec.get("name") or "").strip()
        if not name:
            raise ValueError("MCP 工具规范缺少 name 字段")
        description = str(spec.get("description") or f"MCP tool {name}")
        raw_schema = spec.get("input_schema") or spec.get("inputSchema") or {}
        args_schema = _json_schema_to_pydantic_model(name, raw_schema)
        base_meta = {"source": "mcp", "risk_level": "low", "read_only": True}
    else:
        raise TypeError("spec 必须为 dict 或 ToolSpec")

    merged_meta: dict[str, Any] = {**base_meta, "source": "mcp"}
    if isinstance(metadata, ToolMetadata):
        merged_meta.update(metadata.to_policy_dict())
        merged_meta["tool_metadata"] = metadata
    elif isinstance(metadata, Mapping):
        merged_meta.update(dict(metadata))
        if "tool_metadata" not in merged_meta:
            tool_meta_fields = {
                k: v
                for k, v in merged_meta.items()
                if k in ToolMetadata.model_fields
            }
            merged_meta["tool_metadata"] = ToolMetadata(**tool_meta_fields)
    else:
        default_meta = ToolMetadata(
            risk_level=merged_meta.get("risk_level", "low"),
            read_only=bool(merged_meta.get("read_only", True)),
            service=f"mcp:{name.split('__', 1)[0]}" if "__" in name else "mcp",
        )
        merged_meta.update(default_meta.to_policy_dict())
        merged_meta["tool_metadata"] = default_meta

    single_arg = _caller_takes_single_arg(caller)

    async def _invoke(**kwargs: Any) -> Any:
        if inspect.iscoroutinefunction(caller):
            return await (caller(kwargs) if single_arg else caller(name, kwargs))
        out = await asyncio.to_thread(
            (lambda: caller(kwargs)) if single_arg else (lambda: caller(name, kwargs))
        )
        if inspect.isawaitable(out):
            return await out
        return out

    return StructuredTool.from_function(
        coroutine=_invoke,
        name=name,
        description=description,
        args_schema=args_schema,
        metadata=merged_meta,
    )


__all__ = [
    "adapt_mcp_tool_to_langchain",
]
