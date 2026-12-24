"""MCP 工具公共辅助：共享参数类型别名、时间窗口校验与异常脱敏装饰器。"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from functools import wraps
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ...common.exceptions import error_message

# 供 AIS / 气象 MCP 工具复用的强校验参数类型别名（自动生成发给大模型的 JSON Schema）
StartTime = Annotated[str | None, Field(description="起始时间（UTC，ISO 8601）。")]
EndTime = Annotated[str | None, Field(description="结束时间（UTC，ISO 8601）。")]
Dataset = Annotated[
    str,
    Field(min_length=1, description="目标视图名：默认 ais_all（全量），也可按月指定如 ais_2023_06。"),
]
ShipType = Annotated[
    str | None,
    Field(description="船型过滤（ship_class，如 Bulk、Container、Tanker），取值见 list_datasets。"),
]
InPort = Annotated[
    Literal[0, 1] | None,
    Field(description="可选：1 仅看在港船舶，0 仅看开阔海在航船舶。"),
]
RowLimit = Annotated[int, Field(ge=1, le=200, description="返回条数上限。")]
Lon = Annotated[float, Field(ge=-180.0, le=180.0, description="经度（度）。")]
Lat = Annotated[float, Field(ge=-90.0, le=90.0, description="纬度（度）。")]
Year = Annotated[int | None, Field(ge=1980, le=2100, description="按年份过滤或消歧（UTC）。")]
StormId = Annotated[str, Field(min_length=1, description="台风英文名（如 DOKSURI）或 IBTrACS sid。")]
ExportCsv = Annotated[
    str | None,
    Field(description="完整结果（最多 5 万行）导出的 workspace CSV 文件名，不传则不导出。"),
]


def validate_time_window(start_time: str | None, end_time: str | None) -> None:
    """校验可选 UTC 时间窗口的 ISO 8601 格式及起止先后顺序（带时区自动换算为 UTC 比较）。"""
    parsed_start: datetime | None = None
    parsed_end: datetime | None = None
    for label, raw in (("start_time", start_time), ("end_time", end_time)):
        if raw is None:
            continue
        text = raw.strip()
        if not text:
            raise ValueError(f"{label} 不能为空字符串")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(
                f"{label} 时间格式无效，请使用 ISO 8601 格式（如 '2023-07-10 00:00:00'）"
            ) from exc
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(UTC).replace(tzinfo=None)
        if label == "start_time":
            parsed_start = parsed
        else:
            parsed_end = parsed

    if parsed_start is not None and parsed_end is not None and parsed_start > parsed_end:
        raise ValueError("start_time 不能晚于 end_time")


def mcp_tool(server: MCPServer) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """MCP 工具注册装饰器：注册异步工具并将异常统一脱敏为 ToolError。"""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        async def _wrapped(*args: Any, **kwargs: Any) -> Any:
            try:
                return await fn(*args, **kwargs)
            except ToolError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ToolError(error_message(exc)) from None

        return server.tool()(_wrapped)

    return _decorator
