"""In-process LangChain StructuredTool factory for PostgreSQL AIS & typhoon queries."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any

from langchain_core.tools import StructuredTool
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from ...infra.ais_db import AISDatabase
from .policy import ToolMetadata

server = MCPServer("Maritime AIS PostgreSQL tools")
mcp = server


def _db() -> AISDatabase:
    return AISDatabase()


@server.tool()
def list_datasets() -> dict:
    """列出本地 PostgreSQL `ship_ais` 数据库的表结构、时间跨度、船型与港口概览。在查询不确定的表名/港口/时间范围前先调用此工具。"""
    try:
        return _db().list_datasets()
    except Exception as exc:  # noqa: BLE001
        raise ToolError(str(exc)) from None


@server.tool()
def get_vessel_track(
    mmsi: int,
    dataset: str = "ship_ais",
    start_time: str | None = None,
    end_time: str | None = None,
    limit: int = 60,
    export_csv: str | None = None,
) -> dict:
    """按 MMSI 查询单艘船舶的 AIS 汇总统计和均匀抽样轨迹点。dataset 可选 ship_ais（6/30~7/17常规AIS）或 typhoon（7/21~7/31台风500海里完整轨迹）。需要画图或分析全部轨迹点时，传入 export_csv（如 'track_212654000.csv'），会将完整轨迹直接导出到 workspace 目录供 native__shell 读取绘图。"""
    try:
        return _db().get_vessel_track(
            mmsi,
            dataset=dataset,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            export_csv=export_csv,
        )
    except Exception as exc:  # noqa: BLE001
        raise ToolError(str(exc)) from None


@server.tool()
def query_area_vessels(
    min_lon: float,
    max_lon: float,
    min_lat: float,
    max_lat: float,
    dataset: str = "ship_ais",
    start_time: str | None = None,
    end_time: str | None = None,
    ship_type: str | None = None,
    limit: int = 50,
) -> dict:
    """按经纬度矩形区域与时间窗口查询海域内的船舶列表、船型、航速及点位统计。dataset 可选 ship_ais 或 typhoon。"""
    try:
        return _db().query_area_vessels(
            min_lon,
            max_lon,
            min_lat,
            max_lat,
            dataset=dataset,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
            limit=limit,
        )
    except Exception as exc:  # noqa: BLE001
        raise ToolError(str(exc)) from None


@server.tool()
def query_port_activity(
    port_name: str,
    dataset: str = "typhoon",
    start_time: str | None = None,
    end_time: str | None = None,
    ship_type: str | None = None,
    limit: int = 50,
) -> dict:
    """查询指定港口的船舶靠泊/停靠统计与各船型数量（中文港名，如 厦门港、高雄港、台中港）。dataset 可选 typhoon 或 ship_ais。"""
    try:
        return _db().query_port_activity(
            port_name,
            dataset=dataset,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
            limit=limit,
        )
    except Exception as exc:  # noqa: BLE001
        raise ToolError(str(exc)) from None


@server.tool()
def query_typhoon_impact(
    max_distance_nm: float = 200.0,
    start_time: str | None = None,
    end_time: str | None = None,
    ship_type: str | None = None,
    in_port: int | None = None,
    limit: int = 50,
) -> dict:
    """查询台风路径、34/50/64节风圈半径，以及进入台风中心指定海里范围内（1-500海里）的受影响船舶统计与最近船舶明细。in_port=1仅看在港避风船，0仅看在航船。"""
    try:
        return _db().query_typhoon_impact(
            max_distance_nm=max_distance_nm,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
            in_port=in_port,
            limit=limit,
        )
    except Exception as exc:  # noqa: BLE001
        raise ToolError(str(exc)) from None


@server.tool()
def run_readonly_sql(
    sql: str, limit: int = 50, export_csv: str | None = None
) -> dict:
    """在 `ship_ais` 数据库上执行自定义只读 SELECT/WITH 统计分析 SQL（15秒超时保护）。不传 export_csv 时最多返回 200 行；传入 export_csv（如 'result.csv'）时可将完整结果（最多 5 万行）直接导出到 workspace 目录供 native__shell 绘图或生成报告。"""
    try:
        return _db().run_readonly_sql(sql, limit=limit, export_csv=export_csv)
    except Exception as exc:  # noqa: BLE001
        raise ToolError(str(exc)) from None

AIS_TOOL_METADATA = ToolMetadata(
    risk_level="low",
    required_roles=(),
    requires_hitl=False,
    retry_safe=True,
    queue_timeout_s=5.0,
    exec_timeout_s=20.0,
    max_concurrency_per_service=6,
    read_only=True,
    service="ais_db",
    untrusted_output=False,
    data_type="ais_database",
)


class ListDatasetsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VesselTrackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mmsi: int = Field(description="船舶 9 位 MMSI 编号")
    dataset: str = Field(default="ship_ais", description="数据集：ship_ais 或 typhoon")
    start_time: str | None = Field(default=None, description="可选起始时间")
    end_time: str | None = Field(default=None, description="可选结束时间")
    limit: int = Field(default=60, ge=1, le=200, description="返回轨迹点数上限")
    export_csv: str | None = Field(default=None, description="可选导出的 CSV 文件名")


class AreaVesselsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_lon: float = Field(description="最小经度")
    max_lon: float = Field(description="最大经度")
    min_lat: float = Field(description="最小纬度")
    max_lat: float = Field(description="最大纬度")
    dataset: str = Field(default="ship_ais", description="数据集：ship_ais 或 typhoon")
    start_time: str | None = Field(default=None, description="可选起始时间")
    end_time: str | None = Field(default=None, description="可选结束时间")
    ship_type: str | None = Field(default=None, description="可选船型过滤")
    limit: int = Field(default=50, ge=1, le=200, description="返回条数上限")


class PortActivityInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    port_name: str = Field(min_length=1, description="港口名称，如 厦门港、高雄港")
    dataset: str = Field(default="typhoon", description="数据集：typhoon 或 ship_ais")
    start_time: str | None = Field(default=None, description="可选起始时间")
    end_time: str | None = Field(default=None, description="可选结束时间")
    ship_type: str | None = Field(default=None, description="可选船型过滤")
    limit: int = Field(default=50, ge=1, le=200, description="返回条数上限")


class TyphoonImpactInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_distance_nm: float = Field(default=200.0, gt=0, le=500, description="距台风中心海里上限")
    start_time: str | None = Field(default=None, description="可选起始时间")
    end_time: str | None = Field(default=None, description="可选结束时间")
    ship_type: str | None = Field(default=None, description="可选船型过滤")
    in_port: int | None = Field(default=None, description="1 仅看在港船，0 仅看在航船")
    limit: int = Field(default=50, ge=1, le=200, description="返回条数上限")


class ReadonlySqlInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sql: str = Field(min_length=1, description="只读 SELECT/WITH SQL 查询")
    limit: int = Field(default=50, ge=1, le=200, description="返回行数上限")
    export_csv: str | None = Field(default=None, description="可选导出的 CSV 文件名")


async def _call_backend(fn: Any, *args: Any, **kwargs: Any) -> Any:
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    result = await asyncio.to_thread(fn, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def create_ais_tools(
    db: Any | None = None,
    *,
    metadata: ToolMetadata | None = None,
) -> list[StructuredTool]:
    """Create in-process async LangChain StructuredTools backed by `AISDatabase` (or an injected mock)."""
    tool_meta = metadata or AIS_TOOL_METADATA
    meta_dict = {**tool_meta.to_policy_dict(), "source": "native", "tool_metadata": tool_meta}

    def _resolve_db() -> Any:
        return db if db is not None else AISDatabase()

    async def _list_datasets() -> dict[str, Any]:
        return await _call_backend(_resolve_db().list_datasets)

    async def _get_vessel_track(
        mmsi: int,
        dataset: str = "ship_ais",
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 60,
        export_csv: str | None = None,
    ) -> dict[str, Any]:
        return await _call_backend(
            _resolve_db().get_vessel_track,
            mmsi,
            dataset=dataset,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            export_csv=export_csv,
        )

    async def _query_area_vessels(
        min_lon: float,
        max_lon: float,
        min_lat: float,
        max_lat: float,
        dataset: str = "ship_ais",
        start_time: str | None = None,
        end_time: str | None = None,
        ship_type: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        return await _call_backend(
            _resolve_db().query_area_vessels,
            min_lon,
            max_lon,
            min_lat,
            max_lat,
            dataset=dataset,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
            limit=limit,
        )

    async def _query_port_activity(
        port_name: str,
        dataset: str = "typhoon",
        start_time: str | None = None,
        end_time: str | None = None,
        ship_type: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        return await _call_backend(
            _resolve_db().query_port_activity,
            port_name,
            dataset=dataset,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
            limit=limit,
        )

    async def _query_typhoon_impact(
        max_distance_nm: float = 200.0,
        start_time: str | None = None,
        end_time: str | None = None,
        ship_type: str | None = None,
        in_port: int | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        return await _call_backend(
            _resolve_db().query_typhoon_impact,
            max_distance_nm=max_distance_nm,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
            in_port=in_port,
            limit=limit,
        )

    async def _run_readonly_sql(
        sql: str,
        limit: int = 50,
        export_csv: str | None = None,
    ) -> dict[str, Any]:
        return await _call_backend(
            _resolve_db().run_readonly_sql,
            sql,
            limit=limit,
            export_csv=export_csv,
        )

    return [
        StructuredTool.from_function(
            coroutine=_list_datasets,
            name="ais__list_datasets",
            description="列出本地 PostgreSQL `ship_ais` 数据库的表结构、时间跨度、船型与港口概览。",
            args_schema=ListDatasetsInput,
            metadata=dict(meta_dict),
        ),
        StructuredTool.from_function(
            coroutine=_get_vessel_track,
            name="ais__get_vessel_track",
            description="按 MMSI 查询单艘船舶的 AIS 汇总统计和均匀抽样轨迹点，支持导出完整 CSV。",
            args_schema=VesselTrackInput,
            metadata=dict(meta_dict),
        ),
        StructuredTool.from_function(
            coroutine=_query_area_vessels,
            name="ais__query_area_vessels",
            description="按经纬度矩形区域与时间窗口查询海域内的船舶列表、船型、航速及点位统计。",
            args_schema=AreaVesselsInput,
            metadata=dict(meta_dict),
        ),
        StructuredTool.from_function(
            coroutine=_query_port_activity,
            name="ais__query_port_activity",
            description="查询指定港口的船舶靠泊/停靠统计与各船型数量。",
            args_schema=PortActivityInput,
            metadata=dict(meta_dict),
        ),
        StructuredTool.from_function(
            coroutine=_query_typhoon_impact,
            name="ais__query_typhoon_impact",
            description="查询台风路径、风圈半径及进入指定海里范围内的受影响船舶统计。",
            args_schema=TyphoonImpactInput,
            metadata=dict(meta_dict),
        ),
        StructuredTool.from_function(
            coroutine=_run_readonly_sql,
            name="ais__run_readonly_sql",
            description="在 `ship_ais` 数据库上执行自定义只读 SELECT/WITH 统计分析 SQL。",
            args_schema=ReadonlySqlInput,
            metadata=dict(meta_dict),
        ),
    ]


__all__ = [
    "AIS_TOOL_METADATA",
    "AreaVesselsInput",
    "ListDatasetsInput",
    "PortActivityInput",
    "ReadonlySqlInput",
    "TyphoonImpactInput",
    "VesselTrackInput",
    "create_ais_tools",
    "get_vessel_track",
    "list_datasets",
    "mcp",
    "query_area_vessels",
    "query_port_activity",
    "query_typhoon_impact",
    "run_readonly_sql",
    "server",
]
