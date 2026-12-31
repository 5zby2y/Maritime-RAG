"""纯 AIS 船舶轨迹与港口活动只读工具集（构建 /mcp/ais/ MCP 服务，底层为 DuckDB + Parquet）。"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field

from .common import (
    Dataset,
    EndTime,
    ExportCsv,
    InPort,
    Lat,
    Lon,
    RowLimit,
    ShipType,
    StartTime,
    mcp_tool,
    validate_time_window,
)

MmsiField = Annotated[
    int, Field(ge=201_000_000, le=775_999_999, description="普通船舶 9 位 MMSI 编号。")
]
TrackLimit = Annotated[int, Field(ge=1, le=150, description="抽样轨迹点数量上限。")]
PortName = Annotated[
    str, Field(min_length=1, description="英文港口名（如 XIAMEN、KAOHSIUNG、FUZHOU、NINGDE）。")
]
ReadonlySql = Annotated[
    str, Field(min_length=1, description="只读 DuckDB SELECT/WITH SQL 语句（15 秒超时）。")
]


def _validate_bbox(
    min_lon: float, max_lon: float, min_lat: float, max_lat: float
) -> None:
    """校验矩形查询区域的经纬度边界关系。"""
    if min_lon >= max_lon:
        raise ValueError("min_lon 必须严格小于 max_lon")
    if min_lat >= max_lat:
        raise ValueError("min_lat 必须严格小于 max_lat")


def build_ais_server(ais_repo: Any) -> MCPServer:
    """构建只读纯 AIS 数据 MCP 服务（通过依赖注入传入 AISRepository）。"""
    server = MCPServer("Maritime AIS DuckDB Parquet tools")

    @mcp_tool(server)
    async def list_datasets() -> dict[str, Any]:
        """获取已挂载纯 AIS 数据集视图的字段、行数、船舶数、时间跨度、船型、港口与港态概览。
        不确定视图名、列名、港名或时间范围时先调用本工具；不直接返回船舶轨迹。"""
        return await asyncio.to_thread(ais_repo.list_datasets)

    @mcp_tool(server)
    async def get_vessel_track(
        mmsi: MmsiField,
        dataset: Dataset = "ais_all",
        start_time: StartTime = None,
        end_time: EndTime = None,
        limit: TrackLimit = 60,
        export_csv: ExportCsv = None,
    ) -> dict[str, Any]:
        """查询单船历史 AIS 轨迹，返回航行统计、均匀抽样轨迹点及可选 CSV 路径。
        绘图或全量分析时用 export_csv 导出；异常 MMSI 请用 run_readonly_sql；不提供实时船位。"""
        validate_time_window(start_time, end_time)
        return await asyncio.to_thread(
            ais_repo.get_vessel_track,
            mmsi,
            dataset=dataset,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            export_csv=export_csv,
        )

    @mcp_tool(server)
    async def query_area_vessels(
        min_lon: Lon,
        max_lon: Lon,
        min_lat: Lat,
        max_lat: Lat,
        dataset: Dataset = "ais_all",
        at_time: Annotated[
            str | None,
            Field(description="可选：指定单一 UTC 时刻做当前时刻在场快照查船（与海图前端同口径）；不传则按时间窗口做时段去重统计。"),
        ] = None,
        max_age_min: Annotated[int, Field(ge=1, le=240, description="仅 at_time 时刻快照生效：最大允许报位回溯分钟数。")] = 15,
        start_time: StartTime = None,
        end_time: EndTime = None,
        ship_type: ShipType = None,
        min_speed: Annotated[float | None, Field(ge=0.0, le=80.0, description="可选：最低航速过滤（节，缺速船不通过）。")] = None,
        max_speed: Annotated[float | None, Field(ge=0.0, le=80.0, description="可选：最高航速过滤（节）。")] = None,
        limit: RowLimit = 50,
    ) -> dict[str, Any]:
        """查询经纬度矩形海域（须满足 min < max）的船舶态势。
        传 at_time 时复用前端同口径单时刻快照查询（严格取最新单条报文）；不传 at_time 时按时间窗口统计区域船舶及最新真实位置。"""
        _validate_bbox(min_lon, max_lon, min_lat, max_lat)
        if at_time:
            snap = await asyncio.to_thread(
                ais_repo.query_vessel_snapshot,
                at_time=at_time,
                max_age_min=max_age_min,
                min_lon=min_lon,
                min_lat=min_lat,
                max_lon=max_lon,
                max_lat=max_lat,
                ship_types=[ship_type] if ship_type else None,
                min_speed=min_speed,
                max_speed=max_speed,
                zoom=12.0,
                page=1,
                page_size=limit,
                dataset=dataset,
            )
            return {
                "dataset": dataset,
                "mode": "moment",
                "at_time": snap.get("at_time"),
                "bbox": [min_lon, min_lat, max_lon, max_lat],
                "coverage_status": snap.get("coverage_status"),
                "total_vessels": snap.get("total_in_view", 0),
                "ship_type_counts": snap.get("ship_type_counts") or {},
                "returned_vessels": len(snap.get("list_items") or []),
                "vessels": snap.get("list_items") or [],
            }
        validate_time_window(start_time, end_time)
        return await asyncio.to_thread(
            ais_repo.query_area_vessels,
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

    @mcp_tool(server)
    async def query_port_activity(
        port_name: PortName,
        dataset: Dataset = "ais_all",
        start_time: StartTime = None,
        end_time: EndTime = None,
        ship_type: ShipType = None,
        in_port: InPort = None,
        limit: RowLimit = 50,
    ) -> dict[str, Any]:
        """查询指定港口的综合活动统计（区分在港船舶、在港停泊船舶与目的港在航船舶）、船型分布与代表船舶明细。
        不确定英文港名先调 list_datasets；大范围公海查询请用 query_area_vessels。"""
        validate_time_window(start_time, end_time)
        return await asyncio.to_thread(
            ais_repo.query_port_activity,
            port_name,
            dataset=dataset,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
            in_port=in_port,
            limit=limit,
        )

    @mcp_tool(server)
    async def run_readonly_sql(
        sql: ReadonlySql,
        limit: RowLimit = 50,
        export_csv: ExportCsv = None,
    ) -> dict[str, Any]:
        """对已注册的纯 AIS 视图（如 ais_all、ais_2023_06、ais_2023_07）执行自定义只读 SELECT/WITH 查询。
        仅在 get_vessel_track / query_area_vessels / query_port_activity 无法覆盖时使用；不确定字段先调 list_datasets。
        返回预览行或导出的 CSV 路径。"""
        return await asyncio.to_thread(
            ais_repo.run_readonly_sql,
            sql,
            limit=limit,
            export_csv=export_csv,
        )

    return server
