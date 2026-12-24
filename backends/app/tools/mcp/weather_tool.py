"""海洋气象与台风只读工具集（构建 /mcp/weather/ MCP 服务，底层为 DuckDB 台风 Parquet + xarray ERA5 NetCDF）。"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field

from .common import (
    EndTime,
    InPort,
    Lat,
    Lon,
    RowLimit,
    ShipType,
    StartTime,
    StormId,
    Year,
    mcp_tool,
    validate_time_window,
)

BasinField = Annotated[
    str | None, Field(description="海盆代码：WP（西北太）、NA（北大西洋）、EP、NI、SI、SP。")
]
StormName = Annotated[
    str | None, Field(description="台风英文名关键词（如 DOKSURI、KHANUN、TALIM）。")
]
RequiredStartTime = Annotated[str, Field(min_length=1, description="起始时间（UTC，ISO 8601）。")]
OptionalLat = Annotated[
    float | None, Field(ge=-90.0, le=90.0, description="可选：矩形海域最大纬度（与 max_lon 成对使用）。")
]
OptionalLon = Annotated[
    float | None, Field(ge=-180.0, le=180.0, description="可选：矩形海域最大经度（与 max_lat 成对使用）。")
]
StepHours = Annotated[int, Field(ge=1, le=24, description="时间序列采样步长（小时）。")]
MaxDistanceNm = Annotated[float, Field(ge=1.0, le=500.0, description="距台风中心的最大距离（海里）。")]


def build_weather_server(weather_repo: Any) -> MCPServer:
    """构建只读海洋气象与台风 MCP 服务（通过依赖注入传入 WeatherRepository）。"""
    server = MCPServer("Maritime Weather & Typhoon tools")

    @mcp_tool(server)
    async def list_typhoons(
        year: Year = None,
        basin: BasinField = None,
        name: StormName = None,
        limit: RowLimit = 50,
    ) -> dict[str, Any]:
        """检索已挂载台风目录、强度极值与 ERA5 风浪文件覆盖范围（UTC）。
        不确定台风英文名、SID 或可用气象时间段时先调用本工具。"""
        return await asyncio.to_thread(
            weather_repo.list_typhoons,
            year=year,
            basin=basin,
            name=name,
            limit=limit,
        )

    @mcp_tool(server)
    async def get_typhoon_track(
        storm: StormId,
        year: Year = None,
        start_time: StartTime = None,
        end_time: EndTime = None,
    ) -> dict[str, Any]:
        """查询单场台风的美国机构（JTWC/NHC）最佳路径、风速气压、移速移向及 34/50/64 节四象限风圈（UTC）。"""
        validate_time_window(start_time, end_time)
        return await asyncio.to_thread(
            weather_repo.get_typhoon_track,
            storm,
            year=year,
            start_time=start_time,
            end_time=end_time,
        )

    @mcp_tool(server)
    async def query_marine_weather(
        lat: Lat,
        lon: Lon,
        start_time: RequiredStartTime,
        end_time: EndTime = None,
        max_lat: OptionalLat = None,
        max_lon: OptionalLon = None,
        step_hours: StepHours = 1,
    ) -> dict[str, Any]:
        """查询 ERA5 海洋气象（10m 风速/风向/蒲福风级、海平面气压、有效波高与涌浪，UTC）。
        传单点 (lat, lon) 返回双线性插值时序；同时传 (max_lat, max_lon) 返回海域极值与演变统计。"""
        validate_time_window(start_time, end_time)
        return await asyncio.to_thread(
            weather_repo.query_marine_weather,
            lat,
            lon,
            start_time,
            end_time=end_time,
            max_lat=max_lat,
            max_lon=max_lon,
            step_hours=step_hours,
        )

    @mcp_tool(server)
    async def query_typhoon_impact(
        storm: StormId,
        year: Year = None,
        max_distance_nm: MaxDistanceNm = 200.0,
        start_time: StartTime = None,
        end_time: EndTime = None,
        ship_type: ShipType = None,
        in_port: InPort = None,
        limit: RowLimit = 50,
    ) -> dict[str, Any]:
        """实时联动台风路径与纯 AIS 轨迹（UTC 对齐），统计并筛选进入指定海里范围内的受影响船舶。
        适用于台风避航评估与高风险船舶筛查。"""
        validate_time_window(start_time, end_time)
        return await asyncio.to_thread(
            weather_repo.query_typhoon_impact,
            storm,
            year=year,
            max_distance_nm=max_distance_nm,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
            in_port=in_port,
            limit=limit,
        )

    return server
