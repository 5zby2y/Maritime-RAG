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


def build_weather_server(weather_repo: Any, ais_repo: Any | None = None) -> MCPServer:
    """构建只读海洋气象与台风 MCP 服务（通过依赖注入传入 WeatherRepository 与可选 AISRepository）。"""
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
        mode: Annotated[
            str,
            Field(pattern="^(period|moment)$", description="筛查口径：period（时段曾进入去重，默认）或 moment（指定 UTC 时刻当前帧在场）。"),
        ] = "period",
        at_time: Annotated[
            str | None,
            Field(description="仅 mode='moment' 时必填：查询该 UTC 时刻台风帧的在场受影响船舶。"),
        ] = None,
        filter_mode: Annotated[
            str,
            Field(pattern="^(radius|r34|r50|r64)$", description="范围判定：radius（指定海里半径，默认）、r34（7级风圈）、r50（10级风圈）、r64（12级风圈）。"),
        ] = "radius",
        max_distance_nm: MaxDistanceNm = 200.0,
        start_time: StartTime = None,
        end_time: EndTime = None,
        ship_type: ShipType = None,
        in_port: InPort = None,
        gap_minutes: Annotated[int, Field(ge=5, le=360, description="缺报断线判定阈值（分钟，默认 30，与前端统一）。")] = 30,
        page: Annotated[int, Field(ge=1, le=500, description="结果页码（从 1 开始）。")] = 1,
        limit: RowLimit = 50,
    ) -> dict[str, Any]:
        """与前端同口径的台风影响船舶筛查（支持当前帧 moment / 期间去重 period、R34/R50/R64 四象限风圈与海里半径、全量去重计数与分页）。"""
        validate_time_window(start_time, end_time)
        if mode == "moment":
            if not at_time:
                raise ValueError("mode='moment' 时必须传入 at_time（UTC）")
            res = await asyncio.to_thread(
                weather_repo.screen_typhoon_vessels_moment,
                storm,
                at_time,
                filter_mode=filter_mode,
                max_distance_nm=max_distance_nm,
                ship_types=[ship_type] if ship_type else None,
                page=page,
                page_size=limit,
                ais_repo=ais_repo,
            )
            return {**res, "closest_vessels": res.get("vessels") or []}

        if in_port is not None:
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

        res = await asyncio.to_thread(
            weather_repo.screen_typhoon_vessels_period,
            storm,
            filter_mode=filter_mode,
            max_distance_nm=max_distance_nm,
            start_time=start_time,
            end_time=end_time,
            ship_types=[ship_type] if ship_type else None,
            gap_minutes=gap_minutes,
            page=page,
            page_size=limit,
            ais_repo=ais_repo,
        )
        return {**res, "closest_vessels": res.get("vessels") or []}

    return server
