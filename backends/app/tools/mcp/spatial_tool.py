"""空间交通统计与台风三阶段对比 MCP 工具集（构建 /mcp/spatial/ 服务，与前端空间分析 100% 同口径）。"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field

from .common import EndTime, StartTime, StormId, mcp_tool, validate_time_window

OptionalLon = Annotated[float | None, Field(ge=-180.0, le=180.0, description="可选经度边界（度）。")]
OptionalLat = Annotated[float | None, Field(ge=-90.0, le=90.0, description="可选纬度边界（度）。")]
CellDeg = Annotated[float, Field(ge=0.05, le=0.5, description="固定地理网格步长（度，允许 0.05 / 0.1 / 0.25 / 0.5）。")]
GridMetric = Annotated[
    str,
    Field(
        pattern="^(density|activity_hours|distance_nm|mean_speed)$",
        description="空间统计指标：density（去重船数）、activity_hours（活动船时 h）、distance_nm（累计航程 nm）、mean_speed（加权均速 kn）。",
    ),
]
GapMinutes = Annotated[int, Field(ge=5, le=360, description="轨迹断报阈值（分钟，默认 30）。")]
StageHours = Annotated[int, Field(ge=12, le=168, description="台风前对照期与台风后恢复期的各自时长（小时，默认 48）。")]
ImpactMode = Annotated[
    str,
    Field(
        pattern="^(r34|radius|custom)$",
        description="台风影响期判定方式：r34（R34 34节大风圈覆盖研究区，默认）、radius（自定义警戒半径）、custom（手动三段 UTC 窗口）。",
    ),
]
ImpactRadiusNm = Annotated[float, Field(ge=50.0, le=500.0, description="警戒半径（海里，仅 impact_mode=radius 时使用，默认 200）。")]
BufferHours = Annotated[int, Field(ge=0, le=72, description="台风影响前/后与影响中之间的隔离缓冲时长（小时，默认 0）。")]


def build_spatial_server(spatial_repo: Any, weather_repo: Any | None = None) -> MCPServer:
    """构建只读空间分析 MCP 服务（复用 SpatialRepository 与前端 100% 同口径）。"""
    server = MCPServer("Maritime Spatial Analytics tools")

    @mcp_tool(server)
    async def query_spatial_grid(
        start_time: StartTime = None,
        end_time: EndTime = None,
        metric: GridMetric = "density",
        cell_deg: CellDeg = 0.1,
        min_lon: OptionalLon = None,
        min_lat: OptionalLat = None,
        max_lon: OptionalLon = None,
        max_lat: OptionalLat = None,
        gap_minutes: GapMinutes = 30,
        top_cells: Annotated[int, Field(ge=1, le=50, description="返回的高值热点网格数量上限（默认 15）。")] = 15,
    ) -> dict[str, Any]:
        """C01-C05: 固定地理网格空间交通统计（去重船数、活动船时、航行距离与加权均速，全链路 UTC）。
        返回全局汇总统计、船型分布、计算口径说明及按所选指标降序排列的 Top 热点网格。"""
        validate_time_window(start_time, end_time)
        res = await asyncio.to_thread(
            spatial_repo.query_spatial_grid,
            start_time=start_time,
            end_time=end_time,
            cell_deg=cell_deg,
            metric=metric,
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            gap_minutes=gap_minutes,
        )
        cells = res.get("cells") or []
        return {
            **{k: v for k, v in res.items() if k != "cells"},
            "total_returned_cells": len(cells),
            "top_cells": cells[: int(top_cells)],
        }

    @mcp_tool(server)
    async def query_area_flow_dwell(
        min_lon: Annotated[float, Field(ge=-180.0, le=180.0, description="研究区最小经度（度）。")],
        min_lat: Annotated[float, Field(ge=-90.0, le=90.0, description="研究区最小纬度（度）。")],
        max_lon: Annotated[float, Field(ge=-180.0, le=180.0, description="研究区最大经度（度）。")],
        max_lat: Annotated[float, Field(ge=-90.0, le=90.0, description="研究区最大纬度（度）。")],
        start_time: StartTime = None,
        end_time: EndTime = None,
        dwell_speed_kn: Annotated[float, Field(ge=0.0, le=10.0, description="低速停留判定阈值（节，默认 1.0）。")] = 1.0,
        min_dwell_minutes: Annotated[int, Field(ge=5, le=1440, description="最短停留时长阈值（分钟，默认 30）。")] = 30,
        gap_minutes: GapMinutes = 30,
        top_vessels: Annotated[int, Field(ge=1, le=50, description="返回的停留/代表船舶明细条数（默认 15）。")] = 15,
    ) -> dict[str, Any]:
        """C10-C11: 自定义矩形海域的船舶进出、通过次数及停留时长统计（UTC，支持与空间网格完全一致的边界裁剪口径）。"""
        validate_time_window(start_time, end_time)
        res = await asyncio.to_thread(
            spatial_repo.query_area_flow_dwell,
            start_time=start_time,
            end_time=end_time,
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            dwell_speed_kn=dwell_speed_kn,
            min_dwell_minutes=min_dwell_minutes,
            gap_minutes=gap_minutes,
            page=1,
            page_size=int(top_vessels),
        )
        return res

    if weather_repo is not None:

        @mcp_tool(server)
        async def compare_typhoon_stages(
            storm: StormId,
            stage_hours: StageHours = 48,
            impact_mode: ImpactMode = "r34",
            impact_radius_nm: ImpactRadiusNm = 200.0,
            buffer_hours: BufferHours = 0,
            metric: GridMetric = "activity_hours",
            cell_deg: CellDeg = 0.1,
            min_lon: OptionalLon = None,
            min_lat: OptionalLat = None,
            max_lon: OptionalLon = None,
            max_lat: OptionalLat = None,
            before_start: StartTime = None,
            before_end: EndTime = None,
            during_start: StartTime = None,
            during_end: EndTime = None,
            after_start: StartTime = None,
            after_end: EndTime = None,
            gap_minutes: GapMinutes = 30,
        ) -> dict[str, Any]:
            """C17 + C18: 基于目标研究区真实物理影响期（R34 大风圈 / 警戒半径 / 手动自定义）的台风前/中/后三阶段交通对比。
            自动校验覆盖可比性，不等长阶段提供单位小时活动强度与日均归一化变化，返回航路质心偏移与 Top 增减格。"""
            bw = (before_start, before_end) if (before_start and before_end) else None
            dw = (during_start, during_end) if (during_start and during_end) else None
            aw = (after_start, after_end) if (after_start and after_end) else None
            res = await asyncio.to_thread(
                spatial_repo.compare_typhoon_stages,
                storm=storm.strip(),
                weather_repo=weather_repo,
                stage_hours=stage_hours,
                impact_mode=impact_mode,
                impact_radius_nm=impact_radius_nm,
                buffer_hours=buffer_hours,
                before_window=bw,
                during_window=dw,
                after_window=aw,
                cell_deg=cell_deg,
                metric=metric,
                min_lon=min_lon,
                min_lat=min_lat,
                max_lon=max_lon,
                max_lat=max_lat,
                gap_minutes=gap_minutes,
            )

            def _compact_diff(diff: dict[str, Any] | None) -> dict[str, Any] | None:
                if not isinstance(diff, dict):
                    return None
                return {k: v for k, v in diff.items() if k != "delta_cells"}

            return {
                **{k: v for k, v in res.items() if k not in ("during_vs_before", "after_vs_before")},
                "during_vs_before": _compact_diff(res.get("during_vs_before")),
                "after_vs_before": _compact_diff(res.get("after_vs_before")),
            }

    return server
