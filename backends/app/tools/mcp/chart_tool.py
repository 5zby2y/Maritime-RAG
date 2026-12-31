"""IHO S-100 电子海图只读工具集（构建 /mcp/chart/ MCP 服务：OpenS100-skia S-101 矢量 + S-102 5m 水深）。"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field

from .common import Lat, Lon, RowLimit, mcp_tool

OptionalLat = Annotated[
    float | None, Field(ge=-90.0, le=90.0, description="可选：矩形查询范围纬度边界。")
]
OptionalLon = Annotated[
    float | None, Field(ge=-180.0, le=180.0, description="可选：矩形查询范围经度边界。")
]
DraftField = Annotated[
    float | None, Field(ge=0.0, le=40.0, description="可选：船舶吃水（米），传入后自动计算富余水深 UKC。")
]
RequiredDraftField = Annotated[
    float, Field(ge=0.0, le=40.0, description="船舶吃水（米），默认 5.0。")
]
TideField = Annotated[
    float, Field(ge=-10.0, le=20.0, description="潮高修正值（米，相对海图基准面，默认 0.0）。")
]
SquatField = Annotated[
    float, Field(ge=0.0, le=5.0, description="船体航行下沉量 Squat（米，默认 0.0）。")
]
SafetyMarginField = Annotated[
    float, Field(ge=0.0, le=10.0, description="最小安全富余水深 UKC 门槛（米，默认 0.5）。")
]
RadiusNm = Annotated[
    float, Field(gt=0.0, le=50.0, description="以 (lat, lon) 为圆心的检索半径（海里，默认 1.0）。")
]
FeatureTypesField = Annotated[
    list[str] | None,
    Field(
        description=(
            "可选：过滤 S-101 要素类型（如 ['Fairway', 'Wreck', 'RestrictedAreaNavigational']）"
            "或快捷分组（'hazard' / 'navigation' / 'depth' / 'aids'）。"
        )
    ),
]
CellIdField = Annotated[
    str | None, Field(description="可选：限定单一 S-101 图幅编号（如 101CN0044125）。")
]
WaypointsField = Annotated[
    list[list[float]],
    Field(
        min_length=2,
        max_length=200,
        description="按航行顺序排列的航路点列表，每项为 [lat, lon]（WGS84 度）。",
    ),
]
CorridorWidthField = Annotated[
    float, Field(ge=10.0, le=2000.0, description="航线合规审查走廊总宽度（米，默认 100.0）。")
]
SampleStepField = Annotated[
    float, Field(ge=5.0, le=1000.0, description="沿航线采样 S-102 5m 水深的步长（米，默认 50.0）。")
]


def build_chart_server(chart_repo: Any) -> MCPServer:
    """构建只读 S-100 电子海图 MCP 服务（通过依赖注入传入 ChartRepository）。"""
    server = MCPServer("Maritime S-100 Electronic Chart tools")

    @mcp_tool(server)
    async def list_chart_datasets() -> dict[str, Any]:
        """列出已挂载的 IHO S-101 矢量海图图幅与 S-102 高精度水深格网、覆盖经纬度范围及可用要素分组。
        不确定海图覆盖区域、图幅号或可查要素类型时先调用本工具。"""
        return await asyncio.to_thread(chart_repo.list_chart_datasets)

    @mcp_tool(server)
    async def query_s102_depth(
        lat: Lat,
        lon: Lon,
        max_lat: OptionalLat = None,
        max_lon: OptionalLon = None,
        draft_m: DraftField = None,
        tide_m: TideField = 0.0,
        squat_m: SquatField = 0.0,
        safety_margin_m: SafetyMarginField = 0.5,
    ) -> dict[str, Any]:
        """查询 IHO S-102 5m 级高精度水深与富余水深（UKC）评估。
        传单点 (lat, lon) 返回精确格点水深及 5x5 邻域最浅值；同时传 (max_lat, max_lon) 返回海域水深极值、分位数与最浅点坐标。"""
        return await asyncio.to_thread(
            chart_repo.query_s102_depth,
            lat,
            lon,
            max_lat=max_lat,
            max_lon=max_lon,
            draft_m=draft_m,
            tide_m=tide_m,
            squat_m=squat_m,
            safety_margin_m=safety_margin_m,
        )

    @mcp_tool(server)
    async def query_chart_features(
        lat: OptionalLat = None,
        lon: OptionalLon = None,
        radius_nm: RadiusNm = 1.0,
        min_lat: OptionalLat = None,
        max_lat: OptionalLat = None,
        min_lon: OptionalLon = None,
        max_lon: OptionalLon = None,
        feature_types: FeatureTypesField = None,
        cell_id: CellIdField = None,
        limit: RowLimit = 50,
    ) -> dict[str, Any]:
        """查询 IHO S-101 电子海图通航要素（航道 Fairway、分道通航制 TSS、沉船 Wreck、障碍物 Obstruction、禁航区、锚地、桥梁、水深面与助航标志）。
        支持 (lat, lon, radius_nm) 半径检索或 (min_lat, max_lat, min_lon, max_lon) 矩形框检索。"""
        return await asyncio.to_thread(
            chart_repo.query_chart_features,
            lat=lat,
            lon=lon,
            radius_nm=radius_nm,
            min_lat=min_lat,
            max_lat=max_lat,
            min_lon=min_lon,
            max_lon=max_lon,
            feature_types=feature_types,
            cell_id=cell_id,
            limit=limit,
        )

    @mcp_tool(server)
    async def check_route_compliance(
        waypoints: WaypointsField,
        draft_m: RequiredDraftField = 5.0,
        tide_m: TideField = 0.0,
        squat_m: SquatField = 0.0,
        safety_margin_m: SafetyMarginField = 0.5,
        sample_step_m: SampleStepField = 50.0,
        corridor_width_m: CorridorWidthField = 100.0,
    ) -> dict[str, Any]:
        """沿给定航路点序列执行全链路 S-101 + S-102 航线合规与安全校核（Safety Shield 原型）。
        自动沿程采样 5m 水深计算最小 UKC 与违约点，并检测航线走廊是否侵入陆地、沉船、障碍物、浅水区、禁航区或分道通航分隔带。"""
        return await asyncio.to_thread(
            chart_repo.check_route_compliance,
            waypoints,
            draft_m=draft_m,
            tide_m=tide_m,
            squat_m=squat_m,
            safety_margin_m=safety_margin_m,
            sample_step_m=sample_step_m,
            corridor_width_m=corridor_width_m,
        )

    return server
