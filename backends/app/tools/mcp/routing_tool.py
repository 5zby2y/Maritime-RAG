"""IHO S-100 确定性路径规划与 plan_id 安全护栏工具集（构建 /mcp/routing/ MCP 服务）。"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from pydantic import BaseModel, Field

from .common import Lat, Lon, mcp_tool


class DynamicTargetInput(BaseModel):
    """动态会遇目标参数（用于 COLREGs 避碰绕航规划）。"""

    id: str = Field(default="target", description="目标编号（如 MMSI 或视觉目标 ID VIS_042）。")
    lat: float = Field(ge=-90.0, le=90.0, description="目标当前纬度（度）。")
    lon: float = Field(ge=-180.0, le=180.0, description="目标当前经度（度）。")
    cog: float = Field(default=0.0, ge=0.0, le=360.0, description="目标对地航向 COG（度，0=正北）。")
    sog: float = Field(default=0.0, ge=0.0, le=60.0, description="目标对地航速 SOG（节）。")
    avoid_side: Literal["astern", "any"] = Field(
        default="astern",
        description="避让策略：astern 优先绕目标船尾通过（COLREGs 交叉让路），any 仅保持安全距离。",
    )


class NoGoZoneInput(BaseModel):
    """临时自定义禁航区（支持圆形或经纬度多边形）。"""

    lat: float | None = Field(default=None, ge=-90.0, le=90.0, description="圆形禁航区圆心纬度。")
    lon: float | None = Field(default=None, ge=-180.0, le=180.0, description="圆形禁航区圆心经度。")
    radius_nm: float = Field(default=0.3, gt=0.0, le=20.0, description="圆形禁航区半径（海里）。")
    polygon: list[list[float]] | None = Field(
        default=None, description="可选：多边形禁航区顶点列表 [[lat, lon], ...]。"
    )


DraftField = Annotated[float, Field(ge=0.0, le=40.0, description="船舶吃水（米，默认 6.0）。")]
OptionalDraftField = Annotated[
    float | None, Field(ge=0.0, le=40.0, description="可选：最新吃水（米），不传则沿用生成方案时的吃水。")
]
TideField = Annotated[float, Field(ge=-10.0, le=20.0, description="潮高修正值（米，相对海图基准面，默认 0.0）。")]
OptionalTideField = Annotated[
    float | None, Field(ge=-10.0, le=20.0, description="可选：最新潮高修正值（米）。")
]
SquatField = Annotated[float, Field(ge=0.0, le=5.0, description="航行下沉量 Squat（米，默认 0.0）。")]
OptionalSquatField = Annotated[
    float | None, Field(ge=0.0, le=5.0, description="可选：最新航行下沉量（米）。")
]
SafetyMarginField = Annotated[float, Field(ge=0.0, le=10.0, description="最小安全富余水深 UKC 门槛（米，默认 0.8）。")]
OptionalSafetyMarginField = Annotated[
    float | None, Field(ge=0.0, le=10.0, description="可选：最新安全 UKC 门槛（米）。")
]
MaxSpeedField = Annotated[float, Field(gt=0.5, le=40.0, description="计划最大航速（节，默认 10.0）。")]
OptionalMaxSpeedField = Annotated[
    float | None, Field(gt=0.5, le=40.0, description="可选：覆盖后的最高限速（节）。")
]
MinDcpaField = Annotated[float, Field(ge=0.05, le=10.0, description="动态会遇最小安全距离 DCPA（海里，默认 0.5）。")]
OptionalMinDcpaField = Annotated[
    float | None, Field(ge=0.05, le=10.0, description="可选：覆盖后的安全 DCPA 门槛（海里）。")
]
PlanIdField = Annotated[
    str, Field(min_length=1, description="由 generate_route_candidates 返回的候选方案 ID（如 plan_xxxxxx_B）。")
]
ColregsRoleField = Annotated[
    Literal["normal", "give_way", "stand_on", "head_on", "overtaking"],
    Field(description="COLREGs 避碰角色：normal / give_way / stand_on / head_on / overtaking。"),
]
LegalCitationsField = Annotated[
    list[str] | None, Field(description="支持本次决策的海事法规条款引用清单（如 ['COLREGs Rule 15', 'Rule 9']）。")
]
RationaleField = Annotated[str, Field(description="高层权衡与选定该方案的简明理由。")]


def build_routing_server(routing_service: Any) -> MCPServer:
    """构建确定性 S-100 路径规划与安全护栏 MCP 服务（通过依赖注入传入 RoutingService）。"""
    server = MCPServer("Maritime S-100 Deterministic Routing & Safety Shield tools")

    @mcp_tool(server)
    async def get_routing_coverage() -> dict[str, Any]:
        """查看当前 S-100 规划格网覆盖范围、分辨率、可航水域与航道统计以及已缓存的 plan_id。
        规划航线前不确定起终点是否在已挂载 S-102 覆盖区内时优先调用。"""
        return await asyncio.to_thread(routing_service.get_routing_coverage)

    @mcp_tool(server)
    async def generate_route_candidates(
        start_lat: Lat,
        start_lon: Lon,
        goal_lat: Lat,
        goal_lon: Lon,
        draft_m: DraftField = 6.0,
        tide_m: TideField = 0.0,
        squat_m: SquatField = 0.0,
        safety_margin_m: SafetyMarginField = 0.8,
        max_speed_kn: MaxSpeedField = 10.0,
        min_dcpa_nm: MinDcpaField = 0.5,
        dynamic_targets: list[DynamicTargetInput] | None = None,
        no_go_zones: list[NoGoZoneInput] | None = None,
    ) -> dict[str, Any]:
        """基于 S-102 保守最小池化水深 + S-101 障碍/TSS/航道掩码 + 可选动态会遇目标，确定性生成多套合规候选航线（A 最短安全 / B 主航道保守 / C 宽裕度降速）。
        每套方案均经过 5m S-102 精细校核并分配唯一 plan_id，供高层权衡后调用 select_and_validate_plan 拍板。"""
        targets_payload = [t.model_dump() for t in dynamic_targets] if dynamic_targets else None
        zones_payload = [z.model_dump(exclude_none=True) for z in no_go_zones] if no_go_zones else None
        return await asyncio.to_thread(
            routing_service.generate_route_candidates,
            start_lat,
            start_lon,
            goal_lat,
            goal_lon,
            draft_m=draft_m,
            tide_m=tide_m,
            squat_m=squat_m,
            safety_margin_m=safety_margin_m,
            max_speed_kn=max_speed_kn,
            min_dcpa_nm=min_dcpa_nm,
            dynamic_targets=targets_payload,
            no_go_zones=zones_payload,
        )

    @mcp_tool(server)
    async def get_plan_detail(plan_id: PlanIdField) -> dict[str, Any]:
        """按 plan_id 查阅已生成候选方案的完整航路点、逐段航向/距离与合规明细。"""
        return await asyncio.to_thread(routing_service.get_plan_detail, plan_id)

    @mcp_tool(server)
    async def select_and_validate_plan(
        plan_id: PlanIdField,
        override_max_speed_kn: OptionalMaxSpeedField = None,
        min_dcpa_nm: OptionalMinDcpaField = None,
        colregs_role: ColregsRoleField = "normal",
        legal_citations: LegalCitationsField = None,
        rationale: RationaleField = "",
        draft_m: OptionalDraftField = None,
        tide_m: OptionalTideField = None,
        squat_m: OptionalSquatField = None,
        safety_margin_m: OptionalSafetyMarginField = None,
    ) -> dict[str, Any]:
        """最终高层决策锁定接口（防坐标幻觉）：只接受已缓存的 plan_id 与高层约束参数，由服务端原样回填确定性航路点，
        并用最新水深/潮高执行 Safety Shield 硬校验后输出机器可执行决策包（不安全将自动拦截为 BLOCKED_BY_SAFETY_SHIELD）。"""
        return await asyncio.to_thread(
            routing_service.select_and_validate_plan,
            plan_id,
            override_max_speed_kn=override_max_speed_kn,
            min_dcpa_nm=min_dcpa_nm,
            colregs_role=colregs_role,
            legal_citations=legal_citations,
            rationale=rationale,
            draft_m=draft_m,
            tide_m=tide_m,
            squat_m=squat_m,
            safety_margin_m=safety_margin_m,
        )

    return server
