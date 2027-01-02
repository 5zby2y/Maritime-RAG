"""远海台风多策略避台决策 MCP 工具集（构建 /mcp/avoidance/ 服务，论文 3 CVaR-HRL + Rolling DP）。"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field

from .common import mcp_tool


def build_avoidance_server(avoidance_service: Any) -> MCPServer:
    """构建只读远海台风多策略避台规划 MCP 服务（按需延迟加载台风预报缓存与 CVaR-HRL 权重）。"""
    server = MCPServer("Maritime Typhoon Avoidance HRL+DP tools")

    @mcp_tool(server)
    async def list_avoidance_scenarios() -> dict[str, Any]:
        """列出已挂载的远海台风多策略避台预报场景（8 场台风）、代表性 OD 航线及 CVaR 风险偏好模型状态（UTC）。
        不确定可用 storm_id、route_id 或风险参数 alpha 时先调用本工具。"""
        return await asyncio.to_thread(avoidance_service.list_scenarios)

    @mcp_tool(server)
    async def plan_typhoon_avoidance(
        storm_id: Annotated[
            str,
            Field(
                min_length=1,
                description="台风场景 ID 或英文名（如 doksuri_2023 / DOKSURI、khanun_2023、saola_2023、gaemi_2024 等）。",
            ),
        ] = "doksuri_2023",
        route_id: Annotated[
            int | None,
            Field(ge=0, le=359, description="预置 OD 航线编号（0~359，默认 122 旗舰 OD；如传入自定义起终点可留空）。"),
        ] = None,
        origin_lon: Annotated[float | None, Field(ge=110.0, le=138.0, description="可选自定义起点经度（°E）。")] = None,
        origin_lat: Annotated[float | None, Field(ge=10.0, le=30.0, description="可选自定义起点纬度（°N）。")] = None,
        dest_lon: Annotated[float | None, Field(ge=110.0, le=138.0, description="可选自定义终点经度（°E）。")] = None,
        dest_lat: Annotated[float | None, Field(ge=10.0, le=30.0, description="可选自定义终点纬度（°N）。")] = None,
        depart_time_utc: Annotated[
            str | None,
            Field(description="可选启航时间（UTC，YYYY-MM-DD HH:MM:SS）；留空自动选取该航线与台风的典型遭遇窗口。"),
        ] = None,
        risk_alpha: Annotated[
            float,
            Field(ge=0.05, le=1.0, description="CVaR 尾风险偏好：0.10（保守强避险）、0.20（旗舰平衡，默认）、1.00（风险中性）。"),
        ] = 0.20,
        forecast_source: Annotated[
            str,
            Field(pattern="^(adeck|ec52)$", description="运行预报源：adeck（ATCF 集合，默认）或 ec52（杜苏芮 52 成员 EC 集合）。"),
        ] = "adeck",
    ) -> dict[str, Any]:
        """运行 CVaR-HRL 多策略避台 + Rolling DP 走廊绕航 + 原航线正常跟航三方案因果对比推演。
        返回各方案航时、延误、油耗、R34 侵入时长、IMO C1/C2 稳性违约、高层动作切换序列（绕航/待机/转移避风锚地/返航）及地图叠加航迹（UTC）。"""
        res = await asyncio.to_thread(
            avoidance_service.plan_typhoon_avoidance,
            storm_id=storm_id,
            route_id=route_id,
            origin_lon=origin_lon,
            origin_lat=origin_lat,
            dest_lon=dest_lon,
            dest_lat=dest_lat,
            depart_time_utc=depart_time_utc,
            risk_alpha=risk_alpha,
            forecast_source=forecast_source,
        )
        # 压缩传回 LLM 的轨迹点步长以节省上下文 Token，同时保留完整指标、决策切换点与地图所需轨迹
        compact_plans = []
        for pl in res.get("plans") or []:
            traj = pl.get("trajectory") or []
            step = max(1, len(traj) // 48)
            sampled_traj = traj[::step]
            if traj and sampled_traj[-1] is not traj[-1]:
                sampled_traj.append(traj[-1])
            compact_plans.append({**pl, "trajectory": sampled_traj})
        return {**res, "plans": compact_plans}

    return server
