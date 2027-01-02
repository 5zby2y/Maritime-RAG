"""科研分析与轨迹质控 MCP 工具集（构建 /mcp/analytics/ 服务：模型注册表、非破坏性 AIS 跳点清洗、IMO 耐波稳性与阻力评估）。"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field

from .common import EndTime, StartTime, mcp_tool, validate_time_window

MmsiField = Annotated[str, Field(min_length=1, description="船舶 MMSI 编号（如 413417710）。")]


def build_analytics_server(analytics_service: Any) -> MCPServer:
    """构建只读科研分析与轨迹质控 MCP 服务（所有模型均按需延迟加载，原始 AIS 轨迹严格只读）。"""
    server = MCPServer("Maritime Research Analytics tools")

    @mcp_tool(server)
    async def list_research_models(
        stage: Annotated[
            str | None,
            Field(description="可选按阶段筛选：phase1 / phase4 / phase5。留空返回全部已启用科研资产。"),
        ] = None,
        include_hash: Annotated[
            bool,
            Field(description="是否计算并返回已存在模型文件的 SHA-256 前 16 位指纹（默认 false）。"),
        ] = False,
    ) -> dict[str, Any]:
        """查询已注册科研算法及外部预训练模型的版本、环境路径、本机可用性与延迟加载状态。"""
        return await asyncio.to_thread(
            analytics_service.list_research_models,
            stage=stage,
            include_hash=include_hash,
        )

    @mcp_tool(server)
    async def clean_ais_track_jumps(
        mmsi: MmsiField,
        start_time: StartTime = None,
        end_time: EndTime = None,
        enable_local_reversal: Annotated[
            bool,
            Field(description="是否启用局部假折返噪点清除（默认 true，与原 universal_ais_jump_cleaner.py 一致）。"),
        ] = True,
        max_points: Annotated[
            int,
            Field(ge=50, le=2000, description="返回的清洗后轨迹点上限（默认 300，供摘要与地图叠加）。"),
        ] = 300,
    ) -> dict[str, Any]:
        """对单船 AIS 轨迹执行非破坏性跳点与短跳点簇清洗（动态规划可行路径 + 短回返双异常边验证 + 局部假折返清除）。
        保留原始 AIS 轨迹不变，独立返回清洗后轨迹、精确剔除跳点明细、清洗前后里程与 500m 锚点转向角 P95 对比（UTC）。"""
        validate_time_window(start_time, end_time)
        return await asyncio.to_thread(
            analytics_service.clean_vessel_track,
            mmsi=mmsi,
            start_time=start_time,
            end_time=end_time,
            max_points=max_points,
            enable_local_reversal=enable_local_reversal,
        )

    @mcp_tool(server)
    async def assess_vessel_seakeeping(
        mmsi: MmsiField,
        start_time: StartTime = None,
        end_time: EndTime = None,
        storm: Annotated[str | None, Field(description="可选台风名称或 SID（如 DOKSURI），传入后自动启用 ERA5 台风内核风速径向修正。")] = None,
        loa_m: Annotated[float | None, Field(ge=30.0, le=450.0, description="可选船长 LOA（米）；留空按船型默认假设并显式披露。")] = None,
        beam_m: Annotated[float | None, Field(ge=5.0, le=80.0, description="可选船宽 B（米）。")] = None,
        draught_m: Annotated[float | None, Field(ge=1.0, le=28.0, description="可选吃水 T（米）；留空优先取该船 AIS 中位吃水。")] = None,
        roll_period_s: Annotated[float | None, Field(ge=4.0, le=35.0, description="可选船舶自然横摇周期 T_phi（秒，默认按船型 11–14 s）。")] = None,
        gap_minutes: Annotated[int, Field(ge=5, le=360, description="轨迹断报阈值（分钟，默认 30）。")] = 30,
    ) -> dict[str, Any]:
        """Phase 4: 评估单船沿途 IMO MSC.1/Circ.1228 C1（骑浪/横甩）与 C2（谐摇/参数横摇、T_R/T_E 共振比）稳性风险、
        方向性风浪增阻失速、三次方代理油耗，以及 ITTC-1957 + Fujiwara 风阻 + SNNM 波阻有效功分项估算（kWh，UTC）。"""
        validate_time_window(start_time, end_time)
        res = await asyncio.to_thread(
            analytics_service.assess_vessel_seakeeping,
            mmsi=mmsi,
            start_time=start_time,
            end_time=end_time,
            storm=storm,
            loa_m=loa_m,
            beam_m=beam_m,
            draught_m=draught_m,
            roll_period_s=roll_period_s,
            gap_minutes=gap_minutes,
        )
        return {
            **{k: v for k, v in res.items() if k != "series"},
            "series_points": len(res.get("series") or []),
        }

    return server
