"""MCP server exposing read-only PostgreSQL `ship_ais` & typhoon data tools."""

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ..infra.ais_db import AISDatabase

server = MCPServer("Maritime AIS PostgreSQL tools")


def _db() -> AISDatabase:
    return AISDatabase()


@server.tool()
def list_datasets() -> dict:
    """列出本地 PostgreSQL `ship_ais` 数据库的表结构、时间跨度、船型与港口概览。在查询不确定的表名/港口/时间范围前先调用此工具。"""
    try:
        return _db().list_datasets()
    except Exception as exc:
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
    except Exception as exc:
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
    except Exception as exc:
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
    except Exception as exc:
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
    except Exception as exc:
        raise ToolError(str(exc)) from None


@server.tool()
def run_readonly_sql(
    sql: str, limit: int = 50, export_csv: str | None = None
) -> dict:
    """在 `ship_ais` 数据库上执行自定义只读 SELECT/WITH 统计分析 SQL（15秒超时保护）。不传 export_csv 时最多返回 200 行；传入 export_csv（如 'result.csv'）时可将完整结果（最多 5 万行）直接导出到 workspace 目录供 native__shell 绘图或生成报告。"""
    try:
        return _db().run_readonly_sql(sql, limit=limit, export_csv=export_csv)
    except Exception as exc:
        raise ToolError(str(exc)) from None
