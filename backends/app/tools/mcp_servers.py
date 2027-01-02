"""Streamable HTTP MCP 服务端统一挂载与生命周期管理（/mcp/ais/、/mcp/spatial/、/mcp/analytics/、/mcp/avoidance/、/mcp/weather/、/mcp/chart/、/mcp/routing/ 与 /mcp/deepseek/）。

职责边界：
- 本模块只负责“装配与挂载”MCP 子应用到 FastAPI，不编写具体业务工具逻辑；
- 具体工具分别定义在 `tools/mcp/` 各子模块中。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from mcp.server import MCPServer

from ..config.settings import Settings
from ..repository.ais_repo import reset_workspace_scope, set_workspace_scope
from .mcp.ais_tool import build_ais_server
from .mcp.analytics_tool import build_analytics_server
from .mcp.avoidance_tool import build_avoidance_server
from .mcp.chart_tool import build_chart_server
from .mcp.routing_tool import build_routing_server
from .mcp.spatial_tool import build_spatial_server
from .mcp.weather_tool import build_weather_server
from .mcp.web_tool import build_web_server


class _WorkspaceScopeASGI:
    """从 HTTP 请求头 X-Workspace-Scope 提取并绑定当前会话/任务级工作区上下文。"""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        raw_scope: str | None = None
        for key, value in scope.get("headers") or ():
            if key.lower() == b"x-workspace-scope":
                raw_scope = value.decode("latin-1").strip()
                break
        token = None
        if raw_scope:
            try:
                token = set_workspace_scope(raw_scope)
            except ValueError as exc:
                body = json.dumps(
                    {"error": f"无效的 X-Workspace-Scope 请求头：{exc}"},
                    ensure_ascii=False,
                ).encode("utf-8")
                await send(
                    {
                        "type": "http.response.start",
                        "status": 400,
                        "headers": [
                            (b"content-type", b"application/json; charset=utf-8"),
                            (b"content-length", str(len(body)).encode("ascii")),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return
        try:
            await self.app(scope, receive, send)
        finally:
            if token is not None:
                reset_workspace_scope(token)


def mount_mcp_servers(
    api: FastAPI,
    *,
    ais_repo: Any | None = None,
    spatial_repo: Any | None = None,
    analytics_service: Any | None = None,
    avoidance_service: Any | None = None,
    weather_repo: Any | None = None,
    chart_repo: Any | None = None,
    routing_service: Any | None = None,
    web_client: Any | None = None,
    prefix: str = "/mcp",
) -> dict[str, MCPServer]:
    """按依赖注入结果将 MCP 服务挂载到 FastAPI 应用，并返回已挂载服务映射供 lifespan 与启动预热使用。

    Args:
        api: 主 FastAPI 应用实例。
        ais_repo: 纯 AIS 只读仓储；传入时挂载 `/mcp/ais/`。
        spatial_repo: GFW 风格空间统计与台风三阶段对比仓储；传入时挂载 `/mcp/spatial/`。
        analytics_service: 科研分析与轨迹质控服务；传入时挂载 `/mcp/analytics/`。
        avoidance_service: 远海台风多策略避台服务（CVaR-HRL + Rolling DP）；传入时挂载 `/mcp/avoidance/`。
        weather_repo: 海洋气象与台风只读仓储；传入时挂载 `/mcp/weather/`。
        chart_repo: IHO S-100 电子海图只读仓储；传入时挂载 `/mcp/chart/`。
        routing_service: S-100 确定性路径规划与安全护栏服务；传入时挂载 `/mcp/routing/`。
        web_client: 联网搜索与抓网页客户端；传入时挂载 `/mcp/deepseek/`。
        prefix: 统一 URL 前缀，默认 `/mcp`。
    """
    base = prefix.rstrip("/")
    servers: dict[str, MCPServer] = {}
    if ais_repo is not None:
        servers["ais"] = build_ais_server(ais_repo)
    if spatial_repo is not None:
        servers["spatial"] = build_spatial_server(spatial_repo, weather_repo=weather_repo)
    if analytics_service is not None:
        servers["analytics"] = build_analytics_server(analytics_service)
    if avoidance_service is not None:
        servers["avoidance"] = build_avoidance_server(avoidance_service)
    if weather_repo is not None:
        servers["weather"] = build_weather_server(weather_repo, ais_repo=ais_repo)
    if chart_repo is not None:
        servers["chart"] = build_chart_server(chart_repo)
    if routing_service is not None:
        servers["routing"] = build_routing_server(routing_service)
    if web_client is not None:
        servers["deepseek"] = build_web_server(web_client)

    mounted: dict[str, MCPServer] = {}
    for name, server in servers.items():
        # 使用无状态 JSON 响应的 Streamable HTTP 子应用：免去跨请求会话粘滞，兼容多并发调用
        sub_app: Any = server.streamable_http_app(
            streamable_http_path="/",
            json_response=True,
            stateless_http=True,
        )
        if name == "ais":
            sub_app = _WorkspaceScopeASGI(sub_app)
        api.mount(f"{base}/{name}", sub_app, name=f"mcp-{name}")
        mounted[name] = server
    return mounted


async def collect_mounted_mcp_catalog(
    servers: Mapping[str, MCPServer],
    *,
    settings: Settings,
) -> list[dict[str, Any]]:
    """直接从进程内已挂载的 MCPServer 实例采集工具 Schema，用于应用启动零网络预热缓存。"""
    config_path = Path(settings.mcp_config_path)
    if not servers or not config_path.is_file():
        return []
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cfg_servers: dict[str, dict[str, Any]] = dict(raw.get("servers") or {})
    disabled = set(settings.disabled_mcp_servers)

    catalog: list[dict[str, Any]] = []
    for server_name, server in servers.items():
        entry = cfg_servers.get(server_name)
        if not entry or entry.get("disabled") or server_name in disabled:
            continue
        allowed_set = set(entry.get("allowed_tools") or ())
        readonly_set = set(entry.get("readonly_tools") or ())
        category = entry.get("category")
        for tool in await server.list_tools():
            if tool.name not in allowed_set:
                continue
            catalog.append(
                {
                    "name": f"{server_name}__{tool.name}",
                    "server": server_name,
                    "category": category,
                    "description": tool.description or "",
                    "input_schema": tool.input_schema,
                    "read_only": tool.name in readonly_set,
                }
            )
    return catalog


@asynccontextmanager
async def mcp_lifespan(servers: Mapping[str, MCPServer]) -> AsyncIterator[None]:
    """在 FastAPI 宿主的整个生命周期内托管所有已挂载 MCP 服务的 session manager。

    说明：FastAPI 挂载子应用时不会自动触发子应用的 lifespan，因此须在主应用 lifespan
    中用 `async with mcp_lifespan(mounted_servers):` 显式启动与优雅关闭。
    """
    async with AsyncExitStack() as stack:
        for server in servers.values():
            await stack.enter_async_context(server.session_manager.run())
        yield
