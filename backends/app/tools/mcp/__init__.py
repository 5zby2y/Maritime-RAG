"""MCP 工具定义包（公共装饰器、AIS、海洋气象、S-100 电子海图、路径规划与 Web 服务端工具）。"""

from .ais_tool import build_ais_server
from .chart_tool import build_chart_server
from .common import mcp_tool, validate_time_window
from .routing_tool import build_routing_server
from .weather_tool import build_weather_server
from .web_tool import build_web_server

__all__ = [
    "build_ais_server",
    "build_chart_server",
    "build_routing_server",
    "build_weather_server",
    "build_web_server",
    "mcp_tool",
    "validate_time_window",
]
