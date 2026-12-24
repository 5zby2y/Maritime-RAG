"""MCP 工具定义包（公共装饰器、AIS、海洋气象与 Web 服务端工具）。"""

from .ais_tool import build_ais_server
from .common import mcp_tool, validate_time_window
from .weather_tool import build_weather_server
from .web_tool import build_web_server

__all__ = [
    "build_ais_server",
    "build_weather_server",
    "build_web_server",
    "mcp_tool",
    "validate_time_window",
]
