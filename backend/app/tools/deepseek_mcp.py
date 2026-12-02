"""MCP server exposing DeepSeek search and fetch tools."""

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ..infra.deepseek_web import DeepSeekWeb

server = MCPServer("DeepSeek web tools")


@server.tool()
def web_search(query: str, limit: int = 3) -> dict:
    """使用 DeepSeek 搜索网页；返回摘要和链接，须读取网页正文后才可据此核实事实。limit为1到10。"""
    try:
        return DeepSeekWeb().search(query, limit)
    except (ValueError, RuntimeError) as exc:
        raise ToolError(str(exc)) from None


@server.tool()
def web_fetch(urls: list[str]) -> dict:
    """使用 DeepSeek 读取1到3个 HTTP/HTTPS 网页，返回标题、URL和正文。"""
    try:
        return DeepSeekWeb().fetch(urls)
    except (ValueError, RuntimeError) as exc:
        raise ToolError(str(exc)) from None
