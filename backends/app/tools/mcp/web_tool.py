"""互联网搜索与原网页正文抓取工具集（构建 /mcp/deepseek/ MCP 服务）。"""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server import MCPServer
from pydantic import Field

from ...client.web_client import MAX_FETCH_URLS, MAX_SEARCH_RESULTS
from .common import mcp_tool

SearchQuery = Annotated[str, Field(min_length=1, description="联网搜索关键词或问题短语。")]
SearchLimit = Annotated[int, Field(ge=1, le=MAX_SEARCH_RESULTS, description="返回候选结果条数。")]
FetchUrls = Annotated[
    list[str],
    Field(
        min_length=1,
        max_length=MAX_FETCH_URLS,
        description=f"待抓取正文的 HTTP/HTTPS 网页 URL 列表（1~{MAX_FETCH_URLS} 个）。",
    ),
]


def build_web_server(web_client: Any) -> MCPServer:
    """构建联网搜索与原网页抓取 MCP 服务（通过依赖注入传入 WebClient）。"""
    server = MCPServer("DeepSeek web tools")

    @mcp_tool(server)
    async def web_search(query: SearchQuery, limit: SearchLimit = 3) -> dict[str, Any]:
        """搜索互联网公开网页，返回候选链接、标题与摘要。
        适用于最新信息、外部资料补充与权威来源发现；核实法规条款、精确数据或现行效力时须进一步调用 web_fetch。"""
        return await web_client.search(query, limit)

    @mcp_tool(server)
    async def web_fetch(urls: FetchUrls) -> dict[str, Any]:
        """抓取指定 HTTP/HTTPS 网页正文，返回标题、URL 与正文文本。
        已知目标链接时直接调用，无需重复搜索；不支持内网地址。"""
        return await web_client.fetch(urls)

    return server
