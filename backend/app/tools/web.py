"""Expose the DeepSeek web client through MCP tools."""

from urllib.parse import urlsplit

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ..models.llm import DeepSeekConfig


class DeepSeekWeb:
    def __init__(self, config=None):
        self.config = config or DeepSeekConfig.load()

    def _post(self, endpoint, body):
        try:
            response = httpx.post(
                "https://api.deepseek.com/v1/tools/" + endpoint,
                json=body,
                headers={"Authorization": "Bearer " + self.config.api_key},
                timeout=httpx.Timeout(25, connect=10),
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"DeepSeek 联网接口 HTTP {response.status_code}，请检查额度、密钥和服务状态"
                )
            data = response.json()
            if not isinstance(data, dict):
                raise TypeError
            return data
        except httpx.HTTPError:
            raise RuntimeError("DeepSeek 联网请求失败或超时") from None
        except (ValueError, TypeError):
            raise RuntimeError("DeepSeek 联网接口返回无效 JSON") from None

    def search(self, query: str, limit: int = 3):
        if not query.strip() or not 1 <= limit <= 10:
            raise ValueError("搜索词不能为空，limit 须为1到10")
        data = self._post(
            "search",
            {"query": query.strip()[:128], "count": limit, "need_content": False},
        )
        results = data.get("results")
        if results is None or not isinstance(results, list):
            raise RuntimeError("DeepSeek 搜索结果结构无效")
        sources = []
        for row in results[:limit]:
            text = (
                (row.get("summary") or row.get("snippet") or "").strip()
                if isinstance(row, dict)
                else ""
            )
            if not text:
                continue
            sources.append(
                {
                    "title": row.get("title", ""),
                    "url": row.get("url"),
                    "text": text[:6000],
                    "source_type": "search_snippet",
                    "published_at": row.get("date"),
                }
            )
        return {"sources": sources}

    def fetch(self, urls: list[str]):
        if not 1 <= len(urls) <= 3:
            raise ValueError("每次读取1到3个网页")
        for url in urls:
            parsed = urlsplit(url)
            if (
                len(url) > 8192
                or parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username
                or parsed.password
            ):
                raise ValueError("网页地址须为无用户名和密码的 HTTP/HTTPS URL")
        sources, errors = [], []
        for url in urls:
            try:
                data = self._post("fetch", {"url": url})
                content = data.get("content")
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError("网页未返回正文")
                sources.append(
                    {
                        "title": data.get("title", ""),
                        "url": url,
                        "text": content[:16000],
                        "source_type": "webpage",
                    }
                )
            except RuntimeError as exc:
                errors.append(str(exc))
        if not sources:
            raise RuntimeError("；".join(errors))
        return {"sources": sources, "errors": errors}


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
