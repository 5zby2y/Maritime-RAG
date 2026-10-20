"""Local MCP server: knowledge retrieval, web tools and a custom calculation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime  # noqa: F401 - bootstrap sibling imports

import atexit
from datetime import datetime, timezone
import ipaddress
import math
import socket
from urllib.parse import urlsplit, urljoin
import httpx
from bs4 import BeautifulSoup
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from functools import wraps

server = MCPServer("Maritime tools")
import maritime_tools


def expected_tool_errors(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            raise ToolError(str(exc)) from None
        except (httpx.HTTPError, socket.gaierror):
            raise ToolError("网络请求失败，请检查网页地址与网络连接") from None

    return wrapped


for _name in (
    "query_ship_track",
    "query_weather",
    "compare_routes",
    "detect_deviation",
    "calculate_cpa_tcpa",
    "query_port",
):
    server.tool()(expected_tool_errors(getattr(maritime_tools, _name)))
_engine = None
_client = None


def _deepseek_client():
    """Reuse one client; loading credentials per query reads the registry again."""
    global _client
    if _client is None:
        from deepseek_client import DeepSeekClient, DeepSeekConfig

        _client = DeepSeekClient(DeepSeekConfig.load())
    return _client


@server.tool()
def knowledge_search(
    query: str, top_k: int = 5, source_file: str | None = None, rerank: bool = False
) -> dict:
    """Hybrid检索本地知识库；rerank=true会额外调用模型重排候选。"""
    global _engine
    if not 1 <= top_k <= 10:
        raise ToolError("top_k必须为1到10")
    if _engine is None:
        from search import SearchEngine

        _engine = SearchEngine()
        atexit.register(_engine.close)
    from evidence import prepare_evidence
    from rag_retrieval import is_comparison_question, retrieve_evidence

    if is_comparison_question(query) or rerank:
        result = retrieve_evidence(
            _engine, query, _deepseek_client(), top_k=top_k, source_file=source_file, rerank=rerank
        )
    else:
        result = _engine.search(query, top_k=top_k, source_file=source_file)
    return {
        "sources": prepare_evidence(result["results"]),
        "run_id": result["run_id"],
        "strategy": result.get("strategy"),
        "mode": result.get("mode"),
    }


def public_url(url):
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("仅允许无凭据的HTTP/HTTPS网页地址")
    addresses = socket.getaddrinfo(
        parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
    )
    if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
        raise ValueError("网页读取仅允许公网地址")


def webpage_text(html):
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for tag in soup(["script", "style", "nav", "footer", "noscript"]):
        tag.decompose()
    return title, (soup.find("main") or soup.find("article") or soup).get_text(" ", strip=True)


@server.tool()
@expected_tool_errors
def read_webpage(url: str, max_chars: int = 16000) -> dict:
    """读取公开网页的静态正文，返回URL、标题和文字。不能渲染JS或绕过登录，不支持PDF。"""
    if type(max_chars) is not int or not 1 <= max_chars <= 2_000_000:
        raise ValueError("max_chars须为1到2000000的整数")
    with httpx.Client(timeout=25, follow_redirects=False, trust_env=False) as client:
        for _ in range(5):
            public_url(url)
            with client.stream("GET", url, headers={"User-Agent": "Maritime-RAG/1.0"}) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                response.raise_for_status()
                if not any(
                    t in response.headers.get("content-type", "").lower()
                    for t in ("text/html", "text/plain")
                ):
                    raise ValueError("仅支持HTML或纯文本网页")
                chunks, size = [], 0
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > 2_000_000:
                        raise ValueError("网页超过2MB读取上限")
                    chunks.append(chunk)
                html = b"".join(chunks).decode(response.encoding or "utf-8", errors="replace")
                if "text/plain" in response.headers.get("content-type", "").lower():
                    title, text = "", html.strip()
                else:
                    title, text = webpage_text(html)
                return {
                    "sources": [
                        {
                            "title": title,
                            "url": url,
                            "text": text[:max_chars],
                            "truncated": len(text) > max_chars,
                            "source_type": "webpage",
                            "retrieved_at": datetime.now(timezone.utc).isoformat(),
                        }
                    ]
                }
    raise ValueError("网页重定向次数过多")


@server.tool()
def speed_convert(value: float, from_unit: str = "knots", to_unit: str = "km/h") -> dict:
    """自定义工具示例：换算船速，支持knots（节）、km/h、m/s。"""
    factors = {"knots": 1.852, "km/h": 1.0, "m/s": 3.6}
    if not math.isfinite(value) or value < 0 or from_unit not in factors or to_unit not in factors:
        raise ToolError("速度须为非负有限数，单位须为knots、km/h或m/s")
    return {
        "value": value * factors[from_unit] / factors[to_unit],
        "unit": to_unit,
        "input": {"value": value, "unit": from_unit},
    }


if __name__ == "__main__":
    server.run()
