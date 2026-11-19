"""Local MCP server: knowledge retrieval, web tools and a custom calculation."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import atexit
import math
import socket
from functools import wraps

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from src.tools import maritime_tools
from src.common.webpage import read_webpage as fetch_webpage

server = MCPServer("Maritime tools")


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
        from src.clients.deepseek_client import DeepSeekClient, DeepSeekConfig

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
        from src.rag.search import SearchEngine

        _engine = SearchEngine()
        atexit.register(_engine.close)
    from src.rag.evidence import prepare_evidence
    from src.rag.rag_retrieval import is_comparison_question, retrieve_evidence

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


@server.tool()
@expected_tool_errors
def read_webpage(url: str, max_chars: int = 16000) -> dict:
    """读取公开网页的静态正文，返回URL、标题和文字。不能渲染JS或绕过登录，不支持PDF。"""
    return fetch_webpage(url, max_chars=max_chars)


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
