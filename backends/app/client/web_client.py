"""全异步联网搜索与网页正文抓取客户端（基于 httpx.AsyncClient，内置公网 URL 校验）。"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
from typing import Any
from urllib.parse import urlsplit

import httpx

from ..common.exceptions import AppError, ErrorCode, error_message, redact_secrets
from ..config.settings import Settings

logger = logging.getLogger(__name__)

DEFAULT_WEB_TOOLS_BASE = "https://api.deepseek.com/v1/tools"
MAX_SEARCH_RESULTS = 10
MAX_FETCH_URLS = 5
MAX_FETCH_CHARS = 8_000
MAX_SNIPPET_CHARS = 2_000

_BLOCKED_SUFFIXES = (".local", ".internal", ".localhost", ".lan", ".home.arpa")
_BLOCKED_HOSTS = frozenset({"localhost", "metadata.google.internal"})
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _public_domain(url: str) -> str:
    """校验公网 HTTP/HTTPS URL（拦截内网/本机/非公网 IP），返回去 www. 主域名。"""
    parsed = urlsplit(url)
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if (
        len(url) > 8192
        or parsed.scheme not in ("http", "https")
        or not host
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("网页地址须为无用户名和密码的 HTTP/HTTPS URL")
    _ = parsed.port
    if host in _BLOCKED_HOSTS or host.endswith(_BLOCKED_SUFFIXES):
        raise ValueError(f"不支持抓取本机或内网地址：{host}")

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        labels = host.split(".")
        if (
            len(labels) < 2
            or not all(_DNS_LABEL_RE.match(lb) for lb in labels)
            or labels[-1].isdigit()
            or all(lb.isdigit() or lb.startswith("0x") for lb in labels)
        ):
            raise ValueError(f"不支持抓取非公网或非法域名：{host}") from None
        return host.removeprefix("www.")
    if not ip.is_global or ip.is_multicast:
        raise ValueError(f"不支持抓取非公网 IP 地址：{host}")
    return host


def _http_status_error(status: int) -> AppError:
    msg = f"联网接口 HTTP {status}，请检查额度、密钥和服务状态"
    if status == 429:
        return AppError(ErrorCode.RATE_LIMITED, msg)
    if status == 504:
        return AppError(ErrorCode.REQUEST_TIMEOUT, msg)
    return AppError(ErrorCode.SERVICE_UNAVAILABLE, msg, retryable=status >= 500)


class WebClient:
    """DeepSeek 联网搜索与网页抓取异步客户端。"""

    def __init__(self, settings: Settings | None = None) -> None:
        cfg = settings or Settings.load()
        self._api_key = cfg.deepseek_api_key.get_secret_value().strip()
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(25.0, connect=10.0))

    async def _post(self, endpoint: str, body: dict[str, Any]) -> dict[str, Any]:
        if not self._api_key:
            raise AppError(ErrorCode.CONFIG_ERROR, "未配置 DEEPSEEK_API_KEY")
        url = f"{DEFAULT_WEB_TOOLS_BASE}/{endpoint}"
        headers = {"Authorization": f"Bearer {self._api_key}"}

        for attempt in range(2):
            try:
                resp = await self._client.post(url, json=body, headers=headers)
                if resp.status_code != 200:
                    raise _http_status_error(resp.status_code)
            except (httpx.HTTPError, AppError) as exc:
                err = (
                    exc
                    if isinstance(exc, AppError)
                    else AppError(
                        ErrorCode.REQUEST_TIMEOUT if isinstance(exc, httpx.TimeoutException) else ErrorCode.SERVICE_UNAVAILABLE,
                        "联网请求超时，请稍后重试" if isinstance(exc, httpx.TimeoutException) else "联网请求失败，请检查网络连接",
                    )
                )
                if not err.retryable or attempt == 1:
                    raise err from (None if err is exc else exc)
                logger.warning("联网接口 %s 异常（%s），1 秒后重试", endpoint, err.message)
                await asyncio.sleep(1.0)
                continue

            try:
                data = resp.json()
                if not isinstance(data, dict):
                    raise TypeError
                return data
            except (ValueError, TypeError) as exc:
                raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "联网接口返回无效 JSON", retryable=False) from exc

        raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "联网请求失败，请稍后重试")

    async def search(self, query: str, limit: int = 3) -> dict[str, Any]:
        """搜索互联网公开网页并过滤内网链接。"""
        cleaned = (query or "").strip()
        if not cleaned or not 1 <= limit <= MAX_SEARCH_RESULTS:
            raise ValueError(f"搜索词不能为空，limit 须为 1 到 {MAX_SEARCH_RESULTS}")

        data = await self._post("search", {"query": cleaned[:128], "count": limit, "need_content": False})
        results = data.get("results")
        if not isinstance(results, list):
            raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "搜索结果结构无效", retryable=False)

        sources: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in results:
            url = str(row.get("url") or "").strip()
            text = str(row.get("summary") or row.get("snippet") or "").strip()
            if not text or url in seen:
                continue
            try:
                domain = _public_domain(url)
            except ValueError:
                continue
            seen.add(url)
            sources.append(
                {
                    "title": str(row.get("title") or "").strip() or domain,
                    "url": url,
                    "domain": domain,
                    "text": text[:MAX_SNIPPET_CHARS],
                    "source_type": "search_snippet",
                    "published_at": row.get("date"),
                }
            )
            if len(sources) >= limit:
                break
        return {"sources": sources}

    async def _fetch_one(self, url: str, domain: str) -> dict[str, Any]:
        data = await self._post("fetch", {"url": url})
        content = data.get("content")
        if not isinstance(content, str) or not content.strip():
            raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "网页未返回正文", retryable=False)
        return {
            "title": str(data.get("title") or "").strip() or domain,
            "url": url,
            "domain": domain,
            "text": content[:MAX_FETCH_CHARS],
            "truncated": len(content) > MAX_FETCH_CHARS,
            "source_type": "webpage",
        }

    async def fetch(self, urls: list[str]) -> dict[str, Any]:
        """并发抓取 1~5 个公网网页正文。"""
        cleaned = list(dict.fromkeys(str(u or "").strip() for u in urls))
        if not 1 <= len(cleaned) <= MAX_FETCH_URLS:
            raise ValueError(f"每次读取 1 到 {MAX_FETCH_URLS} 个网页")
        targets = [(u, _public_domain(u)) for u in cleaned]
        outcomes = await asyncio.gather(*(self._fetch_one(u, d) for u, d in targets), return_exceptions=True)

        sources, errors = [], []
        for (url, _), out in zip(targets, outcomes, strict=True):
            if isinstance(out, asyncio.CancelledError):
                raise out
            if isinstance(out, BaseException):
                errors.append(f"{redact_secrets(url)}: {error_message(out)}")
            else:
                sources.append(out)
        if not sources:
            raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "；".join(errors), retryable=False)
        return {"sources": sources, "errors": errors}

    async def aclose(self) -> None:
        await self._client.aclose()
