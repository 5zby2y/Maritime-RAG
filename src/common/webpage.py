"""Read public static webpages for MCP tools."""

import ipaddress
import socket
from datetime import datetime, timezone
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup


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
    if not addresses or any(
        not ipaddress.ip_address(a[4][0]).is_global for a in addresses
    ):
        raise ValueError("网页读取仅允许公网地址")


def webpage_text(html):
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for tag in soup(["script", "style", "nav", "footer", "noscript"]):
        tag.decompose()
    return title, (soup.find("main") or soup.find("article") or soup).get_text(
        " ", strip=True
    )


def read_webpage(url: str, max_chars: int = 16000) -> dict:
    """读取公开网页的静态正文，返回URL、标题和文字。不能渲染JS或绕过登录，不支持PDF。"""
    if type(max_chars) is not int or not 1 <= max_chars <= 2_000_000:
        raise ValueError("max_chars须为1到2000000的整数")
    with httpx.Client(timeout=25, follow_redirects=False, trust_env=False) as client:
        for _ in range(5):
            public_url(url)
            with client.stream(
                "GET", url, headers={"User-Agent": "Maritime-RAG/1.0"}
            ) as response:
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
                html = b"".join(chunks).decode(
                    response.encoding or "utf-8", errors="replace"
                )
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
