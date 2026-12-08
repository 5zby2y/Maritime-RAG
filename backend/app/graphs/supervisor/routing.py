"""Lightweight deterministic guards: greeting fast-path, web tool check, and primary evidence filter."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

GREETING = re.compile(
    r"(?:你好|您好|嗨|哈喽|早上好|下午好|晚上好|谢谢|多谢|再见|hello|hi|hey|thanks|thank you)[!！。.,，?？\s]*",
    re.IGNORECASE,
)


def is_greeting(question: str) -> bool:
    return bool(GREETING.fullmatch(question.strip()))


def is_web_tool(name: str) -> bool:
    return name.endswith(("__web_search", "__web_fetch"))


def source_is_primary_enough(source: dict) -> bool:
    if source.get("source_type") == "search_snippet":
        return False
    if str(source.get("tool", "")).startswith("deepseek__"):
        url = source.get("url")
        if not isinstance(url, str) or urlsplit(url).scheme not in ("http", "https"):
            return False
        return source.get("source_type") == "webpage"
    return True
