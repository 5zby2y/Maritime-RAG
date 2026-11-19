"""Application errors and credential-safe error messages."""

import asyncio
import re


class JobNotFound(ValueError):
    pass


def error_message(error):
    """Unwrap task groups without exposing credential-bearing URLs."""
    if isinstance(error, BaseExceptionGroup):
        return "；".join(dict.fromkeys(error_message(e) for e in error.exceptions))[:1000]
    if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return "连接或工具请求超时"
    if type(error).__name__ == "ConnectError":
        return "无法连接MCP服务，请检查网络、代理或服务状态"
    text = str(error) or type(error).__name__
    text = re.sub(r"https?://\S+", "[服务地址]", text)
    text = re.sub(r"(?i)(bearer\s+|api[_-]?key[=: ]+)[^\s,;]+", r"\1[已隐藏]", text)
    return f"{type(error).__name__}: {text}"[:1000]
