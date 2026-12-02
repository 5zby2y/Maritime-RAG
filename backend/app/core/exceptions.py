"""Application errors and credential-safe error messages."""

import re


class AppError(Exception):
    """Base application error carrying a numeric status code and message."""

    code: int = 400
    message: str = "请求参数不合法"

    def __init__(self, message: str | None = None, *, code: int | None = None):
        if code is not None:
            self.code = code
        self.message = message or self.message
        super().__init__(self.message)


class NotFoundError(AppError):
    code = 404
    message = "资源不存在"


class ConflictError(AppError):
    code = 409
    message = "请求冲突"


def error_message(error: BaseException) -> str:
    """Convert any exception into a short, credential-safe message."""
    if isinstance(error, AppError):
        return str(error)[:1000]
    if isinstance(error, BaseExceptionGroup):
        return "；".join(dict.fromkeys(error_message(e) for e in error.exceptions))[
            :1000
        ]
    if isinstance(error, TimeoutError):
        return "连接或工具请求超时"
    if type(error).__name__ == "ConnectError":
        return "无法连接MCP服务，请检查网络、代理或服务状态"
    text = str(error).strip()
    text = re.sub(r"https?://\S+", "[服务地址]", text)
    text = re.sub(r"(?i)(bearer\s+|api[_-]?key[=: ]+)[^\s,;]+", r"\1[已隐藏]", text)
    name = type(error).__name__
    return f"{name}: {text}"[:1000] if text else name
