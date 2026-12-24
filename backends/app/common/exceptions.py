"""统一错误码（ErrorCode）、业务异常（AppError）与安全错误格式化工具。

BaseException
├── SystemExit / KeyboardInterrupt / GeneratorExit
├── BaseExceptionGroup                    # 并发异常组 -> error_message 递归拆包去重
└── Exception
    ├── AppError                          # 本项目唯一自定义业务异常（绑定 ErrorCode）
    ├── ValueError                        # 参数值异常 -> 全局拦截返回 400
    ├── OSError (TimeoutError / ConnectionError / FileNotFoundError)
    ├── sqlite3.Error                     # SQLite 异常 -> 全局拦截返回 500
    ├── RequestValidationError            # FastAPI 校验异常 -> 全局拦截返回 422
    └── HTTPException                     # HTTP 异常 -> 按原状态码返回
"""

from __future__ import annotations

import re
from enum import Enum

MAX_ERROR_CHARS = 500

URL_PATTERN = re.compile(r"https?://\S+")
SECRET_PATTERN = re.compile(
    r"(?i)(bearer\s+|(?:api[_-]?key|x-api-key|token|secret|password)\s*[=:]\s*)[^\s,;]+"
)


class ErrorCode(Enum):
    """统一 HTTP 状态码、默认提示文案与默认是否可重试标记。"""

    INVALID_PARAM = (400, "请求参数不合法", False)
    FORBIDDEN_ORIGIN = (403, "此页面来源未获允许", False)
    NOT_FOUND = (404, "资源不存在", False)
    CONFLICT = (409, "请求冲突", False)
    VALIDATION_FAILED = (422, "请求参数不合法", False)
    RATE_LIMITED = (429, "请求过于频繁，请稍后重试", True)
    CONFIG_ERROR = (500, "服务配置不可用", False)
    DB_UNAVAILABLE = (500, "会话数据暂时不可用，请稍后重试", True)
    SERVICE_UNAVAILABLE = (503, "依赖服务暂不可用", True)
    REQUEST_TIMEOUT = (504, "连接或工具请求超时", True)

    @property
    def status_code(self) -> int:
        return self.value[0]

    @property
    def default_message(self) -> str:
        return self.value[1]

    @property
    def retryable(self) -> bool:
        return self.value[2]


class AppError(Exception):
    """唯一自定义业务异常（等价于 Spring Boot BizException）。"""

    def __init__(
        self,
        error_code: ErrorCode = ErrorCode.INVALID_PARAM,
        message: str | None = None,
        *,
        retryable: bool | None = None,
    ) -> None:
        self.error_code = error_code
        self.code = error_code.status_code
        self.message = message or error_code.default_message
        self.retryable = (
            retryable if retryable is not None else error_code.retryable
        )
        super().__init__(self.message)


def truncate_error(text: str, limit: int = MAX_ERROR_CHARS) -> str:
    """超长报错按换行或单词边界截断并补 '...'。"""
    if len(text) <= limit:
        return text
    cut = text[: limit - 3]
    for sep in ("\n", " "):
        pos = cut.rfind(sep)
        if pos >= limit // 2:
            cut = cut[:pos]
            break
    return cut.rstrip() + "..."


def redact_secrets(text: str) -> str:
    """抹除异常文本中的 URL 与密钥/密码值。"""
    cleaned = URL_PATTERN.sub("[服务地址]", text.strip())
    return SECRET_PATTERN.sub(r"\1[已隐藏]", cleaned)


def error_message(error: BaseException) -> str:
    """将后台任务、SSE 或工具内部异常转为简短安全的提示文本。"""
    if isinstance(error, AppError):
        return truncate_error(error.message)
    if isinstance(error, BaseExceptionGroup):
        parts = dict.fromkeys(error_message(item) for item in error.exceptions)
        return truncate_error("；".join(parts))
    if isinstance(error, TimeoutError):
        return ErrorCode.REQUEST_TIMEOUT.default_message
    if isinstance(error, ConnectionError) or type(error).__name__ == "ConnectError":
        return ErrorCode.SERVICE_UNAVAILABLE.default_message

    text = redact_secrets(str(error))
    name = type(error).__name__
    return truncate_error(f"{name}: {text}") if text else name
