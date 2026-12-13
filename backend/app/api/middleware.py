"""Install browser request policies and consistent FastAPI error responses."""

import sqlite3
from urllib.parse import urlsplit

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from ..core.exceptions import AppError


def _is_same_origin(origin: str, request: Request) -> bool:
    parsed = urlsplit(origin)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    if origin == str(request.base_url).rstrip("/"):
        return True
    host = (
        (request.headers.get("x-forwarded-host") or request.headers.get("host") or "")
        .split(",")[0]
        .strip()
        .lower()
    )
    proto = (
        (request.headers.get("x-forwarded-proto") or request.url.scheme or "")
        .split(",")[0]
        .strip()
        .lower()
    )
    return (
        bool(host)
        and parsed.netloc.lower() == host
        and (parsed.scheme.lower() == proto or parsed.scheme.lower() == "https")
    )


def install_browser_boundary(api, allowed: list[str]) -> None:
    @api.middleware("http")
    async def local_browser_boundary(request: Request, call_next):
        origin = request.headers.get("origin")
        if (
            request.method == "POST"
            and origin
            and origin not in allowed
            and not _is_same_origin(origin, request)
        ):
            return JSONResponse({"error": "此页面来源未获允许"}, status_code=403)
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response


def install_exception_handlers(api) -> None:
    @api.exception_handler(AppError)
    async def app_error(_request, exc: AppError):
        return JSONResponse(
            {"code": exc.code, "error": exc.message}, status_code=exc.code
        )

    @api.exception_handler(ValueError)
    async def invalid_request(_request, exc):
        return JSONResponse({"code": 400, "error": str(exc)}, status_code=400)

    @api.exception_handler(RequestValidationError)
    async def invalid_body(_request, exc):
        errors = [
            {"field": ".".join(map(str, e["loc"])), "message": e["msg"]}
            for e in exc.errors()
        ]
        return JSONResponse(
            {"error": "请求参数不合法", "details": errors}, status_code=422
        )

    @api.exception_handler(sqlite3.Error)
    async def unavailable_store(_request, _exc):
        return JSONResponse(
            {"error": "会话数据暂时不可用，请稍后重试"}, status_code=500
        )

    @api.exception_handler(HTTPException)
    async def http_error(_request, exc):
        return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)
