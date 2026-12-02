"""Global FastAPI exception handlers returning unified JSON error payloads."""

import sqlite3

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from ..core.exceptions import AppError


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
