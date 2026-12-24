"""Global FastAPI exception handlers (equivalent to Spring @RestControllerAdvice)."""

from __future__ import annotations

import sqlite3
from typing import Any

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from ..common.exceptions import AppError, ErrorCode, redact_secrets, truncate_error


def error_response(
    status_code: int,
    message: str,
    *,
    include_code: bool = True,
    details: Any = None,
) -> JSONResponse:
    payload: dict[str, Any] = {"error": message}
    if include_code:
        payload["code"] = status_code
    if details is not None:
        payload["details"] = details
    return JSONResponse(payload, status_code=status_code)


def install_exception_handlers(api: FastAPI) -> None:
    """Register unified JSON exception handlers compatible with the frontend contract."""

    @api.exception_handler(AppError)
    async def handle_app_error(_request, exc: AppError) -> JSONResponse:
        return error_response(exc.code, exc.message)

    @api.exception_handler(ValueError)
    async def handle_value_error(_request, exc: ValueError) -> JSONResponse:
        return error_response(
            ErrorCode.INVALID_PARAM.status_code,
            truncate_error(redact_secrets(str(exc))),
        )

    @api.exception_handler(RequestValidationError)
    async def handle_validation_error(_request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"field": ".".join(map(str, err["loc"])), "message": err["msg"]}
            for err in exc.errors()
        ]
        err_code = ErrorCode.VALIDATION_FAILED
        return error_response(
            err_code.status_code,
            err_code.default_message,
            include_code=False,
            details=details,
        )

    @api.exception_handler(sqlite3.Error)
    async def handle_sqlite_error(_request, _exc: sqlite3.Error) -> JSONResponse:
        err_code = ErrorCode.DB_UNAVAILABLE
        return error_response(
            err_code.status_code,
            err_code.default_message,
            include_code=False,
        )

    @api.exception_handler(HTTPException)
    async def handle_http_error(_request, exc: HTTPException) -> JSONResponse:
        return error_response(
            exc.status_code,
            str(exc.detail),
            include_code=False,
        )
