"""HTTP 中间件：浏览器同源写保护、API 禁缓存与 CORS 跨域。"""

from __future__ import annotations

from collections.abc import Sequence

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..common.exceptions import ErrorCode


def install_middlewares(api: FastAPI, allowed_origins: Sequence[str]) -> None:
    """注册浏览器同源写保护、API 禁缓存与 CORS 跨域中间件。"""
    origins = list(allowed_origins)
    allowed = set(origins)

    @api.middleware("http")
    async def browser_boundary_middleware(request: Request, call_next):
        origin = request.headers.get("origin")
        same_origin = origin == str(request.base_url).rstrip("/")
        if (
                request.method == "POST"
                and origin
                and origin not in allowed
                and not same_origin
        ):
            err_code = ErrorCode.FORBIDDEN_ORIGIN
            return JSONResponse(
                {"error": err_code.default_message},
                status_code=err_code.status_code,
            )
        response = await call_next(request)
        if request.url.path.startswith("/api/") and "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"
        return response

    api.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
