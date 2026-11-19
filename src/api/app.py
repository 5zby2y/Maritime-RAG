"""FastAPI transport for the independent Maritime-RAG frontend."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.core.paths import PROJECT_ROOT

import argparse
from contextlib import asynccontextmanager
import logging
import os
import sqlite3

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.concurrency import run_in_threadpool

from src.api.routers import chat, sessions, sources, system
from src.core.errors import JobNotFound
from src.services.chat_service import ChatService
from src.core.settings import read_env


def create_app(service=None, *, origins=None):
    """Inject a service for isolated tests; initialize real storage at startup."""
    @asynccontextmanager
    async def lifespan(api):
        if api.state.chat is None:
            api.state.chat = ChatService(PROJECT_ROOT / "config/mcp.json")
        if not await run_in_threadpool(api.state.chat.prepare):
            logging.getLogger(__name__).warning("模型配置暂不可用，请检查 DeepSeek 本地配置。")
        yield
        api.state.chat.shutdown()

    api = FastAPI(title="Maritime RAG API", version="1.0.0", lifespan=lifespan)
    api.state.chat = service
    config = {**read_env(PROJECT_ROOT / ".env"), **os.environ}
    allowed = origins if origins is not None else [
        item.strip() for item in config.get(
            "MARITIME_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
        ).split(",") if item.strip()
    ]
    api.add_middleware(CORSMiddleware, allow_origins=allowed,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @api.middleware("http")
    async def local_browser_boundary(request: Request, call_next):
        # CORS alone does not prevent a disallowed browser from sending a write.
        origin = request.headers.get("origin")
        local_docs = (request.url.hostname in {"127.0.0.1", "localhost"}
                      and origin == str(request.base_url).rstrip("/"))
        if request.method == "POST" and origin and origin not in allowed and not local_docs:
            return JSONResponse({"error": "此页面来源未获允许"}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @api.exception_handler(JobNotFound)
    async def missing_job(_request, exc):
        return JSONResponse({"error": str(exc)}, status_code=404)

    @api.exception_handler(ValueError)
    async def invalid_request(_request, exc):
        return JSONResponse({"error": str(exc)}, status_code=400)

    @api.exception_handler(RequestValidationError)
    async def invalid_body(_request, exc):
        errors = [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()]
        return JSONResponse({"error": "请求参数不合法", "details": errors}, status_code=422)

    @api.exception_handler(sqlite3.Error)
    async def unavailable_store(_request, _exc):
        return JSONResponse({"error": "会话数据暂时不可用，请稍后重试"}, status_code=500)

    @api.exception_handler(HTTPException)
    async def http_error(_request, exc):
        return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)

    for router in (system.router, sessions.router, chat.router, sources.router):
        api.include_router(router)

    return api


app = create_app()


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/mcp.json")
    args = parser.parse_args()
    app.state.chat = ChatService(args.config)
    print(f"API 文档：http://{args.host}:{args.port}/docs")
    # Jobs live in memory: one worker owns task registration, polling and cancel.
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
