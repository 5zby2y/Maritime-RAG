"""Assemble the FastAPI service, MCP servers and built frontend."""

import argparse
import logging
import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .api.middleware import install_browser_boundary, install_exception_handlers
from .api.routes import chat_router, knowledge_router
from .core.config import CONFIG_DIR, FRONTEND_DIST_DIR, configure_logging, read_settings
from .rag.retriever import close_shared_engine
from .services.chat_service import ChatService
from .tools import ais_mcp, web

MCP_SERVERS = {
    "ais": ais_mcp.server,
    "deepseek": web.server,
}


def mount_mcp_servers(api: FastAPI, prefix: str = "/mcp") -> list:
    """Mount all Streamable HTTP MCP apps on a FastAPI app and return their servers."""
    base = prefix.rstrip("/")
    mounted = []
    for name, server in MCP_SERVERS.items():
        sub_app = server.streamable_http_app(
            streamable_http_path="/",
            json_response=True,
            stateless_http=True,
        )
        api.mount(f"{base}/{name}", sub_app, name=f"mcp-{name}")
        mounted.append(server)
    return mounted


@asynccontextmanager
async def mcp_lifespan(servers: list):
    """Run Streamable HTTP session managers for the lifetime of the host process."""
    async with AsyncExitStack() as stack:
        for server in servers:
            await stack.enter_async_context(server.session_manager.run())
        yield


def _mount_frontend(api: FastAPI, dist_dir: Path) -> None:
    index_file = dist_dir / "index.html"
    if not index_file.is_file():
        return
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        api.mount("/assets", StaticFiles(directory=assets_dir), name="frontend-assets")

    dist_root = dist_dir.resolve()

    @api.get("/{full_path:path}", include_in_schema=False)
    def serve_frontend(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="接口不存在")
        if full_path:
            candidate = (dist_root / full_path).resolve()
            if candidate.is_relative_to(dist_root) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index_file)


def create_app(service=None, *, origins=None, frontend_dist: Path = FRONTEND_DIST_DIR):
    mounted_mcp: list = []

    @asynccontextmanager
    async def lifespan(api):
        if api.state.chat is None:
            api.state.chat = ChatService(CONFIG_DIR / "mcp.json")
        if not await run_in_threadpool(api.state.chat.prepare):
            logging.getLogger(__name__).warning(
                "模型配置暂不可用，请检查 DeepSeek 本地配置。"
            )
        async with mcp_lifespan(mounted_mcp):
            try:
                yield
            finally:
                api.state.chat.shutdown()
                close_shared_engine()

    api = FastAPI(title="Maritime RAG API", version="1.0.0", lifespan=lifespan)
    api.state.chat = service
    config = read_settings()
    allowed = (
        origins
        if origins is not None
        else [
            item.strip()
            for item in config.get(
                "MARITIME_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
            ).split(",")
            if item.strip()
        ]
    )
    # 添加拦截器
    api.add_middleware(
        CORSMiddleware,
        allow_origins=allowed,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    install_browser_boundary(api, allowed)
    install_exception_handlers(api)
    api.include_router(chat_router)
    api.include_router(knowledge_router)
    mounted_mcp.extend(mount_mcp_servers(api))
    _mount_frontend(api, frontend_dist)
    return api


app = create_app()


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "mcp.json")
    args = parser.parse_args()
    configure_logging()
    base_url = f"http://{args.host}:{args.port}"
    os.environ.setdefault("MCP_BASE_URL", f"{base_url}/mcp")
    app.state.chat = ChatService(args.config)
    if (FRONTEND_DIST_DIR / "index.html").is_file():
        print(f"应用地址：{base_url}")
    print(f"API 文档：{base_url}/docs")
    print(f"HTTP MCP：{base_url}/mcp/ais/ | {base_url}/mcp/deepseek/")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
