"""Maritime-RAG 的 FastAPI 应用工厂与命令行入口。"""

from __future__ import annotations

import argparse
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from observability import flush_traces

from .agent.runtime import AgentRuntime
from .algorithms.registry import build_default_model_registry
from .client.web_client import WebClient
from .config.container import AppContainer
from .config.logging import configure_logging
from .config.settings import DEFAULT_MCP_CONFIG, Settings
from .controller import chart_controller, chat_controller, knowledge_controller, vts_controller
from .handler.exception_handler import install_exception_handlers
from .handler.middleware import install_middlewares
from .rag.retriever import HybridRetriever
from .repository.ais_repo import AISRepository
from .repository.chart_repo import ChartRepository
from .repository.file_storage import LocalFileStorage
from .repository.plan_store import PlanStore
from .repository.postgres_repo import DatabaseConfig
from .repository.session_repo import SessionRepository
from .repository.spatial_repo import SpatialRepository
from .repository.weather_repo import WeatherRepository
from .service.analytics_service import AnalyticsService
from .service.avoidance_service import TyphoonAvoidanceService
from .service.chat_service import ChatService
from .service.knowledge_service import KnowledgeService
from .service.routing_service import RoutingService
from .tools.mcp_servers import (
    collect_mounted_mcp_catalog,
    mcp_lifespan,
    mount_mcp_servers,
)

logger = logging.getLogger(__name__)


def build_container(settings: Settings | None = None) -> AppContainer:
    """显式装配共享依赖，每个应用实例只创建一套。"""
    cfg = settings or Settings.load()
    db_config = DatabaseConfig.from_settings(cfg)
    retriever = HybridRetriever(db_config)
    files = LocalFileStorage()
    sessions = SessionRepository()
    runtime = AgentRuntime(
        settings=cfg, session_repo=sessions, retriever=retriever, file_storage=files,
    )
    chart_repo = ChartRepository(
        cfg.chart_data_dir,
        opens100_bridge_bin=cfg.opens100_bridge_bin,
        opens100_fc_path=cfg.opens100_fc_path,
    )
    plan_store = PlanStore()
    ais_repo = AISRepository(cfg.ais_data_dir)
    spatial_repo = SpatialRepository(ais_repo)
    weather_repo = WeatherRepository(cfg.weather_data_dir, ais_data_dir=cfg.ais_data_dir)
    model_registry = build_default_model_registry(cfg)
    analytics_service = AnalyticsService(ais_repo, model_registry, weather_repo=weather_repo)
    avoidance_service = TyphoonAvoidanceService(cfg, model_registry)
    return AppContainer(
        settings=cfg,
        agent_runtime=runtime,
        retriever=retriever,
        chat_service=ChatService(session_repo=sessions, agent_runtime=runtime),
        knowledge_service=KnowledgeService(
            settings=cfg, retriever=retriever, file_storage=files, db_config=db_config,
        ),
        ais_repo=ais_repo,
        spatial_repo=spatial_repo,
        weather_repo=weather_repo,
        chart_repo=chart_repo,
        routing_service=RoutingService(chart_repo, plan_store=plan_store),
        model_registry=model_registry,
        analytics_service=analytics_service,
        avoidance_service=avoidance_service,
        web_client=WebClient(cfg),
    )


async def _warmup_mcp_cache(
        runtime: Any, mounted_mcp: dict[str, Any], settings: Settings,
) -> None:
    """从已挂载的 MCP 服务收集工具定义，预热失败时保留按需发现。"""
    if not mounted_mcp or runtime is None:
        return
    try:
        catalog = await collect_mounted_mcp_catalog(mounted_mcp, settings=settings)
        if catalog:
            count = runtime.seed_mcp_cache(catalog)
            logger.info("MCP 预热完成，已缓存 %d 个工具（挂载 %d 个服务）", count, len(mounted_mcp))
    except Exception:
        logger.exception("MCP 预热失败，将在首次请求时按需发现")


def create_app(settings: Settings | None = None) -> FastAPI:
    """装配 HTTP 接口和 MCP 子应用。"""
    container = build_container(settings)
    cfg = container.settings

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            if container.chat_service and not container.chat_service.prepare():
                logger.warning("模型配置暂不可用，请检查 DeepSeek API 密钥配置。")
            async with mcp_lifespan(app.state.mounted_mcp):
                await _warmup_mcp_cache(container.agent_runtime, app.state.mounted_mcp, cfg)
                yield
        finally:
            await container.aclose()
            flush_traces()

    # 创建 FastAPI 应用实例，并登记生命周期函数（此时仅创建对象，不监听端口）
    api = FastAPI(title="Maritime RAG API", version="3.6.0", lifespan=lifespan)
    # 将依赖容器挂到 app.state 自定义属性，供各接口 Controller 按请求取用
    api.state.container = container
    # 挂载 AIS / 空间分析 / 科研分析 / 远海避台 / 气象 / 电子海图 / 路径规划 / 联网 MCP 子应用
    api.state.mounted_mcp = mount_mcp_servers(
        api,
        ais_repo=container.ais_repo,
        spatial_repo=container.spatial_repo,
        analytics_service=container.analytics_service,
        avoidance_service=container.avoidance_service,
        weather_repo=container.weather_repo,
        chart_repo=container.chart_repo,
        routing_service=container.routing_service,
        web_client=container.web_client,
    )
    # 注册 CORS 跨域与浏览器来源保护中间件
    install_middlewares(api, cfg.cors_origins)
    # 注册全局统一 JSON 异常处理器
    install_exception_handlers(api)
    # 注册聊天会话/流式问答路由、知识库检索/PDF/附件下载路由、S-100 海图大屏与 VTS 态势路由
    api.include_router(chat_controller.router)
    api.include_router(knowledge_controller.router)
    api.include_router(chart_controller.router)
    api.include_router(vts_controller.router)
    return api


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析后端 Web 服务命令行参数。"""
    parser = argparse.ArgumentParser(description="解析启动参数，启动单个 FastAPI 实例。")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", type=Path, default=DEFAULT_MCP_CONFIG)
    return parser.parse_args(argv)


def build_base_url(host: str, port: int) -> str:
    """根据监听地址与端口构造本地访问根地址。"""
    return f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}"


def main(argv: Sequence[str] | None = None) -> None:
    """后端命令行总入口：解析参数 → 加载配置 → 组装应用 → 启动 Uvicorn 监听服务。"""
    # 延迟导入 uvicorn：避免在测试或仅导入 create_app/build_container 时额外加载服务器模块
    import uvicorn

    # 1. 解析命令行参数（--host、--port、--config）；argv 为 None 时默认读取 sys.argv
    args = parse_args(argv)
    # 2. 拼出本机可访问的根地址（若监听 0.0.0.0 会转换为 127.0.0.1，用于打印与内部回调）
    base_url = build_base_url(args.host, args.port)
    print(base_url)
    # 3. 加载配置（合并 .env 与系统环境变量），并用命令行参数覆盖 MCP 根地址和配置文件路径
    cfg = Settings.load(mcp_base_url=f"{base_url}/mcp", mcp_config_path=args.config)
    # 4. 按配置中的日志级别初始化全局日志格式与输出级别
    configure_logging(cfg.log_level)
    # 5. 组装 FastAPI 应用：装配依赖容器、挂载 MCP 子服务、注册中间件/异常处理/路由（此时尚未监听端口）
    api = create_app(settings=cfg)

    # 6. 打印后端根地址、Swagger 接口文档地址及已挂载的 HTTP MCP 子服务地址
    print(f"后端地址：{base_url}\nAPI 文档：{base_url}/docs")
    print("HTTP MCP：" + " | ".join(f"{base_url}/mcp/{name}/" for name in api.state.mounted_mcp))
    # 7. 启动 ASGI 服务器并阻塞在此：
    #    - 启动阶段：触发 lifespan 的 yield 之前逻辑（检查模型配置、启动 MCP 子服务、预热工具缓存）
    #    - 运行阶段：绑定 host:port，持续接收并分发 HTTP / SSE / MCP 请求
    #    - 退出阶段（Ctrl+C）：恢复 lifespan 的 yield 之后逻辑（关闭 MCP 子服务并释放容器资源）
    uvicorn.run(api, host=args.host, port=args.port)
