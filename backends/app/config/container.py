"""显式 IoC 依赖容器（等价于 Spring ApplicationContext），统一持有服务实例并释放资源。"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .settings import Settings

if TYPE_CHECKING:
    from ..agent.runtime import AgentRuntime
    from ..algorithms.registry import ResearchModelRegistry
    from ..client.web_client import WebClient
    from ..rag.retriever import HybridRetriever
    from ..repository.ais_repo import AISRepository
    from ..repository.chart_repo import ChartRepository
    from ..repository.spatial_repo import SpatialRepository
    from ..repository.weather_repo import WeatherRepository
    from ..service.analytics_service import AnalyticsService
    from ..service.avoidance_service import TyphoonAvoidanceService
    from ..service.chat_service import ChatService
    from ..service.knowledge_service import KnowledgeService
    from ..service.routing_service import RoutingService

logger = logging.getLogger(__name__)


@dataclass
class AppContainer:
    """应用级依赖容器，挂在 `app.state.container` 上，替代模块级全局单例。"""

    settings: Settings
    chat_service: ChatService | None = None
    knowledge_service: KnowledgeService | None = None
    retriever: HybridRetriever | None = None
    agent_runtime: AgentRuntime | None = None
    ais_repo: AISRepository | None = None
    spatial_repo: SpatialRepository | None = None
    weather_repo: WeatherRepository | None = None
    chart_repo: ChartRepository | None = None
    routing_service: RoutingService | None = None
    model_registry: ResearchModelRegistry | None = None
    analytics_service: AnalyticsService | None = None
    avoidance_service: TyphoonAvoidanceService | None = None
    web_client: WebClient | None = None

    async def aclose(self) -> None:
        """依次关闭各核心组件持有的任务、连接池与检索引擎。"""
        targets = (
            (self.chat_service, "shutdown"),
            (self.agent_runtime, "aclose"),
            (self.retriever, "close"),
            (self.web_client, "aclose"),
        )
        for component, method_name in targets:
            if component is None:
                continue
            try:
                outcome = getattr(component, method_name)()
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception:
                logger.exception(
                    "容器资源释放失败：%s.%s", type(component).__name__, method_name
                )
