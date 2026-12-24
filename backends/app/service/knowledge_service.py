"""知识库检索、PDF 原件预览、附件下载与文档目录同步服务（纯 Service 层，不含裸 SQL 与 CLI）。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from ..config.settings import Settings
from ..rag.retriever import HybridRetriever
from ..repository.file_storage import LocalFileStorage
from ..repository.postgres_repo import (
    DatabaseConfig,
    inspect_database,
)


class KnowledgeService:
    """知识库、PDF 原件访问与生成附件服务（依赖注入 Retriever 与 LocalFileStorage）。"""

    def __init__(
        self,
        *,
        settings: Settings,
        retriever: HybridRetriever,
        file_storage: LocalFileStorage,
        db_config: DatabaseConfig | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.file_storage = file_storage
        self.db_config = db_config

    async def resolve_source_pdf(self, path: str) -> Path:
        return await asyncio.to_thread(self.file_storage.source_pdf, path)

    async def resolve_artifact(self, artifact_id: str) -> Path:
        return await asyncio.to_thread(self.file_storage.artifact, artifact_id)

    async def list_knowledge_bases(self) -> list[dict[str, Any]]:
        status = await asyncio.to_thread(inspect_database, self.db_config)
        return [{"id": "default", "name": "Maritime knowledge", **status}]

    async def search(
        self,
        *,
        query: str,
        top_k: int = 5,
        strategy: str | None = None,
        source_file: str | None = None,
        neighbor_window: int = 1,
    ) -> dict[str, Any]:
        effective_strategy = strategy or self.settings.retrieval_strategy
        return await asyncio.to_thread(
            self.retriever.search,
            query,
            top_k=top_k,
            strategy=effective_strategy,
            source_file=source_file,
            neighbor_window=neighbor_window,
        )
