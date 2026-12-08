"""Local knowledge base search tool and document catalog awareness for the Agent."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from ...core.settings import retrieval_strategy
from .policy import ToolMetadata

KNOWLEDGE_SEARCH_DESCRIPTION = (
    "检索本地海事知识库（支持中英文 BM25 词法 + BGE-M3 语义混合检索与邻块扩展）；"
    "可结合 local_knowledge_documents 传入 source_file 精准限定单份文档，"
    "复杂/多条件问题可设 rerank=true 启用精排。"
)

KNOWLEDGE_SEARCH_METADATA: dict[str, Any] = {
    "risk_level": "low",
    "read_only": True,
    "source": "native",
}

KNOWLEDGE_TOOL_METADATA = ToolMetadata(
    risk_level="low",
    required_roles=(),
    requires_hitl=False,
    retry_safe=True,
    queue_timeout_s=5.0,
    exec_timeout_s=30.0,
    max_concurrency_per_service=8,
    read_only=True,
    service="knowledge_rag",
    untrusted_output=False,
    data_type="knowledge_evidence",
)


class KnowledgeSearchInput(BaseModel):
    """Pydantic v2 input schema for `native__knowledge_search`."""

    model_config = ConfigDict(extra="forbid", strict=True)

    query: str = Field(min_length=1, description="检索查询语句（英文公约建议附带英文专有名词）")
    top_k: int = Field(default=5, ge=1, le=10, description="返回的最相关证据条数（1-10）")
    source_file: str | None = Field(
        default=None, description="可选：限定检索的单份本地知识库文件名"
    )
    rerank: bool = Field(
        default=False, description="可选：复杂或多条件问题启用 LLM 精排"
    )


# Backward-compatible alias
KnowledgeSearchArgs = KnowledgeSearchInput


def search_knowledge(arguments: KnowledgeSearchInput) -> dict:
    from ...domain.rag.comparison import retrieve_evidence
    from ...domain.rag.query_rewrite import is_comparison_question
    from ...domain.rag.retriever import get_shared_engine
    from ...graphs.citation.citation import prepare_evidence
    from ...infra.llm_client import DeepSeekClient, DeepSeekConfig

    engine = get_shared_engine()
    options = {
        "top_k": arguments.top_k,
        "source_file": arguments.source_file,
        "strategy": retrieval_strategy(),
    }
    if is_comparison_question(arguments.query) or arguments.rerank:
        client = DeepSeekClient(DeepSeekConfig.load())
        result = retrieve_evidence(
            engine, arguments.query, client, rerank=arguments.rerank, **options
        )
    else:
        result = engine.search(arguments.query, **options)
    return {
        "sources": prepare_evidence(result["results"]),
        "run_id": result["run_id"],
        "strategy": result.get("strategy"),
        "mode": result.get("mode"),
    }


async def knowledge_search(arguments: KnowledgeSearchInput) -> dict:
    return await asyncio.to_thread(search_knowledge, arguments)


def create_knowledge_search_tool(
    *, metadata: ToolMetadata | None = None
) -> StructuredTool:
    """Create the `native__knowledge_search` LangChain StructuredTool with enterprise `ToolMetadata`."""
    tool_meta = metadata or KNOWLEDGE_TOOL_METADATA

    async def _run(
        query: str,
        top_k: int = 5,
        source_file: str | None = None,
        rerank: bool = False,
    ) -> dict:
        args = KnowledgeSearchInput(
            query=query,
            top_k=top_k,
            source_file=source_file,
            rerank=rerank,
        )
        return await knowledge_search(args)

    return StructuredTool.from_function(
        coroutine=_run,
        name="native__knowledge_search",
        description=KNOWLEDGE_SEARCH_DESCRIPTION,
        args_schema=KnowledgeSearchInput,
        metadata={
            **KNOWLEDGE_SEARCH_METADATA,
            **tool_meta.to_policy_dict(),
            "source": "native",
            "tool_metadata": tool_meta,
        },
    )


def list_local_knowledge_documents() -> list[dict[str, str]]:
    """Return compact ready-run document catalog for Agent directory awareness."""
    try:
        import psycopg
        from psycopg.rows import dict_row

        from ...infra.db import DatabaseConfig

        cfg = DatabaseConfig.load()
        with cfg.connect() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute(
                """SELECT DISTINCT v.source_file,
                       COALESCE(NULLIF(d.canonical_title, ''), v.title_snapshot, v.source_file) AS title
                FROM maritime_rag_v2_lite.embedding_runs r
                JOIN maritime_rag_v2_lite.chunk_embeddings e ON e.run_id = r.run_id
                JOIN maritime_rag_v2_lite.chunks c ON c.chunk_id = e.chunk_id
                JOIN maritime_rag_v2_lite.document_versions v ON v.version_id = c.version_id
                JOIN maritime_rag_v2_lite.documents d ON d.document_id = v.document_id
                WHERE r.is_current AND r.status = 'ready' AND r.completed_at IS NOT NULL
                ORDER BY v.source_file"""
            )
            return [
                {"source_file": row["source_file"], "title": row["title"]}
                for row in cur.fetchall()
            ]
    except (ImportError, OSError, RuntimeError, ValueError, psycopg.Error):
        return []


__all__ = [
    "KNOWLEDGE_SEARCH_DESCRIPTION",
    "KNOWLEDGE_SEARCH_METADATA",
    "KNOWLEDGE_TOOL_METADATA",
    "KnowledgeSearchArgs",
    "KnowledgeSearchInput",
    "create_knowledge_search_tool",
    "knowledge_search",
    "list_local_knowledge_documents",
    "search_knowledge",
]
