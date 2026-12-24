"""本地海事知识库工具（knowledge_search 正文检索 + search_knowledge_documents 目录发现）。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ...rag.citation import prepare_evidence
from ...rag.retriever import HybridRetriever
from ..registry import ToolSpec

KNOWLEDGE_SEARCH_DESCRIPTION = (
    "检索本地海事法规、国际公约、IMO 通函及专业文献，返回相关原文片段、页码与来源元数据。"
    "适用于法规条款、规范解释、多公约对比或本地文献查证；不用于查询实时船位或互联网最新信息。"
    "查英文公约时建议在 query 中附带英文专有名词；返回 sources、run_id、检索策略及 rerank_applied。"
)


class KnowledgeSearchArgs(BaseModel):
    """knowledge_search 的强校验入参模型。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    query: str = Field(
        min_length=1,
        max_length=1000,
        description="检索查询词；查英文公约或文献时建议附带英文专有名词。",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="返回相关片段条数。",
    )
    source_file: str | None = Field(
        default=None,
        description="可选：限定单份文档，须与 search_knowledge_documents 返回的 source_file 完全一致。",
    )
    rerank: bool = Field(
        default=False,
        description="是否启用精排与对比拆分检索（复杂/跨公约问题设为 true）。",
    )


def make_knowledge_tool(
    retriever: HybridRetriever,
    *,
    comparison_retriever: Callable[..., Awaitable[dict[str, Any]]],
    default_strategy: str = "hybrid",
) -> ToolSpec:
    """构造显式依赖注入的 knowledge_search 工具规格。"""

    async def _handle(arguments: KnowledgeSearchArgs) -> dict[str, Any]:
        options = {
            "top_k": arguments.top_k,
            "source_file": arguments.source_file,
            "strategy": default_strategy,
        }
        result = await comparison_retriever(
            retriever,
            arguments.query,
            rerank=arguments.rerank,
            **options,
        )
        rerank_applied = bool(result.get("reranked", False))

        return {
            "sources": prepare_evidence(result.get("results") or []),
            "run_id": result.get("run_id"),
            "strategy": result.get("strategy", default_strategy),
            "mode": result.get("mode"),
            "rerank_applied": rerank_applied,
        }

    return ToolSpec(
        name="knowledge_search",
        description=KNOWLEDGE_SEARCH_DESCRIPTION,
        args_model=KnowledgeSearchArgs,
        handler=_handle,
        source="native",
        category="knowledge",
        read_only=True,
    )


SEARCH_KNOWLEDGE_DOCUMENTS_DESCRIPTION = (
    "查询本地海事知识库已入库文档清单（source_file、标题与版本 ID），支持按关键词过滤。"
    "用于确认知识库收录了哪些法规/文献，或获取精确 source_file 以便限定 knowledge_search 范围；"
    "查询具体条款正文请直接调用 knowledge_search。"
)


class SearchKnowledgeDocumentsArgs(BaseModel):
    """search_knowledge_documents 的强校验入参模型。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    query: str | None = Field(
        default=None,
        max_length=200,
        description="可选：按文件名或标题关键词过滤（不区分大小写），不传则返回全量清单。",
    )
    limit: int = Field(
        default=50,
        ge=1,
        le=200,
        description="返回文档条数上限。",
    )


def make_knowledge_documents_tool(retriever: HybridRetriever) -> ToolSpec:
    """构造按需发现知识库书目的只读工具，避免在 System Prompt 中全量注入文档目录。"""

    async def _handle(arguments: SearchKnowledgeDocumentsArgs) -> dict[str, Any]:
        docs = await asyncio.to_thread(retriever.list_documents)
        tokens = (arguments.query or "").casefold().split()
        if tokens:
            filtered = [
                doc
                for doc in docs
                if all(
                    tok in f"{doc.get('source_file', '')} {doc.get('title', '')}".casefold()
                    for tok in tokens
                )
            ]
        else:
            filtered = docs
        return {
            "total": len(docs),
            "matched": len(filtered),
            "documents": filtered[: arguments.limit],
        }

    return ToolSpec(
        name="search_knowledge_documents",
        description=SEARCH_KNOWLEDGE_DOCUMENTS_DESCRIPTION,
        args_model=SearchKnowledgeDocumentsArgs,
        handler=_handle,
        source="native",
        category="knowledge",
        read_only=True,
    )
