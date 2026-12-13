"""Local knowledge base search tool and document catalog awareness for the Agent."""

import asyncio

from pydantic import BaseModel, ConfigDict, Field

from ..core.config import retrieval_strategy


class KnowledgeSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=10)
    source_file: str | None = None
    rerank: bool = False


def search_knowledge(arguments: KnowledgeSearchArgs) -> dict:
    from ..infra.llm_client import DeepSeekClient
    from ..infra.model_provider import DeepSeekConfig
    from ..rag.citation import prepare_evidence
    from ..rag.comparison import retrieve_evidence
    from ..rag.query_rewrite import is_comparison_question
    from ..rag.retriever import get_shared_engine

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


async def knowledge_search(arguments: KnowledgeSearchArgs) -> dict:
    return await asyncio.to_thread(search_knowledge, arguments)


def list_local_knowledge_documents() -> list[dict[str, str]]:
    """Return compact ready-run document catalog for Agent directory awareness."""
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError:
        return []
    try:
        from ..infra.db import DatabaseConfig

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
    except (OSError, RuntimeError, ValueError, psycopg.Error):
        return []
