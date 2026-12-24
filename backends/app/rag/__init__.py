"""海事 RAG 检索、重排与逐字引文校验核心模块导出（按需延迟加载，避免引入重型数据库依赖）。"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "CITATION_TAG_RE": (".citation", "CITATION_TAG_RE"),
    "normalized_quote": (".citation", "normalized_quote"),
    "prepare_evidence": (".citation", "prepare_evidence"),
    "quote_choices": (".citation", "quote_choices"),
    "render_answer": (".citation", "render_answer"),
    "restore_selected_quotes": (".citation", "restore_selected_quotes"),
    "validate_answer": (".citation", "validate_answer"),
    "validate_claim_consistency": (".citation", "validate_claim_consistency"),
    "COMPARISON_RE": (".query_rewriter", "COMPARISON_RE"),
    "LexicalTerm": (".query_rewriter", "LexicalTerm"),
    "build_lexical_terms": (".query_rewriter", "build_lexical_terms"),
    "has_multiple_document_references": (".query_rewriter", "has_multiple_document_references"),
    "is_comparison_question": (".query_rewriter", "is_comparison_question"),
    "match_query_documents": (".query_rewriter", "match_query_documents"),
    "normalize_document_name": (".query_rewriter", "normalize_document_name"),
    "prepare_lexical_query": (".query_rewriter", "prepare_lexical_query"),
    "tokenize_cjk_bigrams": (".query_rewriter", "tokenize_cjk_bigrams"),
    "COMPARE_PLAN_PROMPT": (".reranker", "COMPARE_PLAN_PROMPT"),
    "COMPARE_RERANK_PROMPT": (".reranker", "COMPARE_RERANK_PROMPT"),
    "RERANK_PROMPT": (".reranker", "RERANK_PROMPT"),
    "llm_rerank": (".reranker", "llm_rerank"),
    "make_comparison_retriever": (".reranker", "make_comparison_retriever"),
    "retrieve_evidence": (".reranker", "retrieve_evidence"),
    "CONTENT_TYPES": (".retriever", "CONTENT_TYPES"),
    "DEFAULT_NEIGHBOR_WINDOW": (".retriever", "DEFAULT_NEIGHBOR_WINDOW"),
    "DEFAULT_RRF_K": (".retriever", "DEFAULT_RRF_K"),
    "MAX_EXPANDED_CHARS": (".retriever", "MAX_EXPANDED_CHARS"),
    "MAX_NEIGHBOR_WINDOW": (".retriever", "MAX_NEIGHBOR_WINDOW"),
    "RETRIEVAL_VERSION": (".retriever", "RETRIEVAL_VERSION"),
    "STRATEGIES": (".retriever", "STRATEGIES"),
    "VECTOR_MODES": (".retriever", "VECTOR_MODES"),
    "HybridRetriever": (".retriever", "HybridRetriever"),
    "dedupe_join": (".retriever", "dedupe_join"),
    "expand_neighbors": (".retriever", "expand_neighbors"),
    "fetch_neighbor_chunks": (".retriever", "fetch_neighbor_chunks"),
    "keyword_search": (".retriever", "keyword_search"),
    "neighbor_pairs": (".retriever", "neighbor_pairs"),
    "rrf_fuse": (".retriever", "rrf_fuse"),
    "vector_search": (".retriever", "vector_search"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value
