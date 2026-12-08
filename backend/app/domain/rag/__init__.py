"""Domain RAG package: chunk metadata, async embeddings, retriever, channels, neighbors, comparison, and query rewrite."""

from __future__ import annotations

from .channels import (
    DEFAULT_RRF_K,
    fetch_neighbor_chunks,
    keyword_search,
    rrf_fuse,
    vector_search,
)
from .comparison import retrieve_evidence
from .document_schema import MaritimeChunkMetadata, validate_chunk_metadata
from .embeddings import AsyncMaritimeEmbeddings, EmbeddingConfig, MaritimeEmbeddings
from .neighbors import (
    DEFAULT_NEIGHBOR_WINDOW,
    MAX_EXPANDED_CHARS,
    MAX_NEIGHBOR_WINDOW,
    dedupe_join,
    expand_neighbors,
    neighbor_pairs,
)
from .query_rewrite import (
    COMPARISON_RE,
    LexicalTerm,
    build_lexical_terms,
    has_multiple_document_references,
    is_comparison_question,
    match_query_documents,
    normalize_document_name,
    prepare_lexical_query,
    tokenize_cjk_bigrams,
)
from .retriever import (
    CONTENT_TYPES,
    RETRIEVAL_VERSION,
    STRATEGIES,
    VECTOR_MODES,
    MaritimeHybridRetriever,
    SearchEngine,
    close_shared_engine,
    document_to_hit,
    get_shared_engine,
    hit_to_document,
)

__all__ = [
    "COMPARISON_RE",
    "CONTENT_TYPES",
    "DEFAULT_NEIGHBOR_WINDOW",
    "DEFAULT_RRF_K",
    "MAX_EXPANDED_CHARS",
    "MAX_NEIGHBOR_WINDOW",
    "RETRIEVAL_VERSION",
    "STRATEGIES",
    "VECTOR_MODES",
    "AsyncMaritimeEmbeddings",
    "EmbeddingConfig",
    "LexicalTerm",
    "MaritimeChunkMetadata",
    "MaritimeEmbeddings",
    "MaritimeHybridRetriever",
    "SearchEngine",
    "build_lexical_terms",
    "close_shared_engine",
    "dedupe_join",
    "document_to_hit",
    "expand_neighbors",
    "fetch_neighbor_chunks",
    "get_shared_engine",
    "has_multiple_document_references",
    "hit_to_document",
    "is_comparison_question",
    "keyword_search",
    "match_query_documents",
    "neighbor_pairs",
    "normalize_document_name",
    "prepare_lexical_query",
    "retrieve_evidence",
    "rrf_fuse",
    "tokenize_cjk_bigrams",
    "validate_chunk_metadata",
    "vector_search",
]
