"""外部服务客户端层统一导出（异步 LLM、联网 Web、MCP 与向量编码）。"""

from .embedding_client import (
    EMBEDDING_VERSION,
    MODEL_NAME,
    BGEBackend,
    EmbeddingBackend,
    EmbeddingConfig,
    QueryEncoder,
    TokenCounter,
    close_matrix,
    iter_batches,
    model_identity,
    normalize_vectors,
    published_run,
    read_chunks,
    resolve_model,
    runtime_environment,
)
from .llm_client import AsyncLLMClient, LLMConfig, ModelProvider
from .mcp_client import MCPManager, create_transport, remote_transport
from .web_client import WebClient

__all__ = [
    "EMBEDDING_VERSION",
    "MODEL_NAME",
    "AsyncLLMClient",
    "BGEBackend",
    "EmbeddingBackend",
    "EmbeddingConfig",
    "LLMConfig",
    "MCPManager",
    "ModelProvider",
    "QueryEncoder",
    "TokenCounter",
    "WebClient",
    "close_matrix",
    "create_transport",
    "iter_batches",
    "model_identity",
    "normalize_vectors",
    "published_run",
    "read_chunks",
    "remote_transport",
    "resolve_model",
    "runtime_environment",
]
