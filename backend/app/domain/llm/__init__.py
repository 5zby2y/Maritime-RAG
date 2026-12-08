"""Domain LLM contracts: structured output schemas and tiered router."""

from __future__ import annotations

from .router import (
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_TIER_MODELS,
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
    MaritimeLLMRouter,
    ModelTier,
    StructuredMethod,
)
from .schemas import (
    CitationAnswerDraft,
    ClaimAuditBatch,
    ClaimAuditItem,
    ClaimItem,
    ComparisonQueryPlan,
    QuoteSupport,
    RerankSelection,
)

__all__ = [
    "DEFAULT_FALLBACK_MODEL",
    "DEFAULT_TIER_MODELS",
    "CircuitBreaker",
    "CircuitBreakerOpenError",
    "CircuitState",
    "CitationAnswerDraft",
    "ClaimAuditBatch",
    "ClaimAuditItem",
    "ClaimItem",
    "ComparisonQueryPlan",
    "MaritimeLLMRouter",
    "ModelTier",
    "QuoteSupport",
    "RerankSelection",
    "StructuredMethod",
]
