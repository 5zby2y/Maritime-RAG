"""Observability layer: telemetry callbacks, LangSmith/OTel tracing, and offline RAG evaluation."""

from __future__ import annotations

from .callbacks import (
    DEFAULT_CACHE_HIT_PRICE_PER_1M,
    DEFAULT_INPUT_PRICE_PER_1M,
    DEFAULT_OUTPUT_PRICE_PER_1M,
    MaritimeTelemetryCallback,
    TokenBudgetExceededError,
)
from .evaluation import (
    BUILTIN_CITATION_ADVERSARIAL_CASES,
    CitationEvalCase,
    EvalSummary,
    RetrievalEvalCase,
    run_citation_adversarial_eval,
    run_evaluation_suite,
    run_retrieval_eval,
)
from .tracing import (
    REDACTED,
    TraceSpanHandle,
    configure_tracing,
    redact_sensitive,
    trace_span,
)

__all__ = [
    "BUILTIN_CITATION_ADVERSARIAL_CASES",
    "DEFAULT_CACHE_HIT_PRICE_PER_1M",
    "DEFAULT_INPUT_PRICE_PER_1M",
    "DEFAULT_OUTPUT_PRICE_PER_1M",
    "REDACTED",
    "CitationEvalCase",
    "EvalSummary",
    "MaritimeTelemetryCallback",
    "RetrievalEvalCase",
    "TokenBudgetExceededError",
    "TraceSpanHandle",
    "configure_tracing",
    "redact_sensitive",
    "run_citation_adversarial_eval",
    "run_evaluation_suite",
    "run_retrieval_eval",
    "trace_span",
]
