"""Unified LangSmith + OpenTelemetry tracing bridge with automatic secret redaction."""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import trace as otel_trace

logger = logging.getLogger(__name__)

REDACTED = "[REDACTED]"

_SENSITIVE_KEY_RE = re.compile(
    r"(?:api[_-]?key|password|passwd|secret|token|authorization|cookie|private[_-]?key|credential|dsn)",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b")
_KV_SECRET_RE = re.compile(
    r"((?:api[_-]?key|password|passwd|token|secret|authorization)\s*[:=]\s*)(['\"]?)([^\s,'\";&]+)\2",
    re.IGNORECASE,
)
_DATA_URI_B64_RE = re.compile(
    r"(data:[a-zA-Z0-9/+.-]+;base64,)[A-Za-z0-9+/=\r\n]{32,}",
    re.IGNORECASE,
)
_LONG_BASE64_RE = re.compile(
    r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/]{64,}={0,2}(?![A-Za-z0-9+/=_-])"
)

_TRACER_SERVICE_NAME = "maritime-rag"
_TRACING_CONFIGURED = False
_TRACING_STATUS: dict[str, Any] = {
    "service_name": _TRACER_SERVICE_NAME,
    "langsmith_enabled": False,
    "otel_otlp_enabled": False,
    "otel_backend": "local",
}


def _redact_string(text: str) -> str:
    redacted = _BEARER_RE.sub(rf"\1{REDACTED}", text)
    redacted = _SK_KEY_RE.sub(REDACTED, redacted)
    redacted = _KV_SECRET_RE.sub(rf"\1\2{REDACTED}\2", redacted)
    redacted = _DATA_URI_B64_RE.sub(rf"\1{REDACTED}", redacted)

    def _replace_b64(match: re.Match[str]) -> str:
        token = match.group(0)
        # Avoid redacting plain lowercase words/paths; require typical Base64 character mix.
        has_upper = any(c.isupper() for c in token)
        has_lower = any(c.islower() for c in token)
        has_digit_or_sym = any(c.isdigit() or c in "+/=" for c in token)
        if (has_upper and has_lower and has_digit_or_sym) or token.endswith("="):
            return REDACTED
        return token

    return _LONG_BASE64_RE.sub(_replace_b64, redacted)


def redact_sensitive(payload: Any) -> Any:
    """Recursively redact API keys, passwords, tokens, Authorization headers, and long Base64 blobs."""
    if isinstance(payload, str):
        return _redact_string(payload)
    if isinstance(payload, Mapping):
        sanitized: dict[Any, Any] = {}
        for key, value in payload.items():
            if isinstance(key, str) and _SENSITIVE_KEY_RE.search(key):
                sanitized[key] = REDACTED
            else:
                sanitized[key] = redact_sensitive(value)
        return sanitized
    if isinstance(payload, list):
        return [redact_sensitive(item) for item in payload]
    if isinstance(payload, tuple):
        return tuple(redact_sensitive(item) for item in payload)
    return payload


def _is_truthy_env(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def configure_tracing(service_name: str = "maritime-rag") -> dict[str, Any]:
    """Configure LangSmith and OpenTelemetry tracing safely (graceful local fallback offline)."""
    global _TRACER_SERVICE_NAME, _TRACING_CONFIGURED, _TRACING_STATUS

    _TRACER_SERVICE_NAME = (service_name or "maritime-rag").strip() or "maritime-rag"
    langsmith_enabled = _is_truthy_env(os.environ.get("LANGSMITH_TRACING")) or _is_truthy_env(
        os.environ.get("LANGCHAIN_TRACING_V2")
    )
    otlp_endpoint = (os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip()

    otel_otlp_enabled = False
    otel_backend = "local"

    if otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            provider = TracerProvider(
                resource=Resource.create({"service.name": _TRACER_SERVICE_NAME})
            )
            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint))
            )
            otel_trace.set_tracer_provider(provider)
            otel_otlp_enabled = True
            otel_backend = "otlp"
        except (ImportError, RuntimeError, ValueError, OSError) as exc:  # pragma: no cover - optional SDK/exporter
            logger.debug(
                "OTLP exporter unavailable (%s); falling back to lightweight local tracer",
                type(exc).__name__,
            )
            otel_backend = "local"

    _TRACING_CONFIGURED = True
    _TRACING_STATUS = {
        "service_name": _TRACER_SERVICE_NAME,
        "langsmith_enabled": langsmith_enabled,
        "otel_otlp_enabled": otel_otlp_enabled,
        "otel_backend": otel_backend,
    }
    return dict(_TRACING_STATUS)


def _otel_safe_attr(value: Any) -> str | int | float | bool:
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


@dataclass
class TraceSpanHandle:
    """Lightweight handle for an active or completed trace span."""

    name: str
    attributes: dict[str, Any] = field(default_factory=dict)
    started_at: float = field(default_factory=time.perf_counter)
    ended_at: float | None = None
    error: str | None = None
    _otel_span: Any = field(default=None, repr=False)

    @property
    def duration_ms(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.perf_counter()
        return round((end - self.started_at) * 1000.0, 3)

    def set_attribute(self, key: str, value: Any) -> None:
        safe_val = REDACTED if _SENSITIVE_KEY_RE.search(key) else redact_sensitive(value)
        self.attributes[key] = safe_val
        if self._otel_span is not None:
            try:
                self._otel_span.set_attribute(key, _otel_safe_attr(safe_val))
            except (AttributeError, RuntimeError, TypeError, ValueError):
                logger.debug("Ignoring OTel span attribute error for key=%s", key)


@contextmanager
def trace_span(
    name: str,
    attributes: Mapping[str, Any] | None = None,
) -> Iterator[TraceSpanHandle]:
    """Context manager opening an OpenTelemetry + local span with automatic attribute redaction."""
    if not _TRACING_CONFIGURED:
        configure_tracing(_TRACER_SERVICE_NAME)

    sanitized_attrs = (
        redact_sensitive(dict(attributes)) if isinstance(attributes, Mapping) else {}
    )
    tracer = otel_trace.get_tracer(_TRACER_SERVICE_NAME)
    with tracer.start_as_current_span(name) as otel_span:
        handle = TraceSpanHandle(
            name=name,
            attributes=dict(sanitized_attrs),
            _otel_span=otel_span,
        )
        for key, value in sanitized_attrs.items():
            try:
                otel_span.set_attribute(str(key), _otel_safe_attr(value))
            except (AttributeError, RuntimeError, TypeError, ValueError):
                logger.debug("Ignoring OTel span initial attribute error for key=%s", key)
        try:
            yield handle
        except Exception as exc:
            handle.error = f"{type(exc).__name__}: {exc}"
            try:
                otel_span.record_exception(exc)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                logger.debug("Ignoring OTel span record_exception error")
            raise
        finally:
            handle.ended_at = time.perf_counter()


__all__ = [
    "REDACTED",
    "TraceSpanHandle",
    "configure_tracing",
    "redact_sensitive",
    "trace_span",
]
