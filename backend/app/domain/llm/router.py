"""Enterprise LLM tier router with sliding-window CircuitBreaker and LangChain fallbacks."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from ...infra.llm_client import API_BASE_URL, DEFAULT_MAX_TOKENS, DeepSeekConfig

logger = logging.getLogger(__name__)

ModelTier = Literal["planner", "writer", "verifier", "compactor"]
CircuitState = Literal["closed", "open", "half_open"]
StructuredMethod = Literal["json_mode", "function_calling"]

TModel = TypeVar("TModel", bound=BaseModel)

DEFAULT_TIER_MODELS: dict[ModelTier, str] = {
    "planner": "deepseek-flash",
    "writer": "deepseek-v4-pro",
    "verifier": "deepseek-flash",
    "compactor": "deepseek-flash",
}
DEFAULT_FALLBACK_MODEL = "deepseek-flash"


class CircuitBreakerOpenError(RuntimeError):
    """Raised when a model tier circuit breaker is currently open."""


@dataclass
class CircuitBreaker:
    """Three-state (closed / open / half_open) failure circuit breaker."""

    failure_threshold: int = 5
    recovery_timeout_s: float = 30.0
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)

    _state: CircuitState = field(default="closed", init=False, repr=False)
    _failure_count: int = field(default=0, init=False, repr=False)
    _opened_at: float | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold 必须为正整数")
        if self.recovery_timeout_s <= 0:
            raise ValueError("recovery_timeout_s 必须大于 0")

    def _refresh_state_locked(self) -> CircuitState:
        if (
            self._state == "open"
            and self._opened_at is not None
            and (self.clock() - self._opened_at) >= self.recovery_timeout_s
        ):
            self._state = "half_open"
        return self._state

    @property
    def state(self) -> CircuitState:
        with self._lock:
            return self._refresh_state_locked()

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count

    def allow_request(self) -> bool:
        """Return True if a call is permitted under the current breaker state."""
        with self._lock:
            current = self._refresh_state_locked()
            return current != "open"

    def record_success(self) -> None:
        """Reset failure counters and close the circuit."""
        with self._lock:
            self._failure_count = 0
            self._state = "closed"
            self._opened_at = None

    def record_failure(self) -> None:
        """Increment failure count and trip the circuit when threshold is reached."""
        with self._lock:
            current = self._refresh_state_locked()
            self._failure_count += 1
            if current == "half_open" or self._failure_count >= self.failure_threshold:
                self._state = "open"
                self._opened_at = self.clock()

    def reset(self) -> None:
        """Manually restore breaker to clean closed state."""
        self.record_success()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            current = self._refresh_state_locked()
            return {
                "state": current,
                "failure_count": self._failure_count,
                "failure_threshold": self.failure_threshold,
                "recovery_timeout_s": self.recovery_timeout_s,
            }


class _CircuitProtectedRunnable(Runnable[Any, Any]):
    """LangChain Runnable wrapper enforcing CircuitBreaker around a target runnable."""

    def __init__(self, inner: Runnable[Any, Any], breaker: CircuitBreaker, label: str):
        self._inner = inner
        self._breaker = breaker
        self._label = label

    def invoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Any:
        if not self._breaker.allow_request():
            raise CircuitBreakerOpenError(
                f"LLM tier '{self._label}' circuit breaker is open"
            )
        try:
            result = self._inner.invoke(input, config=config, **kwargs)
        except Exception:
            self._breaker.record_failure()
            raise
        self._breaker.record_success()
        return result

    async def ainvoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Any:
        if not self._breaker.allow_request():
            raise CircuitBreakerOpenError(
                f"LLM tier '{self._label}' circuit breaker is open"
            )
        try:
            result = await self._inner.ainvoke(input, config=config, **kwargs)
        except Exception:
            self._breaker.record_failure()
            raise
        self._breaker.record_success()
        return result


def _coerce_structured_output(raw: Any, schema: type[TModel]) -> TModel:
    """Validate raw runnable output (BaseModel, AIMessage, dict, or JSON str) into schema."""
    if isinstance(raw, schema):
        return raw
    if isinstance(raw, AIMessage):
        content = raw.content
        if isinstance(content, list):
            text = "".join(
                part if isinstance(part, str) else str(part.get("text", ""))
                for part in content
                if isinstance(part, (str, dict))
            )
        else:
            text = str(content or "")
        return schema.model_validate(json.loads(text))
    if isinstance(raw, str):
        return schema.model_validate(json.loads(raw))
    if isinstance(raw, Mapping):
        return schema.model_validate(dict(raw))
    return schema.model_validate(raw)


def _adapt_structured_runnable(
    model: Runnable[Any, Any],
    schema: type[TModel],
    *,
    method: StructuredMethod = "json_mode",
    include_raw: bool = False,
) -> Runnable[Any, Any]:
    """Attach Pydantic structured output to either ChatOpenAI or an injected test Runnable."""
    if hasattr(model, "with_structured_output") and callable(
        model.with_structured_output
    ):
        return model.with_structured_output(
            schema, method=method, include_raw=include_raw
        )

    def _parse(value: Any) -> Any:
        parsed = _coerce_structured_output(value, schema)
        if include_raw:
            return {"raw": value, "parsed": parsed, "parsing_error": None}
        return parsed

    return model | RunnableLambda(_parse)


class MaritimeLLMRouter:
    """Tier-aware LangChain LLM router with native `with_fallbacks` and CircuitBreaker.

    Supports:
    - Model tiers: ``planner``, ``writer``, ``verifier``, ``compactor``
    - Automatic primary -> fallback failover via ``primary.with_fallbacks([fallback])``
    - Per-tier three-state ``CircuitBreaker`` protection
    - Type-safe Pydantic structured output chains via ``get_structured_chain(...)``
    - Dependency injection of custom ``Runnable`` mocks for deterministic unit testing
    """

    def __init__(
        self,
        *,
        config: DeepSeekConfig | None = None,
        api_key: str | None = None,
        base_url: str = API_BASE_URL,
        tier_models: Mapping[ModelTier, str] | None = None,
        fallback_model: str = DEFAULT_FALLBACK_MODEL,
        primary_runnables: Mapping[str, Runnable[Any, Any]] | None = None,
        fallback_runnables: Mapping[str, Runnable[Any, Any]] | None = None,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        temperature: float = 0.1,
        timeout: float = 120.0,
        max_retries: int = 1,
    ) -> None:
        self._config = config
        self._api_key = api_key
        self._base_url = base_url
        self._tier_models: dict[ModelTier, str] = {
            **DEFAULT_TIER_MODELS,
            **(dict(tier_models) if tier_models else {}),
        }
        self._fallback_model = fallback_model
        self._primary_runnables: dict[str, Runnable[Any, Any]] = dict(
            primary_runnables or {}
        )
        self._fallback_runnables: dict[str, Runnable[Any, Any]] = dict(
            fallback_runnables or {}
        )
        self._temperature = temperature
        self._timeout = timeout
        self._max_retries = max_retries
        self._breakers: dict[ModelTier, CircuitBreaker] = {
            tier: CircuitBreaker(
                failure_threshold=failure_threshold,
                recovery_timeout_s=recovery_timeout_s,
                clock=clock,
            )
            for tier in ("planner", "writer", "verifier", "compactor")
        }

    def get_circuit_breaker(self, tier: ModelTier = "writer") -> CircuitBreaker:
        if tier not in self._breakers:
            raise ValueError(f"未知的 LLM tier：{tier}")
        return self._breakers[tier]

    def _resolve_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        if self._config is not None:
            return self._config.api_key
        loaded = DeepSeekConfig.load()
        self._config = loaded
        return loaded.api_key

    def _build_chat_openai(
        self,
        model_name: str,
        *,
        thinking: bool = False,
        json_mode: bool = False,
    ) -> ChatOpenAI:
        api_key = self._resolve_api_key()
        max_tokens = (
            self._config.thinking_max_tokens
            if (self._config is not None and thinking)
            else (
                self._config.max_tokens
                if self._config is not None
                else DEFAULT_MAX_TOKENS
            )
        )
        kwargs: dict[str, Any] = {
            "model": model_name,
            "api_key": api_key,
            "base_url": self._base_url,
            "temperature": self._temperature,
            "timeout": self._config.timeout if self._config is not None else self._timeout,
            "max_retries": self._max_retries,
            "extra_body": {
                "thinking": {"type": "enabled" if thinking else "disabled"},
                "max_tokens": max_tokens,
            },
        }
        if json_mode:
            kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
        return ChatOpenAI(**kwargs)

    def _resolve_primary_and_fallback(
        self,
        tier: ModelTier,
        *,
        thinking: bool = False,
        json_mode: bool = False,
    ) -> tuple[Runnable[Any, Any], Runnable[Any, Any] | None]:
        if tier not in self._breakers:
            raise ValueError(f"未知的 LLM tier：{tier}")

        primary = self._primary_runnables.get(tier)
        if primary is None:
            primary = self._build_chat_openai(
                self._tier_models[tier], thinking=thinking, json_mode=json_mode
            )

        fallback = self._fallback_runnables.get(tier)
        if fallback is None and tier not in self._primary_runnables:
            primary_name = self._tier_models[tier]
            if self._fallback_model and self._fallback_model != primary_name:
                fallback = self._build_chat_openai(
                    self._fallback_model, thinking=False, json_mode=json_mode
                )
        return primary, fallback

    def get_model(
        self,
        tier: ModelTier = "writer",
        *,
        thinking: bool = False,
        json_mode: bool = False,
        use_fallbacks: bool = True,
    ) -> Runnable[Any, Any]:
        """Return a circuit-protected LangChain Runnable (with native `with_fallbacks`)."""
        primary, fallback = self._resolve_primary_and_fallback(
            tier, thinking=thinking, json_mode=json_mode
        )
        protected: Runnable[Any, Any] = _CircuitProtectedRunnable(
            primary, self._breakers[tier], tier
        )
        if use_fallbacks and fallback is not None:
            return protected.with_fallbacks([fallback])
        return protected

    def get_structured_chain(
        self,
        schema: type[TModel],
        *,
        tier: ModelTier = "writer",
        method: StructuredMethod = "json_mode",
        thinking: bool = False,
        include_raw: bool = False,
        use_fallbacks: bool = True,
    ) -> Runnable[Any, TModel]:
        """Return a type-safe Pydantic structured-output Runnable with fallback protection."""
        if method not in ("json_mode", "function_calling"):
            raise ValueError(f"不支持的结构化输出方式：{method}")
        primary, fallback = self._resolve_primary_and_fallback(
            tier, thinking=thinking, json_mode=(method == "json_mode")
        )
        primary_structured = _adapt_structured_runnable(
            primary, schema, method=method, include_raw=include_raw
        )
        protected: Runnable[Any, Any] = _CircuitProtectedRunnable(
            primary_structured, self._breakers[tier], f"{tier}:{schema.__name__}"
        )
        if use_fallbacks and fallback is not None:
            fallback_structured = _adapt_structured_runnable(
                fallback, schema, method=method, include_raw=include_raw
            )
            return protected.with_fallbacks([fallback_structured])
        return protected

    def health_snapshot(self) -> dict[str, dict[str, Any]]:
        """Return circuit-breaker state summary for all tiers."""
        return {tier: breaker.snapshot() for tier, breaker in self._breakers.items()}


__all__ = [
    "DEFAULT_FALLBACK_MODEL",
    "DEFAULT_TIER_MODELS",
    "CircuitBreaker",
    "CircuitBreakerOpenError",
    "CircuitState",
    "MaritimeLLMRouter",
    "ModelTier",
    "StructuredMethod",
]
