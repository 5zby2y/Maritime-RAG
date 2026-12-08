"""LangChain AsyncCallbackHandler for token, DeepSeek KV cache, cost, latency, and tool telemetry."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.outputs import LLMResult

DEFAULT_INPUT_PRICE_PER_1M = 0.27
DEFAULT_CACHE_HIT_PRICE_PER_1M = 0.07
DEFAULT_OUTPUT_PRICE_PER_1M = 1.10


class TokenBudgetExceededError(RuntimeError):
    """Raised when cumulative prompt tokens exceed the configured hard budget."""

    def __init__(self, used_tokens: int, max_prompt_tokens: int) -> None:
        self.used_tokens = used_tokens
        self.max_prompt_tokens = max_prompt_tokens
        super().__init__(
            f"Prompt token 预算超限：已使用 {used_tokens} tokens，上限 {max_prompt_tokens} tokens"
        )


def _int_value(mapping: Mapping[str, Any] | None, *keys: str) -> int:
    if not isinstance(mapping, Mapping):
        return 0
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return max(0, int(val))
    return 0


def _extract_usage_from_llm_result(response: LLMResult) -> tuple[int, int, int]:
    """Extract (prompt_tokens, cache_hit_tokens, completion_tokens) across DeepSeek/OpenAI/LangChain formats."""
    prompt_tokens = 0
    cache_hit_tokens = 0
    completion_tokens = 0

    llm_output = response.llm_output if isinstance(response.llm_output, Mapping) else {}
    token_usage = (
        llm_output.get("token_usage")
        if isinstance(llm_output.get("token_usage"), Mapping)
        else (
            llm_output.get("usage")
            if isinstance(llm_output.get("usage"), Mapping)
            else None
        )
    )
    if token_usage is not None:
        prompt_tokens = _int_value(token_usage, "prompt_tokens", "input_tokens")
        completion_tokens = _int_value(
            token_usage, "completion_tokens", "output_tokens"
        )
        cache_hit_tokens = _int_value(
            token_usage, "prompt_cache_hit_tokens", "cached_tokens"
        )
        if cache_hit_tokens == 0:
            details = token_usage.get("prompt_tokens_details")
            if isinstance(details, Mapping):
                cache_hit_tokens = _int_value(details, "cached_tokens", "cache_read")

    if prompt_tokens == 0 and completion_tokens == 0 and cache_hit_tokens == 0:
        for gen_list in response.generations or ():
            for gen in gen_list or ():
                message = getattr(gen, "message", None)
                if message is None:
                    continue
                usage_meta = getattr(message, "usage_metadata", None)
                if isinstance(usage_meta, Mapping):
                    prompt_tokens += _int_value(
                        usage_meta, "input_tokens", "prompt_tokens"
                    )
                    completion_tokens += _int_value(
                        usage_meta, "output_tokens", "completion_tokens"
                    )
                    in_details = usage_meta.get("input_token_details")
                    if isinstance(in_details, Mapping):
                        cache_hit_tokens += _int_value(
                            in_details, "cache_read", "cached_tokens"
                        )
                resp_meta = getattr(message, "response_metadata", None)
                if isinstance(resp_meta, Mapping):
                    tu = resp_meta.get("token_usage")
                    if isinstance(tu, Mapping):
                        if prompt_tokens == 0:
                            prompt_tokens += _int_value(
                                tu, "prompt_tokens", "input_tokens"
                            )
                        if completion_tokens == 0:
                            completion_tokens += _int_value(
                                tu, "completion_tokens", "output_tokens"
                            )
                        if cache_hit_tokens == 0:
                            cache_hit_tokens += _int_value(
                                tu, "prompt_cache_hit_tokens", "cached_tokens"
                            )
                            details = tu.get("prompt_tokens_details")
                            if isinstance(details, Mapping) and cache_hit_tokens == 0:
                                cache_hit_tokens += _int_value(
                                    details, "cached_tokens", "cache_read"
                                )

    if prompt_tokens > 0 and cache_hit_tokens > prompt_tokens:
        cache_hit_tokens = prompt_tokens
    return prompt_tokens, cache_hit_tokens, completion_tokens


class MaritimeTelemetryCallback(AsyncCallbackHandler):
    """LangChain async telemetry handler tracking LLM tokens, KV cache hits, costs, latencies, and tools."""

    raise_error: bool = True

    def __init__(
        self,
        *,
        max_prompt_tokens: int | None = None,
        input_price_per_million: float = DEFAULT_INPUT_PRICE_PER_1M,
        cache_hit_price_per_million: float = DEFAULT_CACHE_HIT_PRICE_PER_1M,
        output_price_per_million: float = DEFAULT_OUTPUT_PRICE_PER_1M,
    ) -> None:
        super().__init__()
        if max_prompt_tokens is not None and max_prompt_tokens < 1:
            raise ValueError("max_prompt_tokens 必须为正整数")
        self.max_prompt_tokens = max_prompt_tokens
        self.input_price_per_million = float(input_price_per_million)
        self.cache_hit_price_per_million = float(cache_hit_price_per_million)
        self.output_price_per_million = float(output_price_per_million)

        self.llm_calls: int = 0
        self.llm_errors: int = 0
        self.prompt_tokens: int = 0
        self.cache_hit_tokens: int = 0
        self.completion_tokens: int = 0
        self.llm_latencies_ms: list[float] = []
        self.tools: dict[str, dict[str, Any]] = {}

        self._llm_starts: dict[str, float] = {}
        self._tool_starts: dict[str, tuple[str, float]] = {}

    @property
    def cache_miss_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cache_hit_tokens)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def kv_cache_hit_ratio(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return round(self.cache_hit_tokens / self.prompt_tokens, 6)

    @property
    def estimated_cost_usd(self) -> float:
        cost = (
            self.cache_miss_tokens * self.input_price_per_million
            + self.cache_hit_tokens * self.cache_hit_price_per_million
            + self.completion_tokens * self.output_price_per_million
        ) / 1_000_000.0
        return round(cost, 8)

    def _run_key(self, run_id: UUID | str | None, fallback: str) -> str:
        return str(run_id) if run_id is not None else fallback

    def _ensure_tool_bucket(self, name: str) -> dict[str, Any]:
        bucket = self.tools.get(name)
        if bucket is None:
            bucket = {"calls": 0, "errors": 0, "latencies_ms": []}
            self.tools[name] = bucket
        return bucket

    async def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, prompts, parent_run_id, tags, metadata, kwargs
        if (
            self.max_prompt_tokens is not None
            and self.prompt_tokens >= self.max_prompt_tokens
        ):
            raise TokenBudgetExceededError(self.prompt_tokens, self.max_prompt_tokens)
        self.llm_calls += 1
        self._llm_starts[self._run_key(run_id, f"llm:{self.llm_calls}")] = (
            time.perf_counter()
        )

    async def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del serialized, messages, parent_run_id, tags, metadata, kwargs
        if (
            self.max_prompt_tokens is not None
            and self.prompt_tokens >= self.max_prompt_tokens
        ):
            raise TokenBudgetExceededError(self.prompt_tokens, self.max_prompt_tokens)
        self.llm_calls += 1
        self._llm_starts[self._run_key(run_id, f"llm:{self.llm_calls}")] = (
            time.perf_counter()
        )

    async def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        del parent_run_id, kwargs
        key = self._run_key(run_id, "")
        started = self._llm_starts.pop(key, None)
        if started is not None:
            self.llm_latencies_ms.append(
                round((time.perf_counter() - started) * 1000.0, 3)
            )
        prompt_tok, cache_hit_tok, completion_tok = _extract_usage_from_llm_result(
            response
        )
        self.prompt_tokens += prompt_tok
        self.cache_hit_tokens += cache_hit_tok
        self.completion_tokens += completion_tok

        if (
            self.max_prompt_tokens is not None
            and self.prompt_tokens > self.max_prompt_tokens
        ):
            raise TokenBudgetExceededError(self.prompt_tokens, self.max_prompt_tokens)

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        del error, parent_run_id, kwargs
        self.llm_errors += 1
        key = self._run_key(run_id, "")
        started = self._llm_starts.pop(key, None)
        if started is not None:
            self.llm_latencies_ms.append(
                round((time.perf_counter() - started) * 1000.0, 3)
            )

    async def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        del input_str, parent_run_id, tags, metadata, inputs, kwargs
        tool_name = str((serialized or {}).get("name") or "unknown_tool")
        bucket = self._ensure_tool_bucket(tool_name)
        bucket["calls"] += 1
        self._tool_starts[self._run_key(run_id, f"tool:{tool_name}")] = (
            tool_name,
            time.perf_counter(),
        )

    async def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        del output, parent_run_id, kwargs
        entry = self._tool_starts.pop(self._run_key(run_id, ""), None)
        if entry is not None:
            tool_name, started = entry
            bucket = self._ensure_tool_bucket(tool_name)
            bucket["latencies_ms"].append(
                round((time.perf_counter() - started) * 1000.0, 3)
            )

    async def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        del error, parent_run_id, kwargs
        entry = self._tool_starts.pop(self._run_key(run_id, ""), None)
        if entry is not None:
            tool_name, started = entry
            bucket = self._ensure_tool_bucket(tool_name)
            bucket["errors"] += 1
            bucket["latencies_ms"].append(
                round((time.perf_counter() - started) * 1000.0, 3)
            )
        else:
            bucket = self._ensure_tool_bucket("unknown_tool")
            bucket["errors"] += 1

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable telemetry summary."""
        tools_summary: dict[str, dict[str, Any]] = {}
        for name, data in self.tools.items():
            latencies = list(data["latencies_ms"])
            tools_summary[name] = {
                "calls": data["calls"],
                "errors": data["errors"],
                "latencies_ms": latencies,
                "avg_latency_ms": (
                    round(sum(latencies) / len(latencies), 3) if latencies else 0.0
                ),
            }
        return {
            "llm_calls": self.llm_calls,
            "llm_errors": self.llm_errors,
            "prompt_tokens": self.prompt_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_miss_tokens": self.cache_miss_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "kv_cache_hit_ratio": self.kv_cache_hit_ratio,
            "estimated_cost_usd": self.estimated_cost_usd,
            "llm_latencies_ms": list(self.llm_latencies_ms),
            "avg_llm_latency_ms": (
                round(sum(self.llm_latencies_ms) / len(self.llm_latencies_ms), 3)
                if self.llm_latencies_ms
                else 0.0
            ),
            "max_prompt_tokens": self.max_prompt_tokens,
            "tools": tools_summary,
        }


__all__ = [
    "DEFAULT_CACHE_HIT_PRICE_PER_1M",
    "DEFAULT_INPUT_PRICE_PER_1M",
    "DEFAULT_OUTPUT_PRICE_PER_1M",
    "MaritimeTelemetryCallback",
    "TokenBudgetExceededError",
]
