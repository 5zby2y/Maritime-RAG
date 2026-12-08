"""Reusable state-machine guards, budget evaluators, and 4-state tool ledger helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass

from .state import (
    BudgetState,
    SupervisorState,
    ToolLedgerEntry,
    ToolLedgerStatus,
    _merge_ledger,
)

DEFAULT_MAX_ROUNDS = 16
DEFAULT_MAX_TOOL_CALLS = 32
DEFAULT_MAX_PROMPT_TOKENS = 200_000
DEFAULT_MAX_WALL_SECONDS = 240.0

_SKIP_STATUSES = frozenset({"succeeded", "permanent_failed"})


@dataclass(frozen=True)
class BudgetEvaluation:
    """Result of evaluating 4-dimensional execution budget constraints."""

    exceeded: bool
    reason: str = ""
    violations: tuple[str, ...] = ()


def init_budget(
    *,
    max_wall_seconds: float | None = DEFAULT_MAX_WALL_SECONDS,
    now_monotonic: float | None = None,
) -> BudgetState:
    """Initialize a fresh BudgetState with monotonic start and optional deadline."""
    now = time.monotonic() if now_monotonic is None else float(now_monotonic)
    budget: BudgetState = {
        "rounds": 0,
        "tool_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "started_monotonic": now,
    }
    if max_wall_seconds is not None and max_wall_seconds > 0:
        budget["deadline_monotonic"] = now + float(max_wall_seconds)
    return budget


def advance_budget(
    budget: BudgetState | None,
    *,
    rounds_delta: int = 0,
    tool_calls_delta: int = 0,
    prompt_tokens_delta: int = 0,
    completion_tokens_delta: int = 0,
) -> BudgetState:
    """Return an updated BudgetState copy with incremented usage counters."""
    updated: BudgetState = dict(budget or {})  # type: ignore[assignment]
    updated["rounds"] = max(0, int(updated.get("rounds", 0)) + int(rounds_delta))
    updated["tool_calls"] = max(
        0, int(updated.get("tool_calls", 0)) + int(tool_calls_delta)
    )
    updated["prompt_tokens"] = max(
        0, int(updated.get("prompt_tokens", 0)) + int(prompt_tokens_delta)
    )
    updated["completion_tokens"] = max(
        0, int(updated.get("completion_tokens", 0)) + int(completion_tokens_delta)
    )
    return updated


def evaluate_budget(
    budget: BudgetState | None,
    *,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    max_prompt_tokens: int = DEFAULT_MAX_PROMPT_TOKENS,
    max_wall_seconds: float | None = None,
    now_monotonic: float | None = None,
) -> BudgetEvaluation:
    """Evaluate all 4 supervisor budget dimensions: rounds, tool calls, prompt tokens, deadline."""
    state = budget or {}
    now = time.monotonic() if now_monotonic is None else float(now_monotonic)
    violations: list[str] = []
    reasons: list[str] = []

    rounds = int(state.get("rounds", 0))
    if rounds >= max_rounds:
        violations.append("max_rounds")
        reasons.append(f"轮次达到上限（{rounds}/{max_rounds}）")

    tool_calls = int(state.get("tool_calls", 0))
    if tool_calls >= max_tool_calls:
        violations.append("max_tool_calls")
        reasons.append(f"工具调用次数达到上限（{tool_calls}/{max_tool_calls}）")

    prompt_tokens = int(state.get("prompt_tokens", 0))
    if prompt_tokens >= max_prompt_tokens:
        violations.append("max_prompt_tokens")
        reasons.append(f"输入 Token 达到上限（{prompt_tokens}/{max_prompt_tokens}）")

    deadline = state.get("deadline_monotonic")
    started = state.get("started_monotonic")
    if deadline is not None and float(deadline) > 0 and now >= float(deadline):
        violations.append("deadline")
        reasons.append("任务执行已超过截止时间")
    elif (
        max_wall_seconds is not None
        and max_wall_seconds > 0
        and started is not None
        and float(started) > 0
        and (now - float(started)) >= float(max_wall_seconds)
    ):
        violations.append("deadline")
        reasons.append(f"任务执行时长达到上限（{float(max_wall_seconds):.1f}s）")

    return BudgetEvaluation(
        exceeded=bool(violations),
        reason="；".join(reasons),
        violations=tuple(violations),
    )


def record_tool_attempt(
    ledger: dict[str, ToolLedgerEntry] | None,
    key: str,
    status: ToolLedgerStatus,
    error: str = "",
) -> dict[str, ToolLedgerEntry]:
    """Record a tool execution state transition into the 4-state tool ledger."""
    current = ledger or {}
    prev = current.get(key)
    if prev is None:
        attempts = 1
    elif prev.get("status") == "in_flight" and status != "in_flight":
        attempts = max(1, int(prev.get("attempts", 1)))
    else:
        attempts = int(prev.get("attempts", 0)) + 1

    delta: dict[str, ToolLedgerEntry] = {
        key: ToolLedgerEntry(
            status=status,
            attempts=attempts,
            last_error="" if status == "succeeded" else str(error or ""),
        )
    }
    return _merge_ledger(current, delta)


def should_skip_tool_call(
    ledger: dict[str, ToolLedgerEntry] | None,
    key: str,
    *,
    max_retries: int | None = None,
) -> bool:
    """Return True only for terminal ledger entries (succeeded/permanent_failed).

    Transient ``retryable_failed`` entries remain eligible for retry (fixes P2 #14)
    unless an explicit ``max_retries`` cap has been reached.
    """
    if not ledger or key not in ledger:
        return False
    entry = ledger[key]
    status = entry.get("status")
    if status in _SKIP_STATUSES:
        return True
    return bool(
        status == "retryable_failed"
        and max_retries is not None
        and int(entry.get("attempts", 0)) >= int(max_retries)
    )


def skip_reason_for_tool_call(
    ledger: dict[str, ToolLedgerEntry] | None,
    key: str,
    *,
    max_retries: int | None = None,
) -> str | None:
    """Return a human-readable skip reason when a tool call should be skipped."""
    if not should_skip_tool_call(ledger, key, max_retries=max_retries):
        return None
    entry = (ledger or {}).get(key) or {}
    status = entry.get("status")
    if status == "succeeded":
        return "相同的工具调用已成功执行过，已跳过重复调用"
    if status == "permanent_failed":
        detail = str(entry.get("last_error") or "").strip()
        return (
            f"相同的工具调用此前发生不可恢复错误（{detail}），已跳过重复调用"
            if detail
            else "相同的工具调用此前发生不可恢复错误，已跳过重复调用"
        )
    return "相同的工具调用重试次数已达上限，已跳过重复调用"


def guard_budget_node(
    state: SupervisorState,
    *,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
    max_prompt_tokens: int = DEFAULT_MAX_PROMPT_TOKENS,
    max_wall_seconds: float | None = None,
) -> SupervisorState:
    """Pure state-machine guard node checking supervisor budget limits."""
    check = evaluate_budget(
        state.get("budget"),
        max_rounds=max_rounds,
        max_tool_calls=max_tool_calls,
        max_prompt_tokens=max_prompt_tokens,
        max_wall_seconds=max_wall_seconds,
    )
    if check.exceeded:
        return {
            "halted": True,
            "halt_reason": check.reason,
        }
    return {
        "halted": False,
        "halt_reason": "",
    }


__all__ = [
    "DEFAULT_MAX_PROMPT_TOKENS",
    "DEFAULT_MAX_ROUNDS",
    "DEFAULT_MAX_TOOL_CALLS",
    "DEFAULT_MAX_WALL_SECONDS",
    "BudgetEvaluation",
    "advance_budget",
    "evaluate_budget",
    "guard_budget_node",
    "init_budget",
    "record_tool_attempt",
    "should_skip_tool_call",
    "skip_reason_for_tool_call",
]
