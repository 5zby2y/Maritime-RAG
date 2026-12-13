"""Tool validation, ordered execution and recording of evidence and artifacts."""

import asyncio
from dataclasses import dataclass

from ..core.exceptions import error_message
from ..tools.registry import tool_sources
from .context import AgentContextManager
from .observations import append_evidence, collect_artifacts

__all__ = ["ToolExecutor", "collect_artifacts", "is_web_tool"]

MAX_CONCURRENT_CALLS = 4
MAX_TOOL_SECONDS = 180.0


@dataclass(frozen=True)
class _ToolOutcome:
    output: object | None = None
    sources: list[dict] | None = None
    error: str | None = None


def is_web_tool(name: str) -> bool:
    return name.endswith(("__web_search", "__web_fetch"))


def _is_concurrency_safe(name: str, arguments: dict) -> bool:
    """参数感知的并发安全判定：Shell 与带 export_csv 写文件的工具均视为有副作用（屏障串行）。"""
    return (
        name != "native__shell" and not str(arguments.get("export_csv") or "").strip()
    )


def _partition_execution_batches(
    calls: list[dict], indices: list[int]
) -> list[list[int]]:
    """Consecutive reads may run together. A write always gets its own group."""
    batches = []
    reads = []
    for idx in indices:
        call = calls[idx]
        if _is_concurrency_safe(call["name"], call["arguments"]):
            reads.append(idx)
        else:
            if reads:
                batches.append(reads)
                reads = []
            batches.append([idx])
    if reads:
        batches.append(reads)
    return batches


class ToolExecutor:
    """Run tools within one planning round and record outcomes in request order."""

    def __init__(self, tools, event, *, web_search: bool):
        self.tools = tools
        self.event = event
        self.web_search = web_search

    def _validate(
        self, calls: list[dict], allowed_names: set[str], ctx: AgentContextManager
    ) -> tuple[list[int], dict[int, str]]:
        errors: dict[int, str] = {}
        runnable_indices: list[int] = []
        batch_seen: set[str] = set()
        for idx, call in enumerate(calls):
            name = call.get("name", "")
            arguments = call.get("arguments")
            if call.get("invalid_error"):
                error = str(call["invalid_error"])
            elif not self.web_search and is_web_tool(name):
                error = "联网搜索已关闭"
            elif name not in allowed_names or not isinstance(arguments, dict):
                error = "工具不存在、未被允许或参数格式无效"
            else:
                error = ctx.check_duplicate(name, arguments, batch_seen=batch_seen)
            if error is None:
                runnable_indices.append(idx)
            else:
                errors[idx] = error
        return runnable_indices, errors

    async def _invoke_one(
        self,
        call: dict,
        semaphore: asyncio.Semaphore,
        deadline: float,
        expired: asyncio.Event,
    ) -> _ToolOutcome:
        name, arguments = call["name"], call["arguments"]
        budget = asyncio.timeout_at(deadline)
        try:
            # Queueing counts against the common deadline. An uncontended semaphore
            # can be acquired without yielding, so check the clock before dispatch.
            async with budget, semaphore:
                now = asyncio.get_running_loop().time()
                if expired.is_set() or now >= deadline:
                    raise TimeoutError
                budget.reschedule(min(deadline, now + MAX_TOOL_SECONDS))
                self.event("tool_running", tool=name, arguments=arguments)
                output = await self.tools.call(name, arguments)
            return _ToolOutcome(output, tool_sources(output, name))
        except Exception as exc:  # noqa: BLE001 - isolate a tool failure, propagate cancellation
            return _ToolOutcome(error=error_message(exc))
        finally:
            # A loop timer may fire slightly before the next clock tick. Once the
            # shared timer fires, never start a later group, even on that same tick.
            if budget.expired() and budget.when() == deadline:
                expired.set()

    async def _run(
        self, calls: list[dict], runnable_indices: list[int], deadline: float
    ) -> dict[int, _ToolOutcome]:
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_CALLS)
        expired = asyncio.Event()
        outcomes: dict[int, _ToolOutcome] = {}
        for group in _partition_execution_batches(calls, runnable_indices):
            results = await asyncio.gather(
                *(
                    self._invoke_one(calls[i], semaphore, deadline, expired)
                    for i in group
                )
            )
            outcomes.update(zip(group, results, strict=True))
        return outcomes

    def _record_result(
        self,
        call: dict,
        outcome: _ToolOutcome,
        ctx: AgentContextManager,
        observations: list[dict],
        evidence: list[dict],
    ) -> dict:
        """Store returned results in request order for stable evidence IDs."""
        name, arguments = call["name"], call["arguments"]
        output = outcome.output
        ctx.mark_called(name, arguments)
        added = (
            append_evidence(evidence, outcome.sources, name)
            if name != "native__shell" and outcome.sources
            else []
        )
        files = output.get("artifacts") if isinstance(output, dict) else None
        artifacts = files[:10] if isinstance(files, list) else []
        card = ctx.record_step(
            name,
            arguments,
            output=output,
            sources=added,
            artifacts=artifacts,
            track_failure=False,
        )
        observation = {"tool": name, "arguments": arguments}
        if added:
            observation["sources"] = len(added)
        if artifacts:
            observation["artifacts"] = artifacts
        observations.append(observation)
        if card["status"] == "error":
            observation["error"] = card["error"]
            self.event("tool_failed", tool=name, error=card["error"])
        else:
            self.event("tool_complete", tool=name, sources=len(added))
        return card

    async def execute(
        self,
        calls: list[dict],
        allowed_names: set[str],
        ctx: AgentContextManager,
        observations: list[dict],
        evidence: list[dict],
        *,
        remaining_seconds: float,
    ) -> list[tuple[str, dict]]:
        """Validate a batch of tool calls, execute read-only calls in parallel, and record cards."""
        deadline = asyncio.get_running_loop().time() + remaining_seconds
        runnable, errors = self._validate(calls, allowed_names, ctx)
        outcomes = await self._run(calls, runnable, deadline)
        tool_cards: list[tuple[str, dict]] = []
        had_success = False
        for idx, call in enumerate(calls):
            call_id = str(call.get("id") or f"call_{idx}")
            name = call.get("name", "")
            error = errors[idx] if idx in errors else outcomes[idx].error
            if error is None:
                card = self._record_result(
                    call, outcomes[idx], ctx, observations, evidence
                )
                had_success |= card["status"] == "ok"
            else:
                arguments = call.get("arguments")
                card = ctx.record_step(
                    name,
                    arguments if isinstance(arguments, dict) else {},
                    error=error,
                    track_failure=False,
                )
                observations.append({"tool": name, "error": error})
                if idx in outcomes:
                    self.event("tool_failed", tool=name, error=error)
            tool_cards.append((call_id, card))

        ctx.record_round_outcome(had_success=had_success)
        return tool_cards
