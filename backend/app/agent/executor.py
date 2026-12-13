"""Tool validation, ordered execution and recording of evidence and artifacts."""

import asyncio
import time

from ..core.exceptions import error_message
from ..tools.registry import tool_sources
from .context import AgentContextManager, call_signature
from .routing import is_web_tool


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


def _append_evidence(
    evidence: list[dict], sources: list[dict], tool_name: str
) -> list[dict]:
    """去重并按容量上限（最多 35 条、总长 60000 字）将原始证据编入 S1/S2... 证据池。"""
    added: list[dict] = []
    seen = {(s.get("text"), s.get("url")) for s in evidence}
    total_chars = sum(len(s["text"]) for s in evidence)

    for source in sources[:10]:
        text = source.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        key = (text, source.get("url"))
        if key in seen:
            continue
        remaining = 60000 - total_chars
        if len(evidence) >= 35 or remaining < 200:
            break
        snippet = text[: min(16000, remaining)]
        item = {
            **source,
            "id": f"S{len(evidence) + 1}",
            "tool": tool_name,
            "text": snippet,
        }
        if len(snippet) < len(text):
            item["truncated"] = True
        evidence.append(item)
        added.append(item)
        seen.add(key)
        total_chars += len(snippet)
    return added


def collect_artifacts(observations: list[dict]) -> list[dict]:
    seen = set()
    artifacts = []
    for observation in observations:
        for artifact in observation.get("artifacts", []):
            if isinstance(artifact, dict) and artifact.get("id") not in seen:
                seen.add(artifact.get("id"))
                artifacts.append(artifact)
    return artifacts


class ToolExecutor:
    """Run tools within one planning round and record outcomes in request order."""

    def __init__(self, tools, event, *, web_search: bool):
        self.tools = tools
        self.event = event
        self.web_search = web_search

    def _validate(self, calls, allowed_names, ctx):
        errors: dict[int, str] = {}
        runnable_indices: list[int] = []
        batch_seen: set[str] = set()

        for idx, call in enumerate(calls):
            name = call.get("name", "")
            arguments = call.get("arguments")
            error: str | None = None
            if call.get("invalid_error"):
                error = str(call["invalid_error"])
            elif not self.web_search and is_web_tool(name):
                error = "联网搜索已关闭"
            elif name not in allowed_names or not isinstance(arguments, dict):
                error = "工具不存在、未被允许或参数格式无效"
            elif dup := ctx.check_duplicate(name, arguments):
                error = dup
            else:
                call_key = call_signature(name, arguments)
                if call_key in batch_seen:
                    error = "同一轮中重复发起了完全相同的工具调用"
                else:
                    batch_seen.add(call_key)
                    runnable_indices.append(idx)
            if error is not None:
                errors[idx] = error
        return runnable_indices, errors

    async def _invoke_one(
        self,
        name: str,
        arguments: dict,
        *,
        timeout: float,
        semaphore: asyncio.Semaphore,
    ) -> tuple[object | None, list[dict], str | None]:
        self.event("tool_running", tool=name, arguments=arguments)
        try:
            async with semaphore:
                output = await asyncio.wait_for(
                    self.tools.call(name, arguments), timeout=timeout
                )
            return output, tool_sources(output, name), None
        except Exception as exc:  # noqa: BLE001
            return None, [], error_message(exc)

    async def _run(self, calls, runnable_indices, remaining_seconds):
        # 读写分段屏障调度：相邻只读工具并发执行，遇到 Shell 或 export_csv 等写操作则按序串行屏障
        batch_started = time.monotonic()
        semaphore = asyncio.Semaphore(4)
        outcomes: dict[int, tuple[object | None, list[dict], str | None]] = {}

        for group in _partition_execution_batches(calls, runnable_indices):
            left = remaining_seconds - (time.monotonic() - batch_started)
            per_call_timeout = min(180.0, max(5.0, left))
            results = await asyncio.gather(
                *(
                    self._invoke_one(
                        calls[i]["name"],
                        calls[i]["arguments"],
                        timeout=per_call_timeout,
                        semaphore=semaphore,
                    )
                    for i in group
                )
            )
            outcomes.update(zip(group, results))
        return outcomes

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
        runnable, errors = self._validate(calls, allowed_names, ctx)
        outcomes = await self._run(calls, runnable, remaining_seconds)
        tool_cards: list[tuple[str, dict]] = []
        had_success = False
        for idx, call in enumerate(calls):
            pre_error = errors.get(idx)
            call_id = str(call.get("id") or f"call_{idx}")
            name = call.get("name", "")
            raw_args = call.get("arguments")
            arguments = raw_args if isinstance(raw_args, dict) else {}
            output, sources, run_error = (
                (None, [], None) if pre_error is not None else outcomes[idx]
            )
            error = pre_error or run_error

            if error is not None:
                card = ctx.record_step(
                    name, arguments, error=error, track_failure=False
                )
                observations.append({"tool": name, "error": error})
                if run_error is not None:
                    self.event("tool_failed", tool=name, error=run_error)
                tool_cards.append((call_id, card))
                continue

            # 仅在工具成功执行后记录去重签名，瞬时报错允许下一轮重试
            ctx.mark_called(name, arguments)
            if name != "native__shell" or (
                isinstance(output, dict)
                and output.get("exit_code") == 0
                and not output.get("timed_out")
            ):
                had_success = True

            added = (
                _append_evidence(evidence, sources, name)
                if name != "native__shell"
                else []
            )
            artifacts = (
                list(output["artifacts"][:10])
                if isinstance(output, dict)
                and isinstance(output.get("artifacts"), list)
                else []
            )
            card = ctx.record_step(
                name,
                arguments,
                output=output,
                sources=added,
                artifacts=artifacts,
                track_failure=False,
            )
            observation: dict = {"tool": name, "arguments": arguments}
            if added:
                observation["sources"] = len(added)
            if artifacts:
                observation["artifacts"] = artifacts
            observations.append(observation)
            self.event("tool_complete", tool=name, sources=len(added))
            tool_cards.append((call_id, card))

        ctx.record_round_outcome(had_success=had_success)
        return tool_cards
