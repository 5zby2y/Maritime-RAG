"""工具执行器：权限校验、读写屏障分组（只读并发/副作用串行）、实时去重与结果落账。"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

from ..common.exceptions import error_message
from ..common.models import ToolCallRequest
from ..tools.registry import ToolRegistry, tool_sources
from .context import AgentContextManager, DedupMode, is_shell_tool, shell_failed
from .map_actions import MAX_MAP_OVERLAYS, extract_map_action

MAX_SINGLE_TOOL_TIMEOUT = 180.0
MAX_PARALLEL_TOOLS = 4


def to_openai_tools(catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按工具名排序转为 Function Calling Schema，保持 KV-Cache 前缀稳定。"""
    return [
        {
            "type": "function",
            "function": {
                "name": item["name"],
                "description": item["description"],
                "parameters": item["input_schema"],
            },
        }
        for item in sorted(catalog, key=lambda x: x["name"])
    ]


class ToolExecutor:
    """单轮工具调用调度器：校验 -> 按并发安全分段 -> 去重执行 -> 写入上下文。"""

    def __init__(
        self,
        tools: ToolRegistry,
        *,
        web_search: bool = True,
        on_stage: Callable[..., None] | None = None,
    ) -> None:
        self.tools = tools
        self.web_search = web_search
        self._emit = on_stage or (lambda _stage, **_data: None)

    def _dedup_policy(self, name: str, arguments: dict[str, Any]) -> tuple[DedupMode, bool]:
        """返回 (去重模式, 是否可能修改工作区)。"""
        spec = self.tools.get(name)
        if spec is None:
            return ("consecutive" if is_shell_tool(name) else "task"), is_shell_tool(name)
        if spec.category == "skill":
            return "task", False
        if spec.category == "files":
            return "workspace", False
        if not self.tools.is_concurrency_safe(name, arguments):
            return "consecutive", True
        return "task", False

    def partition_batches(
        self, calls: list[ToolCallRequest], indices: list[int]
    ) -> list[tuple[bool, list[int]]]:
        """连续只读工具合并为并发段，带副作用工具独占串行屏障。"""
        batches: list[tuple[bool, list[int]]] = []
        for idx in indices:
            call = calls[idx]
            if self.tools.is_concurrency_safe(call.name, call.arguments or {}):
                if batches and batches[-1][0]:
                    batches[-1][1].append(idx)
                else:
                    batches.append((True, [idx]))
            else:
                batches.append((False, [idx]))
        return batches

    async def invoke_one(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        allowed_names: set[str],
        call_id: str = "",
        timeout: float = MAX_SINGLE_TOOL_TIMEOUT,
        semaphore: asyncio.Semaphore | None = None,
    ) -> tuple[Any | None, list[dict[str, Any]], str | None]:
        """调用单个工具并返回 (output, sources, error)。"""
        self._emit("tool_running", tool=name, call_id=call_id, arguments=arguments)
        try:
            async with semaphore or nullcontext():
                output = await self.tools.call(
                    name, arguments, allowed_tools=allowed_names, timeout=timeout
                )
            spec = self.tools.get(name)
            sources = tool_sources(output, name, category=spec.category if spec else None)
            return output, sources, None
        except Exception as exc:  # noqa: BLE001
            return None, [], error_message(exc)

    def _record_error(
        self,
        ctx: AgentContextManager,
        call: ToolCallRequest,
        error: str,
        *,
        call_id: str = "",
        emit_failure: bool,
    ) -> dict[str, Any]:
        args = call.arguments if isinstance(call.arguments, dict) else {}
        card = ctx.record_step(call.name, args, error=error)
        ctx.observations.append({"tool": call.name, "error": error})
        if emit_failure:
            self._emit("tool_failed", tool=call.name, call_id=call_id, error=error)
        return card

    def _record_result(
        self,
        ctx: AgentContextManager,
        call: ToolCallRequest,
        output: Any | None,
        sources: list[dict[str, Any]],
        run_error: str | None,
        *,
        call_id: str = "",
        dedup_mode: DedupMode,
        mutates_ws: bool,
    ) -> tuple[dict[str, Any], bool]:
        if run_error is not None:
            return self._record_error(ctx, call, run_error, call_id=call_id, emit_failure=True), False

        name = call.name
        args = call.arguments or {}
        failed_shell = is_shell_tool(name) and shell_failed(output)
        if failed_shell:
            if mutates_ws:
                ctx.workspace_version += 1
        else:
            ctx.mark_called(name, args, dedup_mode=dedup_mode, mutates_workspace=mutates_ws)

        added = ctx.append_evidence(sources, name) if sources else []
        artifacts = (
            list(output["artifacts"][:10])
            if isinstance(output, dict) and isinstance(output.get("artifacts"), list)
            else []
        )
        card = ctx.record_step(name, args, output=output, sources=added, artifacts=artifacts)

        obs: dict[str, Any] = {"tool": name, "arguments": args}
        if failed_shell:
            obs["error"] = card.get("error") or "Shell 执行失败"
            self._emit("tool_failed", tool=name, call_id=call_id, error=obs["error"])
        else:
            self._emit("tool_complete", tool=name, call_id=call_id, sources=len(added))
            map_action = extract_map_action(name, args, output)
            if map_action is not None:
                ctx.map_overlays.append(map_action)
                if len(ctx.map_overlays) > MAX_MAP_OVERLAYS:
                    ctx.map_overlays = ctx.map_overlays[-MAX_MAP_OVERLAYS:]
                self._emit("map_action", map_action=map_action)
        if added:
            obs["sources"] = len(added)
        if artifacts:
            obs["artifacts"] = artifacts
        ctx.observations.append(obs)
        return card, not failed_shell

    async def execute_batch(
        self,
        calls: list[ToolCallRequest],
        allowed_names: set[str],
        ctx: AgentContextManager,
        *,
        deadline: float | None = None,
    ) -> list[tuple[str, dict[str, Any]]]:
        """执行一轮模型发起的全部工具调用，返回与 call_id 对齐的观察卡片列表。"""
        cards: dict[int, dict[str, Any]] = {}
        policies: dict[int, tuple[DedupMode, bool]] = {}
        valid_indices: list[int] = []

        # 1. 静态权限与参数预检
        for idx, call in enumerate(calls):
            err = (
                call.invalid_error
                or ("联网搜索已关闭" if not self.web_search and self.tools.is_web_tool(call.name) else None)
                or (
                    "工具不存在、未被允许或参数格式无效"
                    if call.name not in allowed_names or not isinstance(call.arguments, dict)
                    else None
                )
            )
            if err:
                cards[idx] = self._record_error(ctx, call, err, emit_failure=False)
            else:
                policies[idx] = self._dedup_policy(call.name, call.arguments)
                valid_indices.append(idx)

        loop = asyncio.get_running_loop()
        semaphore = asyncio.Semaphore(MAX_PARALLEL_TOOLS)
        had_success = False
        evidence_before = len(ctx.evidence)
        started = time.perf_counter()

        def remaining_timeout() -> float:
            if deadline is None:
                return MAX_SINGLE_TOOL_TIMEOUT
            left = deadline - loop.time()
            if left <= 0:
                raise TimeoutError("规划循环已达总时长上限")
            return min(MAX_SINGLE_TOOL_TIMEOUT, left)

        async def run_one(idx: int, timeout: float, sem: asyncio.Semaphore | None = None) -> bool:
            call = calls[idx]
            cid = call.id or f"call_{idx}"
            output, sources, run_error = await self.invoke_one(
                call.name, call.arguments or {},
                allowed_names=allowed_names, call_id=cid, timeout=timeout, semaphore=sem,
            )
            dedup_mode, mutates_ws = policies[idx]
            card, ok = self._record_result(
                ctx, call, output, sources, run_error,
                call_id=cid, dedup_mode=dedup_mode, mutates_ws=mutates_ws,
            )
            cards[idx] = card
            return ok

        try:
            # 2. 按读写屏障逐段去重并执行
            for is_parallel, group in self.partition_batches(calls, valid_indices):
                runnable: list[int] = []
                seen_in_group: set[str] = set()
                for idx in group:
                    call = calls[idx]
                    args = call.arguments or {}
                    dedup_mode, _ = policies[idx]
                    sig = ctx.call_signature(call.name, args)
                    dup = ctx.check_duplicate(call.name, args, dedup_mode=dedup_mode)
                    if dup:
                        cards[idx] = self._record_error(ctx, call, dup, emit_failure=False)
                    elif sig in seen_in_group:
                        cards[idx] = self._record_error(
                            ctx, call, "同一并发段中重复发起了完全相同的工具调用", emit_failure=False
                        )
                    else:
                        seen_in_group.add(sig)
                        runnable.append(idx)

                if not runnable:
                    continue
                if is_parallel and len(runnable) > 1:
                    timeout = remaining_timeout()
                    outcomes = await asyncio.gather(*(run_one(i, timeout, semaphore) for i in runnable))
                    had_success = had_success or any(outcomes)
                else:
                    for i in runnable:
                        had_success = (await run_one(i, remaining_timeout())) or had_success
        finally:
            ctx.tool_execution_ms += (time.perf_counter() - started) * 1000.0
            called_names = {calls[i].name for i in valid_indices}
            knowledge_only = bool(called_names) and called_names <= {"knowledge_search", "search_knowledge_documents"}
            ctx.record_round_outcome(
                had_success=had_success,
                knowledge_only=knowledge_only,
                new_evidence_count=max(0, len(ctx.evidence) - evidence_before),
            )

        return [(calls[i].id or f"call_{i}", cards[i]) for i in range(len(calls)) if i in cards]
