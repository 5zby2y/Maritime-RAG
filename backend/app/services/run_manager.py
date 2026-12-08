"""Fully async event-loop run manager with strict cancellation slot accounting (fixes P2 #15)."""

from __future__ import annotations

import asyncio
import inspect
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from ..core.exceptions import AppError, ConflictError, NotFoundError, error_message

logger = logging.getLogger(__name__)

ACTIVE_STATUSES = frozenset({"running", "cancelling"})
NON_EVICTABLE_STATUSES = frozenset({"running", "cancelling", "awaiting_approval"})
STREAM_TERMINAL_STATUSES = frozenset(
    {"complete", "done", "failed", "cancelled", "awaiting_approval"}
)


def _count_positional_params(fn: Any) -> tuple[int, bool]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 0, False
    positional = 0
    has_var_pos = False
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_var_pos = True
    return positional, has_var_pos


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


async def _invoke_cleanup_hook(
    hook: Callable[..., Any] | None, run_id: str
) -> None:
    """Invoke an optional sync or async cleanup hook and wait until it completes."""
    if hook is None:
        return
    positional, has_var_pos = _count_positional_params(hook)
    if positional >= 1 or has_var_pos:
        raw = hook(run_id)
    else:
        raw = hook()
    if inspect.isawaitable(raw):
        task = asyncio.ensure_future(raw)
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
        await task


async def _invoke_runner(
    runner: Callable[..., Awaitable[Any]],
    emit: Callable[[dict[str, Any]], None],
) -> Any:
    positional, has_var_pos = _count_positional_params(runner)
    if positional >= 1 or has_var_pos:
        res = runner(emit)
    elif _supports_kwarg(runner, "on_event"):
        res = runner(on_event=emit)
    else:
        res = runner()
    if inspect.isawaitable(res):
        return await res
    return res


async def _invoke_resume_runner(
    resume_runner: Callable[..., Awaitable[Any]],
    *,
    approved: bool,
    reason: str,
    emit: Callable[[dict[str, Any]], None],
    thread_id: str,
) -> Any:
    try:
        sig = inspect.signature(resume_runner)
    except (TypeError, ValueError):
        res = resume_runner(approved, reason, emit)
        return await res if inspect.isawaitable(res) else res

    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if has_var_kw or "approved" in params:
        kwargs["approved"] = approved
    if has_var_kw or "reason" in params:
        kwargs["reason"] = reason
    if has_var_kw or "on_event" in params:
        kwargs["on_event"] = emit
    elif "emit" in params:
        kwargs["emit"] = emit
    if has_var_kw or "thread_id" in params:
        kwargs["thread_id"] = thread_id

    if kwargs:
        res = resume_runner(**kwargs)
    else:
        positional, has_var_pos = _count_positional_params(resume_runner)
        if positional >= 3 or has_var_pos:
            res = resume_runner(approved, reason, emit)
        elif positional == 2:
            res = resume_runner(approved, reason)
        elif positional == 1:
            res = resume_runner(approved)
        else:
            res = resume_runner()
    return await res if inspect.isawaitable(res) else res


@dataclass
class _RunRecord:
    run_id: str
    tenant_id: str
    user_id: str
    session_id: str
    thread_id: str
    question: str
    request_id: str | None
    status: str = "running"
    slot_held: bool = True
    cancel_requested: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)
    result: Any = None
    error: str | None = None
    approval_request: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    task: asyncio.Task[Any] | None = None
    on_cleanup: Callable[..., Any] | None = None
    resume_runner: Callable[..., Awaitable[Any]] | None = None
    event_seq: int = 0
    subscribers: set[asyncio.Queue[dict[str, Any] | None]] = field(default_factory=set)
    done_event: asyncio.Event = field(default_factory=asyncio.Event)

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.run_id,
            "run_id": self.run_id,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "session": self.session_id,
            "session_id": self.session_id,
            "thread_id": self.thread_id,
            "question": self.question,
            "request_id": self.request_id,
            "status": self.status,
            "slot_held": self.slot_held,
            "events": deepcopy(self.events),
            "result": deepcopy(self.result),
            "error": self.error,
            "approval_request": deepcopy(self.approval_request),
            "metadata": deepcopy(self.metadata),
        }


class AsyncRunManager:
    """Native asyncio task manager with tenant concurrency caps, SSE replay, and HITL resume.

    Concurrency slot release invariant (P2 #15):
        ``cancel_run(run_id)`` signals cancellation and moves the run to ``"cancelling"``
        without releasing its global or per-tenant concurrency slot. The slot is released
        strictly inside the background task's ``finally:`` block **after** any registered
        ``on_cleanup`` hook finishes executing, at which point status becomes ``"cancelled"``.
    """

    def __init__(
        self,
        *,
        max_concurrent: int = 8,
        max_per_tenant: int = 2,
        max_retained_finished: int = 200,
        default_executor: Any = None,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent 必须大于等于 1")
        if max_per_tenant < 1:
            raise ValueError("max_per_tenant 必须大于等于 1")
        self.max_concurrent = int(max_concurrent)
        self.max_per_tenant = int(max_per_tenant)
        self.max_retained_finished = max(1, int(max_retained_finished))
        self._default_executor = default_executor
        self._runs: dict[str, _RunRecord] = {}

    @property
    def active_count(self) -> int:
        """Number of runs currently holding a concurrency slot (running + cancelling)."""
        return sum(1 for rec in self._runs.values() if rec.slot_held)

    def tenant_active_count(self, tenant_id: str) -> int:
        """Number of active concurrency slots held by a specific tenant."""
        return sum(
            1
            for rec in self._runs.values()
            if rec.slot_held and rec.tenant_id == tenant_id
        )

    def _check_capacity(self, tenant_id: str) -> None:
        if self.active_count >= self.max_concurrent:
            raise ConflictError(
                f"系统全局并发任务已达上限（{self.max_concurrent}），请稍后重试"
            )
        if self.tenant_active_count(tenant_id) >= self.max_per_tenant:
            raise ConflictError(
                f"租户 {tenant_id} 并发任务已达上限（{self.max_per_tenant}），请等待现有任务结束"
            )

    def _evict_finished(self) -> None:
        finished_ids = [
            rid
            for rid, rec in self._runs.items()
            if rec.status not in NON_EVICTABLE_STATUSES and not rec.slot_held
        ]
        overflow = len(finished_ids) - self.max_retained_finished
        for rid in finished_ids[: max(0, overflow)]:
            del self._runs[rid]

    def _publish_event(
        self,
        rec: _RunRecord,
        payload: dict[str, Any],
        *,
        terminal: bool = False,
    ) -> dict[str, Any]:
        rec.event_seq += 1
        seq = rec.event_seq
        raw = dict(payload) if isinstance(payload, dict) else {"data": payload}
        event_type = str(raw.get("type") or raw.get("stage") or "message")
        stage = str(raw.get("stage") or event_type)
        entry: dict[str, Any] = {
            **raw,
            "id": seq,
            "seq": seq,
            "type": event_type,
            "stage": stage,
        }
        if terminal:
            entry["terminal"] = True
        rec.events.append(entry)

        for queue in list(rec.subscribers):
            queue.put_nowait(deepcopy(entry))
            if terminal:
                queue.put_nowait(None)
        return entry

    def _finalize_run(
        self,
        rec: _RunRecord,
        *,
        result: Any = None,
        cancelled: bool = False,
        error: str | None = None,
    ) -> None:
        if cancelled:
            if rec.cancel_requested:
                rec.status = "cancelled"
                rec.approval_request = None
                self._publish_event(
                    rec,
                    {
                        "type": "cancelled",
                        "stage": "cancelled",
                        "status": "cancelled",
                    },
                    terminal=True,
                )
            elif result is not None:
                rec.status = "complete"
                rec.result = result
                rec.approval_request = None
                self._publish_event(
                    rec,
                    {
                        "type": "done",
                        "stage": "done",
                        "status": "complete",
                        "result": result,
                    },
                    terminal=True,
                )
            else:
                msg = "任务被意外中断，请重试。"
                rec.status = "failed"
                rec.error = msg
                rec.approval_request = None
                self._publish_event(
                    rec,
                    {
                        "type": "failed",
                        "stage": "failed",
                        "status": "failed",
                        "error": msg,
                    },
                    terminal=True,
                )
            rec.done_event.set()
            return

        if error is not None:
            rec.status = "failed"
            rec.error = error
            rec.result = None
            rec.approval_request = None
            self._publish_event(
                rec,
                {
                    "type": "failed",
                    "stage": "failed",
                    "status": "failed",
                    "error": error,
                },
                terminal=True,
            )
            rec.done_event.set()
            return

        if isinstance(result, dict) and result.get("status") == "awaiting_approval":
            approval_request = result.get("approval_request")
            thread_id = str(result.get("thread_id") or rec.thread_id or rec.session_id)
            rec.status = "awaiting_approval"
            rec.result = result
            rec.approval_request = (
                dict(approval_request) if isinstance(approval_request, dict) else approval_request
            )
            rec.thread_id = thread_id
            self._publish_event(
                rec,
                {
                    "type": "awaiting_approval",
                    "stage": "awaiting_approval",
                    "status": "awaiting_approval",
                    "approval_request": approval_request,
                    "thread_id": thread_id,
                },
                terminal=True,
            )
            rec.done_event.set()
            return

        rec.status = "complete"
        rec.result = result
        rec.error = None
        rec.approval_request = None
        self._publish_event(
            rec,
            {
                "type": "done",
                "stage": "done",
                "status": "complete",
                "result": result,
            },
            terminal=True,
        )
        rec.done_event.set()

    def _make_emitter(self, rec: _RunRecord) -> Callable[[dict[str, Any]], None]:
        def emit(value: dict[str, Any]) -> None:
            if (
                isinstance(value, dict)
                and value.get("type") == "awaiting_approval"
                and not value.get("terminal")
            ):
                return
            self._publish_event(rec, value)

        return emit

    def _spawn_task(
        self,
        rec: _RunRecord,
        coro_factory: Callable[[Callable[[dict[str, Any]], None]], Awaitable[Any]],
        *,
        on_cleanup: Callable[..., Any] | None,
    ) -> asyncio.Task[Any]:
        emit = self._make_emitter(rec)
        rec.done_event = asyncio.Event()

        async def _driver() -> None:
            result: Any = None
            cancelled = False
            err: str | None = None
            try:
                if rec.cancel_requested:
                    raise asyncio.CancelledError()
                result = await _invoke_runner(coro_factory, emit)
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:  # noqa: BLE001
                err = error_message(exc)
            finally:
                try:
                    await _invoke_cleanup_hook(on_cleanup, rec.run_id)
                except Exception as cleanup_exc:  # noqa: BLE001
                    logger.warning(
                        "Run %s cleanup hook failed: %s", rec.run_id, cleanup_exc
                    )
                finally:
                    # Strictly release concurrency slot ONLY after cleanup finishes (P2 #15).
                    rec.task = None
                    rec.slot_held = False
                    self._finalize_run(
                        rec,
                        result=result,
                        cancelled=cancelled,
                        error=err,
                    )
                    self._evict_finished()

        task = asyncio.create_task(_driver(), name=f"maritime-run-{rec.run_id}")
        rec.task = task
        return task

    async def start_run(
        self,
        runner: Callable[..., Awaitable[Any]] | None = None,
        *,
        run_id: str | None = None,
        session_id: str = "",
        tenant_id: str = "default",
        user_id: str = "local",
        thread_id: str | None = None,
        request_id: str | None = None,
        question: str = "",
        metadata: dict[str, Any] | None = None,
        on_cleanup: Callable[..., Any] | None = None,
        resume_runner: Callable[..., Awaitable[Any]] | None = None,
    ) -> str:
        """Schedule a coroutine on the current asyncio loop with concurrency enforcement."""
        effective_tenant = str(tenant_id or "default").strip() or "default"
        effective_user = str(user_id or "local").strip() or "local"

        if request_id:
            for existing_id, rec in self._runs.items():
                if (
                    rec.tenant_id == effective_tenant
                    and rec.session_id == session_id
                    and rec.request_id == request_id
                ):
                    if rec.question != question:
                        raise ConflictError("重复请求的问题不一致")
                    if (
                        metadata is not None
                        and "options" in metadata
                        and rec.metadata.get("options") != metadata.get("options")
                    ):
                        raise ConflictError("重复请求的问题或回答设置不一致")
                    return existing_id

        if runner is None:
            if self._default_executor is None or not callable(
                getattr(self._default_executor, "answer", None)
            ):
                raise AppError("未提供可执行的 runner 协程或默认执行器")

            async def _default_runner(emit: Callable[[dict[str, Any]], None]) -> Any:
                return await self._default_executor.answer(
                    session_id,
                    question,
                    on_event=emit,
                )

            effective_runner: Callable[..., Awaitable[Any]] = _default_runner
        else:
            effective_runner = runner

        self._check_capacity(effective_tenant)

        rid = str(run_id or uuid.uuid4().hex)
        if rid in self._runs:
            raise ConflictError(f"任务 ID 已存在：{rid}")

        effective_thread = str(thread_id or session_id or rid)
        record = _RunRecord(
            run_id=rid,
            tenant_id=effective_tenant,
            user_id=effective_user,
            session_id=str(session_id or ""),
            thread_id=effective_thread,
            question=str(question or ""),
            request_id=request_id,
            status="running",
            slot_held=True,
            metadata=dict(metadata or {}),
            on_cleanup=on_cleanup,
            resume_runner=resume_runner,
        )
        self._runs[rid] = record
        self._evict_finished()
        self._spawn_task(record, effective_runner, on_cleanup=on_cleanup)
        return rid

    async def cancel_run(self, run_id: str) -> dict[str, Any]:
        """Request cancellation of a run without prematurely releasing its concurrency slot."""
        rec = self._runs.get(run_id)
        if rec is None:
            raise NotFoundError(f"任务不存在：{run_id}")

        if rec.status == "running":
            rec.cancel_requested = True
            rec.status = "cancelling"
            self._publish_event(
                rec,
                {
                    "type": "cancelling",
                    "stage": "cancelling",
                    "status": "cancelling",
                },
            )
            if rec.task is not None and not rec.task.done():
                rec.task.cancel()
        elif rec.status == "awaiting_approval":
            rec.cancel_requested = True
            try:
                await _invoke_cleanup_hook(rec.on_cleanup, rec.run_id)
            except Exception as cleanup_exc:  # noqa: BLE001
                logger.warning(
                    "Paused run %s cleanup hook failed: %s", rec.run_id, cleanup_exc
                )
            rec.slot_held = False
            rec.status = "cancelled"
            rec.approval_request = None
            self._publish_event(
                rec,
                {
                    "type": "cancelled",
                    "stage": "cancelled",
                    "status": "cancelled",
                },
                terminal=True,
            )
            rec.done_event.set()
            self._evict_finished()

        return rec.snapshot()

    async def approve_run(
        self,
        run_id: str,
        *,
        approved: bool,
        reason: str = "",
        resume_runner: Callable[..., Awaitable[Any]] | None = None,
        on_cleanup: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        """Resume a paused ``awaiting_approval`` run on the asyncio event loop."""
        rec = self._runs.get(run_id)
        if rec is None:
            raise NotFoundError(f"任务不存在：{run_id}")
        if rec.status != "awaiting_approval":
            raise ConflictError("当前任务不处于等待审批状态")

        selected_resume = resume_runner or rec.resume_runner
        if selected_resume is None:
            default_resume = getattr(self._default_executor, "resume", None)
            if callable(default_resume):

                async def _default_resume(
                    approved_flag: bool,
                    decision_reason: str,
                    emit: Callable[[dict[str, Any]], None],
                ) -> Any:
                    return await default_resume(
                        rec.session_id,
                        rec.question,
                        thread_id=rec.thread_id,
                        approved=approved_flag,
                        reason=decision_reason,
                        on_event=emit,
                    )

                selected_resume = _default_resume
            else:
                raise AppError("当前任务未配置审批恢复处理器")

        self._check_capacity(rec.tenant_id)

        effective_cleanup = on_cleanup if on_cleanup is not None else rec.on_cleanup
        rec.on_cleanup = effective_cleanup
        rec.status = "running"
        rec.slot_held = True
        rec.cancel_requested = False
        rec.error = None
        rec.approval_request = None
        snapshot = rec.snapshot()

        self._publish_event(
            rec,
            {
                "type": "approval_decision",
                "stage": "approval_decision",
                "approved": bool(approved),
                "reason": str(reason or ""),
            },
        )

        async def _resumed_runner(emit: Callable[[dict[str, Any]], None]) -> Any:
            return await _invoke_resume_runner(
                selected_resume,
                approved=bool(approved),
                reason=str(reason or ""),
                emit=emit,
                thread_id=rec.thread_id,
            )

        self._spawn_task(rec, _resumed_runner, on_cleanup=effective_cleanup)
        return snapshot

    async def stream_events(
        self, run_id: str, *, last_event_id: int = 0
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield historical events after ``last_event_id``, then live events until terminal."""
        rec = self._runs.get(run_id)
        if rec is None:
            raise NotFoundError(f"任务不存在：{run_id}")

        since = max(0, int(last_event_id or 0))
        backlog = [deepcopy(evt) for evt in rec.events if int(evt.get("seq", 0)) > since]
        already_terminal = rec.status in STREAM_TERMINAL_STATUSES
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        if not already_terminal:
            rec.subscribers.add(queue)

        last_sent_seq = since
        try:
            for evt in backlog:
                seq = int(evt.get("seq", 0))
                if seq > last_sent_seq:
                    last_sent_seq = seq
                    yield evt
            if already_terminal:
                return

            while True:
                item = await queue.get()
                if item is None:
                    break
                seq = int(item.get("seq", 0))
                if seq <= last_sent_seq:
                    continue
                last_sent_seq = seq
                yield item
                if item.get("terminal"):
                    break
        finally:
            rec.subscribers.discard(queue)

    def get_run(self, run_id: str) -> dict[str, Any]:
        rec = self._runs.get(run_id)
        if rec is None:
            raise NotFoundError(f"任务不存在：{run_id}")
        return rec.snapshot()

    def list_runs(
        self,
        *,
        tenant_id: str | None = None,
        session_id: str | None = None,
        active_only: bool = False,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for rec in self._runs.values():
            if tenant_id is not None and rec.tenant_id != tenant_id:
                continue
            if session_id is not None and rec.session_id != session_id:
                continue
            if active_only and not rec.slot_held:
                continue
            items.append(rec.snapshot())
        return items

    def find_run_by_request(
        self,
        session_id: str,
        request_id: str,
        *,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Find the latest run matching `(session_id, request_id)` for idempotency."""
        for rec in reversed(self._runs.values()):
            if rec.session_id != session_id or rec.request_id != request_id:
                continue
            if tenant_id is not None and rec.tenant_id != tenant_id:
                continue
            return rec.snapshot()
        return None

    def active_runs(self, session_id: str) -> list[dict[str, Any]]:
        """Return snapshots of all currently active runs (`running`/`cancelling`) in a session."""
        return [
            rec.snapshot()
            for rec in self._runs.values()
            if rec.session_id == session_id and rec.status in ACTIVE_STATUSES
        ]

    def ensure_idle(self, session_id: str) -> None:
        """Raise ConflictError if the session currently has an active running/cancelling task."""
        if any(
            rec.session_id == session_id and rec.status in ACTIVE_STATUSES
            for rec in self._runs.values()
        ):
            raise ConflictError("请先停止生成，等待任务结束后再清空或删除会话")

    def forget_session(self, session_id: str) -> None:
        """Remove all retained run records for an idle session."""
        self.ensure_idle(session_id)
        for run_id in [
            rid for rid, rec in self._runs.items() if rec.session_id == session_id
        ]:
            del self._runs[run_id]

    async def wait_for_run(
        self, run_id: str, *, timeout: float | None = None
    ) -> dict[str, Any]:
        """Await completion (or pause/cancellation) of a run and return its snapshot."""
        rec = self._runs.get(run_id)
        if rec is None:
            raise NotFoundError(f"任务不存在：{run_id}")
        if timeout is None:
            await rec.done_event.wait()
        else:
            await asyncio.wait_for(rec.done_event.wait(), timeout=timeout)
        return rec.snapshot()

    async def shutdown(self, *, timeout: float = 5.0) -> None:
        """Cancel all active runs and wait up to ``timeout`` seconds for cleanup."""
        active_tasks: list[asyncio.Task[Any]] = []
        for rec in list(self._runs.values()):
            if rec.status == "running":
                rec.cancel_requested = True
                rec.status = "cancelling"
                if rec.task is not None and not rec.task.done():
                    rec.task.cancel()
            if rec.task is not None and not rec.task.done():
                active_tasks.append(rec.task)

        if active_tasks:
            done, pending = await asyncio.wait(active_tasks, timeout=max(0.1, float(timeout)))
            del done
            if pending:
                logger.warning(
                    "AsyncRunManager shutdown timed out with %d tasks still unwinding",
                    len(pending),
                )


__all__ = [
    "ACTIVE_STATUSES",
    "NON_EVICTABLE_STATUSES",
    "STREAM_TERMINAL_STATUSES",
    "AsyncRunManager",
]
