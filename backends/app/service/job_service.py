"""全异步进程内问答任务管理器：幂等去重、并发限流、取消与游标式 SSE 广播。"""

from __future__ import annotations

import asyncio
import uuid
from collections import deque
from collections.abc import AsyncIterator
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from observability import trace_agent_run

from ..agent.runtime import AgentRuntime
from ..common.exceptions import AppError, ErrorCode, error_message
from ..common.models import AgentEvent, AnswerOptions

ACTIVE_STATUSES = frozenset({"running", "cancelling"})
MAX_CONCURRENT_JOBS = 2
MAX_FINISHED_JOBS = 15
MAX_STREAM_EVENTS = 4096


@dataclass
class _JobRecord:
    """单个问答后台任务的运行时状态与有界 SSE 事件缓冲。"""

    id: str
    session: str
    question: str
    options: dict[str, Any]
    request_id: str | None = None
    map_context: dict[str, Any] | None = None
    status: str = "running"
    stream_events: deque[tuple[int, AgentEvent]] = field(
        default_factory=lambda: deque(maxlen=MAX_STREAM_EVENTS)
    )
    next_event_id: int = 0
    answer_snapshot: str = ""
    terminal_event: AgentEvent | None = None
    notify: asyncio.Event = field(default_factory=asyncio.Event)
    result: dict[str, Any] | None = None
    error: str | None = None
    task: asyncio.Task[None] | None = None
    cancel_requested: bool = False
    committing: bool = False
    done: bool = False

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session": self.session,
            "question": self.question,
            "request_id": self.request_id,
            "status": self.status,
            "result": deepcopy(self.result),
            "error": self.error,
        }


class JobService:
    """全异步单进程任务编排器，托管问答任务执行并向多个 SSE 订阅者实时广播。"""

    def __init__(self, runtime: AgentRuntime, *, max_finished_jobs: int = MAX_FINISHED_JOBS) -> None:
        self.runtime = runtime
        self.max_finished_jobs = max_finished_jobs
        self._jobs: dict[str, _JobRecord] = {}

    def _get(self, jid: str) -> _JobRecord:
        job = self._jobs.get(jid)
        if job is None:
            raise AppError(ErrorCode.NOT_FOUND, "任务不存在，服务可能已重启，请重新加载会话")
        return job

    def _publish(self, job: _JobRecord, event: AgentEvent) -> AgentEvent:
        if event.type == "stage" and event.stage == "answer_reset":
            job.answer_snapshot = ""
        elif event.type == "token" and event.data.get("channel", "answer") == "answer":
            job.answer_snapshot += str(event.data.get("delta") or "")

        job.next_event_id += 1
        stamped = event.model_copy(update={"event_id": job.next_event_id})
        job.stream_events.append((job.next_event_id, stamped))
        current = job.notify
        job.notify = asyncio.Event()
        current.set()
        return stamped

    def _finish(
        self,
        job: _JobRecord,
        *,
        status: str,
        terminal_event: AgentEvent,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        if job.done:
            return
        job.status = status
        job.result = result if result is not None else job.result
        job.error = error if error is not None else job.error
        job.done = True
        job.task = None
        job.terminal_event = self._publish(job, terminal_event)

    def ensure_idle(self, sid: str) -> None:
        """确认指定会话当前无运行中任务，否则抛出 409。"""
        if any(j.session == sid and j.status in ACTIVE_STATUSES for j in self._jobs.values()):
            raise AppError(ErrorCode.CONFLICT, "请先停止生成，等待任务结束后再继续操作")

    def start(
        self,
        sid: str,
        question: str,
        request_id: str | None = None,
        *,
        options: AnswerOptions | dict[str, Any] | None = None,
        map_context: dict[str, Any] | None = None,
    ) -> str:
        """校验幂等性与并发配额后，创建异步后台问答任务并返回 job_id。"""
        cleaned = (question or "").strip()
        if not 1 <= len(cleaned) <= 2000:
            raise AppError(ErrorCode.INVALID_PARAM, "问题须为 1 到 2000 个字符")
        opts = options.model_dump() if isinstance(options, AnswerOptions) else dict(options or {})

        # 按 (session, request_id) 做幂等去重
        if request_id:
            for existing in self._jobs.values():
                if (existing.session, existing.request_id) == (sid, request_id):
                    if (existing.question, existing.options) != (cleaned, opts):
                        raise AppError(ErrorCode.CONFLICT, "重复请求的问题或回答设置不一致")
                    return existing.id

        self.ensure_idle(sid)
        if sum(1 for j in self._jobs.values() if j.status in ACTIVE_STATUSES) >= MAX_CONCURRENT_JOBS:
            raise AppError(ErrorCode.CONFLICT, f"最多同时运行 {MAX_CONCURRENT_JOBS} 个任务")

        jid = uuid.uuid4().hex
        job = _JobRecord(
            id=jid,
            session=sid,
            question=cleaned,
            options=opts,
            request_id=request_id,
            map_context=dict(map_context) if map_context else None,
        )
        self._jobs[jid] = job
        self._publish(job, AgentEvent.stage_event("accepted", job_id=jid))

        # 淘汰超出保留上限的已完成任务
        finished = [k for k, v in self._jobs.items() if v.status not in ACTIVE_STATUSES]
        evict = finished if self.max_finished_jobs <= 0 else finished[: -self.max_finished_jobs]
        for key in evict:
            del self._jobs[key]

        job.task = asyncio.create_task(self._execute(job), name=f"chat-job-{jid[:8]}")
        return jid

    async def _execute(self, job: _JobRecord) -> None:
        try:
            if job.cancel_requested:
                raise asyncio.CancelledError
            with trace_agent_run(
                question=job.question,
                session_id=job.session,
                request_id=job.request_id or job.id,
                options=job.options,
                settings=self.runtime.settings,
            ) as observer:
                result = await self.runtime.answer(
                    job.session,
                    job.question,
                    options=job.options,
                    map_context=job.map_context,
                    on_event=observer.wrap_event_sink(lambda ev: None if job.done else self._publish(job, ev)),
                    request_id=job.request_id or job.id,
                    persist=False,
                )
                observer.finish(result)
            if job.cancel_requested:
                raise asyncio.CancelledError
            payload = result or {}
            job.committing = True
            await asyncio.shield(
                asyncio.to_thread(self.runtime.session_repo.append, job.session, job.question, payload)
            )
        except asyncio.CancelledError:
            if job.cancel_requested:
                self._finish(job, status="cancelled", terminal_event=AgentEvent.stage_event("cancelled"))
            else:
                msg = "回答因服务连接异常而中断，请重试。"
                self._publish(job, AgentEvent.stage_event("service_failed", error=msg))
                self._finish(job, status="failed", error=msg, terminal_event=AgentEvent.error_event(msg))
        except Exception as exc:  # noqa: BLE001
            msg = error_message(exc)
            code = exc.code if isinstance(exc, AppError) else None
            self._finish(job, status="failed", error=msg, terminal_event=AgentEvent.error_event(msg, code=code))
        else:
            self._finish(job, status="complete", result=payload, terminal_event=AgentEvent.complete_event(job.id, payload))
        finally:
            if not job.done:
                self._finish(job, status="cancelled", terminal_event=AgentEvent.stage_event("cancelled"))

    def snapshot(self, jid: str) -> dict[str, Any]:
        return self._get(jid).snapshot()

    def active_jobs(self, sid: str) -> list[dict[str, Any]]:
        return [j.snapshot() for j in self._jobs.values() if j.session == sid and j.status in ACTIVE_STATUSES]

    def find_by_request(self, sid: str, request_id: str) -> dict[str, Any] | None:
        for job in reversed(list(self._jobs.values())):
            if job.session == sid and job.request_id == request_id:
                return job.snapshot()
        return None

    def _cancel_job(self, job: _JobRecord) -> asyncio.Task[None] | None:
        if job.done or job.committing:
            return None
        job.cancel_requested = True
        job.status = "cancelling"
        if job.task is not None and not job.task.done():
            job.task.cancel()
            return job.task
        self._finish(job, status="cancelled", terminal_event=AgentEvent.stage_event("cancelled"))
        return None

    def cancel(self, jid: str) -> None:
        job = self._get(jid)
        if job.status == "running":
            self._cancel_job(job)

    async def stream(self, jid: str, *, after_id: int = 0) -> AsyncIterator[AgentEvent]:
        """游标式订阅任务实时事件流（支持 Last-Event-ID 断点续传）；落后超出缓冲窗口时快照重同步。"""
        job = self._get(jid)
        cursor = max(0, int(after_id))
        terminal_id = job.terminal_event.event_id if job.terminal_event else None
        sent_terminal = bool(terminal_id is not None and cursor >= terminal_id)

        while True:
            buffered = list(job.stream_events)
            if buffered:
                oldest_id, newest_id = buffered[0][0], buffered[-1][0]
                if cursor < oldest_id - 1:
                    snap_text, snap_done, snap_terminal = job.answer_snapshot, job.done, job.terminal_event
                    yield AgentEvent.stage_event("answer_reset").model_copy(update={"event_id": newest_id})
                    cursor = newest_id
                    if snap_done and snap_terminal is not None:
                        yield snap_terminal
                        break
                    if snap_text:
                        yield AgentEvent.token_event(snap_text, channel="answer").model_copy(update={"event_id": newest_id})
                else:
                    for eid, ev in buffered:
                        if eid <= cursor:
                            continue
                        cursor = eid
                        if ev is job.terminal_event:
                            sent_terminal = True
                        yield ev

            if job.next_event_id > cursor:
                continue
            if job.done:
                if not sent_terminal and job.terminal_event is not None:
                    yield job.terminal_event
                break

            waiter = job.notify
            if job.next_event_id == cursor and not job.done:
                await waiter.wait()

    def forget_session(self, sid: str) -> None:
        self.ensure_idle(sid)
        for jid in [k for k, v in self._jobs.items() if v.session == sid]:
            del self._jobs[jid]

    async def shutdown(self) -> None:
        """取消全部运行中任务并等待退出。"""
        tasks = [
            task
            for job in self._jobs.values()
            if job.status in ACTIVE_STATUSES and (task := self._cancel_job(job)) is not None
        ]
        if tasks:
            with suppress(TimeoutError):
                await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5.0)
