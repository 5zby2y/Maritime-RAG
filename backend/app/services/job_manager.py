"""In-memory single-process job manager with SSE event fan-out and HITL approval resume."""

from __future__ import annotations

import asyncio
import inspect
import threading
import uuid
from collections.abc import AsyncIterator
from copy import deepcopy
from typing import Any

from ..core.exceptions import AppError, ConflictError, NotFoundError, error_message

ACTIVE_STATUSES = ("running", "cancelling")
NON_EVICTABLE_STATUSES = frozenset({"running", "cancelling", "awaiting_approval"})
STREAM_TERMINAL_STATUSES = frozenset(
    {"complete", "done", "failed", "cancelled", "awaiting_approval"}
)
PUBLIC_JOB_FIELDS = (
    "session",
    "question",
    "request_id",
    "status",
    "events",
    "result",
    "error",
    "approval_request",
    "thread_id",
)


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


class ChatWorker:
    """进程内异步任务管理器：负责幂等去重、并发限流、SSE 实时事件流、HITL 审批恢复与取消。"""

    def __init__(self, answers):
        self.answers = answers
        self.jobs: dict[str, dict[str, Any]] = {}
        self.lock = threading.RLock()

    def _publish_event(
        self,
        job: dict[str, Any],
        payload: dict[str, Any],
        *,
        terminal: bool = False,
    ) -> dict[str, Any]:
        with self.lock:
            job["_event_seq"] += 1
            seq = job["_event_seq"]
            raw = dict(payload) if isinstance(payload, dict) else {"data": payload}
            event_type = str(raw.get("type") or raw.get("stage") or "message")
            stage = str(raw.get("stage") or event_type)
            entry: dict[str, Any] = {
                **raw,
                "seq": seq,
                "type": event_type,
                "stage": stage,
            }
            if terminal:
                entry["terminal"] = True
            job["events"].append(entry)
            subscribers = list(job["_subscribers"])

        for sub_loop, sub_queue in subscribers:
            try:
                sub_loop.call_soon_threadsafe(sub_queue.put_nowait, deepcopy(entry))
                if terminal:
                    sub_loop.call_soon_threadsafe(sub_queue.put_nowait, None)
            except RuntimeError:
                # Subscriber event loop already closed; cleanup happens in stream_events finally.
                pass
        return entry

    def _finalize_job_outcome(
        self,
        job: dict[str, Any],
        *,
        result: dict[str, Any] | None = None,
        cancelled: bool = False,
        error: str | None = None,
    ) -> None:
        if cancelled:
            if result is not None:
                with self.lock:
                    job.update(status="complete", result=result, approval_request=None)
                self._publish_event(
                    job,
                    {
                        "type": "done",
                        "stage": "done",
                        "status": "complete",
                        "result": result,
                    },
                    terminal=True,
                )
            elif job["cancel_requested"]:
                with self.lock:
                    job.update(status="cancelled", approval_request=None)
                self._publish_event(
                    job,
                    {
                        "type": "cancelled",
                        "stage": "cancelled",
                        "status": "cancelled",
                    },
                    terminal=True,
                )
            else:
                message = "回答因服务连接异常而中断，请重试。"
                self._publish_event(
                    job,
                    {"type": "service_failed", "stage": "service_failed", "error": message},
                )
                with self.lock:
                    job.update(status="failed", error=message, approval_request=None)
                self._publish_event(
                    job,
                    {
                        "type": "failed",
                        "stage": "failed",
                        "status": "failed",
                        "error": message,
                    },
                    terminal=True,
                )
            return

        if error is not None:
            if result is not None:
                with self.lock:
                    job.update(
                        status="complete",
                        error=error,
                        result=result,
                        approval_request=None,
                    )
                self._publish_event(
                    job,
                    {
                        "type": "done",
                        "stage": "done",
                        "status": "complete",
                        "result": result,
                    },
                    terminal=True,
                )
            else:
                with self.lock:
                    job.update(
                        status="failed",
                        error=error,
                        result=None,
                        approval_request=None,
                    )
                self._publish_event(
                    job,
                    {
                        "type": "failed",
                        "stage": "failed",
                        "status": "failed",
                        "error": error,
                    },
                    terminal=True,
                )
            return

        if isinstance(result, dict) and result.get("status") == "awaiting_approval":
            approval_request = result.get("approval_request")
            thread_id = str(result.get("thread_id") or job["session"])
            with self.lock:
                job.update(
                    status="awaiting_approval",
                    result=result,
                    approval_request=approval_request,
                    thread_id=thread_id,
                )
            self._publish_event(
                job,
                {
                    "type": "awaiting_approval",
                    "stage": "awaiting_approval",
                    "status": "awaiting_approval",
                    "approval_request": approval_request,
                    "thread_id": thread_id,
                },
                terminal=True,
            )
            return

        with self.lock:
            job.update(result=result, status="complete", approval_request=None)
        self._publish_event(
            job,
            {
                "type": "done",
                "stage": "done",
                "status": "complete",
                "result": result,
            },
            terminal=True,
        )

    def start(self, sid, question, request_id=None, *, options=None):
        """校验并发与幂等性后创建后台线程执行问答，立即返回 job_id 供前端轮询或 SSE 订阅。"""
        question = (question or "").strip()
        if not question or len(question) > 2000:
            raise AppError("问题须为1到2000个字符")
        with self.lock:
            if request_id:
                for jid, job in self.jobs.items():
                    if job["session"] == sid and job["request_id"] == request_id:
                        if job["question"] != question or job["options"] != options:
                            raise ConflictError("重复请求的问题或回答设置不一致")
                        return jid
            self.ensure_idle(sid)
            if sum(j["status"] in ACTIVE_STATUSES for j in self.jobs.values()) >= 2:
                raise ConflictError("最多同时运行两个任务")
            jid = uuid.uuid4().hex
            job: dict[str, Any] = {
                "id": jid,
                "session": sid,
                "question": question,
                "options": options,
                "request_id": request_id,
                "status": "running",
                "events": [],
                "result": None,
                "error": None,
                "approval_request": None,
                "thread_id": None,
                "loop": None,
                "task": None,
                "cancel_requested": False,
                "_event_seq": 0,
                "_subscribers": set(),
            }
            self.jobs[jid] = job
            finished = [
                k
                for k, j in self.jobs.items()
                if j["status"] not in NON_EVICTABLE_STATUSES
            ]
            for key in finished[:-50]:
                del self.jobs[key]
        threading.Thread(target=self.execute, args=(job, question), daemon=True).start()
        return jid

    def execute(self, job, question):
        def event(value):
            if (
                isinstance(value, dict)
                and value.get("type") == "awaiting_approval"
                and not value.get("terminal")
            ):
                # Finalize publishes the authoritative terminal awaiting_approval event.
                return
            self._publish_event(job, value)

        async def work():
            result = None
            try:
                with self.lock:
                    job["loop"], job["task"] = (
                        asyncio.get_running_loop(),
                        asyncio.current_task(),
                    )
                    if job["cancel_requested"]:
                        raise asyncio.CancelledError()
                call_kwargs: dict[str, Any] = {
                    "options": job["options"],
                    "on_event": event,
                }
                if _supports_kwarg(self.answers.answer, "job_id"):
                    call_kwargs["job_id"] = job.get("id")
                result = await self.answers.answer(
                    job["session"],
                    question,
                    **call_kwargs,
                )
            except asyncio.CancelledError:
                self._finalize_job_outcome(job, result=result, cancelled=True)
            except Exception as exc:  # noqa: BLE001
                self._finalize_job_outcome(
                    job, result=result, error=error_message(exc)
                )
            else:
                self._finalize_job_outcome(job, result=result)
            finally:
                with self.lock:
                    job["loop"] = job["task"] = None

        try:
            asyncio.run(work())
        except Exception as exc:  # noqa: BLE001
            with self.lock:
                job["loop"] = job["task"] = None
            self._finalize_job_outcome(job, error=error_message(exc))

    def _execute_resume(
        self,
        job: dict[str, Any],
        *,
        thread_id: str,
        approved: bool,
        reason: str,
    ) -> None:
        def event(value):
            if (
                isinstance(value, dict)
                and value.get("type") == "awaiting_approval"
                and not value.get("terminal")
            ):
                return
            self._publish_event(job, value)

        async def work():
            result = None
            try:
                with self.lock:
                    job["loop"], job["task"] = (
                        asyncio.get_running_loop(),
                        asyncio.current_task(),
                    )
                    if job["cancel_requested"]:
                        raise asyncio.CancelledError()
                call_kwargs: dict[str, Any] = {
                    "thread_id": thread_id,
                    "approved": approved,
                    "reason": reason,
                    "options": job["options"],
                    "on_event": event,
                }
                if _supports_kwarg(self.answers.resume, "job_id"):
                    call_kwargs["job_id"] = job.get("id")
                result = await self.answers.resume(
                    job["session"],
                    job["question"],
                    **call_kwargs,
                )
            except asyncio.CancelledError:
                self._finalize_job_outcome(job, result=result, cancelled=True)
            except Exception as exc:  # noqa: BLE001
                self._finalize_job_outcome(
                    job, result=result, error=error_message(exc)
                )
            else:
                self._finalize_job_outcome(job, result=result)
            finally:
                with self.lock:
                    job["loop"] = job["task"] = None

        try:
            asyncio.run(work())
        except Exception as exc:  # noqa: BLE001
            with self.lock:
                job["loop"] = job["task"] = None
            self._finalize_job_outcome(job, error=error_message(exc))

    def approve_job(
        self, job_id: str, *, approved: bool, reason: str = ""
    ) -> dict[str, Any]:
        """Resume a paused `awaiting_approval` job in the background and return its snapshot."""
        resume_fn = getattr(self.answers, "resume", None)
        if not callable(resume_fn):
            raise AppError("当前运行时不支持审批恢复")

        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise NotFoundError("任务不存在")
            if job["status"] != "awaiting_approval":
                raise ConflictError("当前任务不处于等待审批状态")
            if sum(j["status"] in ACTIVE_STATUSES for j in self.jobs.values()) >= 2:
                raise ConflictError("最多同时运行两个任务")
            thread_id = str(job.get("thread_id") or job["session"])
            job["status"] = "running"
            job["cancel_requested"] = False
            job["error"] = None
            job["approval_request"] = None
            snapshot = self._snapshot(job_id, job)

        self._publish_event(
            job,
            {
                "type": "approval_decision",
                "stage": "approval_decision",
                "approved": bool(approved),
                "reason": str(reason or ""),
            },
        )
        threading.Thread(
            target=self._execute_resume,
            args=(job,),
            kwargs={
                "thread_id": thread_id,
                "approved": bool(approved),
                "reason": str(reason or ""),
            },
            daemon=True,
        ).start()
        return snapshot

    async def stream_events(
        self, job_id: str, *, last_event_id: int = 0
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield historical events after `last_event_id`, then live events until terminal state."""
        since = max(0, int(last_event_id or 0))
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        subscriber = (loop, queue)

        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise NotFoundError("任务不存在，服务可能已重启，请重新加载会话")
            backlog = [
                deepcopy(evt)
                for evt in job["events"]
                if int(evt.get("seq", 0)) > since
            ]
            already_terminal = job["status"] in STREAM_TERMINAL_STATUSES
            if not already_terminal:
                job["_subscribers"].add(subscriber)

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
            with self.lock:
                job_ref = self.jobs.get(job_id)
                if job_ref is not None:
                    job_ref["_subscribers"].discard(subscriber)

    def _snapshot(self, jid, job):
        return {"id": jid, **deepcopy({k: job[k] for k in PUBLIC_JOB_FIELDS})}

    def snapshot(self, jid):
        with self.lock:
            if jid not in self.jobs:
                raise NotFoundError("任务不存在，服务可能已重启，请重新加载会话")
            return self._snapshot(jid, self.jobs[jid])

    def active_jobs(self, sid):
        with self.lock:
            return [
                self._snapshot(jid, job)
                for jid, job in self.jobs.items()
                if job["session"] == sid and job["status"] in ACTIVE_STATUSES
            ]

    def find_job_by_request(self, sid, request_id):
        with self.lock:
            for jid, job in reversed(self.jobs.items()):
                if job["session"] == sid and job["request_id"] == request_id:
                    return self._snapshot(jid, job)
        return None

    def cancel(self, jid):
        cancelled_paused = None
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                raise NotFoundError("任务不存在")
            if job["status"] == "running":
                job["cancel_requested"] = True
                job["status"] = "cancelling"
                if job["loop"] and job["task"]:
                    job["loop"].call_soon_threadsafe(job["task"].cancel)
            elif job["status"] == "awaiting_approval":
                job["cancel_requested"] = True
                job["status"] = "cancelled"
                job["approval_request"] = None
                cancelled_paused = job
        if cancelled_paused is not None:
            self._publish_event(
                cancelled_paused,
                {
                    "type": "cancelled",
                    "stage": "cancelled",
                    "status": "cancelled",
                },
                terminal=True,
            )

    def ensure_idle(self, sid):
        with self.lock:
            if any(
                j["session"] == sid and j["status"] in ACTIVE_STATUSES
                for j in self.jobs.values()
            ):
                raise ConflictError("请先停止生成，等待任务结束后再清空或删除会话")

    def cancel_active(self):
        with self.lock:
            ids = [
                jid
                for jid, job in self.jobs.items()
                if job["status"] in ACTIVE_STATUSES
            ]
            for jid in ids:
                self.cancel(jid)

    def forget_session(self, sid):
        with self.lock:
            self.ensure_idle(sid)
            for jid in [jid for jid, job in self.jobs.items() if job["session"] == sid]:
                del self.jobs[jid]
