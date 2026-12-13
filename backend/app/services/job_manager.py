"""Coordinate chat jobs within a single process."""

import asyncio
import threading

from ..core.exceptions import AppError, ConflictError, NotFoundError
from .chat_job import ChatJob

MAX_CONCURRENT_JOBS = 2
MAX_FINISHED_JOBS = 15


class ChatWorker:
    """Serialize admission with session changes, run each accepted answer on a thread."""

    def __init__(self, answers):
        self.answers = answers
        self.jobs: dict[str, ChatJob] = {}
        self.lock = threading.RLock()

    def start(self, sid, question, request_id=None, *, options=None) -> str:
        question = (question or "").strip()
        if not 1 <= len(question) <= 2000:
            raise AppError("问题须为1到2000个字符")
        with self.lock:
            existing = self._find_request(sid, request_id) if request_id else None
            if existing:
                if (existing.question, existing.options) != (question, options):
                    raise ConflictError("重复请求的问题或回答设置不一致")
                return existing.id

            self.ensure_idle(sid)
            if sum(job.active for job in self.jobs.values()) >= MAX_CONCURRENT_JOBS:
                raise ConflictError("最多同时运行两个任务")

            job = ChatJob(sid, question, request_id, options)
            # _answer takes this lock before doing any work. Publish the job only
            # after a successful start, so a failed thread never occupies a slot.
            threading.Thread(target=self._execute, args=(job,), daemon=True).start()
            self.jobs[job.id] = job
            self._prune_finished()
            return job.id

    def _prune_finished(self) -> None:
        finished = [job.id for job in self.jobs.values() if not job.active]
        for jid in finished[:-MAX_FINISHED_JOBS]:
            del self.jobs[jid]

    async def _answer(self, job: ChatJob) -> None:
        def event(value):
            with self.lock:
                job.events.append(value)

        with self.lock:
            job.attach()
        result = await self.answers.answer(
            job.session, job.question, options=job.options, on_event=event
        )
        with self.lock:
            job.complete(result)

    def _execute(self, job: ChatJob) -> None:
        try:
            asyncio.run(self._answer(job))
        except (asyncio.CancelledError, Exception) as exc:  # noqa: BLE001
            with self.lock:
                job.fail(exc)

    def _get(self, jid: str) -> ChatJob:
        if jid not in self.jobs:
            raise NotFoundError("任务不存在，服务可能已重启，请重新加载会话")
        return self.jobs[jid]

    def snapshot(self, jid):
        with self.lock:
            return self._get(jid).snapshot()

    def active_jobs(self, sid):
        with self.lock:
            return [
                job.snapshot()
                for job in self.jobs.values()
                if job.session == sid and job.active
            ]

    def _find_request(self, sid, request_id) -> ChatJob | None:
        return next(
            (
                job
                for job in reversed(self.jobs.values())
                if job.session == sid and job.request_id == request_id
            ),
            None,
        )

    def find_job_by_request(self, sid, request_id):
        with self.lock:
            job = self._find_request(sid, request_id)
            return job.snapshot() if job else None

    def cancel(self, jid):
        with self.lock:
            self._get(jid).cancel()

    def ensure_idle(self, sid):
        with self.lock:
            if any(job.session == sid and job.active for job in self.jobs.values()):
                raise ConflictError("请先停止生成，等待任务结束后再清空或删除会话")

    def cancel_active(self):
        with self.lock:
            for job in self.jobs.values():
                job.cancel()

    def forget_session(self, sid):
        with self.lock:
            self.ensure_idle(sid)
            for jid in [j.id for j in self.jobs.values() if j.session == sid]:
                del self.jobs[jid]
