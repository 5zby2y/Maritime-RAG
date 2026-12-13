"""In-memory single-process job manager for async chat requests."""

import asyncio
import threading
import uuid
from copy import deepcopy

from ..core.exceptions import AppError, ConflictError, NotFoundError, error_message

ACTIVE_STATUSES = ("running", "cancelling")
MAX_CONCURRENT_JOBS = 2
MAX_FINISHED_JOBS = 15
PUBLIC_JOB_FIELDS = (
    "session",
    "question",
    "request_id",
    "status",
    "events",
    "result",
    "error",
)


class ChatWorker:
    """进程内异步任务管理器：负责 request_id 幂等去重、最多 2 并发限流、事件采集与任务取消。"""

    def __init__(self, answers):
        self.answers = answers
        self.jobs = {}
        self.lock = threading.RLock()

    def start(self, sid, question, request_id=None, *, options=None):
        """校验并发与幂等性后创建后台线程执行问答，立即返回 job_id 供前端轮询。"""
        question = (question or "").strip()
        if not 1 <= len(question) <= 2000:
            raise AppError("问题须为1到2000个字符")
        with self.lock:
            for jid, job in self.jobs.items() if request_id else ():
                if (job["session"], job["request_id"]) != (sid, request_id):
                    continue
                if (job["question"], job["options"]) != (question, options):
                    raise ConflictError("重复请求的问题或回答设置不一致")
                return jid
            self.ensure_idle(sid)
            if (
                sum(j["status"] in ACTIVE_STATUSES for j in self.jobs.values())
                >= MAX_CONCURRENT_JOBS
            ):
                raise ConflictError("最多同时运行两个任务")
            jid = uuid.uuid4().hex
            job = {
                "session": sid,
                "question": question,
                "options": options,
                "request_id": request_id,
                "status": "running",
                "events": [],
                "result": None,
                "error": None,
                "loop": None,
                "task": None,
                "cancel_requested": False,
            }
            self.jobs[jid] = job
            finished = [
                k for k, j in self.jobs.items() if j["status"] not in ACTIVE_STATUSES
            ]
            for key in finished[:-MAX_FINISHED_JOBS]:
                del self.jobs[key]
        threading.Thread(target=self.execute, args=(job, question), daemon=True).start()
        return jid

    def execute(self, job, question):
        def event(value):
            with self.lock:
                job["events"].append(value)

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
                result = await self.answers.answer(
                    job["session"],
                    question,
                    options=job["options"],
                    on_event=event,
                )
            except asyncio.CancelledError:
                with self.lock:
                    if result is not None:
                        job.update(status="complete", result=result)
                    elif job["cancel_requested"]:
                        job.update(status="cancelled")
                    else:
                        message = "回答因服务连接异常而中断，请重试。"
                        job["events"].append(
                            {"stage": "service_failed", "error": message}
                        )
                        job.update(status="failed", error=message)
            except Exception as exc:
                with self.lock:
                    job.update(
                        status="failed" if result is None else "complete",
                        error=error_message(exc),
                        result=result,
                    )
            else:
                with self.lock:
                    job.update(result=result, status="complete")
            finally:
                with self.lock:
                    job["loop"] = job["task"] = None

        try:
            asyncio.run(work())
        except Exception as exc:
            with self.lock:
                if job["status"] in ACTIVE_STATUSES:
                    job.update(
                        status="failed", error=error_message(exc), loop=None, task=None
                    )
                else:
                    job["loop"] = job["task"] = None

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
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                raise NotFoundError("任务不存在")
            if job["status"] == "running":
                job["cancel_requested"] = True
                job["status"] = "cancelling"
                if job["loop"] and job["task"]:
                    job["loop"].call_soon_threadsafe(job["task"].cancel)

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
