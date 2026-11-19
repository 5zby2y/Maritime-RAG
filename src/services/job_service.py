"""In-memory job registration, progress, cancellation and worker lifecycle."""

import asyncio
from copy import deepcopy
import threading
import uuid
from src.core.errors import JobNotFound, error_message
from src.services.validation import identifier

ACTIVE_STATUSES = ("running", "cancelling")
PUBLIC_JOB_FIELDS = ("session", "question", "request_id", "status", "events", "result", "error")


class JobService:
    def __init__(self, answers):
        self.answers = answers
        self.jobs = {}
        self.lock = threading.RLock()

    def start(self, sid, question, request_id=None, *, options=None):
        identifier(sid)
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise ValueError("问题须为1到2000个字符")
        question = question.strip()
        if request_id is not None:
            identifier(request_id)
        with self.lock:
            # Job registration and deletion share the same lock.
            if request_id:
                for jid, job in self.jobs.items():
                    if job["session"] == sid and job["request_id"] == request_id:
                        if job["question"] != question or job["options"] != options:
                            raise ValueError("重复请求的问题或回答设置不一致")
                        return jid
            self.ensure_idle(sid)
            if sum(j["status"] in ACTIVE_STATUSES for j in self.jobs.values()) >= 2:
                raise ValueError("最多同时运行两个任务")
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
            finished = [k for k, j in self.jobs.items() if j["status"] not in ACTIVE_STATUSES]
            for key in finished[:-50]:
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
                    job["loop"], job["task"] = asyncio.get_running_loop(), asyncio.current_task()
                    if job["cancel_requested"]:
                        raise asyncio.CancelledError()
                result = await self.answers.answer(
                    job["session"], question, options=job["options"], on_event=event,
                )
            except asyncio.CancelledError:
                with self.lock:
                    if result is not None:
                        job.update(status="complete", result=result)
                    elif job["cancel_requested"]:
                        job.update(status="cancelled")
                    else:
                        message = "回答因服务连接异常而中断，请重试。"
                        job["events"].append({"stage": "service_failed", "error": message})
                        job.update(status="failed", error=message)
            except Exception as exc:
                with self.lock:
                    # Tool shutdown must not invalidate an answer already saved.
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
            # Publish cancellation before asyncio.run waits for outstanding
            # synchronous HTTP requests in its executor to finish.

        try:
            asyncio.run(work())
        except Exception as exc:
            with self.lock:
                job.update(status="failed", error=error_message(exc), loop=None, task=None)

    def _snapshot(self, jid, job):
        return {"id": jid, **deepcopy({k: job[k] for k in PUBLIC_JOB_FIELDS})}

    def snapshot(self, jid):
        identifier(jid)
        with self.lock:
            if jid not in self.jobs:
                raise JobNotFound("任务不存在，服务可能已重启，请重新加载会话")
            return self._snapshot(jid, self.jobs[jid])

    def active_jobs(self, sid):
        identifier(sid)
        with self.lock:
            return [
                self._snapshot(jid, job)
                for jid, job in self.jobs.items()
                if job["session"] == sid and job["status"] in ACTIVE_STATUSES
            ]

    def find_job_by_request(self, sid, request_id):
        identifier(sid)
        identifier(request_id)
        with self.lock:
            for jid, job in reversed(self.jobs.items()):
                if job["session"] == sid and job["request_id"] == request_id:
                    return self._snapshot(jid, job)
        return None

    def cancel(self, jid):
        identifier(jid)
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                raise JobNotFound("任务不存在")
            if job["status"] == "running":
                job["cancel_requested"] = True
                job["status"] = "cancelling"
                if job["loop"] and job["task"]:
                    job["loop"].call_soon_threadsafe(job["task"].cancel)

    def ensure_idle(self, sid):
        with self.lock:
            if any(
                j["session"] == sid and j["status"] in ACTIVE_STATUSES for j in self.jobs.values()
            ):
                raise ValueError("请先停止生成，等待任务结束后再清空或删除会话")

    def cancel_active(self):
        with self.lock:
            ids = [jid for jid, job in self.jobs.items() if job["status"] in ACTIVE_STATUSES]
            for jid in ids:
                self.cancel(jid)

    def forget_session(self, sid):
        with self.lock:
            self.ensure_idle(sid)
            for jid in [jid for jid, job in self.jobs.items() if job["session"] == sid]:
                del self.jobs[jid]
