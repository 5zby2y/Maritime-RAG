"""聊天会话与问答任务编排服务（含会话级异步并发锁保护）。"""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import AsyncIterator
from typing import Any

from ..agent.runtime import AgentRuntime
from ..common.exceptions import AppError, ErrorCode
from ..common.models import CHAT_MODELS, AgentEvent, AnswerOptions
from ..repository.session_repo import SessionRepository
from .job_service import JobService

_ALLOWED_MODELS = frozenset(item[0] for item in CHAT_MODELS)


def _normalize_skills(raw_skills: list[Any]) -> list[str]:
    if any(not isinstance(item, str) for item in raw_skills):
        raise ValueError("skills 元素必须为字符串")
    return list(dict.fromkeys(name for item in raw_skills if (name := item.strip())))[:3]


def validate_answer_options(
    value: AnswerOptions | dict[str, Any] | None = None,
) -> AnswerOptions:
    """校验并规范化前端传入的问答选项（模型白名单、技能去重与数量上限）。"""
    raw = value.model_dump() if isinstance(value, AnswerOptions) else dict(value or {})
    if isinstance(raw.get("skills"), list):
        raw["skills"] = _normalize_skills(raw["skills"])
    opts = AnswerOptions.model_validate(raw)
    if opts.model not in _ALLOWED_MODELS:
        raise AppError(ErrorCode.INVALID_PARAM, "请选择列表中的模型")
    return opts


class ChatService:
    """全异步聊天与任务服务：按会话分片加锁避免写操作竞态，编排问答任务与 SSE 推送。"""

    def __init__(
        self,
        *,
        session_repo: SessionRepository,
        agent_runtime: AgentRuntime,
    ) -> None:
        self.session_repo = session_repo
        self.agent_runtime = agent_runtime
        self.jobs = JobService(agent_runtime)
        self._session_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )

    def _session_lock(self, sid: str) -> asyncio.Lock:
        lock = self._session_locks.get(sid)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[sid] = lock
        return lock

    def prepare(self) -> bool:
        """启动预热：校验大模型与运行时配置是否就绪。"""
        return self.agent_runtime.prepare()

    async def get_options(self) -> dict[str, Any]:
        """返回前端模型下拉清单与已发现领域技能清单。"""
        skills = await asyncio.to_thread(self.agent_runtime.available_skills)
        return {
            "models": [{"id": mid, "label": label} for mid, label in CHAT_MODELS],
            "skills": skills,
        }

    async def list_sessions(self) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.session_repo.list)

    async def create_session(self) -> str:
        return await asyncio.to_thread(self.session_repo.create)

    async def get_turns(self, sid: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.session_repo.turns, sid)

    async def clear_session(self, sid: str) -> None:
        await self._mutate_session(sid, delete=False)

    async def delete_session(self, sid: str) -> None:
        await self._mutate_session(sid, delete=True)

    async def _mutate_session(self, sid: str, *, delete: bool) -> None:
        lock = self._session_lock(sid)
        async with lock:
            self.jobs.ensure_idle(sid)
            action = self.session_repo.delete if delete else self.session_repo.clear
            await asyncio.to_thread(action, sid)
            self.jobs.forget_session(sid)

    async def ask(
        self,
        sid: str,
        question: str,
        request_id: str | None = None,
        *,
        options: dict[str, Any] | None = None,
    ) -> str:
        opts = validate_answer_options(options)
        async with self._session_lock(sid):
            if not await asyncio.to_thread(self.session_repo.exists, sid):
                raise AppError(ErrorCode.NOT_FOUND, "会话不存在")
            return self.jobs.start(sid, question, request_id, options=opts)

    async def list_jobs(
        self, sid: str, request_id: str | None = None
    ) -> list[dict[str, Any]]:
        if request_id:
            job = self.jobs.find_by_request(sid, request_id)
            return [job] if job else []
        if not await asyncio.to_thread(self.session_repo.exists, sid):
            raise AppError(ErrorCode.NOT_FOUND, "会话不存在")
        return self.jobs.active_jobs(sid)

    async def get_job(self, jid: str) -> dict[str, Any]:
        return self.jobs.snapshot(jid)

    async def cancel_job(self, jid: str) -> None:
        self.jobs.cancel(jid)

    def stream_job(self, jid: str) -> AsyncIterator[AgentEvent]:
        return self.jobs.stream(jid)

    async def shutdown(self) -> None:
        """优雅终止全部后台任务（agent_runtime 等共享连接池由 AppContainer.aclose() 统一释放）。"""
        await self.jobs.shutdown()
