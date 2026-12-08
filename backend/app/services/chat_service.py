"""Chat session orchestration backed by AgentHarness and native AsyncRunManager."""

from __future__ import annotations

import asyncio
import inspect
import uuid
from collections.abc import AsyncIterator
from typing import Any

from ..core.exceptions import AppError, ConflictError
from ..core.settings import CONFIG_DIR
from ..graphs.supervisor.runtime import AgentHarness
from ..infra.conversation_repo import ConversationRepository
from ..infra.llm_client import CHAT_MODELS
from .run_manager import AsyncRunManager

_ALLOWED_MODELS = {item[0] for item in CHAT_MODELS}
_UNSET_CHECKPOINTER = object()


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


async def _invoke_maybe_async(fn: Any, *args: Any, **kwargs: Any) -> Any:
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    res = await asyncio.to_thread(fn, *args, **kwargs)
    if inspect.isawaitable(res):
        return await res
    return res


def answer_options(value: dict | None = None) -> dict:
    opts = value or {}
    model = opts.get("model", "")
    if model not in _ALLOWED_MODELS:
        raise AppError("请选择列表中的模型")
    raw_skills = opts.get("skills") or []
    skills: list[str] = []
    if isinstance(raw_skills, list):
        for item in raw_skills:
            name = str(item).strip()
            if name and name not in skills:
                skills.append(name)
            if len(skills) >= 3:
                break
    return {
        "model": model,
        "thinking": bool(opts.get("thinking", False)),
        "web_search": bool(opts.get("web_search", True)),
        "skills": skills,
    }


class ChatService:
    """Async chat session orchestrator backed directly by AsyncRunManager."""

    def __init__(
        self,
        config=CONFIG_DIR / "mcp.json",
        *,
        repository=None,
        answers=None,
        run_manager: AsyncRunManager | None = None,
        checkpointer: Any = _UNSET_CHECKPOINTER,
    ):
        self.repository = (
            repository if repository is not None else ConversationRepository()
        )
        if answers is not None:
            self.answers = answers
        elif checkpointer is _UNSET_CHECKPOINTER:
            self.answers = AgentHarness(self.repository, config)
        else:
            self.answers = AgentHarness(
                self.repository, config, checkpointer=checkpointer
            )
        self.runs = run_manager if run_manager is not None else AsyncRunManager()

    def prepare(self):
        return self.answers.prepare()

    def list_sessions(self):
        return self.repository.list()

    def create_session(self):
        return self.repository.create()

    def get_turns(self, sid):
        return self.repository.turns(sid)

    async def ask_async(
        self,
        sid: str,
        question: str,
        request_id: str | None = None,
        *,
        options: dict | None = None,
        tenant_id: str = "default",
        user_id: str = "local",
    ) -> str:
        """Schedule a chat turn on the asyncio event loop via AsyncRunManager."""
        normalized_question = (question or "").strip()
        if not normalized_question or len(normalized_question) > 2000:
            raise AppError("问题须为1到2000个字符")
        normalized_options = answer_options(options)
        self.repository.turns(sid)

        if request_id:
            existing = self.runs.find_run_by_request(
                sid, request_id, tenant_id=tenant_id
            )
            if existing is not None:
                if (
                    existing.get("question") != normalized_question
                    or (existing.get("metadata") or {}).get("options")
                    != normalized_options
                ):
                    raise ConflictError("重复请求的问题或回答设置不一致")
                return str(existing["id"])

        self.runs.ensure_idle(sid)
        run_id = uuid.uuid4().hex
        thread_id = f"{sid}:{run_id}"

        async def _runner(emit):
            call_kwargs: dict[str, Any] = {
                "options": normalized_options,
                "on_event": emit,
            }
            if _supports_kwarg(self.answers.answer, "job_id"):
                call_kwargs["job_id"] = run_id
            return await _invoke_maybe_async(
                self.answers.answer,
                sid,
                normalized_question,
                **call_kwargs,
            )

        resume_fn = getattr(self.answers, "resume", None)
        resume_runner = None
        if callable(resume_fn):

            async def _resume_runner(
                *,
                approved: bool,
                reason: str,
                on_event,
                thread_id: str,
            ):
                call_kwargs: dict[str, Any] = {
                    "thread_id": thread_id,
                    "approved": approved,
                    "reason": reason,
                    "options": normalized_options,
                    "on_event": on_event,
                }
                if _supports_kwarg(resume_fn, "job_id"):
                    call_kwargs["job_id"] = run_id
                return await _invoke_maybe_async(
                    resume_fn,
                    sid,
                    normalized_question,
                    **call_kwargs,
                )

            resume_runner = _resume_runner

        return await self.runs.start_run(
            _runner,
            run_id=run_id,
            session_id=sid,
            tenant_id=tenant_id,
            user_id=user_id,
            thread_id=thread_id,
            request_id=request_id,
            question=normalized_question,
            metadata={"options": normalized_options},
            resume_runner=resume_runner,
        )

    def get_job(self, jid: str) -> dict[str, Any]:
        return self.runs.get_run(jid)

    def list_jobs(self, sid: str, request_id: str | None = None) -> list[dict[str, Any]]:
        if request_id:
            job = self.runs.find_run_by_request(sid, request_id)
            return [job] if job else []
        self.repository.turns(sid)
        return self.runs.active_runs(sid)

    async def cancel_job_async(self, jid: str) -> dict[str, Any]:
        return await self.runs.cancel_run(jid)

    def stream_job_events(
        self, jid: str, *, last_event_id: int = 0
    ) -> AsyncIterator[dict[str, Any]]:
        return self.runs.stream_events(jid, last_event_id=last_event_id)

    async def approve_job_async(
        self, jid: str, *, approved: bool, reason: str = ""
    ) -> dict[str, Any]:
        return await self.runs.approve_run(jid, approved=approved, reason=reason)

    async def clear_session_async(self, sid: str) -> None:
        await self._mutate_session_async(sid, delete=False)

    async def delete_session_async(self, sid: str) -> None:
        await self._mutate_session_async(sid, delete=True)

    async def _mutate_session_async(self, sid: str, *, delete: bool) -> None:
        self.runs.ensure_idle(sid)
        action = self.repository.delete if delete else self.repository.clear
        await asyncio.to_thread(action, sid)
        self.runs.forget_session(sid)

    async def shutdown_async(self) -> None:
        await self.runs.shutdown()

    def shutdown(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.runs.shutdown())
        else:
            loop.create_task(self.runs.shutdown())


__all__ = [
    "ChatService",
    "answer_options",
]
