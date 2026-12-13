"""One answer's state transitions, cancellation and public snapshot."""

from __future__ import annotations

import asyncio
import uuid
from copy import deepcopy
from dataclasses import dataclass, field

from ..core.exceptions import error_message
from ..core.options import AnswerOptions


@dataclass(slots=True)
class ChatJob:
    """The owning worker holds its lock while accessing mutable state."""

    session: str
    question: str
    request_id: str | None
    options: AnswerOptions | dict | None
    id: str = field(default_factory=lambda: uuid.uuid4().hex, init=False)
    status: str = field(default="running", init=False)
    events: list[dict] = field(default_factory=list, init=False)
    result: dict | None = field(default=None, init=False)
    error: str | None = field(default=None, init=False)
    _task: asyncio.Task | None = field(default=None, init=False, repr=False)

    @property
    def active(self) -> bool:
        return self.status in {"running", "cancelling"}

    def attach(self) -> None:
        if self.status == "cancelling":
            raise asyncio.CancelledError
        self._task = asyncio.current_task()

    def cancel(self) -> None:
        if self.status != "running":
            return
        self.status = "cancelling"
        if self._task is not None and not self._task.done():
            self._task.get_loop().call_soon_threadsafe(self._task.cancel)

    def complete(self, result: dict) -> None:
        # A persisted answer wins even when cancellation was already requested.
        self._task = None
        self.result = result
        self.status = "complete"

    def fail(self, exc: Exception | asyncio.CancelledError) -> None:
        self._task = None
        if not self.active:
            return
        if isinstance(exc, asyncio.CancelledError):
            if self.status == "cancelling":
                self.status = "cancelled"
                return
            self.error = "回答因服务连接异常而中断，请重试。"
            self.events.append({"stage": "service_failed", "error": self.error})
        else:
            self.error = error_message(exc)
        self.status = "failed"

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "session": self.session,
            "question": self.question,
            "request_id": self.request_id,
            "status": self.status,
            "events": deepcopy(self.events),
            "result": deepcopy(self.result),
            "error": self.error,
        }
