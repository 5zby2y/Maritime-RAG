"""Chat session orchestration backed by the unified Agent harness."""

from ..agent.runtime import AgentHarness
from ..core.config import CONFIG_DIR
from ..core.exceptions import NotFoundError
from ..core.options import AnswerOptions
from ..infra.conversation_repo import ConversationRepository
from .job_manager import ChatWorker


def answer_options(value: dict | None = None) -> dict:
    """Keep the dictionary API for scripts, with the same validation as chat jobs."""
    return AnswerOptions.from_input(value).model_dump()


class ChatService:
    def __init__(
        self, config=CONFIG_DIR / "mcp.json", *, repository=None, answers=None
    ):
        self.repository = (
            repository if repository is not None else ConversationRepository()
        )
        self.answers = (
            answers if answers is not None else AgentHarness(self.repository, config)
        )
        self.jobs = ChatWorker(self.answers)

    def prepare(self):
        return self.answers.prepare()

    def list_sessions(self):
        return self.repository.list()

    def create_session(self):
        return self.repository.create()

    def get_turns(self, sid):
        return self.repository.turns(sid)

    def ask(self, sid, question, request_id=None, *, options=None):
        options = AnswerOptions.from_input(options)
        with self.jobs.lock:
            if not self.repository.exists(sid):
                raise NotFoundError("会话不存在")
            return self.jobs.start(sid, question, request_id, options=options)

    def get_job(self, jid):
        return self.jobs.snapshot(jid)

    def list_jobs(self, sid, request_id=None):
        if request_id:
            job = self.jobs.find_job_by_request(sid, request_id)
            return [job] if job else []
        with self.jobs.lock:
            if not self.repository.exists(sid):
                raise NotFoundError("会话不存在")
            return self.jobs.active_jobs(sid)

    def cancel_job(self, jid):
        self.jobs.cancel(jid)

    def clear_session(self, sid):
        self._mutate_session(sid, delete=False)

    def delete_session(self, sid):
        self._mutate_session(sid, delete=True)

    def _mutate_session(self, sid, *, delete: bool):
        with self.jobs.lock:
            self.jobs.ensure_idle(sid)
            (self.repository.delete if delete else self.repository.clear)(sid)
            self.jobs.forget_session(sid)

    def shutdown(self):
        self.jobs.cancel_active()
