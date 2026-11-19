"""Chat use cases shared by the HTTP routes; coordinates sessions and jobs."""

from src.core.paths import PROJECT_ROOT
from src.repositories.conversation_repository import ConversationRepository
from src.services.answer_service import AnswerService
from src.services.job_service import JobService
from src.services.validation import answer_options, identifier


class ChatService:
    def __init__(self, config=PROJECT_ROOT / "config/mcp.json", *, repository=None, answers=None):
        self.repository = repository if repository is not None else ConversationRepository()
        self.answers = answers if answers is not None else AnswerService(self.repository, config)
        self.jobs = JobService(self.answers)

    def prepare(self):
        return self.answers.prepare()

    def list_sessions(self):
        return self.repository.list()

    def create_session(self):
        return self.repository.create()

    def get_turns(self, sid):
        return self.repository.turns(identifier(sid))

    def ask(self, sid, question, request_id=None, *, options=None):
        sid = identifier(sid)
        options = answer_options(options)
        # Registration and session deletion must remain atomic with each other.
        with self.jobs.lock:
            self.repository.turns(sid)
            return self.jobs.start(sid, question, request_id, options=options)

    def get_job(self, jid):
        return self.jobs.snapshot(jid)

    def list_jobs(self, sid, request_id=None):
        sid = identifier(sid)
        if request_id:
            job = self.jobs.find_job_by_request(sid, request_id)
            return [job] if job else []
        with self.jobs.lock:
            self.repository.turns(sid)
            return self.jobs.active_jobs(sid)

    def cancel_job(self, jid):
        self.jobs.cancel(jid)

    def clear_session(self, sid):
        self._mutate_session(sid, delete=False)

    def delete_session(self, sid):
        self._mutate_session(sid, delete=True)

    def _mutate_session(self, sid, *, delete):
        sid = identifier(sid)
        with self.jobs.lock:
            self.jobs.ensure_idle(sid)
            (self.repository.delete if delete else self.repository.clear)(sid)
            self.jobs.forget_session(sid)

    def shutdown(self):
        self.jobs.cancel_active()
