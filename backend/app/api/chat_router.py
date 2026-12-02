"""Health, options, sessions, and chat job HTTP endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from ..agent.skills import SkillLoader
from ..infra.llm_client import CHAT_MODELS
from ..services.chat_service import ChatService
from .schemas import AskRequest, CancelRequest, Identifier, SessionRequest

# tags=["Chat"] —— Swagger 文档分组标签
router = APIRouter(prefix="/api", tags=["Chat"])


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat


Chat = Annotated[ChatService, Depends(get_chat_service)]


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/options")
def options():
    return {
        "models": [{"id": key, "label": label} for key, label in CHAT_MODELS],
        "skills": [
            {"name": skill.name, "description": skill.description}
            for skill in SkillLoader().discover()
        ],
    }


@router.get("/sessions")
def sessions(chat: Chat):
    return chat.list_sessions()


@router.post("/sessions")
def new_session(chat: Chat):
    return {"id": chat.create_session()}


@router.get("/sessions/{sid}")
def turns(sid: Identifier, chat: Chat):
    return chat.get_turns(sid)


@router.post("/clear")
def clear(body: SessionRequest, chat: Chat):
    chat.clear_session(body.session)
    return {"ok": True}


@router.post("/delete")
def delete(body: SessionRequest, chat: Chat):
    chat.delete_session(body.session)
    return {"ok": True}


@router.post("/ask")
def ask(body: AskRequest, chat: Chat):
    return {
        "job": chat.ask(
            body.session,
            body.question,
            body.request_id,
            options=body.options.model_dump() if body.options else None,
        )
    }


@router.get("/jobs")
def jobs(session: Identifier, chat: Chat, request_id: Identifier | None = None):
    return chat.list_jobs(session, request_id)


@router.get("/jobs/{jid}")
def job(jid: Identifier, chat: Chat):
    return chat.get_job(jid)


@router.post("/cancel")
def cancel(body: CancelRequest, chat: Chat):
    chat.cancel_job(body.job)
    return {"ok": True}
