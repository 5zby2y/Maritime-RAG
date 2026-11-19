"""Submit questions and inspect or cancel their background jobs."""

from typing import Annotated
from fastapi import APIRouter, Depends
from src.api.dependencies import get_chat_service
from src.api.schemas import AskRequest, CancelRequest, Identifier
from src.services.chat_service import ChatService

router = APIRouter(prefix="/api", tags=["Chat"])
Chat = Annotated[ChatService, Depends(get_chat_service)]


@router.post("/ask")
def ask(body: AskRequest, chat: Chat):
    return {"job": chat.ask(
        body.session, body.question, body.request_id,
        options=body.options.model_dump() if body.options else None,
    )}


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
