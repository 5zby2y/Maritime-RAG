"""Conversation history and session lifecycle."""

from typing import Annotated
from fastapi import APIRouter, Depends
from src.api.dependencies import get_chat_service
from src.api.schemas import Identifier, SessionRequest
from src.services.chat_service import ChatService

router = APIRouter(prefix="/api", tags=["Sessions"])
Chat = Annotated[ChatService, Depends(get_chat_service)]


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
