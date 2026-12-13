"""HTTP endpoints for sessions, chat, local files and knowledge search."""

import mimetypes
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse

from ..agent.skills import SkillLoader
from ..core.config import CHAT_MODELS, retrieval_strategy
from ..core.exceptions import NotFoundError
from ..core.storage import LocalFileStorage
from ..database.documents import describe_knowledge_base
from ..rag.retriever import get_shared_engine
from ..services.chat_service import ChatService
from .schemas import (
    AskRequest,
    CancelRequest,
    Identifier,
    SearchRequest,
    SessionRequest,
)

# tags=["Chat"] —— Swagger 文档分组标签
chat_router = APIRouter(prefix="/api", tags=["Chat"])


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat


Chat = Annotated[ChatService, Depends(get_chat_service)]


@chat_router.get("/health")
def health():
    return {"status": "ok"}


@chat_router.get("/options")
def options():
    return {
        "models": [{"id": key, "label": label} for key, label in CHAT_MODELS],
        "skills": [
            {"name": skill.name, "description": skill.description}
            for skill in SkillLoader().discover()
        ],
    }


@chat_router.get("/sessions")
def sessions(chat: Chat):
    return chat.list_sessions()


@chat_router.post("/sessions")
def new_session(chat: Chat):
    return {"id": chat.create_session()}


@chat_router.get("/sessions/{sid}")
def turns(sid: Identifier, chat: Chat):
    return chat.get_turns(sid)


@chat_router.post("/clear")
def clear(body: SessionRequest, chat: Chat):
    chat.clear_session(body.session)
    return {"ok": True}


@chat_router.post("/delete")
def delete(body: SessionRequest, chat: Chat):
    chat.delete_session(body.session)
    return {"ok": True}


@chat_router.post("/ask")
def ask(body: AskRequest, chat: Chat):
    return {
        "job": chat.ask(
            body.session,
            body.question,
            body.request_id,
            options=body.options,
        )
    }


@chat_router.get("/jobs")
def jobs(session: Identifier, chat: Chat, request_id: Identifier | None = None):
    return chat.list_jobs(session, request_id)


@chat_router.get("/jobs/{jid}")
def job(jid: Identifier, chat: Chat):
    return chat.get_job(jid)


@chat_router.post("/cancel")
def cancel(body: CancelRequest, chat: Chat):
    chat.cancel_job(body.job)
    return {"ok": True}


knowledge_router = APIRouter(prefix="/api", tags=["Knowledge"])
_storage = LocalFileStorage()


@knowledge_router.get("/source", response_class=FileResponse)
def source(path: Annotated[str, Query(min_length=1)]):
    resolved = _storage.source_pdf(path)
    return FileResponse(
        resolved,
        media_type="application/pdf",
        filename=resolved.name,
        content_disposition_type="inline",
    )


@knowledge_router.get("/artifacts/{artifact_id}")
def download_artifact(artifact_id: str):
    try:
        path = _storage.artifact(artifact_id)
    except FileNotFoundError as exc:
        raise NotFoundError(str(exc)) from None
    return FileResponse(
        path,
        media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        filename=path.name,
        headers={"X-Content-Type-Options": "nosniff"},
    )


@knowledge_router.get("/knowledge-bases")
def knowledge_bases():
    return {"items": [describe_knowledge_base()]}


@knowledge_router.post("/search")
def search(body: SearchRequest):
    params = body.model_dump()
    if params["strategy"] is None:
        params["strategy"] = retrieval_strategy()
    return get_shared_engine().search(**params)
