"""Health, options, sessions, and chat job HTTP/SSE endpoints."""

import json
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import StreamingResponse

from ..agent.skills import SkillLoader
from ..infra.llm_client import CHAT_MODELS
from ..services.chat_service import ChatService
from .schemas import (
    ApprovalDecisionRequest,
    AskRequest,
    CancelRequest,
    Identifier,
    SessionRequest,
)

# tags=["Chat"] —— Swagger 文档分组标签
router = APIRouter(prefix="/api", tags=["Chat"])


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat


Chat = Annotated[ChatService, Depends(get_chat_service)]


def _parse_last_event_id(
    query_value: int | None, header_value: str | None
) -> int:
    if query_value is not None:
        return max(0, int(query_value))
    if header_value is not None:
        raw = header_value.strip()
        if raw:
            try:
                return max(0, int(raw))
            except ValueError:
                return 0
    return 0


def _format_sse_frame(event: dict) -> str:
    seq = event.get("seq", 0)
    event_name = str(event.get("type") or event.get("stage") or "message").replace(
        "\n", " "
    )
    payload = json.dumps(event, ensure_ascii=False)
    return f"id: {seq}\nevent: {event_name}\ndata: {payload}\n\n"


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


@router.get("/jobs/{jid}/stream")
async def stream_job(
    jid: Identifier,
    chat: Chat,
    last_event_id: Annotated[int | None, Query(ge=0)] = None,
    last_event_id_header: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
):
    # Validate job existence upfront so missing jobs return HTTP 404 before opening SSE stream.
    chat.get_job(jid)
    cursor = _parse_last_event_id(last_event_id, last_event_id_header)
    stream_fn = getattr(chat, "stream_job_events", None) or chat.jobs.stream_events

    async def event_generator():
        async for event in stream_fn(jid, last_event_id=cursor):
            yield _format_sse_frame(event)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/jobs/{jid}/approve")
def approve_job(jid: Identifier, body: ApprovalDecisionRequest, chat: Chat):
    approve_fn = getattr(chat, "approve_job", None) or chat.jobs.approve_job
    snapshot = approve_fn(jid, approved=body.approved, reason=body.reason)
    return {"ok": True, "job": snapshot}


@router.post("/cancel")
def cancel(body: CancelRequest, chat: Chat):
    chat.cancel_job(body.job)
    return {"ok": True}
