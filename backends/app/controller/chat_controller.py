"""HTTP and SSE endpoints for health, options, sessions, chat jobs, and streaming answers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from ..common.models import (
    AgentEvent,
    AskRequest,
    CancelRequest,
    Identifier,
    SessionRequest,
)
from ..service.chat_service import ChatService
from .sse import create_sse_response

router = APIRouter(prefix="/api", tags=["Chat"])


def get_chat_service(request: Request) -> ChatService:
    """Resolve ChatService from app.state.container."""
    return request.app.state.container.chat_service


ChatDep = Annotated[ChatService, Depends(get_chat_service)]


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/options")
async def options(chat: ChatDep) -> dict:
    return await chat.get_options()


@router.get("/sessions")
async def list_sessions(chat: ChatDep) -> list[dict]:
    return await chat.list_sessions()


@router.post("/sessions")
async def create_session(chat: ChatDep) -> dict[str, str]:
    return {"id": await chat.create_session()}


@router.get("/sessions/{sid}")
async def get_session_turns(sid: Identifier, chat: ChatDep) -> list[dict]:
    return await chat.get_turns(sid)


@router.post("/clear")
async def clear_session(body: SessionRequest, chat: ChatDep) -> dict[str, bool]:
    await chat.clear_session(body.session)
    return {"ok": True}


@router.post("/delete")
async def delete_session(body: SessionRequest, chat: ChatDep) -> dict[str, bool]:
    await chat.delete_session(body.session)
    return {"ok": True}


@router.get("/jobs")
async def list_jobs(
        session: Identifier,
        chat: ChatDep,
        request_id: Identifier | None = None,
) -> list[dict]:
    return await chat.list_jobs(session, request_id)


@router.post("/cancel")
async def cancel_job(body: CancelRequest, chat: ChatDep) -> dict[str, bool]:
    await chat.cancel_job(body.job)
    return {"ok": True}


@router.post("/ask/stream")
async def ask_stream(
        body: AskRequest,
        request: Request,
        chat: ChatDep,
) -> StreamingResponse:
    """Start an answer job and stream its lifecycle and token events over SSE."""
    jid = await chat.ask(
        body.session,
        body.question,
        body.request_id,
        options=body.options.model_dump() if body.options else None,
    )

    async def events_with_job_id() -> AsyncIterator[AgentEvent]:
        yield AgentEvent.stage_event("accepted", job_id=jid)
        async for event in chat.stream_job(jid):
            yield event

    return create_sse_response(events_with_job_id(), request=request)


@router.get("/jobs/{jid}/stream")
async def stream_job(
        jid: Identifier,
        request: Request,
        chat: ChatDep,
) -> StreamingResponse:
    """Attach an SSE listener to an existing job (validates existence before streaming)."""
    await chat.get_job(jid)
    return create_sse_response(chat.stream_job(jid), request=request)
