"""SSE（Server-Sent Events）帧编码、心跳保活与流式响应封装。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import suppress

from fastapi import Request
from fastapi.responses import StreamingResponse

from ..common.exceptions import error_message
from ..common.models import AgentEvent

DEFAULT_HEARTBEAT_SECONDS = 15.0

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-store",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _format_event(event: AgentEvent, seq: int) -> str:
    """将 AgentEvent 编码为标准 SSE 文本帧（优先使用任务内全局递增的 event_id）。"""
    eid = event.event_id if event.event_id is not None else seq
    payload = json.dumps(event.to_sse_payload(), ensure_ascii=False, default=str)
    return f"id: {eid}\nevent: {event.type}\ndata: {payload}\n\n"


async def iter_sse_stream(
    events: AsyncIterator[AgentEvent],
    *,
    request: Request | None = None,
    heartbeat_seconds: float = DEFAULT_HEARTBEAT_SECONDS,
) -> AsyncIterator[str]:
    """将 AgentEvent 异步流编码为 SSE 帧，附带无损心跳保活与断连清理。"""
    iterator = events.__aiter__()
    seq = 0
    pending: asyncio.Task[AgentEvent] | None = None
    try:
        while True:
            if request is not None and await request.is_disconnected():
                break
            if pending is None:
                pending = asyncio.create_task(anext(iterator))

            done, _ = await asyncio.wait({pending}, timeout=heartbeat_seconds)
            if not done:
                if request is not None and await request.is_disconnected():
                    break
                yield ": ping\n\n"
                continue

            task = pending
            pending = None
            try:
                event = task.result()
            except (StopAsyncIteration, asyncio.CancelledError):
                break
            except Exception as exc:  # noqa: BLE001
                seq += 1
                yield _format_event(AgentEvent.error_event(error_message(exc)), seq)
                break

            seq += 1
            yield _format_event(event, seq)
    finally:
        if pending is not None:
            if not pending.done():
                pending.cancel()
            with suppress(BaseException):
                await pending
        aclose = getattr(iterator, "aclose", None)
        if callable(aclose):
            with suppress(BaseException):
                await aclose()


def create_sse_response(
    events: AsyncIterator[AgentEvent],
    *,
    request: Request | None = None,
    heartbeat_seconds: float = DEFAULT_HEARTBEAT_SECONDS,
) -> StreamingResponse:
    """将异步事件流包装为标准 SSE StreamingResponse。"""
    return StreamingResponse(
        iter_sse_stream(
            events,
            request=request,
            heartbeat_seconds=heartbeat_seconds,
        ),
        media_type="text/event-stream; charset=utf-8",
        headers=dict(SSE_HEADERS),
    )
