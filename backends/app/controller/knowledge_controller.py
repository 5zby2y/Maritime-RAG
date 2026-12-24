"""HTTP endpoints for PDF source preview, generated artifact download, KB status, and search."""

from __future__ import annotations

import mimetypes
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse

from ..common.exceptions import AppError, ErrorCode
from ..common.models import SearchRequest
from ..service.knowledge_service import KnowledgeService

router = APIRouter(prefix="/api", tags=["Knowledge"])


def get_knowledge_service(request: Request) -> KnowledgeService:
    """Resolve KnowledgeService from app.state.container."""
    return request.app.state.container.knowledge_service


KnowledgeDep = Annotated[KnowledgeService, Depends(get_knowledge_service)]


@router.get("/source", response_class=FileResponse)
async def preview_source(
        path: Annotated[str, Query(min_length=1)],
        knowledge: KnowledgeDep,
) -> FileResponse:
    resolved = await knowledge.resolve_source_pdf(path)
    return FileResponse(
        resolved,
        media_type="application/pdf",
        filename=resolved.name,
        content_disposition_type="inline",
    )


@router.get("/artifacts/{artifact_id}")
async def download_artifact(
        artifact_id: str,
        knowledge: KnowledgeDep,
) -> FileResponse:
    try:
        resolved = await knowledge.resolve_artifact(artifact_id)
    except FileNotFoundError as exc:
        raise AppError(ErrorCode.NOT_FOUND, str(exc)) from None
    media_type = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
    return FileResponse(
        resolved,
        media_type=media_type,
        filename=resolved.name,
        headers={"X-Content-Type-Options": "nosniff"},
    )


@router.get("/knowledge-bases")
async def list_knowledge_bases(knowledge: KnowledgeDep) -> dict[str, list[dict]]:
    return {"items": await knowledge.list_knowledge_bases()}


@router.post("/search")
async def search_knowledge(body: SearchRequest, knowledge: KnowledgeDep) -> dict:
    return await knowledge.search(**body.model_dump())
