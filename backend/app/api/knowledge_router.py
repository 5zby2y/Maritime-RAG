"""PDF source viewer, generated artifact download, knowledge base status, and search endpoints."""

import mimetypes
from typing import Annotated

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from ..core.config import retrieval_strategy
from ..core.exceptions import NotFoundError
from ..infra.storage import LocalFileStorage
from ..rag.retriever import get_shared_engine
from ..services.knowledge_service import describe_knowledge_base
from .schemas import SearchRequest

router = APIRouter(prefix="/api", tags=["Knowledge"])
_storage = LocalFileStorage()


@router.get("/source", response_class=FileResponse)
def source(path: Annotated[str, Query(min_length=1)]):
    resolved = _storage.source_pdf(path)
    return FileResponse(
        resolved,
        media_type="application/pdf",
        filename=resolved.name,
        content_disposition_type="inline",
    )


@router.get("/artifacts/{artifact_id}")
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


@router.get("/knowledge-bases")
def knowledge_bases():
    return {"items": [describe_knowledge_base()]}


@router.post("/search")
def search(body: SearchRequest):
    params = body.model_dump()
    if params["strategy"] is None:
        params["strategy"] = retrieval_strategy()
    return get_shared_engine().search(**params)
