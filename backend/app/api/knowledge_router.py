"""PDF source viewer (content-addressed + legacy path), artifact download, KB status, and search."""

from __future__ import annotations

import logging
import mimetypes
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse

from ..core.exceptions import NotFoundError
from ..core.settings import retrieval_strategy
from ..domain.rag.retriever import get_shared_engine
from ..infra.blob_storage import ImmutableBlobStore
from ..infra.db import SCHEMA, DatabaseConfig
from ..infra.storage import LocalFileStorage
from ..services.knowledge_service import describe_knowledge_base
from .schemas import SearchRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Knowledge"])
_storage = LocalFileStorage()
_blob_store = ImmutableBlobStore()

IMMUTABLE_CACHE_CONTROL = "public, max-age=31536000, immutable"


def _resolve_blob_store(request: Request) -> ImmutableBlobStore:
    state_store = getattr(request.app.state, "blob_store", None)
    if isinstance(state_store, ImmutableBlobStore):
        return state_store
    return _blob_store


def _lookup_version_in_db(
    version_id: str,
    blob_store: ImmutableBlobStore,
) -> Path | None:
    """Optional fallback querying `document_versions` when `version_id` is a logical DB key."""
    try:
        config = DatabaseConfig.load()
    except ValueError:
        return None
    try:
        import psycopg

        db_errors: tuple[type[Exception], ...] = (
            psycopg.Error,
            OSError,
            RuntimeError,
            ValueError,
        )
    except ImportError:
        db_errors = (OSError, RuntimeError, ValueError)

    try:
        with config.connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT source_sha256, source_pdf FROM {SCHEMA}.document_versions "
                "WHERE version_id = %s LIMIT 1",
                (version_id,),
            )
            row = cur.fetchone()
    except db_errors as exc:
        logger.debug("回退查询 document_versions(%s) 失败：%s", version_id, exc)
        return None

    if not row:
        return None
    source_sha256, source_pdf = row
    if source_sha256:
        resolved = blob_store.resolve_version(str(source_sha256))
        if resolved is not None:
            return resolved
    if source_pdf:
        try:
            return _storage.source_pdf(str(source_pdf))
        except ValueError:
            return None
    return None


@router.get("/source", response_class=FileResponse)
def source(
    request: Request,
    path: Annotated[str | None, Query(min_length=1)] = None,
    version_id: Annotated[str | None, Query(min_length=1)] = None,
):
    if not version_id and not path:
        raise HTTPException(status_code=400, detail="必须提供 version_id 或 path 参数")

    if version_id:
        blob_store = _resolve_blob_store(request)
        resolved = blob_store.resolve_version(version_id)
        if resolved is None:
            resolved = _lookup_version_in_db(version_id, blob_store)
        if resolved is None:
            raise HTTPException(status_code=404, detail="指定的文档版本不存在")
        return FileResponse(
            resolved,
            media_type="application/pdf",
            filename=resolved.name,
            content_disposition_type="inline",
            headers={"Cache-Control": IMMUTABLE_CACHE_CONTROL},
        )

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
