"""Open PDF sources referenced by an answer."""

from typing import Annotated
from fastapi import APIRouter, Query
from fastapi.responses import FileResponse
from src.common.source_paths import resolve_source
from src.core.paths import PROJECT_ROOT

router = APIRouter(prefix="/api", tags=["Sources"])


@router.get("/source", response_class=FileResponse)
def source(path: Annotated[str, Query(min_length=1)]):
    resolved = resolve_source(path)
    allowed_path = (PROJECT_ROOT / "data/pdfs").resolve()
    if (resolved is None or not resolved.is_relative_to(allowed_path)
            or resolved.suffix.lower() != ".pdf" or not resolved.is_file()):
        raise ValueError("仅支持打开项目PDF来源")
    return FileResponse(resolved, media_type="application/pdf", filename=resolved.name,
                        content_disposition_type="inline")
