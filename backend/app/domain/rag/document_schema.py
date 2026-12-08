"""Strict Pydantic v2 metadata contract for Maritime-RAG LangChain Documents."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, field_validator


class MaritimeChunkMetadata(BaseModel):
    """Validated provenance and retrieval metadata for a maritime document chunk."""

    model_config = ConfigDict(extra="allow")

    chunk_id: str = Field(min_length=1, description="唯一切块标识符")
    version_id: str | None = Field(default=None, description="文档版本 ID")
    logical_document_id: str | None = Field(default=None, description="逻辑文档 ID")
    source_sha256: str | None = Field(default=None, description="源文件 SHA-256 摘要")
    source_file: str = Field(default="", description="源文件名")
    canonical_title: str | None = Field(default=None, description="规范文档标题")
    version_label: str | None = Field(default=None, description="版本标签")
    publication_status: str = Field(default="active", description="发布状态")
    content_type: str = Field(default="text", description="切块内容类型")
    section_path: list[str] = Field(default_factory=list, description="章节层级路径")
    pages: list[int] = Field(default_factory=list, description="覆盖页码列表")
    page_start: int | None = Field(default=None, ge=1, description="起始页码")
    page_end: int | None = Field(default=None, ge=1, description="结束页码")
    score: float | None = Field(default=None, description="综合检索得分")
    dense_score: float | None = Field(default=None, description="向量语义通道得分")
    lexical_score: float | None = Field(default=None, description="BM25 词法通道得分")
    retrieval_method: str | None = Field(default=None, description="检索通道/融合方式")
    run_id: str | None = Field(default=None, description="向量构建批次 ID")
    catalog_revision: str | None = Field(default=None, description="文档目录修订版本")
    source_url: str | None = Field(default=None, description="网页或外部来源 URL")
    formula_group: bool = Field(default=False, description="是否属于公式组")
    image_files: list[str] = Field(default_factory=list, description="关联图片文件列表")
    scope_reason: str | None = Field(default=None, description="自动文档限定原因")
    version_ambiguity: bool = Field(default=False, description="是否存在多版本歧义")

    @field_validator("section_path", "image_files", mode="before")
    @classmethod
    def _coerce_str_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value if item is not None]
        raise TypeError("列表字段必须为字符串序列")

    @field_validator("pages", mode="before")
    @classmethod
    def _coerce_int_list(cls, value: Any) -> list[int]:
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return [int(item) for item in value]
        raise TypeError("pages 必须为整数序列")

    @field_validator("publication_status", "content_type", mode="before")
    @classmethod
    def _coerce_non_empty_str(cls, value: Any, info) -> str:
        if value is None or not str(value).strip():
            return "active" if info.field_name == "publication_status" else "text"
        return str(value).strip()


def validate_chunk_metadata(
    raw: MaritimeChunkMetadata | Document | Mapping[str, Any],
) -> MaritimeChunkMetadata:
    """Normalize and validate a retrieval hit dict or LangChain Document into `MaritimeChunkMetadata`."""
    if isinstance(raw, MaritimeChunkMetadata):
        return raw
    if isinstance(raw, Document):
        payload: dict[str, Any] = dict(raw.metadata or {})
        if raw.id and not payload.get("chunk_id"):
            payload["chunk_id"] = str(raw.id)
    elif isinstance(raw, Mapping):
        payload = {k: v for k, v in raw.items() if k != "text"}
    else:
        raise TypeError(
            "validate_chunk_metadata 仅接受 MaritimeChunkMetadata、Document 或 Mapping"
        )

    nested = payload.get("chunk_metadata")
    if isinstance(nested, Mapping):
        for promoted in (
            "source_url",
            "source_sha256",
            "catalog_revision",
            "scope_reason",
            "version_ambiguity",
        ):
            if promoted not in payload and promoted in nested:
                payload[promoted] = nested[promoted]

    if "source_sha256" not in payload and payload.get("sha256"):
        payload["source_sha256"] = payload["sha256"]
    if "canonical_title" not in payload and payload.get("title"):
        payload["canonical_title"] = payload["title"]

    pages = payload.get("pages")
    if isinstance(pages, (list, tuple)) and pages:
        int_pages = [int(p) for p in pages]
        if payload.get("page_start") is None:
            payload["page_start"] = min(int_pages)
        if payload.get("page_end") is None:
            payload["page_end"] = max(int_pages)

    return MaritimeChunkMetadata.model_validate(payload)


__all__ = [
    "MaritimeChunkMetadata",
    "validate_chunk_metadata",
]
