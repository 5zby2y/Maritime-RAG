"""Pydantic v2 structured-output schemas for Maritime-RAG LLM chains."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class QuoteSupport(BaseModel):
    """Verbatim evidence quote backing a single claim."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1, description="证据来源编号，例如 S1")
    quote: str = Field(default="", description="证据原文连续片段")
    quote_index: int | None = Field(
        default=None, ge=0, description="可选：候选句表中的索引位置"
    )

    @model_validator(mode="after")
    def _ensure_quote_or_index(self) -> QuoteSupport:
        if not self.quote.strip() and self.quote_index is None:
            raise ValueError("QuoteSupport 必须至少提供非空 quote 或 quote_index")
        return self


class ClaimItem(BaseModel):
    """Atomic factual claim bound to explicit citations and verbatim quotes."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, description="单条海事事实结论文本")
    citations: list[str] = Field(min_length=1, description="引用的证据编号列表")
    support: list[QuoteSupport] = Field(min_length=1, description="逐字支撑引文列表")


class CitationAnswerDraft(BaseModel):
    """Structured citation-bound answer draft produced by the writer model."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "partial", "insufficient"] = Field(
        description="回答完备度状态"
    )
    claims: list[ClaimItem] = Field(default_factory=list, description="事实结论列表")
    limitations: str = Field(default="", description="证据不足或适用限制说明")

    @model_validator(mode="after")
    def _validate_status_invariants(self) -> CitationAnswerDraft:
        has_limitations = bool(self.limitations.strip())
        if self.status == "insufficient":
            if self.claims or not has_limitations:
                raise ValueError("insufficient 状态不得包含 claims 且必须填写 limitations")
        elif self.status == "partial":
            if not self.claims or not has_limitations:
                raise ValueError("partial 状态必须同时包含 claims 与 limitations")
        elif self.status == "answered" and (not self.claims or has_limitations):
            raise ValueError("answered 状态必须包含 claims 且 limitations 为空")
        return self

    def to_citation_dict(self) -> dict[str, Any]:
        """Convert to plain dict compatible with `backend.app.graphs.citation.citation.validate_answer`."""
        return self.model_dump(exclude_none=True)


class ClaimAuditItem(BaseModel):
    """Per-claim verification outcome emitted by the verifier model."""

    model_config = ConfigDict(extra="forbid")

    claim_index: int = Field(ge=0, description="被核查的 claim 下标")
    verdict: Literal[
        "supported",
        "unsupported",
        "contradicted",
        "needs_revision",
        "pass",
        "fail",
    ] = Field(description="核查判定结果")
    code: str = Field(default="ok", description="结构化核查代码")
    detail: str = Field(default="", description="核查说明或冲突详情")


class ClaimAuditBatch(BaseModel):
    """Batch audit report covering all claims in a draft answer."""

    model_config = ConfigDict(extra="forbid")

    items: list[ClaimAuditItem] = Field(
        default_factory=list, description="逐条事实核查结果"
    )

    @property
    def has_failures(self) -> bool:
        return any(
            item.verdict in ("unsupported", "contradicted", "needs_revision", "fail")
            for item in self.items
        )


class ComparisonQueryPlan(BaseModel):
    """Structured cross-document query decomposition plan."""

    model_config = ConfigDict(extra="forbid")

    queries: list[str] = Field(default_factory=list, description="拆解后的单文档子查询")
    focus_documents: list[str] = Field(
        default_factory=list, description="目标对比文档名称列表"
    )


class RerankSelection(BaseModel):
    """Structured LLM reranker selection over candidate indices."""

    model_config = ConfigDict(extra="forbid")

    selected_indices: list[int] = Field(
        default_factory=list, description="按相关性从高到低排列的候选下标"
    )
    rationale: str = Field(default="", description="排序依据简述")

    @model_validator(mode="after")
    def _validate_indices(self) -> RerankSelection:
        if any(idx < 0 for idx in self.selected_indices):
            raise ValueError("selected_indices 不得包含负数下标")
        if len(set(self.selected_indices)) != len(self.selected_indices):
            raise ValueError("selected_indices 不得包含重复下标")
        return self


__all__ = [
    "CitationAnswerDraft",
    "ClaimAuditBatch",
    "ClaimAuditItem",
    "ClaimItem",
    "ComparisonQueryPlan",
    "QuoteSupport",
    "RerankSelection",
]
