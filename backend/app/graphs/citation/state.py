"""Citation synthesis and verification subgraph state definitions."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

VerifierErrorCode = Literal[
    "NUMERIC_MISMATCH",
    "POLARITY_CONTRADICTION",
    "NON_VERBATIM_QUOTE",
    "SCHEMA_ERROR",
    "SEMANTIC_CONFLICT",
]


class VerifierFinding(TypedDict):
    """Structured finding emitted by deterministic or semantic citation verifiers."""

    code: VerifierErrorCode
    message: str
    claim_index: int | None
    source_id: str | None
    severity: Literal["error", "warning"]


class SynthesisState(TypedDict, total=False):
    """LangGraph state for strict citation synthesis, validation, and quote repair."""

    question: str
    evidence: list[dict[str, Any]]
    history: list[dict[str, Any]]
    generated_files: list[dict[str, Any]] | None
    execution_summary: dict[str, Any] | None
    skill_instructions: str
    draft_text: str
    draft_data: dict[str, Any] | None
    validation_errors: list[str]
    attempt: int
    max_repairs: int
    status: str
    answer_text: str
    citations: list[dict[str, Any]]
    citation_ids: list[str]
    unverified_reason: str
    is_valid: bool
    repair_aborted: bool


class CitationState(SynthesisState, total=False):
    """LangGraph state compatible with SynthesisState plus structured verification findings."""

    findings: list[VerifierFinding]
    semantic_findings: list[VerifierFinding]


__all__ = [
    "CitationState",
    "SynthesisState",
    "VerifierErrorCode",
    "VerifierFinding",
]
