"""Deterministic and semantic citation verifiers for Maritime-RAG."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from typing import Any

from .citation import render_answer, validate_answer
from .state import VerifierErrorCode, VerifierFinding

_CLAIM_INDEX_RE = re.compile(r"claims\[(\d+)\]")
_SOURCE_ID_RE = re.compile(r"(?<![A-Za-z0-9])(S\d+)(?![0-9])")


def classify_validation_error(message: str) -> VerifierFinding:
    """Classify a raw validation error string into a structured VerifierFinding."""
    text = str(message or "").strip()
    claim_match = _CLAIM_INDEX_RE.search(text)
    source_match = _SOURCE_ID_RE.search(text)
    claim_index = int(claim_match.group(1)) if claim_match else None
    source_id = source_match.group(1) if source_match else None

    code: VerifierErrorCode
    if "数值/单位与引文不一致" in text or "单位类别矛盾" in text:
        code = "NUMERIC_MISMATCH"
    elif "规范极性与引文矛盾" in text or "极性" in text:
        code = "POLARITY_CONTRADICTION"
    elif (
        "并非连续证据原文" in text
        or "缺少逐字支持片段" in text
        or "引用缺少对应原文片段" in text
    ):
        code = "NON_VERBATIM_QUOTE"
    else:
        code = "SCHEMA_ERROR"

    return VerifierFinding(
        code=code,
        message=text,
        claim_index=claim_index,
        source_id=source_id,
        severity="error",
    )


def _split_error_messages(raw_message: str) -> list[str]:
    parts = [part.strip() for part in str(raw_message or "").split("; ") if part.strip()]
    return parts or [str(raw_message or "").strip()]


class DeterministicVerifier:
    """Enterprise wrapper around backend.app.graphs.citation.citation.validate_answer."""

    def __init__(self, *, check_consistency: bool = True) -> None:
        self.check_consistency = bool(check_consistency)

    def validate_or_raise(
        self, draft_data: Any, evidence: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], list[str]]:
        """Run validate_answer directly and return validated data + citation IDs."""
        return validate_answer(
            draft_data,
            evidence,
            check_consistency=self.check_consistency,
        )

    def verify(
        self, draft_data: Any, evidence: list[dict[str, Any]]
    ) -> list[VerifierFinding]:
        """Validate draft_data against evidence and return structured VerifierFinding entries."""
        try:
            validate_answer(
                draft_data,
                evidence,
                check_consistency=self.check_consistency,
            )
            return []
        except ValueError as exc:
            return [classify_validation_error(part) for part in _split_error_messages(str(exc))]

    def __call__(
        self, draft_data: Any, evidence: list[dict[str, Any]]
    ) -> list[VerifierFinding]:
        return self.verify(draft_data, evidence)


class SemanticConsistencyVerifier:
    """Optional stage-2 semantic/NLI verifier supporting sync or async callables."""

    def __init__(self, verifier_fn: Callable[..., Any] | None = None) -> None:
        self._verifier_fn = verifier_fn

    @property
    def enabled(self) -> bool:
        return self._verifier_fn is not None

    async def _invoke_raw(
        self,
        draft_data: dict[str, Any],
        evidence: list[dict[str, Any]],
        question: str = "",
    ) -> Any:
        if self._verifier_fn is None:
            return []
        sig = inspect.signature(self._verifier_fn)
        params = list(sig.parameters.values())
        positional = [
            p
            for p in params
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
        has_question_kw = any(p.name == "question" for p in params)

        if len(positional) >= 3 or has_var_pos:
            raw = self._verifier_fn(draft_data, evidence, question)
        elif has_question_kw:
            raw = self._verifier_fn(draft_data, evidence, question=question)
        else:
            raw = self._verifier_fn(draft_data, evidence)
        if inspect.isawaitable(raw):
            raw = await raw
        return raw

    async def verify(
        self,
        draft_data: dict[str, Any],
        evidence: list[dict[str, Any]],
        question: str = "",
    ) -> list[VerifierFinding]:
        """Run semantic verifier and normalize outputs to structured VerifierFinding list."""
        if self._verifier_fn is None:
            return []
        try:
            raw = await self._invoke_raw(draft_data, evidence, question)
        except ValueError as exc:
            return [
                VerifierFinding(
                    code="SEMANTIC_CONFLICT",
                    message=str(exc).strip(),
                    claim_index=None,
                    source_id=None,
                    severity="error",
                )
            ]

        if not raw:
            return []
        if isinstance(raw, str):
            text = raw.strip()
            return (
                [
                    VerifierFinding(
                        code="SEMANTIC_CONFLICT",
                        message=text,
                        claim_index=None,
                        source_id=None,
                        severity="error",
                    )
                ]
                if text
                else []
            )

        findings: list[VerifierFinding] = []
        for item in raw:
            if isinstance(item, dict) and item.get("message"):
                code_raw = str(item.get("code") or "SEMANTIC_CONFLICT")
                code: VerifierErrorCode = (
                    code_raw  # type: ignore[assignment]
                    if code_raw
                    in (
                        "NUMERIC_MISMATCH",
                        "POLARITY_CONTRADICTION",
                        "NON_VERBATIM_QUOTE",
                        "SCHEMA_ERROR",
                        "SEMANTIC_CONFLICT",
                    )
                    else "SEMANTIC_CONFLICT"
                )
                findings.append(
                    VerifierFinding(
                        code=code,
                        message=str(item["message"]).strip(),
                        claim_index=item.get("claim_index"),
                        source_id=item.get("source_id"),
                        severity=(
                            "warning"
                            if item.get("severity") == "warning"
                            else "error"
                        ),
                    )
                )
            elif item is not None and str(item).strip():
                msg = str(item).strip()
                claim_match = _CLAIM_INDEX_RE.search(msg)
                source_match = _SOURCE_ID_RE.search(msg)
                findings.append(
                    VerifierFinding(
                        code="SEMANTIC_CONFLICT",
                        message=msg,
                        claim_index=int(claim_match.group(1)) if claim_match else None,
                        source_id=source_match.group(1) if source_match else None,
                        severity="error",
                    )
                )
        return findings

    async def __call__(
        self,
        draft_data: dict[str, Any],
        evidence: list[dict[str, Any]],
        question: str = "",
    ) -> list[str]:
        """Adapter interface compatible with build_synthesis_graph's semantic_verifier hook."""
        findings = await self.verify(draft_data, evidence, question)
        return [f["message"] for f in findings if f["severity"] == "error"]


__all__ = [
    "DeterministicVerifier",
    "SemanticConsistencyVerifier",
    "classify_validation_error",
    "render_answer",
    "validate_answer",
]
