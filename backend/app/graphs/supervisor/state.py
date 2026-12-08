"""Supervisor graph state definitions and incremental LangGraph reducers."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, TypedDict

ToolLedgerStatus = Literal[
    "in_flight",
    "succeeded",
    "retryable_failed",
    "permanent_failed",
]

MAX_EVIDENCE_ITEMS = 35
MAX_EVIDENCE_CHARS = 60_000
MAX_EVIDENCE_ITEM_CHARS = 16_000


class BudgetState(TypedDict, total=False):
    """Multi-dimensional execution budget tracked across supervisor rounds."""

    rounds: int
    tool_calls: int
    prompt_tokens: int
    completion_tokens: int
    started_monotonic: float
    deadline_monotonic: float


class ToolLedgerEntry(TypedDict):
    """4-state idempotent tool invocation ledger entry (fixes P2 #14)."""

    status: ToolLedgerStatus
    attempts: int
    last_error: str


def make_tool_call_key(tool_name: str, arguments: dict[str, Any] | None = None) -> str:
    """Compute a canonical deduplication key for a tool call."""
    return json.dumps(
        [str(tool_name), arguments if isinstance(arguments, dict) else {}],
        sort_keys=True,
        ensure_ascii=False,
    )


def _merge_evidence(
    existing: list[dict[str, Any]] | None,
    incoming: list[dict[str, Any]] | None,
    *,
    max_items: int = MAX_EVIDENCE_ITEMS,
    max_chars: int = MAX_EVIDENCE_CHARS,
    max_item_chars: int = MAX_EVIDENCE_ITEM_CHARS,
) -> list[dict[str, Any]]:
    """Incremental LangGraph reducer: deduplicate evidence and enforce item/char caps."""
    merged: list[dict[str, Any]] = []
    seen_text_url: set[tuple[str, Any]] = set()
    seen_chunk_ids: set[str] = set()
    used_chars = 0

    for source in (*(existing or ()), *(incoming or ())):
        if not isinstance(source, dict):
            continue
        raw_text = source.get("text")
        if not isinstance(raw_text, str) or not raw_text.strip():
            continue

        url = source.get("url")
        dedup_key = (raw_text, url)
        chunk_id = str(source.get("chunk_id") or "").strip()
        if dedup_key in seen_text_url:
            continue
        if chunk_id and chunk_id in seen_chunk_ids:
            continue

        if len(merged) >= max_items:
            break
        remaining = max_chars - used_chars
        if remaining <= 0:
            break

        limit = min(max_item_chars, remaining)
        clipped_text = raw_text[:limit]
        if not clipped_text.strip():
            break

        item = dict(source)
        item["text"] = clipped_text
        if len(clipped_text) < len(raw_text):
            item["truncated"] = True
        if not item.get("id"):
            item["id"] = f"S{len(merged) + 1}"

        merged.append(item)
        seen_text_url.add(dedup_key)
        seen_text_url.add((clipped_text, url))
        if chunk_id:
            seen_chunk_ids.add(chunk_id)
        used_chars += len(clipped_text)

    return merged


def _normalize_ledger_entry(raw: dict[str, Any]) -> ToolLedgerEntry:
    status = str(raw.get("status") or "in_flight")
    if status not in (
        "in_flight",
        "succeeded",
        "retryable_failed",
        "permanent_failed",
    ):
        status = "in_flight"
    attempts = max(0, int(raw.get("attempts", 0)))
    last_error = str(raw.get("last_error") or "")
    return ToolLedgerEntry(
        status=status,  # type: ignore[typeddict-item]
        attempts=attempts,
        last_error=last_error,
    )


def _merge_ledger(
    existing: dict[str, ToolLedgerEntry] | None,
    incoming: dict[str, ToolLedgerEntry] | None,
) -> dict[str, ToolLedgerEntry]:
    """Incremental 4-state tool ledger reducer preserving terminal states (fixes P2 #14)."""
    merged: dict[str, ToolLedgerEntry] = {
        str(k): _normalize_ledger_entry(v)
        for k, v in (existing or {}).items()
        if isinstance(v, dict)
    }

    for raw_key, raw_inc in (incoming or {}).items():
        if not isinstance(raw_inc, dict):
            continue
        key = str(raw_key)
        inc = _normalize_ledger_entry(raw_inc)
        prev = merged.get(key)
        if prev is None:
            merged[key] = inc
            continue

        attempts = max(prev["attempts"], inc["attempts"])
        prev_status = prev["status"]
        inc_status = inc["status"]

        # Terminal state rules: succeeded is strictly absorbing; permanent_failed is
        # absorbing unless explicitly succeeded on an authoritative write.
        if prev_status == "succeeded" or inc_status == "succeeded":
            merged[key] = ToolLedgerEntry(
                status="succeeded",
                attempts=attempts,
                last_error="",
            )
        elif prev_status == "permanent_failed" or inc_status == "permanent_failed":
            merged[key] = ToolLedgerEntry(
                status="permanent_failed",
                attempts=attempts,
                last_error=inc["last_error"] or prev["last_error"],
            )
        elif inc["attempts"] >= prev["attempts"]:
            merged[key] = ToolLedgerEntry(
                status=inc_status,
                attempts=attempts,
                last_error=(
                    inc["last_error"]
                    if inc_status == "retryable_failed"
                    else prev["last_error"]
                ),
            )
        else:
            merged[key] = ToolLedgerEntry(
                status=prev_status,
                attempts=attempts,
                last_error=prev["last_error"],
            )

    return merged


class SupervisorState(TypedDict, total=False):
    """Enterprise supervisor graph state with incremental evidence & ledger reducers."""

    raw_question: str
    effective_question: str
    thread_id: str
    session_id: str
    run_id: str
    tenant_id: str
    user_id: str
    loaded_skills: list[str]
    skill_instructions: str
    budget: BudgetState
    tool_ledger: Annotated[dict[str, ToolLedgerEntry], _merge_ledger]
    evidence: Annotated[list[dict[str, Any]], _merge_evidence]
    observations: list[dict[str, Any]]
    halted: bool
    halt_reason: str
    route: str
    final_result: dict[str, Any]


__all__ = [
    "MAX_EVIDENCE_CHARS",
    "MAX_EVIDENCE_ITEMS",
    "MAX_EVIDENCE_ITEM_CHARS",
    "BudgetState",
    "SupervisorState",
    "ToolLedgerEntry",
    "ToolLedgerStatus",
    "_merge_evidence",
    "_merge_ledger",
    "make_tool_call_key",
]
