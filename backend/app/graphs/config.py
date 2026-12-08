"""Enterprise LangGraph runtime configuration helpers."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig

DEFAULT_RECURSION_LIMIT = 80


class MaritimeRuntimeConfig(TypedDict, total=False):
    """Structured configurable payload passed through LangGraph RunnableConfig."""

    thread_id: str
    session_id: str
    run_id: str
    tenant_id: str
    user_id: str
    principal: Any
    llm_router: Any
    retriever: Any
    tool_policy: Any
    job_workspace: str
    deadline_monotonic: float


def build_enterprise_config(
    *,
    thread_id: str,
    session_id: str = "",
    run_id: str = "",
    tenant_id: str = "default",
    user_id: str = "local",
    tags: Sequence[str] | None = None,
    metadata: dict[str, Any] | None = None,
    callbacks: Any = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    **configurable: Any,
) -> RunnableConfig:
    """Build a standardized enterprise LangGraph RunnableConfig."""
    effective_thread_id = (
        str(thread_id or "").strip()
        or str(session_id or "").strip()
        or str(run_id or "").strip()
        or f"ephemeral:{uuid.uuid4().hex[:8]}"
    )
    effective_tenant = str(tenant_id or "default").strip() or "default"
    effective_user = str(user_id or "local").strip() or "local"

    cfg_payload: dict[str, Any] = {
        **configurable,
        "thread_id": effective_thread_id,
        "tenant_id": effective_tenant,
        "user_id": effective_user,
    }
    if session_id:
        cfg_payload["session_id"] = str(session_id)
    if run_id:
        cfg_payload["run_id"] = str(run_id)

    meta_payload: dict[str, Any] = {
        "orchestrator": "langgraph-enterprise",
        "thread_id": effective_thread_id,
        "tenant_id": effective_tenant,
        "user_id": effective_user,
    }
    if session_id:
        meta_payload["session_id"] = str(session_id)
    if run_id:
        meta_payload["run_id"] = str(run_id)
    if metadata:
        meta_payload.update(metadata)

    config: RunnableConfig = {
        "configurable": cfg_payload,
        "recursion_limit": max(1, int(recursion_limit)),
        "tags": list(tags) if tags is not None else ["maritime-rag", "enterprise-graph"],
        "metadata": meta_payload,
    }
    if callbacks is not None:
        config["callbacks"] = callbacks
    return config


def extract_runtime_config(config: RunnableConfig | None) -> MaritimeRuntimeConfig:
    """Extract a typed view of MaritimeRuntimeConfig from a LangGraph RunnableConfig."""
    if not config or not isinstance(config, dict):
        return {}
    raw = config.get("configurable")
    if not isinstance(raw, dict):
        return {}
    return dict(raw)  # type: ignore[return-value]


__all__ = [
    "DEFAULT_RECURSION_LIMIT",
    "MaritimeRuntimeConfig",
    "build_enterprise_config",
    "extract_runtime_config",
]
