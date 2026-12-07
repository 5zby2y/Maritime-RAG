"""AgentLoop facade powered by LangChain + LangGraph StateGraph."""

from __future__ import annotations

from ..tools.knowledge_tool import list_local_knowledge_documents
from .graph import (
    MAX_PLANNER_ROUNDS,
    MAX_PLANNER_SECONDS,
    PLAN_PROMPT,
    MaritimeLangGraphAgent,
)
from .graph import (
    compact_local_docs as _compact_local_docs,
)
from .graph import (
    to_openai_tools as _to_openai_tools,
)


class AgentLoop(MaritimeLangGraphAgent):
    """Backward-compatible AgentLoop backed by LangGraph StateGraph & LangChain ChatOpenAI."""

    def __init__(
        self,
        tools,
        client,
        *,
        history=None,
        on_event=None,
        web_search: bool = True,
        skills: list[str] | None = None,
        skill_loader=None,
        discover_tools=None,
        checkpointer=None,
        thread_id: str | None = None,
    ):
        super().__init__(
            tools,
            client,
            history=history,
            on_event=on_event,
            web_search=web_search,
            skills=skills,
            skill_loader=skill_loader,
            discover_tools=discover_tools,
            list_documents=lambda: list_local_knowledge_documents(),
            checkpointer=checkpointer,
            thread_id=thread_id,
        )


__all__ = [
    "AgentLoop",
    "MAX_PLANNER_ROUNDS",
    "MAX_PLANNER_SECONDS",
    "PLAN_PROMPT",
    "_compact_local_docs",
    "_to_openai_tools",
    "list_local_knowledge_documents",
]
