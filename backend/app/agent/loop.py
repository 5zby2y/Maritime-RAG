"""AgentLoop facade powered by LangChain + LangGraph StateGraph."""

from __future__ import annotations

from ..tools.knowledge_tool import list_local_knowledge_documents
from .graph import (
    MAX_PLANNER_ROUNDS,
    MAX_PLANNER_SECONDS,
    MAX_TOTAL_TOOL_CALLS,
    PLAN_PROMPT,
    MaritimeLangGraphAgent,
    build_maritime_graph,
    build_runnable_config,
    create_checkpointer,
    run_maritime_graph,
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
        max_total_tool_calls: int = MAX_TOTAL_TOOL_CALLS,
        max_planner_rounds: int = MAX_PLANNER_ROUNDS,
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
            max_total_tool_calls=max_total_tool_calls,
            max_planner_rounds=max_planner_rounds,
        )


__all__ = [
    "MAX_PLANNER_ROUNDS",
    "MAX_PLANNER_SECONDS",
    "MAX_TOTAL_TOOL_CALLS",
    "PLAN_PROMPT",
    "AgentLoop",
    "_compact_local_docs",
    "_to_openai_tools",
    "build_maritime_graph",
    "build_runnable_config",
    "create_checkpointer",
    "list_local_knowledge_documents",
    "run_maritime_graph",
]
