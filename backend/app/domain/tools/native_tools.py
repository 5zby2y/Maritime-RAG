"""Register built-in native tools on a ToolRegistry with enterprise metadata and policy guards."""

from __future__ import annotations

from langchain_core.tools import StructuredTool

from ...core.settings import shell_enabled
from .knowledge_tool import (
    KNOWLEDGE_SEARCH_DESCRIPTION,
    KNOWLEDGE_SEARCH_METADATA,
    KnowledgeSearchInput,
    create_knowledge_search_tool,
    knowledge_search,
)
from .policy import ToolPolicyGuard
from .registry import ToolRegistry, ToolSpec
from .shell_tool import (
    SHELL_TOOL_DESCRIPTION,
    SHELL_TOOL_METADATA,
    ShellRunInput,
    create_shell_tool,
    execute_shell,
)


def create_native_langchain_tools(
    *,
    policy_guard: ToolPolicyGuard | None = None,
    include_shell: bool | None = None,
) -> list[StructuredTool]:
    """Build built-in LangChain StructuredTool instances with enterprise metadata."""
    tools: list[StructuredTool] = [create_knowledge_search_tool()]
    allow_shell = (
        include_shell
        if include_shell is not None
        else (
            policy_guard.is_visible("native__shell", metadata=SHELL_TOOL_METADATA)
            if policy_guard is not None
            else shell_enabled()
        )
    )
    if allow_shell:
        tools.append(create_shell_tool())
    return tools


def register_native_tools(
    registry: ToolRegistry,
    *,
    policy_guard: ToolPolicyGuard | None = None,
    include_shell: bool | None = None,
) -> None:
    """向工具注册表注册进程内原生工具；公网共享部署可通过 MARITIME_ENABLE_SHELL=false 或 ToolPolicyGuard 关闭 Shell。"""
    registry.register(
        ToolSpec(
            name="native__knowledge_search",
            description=KNOWLEDGE_SEARCH_DESCRIPTION,
            arguments=KnowledgeSearchInput,
            handler=knowledge_search,
            source="native",
            risk_level="low",
            read_only=True,
            metadata=dict(KNOWLEDGE_SEARCH_METADATA),
        )
    )
    effective_guard = policy_guard or registry.policy_guard
    if include_shell is not None:
        allow_shell = include_shell
    elif effective_guard is not None:
        allow_shell = effective_guard.is_visible(
            "native__shell", metadata=SHELL_TOOL_METADATA
        )
    else:
        allow_shell = shell_enabled()

    if not allow_shell:
        return

    registry.register(
        ToolSpec(
            name="native__shell",
            description=SHELL_TOOL_DESCRIPTION,
            arguments=ShellRunInput,
            handler=execute_shell,
            source="native",
            risk_level="high",
            read_only=False,
            metadata=dict(SHELL_TOOL_METADATA),
        )
    )


__all__ = [
    "create_native_langchain_tools",
    "register_native_tools",
]
