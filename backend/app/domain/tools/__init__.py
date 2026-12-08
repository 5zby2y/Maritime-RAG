"""Domain tools package: policy middleware, registry, native tools, MCP server/adapter, AIS & web tools."""

from __future__ import annotations

from .ais_tools import AIS_TOOL_METADATA, create_ais_tools
from .knowledge_tool import (
    KNOWLEDGE_SEARCH_DESCRIPTION,
    KNOWLEDGE_SEARCH_METADATA,
    KNOWLEDGE_TOOL_METADATA,
    KnowledgeSearchArgs,
    KnowledgeSearchInput,
    create_knowledge_search_tool,
    knowledge_search,
    list_local_knowledge_documents,
    search_knowledge,
)
from .mcp_adapter import adapt_mcp_tool_to_langchain
from .mcp_server import MCP_SERVERS, mcp_lifespan, mount_mcp_servers
from .native_tools import create_native_langchain_tools, register_native_tools
from .policy import (
    RiskLevel,
    ToolMetadata,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyGuard,
    ToolPolicyMiddleware,
    wrap_untrusted_output,
)
from .registry import (
    MCPToolAdapter,
    ToolHandler,
    ToolRegistry,
    ToolSpec,
    tool_sources,
)
from .shell_tool import (
    SHELL_DOMAIN_METADATA,
    SHELL_TOOL_DESCRIPTION,
    SHELL_TOOL_METADATA,
    SHELL_WORKSPACE,
    ShellArgs,
    ShellExecutor,
    ShellRunInput,
    create_shell_tool,
    execute_shell,
)
from .web_tools import WEB_TOOL_METADATA, create_web_tools

__all__ = [
    "AIS_TOOL_METADATA",
    "KNOWLEDGE_SEARCH_DESCRIPTION",
    "KNOWLEDGE_SEARCH_METADATA",
    "KNOWLEDGE_TOOL_METADATA",
    "MCP_SERVERS",
    "SHELL_DOMAIN_METADATA",
    "SHELL_TOOL_DESCRIPTION",
    "SHELL_TOOL_METADATA",
    "SHELL_WORKSPACE",
    "WEB_TOOL_METADATA",
    "KnowledgeSearchArgs",
    "KnowledgeSearchInput",
    "MCPToolAdapter",
    "RiskLevel",
    "ShellArgs",
    "ShellExecutor",
    "ShellRunInput",
    "ToolHandler",
    "ToolMetadata",
    "ToolPolicy",
    "ToolPolicyDecision",
    "ToolPolicyGuard",
    "ToolPolicyMiddleware",
    "ToolRegistry",
    "ToolSpec",
    "adapt_mcp_tool_to_langchain",
    "create_ais_tools",
    "create_knowledge_search_tool",
    "create_native_langchain_tools",
    "create_shell_tool",
    "create_web_tools",
    "execute_shell",
    "knowledge_search",
    "list_local_knowledge_documents",
    "mcp_lifespan",
    "mount_mcp_servers",
    "register_native_tools",
    "search_knowledge",
    "tool_sources",
    "wrap_untrusted_output",
]
