"""Mount persistent Streamable HTTP MCP servers onto the main FastAPI application."""

from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI

from . import ais_mcp, deepseek_mcp

MCP_SERVERS = {
    "ais": ais_mcp.server,
    "deepseek": deepseek_mcp.server,
}


def mount_mcp_servers(api: FastAPI, prefix: str = "/mcp") -> list:
    """Mount all Streamable HTTP MCP apps on a FastAPI app and return their servers."""
    base = prefix.rstrip("/")
    mounted = []
    for name, server in MCP_SERVERS.items():
        sub_app = server.streamable_http_app(
            streamable_http_path="/",
            json_response=True,
            stateless_http=True,
        )
        api.mount(f"{base}/{name}", sub_app, name=f"mcp-{name}")
        mounted.append(server)
    return mounted


@asynccontextmanager
async def mcp_lifespan(servers: list):
    """Run Streamable HTTP session managers for the lifetime of the host process."""
    async with AsyncExitStack() as stack:
        for server in servers:
            await stack.enter_async_context(server.session_manager.run())
        yield
