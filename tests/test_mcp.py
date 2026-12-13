"""Offline checks for independent MCP connections and request failures."""

import asyncio
from types import SimpleNamespace

import pytest

from backend.app.tools import mcp_client


class Client:
    def __init__(self, transport, **_kwargs):
        self.name = transport

    async def __aenter__(self):
        if self.name == "unavailable":
            raise ConnectionError("offline")
        return self

    async def __aexit__(self, *_args):
        pass

    async def list_tools(self, **_kwargs):
        tool = SimpleNamespace(name="lookup", description="lookup", input_schema={})
        return SimpleNamespace(tools=[tool], next_cursor=None)

    async def call_tool(self, name, arguments, **_kwargs):
        if arguments.get("fail"):
            raise ValueError("bad input")
        content = [SimpleNamespace(type="text", text='{"ok":true}')]
        return SimpleNamespace(
            is_error=arguments.get("error"),
            structured_content=arguments.get("result"),
            content=content,
        )


def test_mcp_failures_are_isolated_and_connections_cleaned_up(tmp_path, monkeypatch):
    path = tmp_path / "mcp.json"
    path.write_text(
        '{"servers":{"a":{"url":"unavailable","allowed_tools":["lookup"]},'
        '"b":{"url":"available","allowed_tools":["lookup"]}}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(mcp_client, "read_settings", dict)
    monkeypatch.setattr(mcp_client, "disabled_mcp_servers", set)
    monkeypatch.setattr(mcp_client, "create_transport", lambda entry, _: entry["url"])
    monkeypatch.setattr(mcp_client, "Client", Client)

    async def run():
        async with mcp_client.MCPManager(path) as manager:
            await manager.ensure_tools()
            assert "offline" in manager.errors["a"]
            assert list(manager.tools) == ["b__lookup"]
            with pytest.raises(ValueError, match="bad input"):
                await manager.call("b__lookup", {"fail": True})
            with pytest.raises(RuntimeError, match="MCP工具执行失败"):
                await manager.call("b__lookup", {"error": True})
            assert await manager.call("b__lookup", {}) == {"ok": True}
            result = {"rows": [1, 2]}
            assert await manager.call("b__lookup", {"result": result}) == result
        assert all(worker.done() for worker, _ in manager.workers.values())

    asyncio.run(run())
