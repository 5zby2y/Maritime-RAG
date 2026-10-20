"""Configured MCP 2.x connections, tool discovery and schema validation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import PROJECT_ROOT

import asyncio
from contextlib import AsyncExitStack
import json
import os
import re
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters
from jsonschema import validate

TOOL_TIMEOUT_SECONDS = 120


def error_message(error):
    """Unwrap task groups without exposing credential-bearing URLs."""
    if isinstance(error, BaseExceptionGroup):
        return "；".join(dict.fromkeys(error_message(e) for e in error.exceptions))[:1000]
    if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return "连接或工具请求超时"
    if type(error).__name__ == "ConnectError":
        return "无法连接MCP服务，请检查网络、代理或服务状态"
    text = str(error) or type(error).__name__
    text = re.sub(r"https?://\S+", "[服务地址]", text)
    text = re.sub(r"(?i)(bearer\s+|api[_-]?key[=: ]+)[^\s,;]+", r"\1[已隐藏]", text)
    return f"{type(error).__name__}: {text}"[:1000]


class MCPTools:
    def __init__(self, config=PROJECT_ROOT / "config/mcp.json"):
        self.config = Path(config)
        self.tools = {}
        self.stack = AsyncExitStack()
        self.errors = {}

    async def __aenter__(self):
        try:
            settings = json.loads(self.config.read_text(encoding="utf-8"))
            for server_name, entry in settings["servers"].items():
                if entry.get("disabled"):
                    continue

                def expand(value):
                    return value.replace("{python}", sys.executable).replace(
                        "{project}", str(PROJECT_ROOT)
                    )

                if "url" in entry:
                    transport = expand(entry["url"])
                else:
                    transport = StdioServerParameters(
                        command=expand(entry["command"]),
                        args=[expand(a) for a in entry.get("args", [])],
                        cwd=str(PROJECT_ROOT),
                        env={**os.environ, "PYTHONIOENCODING": "utf-8", **entry.get("env", {})},
                    )
                candidate = AsyncExitStack()
                discovered = {}
                try:
                    client = await candidate.enter_async_context(
                        Client(transport, read_timeout_seconds=TOOL_TIMEOUT_SECONDS)
                    )
                    cursor = None
                    while True:
                        page = await client.list_tools(cursor=cursor)
                        for tool in page.tools:
                            if tool.name not in entry.get("allowed_tools", []):
                                continue
                            name = f"{server_name}__{tool.name}"
                            discovered[name] = {
                                "client": client,
                                "name": tool.name,
                                "description": tool.description or "",
                                "schema": tool.input_schema,
                                "retry_safe": tool.name in entry.get("retry_tools", []),
                            }
                        cursor = page.next_cursor
                        if not cursor:
                            break
                except BaseException as exc:
                    # Discovery has not transferred this connection to self.stack
                    # yet. Cancellation must still close its subprocess/transport.
                    try:
                        await candidate.aclose()
                    except Exception:
                        pass
                    if not isinstance(exc, Exception):
                        raise
                    self.errors[server_name] = error_message(exc)
                    continue
                self.stack.push_async_exit(candidate)
                self.tools.update(discovered)
            if not self.tools:
                raise RuntimeError(
                    "没有可用MCP工具："
                    + "；".join(name + "：" + message for name, message in self.errors.items())
                )
            return self
        except BaseException:
            await self.stack.aclose()
            raise

    async def __aexit__(self, *exc):
        try:
            await self.stack.aclose()
        except Exception as error:
            self.errors["cleanup"] = error_message(error)
            if exc[0] is not None:
                return False

    def catalog(self):
        return [
            {"name": name, "description": item["description"], "input_schema": item["schema"]}
            for name, item in self.tools.items()
        ]

    async def call(self, name, arguments):
        if name not in self.tools:
            raise ValueError("工具不存在或未被允许")
        item = self.tools[name]
        validate(arguments, item["schema"])
        for attempt in range(2):
            try:
                result = await asyncio.wait_for(
                    item["client"].call_tool(item["name"], arguments), timeout=TOOL_TIMEOUT_SECONDS
                )
                break
            except (TimeoutError, ConnectionError, OSError):
                if attempt or not item["retry_safe"]:
                    raise
                await asyncio.sleep(0.5)
        if result.is_error:
            raise RuntimeError(
                "MCP工具执行失败："
                + "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")[
                    :1000
                ]
            )
        if result.structured_content is not None:
            return result.structured_content
        content = "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")
        try:
            return json.loads(content)
        except ValueError:
            return {"text": content}
