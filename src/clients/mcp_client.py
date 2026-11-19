"""Configured MCP 2.x connections, tool discovery and schema validation."""

import sys
from pathlib import Path

from src.core.paths import PROJECT_ROOT
from src.core.errors import error_message

import asyncio
from contextlib import asynccontextmanager
import json
import os
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters
from jsonschema import validate

CONNECT_TIMEOUT_SECONDS = 15
TOOL_TIMEOUT_SECONDS = 120


@asynccontextmanager
async def remote_transport(url, *, trust_env):
    """Configure this service's proxy use without changing process settings."""
    import httpx2
    from mcp.client.streamable_http import streamable_http_client

    async with httpx2.AsyncClient(
        trust_env=trust_env,
        timeout=httpx2.Timeout(CONNECT_TIMEOUT_SECONDS, read=TOOL_TIMEOUT_SECONDS),
    ) as http_client:
        async with streamable_http_client(url, http_client=http_client) as streams:
            yield streams


class MCPTools:
    def __init__(self, config=PROJECT_ROOT / "config/mcp.json"):
        self.config = Path(config)
        self.tools = {}
        self.workers = {}
        self.errors = {}
        self.servers = {}
        self.attempted = set()

    async def __aenter__(self):
        settings = json.loads(self.config.read_text(encoding="utf-8"))
        self.servers = settings["servers"]
        return self

    async def ensure_tools(self, suffixes=None, *, on_event=None):
        """Connect only servers advertising tools needed by this answer.

        Reuse discoveries within this context; failed services are attempted
        once, and do not prevent unrelated model/local answers.
        """
        for server_name, entry in self.servers.items():
            if entry.get("disabled") or server_name in self.attempted:
                continue
            if suffixes is not None and not any(
                suffix.removeprefix("__") in entry.get("allowed_tools", [])
                for suffix in suffixes
            ):
                continue
            self.attempted.add(server_name)
            if on_event:
                on_event({"stage": "connecting_tools", "tool": server_name})

            def expand(value):
                return value.replace("{python}", sys.executable).replace(
                    "{project}", str(PROJECT_ROOT)
                )

            if "url" in entry:
                transport = expand(entry["url"])
                if "trust_env" in entry:
                    if type(entry["trust_env"]) is not bool:
                        raise ValueError("MCP服务的 trust_env 必须为 true 或 false")
                    transport = remote_transport(transport, trust_env=entry["trust_env"])
            else:
                transport = StdioServerParameters(
                    command=expand(entry["command"]),
                    args=[expand(a) for a in entry.get("args", [])],
                    cwd=str(PROJECT_ROOT),
                    env={**os.environ, "PYTHONIOENCODING": "utf-8", **entry.get("env", {})},
                )
            queue = asyncio.Queue()
            ready = asyncio.get_running_loop().create_future()
            # The answer may be cancelled while discovery is still unwinding.
            ready.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
            worker = asyncio.create_task(
                self._serve(server_name, entry, transport, queue, ready),
                name=f"mcp-{server_name}",
            )
            self.workers[server_name] = (worker, queue)
            try:
                discovered = await asyncio.shield(ready)
            except Exception as exc:
                self.errors[server_name] = error_message(exc)
                if on_event:
                    on_event({"stage": "tool_failed", "tool": server_name, "error": self.errors[server_name]})
                continue
            self.tools.update(discovered)
            if on_event:
                on_event({"stage": "tool_connected", "tool": server_name})

    async def _serve(self, server_name, entry, transport, queue, ready):
        """Own a transport's task groups in a dedicated task.

        An MCP background-task failure can cancel the task owning its context.
        Keep that cancellation away from the answer task and other services.
        """
        pending = None
        failure = RuntimeError("MCP服务连接已中断，请重试")
        try:
            async with Client(transport, read_timeout_seconds=CONNECT_TIMEOUT_SECONDS) as client:
                discovered = {}
                cursor = None
                while True:
                    page = await client.list_tools(cursor=cursor)
                    for tool in page.tools:
                        if tool.name in entry.get("allowed_tools", []):
                            discovered[f"{server_name}__{tool.name}"] = {
                                "server": server_name,
                                "name": tool.name,
                                "description": tool.description or "",
                                "schema": tool.input_schema,
                                "retry_safe": tool.name in entry.get("retry_tools", []),
                            }
                    cursor = page.next_cursor
                    if not cursor:
                        break
                ready.set_result(discovered)
                while True:
                    request = await queue.get()
                    if request is None:
                        break
                    name, arguments, pending = request
                    if pending.cancelled():
                        pending = None
                        continue
                    try:
                        result = await client.call_tool(
                            name, arguments, read_timeout_seconds=TOOL_TIMEOUT_SECONDS
                        )
                    except Exception as exc:
                        if not pending.done():
                            pending.set_exception(exc)
                    else:
                        if not pending.done():
                            pending.set_result(result)
                    pending = None
        except BaseException as exc:
            failure = RuntimeError("MCP服务异常中断：" + error_message(exc))
            self.errors[server_name] = str(failure)
        finally:
            if not ready.done():
                ready.set_exception(failure)
            if pending is not None and not pending.done():
                pending.set_exception(failure)
            while not queue.empty():
                request = queue.get_nowait()
                if request is not None and not request[2].done():
                    request[2].set_exception(failure)

    async def __aexit__(self, *exc):
        # Stop each transport in the same task that entered its context. Cancel
        # pending work when the user stops; otherwise allow orderly shutdown.
        for worker, queue in reversed(list(self.workers.values())):
            if worker.done():
                continue
            if exc[0] is not None:
                worker.cancel()
            else:
                queue.put_nowait(None)
            await asyncio.gather(worker, return_exceptions=True)

    async def _request(self, item, arguments):
        worker, queue = self.workers[item["server"]]
        if worker.done():
            raise RuntimeError(self.errors.get(item["server"], "MCP服务连接已中断"))
        response = asyncio.get_running_loop().create_future()
        queue.put_nowait((item["name"], arguments, response))
        return await response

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
                    self._request(item, arguments), timeout=TOOL_TIMEOUT_SECONDS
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
