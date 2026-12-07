"""Streamable HTTP MCP transport creation and isolated per-server connection management."""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

from mcp.client import Client

from ..core.config import (
    CONFIG_DIR,
    disabled_mcp_servers,
    read_settings,
)
from ..core.exceptions import error_message

CONNECT_TIMEOUT_SECONDS = 15
TOOL_TIMEOUT_SECONDS = 120


@asynccontextmanager
async def remote_transport(url, *, trust_env=True, headers=None):
    """Configure this service's proxy use without changing process settings."""
    import httpx2
    from mcp.client.streamable_http import streamable_http_client

    async with (
        httpx2.AsyncClient(
            trust_env=trust_env,
            headers=headers,
            timeout=httpx2.Timeout(CONNECT_TIMEOUT_SECONDS, read=TOOL_TIMEOUT_SECONDS),
        ) as http_client,
        streamable_http_client(url, http_client=http_client) as streams,
    ):
        yield streams


def create_transport(entry, environment):
    if "url" not in entry:
        raise ValueError("MCP 服务配置必须提供 HTTP url")
    mcp_base = environment.get("MCP_BASE_URL", "http://127.0.0.1:8000/mcp").rstrip("/")
    url = entry["url"].replace("{mcp_base_url}", mcp_base)
    headers = {}
    auth_env = entry.get("auth_env")
    if auth_env:
        token = environment.get(auth_env, "").strip()
        if token:
            headers["Authorization"] = "Bearer " + token
    return remote_transport(
        url,
        trust_env=bool(entry.get("trust_env", True)),
        headers=headers,
    )


class MCPManager:
    def __init__(self, config=CONFIG_DIR / "mcp.json"):
        self.config = Path(config)
        self.tools = {}
        self.workers = {}
        self.errors = {}
        self.servers = {}
        self.attempted = set()
        self.environment = {}

    async def __aenter__(self):
        settings = json.loads(self.config.read_text(encoding="utf-8"))
        self.servers = settings["servers"]
        self.environment = read_settings()
        return self

    async def ensure_tools(
        self, suffixes=None, *, exclude_servers=None, on_event=None
    ):
        """Connect only servers advertising tools needed by this answer."""
        excluded = set(exclude_servers or ()) | disabled_mcp_servers()
        for server_name, entry in self.servers.items():
            if (
                entry.get("disabled")
                or server_name in excluded
                or server_name in self.attempted
            ):
                continue
            if suffixes is not None and not any(
                suffix.removeprefix("__") in entry.get("allowed_tools", [])
                for suffix in suffixes
            ):
                continue
            self.attempted.add(server_name)
            if on_event:
                on_event({"stage": "connecting_tools", "tool": server_name})

            transport = create_transport(entry, self.environment)
            queue = asyncio.Queue()
            ready = asyncio.get_running_loop().create_future()
            ready.add_done_callback(
                lambda done: done.exception() if not done.cancelled() else None
            )
            worker = asyncio.create_task(
                self._serve(server_name, entry, transport, queue, ready),
                name=f"mcp-{server_name}",
            )
            self.workers[server_name] = (worker, queue)
            try:
                discovered = await asyncio.wait_for(
                    asyncio.shield(ready), timeout=CONNECT_TIMEOUT_SECONDS + 5
                )
            except Exception as exc:
                if not worker.done():
                    worker.cancel()
                self.errors[server_name] = error_message(exc)
                if on_event:
                    on_event(
                        {
                            "stage": "tool_failed",
                            "tool": server_name,
                            "error": self.errors[server_name],
                        }
                    )
                continue
            self.tools.update(discovered)
            if on_event:
                on_event({"stage": "tool_connected", "tool": server_name})

    async def _serve(self, server_name, entry, transport, queue, ready):
        pending = None
        failure = RuntimeError("MCP服务连接已中断，请重试")
        try:
            async with Client(
                transport, read_timeout_seconds=CONNECT_TIMEOUT_SECONDS
            ) as client:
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
        except asyncio.CancelledError:
            raise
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
        for worker, queue in reversed(list(self.workers.values())):
            if worker.done():
                continue
            if exc[0] is not None:
                worker.cancel()
            else:
                queue.put_nowait(None)
            try:
                await asyncio.wait_for(
                    asyncio.gather(worker, return_exceptions=True), timeout=3.0
                )
            except TimeoutError:
                worker.cancel()
                try:
                    await asyncio.wait_for(
                        asyncio.gather(worker, return_exceptions=True), timeout=1.0
                    )
                except TimeoutError:
                    pass

    async def _request(self, item, arguments):
        worker, queue = self.workers[item["server"]]
        if worker.done():
            raise RuntimeError(self.errors.get(item["server"], "MCP服务连接已中断"))
        response = asyncio.get_running_loop().create_future()
        queue.put_nowait((item["name"], arguments, response))
        return await response

    def catalog(self):
        return [
            {
                "name": name,
                "description": item["description"],
                "input_schema": item["schema"],
            }
            for name, item in self.tools.items()
        ]

    async def call(self, name, arguments):
        if name not in self.tools:
            raise ValueError("工具不存在或未被允许")
        item = self.tools[name]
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
                + "\n".join(
                    c.text for c in result.content if getattr(c, "type", None) == "text"
                )[:1000]
            )
        if result.structured_content is not None:
            return result.structured_content
        content = "\n".join(
            c.text for c in result.content if getattr(c, "type", None) == "text"
        )
        try:
            return json.loads(content)
        except ValueError:
            return {"text": content}
