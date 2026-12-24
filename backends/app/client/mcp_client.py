"""Streamable HTTP MCP 客户端管理器：按需连接、并发限流、失败冷却与瞬态重试。"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Literal, Self

from mcp.client import Client

from ..common.exceptions import (
    AppError,
    ErrorCode,
    error_message,
    redact_secrets,
    truncate_error,
)
from ..config.settings import Settings

CONNECT_TIMEOUT_SECONDS = 15
TOOL_TIMEOUT_SECONDS = 120
MAX_CONCURRENT_CALLS_PER_SERVER = 4
MAX_QUEUE_SIZE = 64
RECONNECT_COOLDOWN_SECONDS = 30.0
WORKSPACE_SCOPE_HEADER = "X-Workspace-Scope"

ServerState = Literal["disconnected", "connecting", "connected", "failed"]


@asynccontextmanager
async def remote_transport(
    url: str, *, trust_env: bool = True, headers: dict[str, str] | None = None
) -> AsyncIterator[Any]:
    """为单个 MCP 服务建立 Streamable HTTP 传输通道。"""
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


def create_transport(
    entry: dict[str, Any], settings: Settings, *, extra_headers: dict[str, str] | None = None
) -> Any:
    """根据 mcp.json 单服务配置与 Settings 构造传输上下文。"""
    if "url" not in entry:
        raise ValueError("MCP 服务配置必须提供 HTTP url")
    url = str(entry["url"]).replace("{mcp_base_url}", settings.mcp_base_url.strip().rstrip("/"))
    headers = dict(extra_headers or {})
    if auth_env := str(entry.get("auth_env") or "").strip():
        token = os.environ.get(auth_env, "").strip()
        if not token:
            raise AppError(ErrorCode.CONFIG_ERROR, f"MCP 服务缺少认证环境变量：{auth_env}")
        headers["Authorization"] = f"Bearer {token}"
    return remote_transport(url, trust_env=bool(entry.get("trust_env", True)), headers=headers or None)


def _extract_text(result: Any) -> str:
    return "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")


async def _discover_server_tools(
    client: Any, server_name: str, entry: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    allowed = set(entry.get("allowed_tools") or ())
    readonly = set(entry.get("readonly_tools") or ())
    retry = set(entry.get("retry_tools") or ())
    category = entry.get("category")

    discovered: dict[str, dict[str, Any]] = {}
    cursor = None
    while True:
        page = await client.list_tools(cursor=cursor)
        for tool in page.tools:
            if tool.name in allowed:
                discovered[f"{server_name}__{tool.name}"] = {
                    "server": server_name,
                    "category": category,
                    "name": tool.name,
                    "description": tool.description or "",
                    "schema": tool.input_schema,
                    "read_only": tool.name in readonly,
                    "retry_safe": tool.name in retry,
                }
        if not page.next_cursor:
            break
        cursor = page.next_cursor
    return discovered


class MCPManager:
    """按需连接 MCP 服务、管理长连接工作协程与并发限流的客户端管理器。"""

    def __init__(self, *, settings: Settings | None = None, workspace_scope: str | None = None) -> None:
        self.settings = settings or Settings.load()
        self.config_path = Path(self.settings.mcp_config_path)
        self.workspace_scope = (workspace_scope or "").strip() or None
        self.tools: dict[str, dict[str, Any]] = {}
        self.workers: dict[str, tuple[asyncio.Task[None], asyncio.Queue[Any]]] = {}
        self.errors: dict[str, str] = {}
        self.servers: dict[str, dict[str, Any]] = {}
        self.states: dict[str, ServerState] = {}
        self._failed_at: dict[str, float] = {}

    async def __aenter__(self) -> Self:
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.servers = dict(raw.get("servers") or {})
        self.states = dict.fromkeys(self.servers, "disconnected")
        return self

    def _excluded_servers(self, exclude_servers: set[str] | None = None) -> set[str]:
        disabled = {n for n, e in self.servers.items() if e.get("disabled")} | self.settings.disabled_mcp_servers
        return disabled | set(exclude_servers) if exclude_servers else disabled

    def _should_connect(self, server_name: str, now: float) -> bool:
        state = self.states.get(server_name, "disconnected")
        if state == "connecting":
            return False
        if state == "connected":
            worker = self.workers.get(server_name)
            if worker and not worker[0].done():
                return False
            self.states[server_name] = "failed"
            self._failed_at.setdefault(server_name, now)
            return False
        if state == "failed":
            return (now - self._failed_at.get(server_name, 0.0)) >= RECONNECT_COOLDOWN_SECONDS
        return True

    async def ensure_tools(
        self,
        *,
        server_names: set[str] | None = None,
        exclude_servers: set[str] | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """并行连接尚未就绪且未被禁用的 MCP 服务，并刷新工具目录。"""
        excluded = self._excluded_servers(exclude_servers)
        now = time.monotonic()
        targets: list[tuple[str, dict[str, Any]]] = []
        for name, entry in self.servers.items():
            if (server_names is None or name in server_names) and name not in excluded and self._should_connect(name, now):
                self.states[name] = "connecting"
                targets.append((name, entry))
        if targets:
            await asyncio.gather(*(self._connect_server(n, e, on_event) for n, e in targets))

    async def _connect_server(
        self, server_name: str, entry: dict[str, Any], on_event: Callable[[dict[str, Any]], None] | None
    ) -> None:
        if on_event:
            on_event({"stage": "connecting_tools", "tool": server_name})

        worker: asyncio.Task[None] | None = None
        try:
            headers = {WORKSPACE_SCOPE_HEADER: self.workspace_scope} if self.workspace_scope else None
            transport = create_transport(entry, self.settings, extra_headers=headers)
            queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
            ready: asyncio.Future[dict[str, dict[str, Any]]] = asyncio.get_running_loop().create_future()
            ready.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
            worker = asyncio.create_task(self._serve(server_name, entry, transport, queue, ready), name=f"mcp-{server_name}")
            self.workers[server_name] = (worker, queue)
            discovered = await asyncio.wait_for(asyncio.shield(ready), timeout=CONNECT_TIMEOUT_SECONDS + 5)
        except Exception as exc:  # noqa: BLE001
            if worker and not worker.done():
                worker.cancel()
                with suppress(TimeoutError, BaseException):
                    await asyncio.wait_for(asyncio.gather(worker, return_exceptions=True), timeout=1.0)
            self.states[server_name] = "failed"
            self._failed_at[server_name] = time.monotonic()
            self.errors[server_name] = error_message(exc)
            if on_event:
                on_event({"stage": "tool_failed", "tool": server_name, "error": self.errors[server_name]})
            return

        for stale in [k for k, v in self.tools.items() if v["server"] == server_name]:
            del self.tools[stale]
        self.tools.update(discovered)
        self.states[server_name] = "connected"
        self.errors.pop(server_name, None)
        self._failed_at.pop(server_name, None)
        if on_event:
            on_event({"stage": "tool_connected", "tool": server_name})

    async def _serve(
        self,
        server_name: str,
        entry: dict[str, Any],
        transport: Any,
        queue: asyncio.Queue[Any],
        ready: asyncio.Future[dict[str, dict[str, Any]]],
    ) -> None:
        failure: Exception = AppError(ErrorCode.SERVICE_UNAVAILABLE, "MCP 服务连接已中断，请重试")
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_CALLS_PER_SERVER)
        in_flight: set[asyncio.Task[None]] = set()
        stopping = False

        async def run_call(client: Any, tool_name: str, args: dict[str, Any], fut: asyncio.Future[Any]) -> None:
            try:
                async with semaphore:
                    if fut.cancelled():
                        return
                    res = await client.call_tool(tool_name, args, read_timeout_seconds=TOOL_TIMEOUT_SECONDS)
            except asyncio.CancelledError:
                if not fut.done():
                    fut.set_exception(failure)
                raise
            except Exception as exc:  # noqa: BLE001
                if not fut.done():
                    fut.set_exception(exc)
            else:
                if not fut.done():
                    fut.set_result(res)

        try:
            async with Client(transport, read_timeout_seconds=CONNECT_TIMEOUT_SECONDS) as client:
                ready.set_result(await _discover_server_tools(client, server_name, entry))
                try:
                    while (req := await queue.get()) is not None:
                        tool_name, args, fut = req
                        if fut.cancelled():
                            continue
                        task = asyncio.create_task(run_call(client, tool_name, args, fut), name=f"mcp-{server_name}-{tool_name}")
                        in_flight.add(task)
                        task.add_done_callback(in_flight.discard)
                        fut.add_done_callback(lambda f, t=task: t.cancel() if f.cancelled() and not t.done() else None)
                    stopping = True
                finally:
                    if in_flight:
                        if not stopping:
                            for t in list(in_flight):
                                t.cancel()
                        await asyncio.gather(*in_flight, return_exceptions=True)
        except asyncio.CancelledError:
            stopping = True
            raise
        except BaseException as exc:  # noqa: BLE001
            failure = AppError(ErrorCode.SERVICE_UNAVAILABLE, f"MCP 服务异常中断：{error_message(exc)}")
            self.errors[server_name] = str(failure)
            self.states[server_name] = "failed"
            self._failed_at[server_name] = time.monotonic()
        finally:
            if self.workers.get(server_name, (None, None))[0] is asyncio.current_task():
                if stopping and self.states.get(server_name) != "failed":
                    self.states[server_name] = "disconnected"
                elif self.states.get(server_name) == "connected":
                    self.states[server_name] = "failed"
                    self._failed_at[server_name] = time.monotonic()
            if not ready.done():
                ready.set_exception(failure)
            while not queue.empty():
                req = queue.get_nowait()
                if req is not None and not req[2].done():
                    req[2].set_exception(failure)

    async def __aexit__(self, *exc: object) -> None:
        active: list[asyncio.Task[None]] = []
        for worker, queue in reversed(list(self.workers.values())):
            if worker.done():
                continue
            active.append(worker)
            if exc and exc[0] is not None:
                worker.cancel()
            else:
                try:
                    queue.put_nowait(None)
                except asyncio.QueueFull:
                    worker.cancel()
        if not active:
            return
        try:
            await asyncio.wait_for(asyncio.gather(*active, return_exceptions=True), timeout=3.0)
        except TimeoutError:
            for w in active:
                w.cancel()
            with suppress(TimeoutError):
                await asyncio.wait_for(asyncio.gather(*active, return_exceptions=True), timeout=1.0)

    async def _request(self, item: dict[str, Any], arguments: dict[str, Any]) -> Any:
        server = item["server"]
        worker, queue = self.workers[server]
        if worker.done():
            raise AppError(ErrorCode.SERVICE_UNAVAILABLE, self.errors.get(server, "MCP 服务连接已中断"))
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        try:
            queue.put_nowait((item["name"], arguments, fut))
        except asyncio.QueueFull as exc:
            raise AppError(ErrorCode.RATE_LIMITED, f"MCP 服务 {server} 请求队列已满，请稍后重试") from exc
        return await fut

    def catalog(self, *, exclude_servers: set[str] | None = None) -> list[dict[str, Any]]:
        excluded = self._excluded_servers(exclude_servers)
        return [
            {
                "name": full_name,
                "server": item["server"],
                "category": item["category"],
                "description": item["description"],
                "input_schema": item["schema"],
                "read_only": item["read_only"],
            }
            for full_name, item in self.tools.items()
            if item["server"] not in excluded
        ]

    async def call(
        self, name: str, arguments: dict[str, Any], *, exclude_servers: set[str] | None = None
    ) -> Any:
        """执行已授权的 MCP 工具调用（对非导出的可重试工具自动重试一次）。"""
        item = self.tools.get(name)
        if item is None or item["server"] in self._excluded_servers(exclude_servers):
            raise ValueError(f"工具不存在或未被允许：{name}")
        retry_safe = bool(item.get("retry_safe"))
        result = None
        for attempt in range(2):
            try:
                result = await asyncio.wait_for(self._request(item, arguments), timeout=TOOL_TIMEOUT_SECONDS)
                break
            except (TimeoutError, ConnectionError, OSError):
                if attempt or not retry_safe:
                    raise
                await asyncio.sleep(0.5)

        assert result is not None
        if result.is_error:
            raise AppError(
                ErrorCode.SERVICE_UNAVAILABLE,
                f"MCP 工具执行失败：{truncate_error(redact_secrets(_extract_text(result)))}",
            )
        if result.structured_content is not None:
            return result.structured_content
        content = _extract_text(result)
        try:
            return json.loads(content)
        except ValueError:
            return {"text": content}
