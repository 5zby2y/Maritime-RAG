"""Process-level bounded-concurrency MCP connection pool with decoupled queue vs. exec timeouts."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any


class MCPPoolError(RuntimeError):
    """Base error raised by MCPConnectionPool."""


class MCPQueueTimeoutError(MCPPoolError, TimeoutError):
    """Raised when waiting for an available per-service concurrency slot exceeds `queue_timeout_s`."""


class MCPExecTimeoutError(MCPPoolError, TimeoutError):
    """Raised when actual tool execution after acquiring a slot exceeds `exec_timeout_s`."""


@dataclass
class _ServiceMetrics:
    calls: int = 0
    errors: int = 0
    queue_timeouts: int = 0
    exec_timeouts: int = 0
    in_flight: int = 0
    total_queue_wait_ms: float = 0.0
    last_queue_wait_ms: float = 0.0
    max_queue_wait_ms: float = 0.0
    total_exec_ms: float = 0.0
    last_exec_ms: float = 0.0
    max_exec_ms: float = 0.0
    exec_samples: int = 0
    queue_samples: int = 0

    def record_queue_wait(self, wait_ms: float) -> None:
        self.queue_samples += 1
        self.total_queue_wait_ms += wait_ms
        self.last_queue_wait_ms = wait_ms
        self.max_queue_wait_ms = max(self.max_queue_wait_ms, wait_ms)

    def record_exec(self, exec_ms: float) -> None:
        self.exec_samples += 1
        self.total_exec_ms += exec_ms
        self.last_exec_ms = exec_ms
        self.max_exec_ms = max(self.max_exec_ms, exec_ms)

    def snapshot(self, max_concurrency: int) -> dict[str, Any]:
        avg_queue = (
            self.total_queue_wait_ms / self.queue_samples if self.queue_samples else 0.0
        )
        avg_exec = self.total_exec_ms / self.exec_samples if self.exec_samples else 0.0
        return {
            "max_concurrency": max_concurrency,
            "in_flight": self.in_flight,
            "calls": self.calls,
            "errors": self.errors,
            "queue_timeouts": self.queue_timeouts,
            "exec_timeouts": self.exec_timeouts,
            "queue_wait_ms": round(avg_queue, 3),
            "exec_ms": round(avg_exec, 3),
            "last_queue_wait_ms": round(self.last_queue_wait_ms, 3),
            "last_exec_ms": round(self.last_exec_ms, 3),
            "max_queue_wait_ms": round(self.max_queue_wait_ms, 3),
            "max_exec_ms": round(self.max_exec_ms, 3),
            "total_queue_wait_ms": round(self.total_queue_wait_ms, 3),
            "total_exec_ms": round(self.total_exec_ms, 3),
        }


@dataclass
class _ServiceSlot:
    name: str
    handler: Any
    max_concurrency: int
    semaphore: asyncio.Semaphore = field(init=False)
    metrics: _ServiceMetrics = field(default_factory=_ServiceMetrics)

    def __post_init__(self) -> None:
        self.semaphore = asyncio.Semaphore(self.max_concurrency)


class MCPConnectionPool:
    """Long-lived per-service bounded-concurrency MCP pool with separate queue and execution timers."""

    def __init__(self, *, default_max_concurrency: int = 4) -> None:
        if default_max_concurrency < 1:
            raise ValueError("default_max_concurrency 必须 >= 1")
        self.default_max_concurrency = int(default_max_concurrency)
        self._services: dict[str, _ServiceSlot] = {}
        self._closed = False

    def register_service(
        self,
        service: str,
        handler: Callable[[str, dict[str, Any]], Awaitable[Any]] | Any,
        *,
        max_concurrency: int | None = None,
    ) -> None:
        """Register an MCP service handler or persistent client with its own concurrency semaphore."""
        if self._closed:
            raise MCPPoolError("MCP 连接池已关闭，无法注册新服务")
        name = str(service or "").strip()
        if not name:
            raise ValueError("MCP 服务名称不能为空")
        limit = self.default_max_concurrency if max_concurrency is None else int(max_concurrency)
        if limit < 1:
            raise ValueError("max_concurrency 必须 >= 1")
        if not callable(handler) and not callable(getattr(handler, "call_tool", None)):
            raise TypeError("handler 必须是异步可调用对象或提供 call_tool 方法的客户端对象")
        self._services[name] = _ServiceSlot(
            name=name,
            handler=handler,
            max_concurrency=limit,
        )

    def has_service(self, service: str) -> bool:
        return service in self._services

    async def _invoke(
        self,
        handler: Any,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> Any:
        if callable(getattr(handler, "call_tool", None)) and not inspect.isfunction(handler):
            res = handler.call_tool(tool_name, arguments)
        else:
            res = handler(tool_name, arguments)
        if inspect.isawaitable(res):
            return await res
        return res

    async def call_tool(
        self,
        service: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        queue_timeout_s: float = 15.0,
        exec_timeout_s: float = 60.0,
    ) -> Any:
        """Invoke a tool on `service` with strictly decoupled queue-wait and execution timeouts."""
        if self._closed:
            raise MCPPoolError("MCP 连接池已关闭")
        slot = self._services.get(service)
        if slot is None:
            raise KeyError(f"未注册的 MCP 服务：{service!r}")
        if queue_timeout_s <= 0:
            raise ValueError("queue_timeout_s 必须大于 0")
        if exec_timeout_s <= 0:
            raise ValueError("exec_timeout_s 必须大于 0")

        # Phase 1: Bounded wait for per-service concurrency slot.
        wait_started = time.perf_counter()
        acquired = False
        try:
            async with asyncio.timeout(queue_timeout_s):
                await slot.semaphore.acquire()
                acquired = True
        except TimeoutError as exc:
            wait_ms = (time.perf_counter() - wait_started) * 1000.0
            slot.metrics.record_queue_wait(wait_ms)
            slot.metrics.queue_timeouts += 1
            raise MCPQueueTimeoutError(
                f"MCP 服务 {service!r} 并发排队超时（>{queue_timeout_s:.3f}s，max_concurrency={slot.max_concurrency}）"
            ) from exc

        wait_ms = (time.perf_counter() - wait_started) * 1000.0
        slot.metrics.record_queue_wait(wait_ms)

        # Phase 2: Execution timer starts ONLY AFTER the concurrency slot is acquired.
        slot.metrics.calls += 1
        slot.metrics.in_flight += 1
        exec_started = time.perf_counter()
        try:
            async with asyncio.timeout(exec_timeout_s):
                result = await self._invoke(slot.handler, tool_name, dict(arguments or {}))
            exec_ms = (time.perf_counter() - exec_started) * 1000.0
            slot.metrics.record_exec(exec_ms)
            return result
        except TimeoutError as exc:
            exec_ms = (time.perf_counter() - exec_started) * 1000.0
            slot.metrics.record_exec(exec_ms)
            slot.metrics.exec_timeouts += 1
            raise MCPExecTimeoutError(
                f"MCP 服务 {service!r} 工具 {tool_name!r} 执行超时（>{exec_timeout_s:.3f}s）"
            ) from exc
        except Exception:
            exec_ms = (time.perf_counter() - exec_started) * 1000.0
            slot.metrics.record_exec(exec_ms)
            slot.metrics.errors += 1
            raise
        finally:
            slot.metrics.in_flight -= 1
            if acquired:
                slot.semaphore.release()

    def stats(self, service: str | None = None) -> dict[str, Any]:
        """Return per-service latency, concurrency, and timeout statistics."""
        if service is not None:
            slot = self._services.get(service)
            if slot is None:
                raise KeyError(f"未注册的 MCP 服务：{service!r}")
            return slot.metrics.snapshot(slot.max_concurrency)
        return {
            name: slot.metrics.snapshot(slot.max_concurrency)
            for name, slot in self._services.items()
        }

    async def close(self) -> None:
        """Close any registered persistent clients and prevent new invocations."""
        if self._closed:
            return
        self._closed = True
        for slot in self._services.values():
            close_fn = getattr(slot.handler, "aclose", None) or getattr(slot.handler, "close", None)
            if callable(close_fn):
                res = close_fn()
                if inspect.isawaitable(res):
                    await res


__all__ = [
    "MCPConnectionPool",
    "MCPExecTimeoutError",
    "MCPPoolError",
    "MCPQueueTimeoutError",
]
