"""Async PostgreSQL connection pool built on psycopg.AsyncConnection, LifoQueue, and Semaphore."""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, Self

from .db import DatabaseConfig

logger = logging.getLogger(__name__)


def _connection_errors() -> tuple[type[Exception], ...]:
    try:
        import psycopg

        return (psycopg.Error, OSError, RuntimeError, TimeoutError, ValueError)
    except ImportError:
        return (OSError, RuntimeError, TimeoutError, ValueError)


async def _close_connection(conn: Any) -> None:
    """Close a connection object safely whether `close()` is async or sync."""
    close_fn = getattr(conn, "close", None) or getattr(conn, "aclose", None)
    if close_fn is None:
        return
    try:
        result = close_fn()
        if inspect.isawaitable(result):
            await result
    except _connection_errors() as exc:
        logger.debug("关闭 PostgreSQL 连接时忽略异常：%s", exc)


def _is_connection_healthy(conn: Any) -> bool:
    if conn is None or getattr(conn, "closed", False):
        return False
    return not getattr(conn, "broken", False)


class AsyncPGPool:
    """Bounded async PostgreSQL connection pool with LIFO reuse and acquire timeout."""

    def __init__(
        self,
        *,
        connect_fn: Callable[[], Awaitable[Any]] | None = None,
        conninfo: str | None = None,
        connect_kwargs: dict[str, Any] | None = None,
        min_size: int = 1,
        max_size: int = 10,
        acquire_timeout: float = 10.0,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size 必须 >= 1")
        if min_size < 0 or min_size > max_size:
            raise ValueError("min_size 必须满足 0 <= min_size <= max_size")
        if acquire_timeout <= 0:
            raise ValueError("acquire_timeout 必须大于 0")
        if connect_fn is None and conninfo is None and not connect_kwargs:
            raise ValueError("必须提供 connect_fn、conninfo 或 connect_kwargs 之一")

        self._connect_fn = connect_fn
        self._conninfo = conninfo
        self._connect_kwargs = dict(connect_kwargs or {})
        self.min_size = int(min_size)
        self.max_size = int(max_size)
        self.acquire_timeout = float(acquire_timeout)

        self._idle: asyncio.LifoQueue[Any] = asyncio.LifoQueue(maxsize=self.max_size)
        self._semaphore = asyncio.Semaphore(self.max_size)
        self._in_use: dict[int, Any] = {}
        self._opened = False
        self._closed = False
        self._total_created = 0

    async def _create_connection(self) -> Any:
        if self._connect_fn is not None:
            conn = await self._connect_fn()
        else:
            try:
                import psycopg
            except ImportError as exc:
                raise RuntimeError("缺少 psycopg 依赖，请先安装 psycopg") from exc
            if self._conninfo is not None:
                conn = await psycopg.AsyncConnection.connect(
                    self._conninfo,
                    **self._connect_kwargs,
                )
            else:
                conn = await psycopg.AsyncConnection.connect(**self._connect_kwargs)
        self._total_created += 1
        return conn

    async def open(self) -> None:
        """Idempotently warm up `min_size` idle connections."""
        if self._closed:
            raise RuntimeError("PostgreSQL 连接池已关闭，无法重新打开")
        if self._opened:
            return
        self._opened = True
        warmed: list[Any] = []
        try:
            for _ in range(self.min_size):
                warmed.append(await self._create_connection())
        except BaseException:
            self._opened = False
            for conn in warmed:
                await _close_connection(conn)
            raise
        for conn in warmed:
            self._idle.put_nowait(conn)

    async def acquire(self, *, timeout: float | None = None) -> Any:
        """Borrow a healthy connection from the pool, waiting up to `timeout` seconds."""
        if self._closed:
            raise RuntimeError("PostgreSQL 连接池已关闭")
        effective_timeout = self.acquire_timeout if timeout is None else float(timeout)
        if effective_timeout <= 0:
            raise ValueError("timeout 必须大于 0")

        try:
            async with asyncio.timeout(effective_timeout):
                await self._semaphore.acquire()
        except TimeoutError as exc:
            raise TimeoutError(
                f"获取 PostgreSQL 连接超时（>{effective_timeout:.2f}s，max_size={self.max_size}）"
            ) from exc

        try:
            if self._closed:
                raise RuntimeError("PostgreSQL 连接池已关闭")

            conn = None
            while True:
                try:
                    candidate = self._idle.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if _is_connection_healthy(candidate):
                    conn = candidate
                    break
                await _close_connection(candidate)

            if conn is None:
                conn = await self._create_connection()

            self._in_use[id(conn)] = conn
            return conn
        except BaseException:
            self._semaphore.release()
            raise

    async def release(self, conn: Any) -> None:
        """Return a borrowed connection to the LIFO idle pool or close it if unhealthy/closed."""
        conn_id = id(conn)
        if conn_id not in self._in_use:
            return
        self._in_use.pop(conn_id, None)
        try:
            if self._closed or not _is_connection_healthy(conn):
                await _close_connection(conn)
            else:
                try:
                    self._idle.put_nowait(conn)
                except asyncio.QueueFull:
                    await _close_connection(conn)
        finally:
            self._semaphore.release()

    @asynccontextmanager
    async def connection(self, *, timeout: float | None = None):
        """Async context manager borrowing and cleanly returning a pooled connection."""
        conn = await self.acquire(timeout=timeout)
        try:
            yield conn
        except BaseException:
            rollback = getattr(conn, "rollback", None)
            if rollback is not None and _is_connection_healthy(conn):
                try:
                    res = rollback()
                    if inspect.isawaitable(res):
                        await res
                except _connection_errors():
                    await _close_connection(conn)
            raise
        finally:
            await self.release(conn)

    async def health_check(self) -> bool:
        """Execute a lightweight `SELECT 1` probe to verify pool & database connectivity."""
        if self._closed:
            return False
        try:
            async with self.connection() as conn:
                cursor_fn = getattr(conn, "cursor", None)
                if callable(cursor_fn):
                    ctx = cursor_fn()
                    if hasattr(ctx, "__aenter__"):
                        async with ctx as cur:
                            res = cur.execute("SELECT 1")
                            if inspect.isawaitable(res):
                                await res
                        return True
                execute_fn = getattr(conn, "execute", None)
                if callable(execute_fn):
                    res = execute_fn("SELECT 1")
                    if inspect.isawaitable(res):
                        await res
                    return True
                return _is_connection_healthy(conn)
        except _connection_errors() as exc:
            logger.warning("PostgreSQL 连接池健康检查失败：%s", exc)
            return False

    async def close(self) -> None:
        """Close all idle and tracked connections and prevent further acquisitions."""
        if self._closed:
            return
        self._closed = True

        to_close: list[Any] = []
        while True:
            try:
                to_close.append(self._idle.get_nowait())
            except asyncio.QueueEmpty:
                break
        to_close.extend(self._in_use.values())
        self._in_use.clear()

        for conn in to_close:
            await _close_connection(conn)

    def stats(self) -> dict[str, Any]:
        """Return a snapshot of pool utilization metrics."""
        return {
            "min_size": self.min_size,
            "max_size": self.max_size,
            "idle": self._idle.qsize(),
            "in_use": len(self._in_use),
            "total_created": self._total_created,
            "opened": self._opened,
            "closed": self._closed,
        }

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()


def create_pool_from_config(
    db_config: DatabaseConfig,
    *,
    min_size: int = 1,
    max_size: int = 10,
    acquire_timeout: float = 10.0,
) -> AsyncPGPool:
    """Create an `AsyncPGPool` bound to a `DatabaseConfig` instance."""
    return AsyncPGPool(
        connect_kwargs={
            "host": db_config.host,
            "port": db_config.port,
            "dbname": db_config.dbname,
            "user": db_config.user,
            "password": db_config.password,
            "connect_timeout": db_config.connect_timeout,
            "application_name": "maritime-rag",
        },
        min_size=min_size,
        max_size=max_size,
        acquire_timeout=acquire_timeout,
    )


__all__ = [
    "AsyncPGPool",
    "create_pool_from_config",
]
