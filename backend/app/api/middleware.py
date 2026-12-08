"""HTTP middleware for TraceID, trusted-proxy same-origin protection, JWT auth, and rate limiting."""

from __future__ import annotations

import math
import os
import re
import threading
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..core.security import TrustedProxyConfig, authenticate_request

_TRACE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
DEFAULT_EXEMPT_PATHS: frozenset[str] = frozenset({"/api/health"})


def check_same_origin(
    origin: str,
    request: Request,
    *,
    trusted_proxies: TrustedProxyConfig | None = None,
) -> bool:
    """Verify whether `Origin` matches the request's external origin safely.

    Only honors `X-Forwarded-Host` and `X-Forwarded-Proto` when `request.client.host`
    falls within `trusted_proxies` (or `MARITIME_TRUSTED_PROXIES`).
    """
    parsed = urlsplit(origin)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False

    proxy_config = (
        trusted_proxies
        if trusted_proxies is not None
        else TrustedProxyConfig.from_env(os.environ.get("MARITIME_TRUSTED_PROXIES", ""))
    )
    client_host = request.client.host if request.client else None
    host_header = request.headers.get("host") or request.url.netloc
    expected_host, expected_proto = proxy_config.resolve_host_and_proto(
        request.headers,
        request.url.scheme,
        host_header,
        client_host,
    )
    if not expected_host:
        return origin == str(request.base_url).rstrip("/")

    if parsed.netloc.lower() != expected_host:
        return False
    return parsed.scheme.lower() == expected_proto or (
        expected_proto == "http" and parsed.scheme.lower() == "https"
    )


def _is_same_origin(
    origin: str,
    request: Request,
    *,
    trusted_proxies: TrustedProxyConfig | None = None,
) -> bool:
    """Backward-compatible alias for `check_same_origin`."""
    return check_same_origin(origin, request, trusted_proxies=trusted_proxies)


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


class RateLimiter:
    """Lightweight in-memory token-bucket rate limiter keyed by (tenant_id, client_ip)."""

    def __init__(
        self,
        *,
        rate_per_minute: float = 120.0,
        burst: int = 30,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate_per_minute <= 0:
            raise ValueError("rate_per_minute 必须大于 0")
        if burst <= 0:
            raise ValueError("burst 必须大于 0")
        self.rate_per_second = float(rate_per_minute) / 60.0
        self.burst = float(burst)
        self.max_keys = max(1, int(max_keys))
        self._clock = clock
        self._buckets: dict[tuple[str, str], _Bucket] = {}
        self._lock = threading.Lock()

    def _normalize_key(self, key: tuple[str, str] | str) -> tuple[str, str]:
        if isinstance(key, tuple) and len(key) == 2:
            return (str(key[0]), str(key[1]))
        return ("default", str(key))

    def _evict_if_needed(self) -> None:
        if len(self._buckets) < self.max_keys:
            return
        # Drop the oldest 10% of entries to keep memory bounded.
        evict_count = max(1, len(self._buckets) // 10)
        oldest = sorted(self._buckets.items(), key=lambda item: item[1].updated_at)[:evict_count]
        for k, _ in oldest:
            self._buckets.pop(k, None)

    def allow(
        self,
        key: tuple[str, str] | str,
        *,
        cost: float = 1.0,
    ) -> tuple[bool, float]:
        """Consume `cost` tokens for `key`. Returns `(allowed, retry_after_seconds)`."""
        norm_key = self._normalize_key(key)
        now = self._clock()
        with self._lock:
            bucket = self._buckets.get(norm_key)
            if bucket is None:
                self._evict_if_needed()
                bucket = _Bucket(tokens=self.burst, updated_at=now)
                self._buckets[norm_key] = bucket
            else:
                elapsed = max(0.0, now - bucket.updated_at)
                bucket.tokens = min(self.burst, bucket.tokens + elapsed * self.rate_per_second)
                bucket.updated_at = now

            if bucket.tokens >= cost:
                bucket.tokens -= cost
                return True, 0.0

            deficit = cost - bucket.tokens
            retry_after = deficit / self.rate_per_second
            return False, retry_after

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


def _resolve_trace_id(request: Request) -> str:
    incoming = (request.headers.get("x-trace-id") or "").strip()
    if incoming and _TRACE_ID_RE.fullmatch(incoming):
        return incoming
    return uuid4().hex


class EnterpriseSecurityMiddleware:
    """ASGI middleware injecting X-Trace-ID, RequestPrincipal auth, and token-bucket rate limiting."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        auth_mode: str | None = None,
        jwt_secret: str | None = None,
        jwt_algorithms: tuple[str, ...] = ("HS256",),
        trusted_proxies: TrustedProxyConfig | None = None,
        rate_limiter: RateLimiter | None = None,
        exempt_paths: Collection[str] = DEFAULT_EXEMPT_PATHS,
    ) -> None:
        self.app = app
        self._auth_mode = auth_mode
        self._jwt_secret = jwt_secret
        self._jwt_algorithms = jwt_algorithms
        self._trusted_proxies = trusted_proxies
        self._rate_limiter = rate_limiter
        self._exempt_paths = frozenset(exempt_paths)

    def _effective_auth_mode(self) -> str:
        if self._auth_mode is not None:
            return self._auth_mode
        return os.environ.get("MARITIME_AUTH_MODE", "local_dev")

    def _effective_jwt_secret(self) -> str:
        if self._jwt_secret is not None:
            return self._jwt_secret
        return os.environ.get("MARITIME_JWT_SECRET", "")

    def _effective_trusted_proxies(self) -> TrustedProxyConfig:
        if self._trusted_proxies is not None:
            return self._trusted_proxies
        return TrustedProxyConfig.from_env(os.environ.get("MARITIME_TRUSTED_PROXIES", ""))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request = Request(scope)
        trace_id = _resolve_trace_id(request)
        state: dict[str, Any] = scope.setdefault("state", {})
        state["trace_id"] = trace_id

        path = request.url.path
        is_protected_api = path.startswith("/api/") and path not in self._exempt_paths
        auth_mode = self._effective_auth_mode()
        jwt_secret = self._effective_jwt_secret()

        principal = None
        try:
            principal = authenticate_request(
                request.headers,
                auth_mode=auth_mode,
                jwt_secret=jwt_secret,
                jwt_algorithms=self._jwt_algorithms,
            )
            state["principal"] = principal
        except PermissionError as exc:
            if is_protected_api:
                response = JSONResponse(
                    {"code": 401, "error": str(exc)},
                    status_code=401,
                    headers={"X-Trace-ID": trace_id},
                )
                await response(scope, receive, send)
                return
            state["principal"] = None

        if self._rate_limiter is not None and is_protected_api:
            proxy_config = self._effective_trusted_proxies()
            client_host = request.client.host if request.client else None
            client_ip = proxy_config.resolve_client_ip(request.headers, client_host)
            tenant_id = principal.tenant_id if principal is not None else "anonymous"
            allowed, retry_after = self._rate_limiter.allow((tenant_id, client_ip))
            if not allowed:
                retry_header = str(max(1, math.ceil(retry_after)))
                response = JSONResponse(
                    {"code": 429, "error": "请求过于频繁，请稍后重试"},
                    status_code=429,
                    headers={
                        "X-Trace-ID": trace_id,
                        "Retry-After": retry_header,
                    },
                )
                await response(scope, receive, send)
                return

        async def send_with_trace(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers = list(message.get("headers", ()))
                has_trace = any(k.lower() == b"x-trace-id" for k, _ in raw_headers)
                if not has_trace:
                    raw_headers.append((b"x-trace-id", trace_id.encode("latin-1")))
                message["headers"] = raw_headers
            await send(message)

        await self.app(scope, receive, send_with_trace)


def install_browser_boundary(
    api,
    allowed: list[str],
    *,
    trusted_proxies: TrustedProxyConfig | None = None,
) -> None:
    """Install browser Origin check for mutating requests and default API Cache-Control."""

    @api.middleware("http")
    async def local_browser_boundary(request: Request, call_next):
        origin = request.headers.get("origin")
        if (
            request.method in _MUTATING_METHODS
            and origin
            and origin not in allowed
            and not check_same_origin(origin, request, trusted_proxies=trusted_proxies)
        ):
            return JSONResponse({"error": "此页面来源未获允许"}, status_code=403)
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response


def install_security_middlewares(
    api,
    *,
    allowed_origins: list[str] | None = None,
    trusted_proxies: TrustedProxyConfig | None = None,
    auth_mode: str | None = None,
    jwt_secret: str | None = None,
    jwt_algorithms: tuple[str, ...] = ("HS256",),
    rate_limiter: RateLimiter | None = None,
    exempt_paths: Collection[str] = DEFAULT_EXEMPT_PATHS,
) -> None:
    """Register both browser-origin boundary and enterprise TraceID/Auth/RateLimit middlewares."""
    if allowed_origins is not None:
        install_browser_boundary(api, allowed_origins, trusted_proxies=trusted_proxies)
    api.add_middleware(
        EnterpriseSecurityMiddleware,
        auth_mode=auth_mode,
        jwt_secret=jwt_secret,
        jwt_algorithms=jwt_algorithms,
        trusted_proxies=trusted_proxies,
        rate_limiter=rate_limiter,
        exempt_paths=exempt_paths,
    )


__all__ = [
    "DEFAULT_EXEMPT_PATHS",
    "EnterpriseSecurityMiddleware",
    "RateLimiter",
    "_is_same_origin",
    "check_same_origin",
    "install_browser_boundary",
    "install_security_middlewares",
]
