"""Enterprise security, settings, middleware, immutable blob store, PG pool, sandbox, and MCP pool tests."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Self

import jwt
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from backend.app.api import knowledge_router
from backend.app.api.middleware import (
    EnterpriseSecurityMiddleware,
    RateLimiter,
    check_same_origin,
    install_browser_boundary,
    install_security_middlewares,
)
from backend.app.core.security import (
    RequestPrincipal,
    Role,
    ToolRiskLevel,
    TrustedProxyConfig,
    authenticate_request,
    decode_jwt_principal,
)
from backend.app.core.settings import (
    MaritimeSettings,
    get_settings,
    reset_settings_cache,
)
from backend.app.infra.blob_storage import ImmutableBlobStore, TaskArtifactStore
from backend.app.infra.db import DatabaseConfig
from backend.app.infra.mcp_pool import (
    MCPConnectionPool,
    MCPExecTimeoutError,
    MCPQueueTimeoutError,
)
from backend.app.infra.pg_pool import AsyncPGPool, create_pool_from_config
from backend.app.infra.sandbox_runner import (
    DockerSandboxRunner,
    LocalSandboxRunner,
    create_sandbox_runner,
)


@pytest.fixture
def work_dir():
    """Workspace-local temporary directory avoiding restricted Windows system temp ACLs."""
    cache_root = Path(".pytest_cache")
    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="maritime_enterprise_", dir=cache_root) as raw:
        yield Path(raw)


def _is_pid_running(pid: int) -> bool:
    """Cross-platform check whether a process ID is currently alive."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


# ── 1. MaritimeSettings ───────────────────────────────────────────────────────


class TestMaritimeSettings:
    def test_env_loading_secret_masking_and_model_tiers(self, monkeypatch):
        reset_settings_cache()
        monkeypatch.setenv("MARITIME_ENV", "prod")
        monkeypatch.setenv("MARITIME_AUTH_MODE", "jwt")
        monkeypatch.setenv("MARITIME_JWT_SECRET", "super-secret-jwt-key")
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-secret-deepseek-token")
        monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://llm.example.internal/v1")
        monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat-v3")
        monkeypatch.setenv("MARITIME_DEEPSEEK_FAST_MODEL", "deepseek-chat-mini")
        monkeypatch.setenv("MARITIME_DEEPSEEK_REASONING_MODEL", "deepseek-r1")
        monkeypatch.setenv("DB_PASSWORD", "pg-secret-pass-999")
        monkeypatch.setenv("MARITIME_TRUSTED_PROXIES", "10.0.0.0/8, 127.0.0.1")
        monkeypatch.setenv("MARITIME_ENABLE_SHELL", "false")
        monkeypatch.setenv("MARITIME_SHELL_SANDBOX", "docker")
        monkeypatch.setenv("MARITIME_REQUIRE_SHELL_APPROVAL", "true")
        monkeypatch.setenv("MARITIME_RETRIEVAL_STRATEGY", "dense")
        monkeypatch.setenv("MARITIME_CHECKPOINTER", "postgres")

        try:
            settings = MaritimeSettings(_env_file=None)
            assert settings.env == "prod"
            assert settings.auth_mode == "jwt"
            assert settings.deepseek_base_url == "https://llm.example.internal/v1"
            assert settings.enable_shell is False
            assert settings.shell_sandbox == "docker"
            assert settings.require_shell_approval is True
            assert settings.retrieval_strategy == "dense"
            assert settings.checkpointer == "postgres"
            assert settings.trusted_proxy_list == ["10.0.0.0/8", "127.0.0.1"]

            # SecretStr redaction in repr, str, and JSON dump
            assert isinstance(settings.deepseek_api_key, SecretStr)
            assert isinstance(settings.jwt_secret, SecretStr)
            assert isinstance(settings.pg_password, SecretStr)
            assert settings.deepseek_api_key.get_secret_value() == "sk-secret-deepseek-token"
            assert settings.jwt_secret.get_secret_value() == "super-secret-jwt-key"
            assert settings.pg_password.get_secret_value() == "pg-secret-pass-999"

            rendered = f"{settings!r} {settings!s} {settings.model_dump(mode='json')}"
            assert "sk-secret-deepseek-token" not in rendered
            assert "super-secret-jwt-key" not in rendered
            assert "pg-secret-pass-999" not in rendered

            # Tier routing
            assert settings.model_for_tier("fast") == "deepseek-chat-mini"
            assert settings.model_for_tier("standard") == "deepseek-chat-v3"
            assert settings.model_for_tier("reasoning") == "deepseek-r1"
            with pytest.raises(ValueError):
                settings.model_for_tier("unknown-tier")
        finally:
            reset_settings_cache()

    def test_get_settings_cache_and_reset(self, monkeypatch):
        reset_settings_cache()
        monkeypatch.setenv("MARITIME_ENV", "staging")
        try:
            s1 = get_settings()
            s2 = get_settings()
            assert s1 is s2
            assert s1.env == "staging"

            monkeypatch.setenv("MARITIME_ENV", "prod")
            # Still cached until explicitly reset
            assert get_settings().env == "staging"

            reset_settings_cache()
            assert get_settings().env == "prod"
        finally:
            reset_settings_cache()


# ── 2. TrustedProxyConfig, JWT Auth, Middleware & RateLimiter ─────────────────


class TestSecurityAndMiddleware:
    def test_trusted_proxy_blocks_spoofed_forwarded_headers_p2_10(self):
        cfg = TrustedProxyConfig("10.0.0.0/8, 192.168.10.5, ::1")
        assert cfg.is_trusted("10.42.1.7") is True
        assert cfg.is_trusted("192.168.10.5") is True
        assert cfg.is_trusted("::1") is True
        assert cfg.is_trusted("::ffff:10.0.0.9") is True
        assert cfg.is_trusted("203.0.113.88") is False
        assert cfg.is_trusted("not-an-ip") is False
        assert cfg.is_trusted(None) is False

        spoofed_headers = {
            "Host": "internal.maritime.local:8000",
            "X-Forwarded-Host": "evil.attacker.example",
            "X-Forwarded-Proto": "https",
        }
        # Untrusted source: X-Forwarded-* MUST be ignored
        untrusted_origin = cfg.resolve_external_origin(
            spoofed_headers,
            "http",
            "internal.maritime.local:8000",
            "203.0.113.88",
        )
        assert untrusted_origin == "http://internal.maritime.local:8000"

        # Trusted reverse proxy: X-Forwarded-* is honored
        proxy_headers = {
            "Host": "127.0.0.1:8000",
            "X-Forwarded-Host": "app.maritime.corp",
            "X-Forwarded-Proto": "https",
        }
        trusted_origin = cfg.resolve_external_origin(
            proxy_headers,
            "http",
            "127.0.0.1:8000",
            "10.1.2.3",
        )
        assert trusted_origin == "https://app.maritime.corp"

    def test_same_origin_middleware_blocks_untrusted_spoofing_and_allows_trusted_proxy(self):
        def _make_request(client_host: str, headers: dict[str, str]) -> Request:
            raw_headers = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/chat",
                "raw_path": b"/api/chat",
                "query_string": b"",
                "headers": raw_headers,
                "client": (client_host, 54321),
                "server": ("127.0.0.1", 8000),
            }
            return Request(scope)

        proxies = TrustedProxyConfig("10.0.0.0/8")

        # Attack: untrusted client spoofs X-Forwarded-Host matching evil Origin
        spoofed_req = _make_request(
            "198.51.100.77",
            {
                "Host": "127.0.0.1:8000",
                "Origin": "https://evil.example",
                "X-Forwarded-Host": "evil.example",
                "X-Forwarded-Proto": "https",
            },
        )
        assert check_same_origin("https://evil.example", spoofed_req, trusted_proxies=proxies) is False

        # Legitimate proxy forwarding
        proxied_req = _make_request(
            "10.20.30.40",
            {
                "Host": "127.0.0.1:8000",
                "Origin": "https://maritime.corp.io",
                "X-Forwarded-Host": "maritime.corp.io",
                "X-Forwarded-Proto": "https",
            },
        )
        assert check_same_origin("https://maritime.corp.io", proxied_req, trusted_proxies=proxies) is True

        # End-to-end FastAPI 403 rejection when TestClient (untrusted) spoofs X-Forwarded-Host
        app = FastAPI()
        install_browser_boundary(app, allowed=["http://localhost:5173"], trusted_proxies=proxies)

        @app.post("/api/write")
        def write_endpoint():
            return {"ok": True}

        client = TestClient(app)
        resp = client.post(
            "/api/write",
            headers={
                "Origin": "https://evil.example",
                "X-Forwarded-Host": "evil.example",
                "X-Forwarded-Proto": "https",
            },
        )
        assert resp.status_code == 403

    def test_jwt_decode_and_authenticate_request(self):
        secret = "maritime-unit-test-secret-key-at-least-32-bytes"
        now = datetime.now(UTC)

        valid_token = jwt.encode(
            {
                "sub": "captain-42",
                "tenant_id": "fleet-alpha",
                "roles": [Role.USER.value, Role.CODE_SANDBOX.value],
                "max_concurrency": 3,
                "allowed_tools": ["rag__search", "ais__lookup"],
                "exp": now + timedelta(minutes=10),
            },
            secret,
            algorithm="HS256",
        )
        principal = decode_jwt_principal(valid_token, secret=secret)
        assert isinstance(principal, RequestPrincipal)
        assert principal.user_id == "captain-42"
        assert principal.tenant_id == "fleet-alpha"
        assert principal.has_role(Role.CODE_SANDBOX)
        assert principal.can_use_tool("rag__search") is True
        assert principal.can_use_tool("native__shell") is False
        assert principal.auth_method == "jwt"
        assert ToolRiskLevel.PRIVILEGED.value == "privileged"

        # Principal is immutable (frozen Pydantic v2 model)
        with pytest.raises(ValidationError):
            principal.tenant_id = "other"  # type: ignore[misc]

        # Expired token rejected
        expired_token = jwt.encode(
            {"sub": "captain-42", "exp": now - timedelta(seconds=5)},
            secret,
            algorithm="HS256",
        )
        with pytest.raises(PermissionError, match="过期"):
            decode_jwt_principal(expired_token, secret=secret)

        # Wrong signature rejected
        bad_sig_token = jwt.encode(
            {"sub": "captain-42", "exp": now + timedelta(minutes=5)},
            "different-wrong-secret-key-at-least-32-bytes",
            algorithm="HS256",
        )
        with pytest.raises(PermissionError, match="签名"):
            decode_jwt_principal(bad_sig_token, secret=secret)

        # local_dev mode allows unauthenticated local developer identity
        dev_principal = authenticate_request({}, auth_mode="local_dev")
        assert dev_principal.auth_method == "local_dev"
        assert dev_principal.is_admin() is True

        # jwt mode requires Bearer token
        with pytest.raises(PermissionError):
            authenticate_request({}, auth_mode="jwt", jwt_secret=secret)

    def test_enterprise_middleware_auth_trace_id_and_rate_limit(self):
        secret = "maritime-middleware-secret-key-32bytes!"
        now = datetime.now(UTC)
        token = jwt.encode(
            {"sub": "analyst-1", "tenant_id": "cosco", "roles": ["user"], "exp": now + timedelta(minutes=5)},
            secret,
            algorithm="HS256",
        )

        fake_clock = [100.0]
        limiter = RateLimiter(rate_per_minute=60.0, burst=2, clock=lambda: fake_clock[0])

        app = FastAPI()
        install_security_middlewares(
            app,
            allowed_origins=["http://localhost:5173"],
            trusted_proxies=TrustedProxyConfig("10.0.0.0/8"),
            auth_mode="jwt",
            jwt_secret=secret,
            rate_limiter=limiter,
        )

        @app.get("/api/health")
        def health():
            return {"status": "ok"}

        @app.get("/api/whoami")
        def whoami(request: Request):
            p: RequestPrincipal = request.state.principal
            return {
                "tenant_id": p.tenant_id,
                "user_id": p.user_id,
                "trace_id": request.state.trace_id,
            }

        client = TestClient(app)

        # /api/health is exempt from JWT auth and returns X-Trace-ID
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.headers.get("X-Trace-ID")

        # Protected API without token -> 401 with propagated X-Trace-ID
        r_unauth = client.get("/api/whoami", headers={"X-Trace-ID": "trace-abc-123"})
        assert r_unauth.status_code == 401
        assert r_unauth.headers.get("X-Trace-ID") == "trace-abc-123"

        # Protected API with valid JWT -> 200 (2 burst requests allowed, 3rd returns 429)
        auth_headers = {"Authorization": f"Bearer {token}", "X-Trace-ID": "trace-ok-1"}
        r1 = client.get("/api/whoami", headers=auth_headers)
        assert r1.status_code == 200
        assert r1.json() == {"tenant_id": "cosco", "user_id": "analyst-1", "trace_id": "trace-ok-1"}

        r2 = client.get("/api/whoami", headers=auth_headers)
        assert r2.status_code == 200

        r3 = client.get("/api/whoami", headers=auth_headers)
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers
        assert r3.headers.get("X-Trace-ID") == "trace-ok-1"

        # Advance clock by 2 seconds -> tokens refilled -> succeeds again
        fake_clock[0] += 2.0
        r4 = client.get("/api/whoami", headers=auth_headers)
        assert r4.status_code == 200

        # local_dev mode works transparently without Authorization header
        dev_app = FastAPI()
        dev_app.add_middleware(EnterpriseSecurityMiddleware, auth_mode="local_dev")

        @dev_app.get("/api/dev")
        def dev_route(request: Request):
            return {"auth_method": request.state.principal.auth_method}

        dev_client = TestClient(dev_app)
        r_dev = dev_client.get("/api/dev")
        assert r_dev.status_code == 200
        assert r_dev.json()["auth_method"] == "local_dev"


# ── 3. ImmutableBlobStore, TaskArtifactStore & GET /api/source (P1 #6) ────────


class TestImmutableBlobAndSourceAPI:
    def test_blob_store_dedup_overwrite_isolation_and_source_endpoint(self, work_dir, monkeypatch):
        blob_root = work_dir / "blobs"
        src_dir = work_dir / "pdfs"
        src_dir.mkdir(parents=True, exist_ok=True)
        store = ImmutableBlobStore(blob_root)

        pdf_file = src_dir / "solas_ch2.pdf"
        v1_bytes = b"%PDF-1.7\nSOLAS Chapter II-2 Edition 2020\n%%EOF\n"
        pdf_file.write_bytes(v1_bytes)

        rec_v1 = store.store_file(pdf_file)
        assert len(rec_v1.sha256) == 64
        assert rec_v1.relpath == f"sha256/{rec_v1.sha256[:2]}/{rec_v1.sha256[2:4]}/{rec_v1.sha256}.pdf"
        assert rec_v1.size_bytes == len(v1_bytes)
        assert rec_v1.original_file_name == "solas_ch2.pdf"
        assert store.verify_blob(rec_v1.sha256) is True

        # Deduplication: re-storing identical file keeps exact same path and mtime
        stored_v1_path = store.resolve_version(rec_v1.sha256)
        assert stored_v1_path is not None
        mtime_before = stored_v1_path.stat().st_mtime_ns
        rec_v1_dup = store.store_file(pdf_file)
        assert rec_v1_dup.sha256 == rec_v1.sha256
        assert stored_v1_path.stat().st_mtime_ns == mtime_before

        # Overwrite the original PDF with Edition 2024 (v2)
        v2_bytes = b"%PDF-1.7\nSOLAS Chapter II-2 Edition 2024 AMENDED\n%%EOF\n"
        pdf_file.write_bytes(v2_bytes)
        rec_v2 = store.store_file(pdf_file)
        assert rec_v2.sha256 != rec_v1.sha256

        # Old version_id STILL returns exact v1 bytes; new version_id returns v2 bytes
        assert store.resolve_version(rec_v1.sha256).read_bytes() == v1_bytes  # type: ignore[union-attr]
        assert store.resolve_version(rec_v2.sha256).read_bytes() == v2_bytes  # type: ignore[union-attr]

        # Path traversal & invalid version_id strictly rejected
        assert store.resolve_version("../etc/passwd") is None
        assert store.resolve_version("a" * 63) is None
        assert store.resolve_version("z" * 64) is None

        # FastAPI GET /api/source?version_id=... end-to-end test (including browser boundary middleware)
        app = FastAPI()
        app.state.blob_store = store
        install_browser_boundary(app, allowed=["http://localhost:5173"])
        app.include_router(knowledge_router.router)

        client = TestClient(app)
        res_v1 = client.get("/api/source", params={"version_id": rec_v1.sha256})
        assert res_v1.status_code == 200
        assert res_v1.content == v1_bytes
        assert res_v1.headers["content-type"] == "application/pdf"
        assert res_v1.headers["cache-control"] == "public, max-age=31536000, immutable"

        res_v2 = client.get("/api/source", params={"version_id": rec_v2.sha256})
        assert res_v2.status_code == 200
        assert res_v2.content == v2_bytes

        # Missing / traversal version_id returns 404 (mock DB lookup off so no DB dependency)
        monkeypatch.setattr(knowledge_router, "_lookup_version_in_db", lambda *_a, **_kw: None)
        res_bad = client.get("/api/source", params={"version_id": "../../secret.pdf"})
        assert res_bad.status_code == 404

        # Neither version_id nor path -> 400
        res_empty = client.get("/api/source")
        assert res_empty.status_code == 400

        # Backward compatibility: GET /api/source?path=... delegates to _storage.source_pdf
        monkeypatch.setattr(knowledge_router._storage, "source_pdf", lambda _p: pdf_file)
        res_legacy = client.get("/api/source", params={"path": "data/pdfs/solas_ch2.pdf"})
        assert res_legacy.status_code == 200
        assert res_legacy.content == v2_bytes
        assert res_legacy.headers["cache-control"] == "no-store"

        # Tamper detection via verify_blob
        stored_v1_path.write_bytes(b"corrupted")
        assert store.verify_blob(rec_v1.sha256) is False

    def test_task_artifact_store_isolation_and_ownership(self, work_dir):
        art_store = TaskArtifactStore(work_dir / "task_artifacts")
        src = work_dir / "report.csv"
        src.write_text("mmsi,speed\n412000001,12.5\n", encoding="utf-8")

        rec = art_store.put_artifact(
            tenant_id="tenant-a",
            job_id="job-001",
            source_path=src,
            owner_user_id="user-1",
        )
        assert rec.relpath == "tenant-a/job-001/report.csv"

        resolved = art_store.get_artifact(
            tenant_id="tenant-a",
            job_id="job-001",
            filename="report.csv",
            owner_user_id="user-1",
        )
        assert resolved.read_text(encoding="utf-8").startswith("mmsi,speed")

        # Wrong owner rejected
        with pytest.raises(PermissionError):
            art_store.get_artifact(
                tenant_id="tenant-a",
                job_id="job-001",
                filename="report.csv",
                owner_user_id="user-2",
            )

        # Cross-tenant isolation: tenant-b cannot see tenant-a's job
        with pytest.raises(FileNotFoundError):
            art_store.get_artifact(
                tenant_id="tenant-b",
                job_id="job-001",
                filename="report.csv",
            )

        # Traversal rejected
        with pytest.raises(ValueError):
            art_store.get_artifact(
                tenant_id="../tenant-a",
                job_id="job-001",
                filename="report.csv",
            )


# ── 4. AsyncPGPool ────────────────────────────────────────────────────────────


class _FakeAsyncCursor:
    def __init__(self, conn: _FakeAsyncConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    async def execute(self, sql: str, params: Any = None) -> None:
        if self._conn.broken or self._conn.closed:
            raise RuntimeError("connection is broken")
        self._conn.queries.append((sql, params))


class _FakeAsyncConn:
    def __init__(self, cid: int) -> None:
        self.cid = cid
        self.closed = False
        self.broken = False
        self.queries: list[tuple[str, Any]] = []
        self.rollbacks = 0

    def cursor(self) -> _FakeAsyncCursor:
        return _FakeAsyncCursor(self)

    async def rollback(self) -> None:
        self.rollbacks += 1

    async def close(self) -> None:
        self.closed = True


class TestAsyncPGPool:
    def test_pool_borrow_reuse_timeout_health_and_close(self):
        async def _scenario():
            created: list[_FakeAsyncConn] = []

            async def _connect():
                conn = _FakeAsyncConn(len(created) + 1)
                created.append(conn)
                return conn

            pool = AsyncPGPool(
                connect_fn=_connect,
                min_size=1,
                max_size=2,
                acquire_timeout=0.06,
            )
            await pool.open()
            assert len(created) == 1
            assert pool.stats()["idle"] == 1

            # Health check succeeds and reuses warmed connection
            assert await pool.health_check() is True
            assert len(created) == 1
            assert created[0].queries == [("SELECT 1", None)]

            # Concurrent borrow up to max_size=2, 3rd times out
            async with pool.connection() as c1, pool.connection() as c2:
                assert c1 is not c2
                assert len(created) == 2
                assert pool.stats()["in_use"] == 2
                with pytest.raises(TimeoutError):
                    await pool.acquire(timeout=0.05)

            # c2 exited first, then c1 exited last -> LIFO idle stack has c1 on top
            assert pool.stats()["idle"] == 2
            async with pool.connection() as reused:
                assert reused is created[0]
            assert len(created) == 2

            # Broken idle connection on top of LIFO stack is discarded and replaced
            created[0].broken = True
            async with pool.connection() as fresh:
                assert fresh.broken is False
            assert created[0].closed is True

            # Close cleans up all idle connections and rejects new acquire
            await pool.close()
            assert all(c.closed for c in created)
            assert await pool.health_check() is False
            with pytest.raises(RuntimeError):
                await pool.acquire()

        asyncio.run(_scenario())

    def test_create_pool_from_config(self):
        cfg = DatabaseConfig(
            host="db.internal",
            port=5432,
            dbname="maritime_rag",
            user="rag_user",
            password="secret",
            connect_timeout=7,
        )
        pool = create_pool_from_config(cfg, min_size=1, max_size=5, acquire_timeout=3.0)
        assert pool.min_size == 1
        assert pool.max_size == 5
        assert pool.acquire_timeout == 3.0


# ── 5. LocalSandboxRunner & DockerSandboxRunner (P2 #15) ──────────────────────


class TestSandboxRunner:
    def test_local_sandbox_execution_timeout_and_cancel_cleanup(self, work_dir):
        async def _scenario():
            runner = LocalSandboxRunner(max_output_bytes=4096)

            # 1) Normal async command execution
            res = await runner.run(
                [sys.executable, "-c", "print('maritime-ok')"],
                work_dir=work_dir,
                timeout_s=10.0,
            )
            assert res.exit_code == 0
            assert res.timed_out is False
            assert "maritime-ok" in res.stdout
            assert res.duration_ms >= 0.0

            # 2) Timeout kills child process tree cleanly
            timeout_pid_file = work_dir / "timeout.pid"
            res_to = await runner.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import os, pathlib, time; "
                        f"pathlib.Path({str(timeout_pid_file)!r}).write_text(str(os.getpid())); "
                        "time.sleep(30)"
                    ),
                ],
                work_dir=work_dir,
                timeout_s=0.4,
            )
            assert res_to.timed_out is True
            if timeout_pid_file.is_file():
                child_pid = int(timeout_pid_file.read_text().strip())
                await asyncio.sleep(0.1)
                assert _is_pid_running(child_pid) is False

            # 3) CancelledError immediately terminates child process (P2 #15)
            cancel_pid_file = work_dir / "cancel.pid"
            task = asyncio.create_task(
                runner.run(
                    [
                        sys.executable,
                        "-c",
                        (
                            "import os, pathlib, time; "
                            f"pathlib.Path({str(cancel_pid_file)!r}).write_text(str(os.getpid())); "
                            "time.sleep(30)"
                        ),
                    ],
                    work_dir=work_dir,
                    timeout_s=30.0,
                )
            )
            deadline = time.monotonic() + 5.0
            while not cancel_pid_file.is_file() and time.monotonic() < deadline:
                await asyncio.sleep(0.03)
            assert cancel_pid_file.is_file(), "child process failed to start within 5s"
            cancelled_pid = int(cancel_pid_file.read_text().strip())
            assert _is_pid_running(cancelled_pid) is True

            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            await asyncio.sleep(0.15)
            assert _is_pid_running(cancelled_pid) is False

        asyncio.run(_scenario())

    def test_docker_sandbox_runner_hardened_command_flags(self, work_dir):
        job_workspace = work_dir / "job-sandbox-42"
        job_workspace.mkdir(parents=True, exist_ok=True)

        runner = DockerSandboxRunner(
            image="python:3.12-slim",
            memory="512m",
            cpus="1",
            pids_limit=64,
        )
        cmd = runner.build_command(["python", "-c", "print(1)"], job_workspace=job_workspace)

        assert cmd[:2] == ["docker", "run"]
        for required_flag in (
            "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=64",
            "--memory=512m",
            "--cpus=1",
        ):
            assert required_flag in cmd

        # Exactly one volume mount, strictly bound to the isolated job_workspace
        v_indices = [i for i, token in enumerate(cmd) if token == "-v"]
        assert len(v_indices) == 1
        assert cmd[v_indices[0] + 1] == f"{job_workspace.resolve()}:/workspace:rw"
        assert cmd[cmd.index("-w") + 1] == "/workspace"
        assert cmd[-4:] == ["python:3.12-slim", "python", "-c", "print(1)"]

        # Factory validation
        assert isinstance(create_sandbox_runner("local"), LocalSandboxRunner)
        assert isinstance(create_sandbox_runner("docker"), DockerSandboxRunner)
        with pytest.raises(ValueError):
            create_sandbox_runner("invalid")


# ── 6. MCPConnectionPool (P2 #13) ─────────────────────────────────────────────


class TestMCPConnectionPool:
    def test_queue_and_exec_timeouts_strictly_decoupled_p2_13(self):
        async def _scenario():
            pool = MCPConnectionPool()

            async def _slow_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                await asyncio.sleep(float(arguments.get("delay", 0.04)))
                return {"tool": tool_name, "seq": arguments.get("seq")}

            pool.register_service("ais", _slow_tool, max_concurrency=1)

            # Two concurrent calls of 40ms each with max_concurrency=1:
            # Total wall time for call #2 is ~80ms+ (40ms queued + 40ms exec),
            # yet exec_timeout_s=0.08 MUST NOT expire during queue wait!
            # Wait: allow slight Windows timer-resolution cushion on exec_timeout_s while
            # proving total wait+exec exceeds exec_timeout_s (2*50ms=100ms > 80ms).
            # Actually let's test the exact 40ms / 0.08s contract directly:
            r1, r2 = await asyncio.gather(
                pool.call_tool(
                    "ais",
                    "vessel_track",
                    {"seq": 1, "delay": 0.04},
                    queue_timeout_s=1.0,
                    exec_timeout_s=0.08,
                ),
                pool.call_tool(
                    "ais",
                    "vessel_track",
                    {"seq": 2, "delay": 0.04},
                    queue_timeout_s=1.0,
                    exec_timeout_s=0.08,
                ),
            )
            assert r1 == {"tool": "vessel_track", "seq": 1}
            assert r2 == {"tool": "vessel_track", "seq": 2}

            snap = pool.stats("ais")
            assert snap["calls"] == 2
            assert snap["queue_timeouts"] == 0
            assert snap["exec_timeouts"] == 0
            assert snap["max_queue_wait_ms"] >= 25.0
            assert snap["exec_ms"] >= 25.0

            # Small queue_timeout_s raises MCPQueueTimeoutError accurately
            holder = asyncio.create_task(
                pool.call_tool(
                    "ais",
                    "vessel_track",
                    {"seq": 3, "delay": 0.18},
                    queue_timeout_s=1.0,
                    exec_timeout_s=1.0,
                )
            )
            await asyncio.sleep(0.02)
            with pytest.raises(MCPQueueTimeoutError):
                await pool.call_tool(
                    "ais",
                    "vessel_track",
                    {"seq": 4, "delay": 0.01},
                    queue_timeout_s=0.03,
                    exec_timeout_s=1.0,
                )
            await holder

            # Slow execution exceeds exec_timeout_s -> MCPExecTimeoutError
            with pytest.raises(MCPExecTimeoutError):
                await pool.call_tool(
                    "ais",
                    "vessel_track",
                    {"seq": 5, "delay": 0.2},
                    queue_timeout_s=1.0,
                    exec_timeout_s=0.04,
                )

            final_stats = pool.stats()
            assert "ais" in final_stats
            assert final_stats["ais"]["queue_timeouts"] == 1
            assert final_stats["ais"]["exec_timeouts"] == 1
            assert final_stats["ais"]["calls"] == 4
            assert final_stats["ais"]["in_flight"] == 0

            await pool.close()

        asyncio.run(_scenario())
