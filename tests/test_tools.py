from __future__ import annotations

import asyncio
from datetime import date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.app.core import storage
from backend.app.models.llm import DeepSeekClient, DeepSeekConfig
from backend.app.tools import ais_db
from backend.app.tools.registry import ToolRegistry, ToolSpec, tool_sources
from backend.app.tools.shell_tool import ShellArgs, _sanitized_env


def test_ais_db_serialize_date_and_datetime():
    assert ais_db._serialize(date(2025, 7, 1)) == "2025-07-01"
    # Match a PostgreSQL timestamp without time zone.
    value = datetime.fromisoformat("2025-07-01 12:30:00")
    assert ais_db._serialize(value) == "2025-07-01 12:30:00"


def test_ais_db_forbidden_sql_and_trailing_comment():
    executed_sql: list[str] = []

    class FakeAIS(ais_db.AISDatabase):
        def __init__(self):
            pass

        def _readonly_cursor(self):
            from contextlib import nullcontext

            return nullcontext()

        def _exec(self, cur, sql, params=None):
            executed_sql.append(sql)
            return [{"n": 1}]

    db = FakeAIS()
    for bad in (
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT pg_sleep(10)",
        "SELECT * FROM pg_shadow",
        "SELECT * FROM pg_authid",
        "SELECT dblink('host=127.0.0.1', 'select 1')",
        "SELECT lo_get(12345)",
    ):
        with pytest.raises(ValueError, match="不允许"):
            db.run_readonly_sql(bad)

    res = db.run_readonly_sql("SELECT 1 AS n -- trailing comment")
    assert res["row_count"] == 1
    assert "\n) AS _ais_q LIMIT 50" in executed_sql[0]


def test_ais_db_export_csv_blocks_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(ais_db, "WORKSPACE_DIR", tmp_path)
    outside = tmp_path / "target.csv"
    outside.write_text("secret", encoding="utf-8")
    link = tmp_path / "escape.csv"
    try:
        try:
            link.symlink_to(outside)
        except OSError:
            # Windows without developer mode / symlink privilege: simulate is_symlink
            monkeypatch.setattr(
                Path, "is_symlink", lambda self: self.name == "escape.csv"
            )
        with pytest.raises(ValueError, match="符号链接"):
            ais_db._resolve_export_path("escape.csv")
    finally:
        outside.unlink(missing_ok=True)


def test_shell_tool_sanitized_env_and_timeout_cap():
    sample = {
        "PATH": "/usr/bin",
        "DEEPSEEK_API_KEY": "sk-secret",
        "EMBEDDING_API_KEY": "emb-secret",
        "PGPASSWORD": "pg-secret",
        "DATABASE_URL": "postgres://u:p@h/db",
        "DB_HOST": "localhost",
        "CUSTOM_TOKEN": "tok-123",
        "MY_API_SECRET": "sec-456",
        "SAFE_VAR": "ok",
    }
    cleaned = _sanitized_env(sample)
    assert cleaned == {"PATH": "/usr/bin", "SAFE_VAR": "ok"}

    with pytest.raises(ValidationError):
        ShellArgs(command="echo hi", timeout=181)
    assert ShellArgs(command="echo hi", timeout=180).timeout == 180


def test_llm_client_isolates_malformed_tool_call_arguments():
    client = DeepSeekClient(DeepSeekConfig(api_key="test-key"))

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "model": "deepseek-v4-pro",
                "usage": {"prompt_tokens": 100},
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "ok_1",
                                    "type": "function",
                                    "function": {"name": "a", "arguments": '{"x": 1}'},
                                },
                                {
                                    "id": "bad_json",
                                    "type": "function",
                                    "function": {"name": "b", "arguments": "{broken"},
                                },
                                {
                                    "id": "bad_type",
                                    "type": "function",
                                    "function": {"name": "c", "arguments": "[1, 2]"},
                                },
                            ],
                        },
                    }
                ],
            }

    client._post = lambda payload: FakeResponse()
    out = client.complete_with_tools([{"role": "user", "content": "hi"}], [])
    assert len(out["tool_calls"]) == 3
    assert out["tool_calls"][0]["arguments"] == {"x": 1}
    assert "invalid_error" not in out["tool_calls"][0]
    assert "invalid_error" in out["tool_calls"][1]
    assert "invalid_error" in out["tool_calls"][2]


def test_registry_sorted_catalog_compact_schema_error_and_tool_sources():
    reg = ToolRegistry()

    async def noop(args):
        return args

    reg.register(
        ToolSpec(
            name="native__zeta",
            description="z",
            handler=noop,
            schema={
                "type": "object",
                "required": ["x"],
                "properties": {"x": {"type": "integer"}},
            },
        )
    )
    reg.register(
        ToolSpec(
            name="native__alpha",
            description="a",
            handler=noop,
            schema={"type": "object"},
        )
    )
    assert [item["name"] for item in reg.catalog()] == ["native__alpha", "native__zeta"]

    with pytest.raises(ValueError, match="工具参数无效"):
        asyncio.run(reg.call("native__zeta", {"x": "not-an-int"}))

    assert tool_sources(
        {"sources": [{"text": "ok"}, "bad-item", 123]}, "native__alpha"
    ) == [{"text": "ok"}]
    ais_src = tool_sources({"when": date(2025, 1, 1)}, "ais__test")
    assert "2025-01-01" in ais_src[0]["text"]


def test_storage_unc_rejection_and_artifact_size_limit(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="网络共享"):
        storage.resolve_source(r"\\192.168.1.10\share\secret.pdf")
    with pytest.raises(ValueError, match="网络共享"):
        storage.resolve_source("//192.168.1.10/share/secret.pdf")

    monkeypatch.setattr(storage, "MAX_ARTIFACT_BYTES", 10)
    monkeypatch.setattr(storage, "GENERATED_DIR", tmp_path / "gen")
    big = tmp_path / "big.txt"
    big.write_bytes(b"0123456789abcdef")
    with pytest.raises(ValueError, match="50MB"):
        storage.LocalFileStorage().publish(big, allowed_root=tmp_path)
