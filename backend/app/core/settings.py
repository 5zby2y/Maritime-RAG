"""Project paths, environment helpers, logging, and Pydantic v2 typed settings."""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
CONFIG_DIR = BACKEND_ROOT / "config"
ENV_FILE = BACKEND_ROOT / ".env"
DATA_DIR = PROJECT_ROOT / "data"
GENERATED_DIR = DATA_DIR / "generated"
SKILLS_DIR = BACKEND_ROOT / "skills"
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def read_env(path: Path) -> dict[str, str]:
    """Read a .env file with ${VAR} / ${VAR:-default} expansion."""
    if not path.is_file():
        return {}
    settings: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip().removeprefix("export ")
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = (part.strip() for part in line.split("=", 1))
        val = (
            val[1:-1]
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'"
            else val.split(" #", 1)[0].rstrip()
        )
        if "${" in val:
            val = _ENV_VAR_RE.sub(
                lambda m: (
                    found
                    if (found := os.environ.get(m.group(1), settings.get(m.group(1))))
                    is not None
                    else (m.group(2) if m.group(2) is not None else m.group(0))
                ),
                val,
            )
            if _ENV_VAR_RE.fullmatch(val):
                continue
        settings[key] = val
    return settings


def read_settings(env_file: Path = ENV_FILE) -> dict[str, str]:
    """Merge project .env values with process environment (env vars win)."""
    return {**read_env(env_file), **os.environ}


def retrieval_strategy() -> str:
    strategy = (
        read_settings().get("MARITIME_RETRIEVAL_STRATEGY", "hybrid").strip().lower()
    )
    if strategy not in {"hybrid", "dense", "lexical"}:
        raise ValueError("MARITIME_RETRIEVAL_STRATEGY 必须为 hybrid、dense 或 lexical")
    return strategy


def disabled_mcp_servers() -> set[str]:
    raw = read_settings().get("MARITIME_DISABLED_MCP_SERVERS", "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def shell_enabled() -> bool:
    """Control whether native__shell is exposed to the Agent (set MARITIME_ENABLE_SHELL=false on shared servers)."""
    raw = read_settings().get("MARITIME_ENABLE_SHELL", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173,http://127.0.0.1:5173,"
    "http://localhost:4173,http://127.0.0.1:4173"
)


class MaritimeSettings(BaseSettings):
    """Centralized, validated settings for Maritime-RAG enterprise runtime."""

    model_config = SettingsConfigDict(
        env_prefix="MARITIME_",
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Environment & Security
    env: str = Field(default="dev", description="Deployment environment (dev/staging/prod).")
    auth_mode: Literal["local_dev", "jwt"] = Field(
        default="local_dev",
        description="Authentication mode: local_dev (implicit dev user) or jwt (strict Bearer JWT).",
    )
    jwt_secret: SecretStr = Field(
        default=SecretStr(""),
        description="HMAC secret for verifying incoming JWTs when auth_mode=jwt.",
    )
    jwt_algorithms: str = Field(
        default="HS256",
        description="Comma-separated allowed JWT signing algorithms.",
    )
    trusted_proxies: str = Field(
        default="",
        description="Comma-separated CIDR or IP addresses of trusted reverse proxies.",
    )
    cors_origins: str = Field(
        default=DEFAULT_CORS_ORIGINS,
        description="Comma-separated browser origins allowed for CORS and write requests.",
    )

    # Rate Limiting
    rate_limit_rpm: int = Field(default=120, ge=1)
    rate_limit_burst: int = Field(default=30, ge=1)

    # LLM / DeepSeek (backward-compatible with legacy DEEPSEEK_* env vars)
    deepseek_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("MARITIME_DEEPSEEK_API_KEY", "DEEPSEEK_API_KEY"),
    )
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com",
        validation_alias=AliasChoices("MARITIME_DEEPSEEK_BASE_URL", "DEEPSEEK_BASE_URL"),
    )
    deepseek_model: str = Field(
        default="deepseek-chat",
        validation_alias=AliasChoices("MARITIME_DEEPSEEK_MODEL", "DEEPSEEK_MODEL"),
    )
    deepseek_fast_model: str = Field(
        default="",
        validation_alias=AliasChoices(
            "MARITIME_DEEPSEEK_FAST_MODEL",
            "MARITIME_FAST_MODEL",
        ),
    )
    deepseek_reasoning_model: str = Field(
        default="deepseek-reasoner",
        validation_alias=AliasChoices(
            "MARITIME_DEEPSEEK_REASONING_MODEL",
            "MARITIME_REASONING_MODEL",
        ),
    )

    # Agent / RAG / Runtime
    checkpointer: Literal["sqlite", "postgres", "memory"] = Field(default="sqlite")
    retrieval_strategy: Literal["hybrid", "dense", "lexical"] = Field(default="hybrid")
    enable_shell: bool = Field(default=True)
    shell_sandbox: Literal["local", "docker"] = Field(default="local")
    shell_docker_image: str = Field(default="python:3.12-slim")
    require_shell_approval: bool = Field(default=True)
    disabled_mcp_servers: str = Field(default="")
    mcp_base_url: str = Field(
        default="http://127.0.0.1:8000/mcp",
        validation_alias=AliasChoices("MARITIME_MCP_BASE_URL", "MCP_BASE_URL"),
    )

    # Storage & Database (backward-compatible with DB_* env vars)
    blob_root: str = Field(default="")
    pg_host: str = Field(
        default="127.0.0.1",
        validation_alias=AliasChoices("MARITIME_PG_HOST", "DB_HOST"),
    )
    pg_port: int = Field(
        default=5432,
        ge=1,
        le=65535,
        validation_alias=AliasChoices("MARITIME_PG_PORT", "DB_PORT"),
    )
    pg_database: str = Field(
        default="maritime_rag",
        validation_alias=AliasChoices("MARITIME_PG_DATABASE", "DB_NAME"),
    )
    pg_user: str = Field(
        default="postgres",
        validation_alias=AliasChoices("MARITIME_PG_USER", "DB_USER"),
    )
    pg_password: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("MARITIME_PG_PASSWORD", "DB_PASSWORD"),
    )
    pg_pool_min_size: int = Field(default=1, ge=0, le=100)
    pg_pool_max_size: int = Field(default=10, ge=1, le=200)
    pg_connect_timeout: int = Field(default=10, ge=1, le=120)

    @field_validator("env", "auth_mode", "checkpointer", "retrieval_strategy", "shell_sandbox", mode="before")
    @classmethod
    def _normalize_lower(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def trusted_proxy_list(self) -> list[str]:
        return [item.strip() for item in self.trusted_proxies.split(",") if item.strip()]

    @property
    def jwt_algorithm_tuple(self) -> tuple[str, ...]:
        items = tuple(item.strip() for item in self.jwt_algorithms.split(",") if item.strip())
        return items or ("HS256",)

    @property
    def disabled_mcp_server_set(self) -> set[str]:
        return {item.strip() for item in self.disabled_mcp_servers.split(",") if item.strip()}

    @property
    def resolved_blob_root(self) -> Path:
        if self.blob_root.strip():
            return Path(self.blob_root).expanduser().resolve()
        return (DATA_DIR / "blobs").resolve()

    def model_for_tier(self, tier: str = "standard") -> str:
        """Resolve the configured LLM model name for a logical cost/capability tier."""
        normalized = (tier or "standard").strip().lower()
        if normalized in {"fast", "cheap", "mini", "light"}:
            return self.deepseek_fast_model.strip() or self.deepseek_model
        if normalized in {"standard", "default", "chat", "balanced"}:
            return self.deepseek_model
        if normalized in {"reasoning", "strong", "pro", "think", "deep"}:
            return self.deepseek_reasoning_model.strip() or self.deepseek_model
        raise ValueError(f"不支持的模型档位：{tier!r}（可选 fast / standard / reasoning）")


@lru_cache(maxsize=1)
def get_settings() -> MaritimeSettings:
    """Return cached process-wide MaritimeSettings instance."""
    return MaritimeSettings()


def reset_settings_cache() -> None:
    """Clear the cached MaritimeSettings instance (useful in unit tests)."""
    get_settings.cache_clear()


__all__ = [
    "BACKEND_ROOT",
    "CONFIG_DIR",
    "DATA_DIR",
    "DEFAULT_CORS_ORIGINS",
    "ENV_FILE",
    "FRONTEND_DIST_DIR",
    "GENERATED_DIR",
    "PROJECT_ROOT",
    "SKILLS_DIR",
    "MaritimeSettings",
    "configure_logging",
    "disabled_mcp_servers",
    "get_settings",
    "read_env",
    "read_settings",
    "reset_settings_cache",
    "retrieval_strategy",
    "shell_enabled",
]
