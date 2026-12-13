"""Application paths, environment settings and validated answer options."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    field_validator,
)

from .exceptions import AppError

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
CONFIG_DIR = BACKEND_ROOT / "config"
ENV_FILE = BACKEND_ROOT / ".env"
DATA_DIR = PROJECT_ROOT / "data"
GENERATED_DIR = DATA_DIR / "generated"
SKILLS_DIR = BACKEND_ROOT / "skills"
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"

MAX_SELECTED_SKILLS = 3
CHAT_MODELS = (
    ("", "默认模型"),
    ("deepseek-flash", "DeepSeek Flash"),
    ("deepseek-v4-pro", "DeepSeek V4 Pro"),
)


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


class AnswerOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: StrictStr = ""
    thinking: StrictBool = False
    web_search: StrictBool = True
    skills: list[StrictStr] = Field(
        default_factory=list, max_length=MAX_SELECTED_SKILLS
    )

    @field_validator("model")
    @classmethod
    def supported_model(cls, model: str) -> str:
        if model not in dict(CHAT_MODELS):
            raise AppError("请选择列表中的模型")
        return model

    @field_validator("skills")
    @classmethod
    def unique_skills(cls, skills: list[str]) -> list[str]:
        return list(dict.fromkeys(name for item in skills if (name := item.strip())))

    @classmethod
    def from_input(cls, value: AnswerOptions | dict | None) -> AnswerOptions:
        """Direct Python callers can supply a dict. HTTP jobs already have a validated model."""
        if isinstance(value, cls):
            return value
        return cls.model_validate({} if value is None else value)
