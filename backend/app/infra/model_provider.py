"""Load model settings once and derive per-request configuration."""

import os
import threading
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path

from ..core.config import ENV_FILE, read_env
from ..core.options import AnswerOptions

DEFAULT_MAX_TOKENS = 8192
DEFAULT_THINKING_MAX_TOKENS = 32768
MAX_OUTPUT_TOKENS_LIMIT = 393216


def local_settings(env_file: Path) -> dict:
    settings = read_env(env_file)
    if os.name == "nt":
        import winreg

        reg_paths = (
            (
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ),
            (winreg.HKEY_CURRENT_USER, "Environment"),
        )
        for hive, path in reg_paths:
            with suppress(OSError), winreg.OpenKey(hive, path) as key:
                for name in ("DEEPSEEK_API_KEY", "DEEPSEEK_APIKEY", "DEEPSEEK_MODEL"):
                    with suppress(OSError):
                        settings.setdefault(name, winreg.QueryValueEx(key, name)[0])
    settings.update({k: v for k, v in os.environ.items() if k.startswith("DEEPSEEK_")})
    return settings


def _parse_token_limit(raw: str | None, default: int, name: str) -> int:
    text = str(raw).strip() if raw is not None else ""
    if not text:
        return default
    try:
        value = int(text)
    except ValueError as exc:
        raise RuntimeError(f"{name} 必须是整数") from exc
    if not 256 <= value <= MAX_OUTPUT_TOKENS_LIMIT:
        raise RuntimeError(f"{name} 必须在 256 到 {MAX_OUTPUT_TOKENS_LIMIT} 之间")
    return value


@dataclass(frozen=True)
class DeepSeekConfig:
    api_key: str = field(repr=False)
    model: str = "deepseek-v4-pro"
    timeout: float = 120
    thinking: bool = False
    max_tokens: int = DEFAULT_MAX_TOKENS
    thinking_max_tokens: int = DEFAULT_THINKING_MAX_TOKENS

    @classmethod
    def load(cls, env_file: Path = ENV_FILE, model: str | None = None):
        settings = local_settings(env_file)
        key = (
            settings.get("DEEPSEEK_API_KEY") or settings.get("DEEPSEEK_APIKEY") or ""
        ).strip()
        if not key:
            raise RuntimeError(
                "缺少 DEEPSEEK_API_KEY，请配置本地环境变量或项目 .env；不要将密钥写入源码"
            )
        return cls(
            key,
            model or settings.get("DEEPSEEK_MODEL") or "deepseek-v4-pro",
            max_tokens=_parse_token_limit(
                settings.get("DEEPSEEK_MAX_TOKENS"),
                DEFAULT_MAX_TOKENS,
                "DEEPSEEK_MAX_TOKENS",
            ),
            thinking_max_tokens=_parse_token_limit(
                settings.get("DEEPSEEK_THINKING_MAX_TOKENS"),
                DEFAULT_THINKING_MAX_TOKENS,
                "DEEPSEEK_THINKING_MAX_TOKENS",
            ),
        )


class ModelProvider:
    def __init__(self):
        self.model_config_lock = threading.Lock()
        self.model_config = None
        self.model_config_error = None

    def prepare(self):
        with self.model_config_lock:
            if self.model_config is not None:
                return True
            try:
                self.model_config = DeepSeekConfig.load()
                self.model_config_error = None
            except Exception as exc:  # noqa: BLE001
                self.model_config_error = exc
                return False
        return True

    def select(self, options: AnswerOptions | dict):
        options = AnswerOptions.from_input(options)
        if not self.prepare():
            raise RuntimeError(str(self.model_config_error)) from None
        base = self.model_config
        return replace(
            base,
            model=options.model or base.model,
            thinking=options.thinking,
        )
