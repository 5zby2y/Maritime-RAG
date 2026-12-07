"""DeepSeek chat completions HTTP client and model configuration."""

import json
import logging
import math
import os
import random
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import requests

from ..core.config import ENV_FILE, read_env

logger = logging.getLogger(__name__)

API_URL = "https://api.deepseek.com/chat/completions"
RETRY_STATUS = frozenset((429, 500, 502, 503, 504))
RETRY_ATTEMPTS = 2
RETRY_BASE_DELAY = 1.5
RETRY_MAX_DELAY = 30.0
DEFAULT_MAX_TOKENS = 8192
DEFAULT_THINKING_MAX_TOKENS = 32768
MAX_OUTPUT_TOKENS_LIMIT = 393216

CHAT_MODELS = (
    ("", "默认模型"),
    ("deepseek-flash", "DeepSeek Flash"),
    ("deepseek-v4-pro", "DeepSeek V4 Pro"),
)


def local_settings(env_file: Path) -> dict:
    settings = read_env(env_file)
    if os.name == "nt":
        import winreg

        for hive, path in (
            (
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
            ),
            (winreg.HKEY_CURRENT_USER, "Environment"),
        ):
            try:
                with winreg.OpenKey(hive, path) as key:
                    for name in (
                        "DEEPSEEK_API_KEY",
                        "DEEPSEEK_APIKEY",
                        "DEEPSEEK_MODEL",
                    ):
                        try:
                            settings.setdefault(name, winreg.QueryValueEx(key, name)[0])
                        except OSError:
                            pass
            except OSError:
                pass
    settings.update({k: v for k, v in os.environ.items() if k.startswith("DEEPSEEK_")})
    return settings


def _parse_token_limit(raw: str | None, default: int, name: str) -> int:
    if raw is None or not str(raw).strip():
        return default
    try:
        value = int(str(raw).strip())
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


def _retry_after(response) -> float | None:
    value = response.headers.get("Retry-After", "")
    try:
        seconds = float(value)
        return (
            min(max(seconds, 0.0), RETRY_MAX_DELAY) if math.isfinite(seconds) else None
        )
    except (TypeError, ValueError):
        return None


class DeepSeekClient:
    def __init__(self, config: DeepSeekConfig):
        self.config = config
        self.session = requests.Session()

    def _post(self, payload: dict):
        delay = RETRY_BASE_DELAY
        for attempt in range(RETRY_ATTEMPTS + 1):
            try:
                response = self.session.post(
                    API_URL,
                    json=payload,
                    headers={"Authorization": "Bearer " + self.config.api_key},
                    timeout=(15, self.config.timeout),
                )
            except requests.RequestException:
                if attempt == RETRY_ATTEMPTS:
                    raise RuntimeError("DeepSeek 请求失败或超时；请检查网络") from None
                wait = delay * random.uniform(0.5, 1.0)
                logger.warning(
                    "DeepSeek 请求失败，%.1f 秒后重试（第 %d 次）", wait, attempt + 1
                )
                time.sleep(wait)
                delay = min(delay * 2, RETRY_MAX_DELAY)
                continue
            if response.status_code == 200:
                return response
            if response.status_code not in RETRY_STATUS or attempt == RETRY_ATTEMPTS:
                raise RuntimeError(
                    f"DeepSeek HTTP {response.status_code}；请检查密钥、余额和模型权限"
                )
            instructed = _retry_after(response)
            wait = (
                delay * random.uniform(0.5, 1.0) if instructed is None else instructed
            )
            logger.warning(
                "DeepSeek HTTP %d，%.1f 秒后重试（第 %d 次）",
                response.status_code,
                wait,
                attempt + 1,
            )
            time.sleep(wait)
            delay = min(max(delay, wait) * 2, RETRY_MAX_DELAY)
        raise RuntimeError("DeepSeek 请求失败或超时；请检查网络")

    def complete_json(
        self, system: str, inputs: dict, *, thinking: bool | None = None
    ) -> dict:
        use_thinking = self.config.thinking if thinking is None else thinking
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_object"},
            "stream": False,
            "max_tokens": (
                self.config.thinking_max_tokens
                if use_thinking
                else self.config.max_tokens
            ),
            "thinking": {"type": "enabled" if use_thinking else "disabled"},
            "temperature": 0.1,
        }
        response = self._post(payload)
        try:
            raw = response.json()
            choice = raw["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise ValueError("incomplete")
            data = json.loads(choice["message"]["content"])
            if not isinstance(data, dict):
                raise TypeError("object expected")
        except (ValueError, KeyError, IndexError, TypeError):
            raise RuntimeError("DeepSeek 返回了不完整或无效的 JSON 回答") from None
        return {
            "data": data,
            "model": raw.get("model", self.config.model),
            "usage": raw.get("usage", {}),
        }

    def complete_planning_json(self, system: str, inputs: dict) -> dict:
        """Keep short tool-routing JSON independent of answer thinking mode."""
        return self.complete_json(system, inputs, thinking=False)

    def complete_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        *,
        thinking: bool = False,
    ) -> dict:
        """Native OpenAI/DeepSeek Function Calling with parallel tool_calls support."""
        payload: dict = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "max_tokens": (
                self.config.thinking_max_tokens if thinking else self.config.max_tokens
            ),
            "thinking": {"type": "enabled" if thinking else "disabled"},
            "temperature": 0.1,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        response = self._post(payload)
        try:
            raw = response.json()
            choice = raw["choices"][0]
            message = choice["message"]
            raw_calls = message.get("tool_calls") or []
            parsed_calls = []
            for idx, item in enumerate(raw_calls):
                fn = item["function"]
                args_raw = fn.get("arguments")
                call_id = str(item.get("id") or f"call_{idx}")
                invalid_error: str | None = None
                if args_raw is None or args_raw == "":
                    args: object = {}
                elif isinstance(args_raw, str):
                    try:
                        args = json.loads(args_raw)
                    except ValueError:
                        args = None
                        invalid_error = "工具参数不是合法的 JSON 对象，请检查参数格式后重试"
                else:
                    args = args_raw
                if invalid_error is None and not isinstance(args, dict):
                    invalid_error = "工具参数必须是 JSON 对象（字典），请修正参数后重试"
                entry: dict = {
                    "id": call_id,
                    "name": fn["name"],
                    "arguments": args,
                }
                if invalid_error is not None:
                    entry["invalid_error"] = invalid_error
                parsed_calls.append(entry)
        except (ValueError, KeyError, IndexError, TypeError):
            raise RuntimeError("DeepSeek 工具调用返回格式无效") from None
        return {
            "content": message.get("content") or "",
            "tool_calls": parsed_calls,
            "raw_tool_calls": raw_calls,
            "finish_reason": choice.get("finish_reason"),
            "model": raw.get("model", self.config.model),
            "usage": raw.get("usage", {}),
        }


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
            except Exception as exc:
                self.model_config_error = exc
                return False
        return True

    def select(self, options):
        if not self.prepare():
            raise RuntimeError(str(self.model_config_error)) from None
        base = self.model_config
        return replace(
            base,
            model=options["model"] or base.model,
            thinking=options["thinking"],
        )
