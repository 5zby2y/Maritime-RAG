"""DeepSeek chat completions transport, retry policy and message decoding."""

import json
import logging
import math
import random
import time
from contextlib import suppress

import requests

from ..core.options import CHAT_MODELS
from .model_provider import DeepSeekConfig, ModelProvider, local_settings

__all__ = [
    "CHAT_MODELS",
    "DeepSeekClient",
    "DeepSeekConfig",
    "ModelProvider",
    "local_settings",
]

logger = logging.getLogger(__name__)

API_URL = "https://api.deepseek.com/chat/completions"
RETRY_STATUS = frozenset((429, 500, 502, 503, 504))
RETRY_ATTEMPTS = 2
RETRY_BASE_DELAY = 1.5
RETRY_MAX_DELAY = 30.0


def _retry_after(response) -> float | None:
    with suppress(TypeError, ValueError):
        seconds = float(response.headers.get("Retry-After", ""))
        if math.isfinite(seconds):
            return min(max(seconds, 0.0), RETRY_MAX_DELAY)
    return None


def _parse_tool_call(idx: int, item: dict) -> dict:
    fn = item["function"]
    raw = fn.get("arguments")
    entry: dict = {"id": str(item.get("id") or f"call_{idx}"), "name": fn["name"]}
    if raw in (None, ""):
        return {**entry, "arguments": {}}
    if isinstance(raw, str):
        try:
            args = json.loads(raw)
        except ValueError:
            return {
                **entry,
                "arguments": None,
                "invalid_error": "工具参数不是合法的 JSON 对象，请检查参数格式后重试",
            }
    else:
        args = raw
    if not isinstance(args, dict):
        return {
            **entry,
            "arguments": args,
            "invalid_error": "工具参数必须是 JSON 对象（字典），请修正参数后重试",
        }
    return {**entry, "arguments": args}


class DeepSeekClient:
    def __init__(self, config: DeepSeekConfig):
        self.config = config
        self.session = requests.Session()

    def _build_payload(self, messages: list[dict], *, thinking: bool, **extra) -> dict:
        return {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "max_tokens": self.config.thinking_max_tokens
            if thinking
            else self.config.max_tokens,
            "thinking": {"type": "enabled" if thinking else "disabled"},
            "temperature": 0.1,
            **extra,
        }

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
                reason, instructed = "请求失败", None
            else:
                if response.status_code == 200:
                    return response
                if (
                    response.status_code not in RETRY_STATUS
                    or attempt == RETRY_ATTEMPTS
                ):
                    raise RuntimeError(
                        f"DeepSeek HTTP {response.status_code}；请检查密钥、余额和模型权限"
                    )
                reason, instructed = (
                    f"HTTP {response.status_code}",
                    _retry_after(response),
                )

            wait = (
                delay * random.uniform(0.5, 1.0) if instructed is None else instructed
            )
            logger.warning(
                "DeepSeek %s，%.1f 秒后重试（第 %d 次）", reason, wait, attempt + 1
            )
            time.sleep(wait)
            delay = min(max(delay, wait) * 2, RETRY_MAX_DELAY)
        raise RuntimeError("DeepSeek 请求失败或超时；请检查网络")

    def complete_json(
        self, system: str, inputs: dict, *, thinking: bool | None = None
    ) -> dict:
        use_thinking = self.config.thinking if thinking is None else thinking
        payload = self._build_payload(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
            ],
            thinking=use_thinking,
            response_format={"type": "json_object"},
        )
        response = self._post(payload)
        try:
            raw = response.json()
            choice = raw["choices"][0]
            data = json.loads(choice["message"]["content"])
            if choice.get("finish_reason") != "stop" or not isinstance(data, dict):
                raise ValueError("invalid json completion")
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
        extra = {"tools": tools, "tool_choice": "auto"} if tools else {}
        payload = self._build_payload(messages, thinking=thinking, **extra)
        response = self._post(payload)
        try:
            raw = response.json()
            choice = raw["choices"][0]
            message = choice["message"]
            raw_calls = message.get("tool_calls") or []
            parsed_calls = [
                _parse_tool_call(idx, item) for idx, item in enumerate(raw_calls)
            ]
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
