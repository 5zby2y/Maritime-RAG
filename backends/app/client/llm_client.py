"""全异步大模型 HTTP 客户端（OpenAI / DeepSeek 兼容，支持 JSON 模式与流式工具调用）。"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import dataclass, field, replace
from typing import Any, Self

import httpx

from ..common.exceptions import AppError, ErrorCode
from ..common.models import (
    AnswerOptions,
    LLMJsonResponse,
    LLMToolResponse,
    LLMUsage,
    StreamChunk,
    ToolCallRequest,
)
from ..config.settings import Settings

logger = logging.getLogger(__name__)

RETRY_STATUS = frozenset((429, 500, 502, 503, 504))
RETRY_ATTEMPTS = 2
RETRY_BASE_DELAY = 1.5
RETRY_MAX_DELAY = 30.0


@dataclass(frozen=True)
class LLMConfig:
    """大模型单次调用配置。"""

    api_key: str = field(repr=False)
    chat_url: str = "https://api.deepseek.com/chat/completions"
    model: str = "deepseek-v4-pro"
    timeout: float = 120.0
    thinking: bool = False
    max_tokens: int = 8192
    thinking_max_tokens: int = 32768

    @classmethod
    def from_settings(
        cls, settings: Settings, *, model: str | None = None, thinking: bool = False
    ) -> LLMConfig:
        api_key = settings.deepseek_api_key.get_secret_value().strip()
        if not api_key:
            raise AppError(ErrorCode.CONFIG_ERROR, "缺少 DEEPSEEK_API_KEY，请配置环境变量或 backends/.env")
        return cls(
            api_key=api_key,
            chat_url=settings.deepseek_chat_url,
            model=(model or settings.deepseek_model).strip() or "deepseek-v4-pro",
            timeout=settings.deepseek_timeout,
            thinking=thinking,
            max_tokens=settings.deepseek_max_tokens,
            thinking_max_tokens=settings.deepseek_thinking_max_tokens,
        )


def _retry_after(response: httpx.Response) -> float | None:
    with suppress(TypeError, ValueError):
        sec = float(response.headers.get("Retry-After", ""))
        if math.isfinite(sec):
            return min(max(sec, 0.0), RETRY_MAX_DELAY)
    return None


def _next_wait(delay: float, instructed: float | None = None) -> tuple[float, float]:
    wait = delay * random.uniform(0.5, 1.0) if instructed is None else instructed
    return wait, min(max(delay, wait) * 2, RETRY_MAX_DELAY)


def _http_status_error(status: int) -> AppError:
    if status == 429:
        return AppError(ErrorCode.RATE_LIMITED, "大模型请求过于频繁，请稍后重试")
    if status in (500, 502, 503, 504):
        return AppError(ErrorCode.SERVICE_UNAVAILABLE, f"大模型服务暂不可用（HTTP {status}）")
    return AppError(ErrorCode.CONFIG_ERROR, f"大模型接口 HTTP {status}，请检查密钥、余额与模型权限", retryable=False)


def _parse_usage(raw: Any) -> LLMUsage:
    if not isinstance(raw, dict):
        return LLMUsage()
    cache_hit = raw.get("prompt_cache_hit_tokens")
    if cache_hit is None and isinstance(raw.get("prompt_tokens_details"), dict):
        cache_hit = raw["prompt_tokens_details"].get("cached_tokens")
    return LLMUsage(
        prompt_tokens=int(raw.get("prompt_tokens") or 0),
        completion_tokens=int(raw.get("completion_tokens") or 0),
        prompt_cache_hit_tokens=int(cache_hit or 0),
        total_tokens=int(raw.get("total_tokens") or 0),
    )


def _parse_tool_call(idx: int, item: dict[str, Any]) -> ToolCallRequest:
    fn = item.get("function") or {}
    name = str(fn.get("name") or "").strip()
    if not name:
        raise ValueError("tool_call 缺少工具名称")
    call_id = str(item.get("id") or f"call_{idx}")
    raw = fn.get("arguments")
    if raw in (None, ""):
        return ToolCallRequest(id=call_id, name=name, arguments={})
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return ToolCallRequest(id=call_id, name=name, arguments=None, invalid_error="工具参数不是合法的 JSON 对象")
    if not isinstance(args, dict):
        return ToolCallRequest(id=call_id, name=name, arguments=None, invalid_error="工具参数必须是 JSON 对象")
    return ToolCallRequest(id=call_id, name=name, arguments=args)


def _merge_tool_delta(acc: dict[int, dict[str, Any]], delta: dict[str, Any]) -> None:
    idx = delta["index"] if isinstance(delta.get("index"), int) and delta["index"] >= 0 else len(acc)
    slot = acc.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
    if delta.get("id"):
        slot["id"] = str(delta["id"])
    if delta.get("type"):
        slot["type"] = str(delta["type"])
    if fn := delta.get("function"):
        slot["function"]["name"] += str(fn.get("name") or "")
        slot["function"]["arguments"] += str(fn.get("arguments") or "")


def _build_stream_response(
    content_parts: list[str],
    reasoning_parts: list[str],
    tool_acc: dict[int, dict[str, Any]],
    *,
    finish_reason: str | None,
    model: str,
    usage: LLMUsage,
) -> LLMToolResponse:
    raw_calls = [tool_acc[i] for i in sorted(tool_acc)]
    for i, item in enumerate(raw_calls):
        item["id"] = item["id"] or f"call_{i}"
    try:
        parsed_calls = [_parse_tool_call(i, item) for i, item in enumerate(raw_calls)]
    except (ValueError, TypeError) as exc:
        raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "大模型流式工具调用返回格式无效") from exc

    content, reasoning = "".join(content_parts), "".join(reasoning_parts)
    assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        assistant_msg["reasoning_content"] = reasoning
    if raw_calls:
        assistant_msg["tool_calls"] = raw_calls

    return LLMToolResponse(
        content=content,
        reasoning_content=reasoning,
        tool_calls=parsed_calls,
        raw_tool_calls=raw_calls,
        assistant_message=assistant_msg,
        finish_reason=finish_reason,
        model=model,
        usage=usage,
    )


class AsyncLLMClient:
    """全异步 OpenAI / DeepSeek 兼容客户端。"""

    def __init__(self, config: LLMConfig, *, http_client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self._owns_client = http_client is None
        self._timeout = httpx.Timeout(config.timeout, connect=15.0)
        self._client = http_client or httpx.AsyncClient(timeout=self._timeout)

    @property
    def model_name(self) -> str:
        return self.config.model

    @property
    def thinking(self) -> bool:
        return self.config.thinking

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.config.api_key}"}

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        thinking: bool,
        stream: bool = False,
        tools: list[dict[str, Any]] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": stream,
            "max_tokens": self.config.thinking_max_tokens if thinking else self.config.max_tokens,
            "thinking": {"type": "enabled" if thinking else "disabled"},
            **extra,
        }
        if not thinking:
            payload["temperature"] = 0.1
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def _post(self, payload: dict[str, Any]) -> httpx.Response:
        delay = RETRY_BASE_DELAY
        for attempt in range(RETRY_ATTEMPTS + 1):
            try:
                resp = await self._client.post(
                    self.config.chat_url, json=payload, headers=self._headers(), timeout=self._timeout
                )
            except httpx.TimeoutException as exc:
                if attempt == RETRY_ATTEMPTS:
                    raise AppError(ErrorCode.REQUEST_TIMEOUT, "大模型请求超时，请稍后重试") from exc
                reason, instructed = "请求超时", None
            except httpx.HTTPError as exc:
                if attempt == RETRY_ATTEMPTS:
                    raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "大模型请求失败，请检查网络连接") from exc
                reason, instructed = "网络异常", None
            else:
                if resp.status_code == 200:
                    return resp
                if resp.status_code not in RETRY_STATUS or attempt == RETRY_ATTEMPTS:
                    raise _http_status_error(resp.status_code)
                reason, instructed = f"HTTP {resp.status_code}", _retry_after(resp)

            wait, delay = _next_wait(delay, instructed)
            logger.warning("大模型 %s，%.1f 秒后重试（第 %d 次）", reason, wait, attempt + 1)
            await asyncio.sleep(wait)
        raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "大模型请求失败，请稍后重试")

    async def complete_json(
        self, system: str, inputs: dict[str, Any], *, thinking: bool | None = None
    ) -> LLMJsonResponse:
        """以 JSON 对象模式调用模型（用于引文合成、压缩与精排）。"""
        use_thinking = self.config.thinking if thinking is None else thinking
        payload = self._build_payload(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
            ],
            thinking=use_thinking,
            response_format={"type": "json_object"},
        )
        resp = await self._post(payload)
        try:
            raw = resp.json()
            choice = raw["choices"][0]
            data = json.loads(choice["message"]["content"])
            if choice.get("finish_reason") != "stop" or not isinstance(data, dict):
                raise ValueError("invalid json completion")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "大模型返回了不完整或无效的 JSON 回答") from exc
        return LLMJsonResponse(
            data=data,
            model=str(raw.get("model") or self.config.model),
            usage=_parse_usage(raw.get("usage")),
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        thinking: bool | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """流式对话与工具调用：实时产出正文/思考链增量，结束时产出聚合后的 LLMToolResponse。"""
        use_thinking = self.config.thinking if thinking is None else thinking
        payload = self._build_payload(messages, thinking=use_thinking, stream=True, tools=tools)
        delay = RETRY_BASE_DELAY

        for attempt in range(RETRY_ATTEMPTS + 1):
            emitted = saw_done = False
            finish_reason: str | None = None
            model = self.config.model
            usage = LLMUsage()
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_acc: dict[int, dict[str, Any]] = {}

            try:
                async with self._client.stream(
                    "POST", self.config.chat_url, json=payload, headers=self._headers(), timeout=self._timeout
                ) as resp:
                    if resp.status_code != 200:
                        if resp.status_code not in RETRY_STATUS or attempt == RETRY_ATTEMPTS:
                            raise _http_status_error(resp.status_code)
                        reason, instructed = f"HTTP {resp.status_code}", _retry_after(resp)
                    else:
                        async for line in resp.aiter_lines():
                            text = line.strip()
                            if not text.startswith("data:"):
                                continue
                            raw_data = text[5:].strip()
                            if raw_data == "[DONE]":
                                saw_done = True
                                break
                            try:
                                event = json.loads(raw_data)
                            except ValueError:
                                continue
                            if event.get("model"):
                                model = str(event["model"])
                            if event.get("usage"):
                                usage = _parse_usage(event["usage"])
                            choices = event.get("choices") or []
                            if not choices:
                                continue
                            choice = choices[0]
                            delta = choice.get("delta") or {}
                            if choice.get("finish_reason"):
                                finish_reason = str(choice["finish_reason"])

                            if piece := delta.get("reasoning_content"):
                                reasoning_parts.append(str(piece))
                                emitted = True
                                yield StreamChunk(delta=str(piece), channel="thinking")
                            if piece := delta.get("content"):
                                content_parts.append(str(piece))
                                emitted = True
                                yield StreamChunk(delta=str(piece), channel="answer")
                            for tc_delta in delta.get("tool_calls") or ():
                                if isinstance(tc_delta, dict):
                                    _merge_tool_delta(tool_acc, tc_delta)

                        if saw_done or finish_reason is not None:
                            yield StreamChunk(
                                response=_build_stream_response(
                                    content_parts, reasoning_parts, tool_acc,
                                    finish_reason=finish_reason, model=model, usage=usage,
                                )
                            )
                            return

                        if emitted or attempt == RETRY_ATTEMPTS:
                            raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "大模型流式响应意外中断")
                        reason, instructed = "流式连接提前结束", None
            except httpx.TimeoutException as exc:
                if emitted or attempt == RETRY_ATTEMPTS:
                    raise AppError(ErrorCode.REQUEST_TIMEOUT, "大模型流式响应超时") from exc
                reason, instructed = "流式请求超时", None
            except httpx.HTTPError as exc:
                if emitted or attempt == RETRY_ATTEMPTS:
                    raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "大模型流式连接中断") from exc
                reason, instructed = "流式连接异常", None

            wait, delay = _next_wait(delay, instructed)
            logger.warning("大模型 %s，%.1f 秒后重试（第 %d 次）", reason, wait, attempt + 1)
            await asyncio.sleep(wait)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()


class ModelProvider:
    """管理共享 HTTP 连接池并按请求参数派生 AsyncLLMClient。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._base_config: LLMConfig | None = None
        self._http_client: httpx.AsyncClient | None = None

    def _shared_http(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.settings.deepseek_timeout, connect=15.0)
            )
        return self._http_client

    def prepare(self) -> bool:
        """校验大模型密钥配置是否就绪。"""
        if self._base_config is not None:
            return True
        try:
            self._base_config = LLMConfig.from_settings(self.settings)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _create_client(self, *, model: str = "", thinking: bool = False) -> AsyncLLMClient:
        base = self._base_config or LLMConfig.from_settings(self.settings)
        self._base_config = base
        cfg = replace(base, model=model.strip() or base.model, thinking=bool(thinking))
        return AsyncLLMClient(cfg, http_client=self._shared_http())

    def select_chat_model(self, options: AnswerOptions | None = None) -> AsyncLLMClient:
        if options is None:
            return self._create_client()
        return self._create_client(model=options.model, thinking=options.thinking)

    def select_auxiliary_model(self) -> AsyncLLMClient:
        return self._create_client(model=self.settings.fast_model, thinking=False)

    async def aclose(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
            self._http_client = None
