"""LangChain ChatOpenAI-backed DeepSeek client and model configuration."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import weakref
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx
import openai
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from pydantic import ValidationError as PydanticValidationError

from ..core.settings import ENV_FILE, read_env

logger = logging.getLogger(__name__)

API_BASE_URL = "https://api.deepseek.com"
API_URL = f"{API_BASE_URL}/chat/completions"
RETRY_ATTEMPTS = 2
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


def to_langchain_messages(messages: list[dict | BaseMessage]) -> list[BaseMessage]:
    """Convert OpenAI-style dict messages into LangChain BaseMessage objects preserving tool_call_ids."""
    result: list[BaseMessage] = []
    for item in messages:
        if isinstance(item, BaseMessage):
            result.append(item)
            continue
        role = item.get("role")
        content = str(item.get("content") or "")
        if role == "system":
            result.append(SystemMessage(content=content))
        elif role == "user":
            result.append(HumanMessage(content=content))
        elif role == "assistant":
            lc_tool_calls = []
            for raw in item.get("tool_calls") or []:
                if isinstance(raw, dict) and "function" in raw:
                    fn = raw["function"]
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = (
                            json.loads(raw_args)
                            if isinstance(raw_args, str)
                            else raw_args
                        )
                    except ValueError:
                        parsed_args = {}
                    lc_tool_calls.append(
                        {
                            "id": str(raw.get("id") or ""),
                            "name": str(fn.get("name") or ""),
                            "args": parsed_args if isinstance(parsed_args, dict) else {},
                            "type": "tool_call",
                        }
                    )
                elif isinstance(raw, dict) and "name" in raw:
                    raw_args = raw.get("args")
                    if raw_args is None:
                        raw_args = raw.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args)
                        except ValueError:
                            parsed_args = {}
                    else:
                        parsed_args = raw_args
                    lc_tool_calls.append(
                        {
                            "id": str(raw.get("id") or ""),
                            "name": str(raw["name"]),
                            "args": parsed_args if isinstance(parsed_args, dict) else {},
                            "type": "tool_call",
                        }
                    )
            result.append(AIMessage(content=content, tool_calls=lc_tool_calls))
        elif role == "tool":
            result.append(
                ToolMessage(
                    content=content,
                    tool_call_id=str(item.get("tool_call_id") or ""),
                )
            )
    return result


def _extract_usage(message: AIMessage) -> dict[str, Any]:
    """Normalize LangChain usage_metadata & DeepSeek token_usage (including KV cache hit tokens)."""
    meta = message.response_metadata if isinstance(message.response_metadata, dict) else {}
    token_usage = meta.get("token_usage") if isinstance(meta.get("token_usage"), dict) else {}
    usage: dict[str, Any] = dict(token_usage)
    um = getattr(message, "usage_metadata", None)
    if isinstance(um, dict):
        usage.setdefault("prompt_tokens", um.get("input_tokens", 0))
        usage.setdefault("completion_tokens", um.get("output_tokens", 0))
        usage.setdefault("total_tokens", um.get("total_tokens", 0))
        details = um.get("input_token_details")
        if isinstance(details, dict) and "cache_read" in details:
            usage.setdefault("prompt_cache_hit_tokens", details["cache_read"])
    return usage


def _extract_content_text(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content or "")


def _parse_ai_tool_response(message: AIMessage, fallback_model: str) -> dict[str, Any]:
    meta = message.response_metadata if isinstance(message.response_metadata, dict) else {}
    parsed_calls: list[dict[str, Any]] = []
    raw_calls: list[dict[str, Any]] = []
    invalid_calls: list[dict[str, Any]] = []

    for idx, call in enumerate(message.tool_calls or []):
        call_id = str(call.get("id") or f"call_{idx}")
        name = str(call.get("name") or "")
        args = call.get("args")
        if isinstance(args, dict):
            parsed_calls.append({"id": call_id, "name": name, "arguments": args})
            raw_args_str = json.dumps(args, ensure_ascii=False)
        else:
            err = "工具参数必须为 JSON 对象"
            parsed_calls.append(
                {
                    "id": call_id,
                    "name": name,
                    "arguments": args,
                    "invalid_error": f"工具调用参数解析失败：{err}",
                }
            )
            invalid_calls.append(
                {"id": call_id, "name": name, "args": args, "error": err}
            )
            raw_args_str = (
                args
                if isinstance(args, str)
                else json.dumps(args if args is not None else {}, ensure_ascii=False)
            )
        raw_calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name or "invalid_tool",
                    "arguments": raw_args_str,
                },
            }
        )

    for idx, inv in enumerate(getattr(message, "invalid_tool_calls", None) or []):
        if not isinstance(inv, dict):
            continue
        call_id = str(inv.get("id") or f"invalid_call_{len(parsed_calls) + idx}")
        name = str(inv.get("name") or "")
        raw_args = inv.get("args")
        err = str(inv.get("error") or "工具调用参数 JSON 格式无效")
        parsed_calls.append(
            {
                "id": call_id,
                "name": name,
                "arguments": raw_args,
                "invalid_error": f"工具调用参数解析失败：{err}",
            }
        )
        invalid_calls.append(
            {"id": call_id, "name": name, "args": raw_args, "error": err}
        )
        raw_calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name or "invalid_tool",
                    "arguments": (
                        raw_args
                        if isinstance(raw_args, str)
                        else json.dumps(
                            raw_args if raw_args is not None else {},
                            ensure_ascii=False,
                        )
                    ),
                },
            }
        )

    return {
        "content": _extract_content_text(message),
        "tool_calls": parsed_calls,
        "raw_tool_calls": raw_calls,
        "invalid_tool_calls": invalid_calls,
        "finish_reason": meta.get("finish_reason"),
        "model": meta.get("model_name") or fallback_model,
        "usage": _extract_usage(message),
        "ai_message": message,
    }


def _parse_json_response(message: AIMessage, fallback_model: str) -> dict[str, Any]:
    meta = message.response_metadata if isinstance(message.response_metadata, dict) else {}
    finish_reason = meta.get("finish_reason")
    if finish_reason not in (None, "stop"):
        raise RuntimeError("DeepSeek 返回了不完整或无效的 JSON 回答")
    try:
        data = json.loads(_extract_content_text(message))
        if not isinstance(data, dict):
            raise TypeError("object expected")
    except (ValueError, TypeError):
        raise RuntimeError("DeepSeek 返回了不完整或无效的 JSON 回答") from None
    return {
        "data": data,
        "model": meta.get("model_name") or fallback_model,
        "usage": _extract_usage(message),
    }


def _wrap_llm_error(exc: Exception) -> RuntimeError:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        logger.warning(
            "DeepSeek API request failed: status=%s error=%s",
            status,
            type(exc).__name__,
        )
        return RuntimeError(f"DeepSeek HTTP {status}；请检查密钥、余额和模型权限")
    logger.warning(
        "DeepSeek API request failed or timed out: error=%s",
        type(exc).__name__,
    )
    return RuntimeError("DeepSeek 请求失败或超时；请检查网络")


def _running_loop() -> tuple[int, asyncio.AbstractEventLoop | None]:
    try:
        loop = asyncio.get_running_loop()
        return id(loop), loop
    except RuntimeError:
        return 0, None


class DeepSeekClient:
    """DeepSeek LLM adapter backed by LangChain ChatOpenAI (sync + native async)."""

    def __init__(
        self,
        config: DeepSeekConfig,
        *,
        http_client: httpx.Client | None = None,
        http_async_client: httpx.AsyncClient | None = None,
    ):
        self.config = config
        self._http_client = http_client
        self._http_async_client = http_async_client
        self._models: dict[
            tuple[bool, bool, int],
            tuple[ChatOpenAI, weakref.ref[asyncio.AbstractEventLoop] | None],
        ] = {}

    def as_chat_model(
        self, *, thinking: bool = False, json_mode: bool = False
    ) -> ChatOpenAI:
        loop_id, loop = _running_loop()
        key = (bool(thinking), bool(json_mode), loop_id)
        entry = self._models.get(key)
        if entry is not None:
            cached_model, loop_ref = entry
            if loop is None and loop_ref is None:
                return cached_model
            if (
                loop is not None
                and loop_ref is not None
                and loop_ref() is loop
                and not loop.is_closed()
            ):
                return cached_model
            # Loop was closed or its memory address was reused; evict stale client.
            self._models.pop(key, None)
            root_sync = getattr(cached_model, "root_client", None)
            if root_sync is not None and self._http_client is None:
                try:
                    root_sync.close()
                except Exception:
                    pass

        extra_body: dict[str, Any] = {
            "thinking": {"type": "enabled" if thinking else "disabled"},
            "max_tokens": (
                self.config.thinking_max_tokens
                if thinking
                else self.config.max_tokens
            ),
        }
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "api_key": self.config.api_key,
            "base_url": API_BASE_URL,
            "temperature": 0.1,
            "timeout": self.config.timeout,
            "max_retries": RETRY_ATTEMPTS,
            "extra_body": extra_body,
        }
        if json_mode:
            kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
        if self._http_client is not None:
            kwargs["http_client"] = self._http_client
        if self._http_async_client is not None:
            kwargs["http_async_client"] = self._http_async_client
        model = ChatOpenAI(**kwargs)
        self._models[key] = (
            model,
            weakref.ref(loop) if loop is not None else None,
        )
        return model

    async def aclose(self) -> None:
        """Close cached sync/async OpenAI/httpx connection pools safely."""
        entries = list(self._models.values())
        self._models.clear()
        _, current_loop = _running_loop()
        for model, loop_ref in entries:
            root_async = getattr(model, "root_async_client", None)
            if root_async is not None:
                cached_loop = loop_ref() if loop_ref is not None else None
                if cached_loop is None or (
                    cached_loop is current_loop and not cached_loop.is_closed()
                ):
                    try:
                        await root_async.close()
                    except Exception:
                        logger.debug("关闭 DeepSeek 异步客户端失败", exc_info=True)
            root_sync = getattr(model, "root_client", None)
            if root_sync is not None:
                try:
                    root_sync.close()
                except Exception:
                    logger.debug("关闭 DeepSeek 同步客户端失败", exc_info=True)

    def complete_json(
        self, system: str, inputs: dict, *, thinking: bool | None = None
    ) -> dict:
        use_thinking = self.config.thinking if thinking is None else thinking
        model = self.as_chat_model(thinking=use_thinking, json_mode=True)
        messages = [
            SystemMessage(content=system),
            HumanMessage(content=json.dumps(inputs, ensure_ascii=False)),
        ]
        try:
            response = model.invoke(messages)
        except (openai.APIError, httpx.HTTPError, TimeoutError) as exc:
            raise _wrap_llm_error(exc) from None
        except PydanticValidationError as exc:
            logger.warning("DeepSeek JSON response validation failed: %s", type(exc).__name__)
            raise RuntimeError("DeepSeek 工具调用返回格式无效") from None
        return _parse_json_response(response, self.config.model)

    async def ainvoke_json(
        self, system: str, inputs: dict, *, thinking: bool | None = None
    ) -> dict:
        """True async LangChain JSON completion (supports cooperative asyncio cancellation)."""
        use_thinking = self.config.thinking if thinking is None else thinking
        model = self.as_chat_model(thinking=use_thinking, json_mode=True)
        messages = [
            SystemMessage(content=system),
            HumanMessage(content=json.dumps(inputs, ensure_ascii=False)),
        ]
        try:
            response = await model.ainvoke(messages)
        except (openai.APIError, httpx.HTTPError, TimeoutError) as exc:
            raise _wrap_llm_error(exc) from None
        except PydanticValidationError as exc:
            logger.warning("DeepSeek async JSON response validation failed: %s", type(exc).__name__)
            raise RuntimeError("DeepSeek 工具调用返回格式无效") from None
        return _parse_json_response(response, self.config.model)

    def complete_planning_json(self, system: str, inputs: dict) -> dict:
        """Keep short tool-routing JSON independent of answer thinking mode."""
        return self.complete_json(system, inputs, thinking=False)

    async def ainvoke_planning_json(self, system: str, inputs: dict) -> dict:
        """Async non-thinking JSON completion for context compaction and lightweight routing."""
        return await self.ainvoke_json(system, inputs, thinking=False)

    def complete_with_tools(
        self,
        messages: list[dict | BaseMessage],
        tools: list[Any],
        *,
        thinking: bool = False,
    ) -> dict:
        """LangChain ChatOpenAI.bind_tools() synchronous tool-calling invocation."""
        model = self.as_chat_model(thinking=thinking, json_mode=False)
        runnable = model.bind_tools(tools, tool_choice="auto") if tools else model
        lc_messages = to_langchain_messages(messages)
        try:
            response = runnable.invoke(lc_messages)
        except (openai.APIError, httpx.HTTPError, TimeoutError) as exc:
            raise _wrap_llm_error(exc) from None
        except PydanticValidationError as exc:
            logger.warning("DeepSeek tool response validation failed: %s", type(exc).__name__)
            raise RuntimeError("DeepSeek 工具调用返回格式无效") from None
        return _parse_ai_tool_response(response, self.config.model)

    async def ainvoke_with_tools(
        self,
        messages: list[dict | BaseMessage],
        tools: list[Any],
        *,
        thinking: bool = False,
    ) -> dict:
        """LangChain ChatOpenAI.bind_tools() async tool-calling invocation."""
        model = self.as_chat_model(thinking=thinking, json_mode=False)
        runnable = model.bind_tools(tools, tool_choice="auto") if tools else model
        lc_messages = to_langchain_messages(messages)
        try:
            response = await runnable.ainvoke(lc_messages)
        except (openai.APIError, httpx.HTTPError, TimeoutError) as exc:
            raise _wrap_llm_error(exc) from None
        except PydanticValidationError as exc:
            logger.warning("DeepSeek async tool response validation failed: %s", type(exc).__name__)
            raise RuntimeError("DeepSeek 工具调用返回格式无效") from None
        return _parse_ai_tool_response(response, self.config.model)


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
