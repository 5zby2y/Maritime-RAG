"""基于事件监听的零侵入 Langfuse 5.x 追踪器：通过外挂 EventSink 采集 Agent 全链路。"""

from __future__ import annotations

import logging
import os
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)

_CLIENT: Any = None
_INITIALIZED = False


def get_langfuse(settings: Any = None) -> Any | None:
    """按需初始化全局 Langfuse 客户端；未配置密钥时返回 None（零开销关闭）。"""
    global _CLIENT, _INITIALIZED
    if _INITIALIZED:
        return _CLIENT
    _INITIALIZED = True

    if settings is not None:
        pub = settings.langfuse_public_key.strip()
        sec = settings.langfuse_secret_key.get_secret_value().strip()
        base_url = settings.langfuse_base_url.strip()
    else:
        pub = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        sec = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
        base_url = (os.getenv("LANGFUSE_BASE_URL") or "https://cloud.langfuse.com").strip()

    if not (pub and sec):
        return None
    try:
        from langfuse import Langfuse

        _CLIENT = Langfuse(public_key=pub, secret_key=sec, base_url=base_url)
        logger.info("Langfuse 可观测性已启用：%s", base_url)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse 初始化失败，已自动降级关闭：%s", exc)
    return _CLIENT


def flush_traces() -> None:
    """应用退出或评测结束时刷新缓冲中的追踪事件。"""
    if _CLIENT is not None:
        try:
            _CLIENT.flush()
        except Exception:  # noqa: BLE001
            pass


class AgentTraceObserver:
    """外挂式 Agent 生命周期观察者：按 call_id 精确关联并发工具 Span，并记录单次 LLM 调用与阶段耗时。"""

    def __init__(self, client: Any = None, root_span: Any = None) -> None:
        self._client = client
        self._root = root_span
        self._open_by_id: dict[str, Any] = {}
        self._open_by_name: dict[str, deque[Any]] = {}
        self._stage_span: Any = None
        self._llm_generations_recorded = 0
        self.trace_id: str | None = root_span.trace_id if root_span is not None else None

    def _pop_tool_span(self, tool: str, call_id: str) -> Any | None:
        if call_id and call_id in self._open_by_id:
            return self._open_by_id.pop(call_id)
        q = self._open_by_name.get(tool)
        return q.popleft() if q else None

    def on_event(self, event: Any) -> None:
        """响应标准 AgentEvent（仅关注阶段、工具与 llm_call 事件，忽略高频 token 增量）。"""
        if self._client is None or event.type != "stage":
            return
        stage, data = event.stage, event.data

        if stage == "tool_running":
            tool = str(data.get("tool") or "tool")
            call_id = str(data.get("call_id") or "")
            span = self._client.start_observation(
                name=tool,
                as_type="tool",
                input=data.get("arguments"),
                metadata={"call_id": call_id} if call_id else None,
            )
            if call_id:
                self._open_by_id[call_id] = span
            else:
                self._open_by_name.setdefault(tool, deque()).append(span)
        elif stage in ("tool_complete", "tool_failed"):
            tool = str(data.get("tool") or "tool")
            call_id = str(data.get("call_id") or "")
            if span := self._pop_tool_span(tool, call_id):
                if stage == "tool_failed":
                    span.update(level="ERROR", status_message=str(data.get("error") or "tool failed"))
                else:
                    span.update(output={"sources": data.get("sources", 0)})
                span.end()
        elif stage == "llm_call":
            prompt_tok = int(data.get("prompt_tokens") or 0)
            comp_tok = int(data.get("completion_tokens") or 0)
            gen = self._client.start_observation(
                name=f"llm_{data.get('phase') or 'call'}",
                as_type="generation",
                model=str(data.get("model") or ""),
                usage_details={
                    "input": prompt_tok,
                    "output": comp_tok,
                    "total": prompt_tok + comp_tok,
                    "input_cached": int(data.get("cache_hit_tokens") or 0),
                },
                metadata={"latency_ms": data.get("latency_ms"), "phase": data.get("phase")},
            )
            gen.end()
            self._llm_generations_recorded += 1
        elif stage in ("planning", "generating", "validating", "compacting_context"):
            self._close_stage()
            self._stage_span = self._client.start_observation(name=stage, as_type="span", metadata=data or None)

    def wrap_event_sink(self, downstream: Callable[[Any], None] | None = None) -> Callable[[Any], None]:
        """组合外部事件回调，并彻底隔离追踪异常，避免影响主业务事件转发。"""
        if self._client is None:
            return downstream or (lambda _ev: None)

        def _sink(event: Any) -> None:
            try:
                self.on_event(event)
            except Exception as exc:  # noqa: BLE001
                logger.debug("可观测事件记录异常（已隔离）：%s", exc)
            if downstream is not None:
                downstream(event)

        return _sink

    def _close_stage(self) -> None:
        if self._stage_span is not None:
            self._stage_span.end()
            self._stage_span = None

    def _close_pending(self) -> None:
        self._close_stage()
        for span in self._open_by_id.values():
            span.end()
        self._open_by_id.clear()
        for q in self._open_by_name.values():
            while q:
                q.popleft().end()
        self._open_by_name.clear()

    def finish(self, result: dict[str, Any] | None = None, *, error: str | None = None) -> None:
        """在问答结束时回填根 Span 输出、Token 用量与 trace_id。"""
        if self._client is None or self._root is None:
            return
        try:
            self._close_pending()
            if error:
                self._root.update(level="ERROR", status_message=error)
                return
            if not result:
                return

            stats = result.setdefault("context_stats", {})
            if self.trace_id:
                stats["trace_id"] = self.trace_id

            model_name = str((result.get("request_options") or {}).get("model") or result.get("model") or "")
            prompt_tok = int(stats.get("prompt_tokens") or 0)
            comp_tok = int(stats.get("completion_tokens") or 0)
            # 若运行期间未采集到单次 llm_call 事件，再兜底写入一次汇总 generation 避免重复计费
            if self._llm_generations_recorded == 0 and (prompt_tok or comp_tok):
                gen = self._client.start_observation(
                    name="llm_summary",
                    as_type="generation",
                    model=model_name,
                    usage_details={
                        "input": prompt_tok,
                        "output": comp_tok,
                        "total": prompt_tok + comp_tok,
                        "input_cached": int(stats.get("cache_hit_tokens") or 0),
                    },
                    metadata={k: stats.get(k) for k in ("planner_calls", "auxiliary_calls", "synthesis_calls", "ttft_ms")},
                )
                gen.end()

            self._root.update(
                output={
                    "answer": str(result.get("answer") or "")[:2000],
                    "status": result.get("status"),
                    "validation": result.get("validation"),
                    "route": result.get("route"),
                    "model": model_name,
                    "citations": len(result.get("citations") or ()),
                },
                metadata=stats,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse finish 上报异常（已隔离）：%s", exc)


@contextmanager
def trace_agent_run(
    *,
    question: str,
    session_id: str,
    request_id: str = "",
    options: dict[str, Any] | None = None,
    settings: Any = None,
) -> Iterator[AgentTraceObserver]:
    """外层上下文管理器：开启一次完整的 Agent Trace，未启用 Langfuse 时零开销透传。"""
    client = get_langfuse(settings)
    if client is None:
        yield AgentTraceObserver()
        return
    with client.start_as_current_observation(
        name="maritime_agent",
        as_type="agent",
        input={"question": question, "session_id": session_id, "options": options or {}},
        metadata={"request_id": request_id} if request_id else None,
    ) as root:
        obs = AgentTraceObserver(client, root)
        try:
            yield obs
        except Exception as exc:
            obs.finish(error=str(exc))
            raise
        finally:
            try:
                obs._close_pending()
            except Exception:  # noqa: BLE001
                pass


def report_scores(trace_id: str | None, scores: dict[str, float], *, comment: str = "", settings: Any = None) -> None:
    """将业务规则或 Ragas 评分写入指定 Langfuse Trace。"""
    client = get_langfuse(settings)
    if client is None or not trace_id:
        return
    for name, val in scores.items():
        try:
            client.create_score(trace_id=trace_id, name=name, value=float(val), data_type="NUMERIC", comment=comment or None)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Langfuse create_score(%s) 失败：%s", name, exc)


def sync_dataset(dataset_name: str, cases: list[dict[str, Any]], *, settings: Any = None) -> None:
    """将本地 JSONL 评测集幂等同步至 Langfuse Dataset（按 case['id'] 去重）。"""
    client = get_langfuse(settings)
    if client is None:
        return
    try:
        client.create_dataset(name=dataset_name, description="Maritime-RAG 海事评测集")
    except Exception:  # noqa: BLE001
        pass
    for case in cases:
        client.create_dataset_item(
            dataset_name=dataset_name,
            id=f"{dataset_name}_{case['id']}",
            input={"question": case["question"], "category": case.get("category"), "mode": case.get("mode")},
            expected_output={"reference": case.get("reference", ""), "expected_tools": case.get("expected_tools")},
            metadata={k: v for k, v in case.items() if k not in ("question", "reference")},
        )
    logger.info("已同步 %d 道评测题至 Langfuse Dataset：%s", len(cases), dataset_name)
