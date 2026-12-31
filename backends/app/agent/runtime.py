"""原生 Python 顶层问答运行时：ReAct 工具循环、MCP 缓存懒连接、预算守卫与答案落盘。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..client.llm_client import AsyncLLMClient, ModelProvider
from ..client.mcp_client import MCPManager
from ..common.exceptions import AppError, error_message
from ..common.models import (
    AgentEvent,
    AnswerOptions,
    EventSink,
    LLMToolResponse,
    ToolCallRequest,
)
from ..config.settings import WORKSPACE_DIR, Settings
from ..rag.reranker import make_comparison_retriever
from ..rag.retriever import HybridRetriever
from ..repository.session_repo import SessionRepository
from ..tools.registry import MCPToolAdapter, ToolRegistry, register_native_tools
from .context import AgentContextManager
from .executor import ToolExecutor, to_openai_tools
from .prompts import PLAN_PROMPT
from .skills import SkillLoader
from .synthesizer import AnswerSynthesizer, is_regulatory_question

logger = logging.getLogger(__name__)

MAX_PLANNER_ROUNDS = 16
MAX_PLANNER_CALLS = 20
MAX_PLANNER_SECONDS = 240.0
MAX_SYNTHESIS_SECONDS = 180.0
MCP_SCHEMA_CACHE_TTL = 300.0

_SAFE_SCOPE_RE = re.compile(r"[^A-Za-z0-9_-]+")


def resolve_job_workspace(workspace_root: Path, sid: str, request_id: str) -> tuple[Path, str]:
    """为单次任务分配隔离工作区 `workspace/<session>/<request>/`，返回 (绝对路径, 相对 scope)。"""
    base = Path(workspace_root).resolve()
    safe_sid = _SAFE_SCOPE_RE.sub("_", sid.strip()).strip("_")[:64] or "session"
    safe_req = _SAFE_SCOPE_RE.sub("_", request_id.strip()).strip("_")[:64] or "job"
    scope = f"{safe_sid}/{safe_req}"
    target = (base / scope).resolve()
    if not target.is_relative_to(base):
        raise ValueError("任务工作区路径越界")
    return target, scope


def normalize_answer_options(options: AnswerOptions | dict[str, Any] | None) -> AnswerOptions:
    """将 dict 或 AnswerOptions 统一转为强类型 AnswerOptions。"""
    return AnswerOptions.normalize(options)


def _normalize_raw_tool_calls(
    response: LLMToolResponse, calls: list[ToolCallRequest]
) -> list[dict[str, Any]]:
    """确保每条 assistant.tool_calls 记录带确定性 id，与后续 tool 消息一一对应。"""
    if len(response.raw_tool_calls) == len(calls):
        return [
            {**item, "id": str(item.get("id") or f"call_{i}")}
            for i, item in enumerate(response.raw_tool_calls)
        ]
    return [
        {
            "id": call.id or f"call_{i}",
            "type": "function",
            "function": {
                "name": call.name,
                "arguments": json.dumps(call.arguments or {}, ensure_ascii=False),
            },
        }
        for i, call in enumerate(calls)
    ]


class _TrackedAuxClient:
    """轻量包装辅助模型客户端，自动统计 RAG 规划/精排调用次数、Token 用量并发送 llm_call 事件。"""

    def __init__(self, inner: AsyncLLMClient, ctx: AgentContextManager, on_stage: Callable[..., None] | None = None) -> None:
        self._inner = inner
        self._ctx = ctx
        self._on_stage = on_stage

    async def complete_json(self, *args: Any, **kwargs: Any) -> Any:
        self._ctx.auxiliary_calls += 1
        t0 = time.perf_counter()
        resp = await self._inner.complete_json(*args, **kwargs)
        self._ctx.record_usage(resp.usage)
        if self._on_stage is not None:
            self._on_stage(
                "llm_call",
                phase="auxiliary",
                model=resp.model,
                prompt_tokens=resp.usage.prompt_tokens,
                completion_tokens=resp.usage.completion_tokens,
                cache_hit_tokens=resp.usage.prompt_cache_hit_tokens,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            )
        return resp

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


class _EventTracker:
    """统一转发 AgentEvent 并自动记录首字延迟（TTFT / 思考 / 正文）。"""

    def __init__(self, sink: EventSink | None, started_at: float) -> None:
        self._sink = sink or (lambda _ev: None)
        self._started = started_at
        self.ttft_ms: float | None = None
        self.first_thinking_ms: float | None = None
        self.first_answer_ms: float | None = None

    def emit(self, event: AgentEvent) -> None:
        if event.type == "token" and event.data.get("delta"):
            elapsed = (time.perf_counter() - self._started) * 1000.0
            if self.ttft_ms is None:
                self.ttft_ms = elapsed
            channel = event.data.get("channel", "answer")
            if channel == "thinking" and self.first_thinking_ms is None:
                self.first_thinking_ms = elapsed
            elif channel == "answer" and self.first_answer_ms is None:
                self.first_answer_ms = elapsed
        self._sink(event)

    def stage(self, stage: str, **data: Any) -> None:
        self.emit(AgentEvent.stage_event(stage, **data))

    def forward_dict(self, payload: dict[str, Any]) -> None:
        stage = str(payload.get("stage") or "stage")
        self.stage(stage, **{k: v for k, v in payload.items() if k != "stage"})


class AgentRuntime:
    """统一 Agent 运行时：MCP 缓存懒连接、单状态源 ReAct 循环、预算守卫与全链路指标。"""

    def __init__(
        self,
        *,
        settings: Settings,
        session_repo: SessionRepository,
        retriever: HybridRetriever,
        file_storage: Any | None = None,
    ) -> None:
        self.settings = settings
        self.session_repo = session_repo
        self.retriever = retriever
        self.file_storage = file_storage
        self.model_provider = ModelProvider(settings)
        self.skill_loader = SkillLoader()
        self.workspace_root = Path(getattr(file_storage, "workspace_dir", None) or WORKSPACE_DIR)
        # 按 MCP 服务名保存 (写入时间戳, 工具 Schema 列表)
        self._mcp_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}

    def prepare(self) -> bool:
        return self.model_provider.prepare()

    def available_skills(self) -> list[dict[str, str]]:
        return self.skill_loader.catalog()

    def _cache_server(self, server: str, items: list[dict[str, Any]]) -> None:
        self._mcp_cache[server] = (time.monotonic(), [dict(i) for i in items])

    def seed_mcp_cache(
        self, remotes: list[dict[str, Any]], *, failed_servers: set[str] | None = None
    ) -> int:
        """按 MCP 服务分组写入 Schema 缓存（启动零网络预热与运行期发现共用）。"""
        failed = failed_servers or set()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in remotes:
            server = item.get("server") or item["name"].split("__", 1)[0]
            if server not in failed:
                grouped.setdefault(server, []).append(dict(item))
        for server, items in grouped.items():
            self._cache_server(server, items)
        return sum(len(v) for v in grouped.values())

    async def _attach_mcp_tools(
        self,
        *,
        registry: ToolRegistry,
        mcp_tools: MCPManager,
        exclude_servers: set[str],
        ctx: AgentContextManager,
        on_event: Callable[[dict[str, Any]], None],
    ) -> None:
        """命中缓存的服务零连接懒注册，未命中/过期的服务即时发现并回写缓存。"""
        adapter = MCPToolAdapter(registry, mcp_tools)
        now = time.monotonic()
        disabled = exclude_servers | self.settings.disabled_mcp_servers
        targets = {
            name
            for name, entry in mcp_tools.servers.items()
            if not entry.get("disabled") and name not in disabled
        }
        hits = {
            name
            for name in targets
            if name in self._mcp_cache and (now - self._mcp_cache[name][0]) < MCP_SCHEMA_CACHE_TTL
        }
        misses = targets - hits

        if hits:
            cached = [dict(item) for srv in sorted(hits) for item in self._mcp_cache[srv][1]]
            adapter.register_cached(
                cached,
                exclude_servers=disabled,
                on_event=on_event,
                on_connect=lambda _srv: setattr(ctx, "mcp_connections_created", ctx.mcp_connections_created + 1),
                on_connect_ms=lambda ms: setattr(ctx, "mcp_connect_ms", ctx.mcp_connect_ms + ms),
                on_schema_refresh=self._cache_server,
            )

        if misses:
            ctx.mcp_schema_cache_hit = False
            t0 = time.perf_counter()
            remotes = await adapter.discover(server_names=misses, exclude_servers=disabled, on_event=on_event)
            ctx.mcp_connect_ms += (time.perf_counter() - t0) * 1000.0
            failed = set(mcp_tools.errors)
            ctx.mcp_connections_created += len(misses - failed)
            self.seed_mcp_cache(remotes, failed_servers=failed)
        else:
            ctx.mcp_schema_cache_hit = bool(hits)

    async def _run_tool_loop(
        self,
        *,
        client: AsyncLLMClient,
        compact_client: AsyncLLMClient,
        executor: ToolExecutor,
        ctx: AgentContextManager,
        catalog: list[dict[str, Any]],
        extra_ctx: dict[str, Any] | None,
        tracker: _EventTracker,
    ) -> str:
        """核心 ReAct 规划循环：预算裁剪 -> 流式模型调用 -> 工具批执行 -> 终止条件检查。"""
        request_time = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        openai_tools = to_openai_tools(catalog)
        allowed_names = {item["name"] for item in catalog}
        deadline = asyncio.get_running_loop().time() + MAX_PLANNER_SECONDS
        streamed_answer = False

        def build_messages() -> list[dict[str, Any]]:
            return ctx.build_tool_messages(PLAN_PROMPT, current_time=request_time, extra_context=extra_ctx)

        def reset_streamed() -> None:
            nonlocal streamed_answer
            if streamed_answer:
                tracker.stage("answer_reset")
                streamed_answer = False

        try:
            async with asyncio.timeout_at(deadline):
                while True:
                    # 1. 循环保护：连续失败过多或到达轮次/调用上限
                    if ctx.should_halt_for_stagnation():
                        tracker.stage("loop_guard", failures=ctx.consecutive_failures)
                        ctx.observations.append({"assessment": "连续多次调用失败或重复，已自动停止循环并整理现有结果"})
                        return ""
                    if ctx.current_turn_index >= MAX_PLANNER_ROUNDS or ctx.planner_calls >= MAX_PLANNER_CALLS:
                        tracker.stage("loop_guard", failures=ctx.consecutive_failures)
                        ctx.observations.append({"assessment": "已达到单次任务最大轮次或模型调用上限，已自动停止循环并整理现有结果"})
                        return ""

                    # 2. 拼装消息并执行软/硬 Token 预算压缩
                    messages = build_messages()
                    if await ctx.maybe_compact(compact_client, openai_tools, messages=messages, on_event=tracker.stage):
                        messages = build_messages()
                    prev_compactions = ctx.compaction_count
                    if not ctx.enforce_hard_limit(messages, openai_tools):
                        tracker.stage("loop_guard", failures=ctx.consecutive_failures, token_limit=True)
                        ctx.observations.append({"assessment": "上下文已达到硬性 Token 上限，停止继续扩展并整理现有结果"})
                        return ""
                    if ctx.compaction_count != prev_compactions:
                        messages = build_messages()

                    # 3. 发起流式规划（直接实时流式推送思考与正文）
                    tracker.stage("planning", round=ctx.current_turn_index + 1)
                    ctx.planner_calls += 1
                    t_llm = time.perf_counter()
                    final_resp: LLMToolResponse | None = None
                    streamed_answer = False
                    try:
                        async for chunk in client.stream_chat(messages, tools=openai_tools):
                            if chunk.delta:
                                if chunk.channel == "answer":
                                    streamed_answer = True
                                tracker.emit(AgentEvent.token_event(chunk.delta, channel=chunk.channel))
                            if chunk.response is not None:
                                final_resp = chunk.response
                    except AppError as exc:
                        reset_streamed()
                        if not exc.retryable:
                            raise
                        msg = "工具规划未成功：" + error_message(exc)
                        ctx.record_note(msg, is_failure=True)
                        ctx.observations.append({"assessment": msg})
                        continue
                    except (RuntimeError, ValueError, KeyError, TypeError) as exc:
                        reset_streamed()
                        msg = "工具规划未成功：" + error_message(exc)
                        ctx.record_note(msg, is_failure=True)
                        ctx.observations.append({"assessment": msg})
                        continue

                    if final_resp is None:
                        reset_streamed()
                        ctx.record_note("工具规划未返回完整响应", is_failure=True)
                        ctx.observations.append({"assessment": "工具规划未返回完整响应"})
                        continue

                    ctx.record_usage(final_resp.usage)
                    tracker.stage(
                        "llm_call",
                        phase="planner",
                        model=final_resp.model,
                        prompt_tokens=final_resp.usage.prompt_tokens,
                        completion_tokens=final_resp.usage.completion_tokens,
                        cache_hit_tokens=final_resp.usage.prompt_cache_hit_tokens,
                        latency_ms=round((time.perf_counter() - t_llm) * 1000.0, 1),
                    )

                    # 4. 无工具调用：正常结束直接返回正文，非正常截断转兜底合成
                    if not final_resp.tool_calls:
                        reason = str(final_resp.finish_reason or "").strip().lower()
                        if reason and reason not in ("stop", "end_turn"):
                            ctx.observations.append(
                                {"assessment": f"规划回复非正常结束（finish_reason={reason}），转为完整回答生成"}
                            )
                            reset_streamed()
                            return ""
                        return final_resp.content.strip()

                    # 5. 有工具调用：清空本轮过渡正文，执行工具批次并追加到上下文
                    reset_streamed()
                    tool_cards = await executor.execute_batch(
                        final_resp.tool_calls, allowed_names, ctx, deadline=deadline
                    )
                    ctx.append_tool_turn(
                        final_resp.assistant_message,
                        _normalize_raw_tool_calls(final_resp, final_resp.tool_calls),
                        tool_cards,
                    )
        except TimeoutError:
            reset_streamed()
            tracker.stage("loop_guard", failures=ctx.consecutive_failures, timeout=True)
            ctx.observations.append({"assessment": "已达到单次任务规划时长上限，自动停止循环并整理现有结果"})
            return ""

    @staticmethod
    def _finalize(
        result: dict[str, Any],
        *,
        question: str,
        route: str,
        ctx: AgentContextManager,
        artifacts: list[dict[str, Any]],
        client: AsyncLLMClient,
        web_search: bool,
        request_id: str,
        workspace_scope: str,
        tracker: _EventTracker,
        total_latency_ms: float,
    ) -> dict[str, Any]:
        mode = (
            "evidence"
            if result.get("validation") == "evidence_grounded" and result.get("citations")
            else ("tools" if ctx.observations else "general_knowledge")
        )
        fmt = lambda v: round(v, 1) if v is not None else None  # noqa: E731
        result.update(
            question=question,
            route=route,
            answer_mode=mode,
            tool_calls=ctx.observations,
            evidence=ctx.evidence,
            artifacts=artifacts,
            map_overlays=list(ctx.map_overlays),
            context_stats={
                "request_id": request_id,
                "workspace_scope": workspace_scope,
                "ttft_ms": fmt(tracker.ttft_ms),
                "first_thinking_ms": fmt(tracker.first_thinking_ms),
                "first_answer_ms": fmt(tracker.first_answer_ms),
                "total_latency_ms": round(total_latency_ms, 1),
                "mcp_schema_cache_hit": ctx.mcp_schema_cache_hit,
                "mcp_connections_created": ctx.mcp_connections_created,
                "mcp_connect_ms": round(ctx.mcp_connect_ms, 1),
                "tool_execution_ms": round(ctx.tool_execution_ms, 1),
                "total_steps": ctx.step_count,
                "total_rounds": ctx.current_turn_index,
                "planner_calls": ctx.planner_calls,
                "auxiliary_calls": ctx.auxiliary_calls,
                "synthesis_calls": ctx.synthesis_calls,
                "model_calls": ctx.model_calls,
                "compaction_count": ctx.compaction_count,
                "prompt_tokens": ctx.total_prompt_tokens,
                "completion_tokens": ctx.total_completion_tokens,
                "cache_hit_tokens": ctx.total_cache_hit_tokens,
                "cache_hit_rate": (
                    round(ctx.total_cache_hit_tokens / ctx.total_prompt_tokens, 4)
                    if ctx.total_prompt_tokens > 0
                    else 0.0
                ),
            },
            request_options={
                "model": client.model_name,
                "thinking": client.thinking,
                "web_search": web_search,
                "skills": ctx.loaded_skills,
            },
        )
        return result

    async def answer(
        self,
        sid: str,
        question: str,
        *,
        options: AnswerOptions | dict[str, Any] | None = None,
        map_context: dict[str, Any] | None = None,
        on_event: EventSink | None = None,
        request_id: str | None = None,
        persist: bool = True,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """执行完整一轮问答：加载历史与技能 -> 工具规划循环 -> 答案合成校验 -> 落盘返回。"""
        if not question.strip():
            raise ValueError("问题不能为空")

        req_id = (request_id or "").strip() or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        tracker = _EventTracker(on_event, started)
        opts = normalize_answer_options(options)

        # 1. 准备会话历史、模型客户端与任务工作区
        loaded_history = (
            list(history)
            if history is not None
            else (
                await asyncio.to_thread(self.session_repo.history, sid)
                if persist or await asyncio.to_thread(self.session_repo.exists, sid)
                else []
            )
        )
        client = self.model_provider.select_chat_model(opts)
        fast_client = self.model_provider.select_auxiliary_model()
        job_workspace, workspace_scope = resolve_job_workspace(self.workspace_root, sid, req_id)
        ctx = AgentContextManager.create(question, loaded_history, workspace_dir=job_workspace)

        def activate_skill(name: str, body: str) -> None:
            ctx.activate_skill(name, body)
            tracker.stage("skill_loaded", skill=name)

        for skill, body in await asyncio.to_thread(self.skill_loader.load_selected, list(opts.skills)):
            activate_skill(skill.name, body)

        available_skills = await asyncio.to_thread(self.skill_loader.catalog)
        extra_ctx: dict[str, Any] = {}
        if available_skills:
            extra_ctx["available_skills"] = available_skills
        if map_context:
            serialized_ctx = json.dumps(map_context, ensure_ascii=False, default=str)
            if len(serialized_ctx) <= 4000:
                extra_ctx["active_map_context"] = map_context
            else:
                extra_ctx["active_map_context"] = {
                    "type": map_context.get("type"),
                    "label": map_context.get("label"),
                    "summary": serialized_ctx[:3800],
                }
        extra_ctx_opt = extra_ctx or None

        # 2. 规划循环：在 MCPManager 上下文内挂载原生与 MCP 工具，结束后立即释放 MCP 连接
        service_warnings: dict[str, str] = {}
        direct_reply = ""
        mcp_finished = False
        try:
            async with MCPManager(settings=self.settings, workspace_scope=workspace_scope) as mcp_tools:
                registry = ToolRegistry()
                register_native_tools(
                    registry,
                    retriever=self.retriever,
                    file_storage=self.file_storage,
                    skill_loader=self.skill_loader,
                    loaded_skills=ctx.active_skills,
                    on_skill_loaded=activate_skill,
                    comparison_retriever=make_comparison_retriever(
                        _TrackedAuxClient(fast_client, ctx, on_stage=tracker.stage)  # type: ignore[arg-type]
                    ),
                    default_strategy=self.settings.retrieval_strategy,
                    enable_shell=self.settings.enable_shell,
                    workspace_dir=ctx.workspace_dir,
                    extra_read_roots=(self.skill_loader.root,),
                )
                await self._attach_mcp_tools(
                    registry=registry,
                    mcp_tools=mcp_tools,
                    exclude_servers=set() if opts.web_search else {"deepseek"},
                    ctx=ctx,
                    on_event=tracker.forward_dict,
                )
                executor = ToolExecutor(registry, web_search=opts.web_search, on_stage=tracker.stage)
                direct_reply = await self._run_tool_loop(
                    client=client,
                    compact_client=fast_client,
                    executor=executor,
                    ctx=ctx,
                    catalog=registry.catalog(include_web=opts.web_search),
                    extra_ctx=extra_ctx_opt,
                    tracker=tracker,
                )
                # 法规类问题若规划轮跳过检索尝试直答，强制补查一次本地法规库，避免凭记忆输出法律结论
                if not ctx.evidence and not ctx.observations and is_regulatory_question(question):
                    tracker.stage("answer_reset")
                    direct_reply = ""
                    await executor.execute_batch(
                        [ToolCallRequest(id="reg_fallback_search", name="knowledge_search", arguments={"query": question, "top_k": 5})],
                        {"knowledge_search"},
                        ctx,
                    )
                service_warnings = dict(mcp_tools.errors)
                mcp_finished = True
        except Exception as exc:
            if not mcp_finished:
                raise
            logger.warning("MCP 连接释放异常（已忽略并继续合成回答）：%s", exc)

        # 3. 最终答案合成与来源整理
        synthesizer = AnswerSynthesizer(
            client,
            history=ctx.history,
            on_event=tracker.stage,
            on_token=tracker.emit,
            on_usage=ctx.record_usage,
            on_model_call=lambda: setattr(ctx, "synthesis_calls", ctx.synthesis_calls + 1),
            skill_instructions_provider=lambda: ctx.skill_instructions,
        )
        artifacts = ctx.collect_artifacts()
        summary = ctx.synthesis_summary() if ctx.step_count > 0 else None
        async with asyncio.timeout(MAX_SYNTHESIS_SECONDS):
            synthesized, route = await synthesizer.synthesize(
                question,
                direct_reply=direct_reply,
                observations=ctx.observations,
                evidence=ctx.evidence,
                artifacts=artifacts,
                summary=summary,
            )

        # 4. 封装统计指标、打日志并落盘
        total_ms = (time.perf_counter() - started) * 1000.0
        result = self._finalize(
            synthesized,
            question=question,
            route=route,
            ctx=ctx,
            artifacts=artifacts,
            client=client,
            web_search=opts.web_search,
            request_id=req_id,
            workspace_scope=workspace_scope,
            tracker=tracker,
            total_latency_ms=total_ms,
        )
        result["service_warnings"] = service_warnings
        logger.info(
            "[AGENT] req=%s model=%s route=%s cache_hit=%s mcp_conns=%d "
            "planner=%d aux=%d synth=%d tools=%d ttft=%s total=%.1fms",
            req_id,
            client.model_name,
            route,
            ctx.mcp_schema_cache_hit,
            ctx.mcp_connections_created,
            ctx.planner_calls,
            ctx.auxiliary_calls,
            ctx.synthesis_calls,
            len(ctx.observations),
            result["context_stats"]["ttft_ms"],
            total_ms,
        )
        if persist:
            await asyncio.to_thread(self.session_repo.append, sid, question, result)
        return result

    async def aclose(self) -> None:
        await self.model_provider.aclose()
