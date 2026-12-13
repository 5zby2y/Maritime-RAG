"""Orchestrate a single question from tool discovery through answer synthesis."""

import asyncio
import re
from datetime import UTC, datetime

from ..core.exceptions import error_message
from ..rag.writer import AnswerWriter
from ..tools.knowledge_tool import list_local_knowledge_documents
from .context import AgentContextManager
from .executor import ToolExecutor, is_web_tool
from .messages import (
    PLAN_PROMPT,
    compact_local_docs,
    normalize_tool_calls,
    openai_tools,
)
from .skills import SkillLoader
from .synthesis import AnswerSynthesis

MAX_PLANNER_ROUNDS = 16
MAX_PLANNER_SECONDS = 240.0


GREETING = re.compile(
    r"(?:你好|您好|嗨|哈喽|早上好|下午好|晚上好|谢谢|多谢|再见|hello|hi|hey|thanks|thank you)[!！。.,，?？\s]*",
    re.IGNORECASE,
)


def is_greeting(question: str) -> bool:
    return bool(GREETING.fullmatch(question.strip()))


def _halt_reason(
    ctx: AgentContextManager, attempts: int, remaining: float
) -> str | None:
    if ctx.should_halt_for_stagnation():
        return "连续多次调用失败或重复，已自动停止循环并整理现有结果"
    if attempts >= MAX_PLANNER_ROUNDS or remaining <= 0:
        return "已达到单次任务最大轮次或时长上限，已自动停止循环并整理现有结果"
    return None


class AgentLoop:
    """Native Function Calling Agent with parallel tool execution and rolling compaction."""

    def __init__(
        self,
        tools,
        client,
        *,
        history=None,
        on_event=None,
        web_search=True,
        skills: list[str] | None = None,
        skill_loader=None,
        discover_tools=None,
    ):
        self.tools = tools
        self.client = client
        self.discover_tools = discover_tools
        self.on_event = on_event
        self.history = [dict(message) for message in (history or [])[-12:]]
        self.web_search = web_search
        self.executor = ToolExecutor(tools, self.event, web_search=web_search)
        self.requested_skills = list(skills or [])
        self.skill_loader = skill_loader if skill_loader is not None else SkillLoader()
        self.skill_instructions = ""
        self.loaded_skills: list[str] = []
        self.writer = AnswerWriter(client, history=self.history, on_event=self.event)

    def event(self, stage, **data):
        if self.on_event:
            self.on_event({"stage": stage, **data})

    async def _discover_catalog(self) -> list[dict]:
        if self.discover_tools is not None:
            exclude = set() if self.web_search else {"deepseek"}
            await self.discover_tools(
                None, exclude_servers=exclude, on_event=self.on_event
            )
        return [
            item
            for item in self.tools.catalog()
            if self.web_search or not is_web_tool(item["name"])
        ]

    def _load_explicit_skills(self) -> None:
        """Load explicitly selected skills from options; zero LLM calls."""
        selected = self.skill_loader.load_selected(self.requested_skills)
        self.loaded_skills = [skill.name for skill, _ in selected]
        self.skill_instructions = "\n\n".join(
            f"[{skill.name}]\n{instructions}" for skill, instructions in selected
        )
        self.writer.set_skill_instructions(self.skill_instructions)
        for name in self.loaded_skills:
            self.event("skill_loaded", skill=name)

    async def _plan(
        self,
        ctx: AgentContextManager,
        messages: list[dict],
        tools: list[dict],
        observations: list[dict],
    ) -> dict | None:
        """Record recoverable planner errors so the next iteration can retry."""
        try:
            response = await asyncio.to_thread(
                self.client.complete_with_tools, messages, tools, thinking=False
            )
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            message = "工具规划未成功：" + error_message(exc)
            ctx.record_note(message)
            observations.append({"assessment": message})
            return None
        ctx.record_usage(response.get("usage"))
        return response

    async def _run_tool_loop(
        self,
        ctx: AgentContextManager,
        *,
        planner_prompt: str,
        extra_planner_ctx: dict | None,
        catalog: list[dict],
        observations: list[dict],
        evidence: list[dict],
    ) -> str:
        """Repeat planning and execution, returning an empty reply when the writer must take over."""
        # Freeze request time and tool ordering for stable model input across rounds.
        request_time = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        clock = asyncio.get_running_loop().time
        deadline = clock() + MAX_PLANNER_SECONDS
        tools = openai_tools(catalog)
        allowed_names = {item["name"] for item in catalog}
        # Failed planning attempts consume a round without appending a tool turn.
        attempts = ctx.current_turn_index

        while True:
            if reason := _halt_reason(ctx, attempts, deadline - clock()):
                self.event("loop_guard", failures=ctx.consecutive_failures)
                observations.append({"assessment": reason})
                return ""

            await ctx.maybe_compact(self.client, catalog, on_event=self.event)
            if clock() >= deadline:
                continue
            attempts += 1
            self.event("planning", round=attempts)
            messages = ctx.build_tool_messages(
                planner_prompt,
                current_time=request_time,
                extra_context=extra_planner_ctx,
                skill_instructions=self.skill_instructions,
            )
            response = await self._plan(ctx, messages, tools, observations)
            if response is None:
                continue
            calls = response.get("tool_calls") or []
            if not calls:
                if response.get("finish_reason") == "length":
                    observations.append(
                        {"assessment": "规划回复因长度截断，转为完整回答生成"}
                    )
                    return ""
                return (response.get("content") or "").strip()

            cards = await self.executor.execute(
                calls,
                allowed_names,
                ctx,
                observations,
                evidence,
                remaining_seconds=max(0.0, deadline - clock()),
            )
            ctx.append_tool_turn(
                response.get("content") or "",
                normalize_tool_calls(response, calls),
                cards,
            )

    def _request_options(self) -> dict:
        config = getattr(self.client, "config", None)
        return {
            "model": getattr(config, "model", ""),
            "thinking": getattr(config, "thinking", False),
            "web_search": self.web_search,
            "skills": list(self.loaded_skills),
        }

    async def answer(self, question: str) -> dict:
        if not question.strip():
            raise ValueError("问题不能为空")

        self._load_explicit_skills()
        ctx = AgentContextManager.create(question, self.history)
        synthesis = AnswerSynthesis(ctx, self.writer, self._request_options())

        # Greetings need no tool connections or planning unless a skill was requested.
        if not self.loaded_skills and is_greeting(question):
            return synthesis.finalize(await self.writer.reply(question), "direct", [])

        catalog = await self._discover_catalog()
        documents = compact_local_docs(
            await asyncio.to_thread(list_local_knowledge_documents)
        )
        direct_reply = await self._run_tool_loop(
            ctx,
            planner_prompt=PLAN_PROMPT,
            extra_planner_ctx={"local_knowledge_documents": documents}
            if documents
            else None,
            catalog=catalog,
            observations=synthesis.observations,
            evidence=synthesis.evidence,
        )
        return await synthesis.compose(direct_reply, documents or None)
