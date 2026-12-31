"""单次问答的上下文状态管理：观察卡片裁剪、证据池去重、Token 预算与滚动记忆压缩。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..client.llm_client import AsyncLLMClient
from ..common.models import LLMUsage
from ..config.settings import WORKSPACE_DIR
from .prompts import COMPACT_PROMPT

SOFT_TOKEN_LIMIT = 36_000
HARD_TOKEN_LIMIT = 96_000
COMPACT_TRIGGER_STEPS = 24
RECENT_RAW_WINDOW = 8
MAX_SHELL_PREVIEW_CHARS = 2_400
MAX_DATA_PREVIEW_CHARS = 8_000
MAX_TEXT_TOOL_PREVIEW_CHARS = 16_000
MAX_SUMMARY_CHARS = 8_000
MAX_CONSECUTIVE_FAILURES = 3
MAX_NO_NEW_EVIDENCE_ROUNDS = 2
MAX_EVIDENCE_ITEMS = 35
MAX_EVIDENCE_CHARS = 60_000

DedupMode = Literal["task", "workspace", "consecutive", "none"]


def is_shell_tool(name: str) -> bool:
    return name in ("shell", "native__shell")


def shell_failed(output: Any) -> bool:
    """判断 Shell 执行是否失败（超时或非零退出码）。"""
    if not isinstance(output, dict):
        return False
    code = output.get("exit_code")
    return bool(output.get("timed_out")) or (code is not None and code != 0)


def estimate_tokens(value: Any) -> int:
    """轻量中英双语 Token 估算。"""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if not text:
        return 0
    ascii_count = sum(1 for ch in text if ord(ch) < 128)
    return int(ascii_count * 0.28 + (len(text) - ascii_count) * 1.45) + 1


def _head_tail(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    head = int(max_chars * 0.65)
    tail = max_chars - head
    omitted = len(text) - max_chars
    return (
        f"{text[:head]}\n... [已省略中间 {omitted} 字符，完整输出保留在工作区/证据池] ...\n{text[-tail:]}",
        True,
    )


def _evidence_key(source: dict[str, Any], full_text: str) -> tuple[Any, ...]:
    """用来源标识 + 原文哈希生成稳定去重键。"""
    ref = (
        source.get("source_file")
        or source.get("url")
        or source.get("canonical_title")
        or source.get("title")
        or ""
    )
    pages = tuple(source["pages"]) if isinstance(source.get("pages"), (list, tuple)) else ()
    digest = hashlib.sha256(full_text.encode("utf-8", errors="ignore")).hexdigest()[:24]
    return (source.get("source_type") or "", str(ref), pages, source.get("chunk_id") or "", digest)


def build_observation_card(
    step: int,
    name: str,
    arguments: dict[str, Any],
    *,
    output: Any = None,
    sources: list[dict[str, Any]] | None = None,
    artifacts: list[dict[str, Any]] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """将单次工具输出压缩为有界观察卡片，避免大输出撑爆规划上下文。"""
    compact_args = {
        k: _head_tail(v, 300)[0] if isinstance(v, str) and len(v) > 300 else v
        for k, v in arguments.items()
    }
    card: dict[str, Any] = {"step": step, "tool": name, "arguments": compact_args}
    if error:
        card.update(status="error", error=error[:600])
        return card

    if artifacts:
        card["artifacts"] = [
            {"name": a.get("name"), "id": a.get("id")} for a in artifacts[:10]
        ]

    if is_shell_tool(name) and isinstance(output, dict):
        stdout, out_cut = _head_tail(str(output.get("stdout") or ""), MAX_SHELL_PREVIEW_CHARS)
        stderr, err_cut = _head_tail(str(output.get("stderr") or ""), MAX_SHELL_PREVIEW_CHARS // 2)
        failed = shell_failed(output)
        card["status"] = "error" if failed else "ok"
        if failed:
            card["error"] = (
                "Shell 执行超时"
                if output.get("timed_out")
                else f"Shell 执行失败（exit_code={output.get('exit_code')}）"
            )
        card["shell"] = {
            "exit_code": output.get("exit_code"),
            "timed_out": output.get("timed_out", False),
            "work_dir": output.get("work_dir"),
            "stdout": stdout,
            "stderr": stderr,
            "file_errors": output.get("file_errors") or [],
            "preview_truncated": out_cut or err_cut or bool(output.get("truncated")),
        }
        return card

    card["status"] = "ok"
    is_ais = name.startswith("ais__")
    is_data = is_ais or name.startswith(("weather__", "chart__", "routing__"))
    if sources:
        card["sources"] = [
            {
                "id": s["id"],
                "title": s.get("title") or s.get("source_file") or name,
                "source_type": s.get("source_type"),
                **(
                    {}
                    if is_data
                    else {
                        "url": s.get("url"),
                        "domain": s.get("domain"),
                        "pages": s.get("pages"),
                        "truncated": s.get("truncated"),
                        "snippet": (s.get("text") or "")[:1000],
                    }
                ),
            }
            for s in sources[:10]
        ]

    if name == "knowledge_search" and not sources and isinstance(output, dict) and output.get("sources"):
        card["new_sources"] = 0
        card["note"] = "本次检索返回的片段均已存在于已有证据池中，无新增证据。请直接基于已有证据结束规划并回答，不要重复检索。"
        return card

    if is_data or not sources:
        preview_obj = output
        if is_ais and isinstance(output, dict) and output.get("exported_csv"):
            preview_obj = {
                **{k: v for k, v in output.items() if k not in ("points", "rows")},
                "data_note": f"完整明细已导出至 {output['exported_csv']}，请直接读取该 CSV 处理",
            }
        limit = MAX_TEXT_TOOL_PREVIEW_CHARS if name in ("load_skill", "read_file") else MAX_DATA_PREVIEW_CHARS
        preview, cut = _head_tail(json.dumps(preview_obj, ensure_ascii=False, default=str), limit)
        card["result_preview"] = preview
        if cut:
            card["preview_truncated"] = True

    return card


@dataclass
class AgentContextManager:
    """单次问答统一状态容器：激活技能、证据池、去重、Token 预算与统计指标。"""

    question: str
    history: list[dict[str, Any]] = field(default_factory=list)
    workspace_dir: Path = field(default_factory=lambda: WORKSPACE_DIR)
    soft_token_limit: int = SOFT_TOKEN_LIMIT
    hard_token_limit: int = HARD_TOKEN_LIMIT
    recent_window: int = RECENT_RAW_WINDOW

    # 运行期核心状态
    active_skills: dict[str, str] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    map_overlays: list[dict[str, Any]] = field(default_factory=list)
    working_steps: list[dict[str, Any]] = field(default_factory=list)
    tool_turns: list[tuple[int, list[dict[str, Any]]]] = field(default_factory=list)
    compacted_memory: dict[str, Any] | None = None

    # 计数器与指标
    current_turn_index: int = 0
    step_count: int = 0
    compaction_count: int = 0
    consecutive_failures: int = 0
    consecutive_no_new_evidence: int = 0
    planner_calls: int = 0
    auxiliary_calls: int = 0
    synthesis_calls: int = 0
    last_prompt_tokens: int = 0
    total_prompt_tokens: int = 0
    total_cache_hit_tokens: int = 0
    total_completion_tokens: int = 0
    workspace_version: int = 0
    mcp_connect_ms: float = 0.0
    mcp_schema_cache_hit: bool = False
    mcp_connections_created: int = 0
    tool_execution_ms: float = 0.0

    # 内部去重集合
    _evidence_keys: set[tuple[Any, ...]] = field(default_factory=set)
    _last_call_sig: str | None = None
    _task_called: set[str] = field(default_factory=set)
    _workspace_called: set[tuple[str, int]] = field(default_factory=set)

    @classmethod
    def create(
        cls,
        question: str,
        history: list[dict[str, Any]] | None = None,
        *,
        workspace_dir: Path | str = WORKSPACE_DIR,
        compact_trigger_tokens: int = SOFT_TOKEN_LIMIT,
        hard_token_limit: int = HARD_TOKEN_LIMIT,
        recent_window: int = RECENT_RAW_WINDOW,
    ) -> AgentContextManager:
        return cls(
            question=question,
            history=[dict(m) for m in (history or [])[-12:]],
            workspace_dir=Path(workspace_dir),
            soft_token_limit=compact_trigger_tokens,
            hard_token_limit=max(hard_token_limit, compact_trigger_tokens),
            recent_window=recent_window,
        )

    @property
    def model_calls(self) -> int:
        return self.planner_calls + self.auxiliary_calls + self.synthesis_calls

    @property
    def loaded_skills(self) -> list[str]:
        return list(self.active_skills)

    @property
    def skill_instructions(self) -> str:
        return "\n\n".join(f"[{name}]\n{body}" for name, body in self.active_skills.items())

    def activate_skill(self, name: str, instructions: str) -> None:
        self.active_skills[name] = instructions

    # ------------------------------------------------------------------
    # 证据池与产物收集
    # ------------------------------------------------------------------

    def append_evidence(self, sources: list[dict[str, Any]], tool_name: str) -> list[dict[str, Any]]:
        """去重并按条数/总字数上限编入 S1/S2... 证据池。"""
        added: list[dict[str, Any]] = []
        used_chars = sum(len(s["text"]) for s in self.evidence)

        for source in sources[:10]:
            text = source.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            key = _evidence_key(source, text)
            if key in self._evidence_keys:
                continue
            remaining = MAX_EVIDENCE_CHARS - used_chars
            if len(self.evidence) >= MAX_EVIDENCE_ITEMS or remaining < 200:
                break
            snippet = text[: min(16_000, remaining)]
            item = {**source, "id": f"S{len(self.evidence) + 1}", "tool": tool_name, "text": snippet}
            if len(snippet) < len(text):
                item["truncated"] = True
            self.evidence.append(item)
            self._evidence_keys.add(key)
            added.append(item)
            used_chars += len(snippet)
        return added

    def collect_artifacts(self) -> list[dict[str, Any]]:
        seen: set[Any] = set()
        result: list[dict[str, Any]] = []
        for obs in self.observations:
            for art in obs.get("artifacts", []):
                if art.get("id") not in seen:
                    seen.add(art.get("id"))
                    result.append(art)
        return result

    # ------------------------------------------------------------------
    # 工具去重与工作区版本
    # ------------------------------------------------------------------

    @staticmethod
    def call_signature(name: str, arguments: dict[str, Any]) -> str:
        return json.dumps([name, arguments], sort_keys=True, ensure_ascii=False, default=str)

    def check_duplicate(self, name: str, arguments: dict[str, Any], *, dedup_mode: DedupMode) -> str | None:
        sig = self.call_signature(name, arguments)
        if dedup_mode == "consecutive" and sig == self._last_call_sig:
            return "连续重复执行了完全相同的命令，请调整操作或结束任务"
        if dedup_mode == "workspace" and (sig, self.workspace_version) in self._workspace_called:
            return "工作区文件未变更，请直接使用已有内容或修改后再读"
        if dedup_mode == "task" and sig in self._task_called:
            return "完全相同的查询已执行过，请直接使用已有结果或调整参数"
        return None

    def mark_called(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        dedup_mode: DedupMode,
        mutates_workspace: bool = False,
    ) -> None:
        sig = self.call_signature(name, arguments)
        self._last_call_sig = sig
        if mutates_workspace or is_shell_tool(name):
            self.workspace_version += 1
        if dedup_mode == "task":
            self._task_called.add(sig)
        elif dedup_mode == "workspace":
            self._workspace_called.add((sig, self.workspace_version))

    # ------------------------------------------------------------------
    # 步骤、消息与 Usage 记录
    # ------------------------------------------------------------------

    def record_step(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        output: Any = None,
        sources: list[dict[str, Any]] | None = None,
        artifacts: list[dict[str, Any]] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        self.step_count += 1
        card = build_observation_card(
            self.step_count, name, arguments,
            output=output, sources=sources, artifacts=artifacts, error=error,
        )
        card["turn_index"] = self.current_turn_index
        self.working_steps.append(card)
        return card

    def record_note(self, note: str, *, is_failure: bool = True) -> None:
        self.step_count += 1
        self.working_steps.append({"step": self.step_count, "note": note, "turn_index": None})
        if is_failure:
            self.consecutive_failures += 1

    def record_round_outcome(
        self,
        *,
        had_success: bool,
        knowledge_only: bool = False,
        new_evidence_count: int = 0,
    ) -> None:
        self.consecutive_failures = 0 if had_success else self.consecutive_failures + 1
        if knowledge_only and new_evidence_count == 0 and self.evidence:
            self.consecutive_no_new_evidence += 1
        else:
            self.consecutive_no_new_evidence = 0

    def should_halt_for_stagnation(self) -> bool:
        return (
            self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES
            or (self.consecutive_no_new_evidence >= MAX_NO_NEW_EVIDENCE_ROUNDS and bool(self.evidence))
        )

    def append_tool_turn(
        self,
        assistant_message: dict[str, Any],
        raw_tool_calls: list[dict[str, Any]],
        tool_cards: list[tuple[str, dict[str, Any]]],
    ) -> None:
        """追加一轮 assistant(tool_calls) 与对应的 tool 结果消息。"""
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": str(assistant_message.get("content") or ""),
            "tool_calls": raw_tool_calls,
        }
        if assistant_message.get("reasoning_content"):
            assistant_msg["reasoning_content"] = str(assistant_message["reasoning_content"])

        turn = [assistant_msg] + [
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(
                    {k: v for k, v in card.items() if k not in ("arguments", "turn_index")},
                    ensure_ascii=False,
                    default=str,
                ),
            }
            for call_id, card in tool_cards
        ]
        self.tool_turns.append((self.current_turn_index, turn))
        self.current_turn_index += 1

    def record_usage(self, usage: LLMUsage | None) -> None:
        if usage is None:
            return
        if usage.prompt_tokens > 0:
            self.last_prompt_tokens = usage.prompt_tokens
            self.total_prompt_tokens += usage.prompt_tokens
        self.total_completion_tokens += max(0, usage.completion_tokens)
        self.total_cache_hit_tokens += max(0, usage.prompt_cache_hit_tokens)

    # ------------------------------------------------------------------
    # 消息拼装、Token 预算与滚动记忆压缩
    # ------------------------------------------------------------------

    def _build_dynamic_prompt(self, current_time: str) -> str:
        """构建末尾动态上下文提示词（时间、已激活技能、压缩记忆与循环熔断提醒）。"""
        parts = [f"当前 UTC 时间：{current_time}"]
        if self.active_skills:
            parts.append("已激活工作流技能（适用时请严格遵循）：\n" + self.skill_instructions)
        if self.compacted_memory is not None:
            parts.append(
                "历史压缩记忆（compacted_memory）：\n"
                + json.dumps(self.compacted_memory, ensure_ascii=False, sort_keys=True)
            )
        if self.consecutive_failures >= 2:
            parts.append(
                f"【循环提醒】已连续出现 {self.consecutive_failures} 次失败或无效操作，"
                "请切换策略、修正参数，或直接停止调用工具并如实说明情况。"
            )
        return "<runtime_context>\n" + "\n\n".join(parts) + "\n</runtime_context>"

    def build_tool_messages(
        self,
        system_prompt: str,
        *,
        current_time: str,
        extra_context: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """按“开头纯静态 -> 中间只追加 -> 末尾动态提示词”拼装消息，最大化前缀 KV-Cache 命中率。"""
        sys_text = system_prompt
        if extra_context:
            sys_text += "\n\n可用背景信息：\n" + json.dumps(extra_context, ensure_ascii=False, sort_keys=True)
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_text}]

        for msg in self.history:
            if msg.get("role") in ("user", "assistant"):
                messages.append({"role": msg["role"], "content": str(msg.get("content") or "")})

        messages.append({"role": "user", "content": self.question})

        for _, turn in self.tool_turns:
            messages.extend(turn)

        messages.append({"role": "user", "content": self._build_dynamic_prompt(current_time)})
        return messages

    def working_tokens(
        self,
        tools: list[dict[str, Any]],
        *,
        messages: list[dict[str, Any]] | None = None,
    ) -> int:
        payload = (
            {"messages": messages, "tools": tools}
            if messages is not None
            else {
                "question": self.question,
                "history": self.history,
                "active_skills": self.active_skills,
                "tools": tools,
                "compacted_memory": self.compacted_memory,
                "tool_turns": [t for _, t in self.tool_turns],
            }
        )
        est = estimate_tokens(payload)
        if self.last_prompt_tokens > 0:
            pending = estimate_tokens(self.tool_turns[-1][1]) if self.tool_turns else 0
            return max(est, self.last_prompt_tokens + pending)
        return est

    def _split_for_compaction(
        self, max_calls: int
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[int, list[dict[str, Any]]]]] | None:
        """按尾部完整 tool_turns 切分出 (older_steps, recent_steps, kept_turns)。"""
        if len(self.tool_turns) <= 1:
            return None
        kept: list[tuple[int, list[dict[str, Any]]]] = []
        kept_calls = 0
        for turn_id, turn in reversed(self.tool_turns):
            calls = max(1, sum(1 for m in turn if m.get("role") == "tool"))
            if kept and kept_calls + calls > max(1, max_calls):
                break
            kept.append((turn_id, turn))
            kept_calls += calls
        kept.reverse()

        cutoff = kept[0][0]
        older = [s for s in self.working_steps if s.get("turn_index") is None or s["turn_index"] < cutoff]
        recent = [s for s in self.working_steps if s.get("turn_index") is not None and s["turn_index"] >= cutoff]
        return (older, recent, kept) if older else None

    def _deterministic_merge(self, older_steps: list[dict[str, Any]]) -> dict[str, Any]:
        base = self.compacted_memory or {}
        facts = list(base.get("verified_facts") or [])
        files = list(base.get("artifacts_and_files") or [])
        failures = list(base.get("failed_attempts") or [])
        for item in older_steps:
            tool, step_no = item.get("tool") or "step", item.get("step")
            if item.get("error"):
                failures.append(f"Step {step_no} {tool}: {item['error'][:160]}")
            elif item.get("note"):
                failures.append(f"Step {step_no}: {str(item['note'])[:160]}")
            else:
                src_ids = [s["id"] for s in item.get("sources") or [] if "id" in s]
                line = f"Step {step_no} {tool}"
                if src_ids:
                    line += f" -> 证据 {', '.join(src_ids)}"
                elif item.get("shell"):
                    line += f" (exit={item['shell'].get('exit_code')})"
                facts.append(line)
            for art in item.get("artifacts") or []:
                if art.get("name") and art["name"] not in files:
                    files.append(art["name"])
        return {
            "goal_progress": f"已压缩前 {self.step_count - len(self.working_steps) + len(older_steps)} 步结果，继续推进任务。",
            "verified_facts": facts[-30:],
            "artifacts_and_files": files[-20:],
            "failed_attempts": failures[-15:],
            "open_items": list(base.get("open_items") or [])[-15:],
        }

    def _apply_compaction(
        self,
        memory: dict[str, Any],
        recent: list[dict[str, Any]],
        kept_turns: list[tuple[int, list[dict[str, Any]]]],
    ) -> None:
        # 严格控制压缩记忆总体积不超过 MAX_SUMMARY_CHARS
        for key in ("failed_attempts", "verified_facts", "artifacts_and_files", "open_items"):
            while (
                isinstance(memory.get(key), list)
                and memory[key]
                and len(json.dumps(memory, ensure_ascii=False)) > MAX_SUMMARY_CHARS
            ):
                memory[key].pop(0)
        self.compacted_memory = memory
        self.working_steps = recent
        self.tool_turns = kept_turns
        self.last_prompt_tokens = 0
        self.compaction_count += 1

    def enforce_hard_limit(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> bool:
        """若仍超硬性 Token 上限，强制仅保留最近 1 轮工具回合；返回是否压回安全上限内。"""
        tokens = self.working_tokens(tools, messages=messages)
        if tokens <= self.hard_token_limit:
            return True
        base_overhead = max(0, tokens - self.working_tokens(tools))
        if split := self._split_for_compaction(max_calls=1):
            older, recent, kept = split
            self._apply_compaction(self._deterministic_merge(older), recent, kept)
        return (self.working_tokens(tools) + base_overhead) <= self.hard_token_limit

    async def maybe_compact(
        self,
        client: AsyncLLMClient,
        tools: list[dict[str, Any]],
        *,
        messages: list[dict[str, Any]] | None = None,
        on_event: Callable[..., None] | None = None,
    ) -> bool:
        """达到软性 Token 预算或步数阈值时，压缩早期步骤为结构化工作记忆。"""
        tokens = self.working_tokens(tools, messages=messages)
        if tokens < self.soft_token_limit and len(self.working_steps) < COMPACT_TRIGGER_STEPS:
            return False

        keep_budget = 2 if tokens >= self.hard_token_limit else self.recent_window
        split = self._split_for_compaction(keep_budget)
        if split is None:
            return False
        older, recent, kept = split

        if on_event:
            on_event(
                "compacting_context",
                estimated_tokens=tokens,
                compacted_steps=len(older),
                kept_steps=len(recent),
            )
        try:
            self.auxiliary_calls += 1
            resp = await client.complete_json(
                COMPACT_PROMPT,
                {
                    "question": self.question,
                    "previous_memory": self.compacted_memory,
                    "older_steps": older,
                },
                thinking=False,
            )
            self.record_usage(resp.usage)
            data = resp.data
            if not any(k in data for k in ("goal_progress", "verified_facts", "open_items")):
                raise ValueError("压缩记忆结构无效")
            memory = {
                "goal_progress": str(data.get("goal_progress") or "")[:500],
                "verified_facts": [str(x)[:300] for x in (data.get("verified_facts") or [])[:30]],
                "artifacts_and_files": [str(x)[:200] for x in (data.get("artifacts_and_files") or [])[:20]],
                "failed_attempts": [str(x)[:240] for x in (data.get("failed_attempts") or [])[:15]],
                "open_items": [str(x)[:240] for x in (data.get("open_items") or [])[:15]],
            }
        except Exception:  # noqa: BLE001
            memory = self._deterministic_merge(older)

        self._apply_compaction(memory, recent, kept)
        return True

    def synthesis_summary(self) -> dict[str, Any]:
        return {
            "total_steps": self.step_count,
            "compaction_count": self.compaction_count,
            "compacted_memory": self.compacted_memory,
            "recent_steps": self.working_steps,
        }
