"""Per-question history, progress and compaction state for the planner."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from . import messages
from .observations import (
    MAX_DATA_PREVIEW_CHARS,
    MAX_SHELL_PREVIEW_CHARS,
    build_observation_card,
)

__all__ = [
    "COMPACT_TRIGGER_STEPS",
    "COMPACT_TRIGGER_TOKENS",
    "MAX_CONSECUTIVE_FAILURES",
    "MAX_DATA_PREVIEW_CHARS",
    "MAX_SHELL_PREVIEW_CHARS",
    "RECENT_RAW_WINDOW",
    "AgentContextManager",
    "build_observation_card",
    "call_signature",
    "compact_memory",
    "estimate_tokens",
]

COMPACT_TRIGGER_TOKENS = 36000
COMPACT_TRIGGER_STEPS = 24
RECENT_RAW_WINDOW = 8
MAX_CONSECUTIVE_FAILURES = 5
MAX_SUMMARY_CHARS = 8000


def call_signature(name: str, arguments: dict) -> str:
    return json.dumps([name, arguments], sort_keys=True, ensure_ascii=False)


def estimate_tokens(value: Any) -> int:
    """Fast CJK/ASCII-aware token estimator without loading a heavy tokenizer."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return int(ascii_chars * 0.28 + non_ascii * 1.45) + 1


@dataclass
class AgentContextManager:
    """Manage planner working memory with progressive token-budget compaction and loop protection."""

    question: str
    history: list[dict] = field(default_factory=list)
    compact_trigger_tokens: int = COMPACT_TRIGGER_TOKENS
    compact_trigger_steps: int = COMPACT_TRIGGER_STEPS
    recent_window: int = RECENT_RAW_WINDOW
    compacted_memory: dict[str, Any] | None = None
    working_steps: list[dict] = field(default_factory=list)
    tool_turns: list[list[dict]] = field(default_factory=list)
    compaction_count: int = 0
    step_count: int = 0
    consecutive_failures: int = 0
    last_prompt_tokens: int = 0
    total_prompt_tokens: int = 0
    total_cache_hit_tokens: int = 0
    total_completion_tokens: int = 0
    current_turn_index: int = 0
    _tool_turn_ids: list[int] = field(default_factory=list)
    last_call_key: str | None = None
    readonly_called: set[str] = field(default_factory=set)

    @classmethod
    def create(
        cls,
        question: str,
        history: list[dict] | None = None,
        *,
        compact_trigger_tokens: int = COMPACT_TRIGGER_TOKENS,
        recent_window: int = RECENT_RAW_WINDOW,
    ) -> AgentContextManager:
        trimmed_history = [dict(message) for message in (history or [])[-12:]]
        return cls(
            question=question,
            history=trimmed_history,
            compact_trigger_tokens=compact_trigger_tokens,
            recent_window=recent_window,
        )

    def check_duplicate(
        self, name: str, arguments: dict, *, batch_seen: set[str] | None = None
    ) -> str | None:
        """Reject repeated successful calls and reserve valid calls within this batch."""
        key = call_signature(name, arguments)
        if name == "native__shell":
            # After an intervening edit a command may need to run again.
            if key == self.last_call_key:
                return "连续重复执行了完全相同的 Shell 命令，请根据已有输出调整操作或结束任务"
        elif key in self.readonly_called:
            return "完全相同的查询调用已执行过，请直接使用已有结果或调整查询参数"
        if batch_seen is not None:
            if key in batch_seen:
                return "同一轮中重复发起了完全相同的工具调用"
            batch_seen.add(key)
        return None

    def mark_called(self, name: str, arguments: dict) -> None:
        key = call_signature(name, arguments)
        self.last_call_key = key
        if name != "native__shell":
            self.readonly_called.add(key)

    def record_step(
        self,
        name: str,
        arguments: dict,
        *,
        output: Any = None,
        sources: list[dict] | None = None,
        artifacts: list[dict] | None = None,
        error: str | None = None,
        track_failure: bool = True,
    ) -> dict:
        self.step_count += 1
        card = build_observation_card(
            self.step_count,
            name,
            arguments,
            output=output,
            sources=sources,
            artifacts=artifacts,
            error=error,
        )
        card["turn_index"] = self.current_turn_index
        self.working_steps.append(card)
        if track_failure:
            self.record_round_outcome(had_success=card["status"] == "ok")
        return card

    def record_round_outcome(self, *, had_success: bool) -> None:
        if had_success:
            self.consecutive_failures = 0
        else:
            self.consecutive_failures += 1

    def record_note(self, note: str, *, is_failure: bool = True) -> None:
        self.step_count += 1
        self.working_steps.append(
            {"step": self.step_count, "note": note, "turn_index": None}
        )
        if is_failure:
            self.consecutive_failures += 1

    def should_halt_for_stagnation(self) -> bool:
        return self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES

    def append_tool_turn(
        self,
        assistant_content: str,
        raw_tool_calls: list[dict],
        tool_cards: list[tuple[str, dict]],
    ) -> None:
        self.tool_turns.append(
            messages.tool_turn(assistant_content, raw_tool_calls, tool_cards)
        )
        self._tool_turn_ids.append(self.current_turn_index)
        self.current_turn_index += 1

    def record_usage(self, usage: dict | None) -> None:
        if not isinstance(usage, dict):
            return
        prompt_tokens = usage.get("prompt_tokens")
        if isinstance(prompt_tokens, int) and prompt_tokens > 0:
            self.last_prompt_tokens = prompt_tokens
            self.total_prompt_tokens += prompt_tokens
        completion_tokens = usage.get("completion_tokens")
        if isinstance(completion_tokens, int) and completion_tokens > 0:
            self.total_completion_tokens += completion_tokens
        cache_hit = usage.get("prompt_cache_hit_tokens")
        if not isinstance(cache_hit, int):
            details = usage.get("prompt_tokens_details")
            cache_hit = details.get("cached_tokens") if isinstance(details, dict) else 0
        if isinstance(cache_hit, int) and cache_hit > 0:
            self.total_cache_hit_tokens += cache_hit

    def build_tool_messages(
        self,
        system_prompt: str,
        *,
        current_time: str,
        extra_context: dict | None = None,
        skill_instructions: str = "",
    ) -> list[dict]:
        """Append turn-specific messages after the stable system and history prefix."""
        result = [messages.system_message(system_prompt, extra_context)]
        result.extend(
            {"role": msg["role"], "content": str(msg.get("content") or "")}
            for msg in self.history
            if msg.get("role") in ("user", "assistant")
        )
        result.append(
            messages.question_message(
                self.question, current_time, skill_instructions, self.compacted_memory
            )
        )
        for turn in self.tool_turns:
            result.extend(turn)
        if self.consecutive_failures >= 2:
            result.append(messages.retry_message(self.consecutive_failures))
        return result

    def working_tokens(self, catalog: list[dict]) -> int:
        if self.last_prompt_tokens > 0:
            pending = estimate_tokens(self.tool_turns[-1]) if self.tool_turns else 0
            return self.last_prompt_tokens + pending
        return estimate_tokens(
            {
                "question": self.question,
                "history": self.history,
                "tools": catalog,
                "compacted_memory": self.compacted_memory,
                "recent_observations": self.working_steps,
            }
        )

    def _select_recent_turns(self) -> tuple[list[list[dict]], list[int], int]:
        """Keep trailing whole tool turns up to recent_window tool calls (never splitting a parallel turn)."""
        if not self.tool_turns:
            return [], [], self.recent_window
        has_ids = len(self._tool_turn_ids) == len(self.tool_turns)
        kept_turns: list[list[dict]] = []
        kept_ids: list[int] = []
        kept_calls = 0
        for idx in range(len(self.tool_turns) - 1, -1, -1):
            turn = self.tool_turns[idx]
            calls_in_turn = max(1, sum(1 for msg in turn if msg.get("role") == "tool"))
            if kept_turns and kept_calls + calls_in_turn > self.recent_window:
                break
            kept_turns.append(turn)
            if has_ids:
                kept_ids.append(self._tool_turn_ids[idx])
            kept_calls += calls_in_turn
        kept_turns.reverse()
        kept_ids.reverse()
        return kept_turns, kept_ids, kept_calls

    def _retained_step_start(self, kept_ids: list[int], keep_steps: int) -> int:
        """Align the retained window with its first full turn, including trailing notes."""
        if kept_ids:
            for idx, step in enumerate(self.working_steps):
                turn = step.get("turn_index")
                if turn is not None and turn >= kept_ids[0]:
                    return idx
        return max(0, len(self.working_steps) - keep_steps)

    async def maybe_compact(
        self, client, catalog: list[dict], *, on_event=None
    ) -> bool:
        """Compact older steps into structured rolling memory when token budget or step threshold is hit."""
        if len(self.working_steps) <= self.recent_window:
            return False
        tokens = self.working_tokens(catalog)
        if (
            tokens < self.compact_trigger_tokens
            and len(self.working_steps) < self.compact_trigger_steps
        ):
            return False

        kept_turns, kept_ids, keep_steps = self._select_recent_turns()
        split_idx = self._retained_step_start(kept_ids, keep_steps)
        if not split_idx:
            return False
        older = self.working_steps[:split_idx]
        recent = self.working_steps[split_idx:]
        if on_event:
            on_event(
                "compacting_context",
                estimated_tokens=tokens,
                compacted_steps=len(older),
                kept_steps=len(recent),
            )
        self.compacted_memory = await compact_memory(
            client,
            self.question,
            self.compacted_memory,
            older,
            self.step_count - len(recent),
        )
        self.working_steps = recent
        self.tool_turns = kept_turns
        self._tool_turn_ids = kept_ids
        self.last_prompt_tokens = 0
        self.compaction_count += 1
        return True

    def synthesis_summary(self) -> dict[str, Any]:
        """Compact execution summary passed to the final answer writer."""
        return {
            "total_steps": self.step_count,
            "compaction_count": self.compaction_count,
            "compacted_memory": self.compacted_memory,
            "recent_steps": self.working_steps,
        }

    def statistics(self) -> dict:
        return {
            "total_steps": self.step_count,
            "compaction_count": self.compaction_count,
            "prompt_tokens": self.total_prompt_tokens,
            "cache_hit_tokens": self.total_cache_hit_tokens,
            "cache_hit_rate": (
                round(self.total_cache_hit_tokens / self.total_prompt_tokens, 4)
                if self.total_prompt_tokens > 0
                else 0.0
            ),
        }


def _str_list(items: Any, *, max_len: int, limit: int) -> list[str]:
    if not isinstance(items, list):
        return []
    return [str(x)[:max_len] for x in items[:limit] if isinstance(x, (str, int, float))]


def _deterministic_merge(
    previous_memory: dict | None, older_steps: list[dict], total: int
) -> dict[str, Any]:
    base = dict(previous_memory or {})
    facts = list(base.get("verified_facts") or [])
    files = list(base.get("artifacts_and_files") or [])
    failures = list(base.get("failed_attempts") or [])
    for item in older_steps:
        tool = item.get("tool") or "step"
        step_no = item.get("step")
        if item.get("error"):
            failures.append(f"Step {step_no} {tool}: {item['error'][:160]}")
        elif item.get("note"):
            failures.append(f"Step {step_no}: {str(item['note'])[:160]}")
        else:
            src_ids = [s["id"] for s in item.get("sources") or [] if "id" in s]
            summary = f"Step {step_no} {tool}"
            if src_ids:
                summary += f" -> 证据 {', '.join(src_ids)}"
            elif item.get("shell"):
                sh = item["shell"]
                summary += f" (exit={sh.get('exit_code')})"
            facts.append(summary)
        for art in item.get("artifacts") or []:
            if art.get("name") and art["name"] not in files:
                files.append(art["name"])
    merged = {
        "goal_progress": f"已压缩前 {total} 步结果，继续推进任务。",
        "verified_facts": facts[-30:],
        "artifacts_and_files": files[-20:],
        "failed_attempts": failures[-15:],
        "open_items": list(base.get("open_items") or []),
    }
    return _clamp_memory(merged)


def _clamp_memory(memory: dict[str, Any]) -> dict[str, Any]:
    serialized = json.dumps(memory, ensure_ascii=False)
    if len(serialized) <= MAX_SUMMARY_CHARS:
        return memory
    for key in (
        "failed_attempts",
        "verified_facts",
        "artifacts_and_files",
        "open_items",
    ):
        items = memory.get(key)
        if isinstance(items, list) and len(items) > 8:
            memory[key] = items[-8:]
    return memory


async def compact_memory(
    client, question: str, previous_memory: dict | None, older: list[dict], total: int
) -> dict:
    """Summarize evicted turns with a local fallback if the model is unavailable."""
    try:
        planner = (
            getattr(client, "complete_planning_json", None) or client.complete_json
        )
        response = await asyncio.to_thread(
            planner,
            messages.COMPACT_PROMPT,
            {
                "question": question,
                "previous_memory": previous_memory,
                "older_steps": older,
            },
        )
        data = response["data"]
        if not any(
            k in data for k in ("goal_progress", "verified_facts", "open_items")
        ):
            raise ValueError("压缩记忆结构无效")
        return _clamp_memory(
            {
                "goal_progress": str(data.get("goal_progress") or "")[:500],
                "verified_facts": _str_list(
                    data.get("verified_facts"), max_len=300, limit=30
                ),
                "artifacts_and_files": _str_list(
                    data.get("artifacts_and_files"), max_len=200, limit=20
                ),
                "failed_attempts": _str_list(
                    data.get("failed_attempts"), max_len=240, limit=15
                ),
                "open_items": _str_list(data.get("open_items"), max_len=240, limit=15),
            }
        )
    except Exception:  # noqa: BLE001 - keep a local summary when the provider fails
        return _deterministic_merge(previous_memory, older, total)
