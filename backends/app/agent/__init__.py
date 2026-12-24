"""原生 Python Agent 核心引擎层：提示词、技能加载、长任务上下文、工具执行器、答案合成与运行时。"""

from .context import AgentContextManager, build_observation_card, estimate_tokens
from .executor import ToolExecutor, to_openai_tools
from .prompts import (
    COMPACT_PROMPT,
    EVIDENCE_SYSTEM_PROMPT,
    FACT_VERIFY_PROMPT,
    PLAN_PROMPT,
    REPAIR_INSTRUCTION,
    STREAM_REPLY_PROMPT,
)
from .runtime import AgentRuntime, normalize_answer_options
from .skills import Skill, SkillLoader
from .synthesizer import (
    AnswerSynthesizer,
    has_strict_primary_evidence,
    is_primary_strict_source,
    is_web_source,
)

__all__ = [
    "COMPACT_PROMPT",
    "EVIDENCE_SYSTEM_PROMPT",
    "FACT_VERIFY_PROMPT",
    "PLAN_PROMPT",
    "REPAIR_INSTRUCTION",
    "STREAM_REPLY_PROMPT",
    "AgentContextManager",
    "AgentRuntime",
    "AnswerSynthesizer",
    "Skill",
    "SkillLoader",
    "ToolExecutor",
    "build_observation_card",
    "estimate_tokens",
    "has_strict_primary_evidence",
    "is_primary_strict_source",
    "is_web_source",
    "normalize_answer_options",
    "to_openai_tools",
]
