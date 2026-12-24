"""Agent 按需自主加载领域技能工作流的工具（load_skill）。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..registry import ToolSpec

MAX_ACTIVE_SKILLS = 3
MAX_TOTAL_SKILL_CHARS = 24_000

LOAD_SKILL_DESCRIPTION = (
    "加载已注册 Skill 的完整工作流指令及参考文件清单。"
    "当任务匹配可用技能目录且尚未在当前任务激活时调用，不得重复加载，普通问答无需调用。"
    "仅返回工作流说明，不直接执行业务任务。"
)


class LoadSkillArgs(BaseModel):
    """load_skill 的强校验入参模型。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
        description="待加载的技能标识名，须取自可用技能目录。",
    )


def make_skill_tool(
    skill_loader: Any,
    *,
    loaded_skills: dict[str, str] | None = None,
    on_skill_loaded: Callable[[str, str], None] | None = None,
) -> ToolSpec:
    """构造按需加载 Skill 的原生工具规格（直接读取唯一 active_skills 状态，并限制数量与总字符预算）。"""
    active: dict[str, str] = loaded_skills if loaded_skills is not None else {}

    async def _handle(arguments: LoadSkillArgs) -> dict[str, Any]:
        name = arguments.name
        if name in active:
            return {
                "skill": name,
                "status": "already_loaded",
                "message": f"技能 {name} 已在当前任务中激活，无需重复加载，请直接遵循已有工作流继续处理。",
            }
        if len(active) >= MAX_ACTIVE_SKILLS:
            raise ValueError(
                f"当前任务已激活 {len(active)} 个技能（上限 {MAX_ACTIVE_SKILLS} 个），无法继续加载 '{name}'"
            )

        discovered = {
            skill.name: skill for skill in await asyncio.to_thread(skill_loader.discover)
        }
        skill = discovered.get(name)
        if skill is None:
            available = sorted(discovered)
            raise ValueError(
                f"未找到技能 '{name}'；当前可用技能：{', '.join(available) or '无'}"
            )

        body = await asyncio.to_thread(skill_loader.load, skill)
        if sum(len(text) for text in active.values()) + len(body) > MAX_TOTAL_SKILL_CHARS:
            raise ValueError(
                f"激活技能总长度将超出预算（上限 {MAX_TOTAL_SKILL_CHARS} 字符），无法加载 '{name}'"
            )

        if on_skill_loaded is not None:
            on_skill_loaded(name, body)
        else:
            active[name] = body

        return {
            "skill": name,
            "status": "loaded",
            "description": skill.description,
            "instructions": body,
            "references": list(skill.references),
        }

    return ToolSpec(
        name="load_skill",
        description=LOAD_SKILL_DESCRIPTION,
        args_model=LoadSkillArgs,
        handler=_handle,
        source="native",
        category="skill",
        read_only=False,
    )
