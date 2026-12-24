"""领域技能发现与加载器（读取 skills/*/SKILL.md 的 YAML Frontmatter 与正文）。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import frontmatter
import yaml

from ..config.settings import SKILLS_DIR

MAX_SKILL_BYTES = 64 * 1024
MAX_SELECTED_SKILLS = 3
MAX_REFERENCE_FILES = 20

_SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _parse_skill(text: str) -> tuple[str, str, str] | None:
    """解析 YAML frontmatter，返回 (name, description, body)；格式非法返回 None。"""
    cleaned = text.lstrip("\ufeff")
    if not frontmatter.checks(cleaned):
        return None
    try:
        post = frontmatter.loads(cleaned)
    except (yaml.YAMLError, ValueError):
        return None
    name = str(post.metadata.get("name") or "").strip()
    desc = str(post.metadata.get("description") or "").strip()
    if not _SKILL_NAME_RE.match(name) or not 1 <= len(desc) <= 500:
        return None
    return name, desc, post.content.strip()


def _discover_references(skill_dir: Path) -> tuple[str, ...]:
    """收集技能目录下 references/ 中的参考文件相对路径。"""
    ref_root = skill_dir / "references"
    if not ref_root.is_dir():
        return ()
    files = [
        p.relative_to(skill_dir).as_posix()
        for p in sorted(ref_root.rglob("*"))
        if p.is_file() and not p.is_symlink()
    ]
    return tuple(files[:MAX_REFERENCE_FILES])


@dataclass(frozen=True)
class Skill:
    """单个领域技能元数据（正文按需加载）。"""

    name: str
    description: str
    path: Path
    references: tuple[str, ...] = ()


class SkillLoader:
    """扫描并加载 skills 目录下的领域技能。"""

    def __init__(self, root: Path = SKILLS_DIR) -> None:
        self.root = Path(root)

    def discover(self) -> list[Skill]:
        """扫描 skills/*/SKILL.md 并返回合法技能列表。"""
        if not self.root.is_dir():
            return []
        skills: list[Skill] = []
        for path in sorted(self.root.glob("*/SKILL.md")):
            if path.is_symlink() or path.parent.is_symlink():
                continue
            try:
                parsed = _parse_skill(path.read_text(encoding="utf-8-sig"))
            except (OSError, UnicodeError):
                continue
            if parsed is None:
                continue
            name, desc, _ = parsed
            if name != path.parent.name:
                continue
            skills.append(
                Skill(
                    name=name,
                    description=desc,
                    path=path,
                    references=_discover_references(path.parent),
                )
            )
        return skills

    def catalog(self) -> list[dict[str, str]]:
        """返回供前端和规划提示词使用的精简技能目录。"""
        return [{"name": s.name, "description": s.description} for s in self.discover()]

    def load(self, skill: Skill) -> str:
        """读取单个 Skill 的 Markdown 正文指令。"""
        resolved = skill.path.resolve()
        if not resolved.is_relative_to(self.root.resolve()) or resolved.name != "SKILL.md":
            raise ValueError("Skill 文件必须位于配置目录下")
        raw = resolved.read_bytes()
        if len(raw) > MAX_SKILL_BYTES:
            raise ValueError(f"Skill 文件不能超过 {MAX_SKILL_BYTES // 1024} KiB")
        parsed = _parse_skill(raw.decode("utf-8-sig"))
        if parsed is None:
            raise ValueError("Skill 文件缺少合法的 YAML frontmatter")
        return parsed[2]

    def load_selected(self, names: list[str]) -> list[tuple[Skill, str]]:
        """按用户勾选顺序加载技能（去重、最多 MAX_SELECTED_SKILLS 个）。"""
        if not names:
            return []
        by_name = {s.name: s for s in self.discover()}
        selected: list[tuple[Skill, str]] = []
        seen: set[str] = set()
        for raw in names:
            name = str(raw).strip()
            if not name or name in seen or name not in by_name:
                continue
            seen.add(name)
            try:
                selected.append((by_name[name], self.load(by_name[name])))
            except (OSError, UnicodeError, ValueError):
                continue
            if len(selected) >= MAX_SELECTED_SKILLS:
                break
        return selected
