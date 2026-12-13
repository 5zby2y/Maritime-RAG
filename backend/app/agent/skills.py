"""Discover skill metadata and load explicitly invoked SKILL.md instructions on demand."""

import re
from dataclasses import dataclass
from pathlib import Path

from ..core.config import MAX_SELECTED_SKILLS, SKILLS_DIR

MAX_SKILL_BYTES = 64 * 1024


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path


class SkillLoader:
    def __init__(self, root: Path = SKILLS_DIR):
        self.root = Path(root)

    def discover(self) -> list[Skill]:
        if not self.root.is_dir():
            return []
        skills = []
        for path in sorted(self.root.glob("*/SKILL.md")):
            if path.is_symlink() or path.parent.is_symlink():
                continue
            try:
                with path.open("rb") as stream:
                    prefix = stream.read(8192).decode("utf-8", errors="ignore")
            except (OSError, UnicodeError):
                continue
            name_match = re.search(
                r"(?m)^name:\s*([a-z0-9]+(?:-[a-z0-9]+)*)\s*$", prefix
            )
            description_match = re.search(r"(?m)^description:\s*(.{1,500})\s*$", prefix)
            if not name_match or not description_match:
                continue
            name = name_match.group(1)
            if name != path.parent.name:
                continue
            skills.append(Skill(name, description_match.group(1).strip(), path))
        return skills

    def load(self, skill: Skill) -> str:
        resolved = skill.path.resolve()
        if (
            not resolved.is_relative_to(self.root.resolve())
            or resolved.name != "SKILL.md"
        ):
            raise ValueError("Skill 文件必须位于配置目录下")
        content = resolved.read_text(encoding="utf-8")
        if len(content.encode("utf-8")) > MAX_SKILL_BYTES:
            raise ValueError(f"Skill 文件不能超过 {MAX_SKILL_BYTES // 1024} KiB")
        return content

    def load_selected(self, names: list[str]) -> list[tuple[Skill, str]]:
        """Deterministically load explicitly requested skills by name (zero LLM calls)."""
        if not names:
            return []
        by_name = {skill.name: skill for skill in self.discover()}
        selected: list[tuple[Skill, str]] = []
        seen: set[str] = set()
        for raw_name in names:
            name = str(raw_name).strip()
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
