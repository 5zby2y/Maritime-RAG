"""受控只读文件查看与按行读取工具（list_files / read_file）。"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ...config.settings import WORKSPACE_DIR
from ..registry import ToolSpec

_MAX_READ_FILE_BYTES = 5 * 1024 * 1024
_DEFAULT_LINE_WINDOW = 200
_MAX_LINE_WINDOW = 400
_MAX_OUTPUT_CHARS = 32_000
_SKIPPED_DIRS = frozenset({".git", "__pycache__", ".venv", "node_modules"})

LIST_FILES_DESCRIPTION = (
    "列出 workspace 内的目录和文件清单（含类型与字节大小）。"
    "适用于查看导出的 CSV、脚本与生成文件；查海事法规请用 knowledge_search。"
)

READ_FILE_DESCRIPTION = (
    "按行读取文本文件并返回带行号内容（适用于 CSV 预览、脚本及 Skill 参考文档）。"
    "简单读文本优先用本工具，无需启动 shell；不支持二进制文件，大文件用 start_line/end_line 分段读取。"
)


class ListFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    path: str = Field(default=".", min_length=1, description="相对 workspace 的子目录路径。")
    pattern: str = Field(default="*", min_length=1, max_length=128, description="文件名通配符（如 *.csv、*.py）。")
    recursive: bool = Field(default=False, description="是否递归列出子目录。")
    max_entries: int = Field(default=100, ge=1, le=500, description="返回条目数量上限。")


class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    path: str = Field(min_length=1, description="相对 workspace 或授权只读目录的文本文件路径。")
    start_line: int = Field(default=1, ge=1, description="起始行号（从 1 开始）。")
    end_line: int | None = Field(default=None, ge=1, description="结束行号（含该行，不传默认最多读 200 行，单次上限 400 行）。")


def _resolve_allowed_path(
    raw_path: str, primary_root: Path, extra_roots: Sequence[Path] = ()
) -> tuple[Path, Path]:
    """解析路径并校验位于授权目录内，返回 (绝对路径, 命中的根目录)。"""
    roots = (primary_root, *extra_roots)
    candidate = Path(raw_path)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        for root in roots:
            if resolved.is_relative_to(root):
                return resolved, root
        raise ValueError("目标路径超出授权访问目录范围")

    fallback: tuple[Path, Path] | None = None
    for idx, root in enumerate(roots):
        resolved = (root / candidate).resolve()
        if not resolved.is_relative_to(root):
            continue
        if resolved.exists():
            return resolved, root
        if idx == 0:
            fallback = (resolved, root)
    if fallback is not None:
        return fallback
    raise ValueError("目标路径超出授权访问目录范围")


def _list_files_sync(args: ListFilesArgs, workspace_root: Path) -> dict[str, Any]:
    if ".." in args.pattern or "/" in args.pattern or "\\" in args.pattern:
        raise ValueError("pattern 仅支持文件名通配符，不允许包含路径分隔符或 '..'")
    workspace_root.mkdir(parents=True, exist_ok=True)
    target, root = _resolve_allowed_path(args.path, workspace_root)
    if not target.is_dir():
        raise ValueError("目标目录不存在或不是文件夹")

    iterator = target.rglob(args.pattern) if args.recursive else target.glob(args.pattern)
    entries: list[dict[str, Any]] = []
    truncated = False
    for item in sorted(iterator, key=lambda p: p.as_posix()):
        if item.is_symlink():
            continue
        resolved = item.resolve()
        if not resolved.is_relative_to(root):
            continue
        rel = resolved.relative_to(root)
        if any(part in _SKIPPED_DIRS for part in rel.parts):
            continue
        if len(entries) >= args.max_entries:
            truncated = True
            break
        entry: dict[str, Any] = {"path": rel.as_posix(), "type": "dir" if resolved.is_dir() else "file"}
        if resolved.is_file():
            entry["size_bytes"] = resolved.stat().st_size
        entries.append(entry)

    return {
        "directory": target.relative_to(root).as_posix() if target != root else ".",
        "count": len(entries),
        "truncated": truncated,
        "entries": entries,
    }


def _read_file_sync(args: ReadFileArgs, workspace_root: Path, extra_roots: Sequence[Path]) -> dict[str, Any]:
    if args.end_line is not None and args.end_line < args.start_line:
        raise ValueError("end_line 不能小于 start_line")

    workspace_root.mkdir(parents=True, exist_ok=True)
    target, root = _resolve_allowed_path(args.path, workspace_root, extra_roots)
    if not target.is_file():
        raise ValueError("目标文件不存在或不是普通文件")
    if target.stat().st_size > _MAX_READ_FILE_BYTES:
        raise ValueError("文件超过 5MB，请使用 shell 脚本按需抽样或处理")

    raw = target.read_bytes()
    if b"\x00" in raw[:8192]:
        raise ValueError("目标文件为二进制文件，read_file 仅支持文本文件")

    lines = raw.decode("utf-8-sig", errors="replace").splitlines()
    total = len(lines)
    req_end = args.end_line if args.end_line is not None else args.start_line + _DEFAULT_LINE_WINDOW - 1
    capped_end = min(req_end, args.start_line + _MAX_LINE_WINDOW - 1, total)

    rendered: list[str] = []
    chars, truncated_by_chars, actual_end = 0, False, args.start_line - 1
    for no in range(args.start_line, capped_end + 1):
        line = f"{no}: {lines[no - 1]}"
        if chars + len(line) + 1 > _MAX_OUTPUT_CHARS and rendered:
            truncated_by_chars = True
            break
        rendered.append(line)
        chars += len(line) + 1
        actual_end = no

    return {
        "path": target.relative_to(root).as_posix(),
        "total_lines": total,
        "start_line": args.start_line,
        "end_line": actual_end if rendered else 0,
        "truncated": truncated_by_chars or actual_end < total,
        "content": "\n".join(rendered),
    }


def make_list_files_tool(*, workspace_dir: Path = WORKSPACE_DIR) -> ToolSpec:
    root = Path(workspace_dir).resolve()
    return ToolSpec(
        name="list_files",
        description=LIST_FILES_DESCRIPTION,
        args_model=ListFilesArgs,
        handler=lambda args: asyncio.to_thread(_list_files_sync, args, root),
        source="native",
        category="files",
        read_only=True,
    )


def make_read_file_tool(*, workspace_dir: Path = WORKSPACE_DIR, extra_read_roots: Sequence[Path] = ()) -> ToolSpec:
    root = Path(workspace_dir).resolve()
    extras = tuple(Path(r).resolve() for r in extra_read_roots)
    return ToolSpec(
        name="read_file",
        description=READ_FILE_DESCRIPTION,
        args_model=ReadFileArgs,
        handler=lambda args: asyncio.to_thread(_read_file_sync, args, root, extras),
        source="native",
        category="files",
        read_only=True,
    )
