"""Portable source references and recovery of legacy absolute data paths."""

from pathlib import Path, PureWindowsPath

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def portable_path(value, *, project_root: Path = PROJECT_ROOT):
    if value is None:
        return None
    root = Path(project_root).resolve()
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return str(value)


def resolve_source(value, *, project_root: Path = PROJECT_ROOT):
    """Prefer an existing relocated project file, then an existing old path.

    Legacy Windows paths also work on other platforms. Only suffixes beginning
    at data/ are rebased; external sources are never guessed by basename.
    """
    if not value:
        return None
    root = Path(project_root).resolve()
    raw = str(value)
    parts = (
        PureWindowsPath(raw).parts if "\\" in raw or PureWindowsPath(raw).drive else Path(raw).parts
    )
    candidate = None
    if "data" in parts:
        candidate = root.joinpath(*parts[parts.index("data") :]).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("来源路径超出项目目录")
        if candidate.is_file():
            return candidate
    path = Path(raw)
    if not path.is_absolute() and not PureWindowsPath(raw).drive:
        path = root.joinpath(*parts).resolve()
        if not path.is_relative_to(root):
            raise ValueError("来源路径超出项目目录")
    if path.is_file():
        return path
    return candidate or path
