"""Local file hashing, atomic JSON publication, source path resolution, and artifacts."""

import hashlib
import json
import mimetypes
import os
import re
import shutil
import tempfile
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from ..core.config import DATA_DIR, GENERATED_DIR, PROJECT_ROOT

MAX_ARTIFACT_BYTES = 50 * 1024 * 1024


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(value: dict) -> str:
    """Keep document IDs and model fingerprints stable across JSON key ordering."""
    return sha256_text(json.dumps(value, sort_keys=True, ensure_ascii=False))


def atomic_json(path: Path, data: dict) -> None:
    """Publish only a flushed file; preserve the previous file on failure."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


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
    """Prefer an existing relocated project file, then an existing old path."""
    if not value:
        return None
    root = Path(project_root).resolve()
    raw = str(value)
    if raw.startswith(("\\\\", "//")):
        raise ValueError("不支持网络共享路径")
    parts = (
        PureWindowsPath(raw).parts
        if "\\" in raw or PureWindowsPath(raw).drive
        else Path(raw).parts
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


class LocalFileStorage:
    def publish(self, source, *, allowed_root: Path | None = None):
        root = (
            Path(allowed_root).resolve()
            if allowed_root is not None
            else (PROJECT_ROOT / "workspace").resolve()
        )
        source = Path(source).resolve(strict=True)
        if not source.is_relative_to(root):
            raise ValueError("只能发布 workspace 工作区内的文件")
        if not source.is_file():
            raise ValueError("只能返回文件")
        if source.stat().st_size > MAX_ARTIFACT_BYTES:
            raise ValueError("单个附件文件不能超过 50MB")
        artifact_id = uuid4().hex
        folder = GENERATED_DIR / artifact_id
        folder.mkdir(parents=True)
        shutil.copyfile(source, folder / source.name)
        return {
            "id": artifact_id,
            "name": source.name,
            "media_type": mimetypes.guess_type(source.name)[0]
            or "application/octet-stream",
            "download_url": f"/api/artifacts/{artifact_id}",
        }

    def source_pdf(self, value):
        path = resolve_source(value)
        root = (DATA_DIR / "pdfs").resolve()
        if (
            path is None
            or not path.resolve().is_relative_to(root)
            or path.suffix.lower() != ".pdf"
            or not path.is_file()
        ):
            raise ValueError("仅支持打开项目PDF来源")
        return path

    def artifact(self, artifact_id):
        if not re.fullmatch(r"[a-f0-9]{32}", artifact_id):
            raise FileNotFoundError("文档不存在")
        root = GENERATED_DIR.resolve()
        folder = root / artifact_id
        if folder.is_dir() and not folder.is_symlink():
            files = list(folder.iterdir())
            if len(files) == 1:
                path = files[0]
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and path.resolve().is_relative_to(root)
                ):
                    return path
        raise FileNotFoundError("文档不存在")
