"""本地文件哈希、原子写 JSON、安全路径解析、PDF 原件访问与生成附件发布仓储。"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import shutil
import tempfile
from pathlib import Path, PureWindowsPath
from uuid import uuid4

from ..config.settings import DATA_DIR, GENERATED_DIR, PROJECT_ROOT, WORKSPACE_DIR

MAX_ARTIFACT_BYTES = 50 * 1024 * 1024  # 单个可下载附件最大限制 50MB


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    """分块计算文件 SHA-256 摘要，避免大 PDF 一次性读入内存。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    """计算 UTF-8 字符串的 SHA-256 摘要。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    """原子发布 JSON 文件：先写同目录临时文件并 fsync，再 os.replace 避免半成品。"""
    temporary: Path | None = None
    path.parent.mkdir(parents=True, exist_ok=True)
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


def portable_path(
    value: str | Path | None, *, project_root: Path = PROJECT_ROOT
) -> str | None:
    """优先将路径转换为相对项目根目录的 POSIX 路径，便于跨机器/容器迁移。"""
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


def resolve_source(
    value: str | Path | None, *, project_root: Path = PROJECT_ROOT
) -> Path | None:
    """安全解析历史记录中的来源路径：优先重定位到当前项目 data/ 下，拦截共享路径与越界。"""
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
    candidate: Path | None = None
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] != "data":
            continue
        relocated = root.joinpath(*parts[idx:]).resolve()
        if not relocated.is_relative_to(root):
            raise ValueError("来源路径超出项目目录")
        if candidate is None:
            candidate = relocated
        if relocated.is_file():
            return relocated
    path = Path(raw)
    if not path.is_absolute() and not PureWindowsPath(raw).drive:
        path = root.joinpath(*parts).resolve()
        if not path.is_relative_to(root):
            raise ValueError("来源路径超出项目目录")
    if path.is_file():
        return path
    return candidate or path


class LocalFileStorage:
    """本地文件存储仓储：负责安全访问 PDF 原件与发布/下载生成附件。"""

    def __init__(
        self,
        *,
        project_root: Path = PROJECT_ROOT,
        data_dir: Path = DATA_DIR,
        generated_dir: Path = GENERATED_DIR,
        workspace_dir: Path = WORKSPACE_DIR,
    ) -> None:
        self.project_root = Path(project_root)
        self.data_dir = Path(data_dir)
        self.generated_dir = Path(generated_dir)
        self.workspace_dir = Path(workspace_dir)

    def publish(
        self, source: str | Path, *, allowed_root: Path | None = None
    ) -> dict[str, str]:
        """将 workspace 内生成的文件复制到不可预测的 artifact_id 目录并返回下载元数据。"""
        root = Path(allowed_root or self.workspace_dir).resolve()
        resolved = Path(source).resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise ValueError("只能发布 workspace 工作区内的文件")
        if not resolved.is_file():
            raise ValueError("只能返回文件")
        if resolved.stat().st_size > MAX_ARTIFACT_BYTES:
            raise ValueError("单个附件文件不能超过 50MB")

        artifact_id = uuid4().hex
        folder = self.generated_dir / artifact_id
        folder.mkdir(parents=True)
        shutil.copyfile(resolved, folder / resolved.name)
        return {
            "id": artifact_id,
            "name": resolved.name,
            "media_type": mimetypes.guess_type(resolved.name)[0]
            or "application/octet-stream",
            "download_url": f"/api/artifacts/{artifact_id}",
        }

    def source_pdf(self, value: str | Path) -> Path:
        """校验并解析位于 data/pdfs 内的本地 PDF 原件路径（防止目录穿越与符号链接绕过）。"""
        path = resolve_source(value, project_root=self.project_root)
        root = (self.data_dir / "pdfs").resolve()
        if path is None:
            raise ValueError("仅支持打开项目PDF来源")
        resolved = path.resolve()
        if (
            not resolved.is_relative_to(root)
            or resolved.suffix.lower() != ".pdf"
            or not resolved.is_file()
        ):
            raise ValueError("仅支持打开项目PDF来源")
        return resolved

    def artifact(self, artifact_id: str) -> Path:
        """按 32 位十六进制 artifact_id 查找已发布的生成附件（拒绝符号链接与目录越界）。"""
        if not re.fullmatch(r"[a-f0-9]{32}", artifact_id):
            raise FileNotFoundError("文档不存在")
        root = self.generated_dir.resolve()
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
