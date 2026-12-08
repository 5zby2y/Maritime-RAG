"""Content-addressed immutable PDF blob storage and tenant/job-isolated task artifact storage."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.settings import DATA_DIR
from .storage import atomic_json, sha256_file

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SAFE_SCOPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_META_FILENAME = ".artifacts_meta.json"


@dataclass(frozen=True)
class BlobRecord:
    """Metadata describing an immutable content-addressed PDF blob."""

    sha256: str
    relpath: str
    size_bytes: int
    original_file_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_valid_version_id(version_id: str | None) -> bool:
    """Return True if `version_id` is a strict 64-character hex SHA-256 digest."""
    return isinstance(version_id, str) and bool(_SHA256_RE.fullmatch(version_id))


def _atomic_copy_file(source: Path, target: Path) -> int:
    """Atomically copy `source` to `target` using fsync + os.replace; return byte size."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.stem[:12]}_",
            suffix=".tmp",
            delete=False,
        ) as dst:
            tmp_path = Path(dst.name)
            with source.open("rb") as src:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
                    total_bytes += len(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
        return total_bytes
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


class ImmutableBlobStore:
    """Content-addressed immutable PDF store: `<root>/sha256/<h[:2]>/<h[2:4]>/<h>.pdf`."""

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = (
            Path(root).expanduser().resolve()
            if root is not None
            else (DATA_DIR / "blobs").resolve()
        )

    def _blob_relpath(self, sha: str) -> str:
        return f"sha256/{sha[:2]}/{sha[2:4]}/{sha}.pdf"

    def _blob_path(self, sha: str) -> Path:
        return (self.root / "sha256" / sha[:2] / sha[2:4] / f"{sha}.pdf").resolve()

    def store_file(self, source_path: Path | str) -> BlobRecord:
        """Hash `source_path`, store atomically by SHA-256, and deduplicate existing valid blobs."""
        source = Path(source_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"待入库源文件不存在：{source}")

        digest = sha256_file(source).lower()
        relpath = self._blob_relpath(digest)
        target = self._blob_path(digest)
        if not target.is_relative_to(self.root):
            raise ValueError("内容寻址目标路径越界")

        if (
            target.is_file()
            and not target.is_symlink()
            and sha256_file(target).lower() == digest
        ):
            return BlobRecord(
                sha256=digest,
                relpath=relpath,
                size_bytes=target.stat().st_size,
                original_file_name=source.name,
            )

        size_bytes = _atomic_copy_file(source, target)
        return BlobRecord(
            sha256=digest,
            relpath=relpath,
            size_bytes=size_bytes,
            original_file_name=source.name,
        )

    def resolve_version(self, version_id: str) -> Path | None:
        """Strictly validate a 64-hex `version_id` and return its immutable PDF path if present."""
        if not is_valid_version_id(version_id):
            return None
        sha = version_id.lower()
        candidate = self._blob_path(sha)
        if not candidate.is_relative_to(self.root):
            return None
        if candidate.is_symlink() or not candidate.is_file():
            return None
        return candidate

    def verify_blob(self, version_id: str) -> bool:
        """Verify on-disk blob integrity against its content-addressed SHA-256 digest."""
        path = self.resolve_version(version_id)
        if path is None:
            return False
        return sha256_file(path).lower() == version_id.lower()


@dataclass(frozen=True)
class TaskArtifactRecord:
    """Metadata for an isolated task artifact stored under `<root>/<tenant_id>/<job_id>/`."""

    tenant_id: str
    job_id: str
    filename: str
    owner_user_id: str
    sha256: str
    size_bytes: int
    relpath: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_scope_segment(value: str, label: str) -> str:
    cleaned = str(value or "").strip()
    if not cleaned or cleaned in {".", ".."} or not _SAFE_SCOPE_RE.fullmatch(cleaned):
        raise ValueError(f"非法的 {label}：{value!r}")
    return cleaned


def _validate_filename(name: str) -> str:
    cleaned = str(name or "").strip()
    if (
        not cleaned
        or cleaned in {".", "..", _META_FILENAME}
        or "/" in cleaned
        or "\\" in cleaned
        or Path(cleaned).name != cleaned
    ):
        raise ValueError(f"非法的产物文件名：{name!r}")
    return cleaned


class TaskArtifactStore:
    """Tenant- and job-isolated artifact storage with ownership metadata validation."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()

    def _job_dir(self, tenant_id: str, job_id: str) -> Path:
        safe_tenant = _validate_scope_segment(tenant_id, "tenant_id")
        safe_job = _validate_scope_segment(job_id, "job_id")
        folder = (self.root / safe_tenant / safe_job).resolve()
        if not folder.is_relative_to(self.root):
            raise ValueError("任务产物目录越界")
        return folder

    def _load_meta(self, folder: Path) -> dict[str, dict[str, Any]]:
        meta_file = folder / _META_FILENAME
        if not meta_file.is_file():
            return {}
        try:
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def put_artifact(
        self,
        *,
        tenant_id: str,
        job_id: str,
        source_path: Path | str,
        owner_user_id: str = "",
        filename: str | None = None,
    ) -> TaskArtifactRecord:
        """Store an artifact under `<root>/<tenant_id>/<job_id>/<filename>` with ownership metadata."""
        source = Path(source_path).expanduser().resolve()
        if source.is_symlink() or not source.is_file():
            raise FileNotFoundError(f"产物源文件不存在或非法：{source}")

        safe_tenant = _validate_scope_segment(tenant_id, "tenant_id")
        safe_job = _validate_scope_segment(job_id, "job_id")
        safe_name = _validate_filename(filename or source.name)

        folder = self._job_dir(safe_tenant, safe_job)
        folder.mkdir(parents=True, exist_ok=True)
        target = (folder / safe_name).resolve()
        if not target.is_relative_to(folder):
            raise ValueError("产物目标路径越界")

        size_bytes = _atomic_copy_file(source, target)
        digest = sha256_file(target).lower()
        relpath = f"{safe_tenant}/{safe_job}/{safe_name}"
        record = TaskArtifactRecord(
            tenant_id=safe_tenant,
            job_id=safe_job,
            filename=safe_name,
            owner_user_id=str(owner_user_id or ""),
            sha256=digest,
            size_bytes=size_bytes,
            relpath=relpath,
            created_at=datetime.now(UTC).isoformat(),
        )

        meta = self._load_meta(folder)
        meta[safe_name] = record.to_dict()
        atomic_json(folder / _META_FILENAME, meta)
        return record

    def get_artifact(
        self,
        *,
        tenant_id: str,
        job_id: str,
        filename: str,
        owner_user_id: str | None = None,
    ) -> Path:
        """Fetch an artifact after verifying tenant, job, optional owner, and hash metadata."""
        safe_tenant = _validate_scope_segment(tenant_id, "tenant_id")
        safe_job = _validate_scope_segment(job_id, "job_id")
        safe_name = _validate_filename(filename)

        folder = self._job_dir(safe_tenant, safe_job)
        meta = self._load_meta(folder)
        entry = meta.get(safe_name)
        if not isinstance(entry, dict):
            raise FileNotFoundError("产物不存在或缺少归属元数据")

        if entry.get("tenant_id") != safe_tenant or entry.get("job_id") != safe_job:
            raise PermissionError("产物归属租户或任务不匹配")
        expected_owner = str(entry.get("owner_user_id") or "")
        if owner_user_id is not None and expected_owner and expected_owner != owner_user_id:
            raise PermissionError("无权访问其他用户的任务产物")

        candidate = (folder / safe_name).resolve()
        if not candidate.is_relative_to(folder) or candidate.is_symlink() or not candidate.is_file():
            raise FileNotFoundError("产物文件不存在")

        expected_sha = str(entry.get("sha256") or "")
        if expected_sha and sha256_file(candidate).lower() != expected_sha.lower():
            raise ValueError("产物内容哈希校验失败")
        return candidate

    def list_artifacts(self, *, tenant_id: str, job_id: str) -> list[dict[str, Any]]:
        """List stored artifact metadata entries for a tenant/job pair."""
        folder = self._job_dir(tenant_id, job_id)
        if not folder.is_dir():
            return []
        meta = self._load_meta(folder)
        return [
            entry
            for entry in meta.values()
            if isinstance(entry, dict)
            and entry.get("tenant_id") == tenant_id
            and entry.get("job_id") == job_id
        ]

    def delete_job(self, *, tenant_id: str, job_id: str) -> None:
        """Remove an isolated job artifact directory safely."""
        folder = self._job_dir(tenant_id, job_id)
        if folder.is_dir():
            shutil.rmtree(folder)


def compute_bytes_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


__all__ = [
    "BlobRecord",
    "ImmutableBlobStore",
    "TaskArtifactRecord",
    "TaskArtifactStore",
    "compute_bytes_sha256",
    "is_valid_version_id",
]
