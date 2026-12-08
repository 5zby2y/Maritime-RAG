"""Enterprise ingestion manifest, mode enum, and LangGraph state definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, TypedDict

ManifestAction = Literal["ingest", "skip", "delete"]


class IngestMode(str, Enum):
    """Explicit ingestion lifecycle modes."""

    FULL_REBUILD = "full_rebuild"
    INCREMENTAL_UPSERT = "incremental_upsert"
    DELETE = "delete"


@dataclass(frozen=True)
class ManifestEntry:
    """Immutable single-item entry inside an IngestionManifest."""

    file_path: str
    file_name: str
    version_id: str
    action: ManifestAction
    size_bytes: int = 0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_path": self.file_path,
            "file_name": self.file_name,
            "version_id": self.version_id,
            "action": self.action,
            "size_bytes": self.size_bytes,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ManifestEntry:
        action = str(data.get("action") or "ingest")
        if action not in ("ingest", "skip", "delete"):
            raise ValueError(f"非法的 ManifestEntry action：{action}")
        return cls(
            file_path=str(data.get("file_path") or ""),
            file_name=str(data.get("file_name") or ""),
            version_id=str(data.get("version_id") or ""),
            action=action,  # type: ignore[arg-type]
            size_bytes=int(data.get("size_bytes", 0)),
            reason=str(data.get("reason") or ""),
        )


@dataclass(frozen=True)
class IngestionManifest:
    """Immutable ingestion execution plan with deterministic serialization."""

    manifest_id: str
    mode: IngestMode
    base_run_id: str = ""
    entries: tuple[ManifestEntry, ...] = ()
    stage_versions: dict[str, str] = field(default_factory=dict)

    @property
    def ingest_entries(self) -> tuple[ManifestEntry, ...]:
        return tuple(e for e in self.entries if e.action == "ingest")

    @property
    def skipped_entries(self) -> tuple[ManifestEntry, ...]:
        return tuple(e for e in self.entries if e.action == "skip")

    @property
    def delete_entries(self) -> tuple[ManifestEntry, ...]:
        return tuple(e for e in self.entries if e.action == "delete")

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_id": self.manifest_id,
            "mode": self.mode.value,
            "base_run_id": self.base_run_id,
            "entries": [entry.to_dict() for entry in self.entries],
            "stage_versions": dict(self.stage_versions),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IngestionManifest:
        raw_mode = data.get("mode", IngestMode.FULL_REBUILD.value)
        mode = raw_mode if isinstance(raw_mode, IngestMode) else IngestMode(str(raw_mode))
        raw_entries = data.get("entries") or ()
        entries = tuple(
            entry if isinstance(entry, ManifestEntry) else ManifestEntry.from_dict(entry)
            for entry in raw_entries
        )
        raw_stages = data.get("stage_versions") or {}
        return cls(
            manifest_id=str(data.get("manifest_id") or ""),
            mode=mode,
            base_run_id=str(data.get("base_run_id") or ""),
            entries=entries,
            stage_versions={str(k): str(v) for k, v in dict(raw_stages).items()},
        )


class IngestionState(TypedDict, total=False):
    """Enterprise LangGraph state for explicit-scope offline ingestion."""

    input_path: str
    output_root: str
    publish: bool
    parsed_json_paths: list[str]
    document_count: int
    chunk_report: dict[str, Any]
    embed_report: dict[str, Any]
    index_report: dict[str, Any] | None
    stage_timings: dict[str, float]
    mode: str
    base_run_id: str
    existing_versions: list[str]
    delete_version_ids: list[str]
    manifest: dict[str, Any]
    skipped_files: list[str]
    deleted_version_ids: list[str]
    delete_report: dict[str, Any] | None


__all__ = [
    "IngestMode",
    "IngestionManifest",
    "IngestionState",
    "ManifestAction",
    "ManifestEntry",
]
