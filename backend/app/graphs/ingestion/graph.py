"""Enterprise ingestion manifest planner, LangGraph StateGraph, and CLI entrypoint."""

from __future__ import annotations

import argparse
import contextvars
import hashlib
import logging
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from ...core.settings import DATA_DIR, configure_logging
from ...domain.ingestion.chunker import chunk_files
from .state import IngestionManifest, IngestionState, IngestMode, ManifestEntry

DEFAULT_STAGE_VERSIONS: dict[str, str] = {
    "planner": "1.0",
    "parser": "1.0",
    "chunker": "1.0",
    "embedder": "1.0",
    "indexer": "1.0",
}

_ACTIVE_INGEST_FILES: contextvars.ContextVar[tuple[str, ...] | None] = (
    contextvars.ContextVar("_ACTIVE_INGEST_FILES", default=None)
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _discover_input_files(input_path: str | Path | None) -> list[Path]:
    if not input_path:
        return []
    target = Path(input_path).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"输入路径不存在：{target}")
    if target.is_file():
        return [target]
    return sorted(p.resolve() for p in target.rglob("*.pdf") if p.is_file())


def _coerce_mode(mode: IngestMode | str) -> IngestMode:
    if isinstance(mode, IngestMode):
        return mode
    return IngestMode(str(mode).strip().lower())


def _default_parse_batch(
    input_path: str | Path, markdown_dir: str | Path
) -> list[Path]:
    """Parse PDFs under input_path and return the exact sidecar JSON paths created."""
    from ...domain.ingestion.parser import process_pdf_batch_with_paths

    _documents, json_paths = process_pdf_batch_with_paths(input_path, markdown_dir)
    return json_paths


def plan_ingestion_manifest(
    input_path: str | Path | None = None,
    *,
    mode: IngestMode | str = IngestMode.FULL_REBUILD,
    existing_versions: set[str] | Sequence[str] | None = None,
    delete_version_ids: Sequence[str] | set[str] | None = None,
    base_run_id: str = "",
    stage_versions: dict[str, str] | None = None,
    manifest_id: str | None = None,
) -> IngestionManifest:
    """Plan a deterministic immutable IngestionManifest for full, incremental, or delete runs."""
    resolved_mode = _coerce_mode(mode)
    resolved_stages = {**DEFAULT_STAGE_VERSIONS, **(stage_versions or {})}
    resolved_id = str(manifest_id or f"manifest-{uuid.uuid4().hex[:12]}")

    if resolved_mode == IngestMode.DELETE:
        unique_ids = sorted(
            {str(vid).strip() for vid in (delete_version_ids or ()) if str(vid).strip()}
        )
        entries = tuple(
            ManifestEntry(
                file_path="",
                file_name="",
                version_id=vid,
                action="delete",
                size_bytes=0,
                reason="marked_for_deletion",
            )
            for vid in unique_ids
        )
        return IngestionManifest(
            manifest_id=resolved_id,
            mode=resolved_mode,
            base_run_id=str(base_run_id or ""),
            entries=entries,
            stage_versions=resolved_stages,
        )

    existing_set = {
        str(v).strip() for v in (existing_versions or ()) if str(v).strip()
    }
    files = _discover_input_files(input_path)
    planned: list[ManifestEntry] = []
    for file_path in files:
        content_hash = _sha256_file(file_path)
        size_bytes = file_path.stat().st_size
        if resolved_mode == IngestMode.INCREMENTAL_UPSERT and content_hash in existing_set:
            planned.append(
                ManifestEntry(
                    file_path=str(file_path),
                    file_name=file_path.name,
                    version_id=content_hash,
                    action="skip",
                    size_bytes=size_bytes,
                    reason="unchanged_sha256",
                )
            )
        else:
            planned.append(
                ManifestEntry(
                    file_path=str(file_path),
                    file_name=file_path.name,
                    version_id=content_hash,
                    action="ingest",
                    size_bytes=size_bytes,
                    reason=(
                        "full_rebuild"
                        if resolved_mode == IngestMode.FULL_REBUILD
                        else "new_or_modified"
                    ),
                )
            )

    return IngestionManifest(
        manifest_id=resolved_id,
        mode=resolved_mode,
        base_run_id=str(base_run_id or ""),
        entries=tuple(planned),
        stage_versions=resolved_stages,
    )


def _build_pipeline_subgraph(
    *,
    parse_fn: Callable[[str | Path, str | Path], Sequence[str | Path]] | None = None,
    chunk_fn: Callable[[Sequence[str | Path], Path], dict[str, Any]] | None = None,
    embed_fn: Callable[[Path, Path], dict[str, Any]] | None = None,
    index_fn: Callable[[Path], dict[str, Any]] | None = None,
):
    """Build the core parse -> chunk -> embed -> (index) LangGraph subgraph.

    Explicitly threads ``parsed_json_paths`` from ``parse_node`` into ``chunk_node``
    so stale JSON files previously written to ``output_root/markdown`` can never leak
    into a single-file or scoped ingestion run.
    """

    def parse_node(state: IngestionState) -> IngestionState:
        started = perf_counter()
        output_root = Path(state["output_root"]).expanduser().resolve()
        markdown_dir = output_root / "markdown"
        runner = parse_fn or _default_parse_batch
        raw_paths = runner(state["input_path"], markdown_dir)
        json_paths = [str(Path(p).expanduser().resolve()) for p in raw_paths]
        timings = dict(state.get("stage_timings") or {})
        timings["parse"] = round(perf_counter() - started, 4)
        return {
            "parsed_json_paths": json_paths,
            "document_count": len(json_paths),
            "stage_timings": timings,
        }

    def chunk_node(state: IngestionState) -> IngestionState:
        started = perf_counter()
        output_root = Path(state["output_root"]).expanduser().resolve()
        chunks_jsonl = output_root / "chunks" / "chunks.jsonl"
        explicit_paths = list(state.get("parsed_json_paths") or [])
        if chunk_fn is not None:
            report = chunk_fn(explicit_paths, chunks_jsonl)
        else:
            report = chunk_files(explicit_paths, chunks_jsonl)
        timings = dict(state.get("stage_timings") or {})
        timings["chunk"] = round(perf_counter() - started, 4)
        return {
            "chunk_report": report,
            "stage_timings": timings,
        }

    def embed_node(state: IngestionState) -> IngestionState:
        started = perf_counter()
        output_root = Path(state["output_root"]).expanduser().resolve()
        chunks_jsonl = output_root / "chunks" / "chunks.jsonl"
        embeddings_dir = output_root / "embeddings"
        if embed_fn is not None:
            report = embed_fn(chunks_jsonl, embeddings_dir)
        else:
            from ...domain.ingestion.embedder import build_embeddings

            report = build_embeddings(chunks_jsonl, embeddings_dir)
        timings = dict(state.get("stage_timings") or {})
        timings["embed"] = round(perf_counter() - started, 4)
        return {
            "embed_report": report,
            "index_report": None,
            "stage_timings": timings,
        }

    def route_after_embed(state: IngestionState) -> Literal["index_node", "end"]:
        return "index_node" if state.get("publish") else "end"

    def index_node(state: IngestionState) -> IngestionState:
        started = perf_counter()
        output_root = Path(state["output_root"]).expanduser().resolve()
        embeddings_dir = output_root / "embeddings"
        if index_fn is not None:
            report = index_fn(embeddings_dir)
        else:
            from ...domain.ingestion.indexer import import_vectors

            report = import_vectors(embeddings_dir)
        timings = dict(state.get("stage_timings") or {})
        timings["index"] = round(perf_counter() - started, 4)
        return {
            "index_report": report,
            "stage_timings": timings,
        }

    builder = StateGraph(IngestionState)
    builder.add_node("parse_node", parse_node)
    builder.add_node("chunk_node", chunk_node)
    builder.add_node("embed_node", embed_node)
    builder.add_node("index_node", index_node)

    builder.add_edge(START, "parse_node")
    builder.add_edge("parse_node", "chunk_node")
    builder.add_edge("chunk_node", "embed_node")
    builder.add_conditional_edges(
        "embed_node",
        route_after_embed,
        {
            "index_node": "index_node",
            "end": END,
        },
    )
    builder.add_edge("index_node", END)
    return builder.compile()


def build_ingestion_graph(
    *,
    checkpointer: Any = None,
    mode: IngestMode | str = IngestMode.FULL_REBUILD,
    parse_fn: Callable[[str | Path, str | Path], Sequence[str | Path]] | None = None,
    chunk_fn: Callable[[Sequence[str | Path], Path], dict[str, Any]] | None = None,
    embed_fn: Callable[[Path, Path], dict[str, Any]] | None = None,
    index_fn: Callable[[Path], dict[str, Any]] | None = None,
    delete_fn: Callable[[Sequence[str]], dict[str, Any]] | None = None,
):
    """Build and compile the enterprise ingestion graph (manifest planning + parse/chunk/embed/index)."""
    default_mode = _coerce_mode(mode)
    base_parse = parse_fn or _default_parse_batch

    def scoped_parse(input_path: str | Path, markdown_dir: str | Path) -> list[Path]:
        selected = _ACTIVE_INGEST_FILES.get()
        if selected is None:
            return [Path(p) for p in base_parse(input_path, markdown_dir)]
        collected: list[Path] = []
        for file_path in selected:
            collected.extend(Path(p) for p in base_parse(Path(file_path), markdown_dir))
        return collected

    pipeline_graph = _build_pipeline_subgraph(
        parse_fn=scoped_parse,
        chunk_fn=chunk_fn,
        embed_fn=embed_fn,
        index_fn=index_fn,
    )

    def plan_manifest_node(state: IngestionState) -> IngestionState:
        started = perf_counter()
        effective_mode = _coerce_mode(state.get("mode") or default_mode)
        manifest = plan_ingestion_manifest(
            state.get("input_path"),
            mode=effective_mode,
            existing_versions=state.get("existing_versions"),
            delete_version_ids=state.get("delete_version_ids"),
            base_run_id=str(state.get("base_run_id") or ""),
        )
        timings = dict(state.get("stage_timings") or {})
        timings["plan"] = round(perf_counter() - started, 4)
        return {
            "mode": effective_mode.value,
            "manifest": manifest.to_dict(),
            "skipped_files": [e.file_path for e in manifest.skipped_entries],
            "deleted_version_ids": [],
            "delete_report": None,
            "stage_timings": timings,
        }

    def route_after_plan(
        state: IngestionState,
    ) -> Literal["delete_node", "pipeline_node", "noop_node"]:
        manifest = IngestionManifest.from_dict(state["manifest"])
        if manifest.mode == IngestMode.DELETE:
            return "delete_node"
        if not manifest.ingest_entries:
            return "noop_node"
        return "pipeline_node"

    def delete_node(state: IngestionState) -> IngestionState:
        started = perf_counter()
        manifest = IngestionManifest.from_dict(state["manifest"])
        version_ids = [entry.version_id for entry in manifest.delete_entries]
        if delete_fn is not None:
            report = delete_fn(version_ids)
        else:
            report = {
                "mode": IngestMode.DELETE.value,
                "deleted_version_ids": version_ids,
                "count": len(version_ids),
            }
        timings = dict(state.get("stage_timings") or {})
        timings["delete"] = round(perf_counter() - started, 4)
        return {
            "parsed_json_paths": [],
            "document_count": 0,
            "deleted_version_ids": version_ids,
            "delete_report": report,
            "stage_timings": timings,
        }

    def noop_node(state: IngestionState) -> IngestionState:
        timings = dict(state.get("stage_timings") or {})
        timings.setdefault("parse", 0.0)
        return {
            "parsed_json_paths": [],
            "document_count": 0,
            "chunk_report": {"skipped": True, "document_count": 0, "chunk_count": 0},
            "embed_report": {"skipped": True, "chunk_count": 0},
            "index_report": None,
            "stage_timings": timings,
        }

    def pipeline_node(state: IngestionState) -> IngestionState:
        manifest = IngestionManifest.from_dict(state["manifest"])
        selected_files: tuple[str, ...] | None = None
        if manifest.mode == IngestMode.INCREMENTAL_UPSERT:
            selected_files = tuple(entry.file_path for entry in manifest.ingest_entries)

        token = _ACTIVE_INGEST_FILES.set(selected_files)
        try:
            sub_result = pipeline_graph.invoke(
                {
                    "input_path": str(state["input_path"]),
                    "output_root": str(state["output_root"]),
                    "publish": bool(state.get("publish", False)),
                }
            )
        finally:
            _ACTIVE_INGEST_FILES.reset(token)

        timings = {
            **dict(state.get("stage_timings") or {}),
            **dict(sub_result.get("stage_timings") or {}),
        }
        return {
            "parsed_json_paths": list(sub_result.get("parsed_json_paths") or []),
            "document_count": int(sub_result.get("document_count", 0)),
            "chunk_report": dict(sub_result.get("chunk_report") or {}),
            "embed_report": dict(sub_result.get("embed_report") or {}),
            "index_report": sub_result.get("index_report"),
            "stage_timings": timings,
        }

    builder = StateGraph(IngestionState)
    builder.add_node("plan_manifest", plan_manifest_node)
    builder.add_node("delete_node", delete_node)
    builder.add_node("noop_node", noop_node)
    builder.add_node("pipeline_node", pipeline_node)

    builder.add_edge(START, "plan_manifest")
    builder.add_conditional_edges(
        "plan_manifest",
        route_after_plan,
        {
            "delete_node": "delete_node",
            "pipeline_node": "pipeline_node",
            "noop_node": "noop_node",
        },
    )
    builder.add_edge("delete_node", END)
    builder.add_edge("noop_node", END)
    builder.add_edge("pipeline_node", END)
    return builder.compile(checkpointer=checkpointer)


def ingest(
    input_path: str | Path,
    *,
    output_root: str | Path = DATA_DIR,
    publish: bool = False,
    mode: IngestMode | str = IngestMode.FULL_REBUILD,
) -> dict[str, Any]:
    """Run the parse -> chunk -> embed -> (index) stages via IngestionStateGraph."""
    graph = build_ingestion_graph(mode=mode)
    final_state = graph.invoke(
        {
            "input_path": str(Path(input_path)),
            "output_root": str(Path(output_root)),
            "publish": bool(publish),
            "mode": _coerce_mode(mode).value,
            "stage_timings": {},
        }
    )
    return {
        "documents": final_state["document_count"],
        "parsed_files": final_state.get("parsed_json_paths", []),
        "chunks": final_state["chunk_report"],
        "embeddings": final_state["embed_report"],
        "index": final_state.get("index_report"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DATA_DIR / "pdfs")
    parser.add_argument("--output-root", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Write the generated batch to PostgreSQL",
    )
    args = parser.parse_args()
    configure_logging()
    result = ingest(args.input, output_root=args.output_root, publish=args.publish)
    logging.getLogger(__name__).info("离线入库流程完成：%s", result)


if __name__ == "__main__":
    main()


__all__ = [
    "DEFAULT_STAGE_VERSIONS",
    "build_ingestion_graph",
    "ingest",
    "main",
    "plan_ingestion_manifest",
]
