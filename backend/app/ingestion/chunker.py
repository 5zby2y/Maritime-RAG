"""Pack document units into token-bounded chunks and publish JSONL batches."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from ..core.config import PROJECT_ROOT
from ..infra.embedding_client import MODEL_NAME
from ..infra.storage import portable_path, sha256_json, sha256_text
from ..infra.token_counter import TokenCounter
from .chunking.tables import split_table, split_table_row
from .chunking.units import (
    ChunkerConfig,
    Unit,
    clean_text,
    document_units,
    embedding_context,
    embedding_text,
    merge_units,
    unique_items,
)

__all__ = [
    "CHUNKER_VERSION",
    "ChunkerConfig",
    "TokenCounter",
    "Unit",
    "chunk_directory",
    "chunk_document",
    "document_units",
    "main",
    "split_table_row",
]

logger = logging.getLogger(__name__)

CHUNKER_VERSION = "1.4.0-structure"

MIN_ADAPTIVE_OVERLAP = 24


def _fit_adaptive_overlap(
    carry: Unit,
    atom: Unit,
    *,
    context: str,
    counter: TokenCounter,
    max_tokens: int,
) -> Unit | None:
    """Keep full overlap when possible; otherwise shrink to fit remaining budget."""
    if (
        counter.count(embedding_text(context, merge_units([carry, atom]).text))
        <= max_tokens
    ):
        return carry
    atom_tokens = counter.count(embedding_text(context, atom.text))
    remaining = max_tokens - atom_tokens - 4
    while remaining >= MIN_ADAPTIVE_OVERLAP:
        shrunk_tail = counter.tail(carry.text, remaining)
        if not shrunk_tail:
            break
        candidate = replace(carry, text=shrunk_tail)
        if (
            counter.count(embedding_text(context, merge_units([candidate, atom]).text))
            <= max_tokens
        ):
            return candidate
        remaining -= 8
    return None


def _settings(
    config: ChunkerConfig | None, counter: TokenCounter | None
) -> tuple[ChunkerConfig, TokenCounter]:
    config = config or ChunkerConfig()
    config.validate()
    counter = counter or TokenCounter.load(
        config.tokenizer_model,
        require_exact=config.require_exact_tokens,
    )
    return config, counter


def _pack_units(
    units: list[Unit], title: str, config: ChunkerConfig, counter: TokenCounter, make
):
    """Pack adjacent text within a section, flushing before figures and tables."""
    pending = []
    carry = None

    def budget(u):
        # The exact combined length is checked again before emission.
        return (
            config.max_tokens
            - counter.count(embedding_context(title, u.section_path))
            - 8
        )

    def flush(*, continue_section=False):
        nonlocal pending, carry
        if not pending:
            return
        u = merge_units(pending)
        overlap = counter.count(carry.text) if carry is not None else 0
        make(u, overlap=overlap)
        carry = None
        if continue_section and config.overlap_tokens and not u.formula_group:
            tail = counter.tail(u.text, config.overlap_tokens)
            if tail:
                # A tail can span source blocks/pages. Preserve provenance rather
                # than falsely attribute it only to the final page.
                carry = replace(u, text=tail, split_reason="overlap")
        pending = []

    for unit in units:
        if unit.kind != "text":
            flush()
            carry = None
            if unit.kind == "figure":
                parts = counter.split(unit.text, budget(unit))
                for part in parts:
                    make(replace(unit, text=part))
                continue
            for part, extra in split_table(
                unit, title, counter, config.max_tokens, budget(unit)
            ):
                make(part, extra=extra)
            continue
        if pending and pending[-1].section_path != unit.section_path:
            flush()
            carry = None
        if carry is not None and carry.section_path != unit.section_path:
            carry = None
        text_parts = counter.split(unit.text, budget(unit))
        for part in text_parts:
            atom = replace(
                unit,
                text=part,
                split_reason="oversize_semantic_unit" if len(text_parts) > 1 else None,
            )
            proposed = merge_units(pending + [atom]) if pending else atom
            if (
                pending
                and counter.count(
                    embedding_text(
                        embedding_context(title, atom.section_path), proposed.text
                    )
                )
                > config.max_tokens
            ):
                flush(continue_section=True)
            if not pending and carry is not None:
                carry = _fit_adaptive_overlap(
                    carry,
                    atom,
                    context=embedding_context(title, atom.section_path),
                    counter=counter,
                    max_tokens=config.max_tokens,
                )
                if carry is not None:
                    pending = [carry]
            pending.append(atom)
            combined = merge_units(pending)
            if (
                counter.count(
                    embedding_text(
                        embedding_context(title, atom.section_path), combined.text
                    )
                )
                >= config.target_tokens
            ):
                flush(continue_section=True)
    flush()


def chunk_document(
    data: dict[str, Any],
    source_json: str | Path,
    config: ChunkerConfig | None = None,
    counter: TokenCounter | None = None,
) -> tuple[list[dict], dict]:
    config, counter = _settings(config, counter)
    if not isinstance(data.get("pages"), list) or not data.get("file_name"):
        raise ValueError("不是 PDF parser 的 JSON sidecar：需要 pages 和 file_name")
    source = Path(source_json).resolve()
    metadata = data.get("metadata") or {}
    title = clean_text(metadata.get("title") or Path(data["file_name"]).stem)
    doc_id = data.get("sha256") or sha256_json(data)
    units, skipped = document_units(data, config, doc_id)
    chunks = []

    def make(u: Unit, *, overlap: int = 0, extra: dict | None = None):
        context = embedding_context(title, u.section_path)
        embedding = embedding_text(context, u.text)
        tokens = counter.count(embedding)
        if tokens > config.max_tokens:
            raise ValueError(
                f"{data['file_name']} p{u.pages}: chunk 仍超过上限 ({tokens}>{config.max_tokens})"
            )
        index = len(chunks)
        signature = json.dumps(
            [
                CHUNKER_VERSION,
                doc_id,
                u.kind,
                u.section_path,
                u.pages,
                embedding,
                u.table_ids,
            ],
            ensure_ascii=False,
        )
        cid = f"{doc_id[:16]}_{index:06d}_{sha256_text(signature)[:12]}"
        image_paths = unique_items(u.image_paths)
        chunks.append(
            {
                "chunk_id": cid,
                "document_id": doc_id,
                "source_file": data["file_name"],
                "source_json": portable_path(source),
                "source_pdf": portable_path(data.get("file_path")),
                "title": title,
                "author": metadata.get("author", ""),
                "section": u.section_path[0] if u.section_path else "",
                "subsection": u.section_path[-1] if len(u.section_path) > 1 else "",
                "section_path": list(u.section_path),
                "page_start": min(u.pages),
                "page_end": max(u.pages),
                "pages": sorted(set(u.pages)),
                "chunk_index": index,
                "content_type": u.kind,
                "text": u.text,
                "embedding_text": embedding,
                "token_count": tokens,
                "token_count_mode": counter.mode,
                "tokenizer_model": counter.model_name,
                "short_chunk": tokens < config.min_tokens,
                "overlap_tokens": overlap,
                "formula_group": u.formula_group,
                "split_reason": u.split_reason,
                "image_paths": image_paths,
                "image_files": [portable_path(source.parent / p) for p in image_paths],
                "table_ids": u.table_ids,
                "block_refs": u.block_refs,
                "parser_version": data.get("parser_version"),
                "chunker_version": CHUNKER_VERSION,
                **(extra or {}),
            }
        )

    _pack_units(units, title, config, counter, make)
    report = {
        "source_file": data["file_name"],
        "document_id": doc_id,
        "chunk_count": len(chunks),
        "types": dict(Counter(c["content_type"] for c in chunks)),
        "skipped_pages": skipped,
        "short_chunks": sum(c["short_chunk"] for c in chunks),
        "token_count_mode": counter.mode,
        "split_table_row_chunks": sum(
            c["split_reason"] == "oversize_table_row" for c in chunks
        ),
        "missing_images": sorted(
            {
                p
                for c in chunks
                for p in c["image_files"]
                if not (PROJECT_ROOT / Path(p)).is_file()
            }
        ),
        "status": "ok" if chunks else "no_chunks",
    }
    return chunks, report


def chunk_directory(
    input_dir: str | Path,
    output_jsonl: str | Path,
    *,
    config: ChunkerConfig | None = None,
    counter: TokenCounter | None = None,
) -> dict:
    config, counter = _settings(config, counter)
    root = Path(input_dir).resolve()
    output = Path(output_jsonl).resolve()
    if not root.exists():
        raise FileNotFoundError(f"解析结果不存在：{root}")
    paths = [root] if root.is_file() else sorted(root.rglob("*.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    reports = []
    seen = set()
    total = 0
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=output.parent, delete=False, suffix=".tmp"
        ) as f:
            temp = Path(f.name)
            for path in paths:
                try:
                    data = json.loads(path.read_text(encoding="utf-8-sig"))
                    if (
                        not isinstance(data, dict)
                        or not isinstance(data.get("pages"), list)
                        or not data.get("file_name")
                    ):
                        continue
                    doc_id = data.get("sha256")
                    if doc_id and doc_id in seen:
                        reports.append(
                            {"source_json": str(path), "status": "duplicate_document"}
                        )
                        continue
                    chunks, report = chunk_document(data, path, config, counter)
                    # Buffer one document so errors never publish half a paper.
                    for chunk in chunks:
                        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                    if doc_id:
                        seen.add(doc_id)
                    total += len(chunks)
                    reports.append(report)
                except Exception as exc:
                    logger.exception("切块失败：%s", path)
                    reports.append(
                        {"source_json": str(path), "status": "error", "error": str(exc)}
                    )
            f.flush()
            os.fsync(f.fileno())
        failed = any(report["status"] == "error" for report in reports)
        summary = {
            "chunker_version": CHUNKER_VERSION,
            "config": asdict(config),
            "total_chunks": total,
            "token_count_mode": counter.mode,
            "documents": reports,
            "output": str(output),
            "published": False,
        }
        if failed or not total:
            output.with_suffix(".report.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            raise RuntimeError(
                "部分文档切块失败或没有可入库内容；原切块文件未替换，请查看 "
                + str(output.with_suffix(".report.json"))
            )
        temp.replace(output)
        summary["published"] = True
        output.with_suffix(".report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    logger.info("切块完成：%s chunks → %s", total, output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", default=str(PROJECT_ROOT / "data" / "markdown")
    )
    parser.add_argument(
        "--output", default=str(PROJECT_ROOT / "data" / "chunks" / "chunks.jsonl")
    )
    parser.add_argument("--tokenizer", default=MODEL_NAME)
    parser.add_argument("--require-exact-tokens", action="store_true")
    parser.add_argument("--include-references", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    chunk_directory(
        args.input,
        args.output,
        config=ChunkerConfig(
            tokenizer_model=args.tokenizer,
            require_exact_tokens=args.require_exact_tokens,
            include_references=args.include_references,
        ),
    )


if __name__ == "__main__":
    main()
