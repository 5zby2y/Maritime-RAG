"""海事知识库检索证据整理与轻量来源编号辅助工具。"""

from __future__ import annotations

import re
from typing import Any

CITATION_TAG_RE = re.compile(r"\[S\d+(?:\s*[,，、]\s*S\d+)*\]")
_SINGLE_SID_RE = re.compile(r"S\d+")

STRUCTURED_DATA_TYPES = frozenset({"ais_database", "weather_data"})

_COPIED_META_KEYS = (
    "document_id", "logical_document_id", "version_id", "canonical_title",
    "version_label", "publication_status", "section", "subsection",
    "section_path", "block_refs", "page_start", "page_end",
)


def prepare_evidence(results: list[dict[str, Any]], budget: int = 48000) -> list[dict[str, Any]]:
    """按字符预算去重整理检索片段并分配 S1..Sn 编号。"""
    evidence: list[dict[str, Any]] = []
    seen: set[str] = set()
    used = 0
    for row in results:
        cid, text = row["chunk_id"], str(row["text"])
        if cid in seen or used + len(text) > budget:
            continue
        seen.add(cid)
        used += len(text)
        meta = row.get("chunk_metadata") or {}
        item: dict[str, Any] = {
            "id": f"S{len(evidence) + 1}",
            "chunk_id": cid,
            **{k: row[k] for k in _COPIED_META_KEYS if k in row},
            "source_file": row["source_file"],
            "title": row.get("title"),
            "pages": row["pages"],
            "content_type": row["content_type"],
            "text": text,
            "score": row["score"],
            "source_pdf": row.get("source_pdf"),
            "image_files": row.get("image_files", []),
            "table_ids": row.get("table_ids", []),
            "table_structure_warning": meta.get("table_structure_warning"),
            "formula_group": row.get("formula_group", False),
        }
        if meta.get("source_url"):
            item.update(url=meta["source_url"], source_type="webpage", pages=[])
        evidence.append(item)
    return evidence


def extract_cited_ids(text: str, valid_ids: set[str]) -> list[str]:
    """从回答正文中提取实际引用且存在于证据池中的来源编号（按出现顺序去重）。"""
    found: list[str] = []
    seen: set[str] = set()
    for match in CITATION_TAG_RE.finditer(text or ""):
        for sid in _SINGLE_SID_RE.findall(match.group(0)):
            if sid in valid_ids and sid not in seen:
                seen.add(sid)
                found.append(sid)
    return found


def strip_unknown_citations(text: str, valid_ids: set[str]) -> str:
    """保留指向有效来源的 [S1] 标注，移除无效或不存在的引用编号。"""
    if not text:
        return ""

    def _replace(match: re.Match[str]) -> str:
        kept = [sid for sid in _SINGLE_SID_RE.findall(match.group(0)) if sid in valid_ids]
        return "".join(f"[{sid}]" for sid in dict.fromkeys(kept))

    cleaned = CITATION_TAG_RE.sub(_replace, text)
    return re.sub(r"[ \t]+\n", "\n", cleaned).strip()
