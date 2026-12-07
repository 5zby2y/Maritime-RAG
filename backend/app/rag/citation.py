"""Evidence preparation, verbatim citation validation, quote repair, and answer rendering."""

from __future__ import annotations

import re

QUOTE_CHOICE_LEN = 180
QUOTE_CHOICES_PER_SOURCE = 100
QUOTE_CHOICES_TOTAL = 300
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[。！？；;\n])\s*|(?<!\bReg)(?<!\bCh)(?<!\bNo)(?<!\bArt)(?<!\bSec)(?<!\bCirc)(?<!\bpara)(?<!\bFig)(?<=[.!?])\s+"
)
CITATION_TAG_RE = re.compile(r"\[S\d+(?:\s*[,，、]\s*S\d+)*\]")


def _slice_span(span: str, max_len: int = QUOTE_CHOICE_LEN) -> list[str]:
    if len(span) <= max_len:
        return [span]
    chunks: list[str] = []
    pos = 0
    n = len(span)
    while pos < n:
        if n - pos <= max_len:
            tail = span[pos:].strip()
            if tail:
                chunks.append(tail)
            break
        end = pos + max_len
        space = span.rfind(" ", pos + max_len // 2, end + 1)
        if space > pos:
            end = space
        piece = span[pos:end].strip()
        if piece:
            chunks.append(piece)
        pos = end + (1 if end < n and span[end] == " " else 0)
    return chunks


def prepare_evidence(results: list[dict], budget: int = 48000) -> list[dict]:
    evidence = []
    seen = set()
    used = 0
    for row in results:
        if row["chunk_id"] in seen:
            continue
        seen.add(row["chunk_id"])
        text = "\n".join(row.get("section_path") or []) + "\n" + row["text"]
        if used + len(text) > budget:
            continue
        used += len(text)
        item = {
            "id": f"S{len(evidence) + 1}",
            "chunk_id": row["chunk_id"],
            **{
                key: row[key]
                for key in (
                    "document_id",
                    "logical_document_id",
                    "version_id",
                    "version_label",
                    "publication_status",
                    "section",
                    "subsection",
                    "section_path",
                    "block_refs",
                    "page_start",
                    "page_end",
                )
                if key in row
            },
            "source_file": row["source_file"],
            "title": row.get("title"),
            "pages": row["pages"],
            "content_type": row["content_type"],
            "text": text,
            "score": row["score"],
            "source_pdf": row.get("source_pdf"),
            "image_files": row.get("image_files", []),
            "table_ids": row.get("table_ids", []),
            "table_structure_warning": (row.get("chunk_metadata") or {}).get(
                "table_structure_warning"
            ),
            "formula_group": row.get("formula_group", False),
        }
        metadata = row.get("chunk_metadata") or {}
        if metadata.get("source_url"):
            item.update(url=metadata["source_url"], source_type="webpage", pages=[])
        evidence.append(item)
    return evidence


def normalized_quote(value: str) -> str:
    return re.sub(r"\s+", "", re.sub(r"<br\s*/?>", "", value, flags=re.IGNORECASE))


def validate_answer(data: dict, evidence: list[dict]) -> tuple[dict, list[str]]:
    sources = {item["id"]: item for item in evidence}
    status = data.get("status") if isinstance(data, dict) else None
    claims = data.get("claims") if isinstance(data, dict) else None
    limitations = data.get("limitations") if isinstance(data, dict) else None
    if (
        status not in ("answered", "partial", "insufficient")
        or not isinstance(claims, list)
        or not isinstance(limitations, str)
    ):
        raise ValueError("回答结构不符合约定")
    if CITATION_TAG_RE.search(limitations):
        raise ValueError("不足说明不得自行插入引用编号")
    if status == "insufficient" and (claims or not limitations.strip()):
        raise ValueError("证据不足回答必须说明不足且不得附带事实结论")
    if status != "insufficient" and not claims:
        raise ValueError("回答缺少有引用的事实")
    if status == "partial" and not limitations.strip():
        raise ValueError("部分回答必须说明不足")
    if status == "answered" and limitations.strip():
        raise ValueError("完整回答不得包含不足说明，请使用 partial")

    used = []
    for claim in claims:
        text = claim.get("text") if isinstance(claim, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError("事实文本为空")
        if CITATION_TAG_RE.search(text):
            raise ValueError("事实文本不得自行插入引用编号")
        citations, support = claim.get("citations"), claim.get("support")
        if (
            not isinstance(citations, list)
            or not citations
            or not all(isinstance(s, str) and s in sources for s in citations)
        ):
            raise ValueError("回答引用了本次检索不存在的证据")
        if not isinstance(support, list) or not support:
            raise ValueError("回答缺少逐字支持片段")
        supported = set()
        for item in support:
            sid = item.get("source") if isinstance(item, dict) else None
            quote = item.get("quote") if isinstance(item, dict) else None
            if (
                not isinstance(sid, str)
                or sid not in citations
                or not isinstance(quote, str)
                or not quote.strip()
            ):
                raise ValueError("支持片段来源无效")
            normalized = normalized_quote(quote)
            if not normalized or normalized not in normalized_quote(
                sources[sid]["text"]
            ):
                raise ValueError(f"{sid}支持片段并非连续证据原文：{quote[:160]}")
            supported.add(sid)
        if supported != set(citations):
            raise ValueError("引用缺少对应原文片段")
        used.extend(citations)
    return data, list(dict.fromkeys(used))


def render_answer(data: dict) -> str:
    answer = "\n\n".join(
        claim["text"] + " " + "".join(f"[{sid}]" for sid in claim["citations"])
        for claim in data["claims"]
    )
    if data["limitations"].strip():
        answer += "\n\n证据不足说明：" + data["limitations"]
    return answer


def general_answer_text(data: dict) -> str:
    answer = data.get("answer")
    if (
        not isinstance(answer, str)
        or not answer.strip()
        or CITATION_TAG_RE.search(answer)
    ):
        raise ValueError("通用知识回答为空或包含不适用的资料引用")
    return answer.strip()


def quote_choices(evidence: list[dict]) -> list[dict]:
    per_source = max(
        1, min(QUOTE_CHOICES_PER_SOURCE, QUOTE_CHOICES_TOTAL // max(1, len(evidence)))
    )
    choices = []
    for source in evidence:
        spans = [
            s.strip()
            for s in _SENTENCE_SPLIT_RE.split(source["text"])
            if s and s.strip()
        ]
        choices.append(
            {
                "source": source["id"],
                "quotes": [
                    piece
                    for span in spans
                    for piece in _slice_span(span, QUOTE_CHOICE_LEN)
                ][:per_source],
            }
        )
    return choices


def restore_selected_quotes(data, choices: list[dict]):
    lookup = {item["source"]: item["quotes"] for item in choices}
    if not isinstance(data, dict):
        return data
    for claim in data.get("claims", []) if isinstance(data.get("claims"), list) else []:
        if not isinstance(claim, dict) or not isinstance(claim.get("support"), list):
            continue
        for support in claim["support"]:
            if not isinstance(support, dict):
                continue
            index = support.get("quote_index")
            source = support.get("source")
            quotes = lookup.get(source, []) if isinstance(source, str) else []
            if type(index) is int and 0 <= index < len(quotes):
                support["quote"] = quotes[index]
    return data
