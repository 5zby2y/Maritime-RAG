"""Evidence preparation, verbatim quote checks and answer rendering.

Pure helpers shared by local RAG, the MCP agent and knowledge_search.
"""

import re


def normalized_quote(value: str) -> str:
    return re.sub(r"\s+", "", re.sub(r"<br\s*/?>", "", value, flags=re.I))


def prepare_evidence(results: list[dict], budget: int = 24000) -> list[dict]:
    evidence = []
    seen = set()
    used = 0
    for row in results:
        if row["chunk_id"] in seen:
            continue
        seen.add(row["chunk_id"])
        # Include the exact heading context: several clause bodies continue a
        # sentence that the parser stored as a heading.
        text = "\n".join(row.get("section_path") or []) + "\n" + row["text"]
        if used + len(text) > budget:
            continue  # Never silently truncate a table/condition/number.
        used += len(text)
        evidence.append(
            {
                "id": f"S{len(evidence) + 1}",
                "chunk_id": row["chunk_id"],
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
        )
        metadata = row.get("chunk_metadata") or {}
        if metadata.get("source_url"):
            evidence[-1].update(url=metadata["source_url"], source_type="webpage", pages=[])
    return evidence


def validate_answer(data: dict, evidence: list[dict]) -> tuple[dict, list[str]]:
    if not isinstance(data, dict):
        raise ValueError("回答结构不符合约定")
    sources = {item["id"]: item for item in evidence}
    status = data.get("status")
    claims, limitations = data.get("claims"), data.get("limitations")
    if (
        status not in ("answered", "partial", "insufficient")
        or not isinstance(claims, list)
        or not isinstance(limitations, str)
    ):
        raise ValueError("回答结构不符合约定")
    if re.search(r"\[S[^\]]*\]", limitations):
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
        if (
            not isinstance(claim, dict)
            or not isinstance(claim.get("text"), str)
            or not claim["text"].strip()
        ):
            raise ValueError("事实文本为空")
        if re.search(r"\[S[^\]]*\]", claim["text"]):
            raise ValueError("事实文本不得自行插入引用编号")
        citations, support = claim.get("citations"), claim.get("support")
        if (
            not isinstance(citations, list)
            or not citations
            or any(not isinstance(s, str) or s not in sources for s in citations)
        ):
            raise ValueError("回答引用了本次检索不存在的证据")
        if not isinstance(support, list) or not support:
            raise ValueError("回答缺少逐字支持片段")
        supported = set()
        for item in support:
            if not isinstance(item, dict):
                raise ValueError("支持片段无效")
            sid, quote = item.get("source"), item.get("quote")
            if (
                not isinstance(sid, str)
                or sid not in citations
                or not isinstance(quote, str)
                or not quote.strip()
            ):
                raise ValueError("支持片段来源无效")
            # Match whitespace variations only; preserve digits/punctuation.
            normalized = normalized_quote(quote)
            if not normalized or normalized not in normalized_quote(sources[sid]["text"]):
                raise ValueError(f"{sid}支持片段并非连续证据原文：{quote[:160]}")
            supported.add(sid)
        if supported != set(citations):
            raise ValueError("引用缺少对应原文片段")
        used.extend(citations)
    return data, list(dict.fromkeys(used))


def render_answer(data: dict) -> str:
    """Render validated claims and their source labels for either answer path."""
    answer = "\n\n".join(
        claim["text"] + " " + "".join(f"[{sid}]" for sid in claim["citations"])
        for claim in data["claims"]
    )
    if data["limitations"].strip():
        answer += "\n\n证据不足说明：" + data["limitations"]
    return answer


def general_answer_text(data: dict) -> str:
    """General model knowledge must never masquerade as cited evidence."""
    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip() or re.search(r"\[S[^\]]*\]", answer):
        raise ValueError("通用知识回答为空或包含不适用的资料引用")
    return answer.strip()
