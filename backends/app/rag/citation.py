"""证据整理、三级引文与数值一致性校验、引用修复切片与最终回答渲染。"""

from __future__ import annotations

import re
from typing import Any

QUOTE_CHOICE_LEN = 360
QUOTE_CHOICES_PER_SOURCE = 100
QUOTE_CHOICES_TOTAL = 300

# 中英文分句正则（避开 Reg. / Ch. / No. / Art. / Sec. / Circ. / para. / Fig. 等海事缩写点号）
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[。！？；;\n])\s*|(?<!\bReg\.)(?<!\bCh\.)(?<!\bNo\.)(?<!\bArt\.)(?<!\bSec\.)(?<!\bCirc\.)(?<!\bpara\.)(?<!\bFig\.)(?<=[.!?])\s+"
)
CITATION_TAG_RE = re.compile(r"\[S\d+(?:\s*[,，、]\s*S\d+)*\]")

_ARABIC_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z0-9_])")
_ANY_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")

_UNIT_CANONICAL: dict[str, str] = {
    "%": "pct", "％": "pct", "percent": "pct", "pct": "pct",
    "天": "day", "日": "day", "day": "day", "days": "day",
    "小时": "hour", "时": "hour", "hour": "hour", "hours": "hour", "hr": "hour", "hrs": "hour",
    "分钟": "minute", "分": "minute", "minute": "minute", "minutes": "minute", "min": "minute", "mins": "minute",
    "秒": "second", "second": "second", "seconds": "second", "sec": "second", "s": "second",
    "年": "year", "year": "year", "years": "year",
    "个月": "month", "月": "month", "month": "month", "months": "month",
    "周": "week", "week": "week", "weeks": "week",
    "节": "knot", "knot": "knot", "knots": "knot", "kt": "knot", "kts": "knot", "kn": "knot",
    "海里": "nm", "nm": "nm", "nautical mile": "nm", "nautical miles": "nm",
    "千米": "km", "公里": "km", "km": "km",
    "米": "m", "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "厘米": "cm", "cm": "cm", "毫米": "mm", "mm": "mm",
    "总吨": "gt", "gt": "gt", "gross tonnage": "gt",
    "载重吨": "dwt", "dwt": "dwt", "deadweight": "dwt", "deadweight tonnage": "dwt",
    "吨": "ton", "ton": "ton", "tons": "ton", "tonne": "ton", "tonnes": "ton",
    "千瓦": "kw", "kw": "kw",
    "倍": "multiple", "度": "deg", "deg": "deg", "℃": "celsius", "c": "celsius",
    "hpa": "hpa", "pa": "pa",
}

_UNIT_PATTERN = (
    r"%|％|天|日|小时|时|分钟|分|秒|年|个月|月|周|节|海里|千米|公里|毫米|厘米|米|"
    r"总吨|载重吨|吨|千瓦|倍|度|℃|hPa|Pa|"
    r"days?|hours?|hrs?|minutes?|mins?|seconds?|years?|months?|weeks?|knots?|kts?|kn|nm|"
    r"nautical\s+miles?|metres?|meters?|km|cm|mm|m|gross\s+tonnage|deadweight(?:\s+tonnage)?|"
    r"tonnes?|tons?|GT|DWT|kW"
)
# 中文数词量值不含单字“时/分”，避免把“净零时”误判为“0小时”
_ZH_UNIT_PATTERN = r"%|％|天|日|小时|分钟|秒|年|个月|月|周|节|海里|千米|公里|毫米|厘米|米|总吨|载重吨|吨|千瓦|倍|度|℃|hPa|Pa"

_EN_NUMS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_EN_WORD_RE = re.compile(
    r"\b(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[\s-]"
    r"(?:one|two|three|four|five|six|seven|eight|nine)|"
    r"(?:one|two|three|four|five|six|seven|eight|nine)\s+(?:hundred|thousand)|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)\b",
    re.IGNORECASE,
)
_ZH_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_UNITS = {"十": 10, "百": 100, "千": 1000}
_ZH_NUM_RE = re.compile(r"[一二两三四五六七八九]?[十百千][零〇一二两三四五六七八九十百千]*|[零〇一二两三四五六七八九]")

_QUANTITY_RE = re.compile(rf"(?<![A-Za-z0-9_])(\d+(?:,\d{{3}})*(?:\.\d+)?)(?:\s*|-)({_UNIT_PATTERN})(?![A-Za-z])", re.IGNORECASE)
_ZH_QUANTITY_RE = re.compile(rf"({_ZH_NUM_RE.pattern})\s*({_ZH_UNIT_PATTERN})(?![A-Za-z])", re.IGNORECASE)
_EN_QUANTITY_RE = re.compile(rf"({_EN_WORD_RE.pattern})[\s-]+({_UNIT_PATTERN})(?![A-Za-z])", re.IGNORECASE)

_ISO_DATE_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})[-/_](0?[1-9]|1[0-2])(?:[-/_](0?[1-9]|[12]\d|3[01]))?(?!\d)")
_EN_MONTHS: dict[str, int] = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_EN_MONTH_PAT = "|".join(sorted(_EN_MONTHS, key=len, reverse=True))
_EN_DATE_DMY_RE = re.compile(rf"\b([12]?\d|3[01])(?:st|nd|rd|th)?\s+({_EN_MONTH_PAT})\.?(?:,?\s+((?:19|20)\d{{2}}))?\b", re.IGNORECASE)
_EN_DATE_MDY_RE = re.compile(rf"\b({_EN_MONTH_PAT})\.?\s+([12]?\d|3[01])(?:st|nd|rd|th)?(?:,?\s+((?:19|20)\d{{2}}))?\b", re.IGNORECASE)
_PER_UNIT_RE = re.compile(r"\b(?:a|per|each|every|one)\s+(?:calendar\s+)?(year|month|week|day|hour)\b|每\s*(年|月|周|日|天|小时)", re.IGNORECASE)
_JSON_KV_RE = re.compile(r'"([A-Za-z0-9_]+)"\s*:\s*(-?\d+(?:\.\d+)?)')

_COPIED_META_KEYS = (
    "document_id", "logical_document_id", "version_id", "canonical_title",
    "version_label", "publication_status", "section", "subsection",
    "section_path", "block_refs", "page_start", "page_end",
)


def _parse_en_number(phrase: str) -> float | None:
    tokens = re.split(r"[\s-]+", phrase.strip().lower())
    if len(tokens) == 1:
        tok = tokens[0]
        return 100.0 if tok == "hundred" else (1000.0 if tok == "thousand" else float(_EN_NUMS[tok]) if tok in _EN_NUMS else None)
    if len(tokens) == 2 and tokens[0] in _EN_NUMS:
        a, b = _EN_NUMS[tokens[0]], tokens[1]
        if b in ("hundred", "thousand"):
            return float(a * (100 if b == "hundred" else 1000))
        if b in _EN_NUMS:
            return float(a + _EN_NUMS[b])
    return None


def _parse_zh_number(text: str) -> float | None:
    total = current = 0
    for ch in text:
        if ch in _ZH_DIGITS:
            current = _ZH_DIGITS[ch]
        elif ch in _ZH_UNITS:
            total += (current or 1) * _ZH_UNITS[ch]
            current = 0
        else:
            return None
    return float(total + current) if text else None


def _fmt_num(value: float) -> str:
    return str(int(value)) if value.is_integer() else f"{value:g}"


def _canon_unit(unit: str) -> str:
    return _UNIT_CANONICAL.get(re.sub(r"\s+", " ", unit.strip().lower()), unit.strip().lower())


def _is_section_ordinal(text: str, start: int, raw_unit: str) -> bool:
    """区分中文“第4节/第A-VIII/1节”（章节号）与“4节”（航速 knot）。"""
    return raw_unit == "节" and bool(re.search(r"第[A-Za-z0-9IVX./\s-]{0,16}$", text[max(0, start - 20) : start]))


def _json_key_unit(key: str) -> str | None:
    """根据 AIS/气象 JSON 字段名推断物理单位（显式后缀优先，其次常见海事字段语义）。"""
    k = key.lower()
    if k in ("season", "year", "start_year", "end_year"):
        return "year"
    if k.endswith(("lat", "lon", "latitude", "longitude", "cog", "heading", "course")):
        return "deg"
    suffix = k.rsplit("_", 1)[-1] if "_" in k else ""
    if suffix in _UNIT_CANONICAL:
        return _UNIT_CANONICAL[suffix]
    if k.endswith(("_ms", "_m_s", "_kmh")):
        return None
    if any(t in k for t in ("draught", "draft", "swh", "wave_height")):
        return "m"
    if any(t in k for t in ("pres", "msl")):
        return "hpa"
    if any(t in k for t in ("dist", "radius", "r34", "r50", "r64", "ne34", "se34", "sw34", "nw34")):
        return "nm"
    if any(t in k for t in ("pct", "ratio", "rate", "percent")):
        return "pct"
    if any(t in k for t in ("speed", "sog")):
        return "knot"
    return None


def _extract_numeric_values(text: str) -> set[float]:
    values = {float(m.group(0).replace(",", "")) for m in _ANY_NUMBER_RE.finditer(text)}
    values.update(n for m in _EN_WORD_RE.finditer(text) if (n := _parse_en_number(m.group(0))) is not None)
    values.update(n for m in _ZH_NUM_RE.finditer(text) if (n := _parse_zh_number(m.group(0))) is not None)
    return values


def _extract_quantities(text: str, *, include_structured: bool = False) -> list[tuple[float, str, str]]:
    """提取 (数值, 规范化单位, 原始文本) 列表；include_structured=True 时额外解析日期与 JSON 键值单位。"""
    out: list[tuple[float, str, str]] = []
    for m in _QUANTITY_RE.finditer(text):
        if not _is_section_ordinal(text, m.start(), m.group(2)):
            num = float(m.group(1).replace(",", ""))
            out.append((num, _canon_unit(m.group(2)), f"{_fmt_num(num)}{m.group(2)}"))
    for m in _ZH_QUANTITY_RE.finditer(text):
        if not _is_section_ordinal(text, m.start(), m.group(2)) and (num := _parse_zh_number(m.group(1))) is not None:
            out.append((num, _canon_unit(m.group(2)), f"{_fmt_num(num)}{m.group(2)}"))
    for m in _EN_QUANTITY_RE.finditer(text):
        if (num := _parse_en_number(m.group(1))) is not None:
            out.append((num, _canon_unit(m.group(2)), f"{_fmt_num(num)} {m.group(2)}"))
    if not include_structured:
        return out

    for m in _ISO_DATE_RE.finditer(text):
        out.extend([(float(int(m.group(1))), "year", m.group(1)), (float(int(m.group(2))), "month", m.group(2))])
        if m.group(3):
            out.append((float(int(m.group(3))), "day", m.group(3)))
    for regex, d_idx, m_idx in ((_EN_DATE_DMY_RE, 1, 2), (_EN_DATE_MDY_RE, 2, 1)):
        for m in regex.finditer(text):
            out.extend([(float(int(m.group(d_idx))), "day", m.group(d_idx)), (float(_EN_MONTHS[m.group(m_idx).lower()]), "month", m.group(m_idx))])
            if m.group(3):
                out.append((float(int(m.group(3))), "year", m.group(3)))
    for m in _PER_UNIT_RE.finditer(text):
        out.append((1.0, _canon_unit(m.group(1) or m.group(2)), m.group(0)))
    for m in _JSON_KV_RE.finditer(text):
        if unit := _json_key_unit(m.group(1)):
            num = abs(float(m.group(2))) if unit == "deg" else float(m.group(2))
            out.append((num, unit, f"{_fmt_num(num)} {unit}"))
    return out


def _matches_rounded(num: float, raw_num: str, pool: set[float]) -> bool:
    if num in pool:
        return True
    if "." not in raw_num:
        return False
    decimals = len(raw_num.split(".", 1)[1])
    return any(round(v, decimals) == num for v in pool)


def validate_claim_consistency(
    claim_text: str,
    support_quotes: list[str],
    *,
    source_meta_texts: list[str] | None = None,
    bare_number_context: list[str] | None = None,
) -> None:
    """确定性核验：结论中的带单位量值必须与支持原文一致，裸数字须出现在原文、同文档证据或提问标识中。"""
    quote_nums = set().union(*(_extract_numeric_values(q) for q in support_quotes)) if support_quotes else set()
    meta_nums = set().union(*(_extract_numeric_values(m) for m in (source_meta_texts or ()) if m)) if source_meta_texts else set()
    bare_nums = set().union(*(_extract_numeric_values(b) for b in (bare_number_context or ()) if b)) if bare_number_context else set()
    quote_qtys = {(n, u) for q in support_quotes for n, u, _ in _extract_quantities(q, include_structured=True)}
    meta_qtys = {(n, u) for m in (source_meta_texts or ()) if m for n, u, _ in _extract_quantities(m, include_structured=True)}
    all_qtys = quote_qtys | meta_qtys
    quote_units = {u for _, u in all_qtys}
    allowed = quote_nums | meta_nums | {n for n, _ in all_qtys}
    allowed_bare = allowed | bare_nums

    missing_q: list[str] = []
    seen_q: set[tuple[float, str]] = set()
    for num, unit, display in _extract_quantities(claim_text):
        pair = (num, unit)
        if pair in all_qtys or pair in seen_q:
            continue
        has_conflict = any(qn == num and qu != unit for qn, qu in quote_qtys)
        if unit == "year" and 1900 <= num <= 2100 and num in allowed_bare and not has_conflict:
            continue
        if not _matches_rounded(num, _fmt_num(num), allowed) or has_conflict or unit not in quote_units:
            seen_q.add(pair)
            missing_q.append(display)
    if missing_q:
        raise ValueError(f"结论中的关键数值或单位与支持原文不一致（未在引文中匹配：{'、'.join(missing_q[:5])}）")

    missing_p: list[str] = []
    seen_p: set[float] = set()
    for m in _ARABIC_NUMBER_RE.finditer(claim_text):
        raw_num = m.group(1).replace(",", "")
        num = float(raw_num)
        if not _matches_rounded(num, raw_num, allowed_bare) and num not in seen_p:
            seen_p.add(num)
            missing_p.append(_fmt_num(num))
    if missing_p:
        raise ValueError(f"结论中的数字未在支持原文或来源元数据中出现（{'、'.join(missing_p[:5])}）")


def _slice_span(span: str, max_len: int = QUOTE_CHOICE_LEN) -> list[str]:
    if len(span) <= max_len:
        return [span]
    chunks, pos, n = [], 0, len(span)
    while pos < n:
        if n - pos <= max_len:
            if tail := span[pos:].strip():
                chunks.append(tail)
            break
        end = pos + max_len
        space = span.rfind(" ", pos + max_len // 2, end + 1)
        if space > pos:
            end = space
        if piece := span[pos:end].strip():
            chunks.append(piece)
        pos = end + (1 if end < n and span[end] == " " else 0)
    return chunks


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


def normalized_quote(value: str) -> str:
    """移除空白符、<br>、Markdown 加粗并统一破折号，用于跨换行/表格的逐字引文精确子串比对。"""
    cleaned = re.sub(r"<br\s*/?>", "", value, flags=re.IGNORECASE).replace("**", "").replace("__", "")
    return re.sub(r"\s+", "", re.sub(r"[—–•·]", "-", cleaned))


def validate_answer(
    data: dict[str, Any],
    evidence: list[dict[str, Any]],
    *,
    question: str = "",
) -> tuple[dict[str, Any], list[str]]:
    """严格校验结构化回答的状态机一致性、逐字原文支持与数值单位一致性。"""
    sources = {item["id"]: item for item in evidence}
    status, claims, limitations = data.get("status"), data.get("claims"), data.get("limitations")
    if status not in ("answered", "partial", "insufficient") or not isinstance(claims, list) or not isinstance(limitations, str):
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
        data["status"] = status = "partial"

    used: list[str] = []
    for claim in claims:
        text = str(claim.get("text") or "")
        if not text.strip():
            raise ValueError("事实文本为空")
        if CITATION_TAG_RE.search(text):
            raise ValueError("事实文本不得自行插入引用编号")
        citations, support = claim.get("citations"), claim.get("support")
        if not citations or not all(s in sources for s in citations):
            raise ValueError("回答引用了本次检索不存在的证据")
        if not support:
            raise ValueError("回答缺少逐字支持片段")

        supported: list[str] = []
        quotes: list[str] = []
        valid_support: list[dict[str, Any]] = []
        for item in support:
            sid, quote = item.get("source"), item.get("quote")
            if sid not in sources or not isinstance(quote, str) or not quote.strip():
                continue
            norm = normalized_quote(quote)
            if not norm or norm not in normalized_quote(sources[sid]["text"]):
                raise ValueError(f"{sid}支持片段并非连续证据原文：{quote[:160]}")
            if sid not in supported:
                supported.append(sid)
            quotes.append(quote)
            valid_support.append({"source": sid, "quote": quote})
        if not supported:
            raise ValueError("支持片段来源无效")

        claim["support"], claim["citations"] = valid_support, list(supported)
        meta_texts: list[str] = []
        cited_files: set[str] = set()
        for sid in supported:
            src = sources[sid]
            if src.get("source_file"):
                cited_files.add(str(src["source_file"]))
            meta_texts.extend(str(src[k]) for k in ("canonical_title", "title", "source_file", "section", "subsection") if src.get(k))
            meta_texts.extend(str(p) for p in (*(src.get("section_path") or ()), *(src.get("pages") or ())) if p)
            meta_texts.append(str(src.get("text") or ""))
        bare_ctx = ([question] if question else []) + [
            str(ev.get("text") or "") for ev in evidence if cited_files and str(ev.get("source_file") or "") in cited_files
        ]
        validate_claim_consistency(text, quotes, source_meta_texts=meta_texts, bare_number_context=bare_ctx)
        used.extend(supported)
    return data, list(dict.fromkeys(used))


def render_answer(data: dict[str, Any]) -> str:
    """将通过校验的 claims 与 limitations 渲染为带 [S1] 标注的 Markdown。"""
    answer = "\n\n".join(
        claim["text"] + " " + "".join(f"[{sid}]" for sid in claim["citations"])
        for claim in data["claims"]
    )
    return f"{answer}\n\n证据不足说明：{data['limitations']}" if data["limitations"].strip() else answer


def quote_choices(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """将证据切分为带下标的原文候选片段，用于引用修复（JSON 实测数据按对象边界切分）。"""
    per_source = max(1, min(QUOTE_CHOICES_PER_SOURCE, QUOTE_CHOICES_TOTAL // max(1, len(evidence))))
    remaining = QUOTE_CHOICES_TOTAL
    choices: list[dict[str, Any]] = []
    for source in evidence:
        if remaining <= 0:
            break
        is_json = source.get("source_type") in ("ais_database", "weather_data")
        splitter = r"(?<=[}\]],)\s*|\n+" if is_json else _SENTENCE_SPLIT_RE
        spans = [s.strip() for s in re.split(splitter, source["text"]) if s and s.strip()]
        quotes = [p for span in spans for p in _slice_span(span, max_len=600 if is_json else QUOTE_CHOICE_LEN)][: min(per_source, remaining)]
        remaining -= len(quotes)
        choices.append({"source": source["id"], "quotes": quotes})
    return choices


def restore_selected_quotes(data: Any, choices: list[dict[str, Any]]) -> Any:
    """将修复结果中的 quote_index 还原为精确原文 quote。"""
    if not isinstance(data, dict):
        return data
    lookup = {item["source"]: item["quotes"] for item in choices}
    for claim in data.get("claims") or ():
        for support in claim.get("support") or ():
            raw_idx = support.get("quote_index")
            idx = int(raw_idx) if isinstance(raw_idx, str) and raw_idx.isdigit() else raw_idx
            quotes = lookup.get(support.get("source"), [])
            if type(idx) is int and 0 <= idx < len(quotes):
                support["quote"] = quotes[idx]
    return data
