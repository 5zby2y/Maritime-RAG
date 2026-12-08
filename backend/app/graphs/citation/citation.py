"""Evidence preparation, verbatim citation validation, quote repair, and answer rendering."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation

QUOTE_CHOICE_LEN = 180
QUOTE_CHOICES_PER_SOURCE = 100
QUOTE_CHOICES_TOTAL = 300
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[。！？；;\n])\s*|(?<!\bReg)(?<!\bCh)(?<!\bNo)(?<!\bArt)(?<!\bSec)(?<!\bCirc)(?<!\bpara)(?<!\bFig)(?<=[.!?])\s+"
)

# Canonical unit synonym groups for deterministic maritime compliance checks.
_UNIT_GROUPS: dict[str, tuple[str, ...]] = {
    "m/s": ("米每秒", "米/秒", "m/s"),
    "km/h": ("公里每小时", "千米每小时", "公里/小时", "千米/小时", "km/h", "kph"),
    "kt": ("海里每小时", "海里/小时", "knots", "knot", "kts", "kt", "kn", "节"),
    "m2": ("平方米", "平米", "sq m", "sqm", "m2"),
    "m3": ("立方米", "cbm", "m3"),
    "l": ("公升", "升", "litres", "litre", "liters", "liter"),
    "nm": ("nautical miles", "nautical mile", "nmi", "nm", "海里", "浬"),
    "km": ("kilometres", "kilometre", "kilometers", "kilometer", "公里", "千米", "km"),
    "mm": ("millimetres", "millimetre", "millimeters", "millimeter", "毫米", "mm"),
    "cm": ("centimetres", "centimetre", "centimeters", "centimeter", "厘米", "公分", "cm"),
    "m": ("metres", "metre", "meters", "meter", "公尺", "米", "m"),
    "ft": ("英尺", "feet", "foot", "ft"),
    "in": ("英寸", "inches", "inch"),
    "cable": ("cables", "cable", "链"),
    "fathom": ("fathoms", "fathom", "浔"),
    "ton": (
        "gross tonnage",
        "deadweight tonnage",
        "deadweight",
        "metric tonnes",
        "metric tons",
        "metric ton",
        "tonnes",
        "tonne",
        "tons",
        "ton",
        "grt",
        "dwt",
        "nrt",
        "gt",
        "nt",
        "mt",
        "总吨位",
        "总吨",
        "载重吨",
        "净吨",
        "公吨",
        "吨位",
        "吨",
    ),
    "kg": ("kilograms", "kilogram", "千克", "公斤", "kg"),
    "g": ("grams", "gram", "克"),
    "h": ("hours", "hour", "hrs", "hr", "小时", "h"),
    "min": ("minutes", "minute", "mins", "min", "分钟"),
    "s": ("seconds", "second", "secs", "sec", "秒钟", "秒", "s"),
    "day": ("days", "day", "天", "日"),
    "week": ("weeks", "week", "星期", "周"),
    "month": ("months", "month", "个月"),
    "ppm": ("ppm",),
    "ppb": ("ppb",),
    "celsius": ("摄氏度", "°c"),
    "fahrenheit": ("华氏度", "°f"),
    "deg": ("degrees", "degree", "deg", "度", "°"),
    "%": ("per cent", "percent", "%"),
    "mw": ("megawatts", "megawatt", "兆瓦", "mw"),
    "kw": ("kilowatts", "kilowatt", "千瓦", "kw"),
    "w": ("watts", "watt", "瓦特"),
    "ghz": ("千兆赫", "ghz"),
    "mhz": ("兆赫", "mhz"),
    "khz": ("千赫", "khz"),
    "hz": ("赫兹", "hz"),
    "mpa": ("兆帕", "mpa"),
    "kpa": ("千帕", "kpa"),
    "bar": ("bar",),
    "pa": ("帕斯卡", "pa"),
    "db": ("分贝", "db"),
}

_UNIT_TO_CANONICAL: dict[str, str] = {
    alias.lower(): canonical
    for canonical, aliases in _UNIT_GROUPS.items()
    for alias in aliases
}
_SORTED_UNITS = sorted(_UNIT_TO_CANONICAL.keys(), key=len, reverse=True)


def _unit_pattern_fragment(unit: str) -> str:
    escaped = re.escape(unit).replace(r"\ ", r"\s+")
    if unit[-1].isascii() and unit[-1].isalnum():
        return f"{escaped}(?![A-Za-z0-9/])"
    return escaped


_UNIT_ALT = "|".join(_unit_pattern_fragment(u) for u in _SORTED_UNITS)

_CN_DIGITS: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_MULTIPLIERS: dict[str, int] = {
    "十": 10,
    "百": 100,
    "千": 1000,
    "万": 10000,
}

_EN_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_EN_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_EN_NUM_WORD_RE = (
    r"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine))?"
    r"|(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen))"
)

_ARABIC_NUM_RE = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_CN_NUM_RE = r"[零〇一二两三四五六七八九十百千万点]+"

_QUANTITY_RE = re.compile(
    rf"(?P<prefix_pct>百分之)\s*(?P<pct_num>{_ARABIC_NUM_RE}|{_CN_NUM_RE})"
    rf"|(?<![A-Za-z0-9._/])(?P<num>{_ARABIC_NUM_RE}|{_CN_NUM_RE}|\b{_EN_NUM_WORD_RE}\b)"
    rf"(?P<cn_mag>[百千万](?!(?:瓦|米|克|帕|赫|兆赫|万分)))?"
    rf"\s*(?P<unit>{_UNIT_ALT})",
    re.IGNORECASE,
)

_RANGE_PREFIX_RE = re.compile(
    rf"(?<![A-Za-z0-9._/])(?P<prev_num>{_ARABIC_NUM_RE}|{_CN_NUM_RE}|\b{_EN_NUM_WORD_RE}\b)"
    rf"\s*(?:-|~|～|—|–|至|到|to|or|and|或|、)\s*$",
    re.IGNORECASE,
)

_BARE_NUM_RE = re.compile(
    rf"(?<![A-Za-z0-9._/])(?P<num>{_ARABIC_NUM_RE})(?![A-Za-z0-9._/])"
)
_REF_PREFIX_RE = re.compile(
    r"(?:第|\b(?:rule|reg|regulation|article|art|chapter|ch|section|sec|annex|part|para|paragraph|no\.?|fig\.?|table)\.?)\s*$",
    re.IGNORECASE,
)
_REF_SUFFIX_RE = re.compile(r"^\s*(?:条|款|项|章|节|编|附则|年|月|日)")
_STANDALONE_UNIT_RE = re.compile(
    rf"(?:[（(]\s*(?P<u1>{_UNIT_ALT})\s*[）)]|(?<![A-Za-z0-9])(?P<u2>{_UNIT_ALT})(?![A-Za-z0-9]))",
    re.IGNORECASE,
)

# Normative polarity patterns (prohibition vs permission/affirmative vs exception).
_STRONG_PROHIBITION_RE = re.compile(
    r"(?:不得|禁止|严禁|不应(?:该)?|不准|不可(?:以)?|不允许|免除|无需|不必|不需(?:要)?)"
    r"|\b(?:shall\s+not|must\s+not|may\s+not|prohibited|forbidden|not\s+permitted|not\s+allowed|not\s+required|exempt(?:ed)?\s+from|ban(?:ned)?)\b"
    r"|\bno\s+(?:[a-z]+\s+){1,4}(?:shall|may|must)\b",
    re.IGNORECASE,
)
_ANY_NEGATION_RE = re.compile(
    r"(?:不得|禁止|严禁|不应|不准|不可|不许|不允许|免除|无需|不必|不需|不能|不|未|无|非|勿|免|莫|禁|否|杜绝|停止|取消)"
    r"|\b(?:not|no|never|none|neither|nor|prohibit\w*|forbid\w*|ban(?:ned)?|exempt\w*|without|cannot|can't|shan't|mustn't|won't|don't|doesn't|isn't|aren't)\b",
    re.IGNORECASE,
)
_NEGATED_MODAL_MASK_RE = re.compile(
    r"(?:[不未非无勿免]\s*(?:允许|可以|准许|应当|应该|应|必须|须|有权)"
    r"|(?:应当|必须|须)\s*(?:禁止|严禁|不得|免除)"
    r"|\b(?:shall|must|may)\s+not\b"
    r"|\b(?:not|no)\s+(?:permitted|allowed|authorized|authorised)\b"
    r"|\bno\s+(?:[a-z]+\s+){1,4}(?:shall|may|must)\b)",
    re.IGNORECASE,
)
_STRONG_AFFIRMATIVE_RE = re.compile(
    r"(?:允许|可以|准许|有权|应当|必须|须)"
    r"|\b(?:permitted|allowed|authorized|authorised|shall|must|may)\b",
    re.IGNORECASE,
)
_STRONG_PERMISSION_RE = re.compile(
    r"(?:允许|可以|准许|有权)"
    r"|\b(?:permitted|allowed|authorized|authorised|may)\b",
    re.IGNORECASE,
)
_EXCEPTION_RE = re.compile(
    r"(?:除非|但是|但|除了|除.{0,16}外|例外|除外|如果|倘若|若|如符合|在.{0,12}情况下|条件下|前提下|惟|经.{0,8}(?:批准|同意|许可))"
    r"|\b(?:except|unless|provided|however|subject\s+to|save\s+as|other\s+than|notwithstanding|only\s+if|when\s+authori[sz]ed|with\s+the\s+approval)\b",
    re.IGNORECASE,
)


def _normalize_decimal(value: Decimal) -> Decimal:
    # Normalize trailing zeros so Decimal('14.0') and Decimal('14') compare/format identically.
    normalized = value.normalize()
    if normalized == 0:
        return Decimal(0)
    return normalized


def _parse_chinese_number(token: str) -> Decimal | None:
    if not token or token == "点":
        return None
    if "点" in token:
        parts = token.split("点")
        if len(parts) != 2 or not parts[1]:
            return None
        int_part = _parse_chinese_number(parts[0]) if parts[0] else Decimal(0)
        if int_part is None:
            return None
        frac_digits = []
        for ch in parts[1]:
            if ch not in _CN_DIGITS:
                return None
            frac_digits.append(str(_CN_DIGITS[ch]))
        try:
            return _normalize_decimal(Decimal(f"{int_part}.{''.join(frac_digits)}"))
        except InvalidOperation:
            return None

    total = 0
    section = 0
    num = 0
    seen_any = False
    for ch in token:
        if ch in _CN_DIGITS:
            num = _CN_DIGITS[ch]
            seen_any = True
        elif ch in _CN_MULTIPLIERS:
            mult = _CN_MULTIPLIERS[ch]
            seen_any = True
            if mult == 10000:
                section = (section + num) or 1
                total += section * mult
                section = 0
                num = 0
            else:
                if num == 0 and ch == "十" and section == 0:
                    num = 1
                section += num * mult
                num = 0
        else:
            return None
    if not seen_any:
        return None
    return _normalize_decimal(Decimal(total + section + num))


def _parse_english_number(token: str) -> Decimal | None:
    cleaned = re.sub(r"[\s-]+", " ", token.strip().lower())
    if cleaned in _EN_UNITS:
        return Decimal(_EN_UNITS[cleaned])
    if cleaned in _EN_TENS:
        return Decimal(_EN_TENS[cleaned])
    parts = cleaned.split(" ")
    if len(parts) == 2 and parts[0] in _EN_TENS and parts[1] in _EN_UNITS:
        return Decimal(_EN_TENS[parts[0]] + _EN_UNITS[parts[1]])
    return None


def _parse_number_token(token: str, cn_mag: str | None = None) -> Decimal | None:
    raw = token.strip()
    if not raw:
        return None
    if raw[0].isdigit():
        try:
            val = Decimal(raw.replace(",", ""))
        except InvalidOperation:
            return None
        if cn_mag and cn_mag in _CN_MULTIPLIERS:
            val *= Decimal(_CN_MULTIPLIERS[cn_mag])
        return _normalize_decimal(val)
    if raw[0].isascii():
        return _parse_english_number(raw)
    val = _parse_chinese_number(raw)
    if val is not None and cn_mag and cn_mag in _CN_MULTIPLIERS:
        val = _normalize_decimal(val * Decimal(_CN_MULTIPLIERS[cn_mag]))
    return val


def _extract_quantities(text: str) -> list[tuple[Decimal, str, str]]:
    """Extract (normalized_value, canonical_unit, raw_display) tuples from text."""
    normalized_text = unicodedata.normalize("NFKC", text)
    results: list[tuple[Decimal, str, str]] = []
    for match in _QUANTITY_RE.finditer(normalized_text):
        start = match.start()
        prefix_ctx = normalized_text[max(0, start - 8) : start]

        if match.group("prefix_pct"):
            val = _parse_number_token(match.group("pct_num"))
            if val is not None:
                results.append((val, "%", match.group(0).strip()))
            continue

        num_tok = match.group("num")
        cn_mag = match.group("cn_mag")
        unit_tok = match.group("unit")
        unit_key = _UNIT_TO_CANONICAL.get(re.sub(r"\s+", " ", unit_tok.strip().lower()))
        if not unit_key:
            continue

        # Skip ordinal references such as "第3节" / "第三节" / "第2日".
        if unit_tok in ("节", "日", "周", "度") and re.search(r"第\s*$", prefix_ctx):
            continue
        # Skip calendar dates like "5月1日".
        if unit_tok == "日" and re.search(r"月\s*$", prefix_ctx):
            continue
        # Skip English decades like "1970s", "1980s", "2020s".
        if (
            unit_tok.lower() == "s"
            and num_tok.isdigit()
            and len(num_tok) == 4
            and num_tok.endswith("0")
            and match.group(0).lower().endswith("0s")
        ):
            continue
        # Skip common Chinese non-measurement idioms ("一度" = once, "四周" = surroundings, "一周" = one circle).
        if num_tok == "一" and unit_tok == "度":
            continue
        if num_tok in ("一", "四") and unit_tok == "周":
            continue

        val = _parse_number_token(num_tok, cn_mag)
        if val is None:
            continue

        # Also extract preceding range/conjunction value sharing this unit (e.g. "12至20米", "12-20 m").
        range_prefix = normalized_text[max(0, start - 24) : start]
        range_match = _RANGE_PREFIX_RE.search(range_prefix)
        if range_match:
            prev_val = _parse_number_token(range_match.group("prev_num"))
            if prev_val is not None:
                results.append(
                    (prev_val, unit_key, f"{range_match.group('prev_num')}{unit_tok}")
                )

        results.append((val, unit_key, match.group(0).strip()))
    return results


def _extract_bare_numbers(texts: list[str]) -> set[Decimal]:
    """Extract non-reference, unitless Arabic numbers from quotes (for table-cell fallback)."""
    values: set[Decimal] = set()
    for text in texts:
        normalized_text = unicodedata.normalize("NFKC", text)
        masked_text = _QUANTITY_RE.sub(" ", normalized_text)
        for match in _BARE_NUM_RE.finditer(masked_text):
            prefix = masked_text[max(0, match.start() - 16) : match.start()]
            suffix = masked_text[match.end() : match.end() + 8]
            if _REF_PREFIX_RE.search(prefix) or _REF_SUFFIX_RE.search(suffix):
                continue
            val = _parse_number_token(match.group("num"))
            if val is not None:
                values.add(val)
    return values


def _extract_mentioned_units(texts: list[str]) -> set[str]:
    """Extract standalone canonical units named in quotes (e.g. table headers like '(m)')."""
    units: set[str] = set()
    for text in texts:
        normalized_text = unicodedata.normalize("NFKC", text)
        masked_text = _QUANTITY_RE.sub(" ", normalized_text)
        for match in _STANDALONE_UNIT_RE.finditer(masked_text):
            raw = (match.group("u1") or match.group("u2") or "").strip().lower()
            canonical = _UNIT_TO_CANONICAL.get(re.sub(r"\s+", " ", raw))
            if canonical:
                units.add(canonical)
    return units


def _check_numeric_consistency(
    claims: list[dict], sources: dict[str, dict] | None = None
) -> list[str]:
    """Verify every measured quantity in a claim matches its supporting quotes."""
    del sources  # Kept for signature extensibility; support quotes are the binding source.
    errors: list[str] = []
    for idx, claim in enumerate(claims):
        claim_text = str(claim.get("text") or "")
        claim_quantities = _extract_quantities(claim_text)
        if not claim_quantities:
            continue

        support_quotes = [
            str(item.get("quote") or "")
            for item in (claim.get("support") or [])
            if isinstance(item, dict) and item.get("quote")
        ]
        quote_quantities = [
            qty for quote in support_quotes for qty in _extract_quantities(quote)
        ]
        quote_by_val: dict[Decimal, set[str]] = {}
        for q_val, q_unit, _ in quote_quantities:
            quote_by_val.setdefault(q_val, set()).add(q_unit)

        bare_nums = _extract_bare_numbers(support_quotes)
        mentioned_units = _extract_mentioned_units(support_quotes)

        seen_errors: set[tuple[Decimal, str]] = set()
        for val, unit_key, raw_display in claim_quantities:
            if (val, unit_key) in seen_errors:
                continue
            if val in quote_by_val:
                if unit_key in quote_by_val[val]:
                    continue
                if val in bare_nums and unit_key in mentioned_units:
                    continue
                quote_units = "/".join(sorted(quote_by_val[val]))
                errors.append(
                    f"claims[{idx}] 数值/单位与引文不一致：结论包含 {raw_display}，"
                    f"引文中对应数值单位为 {quote_units}，单位类别矛盾"
                )
                seen_errors.add((val, unit_key))
            else:
                if val in bare_nums and unit_key in mentioned_units:
                    continue
                errors.append(
                    f"claims[{idx}] 数值/单位与引文不一致：结论包含 {raw_display}，"
                    f"引文中未找到对应数值"
                )
                seen_errors.add((val, unit_key))
    return errors


def _has_strong_prohibition(text: str) -> bool:
    return bool(_STRONG_PROHIBITION_RE.search(text))


def _has_any_negation(text: str) -> bool:
    return bool(_ANY_NEGATION_RE.search(text))


def _has_exception(text: str) -> bool:
    return bool(_EXCEPTION_RE.search(text))


def _has_strong_affirmative(text: str) -> bool:
    masked = _NEGATED_MODAL_MASK_RE.sub(" ", text)
    return bool(_STRONG_AFFIRMATIVE_RE.search(masked))


def _has_strong_permission(text: str) -> bool:
    masked = _NEGATED_MODAL_MASK_RE.sub(" ", text)
    return bool(_STRONG_PERMISSION_RE.search(masked))


def _check_polarity_consistency(claims: list[dict]) -> list[str]:
    """Detect high-risk normative prohibition/permission polarity reversals."""
    errors: list[str] = []
    for idx, claim in enumerate(claims):
        claim_text = str(claim.get("text") or "")
        support_quotes = [
            str(item.get("quote") or "")
            for item in (claim.get("support") or [])
            if isinstance(item, dict) and item.get("quote")
        ]
        if not support_quotes:
            continue

        # Case 1: All quotes express unconditional strong prohibition, while claim
        # contains no negation at all and asserts affirmative/permission.
        if (
            all(
                _has_strong_prohibition(q)
                and not _has_exception(q)
                and not _has_strong_affirmative(q)
                for q in support_quotes
            )
            and not _has_any_negation(claim_text)
            and _has_strong_affirmative(claim_text)
        ):
            errors.append(
                f"claims[{idx}] 规范极性与引文矛盾：引文为禁止/否定要求，结论表述为允许/肯定"
            )
            continue

        # Case 2: Claim asserts unconditional strong prohibition, while all quotes
        # express unconditional permission with no negation or exception.
        if (
            _has_strong_prohibition(claim_text)
            and not _has_exception(claim_text)
            and all(
                _has_strong_permission(q)
                and not _has_any_negation(q)
                and not _has_exception(q)
                for q in support_quotes
            )
        ):
            errors.append(
                f"claims[{idx}] 规范极性与引文矛盾：引文为无条件允许，结论表述为禁止/否定"
            )
    return errors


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


def validate_answer(
    data: dict,
    evidence: list[dict],
    *,
    check_consistency: bool = True,
) -> tuple[dict, list[str]]:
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
        text = claim.get("text") if isinstance(claim, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError("事实文本为空")
        if re.search(r"\[S[^\]]*\]", text):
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

    if check_consistency and claims:
        consistency_errors = [
            *_check_numeric_consistency(claims, sources),
            *_check_polarity_consistency(claims),
        ]
        if consistency_errors:
            raise ValueError("; ".join(consistency_errors))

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
        or re.search(r"\[S[^\]]*\]", answer)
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
