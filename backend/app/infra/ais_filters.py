"""Build parameterized AIS filters for time ranges, vessel type and ports."""

import re
from typing import Any

MAX_SQL_ROWS = 200
_ISO_TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?)?$"
)


def check_limit(limit: int, maximum: int = MAX_SQL_ROWS) -> int:
    if not 1 <= limit <= maximum:
        raise ValueError(f"limit 必须在 1 到 {maximum} 之间")
    return int(limit)


def _validate_time(value: str | None, field: str) -> str | None:
    cleaned = str(value).strip() if value is not None else ""
    if not cleaned:
        return None
    if not _ISO_TS_RE.fullmatch(cleaned):
        raise ValueError(
            f"{field} 时间格式无效（应为 YYYY-MM-DD 或 YYYY-MM-DD HH:MM:SS）"
        )
    return cleaned


def build_where(
    base: list[str],
    params: dict[str, Any],
    *,
    start_time: str | None = None,
    end_time: str | None = None,
    ship_type: str | None = None,
    in_port: int | None = None,
    time_col: str = "updatetime",
) -> str:
    start = _validate_time(start_time, "start_time")
    end = _validate_time(end_time, "end_time")
    if start and end and start > end:
        raise ValueError("start_time 不能晚于 end_time")

    conds = list(base)
    if start:
        conds.append(f"{time_col} >= %(start_time)s::timestamp")
        params["start_time"] = start
    if end:
        conds.append(f"{time_col} <= %(end_time)s::timestamp")
        params["end_time"] = end
    if ship_type:
        conds.append("type = %(ship_type)s")
        params["ship_type"] = ship_type.strip()
    if in_port in (0, 1):
        conds.append("is_in_port = %(in_port)s")
        params["in_port"] = in_port
    return " AND ".join(conds)


def escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
