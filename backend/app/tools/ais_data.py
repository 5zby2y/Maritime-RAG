"""AIS datasets, filters and result formatting."""

import csv
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

_BASE_TRACK_COLS = (
    "mmsi, updatetime, "
    "round(lon::numeric, 5) AS lon, round(lat::numeric, 5) AS lat, "
    "round(speed::numeric, 2) AS speed, round(course::numeric, 1) AS course"
)
_BASE_SUMMARY_COLS = (
    "max(type) AS vessel_type, max(length) AS length, max(width) AS width, max(dwt) AS dwt, "
    "count(*) AS total_points, min(updatetime) AS first_seen, max(updatetime) AS last_seen, "
    "round(avg(speed)::numeric, 2) AS avg_speed"
)


@dataclass(frozen=True)
class TableMeta:
    qualified: str
    dataset: str | None
    time_col: str
    description: str
    columns: tuple[str, ...]
    track_extra_cols: str = ""
    summary_extra_col: str = ""

    @property
    def track_select(self) -> str:
        return (
            f"{_BASE_TRACK_COLS}, {self.track_extra_cols}"
            if self.track_extra_cols
            else _BASE_TRACK_COLS
        )

    @property
    def summary_select(self) -> str:
        return (
            f"{_BASE_SUMMARY_COLS}, {self.summary_extra_col}"
            if self.summary_extra_col
            else _BASE_SUMMARY_COLS
        )


TABLES: tuple[TableMeta, ...] = (
    TableMeta(
        qualified="ais_data.ships_global_port",
        dataset="ship_ais",
        time_col="updatetime",
        description="常规期 AIS 船舶点位、主尺度及港口归属",
        columns=(
            "mmsi",
            "updatetime",
            "lon",
            "lat",
            "speed",
            "course",
            "heading",
            "draught",
            "rot",
            "dwt",
            "type",
            "width",
            "length",
            "current_port",
            "target_port",
            "is_in_port",
        ),
        track_extra_cols="heading, draught, type, length, width, dwt, current_port, target_port, is_in_port",
        summary_extra_col="round(max(speed)::numeric, 2) AS max_speed",
    ),
    TableMeta(
        qualified="ais_data.typhoon_wind_radii",
        dataset=None,
        time_col="obs_time",
        description="台风中心经纬度及 34/50/64 节四象限风圈半径",
        columns=(
            "id",
            "obs_time",
            "lat",
            "lon",
            "r34_ne",
            "r34_se",
            "r34_sw",
            "r34_nw",
            "r50_ne",
            "r50_se",
            "r50_sw",
            "r50_nw",
            "r64_ne",
            "r64_se",
            "r64_sw",
            "r64_nw",
        ),
    ),
    TableMeta(
        qualified="typhoon.ais_full_trajectory_500nm",
        dataset="typhoon",
        time_col="updatetime",
        description="进入台风 500 海里范围的船舶完整轨迹、港口归属及距台风距离",
        columns=(
            "mmsi",
            "updatetime",
            "lon",
            "lat",
            "speed",
            "course",
            "heading",
            "draught",
            "rot",
            "dwt",
            "type",
            "width",
            "length",
            "current_port",
            "target_port",
            "is_in_port",
            "distance_to_typhoon_nm",
        ),
        track_extra_cols="type, current_port, target_port, is_in_port, distance_to_typhoon_nm",
        summary_extra_col="round(min(distance_to_typhoon_nm)::numeric, 2) AS min_typhoon_dist_nm",
    ),
)

_BY_DATASET: dict[str, TableMeta] = {t.dataset: t for t in TABLES if t.dataset}
DATASET_TABLES: dict[str, str] = {k: v.qualified for k, v in _BY_DATASET.items()}
TYPHOON_WIND: TableMeta = next(
    t for t in TABLES if t.qualified == "ais_data.typhoon_wind_radii"
)
TYPHOON_AIS: TableMeta = _BY_DATASET["typhoon"]


def get_dataset(dataset: str) -> TableMeta:
    meta = _BY_DATASET.get(dataset)
    if meta is None:
        raise ValueError("dataset 必须是 ship_ais 或 typhoon")
    return meta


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


def serialize(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {k: serialize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [serialize(v) for v in value]
    return value


def uniform_sample_indices(total: int, limit: int) -> list[int]:
    """0-based uniform indices across [0, total - 1], always keeping start & end."""
    if total <= 0:
        return []
    if total <= limit:
        return list(range(total))
    if limit == 1:
        return [total - 1]
    return [round(i * (total - 1) / (limit - 1)) for i in range(limit)]


def resolve_export_path(filename: str, workspace: Path) -> Path:
    name = Path(filename.strip()).name
    if not name or name in (".", "..") or not name.lower().endswith(".csv"):
        raise ValueError(
            "export_csv 必须是以 .csv 结尾的文件名（如 track_212654000.csv）"
        )
    workspace.mkdir(parents=True, exist_ok=True)
    root = workspace.resolve()
    target = workspace / name
    if target.is_symlink():
        raise ValueError("export_csv 不允许写入符号链接文件")
    path = target.resolve()
    if not path.is_relative_to(root):
        raise ValueError("export_csv 路径超出 workspace 工作区")
    return path


def write_csv(path: Path, rows: list[dict]) -> dict[str, Any]:
    columns = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        if columns:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    return {
        "exported_csv": str(path),
        "exported_rows": len(rows),
        "exported_columns": columns,
    }
