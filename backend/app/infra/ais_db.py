"""Read-only, index-aware PostgreSQL queries for the `ship_ais` maritime & typhoon database."""

from __future__ import annotations

import csv
import re
from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from psycopg.rows import dict_row

from ..core.config import PROJECT_ROOT
from .db import DatabaseConfig

AIS_DATABASE = "ship_ais"
STATEMENT_TIMEOUT_MS = 15000
MAX_SQL_ROWS = 200
MAX_EXPORT_ROWS = 50000
MAX_TRACK_POINTS = 150
WORKSPACE_DIR = PROJECT_ROOT / "workspace"

DATASET_TABLES = {
    "ship_ais": "ais_data.ships_global_port",
    "typhoon": "typhoon.ais_full_trajectory_500nm",
}

_TRACK_COLUMNS = {
    "ship_ais": (
        """mmsi, updatetime, round(lon::numeric, 5) AS lon, round(lat::numeric, 5) AS lat,
           round(speed::numeric, 2) AS speed, round(course::numeric, 1) AS course,
           heading, draught, type, length, width, dwt, current_port, target_port, is_in_port""",
        (
            "max(type) AS vessel_type, max(length) AS length, max(width) AS width, max(dwt) AS dwt, "
            "count(*) AS total_points, min(updatetime) AS first_seen, max(updatetime) AS last_seen, "
            "round(avg(speed)::numeric, 2) AS avg_speed, round(max(speed)::numeric, 2) AS max_speed"
        ),
    ),
    "typhoon": (
        """mmsi, updatetime, round(lon::numeric, 5) AS lon, round(lat::numeric, 5) AS lat,
           round(speed::numeric, 2) AS speed, round(course::numeric, 1) AS course,
           type, current_port, target_port, is_in_port, distance_to_typhoon_nm""",
        (
            "max(type) AS vessel_type, max(length) AS length, max(width) AS width, max(dwt) AS dwt, "
            "count(*) AS total_points, min(updatetime) AS first_seen, max(updatetime) AS last_seen, "
            "round(avg(speed)::numeric, 2) AS avg_speed, round(min(distance_to_typhoon_nm)::numeric, 2) AS min_typhoon_dist_nm"
        ),
    ),
}

_TABLE_CATALOG = [
    {
        "table": "ais_data.ships_global_port",
        "description": "6/30~7/17 常规AIS全量点位、船舶主尺度及港口归属（183万条）",
        "columns": [
            "mmsi", "updatetime", "lon", "lat", "speed", "course", "heading",
            "draught", "rot", "dwt", "type", "width", "length",
            "current_port", "target_port", "is_in_port",
        ],
    },
    {
        "table": "ais_data.typhoon_wind_radii",
        "description": "7/21~7/28 台风中心经纬度及34/50/64节四象限风圈半径（29条）",
        "columns": [
            "id", "obs_time", "lat", "lon",
            "r34_ne", "r34_se", "r34_sw", "r34_nw",
            "r50_ne", "r50_se", "r50_sw", "r50_nw",
            "r64_ne", "r64_se", "r64_sw", "r64_nw",
        ],
    },
    {
        "table": "typhoon.ais_full_trajectory_500nm",
        "description": "7/21~7/31 曾进入台风500海里船舶完整轨迹、港口归属及距台风距离（80万条）",
        "columns": [
            "mmsi", "updatetime", "lon", "lat", "speed", "course", "heading",
            "draught", "rot", "dwt", "type", "width", "length",
            "current_port", "target_port", "is_in_port", "distance_to_typhoon_nm",
        ],
    },
]

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|"
    r"COPY|CALL|DO|EXECUTE|MERGE|VACUUM|ANALYZE|LOCK|SET\s+ROLE|RESET\s+ROLE|"
    r"pg_read_file|pg_ls_dir|pg_stat_file|pg_sleep|lo_get|lo_export|dblink|"
    r"pg_shadow|pg_authid)\b",
    re.IGNORECASE,
)


def _serialize(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {k: _serialize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serialize(v) for v in value]
    return value


def _dataset_table(dataset: str) -> str:
    if dataset not in DATASET_TABLES:
        raise ValueError("dataset 必须是 ship_ais 或 typhoon")
    return DATASET_TABLES[dataset]


def _check_limit(limit: int, maximum: int = 200) -> int:
    if not 1 <= limit <= maximum:
        raise ValueError(f"limit 必须在 1 到 {maximum} 之间")
    return int(limit)


def _build_where(
    base_conditions: list[str],
    params: dict[str, Any],
    *,
    start_time: str | None = None,
    end_time: str | None = None,
    ship_type: str | None = None,
    in_port: int | None = None,
    time_col: str = "updatetime",
) -> str:
    conditions = list(base_conditions)
    if start_time:
        conditions.append(f"{time_col} >= %(start_time)s::timestamp")
        params["start_time"] = start_time
    if end_time:
        conditions.append(f"{time_col} <= %(end_time)s::timestamp")
        params["end_time"] = end_time
    if ship_type:
        conditions.append("type = %(ship_type)s")
        params["ship_type"] = ship_type
    if in_port in (0, 1):
        conditions.append("is_in_port = %(in_port)s")
        params["in_port"] = in_port
    return " AND ".join(conditions)


def _export_csv_file(filename: str, rows: list[dict]) -> dict[str, Any]:
    name = Path(filename.strip()).name
    if not name or name in (".", "..") or not name.lower().endswith(".csv"):
        raise ValueError("export_csv 必须是以 .csv 结尾的文件名（如 track_212654000.csv）")
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    workspace_root = WORKSPACE_DIR.resolve()
    target = WORKSPACE_DIR / name
    if target.is_symlink():
        raise ValueError("export_csv 不允许写入符号链接文件")
    path = target.resolve()
    if not path.is_relative_to(workspace_root):
        raise ValueError("export_csv 路径超出 workspace 工作区")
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


class AISDatabase:
    """Read-only client for the 3 core tables in `ship_ais`."""

    def __init__(self, base_config: DatabaseConfig | None = None):
        self.base_config = base_config or DatabaseConfig.load()

    def _run_query(
        self, sql: str, params: dict | tuple | None = None
    ) -> list[dict]:
        with (
            replace(self.base_config, dbname=AIS_DATABASE).connect() as conn,
            conn.cursor(row_factory=dict_row) as cur,
        ):
            cur.execute("SET TRANSACTION READ ONLY")
            cur.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT_MS}ms'")
            cur.execute(sql, params)
            return [{k: _serialize(v) for k, v in row.items()} for row in cur.fetchall()]

    def list_datasets(self) -> dict:
        """Describe the 3 tables, time coverage, ship types, and ports in `ship_ais`."""
        ships_range = self._run_query(
            "SELECT min(updatetime) AS min_time, max(updatetime) AS max_time FROM ais_data.ships_global_port"
        )[0]
        typhoon_range = self._run_query(
            "SELECT min(obs_time) AS min_time, max(obs_time) AS max_time, count(*) AS obs_count "
            "FROM ais_data.typhoon_wind_radii"
        )[0]
        typhoon_ais_range = self._run_query(
            "SELECT min(updatetime) AS min_time, max(updatetime) AS max_time FROM typhoon.ais_full_trajectory_500nm"
        )[0]
        ports = self._run_query(
            "SELECT DISTINCT current_port FROM typhoon.ais_full_trajectory_500nm "
            "WHERE current_port IS NOT NULL ORDER BY current_port LIMIT 40"
        )
        return {
            "database": AIS_DATABASE,
            "tables": _TABLE_CATALOG,
            "ships_time_range": ships_range,
            "typhoon_wind_time_range": typhoon_range,
            "typhoon_ais_time_range": typhoon_ais_range,
            "ship_types": ["集装箱船", "散货船", "杂货船", "石油化学品船", "气槽船"],
            "ports": [r["current_port"] for r in ports],
        }

    def get_vessel_track(
        self,
        mmsi: int,
        *,
        dataset: str = "ship_ais",
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 60,
        export_csv: str | None = None,
    ) -> dict:
        """Query vessel metadata, summary stats, and uniformly sampled trajectory points."""
        limit = _check_limit(limit, MAX_TRACK_POINTS)
        table = _dataset_table(dataset)
        select_cols, summary_cols = _TRACK_COLUMNS[dataset]

        params: dict[str, Any] = {"mmsi": int(mmsi), "limit": limit}
        where = _build_where(
            ["mmsi = %(mmsi)s"], params, start_time=start_time, end_time=end_time
        )
        summary_rows = self._run_query(
            f"SELECT {summary_cols} FROM {table} WHERE {where}", params
        )
        total = sum(int(r.get("total_points") or 0) for r in summary_rows)
        if total == 0:
            return {
                "dataset": dataset,
                "mmsi": mmsi,
                "total_points": 0,
                "summary": [],
                "points": [],
            }

        if total <= limit:
            points = self._run_query(
                f"SELECT {select_cols} FROM {table} WHERE {where} ORDER BY updatetime, lon, lat",
                params,
            )
        else:
            # Uniformly select exactly `limit` row indices spanning [1, total], always keeping start and end.
            sample_rns = (
                [total]
                if limit == 1
                else [round(i * (total - 1) / (limit - 1)) + 1 for i in range(limit)]
            )
            points = self._run_query(
                f"""WITH ordered AS (
                    SELECT {select_cols}, row_number() OVER (ORDER BY updatetime, lon, lat) AS rn
                    FROM {table} WHERE {where}
                )
                SELECT * FROM ordered
                WHERE rn = ANY(%(sample_rns)s)
                ORDER BY rn""",
                {**params, "sample_rns": sample_rns},
            )
        for p in points:
            p.pop("rn", None)
        result: dict[str, Any] = {
            "dataset": dataset,
            "mmsi": mmsi,
            "total_points": total,
            "sampled_points": len(points),
            "summary": summary_rows,
            "points": points,
        }
        if export_csv:
            full_rows = self._run_query(
                f"SELECT {select_cols} FROM {table} WHERE {where} ORDER BY updatetime LIMIT {MAX_EXPORT_ROWS}",
                params,
            )
            result.update(_export_csv_file(export_csv, full_rows))
        return result

    def query_area_vessels(
        self,
        min_lon: float,
        max_lon: float,
        min_lat: float,
        max_lat: float,
        *,
        dataset: str = "ship_ais",
        start_time: str | None = None,
        end_time: str | None = None,
        ship_type: str | None = None,
        limit: int = 50,
    ) -> dict:
        """Query vessels inside a bounding box."""
        if not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90):
            raise ValueError("经纬度边界框不合法（需满足 min < max 且在有效经纬度范围内）")
        limit = _check_limit(limit)
        table = _dataset_table(dataset)
        params: dict[str, Any] = {
            "min_lon": min_lon,
            "max_lon": max_lon,
            "min_lat": min_lat,
            "max_lat": max_lat,
            "limit": limit,
        }
        where = _build_where(
            [
                "lon BETWEEN %(min_lon)s AND %(max_lon)s",
                "lat BETWEEN %(min_lat)s AND %(max_lat)s",
            ],
            params,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
        )
        vessels = self._run_query(
            f"""SELECT mmsi, max(type) AS ship_type, count(*) AS point_count,
                   min(updatetime) AS first_seen, max(updatetime) AS last_seen,
                   round(avg(speed)::numeric, 2) AS avg_speed,
                   round(avg(lon)::numeric, 4) AS avg_lon,
                   round(avg(lat)::numeric, 4) AS avg_lat,
                   max(length) AS length, max(dwt) AS dwt
            FROM {table} WHERE {where}
            GROUP BY mmsi ORDER BY point_count DESC, mmsi LIMIT %(limit)s""",
            params,
        )
        return {
            "dataset": dataset,
            "bbox": [min_lon, min_lat, max_lon, max_lat],
            "returned_vessels": len(vessels),
            "vessels": vessels,
        }

    def query_port_activity(
        self,
        port_name: str,
        *,
        dataset: str = "typhoon",
        start_time: str | None = None,
        end_time: str | None = None,
        ship_type: str | None = None,
        limit: int = 50,
    ) -> dict:
        """Query port traffic and vessel counts by ship type."""
        port = (port_name or "").strip()
        if not port:
            raise ValueError("port_name 不能为空")
        limit = _check_limit(limit)
        table = _dataset_table(dataset)
        params: dict[str, Any] = {
            "port_exact": port,
            "port_like": f"%{port}%",
            "limit": limit,
        }
        where = _build_where(
            [
                (
                    "(current_port = %(port_exact)s OR current_port ILIKE %(port_like)s "
                    "OR target_port ILIKE %(port_like)s)"
                )
            ],
            params,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
        )
        by_class = self._run_query(
            f"""SELECT current_port, type AS ship_type,
                   count(DISTINCT mmsi) AS vessel_count, count(*) AS point_count
            FROM {table} WHERE {where}
            GROUP BY current_port, type ORDER BY vessel_count DESC LIMIT 50""",
            params,
        )
        vessels = self._run_query(
            f"""SELECT mmsi, max(type) AS ship_type, max(current_port) AS current_port,
                   max(target_port) AS target_port,
                   min(updatetime) AS first_seen, max(updatetime) AS last_seen,
                   round(avg(speed)::numeric, 2) AS avg_speed, count(*) AS point_count
            FROM {table} WHERE {where}
            GROUP BY mmsi ORDER BY point_count DESC LIMIT %(limit)s""",
            params,
        )
        return {
            "dataset": dataset,
            "port_query": port_name,
            "summary_by_class": by_class,
            "vessels": vessels,
        }

    def query_typhoon_impact(
        self,
        *,
        max_distance_nm: float = 200.0,
        start_time: str | None = None,
        end_time: str | None = None,
        ship_type: str | None = None,
        in_port: int | None = None,
        limit: int = 50,
    ) -> dict:
        """Query typhoon center/wind-radii track and affected vessels within N nautical miles."""
        if not 1 <= max_distance_nm <= 500:
            raise ValueError("max_distance_nm 必须在 1 到 500 海里之间")
        limit = _check_limit(limit)

        track_params: dict[str, Any] = {}
        track_cond = _build_where(
            [], track_params, start_time=start_time, end_time=end_time, time_col="obs_time"
        )
        track_where = f"WHERE {track_cond}" if track_cond else ""
        typhoon_track = self._run_query(
            f"""SELECT id, obs_time, lat, lon,
                   r34_ne, r34_se, r34_sw, r34_nw,
                   r50_ne, r50_se, r50_sw, r50_nw,
                   r64_ne, r64_se, r64_sw, r64_nw
            FROM ais_data.typhoon_wind_radii {track_where} ORDER BY obs_time""",
            track_params,
        )

        params: dict[str, Any] = {"max_dist": max_distance_nm, "limit": limit}
        where = _build_where(
            ["distance_to_typhoon_nm <= %(max_dist)s"],
            params,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
            in_port=in_port,
        )
        stats = self._run_query(
            f"""SELECT type AS ship_type, is_in_port,
                   count(DISTINCT mmsi) AS vessel_count,
                   round(min(distance_to_typhoon_nm)::numeric, 2) AS min_distance_nm,
                   round(avg(speed)::numeric, 2) AS avg_speed
            FROM typhoon.ais_full_trajectory_500nm WHERE {where}
            GROUP BY type, is_in_port ORDER BY vessel_count DESC""",
            params,
        )
        vessels = self._run_query(
            f"""SELECT mmsi, max(type) AS ship_type,
                   round(min(distance_to_typhoon_nm)::numeric, 2) AS closest_distance_nm,
                   min(updatetime) AS first_seen, max(updatetime) AS last_seen,
                   round(avg(speed)::numeric, 2) AS avg_speed,
                   max(current_port) AS current_port, max(target_port) AS target_port,
                   max(is_in_port) AS in_port_flag
            FROM typhoon.ais_full_trajectory_500nm WHERE {where}
            GROUP BY mmsi ORDER BY closest_distance_nm ASC LIMIT %(limit)s""",
            params,
        )
        return {
            "max_distance_nm": max_distance_nm,
            "typhoon_track": typhoon_track,
            "impact_summary": stats,
            "closest_vessels": vessels,
        }

    def run_readonly_sql(
        self, sql: str, *, limit: int = 50, export_csv: str | None = None
    ) -> dict:
        """Execute a strictly read-only analytical SELECT/WITH query on `ship_ais`."""
        limit = _check_limit(limit, MAX_SQL_ROWS)
        cleaned = (sql or "").strip().rstrip(";").strip()
        if not cleaned or ";" in cleaned:
            raise ValueError("仅允许执行单条 SELECT / WITH 只读查询，禁止多语句")
        if not re.match(r"^(?:SELECT|WITH)\b", cleaned, re.IGNORECASE):
            raise ValueError("仅允许 SELECT 或 WITH 开头的只读查询")
        if _FORBIDDEN_SQL_RE.search(cleaned):
            raise ValueError("查询包含不允许的写入或管理关键词")

        if export_csv:
            full_rows = self._run_query(
                f"SELECT * FROM (\n{cleaned}\n) AS _ais_q LIMIT {MAX_EXPORT_ROWS}"
            )
            return {
                "database": AIS_DATABASE,
                **_export_csv_file(export_csv, full_rows),
                "preview_rows": full_rows[: min(10, limit)],
            }

        rows = self._run_query(
            f"SELECT * FROM (\n{cleaned}\n) AS _ais_q LIMIT {limit}"
        )
        return {
            "database": AIS_DATABASE,
            "row_count": len(rows),
            "limit": limit,
            "rows": rows,
        }
