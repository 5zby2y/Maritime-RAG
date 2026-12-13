"""Read-only, index-aware PostgreSQL client for the `ship_ais` & typhoon database."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from psycopg.rows import dict_row

from ..core.config import PROJECT_ROOT
from .ais_catalog import (
    DATASET_TABLES,
    TABLES,
    TYPHOON_AIS,
    TYPHOON_WIND,
    TableMeta,
    get_dataset,
)
from .ais_filters import MAX_SQL_ROWS, build_where, check_limit, escape_like
from .ais_results import resolve_export_path, uniform_sample_indices, write_csv
from .ais_results import serialize as _serialize
from .db import DatabaseConfig

__all__ = [
    "AIS_DATABASE",
    "DATASET_TABLES",
    "MAX_EXPORT_ROWS",
    "MAX_SQL_ROWS",
    "MAX_TRACK_POINTS",
    "STATEMENT_TIMEOUT_MS",
    "WORKSPACE_DIR",
    "AISDatabase",
]

AIS_DATABASE = "ship_ais"
STATEMENT_TIMEOUT_MS = 15_000
MAX_EXPORT_ROWS = 50_000
MAX_TRACK_POINTS = 150
WORKSPACE_DIR = PROJECT_ROOT / "workspace"

_VESSEL_AGG_BASE = (
    "mmsi, max(type) AS ship_type, "
    "min(updatetime) AS first_seen, max(updatetime) AS last_seen, "
    "round(avg(speed)::numeric, 2) AS avg_speed"
)

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|"
    r"COPY|CALL|DO|EXECUTE|MERGE|VACUUM|ANALYZE|LOCK|SET\s+ROLE|RESET\s+ROLE|"
    r"INTO\s+OUTFILE|EXPLAIN\s+ANALYZE|"
    r"pg_read_file|pg_ls_dir|pg_stat_file|pg_sleep|lo_get|lo_export|dblink|"
    r"pg_shadow|pg_authid)\b",
    re.IGNORECASE,
)
_LEADING_COMMENTS_RE = re.compile(
    r"^(?:\s*(?:--[^\n]*(?:\n|$)|/\*.*?\*/\s*))+", re.DOTALL
)


def _sanitize_readonly_sql(sql: str) -> str:
    cleaned = _LEADING_COMMENTS_RE.sub("", sql or "").strip().rstrip(";").strip()
    if not cleaned or ";" in cleaned:
        raise ValueError("仅允许执行单条 SELECT / WITH 只读查询，禁止多语句")
    if not re.match(r"^(?:SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("仅允许 SELECT 或 WITH 开头的只读查询")
    if _FORBIDDEN_SQL_RE.search(cleaned):
        raise ValueError("查询包含不允许的写入或管理关键词")
    return cleaned


def _resolve_export_path(filename: str) -> Path:
    return resolve_export_path(filename, WORKSPACE_DIR)


class AISDatabase:
    """Single-transaction-per-call read-only client for `ship_ais`."""

    def __init__(self, base_config: DatabaseConfig | None = None):
        self._config = replace(
            base_config or DatabaseConfig.load(), dbname=AIS_DATABASE
        )
        self._datasets_cache: dict[str, Any] | None = None

    @contextmanager
    def _readonly_cursor(self) -> Iterator[Any]:
        with self._config.connect() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            cur.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT_MS}ms'")
            yield cur

    @staticmethod
    def _exec(cur: Any, sql: str, params: dict | tuple | None = None) -> list[dict]:
        cur.execute(sql, params)
        return [{k: _serialize(v) for k, v in row.items()} for row in cur.fetchall()]

    def _distinct(self, cur: Any, column: str, limit: int) -> list[str]:
        if column not in TYPHOON_AIS.columns:
            raise ValueError(f"未知字段: {column}")
        sql = (
            f"SELECT DISTINCT {column} FROM {TYPHOON_AIS.qualified} "
            f"WHERE {column} IS NOT NULL ORDER BY {column} LIMIT %(limit)s"
        )
        return [r[column] for r in self._exec(cur, sql, {"limit": limit})]

    def _query_vessels(
        self,
        cur: Any,
        table: str,
        where: str,
        params: dict[str, Any],
        extra_cols: str,
        order_by: str,
        limit: int,
    ) -> list[dict]:
        sql = (
            f"SELECT {_VESSEL_AGG_BASE}, {extra_cols} FROM {table} "
            f"WHERE {where} GROUP BY mmsi ORDER BY {order_by} LIMIT %(limit)s"
        )
        return self._exec(cur, sql, {**params, "limit": limit})

    def _fetch_track_points(
        self,
        cur: Any,
        meta: TableMeta,
        where: str,
        params: dict[str, Any],
        total: int,
        limit: int,
        export_path: Path | None,
    ) -> tuple[list[dict], dict[str, Any]]:
        if export_path or total <= limit:
            rows = self._exec(
                cur,
                f"SELECT {meta.track_select} FROM {meta.qualified} WHERE {where} "
                "ORDER BY updatetime, lon, lat LIMIT %(max_rows)s",
                {**params, "max_rows": MAX_EXPORT_ROWS},
            )
            if not export_path:
                return rows, {}
            return [
                rows[i] for i in uniform_sample_indices(len(rows), limit)
            ], write_csv(export_path, rows)

        rns = [i + 1 for i in uniform_sample_indices(total, limit)]
        rows = self._exec(
            cur,
            f"WITH ordered AS (SELECT {meta.track_select}, "
            f"row_number() OVER (ORDER BY updatetime, lon, lat) AS rn "
            f"FROM {meta.qualified} WHERE {where}) "
            "SELECT * FROM ordered WHERE rn = ANY(%(rns)s) ORDER BY rn",
            {**params, "rns": rns},
        )
        for row in rows:
            row.pop("rn", None)
        return rows, {}

    def list_datasets(self) -> dict:
        """Describe tables, exact row counts, time ranges, ship types, and ports."""
        if self._datasets_cache is not None:
            return self._datasets_cache
        with self._readonly_cursor() as cur:
            tables = []
            for m in TABLES:
                s = self._exec(
                    cur,
                    f"SELECT min({m.time_col}) AS min_time, max({m.time_col}) AS max_time, "
                    f"count(*) AS row_count FROM {m.qualified}",
                )[0]
                tables.append(
                    {
                        "table": m.qualified,
                        "dataset": m.dataset,
                        "description": m.description,
                        "columns": list(m.columns),
                        "row_count": int(s["row_count"] or 0),
                        "time_range": {
                            "min_time": s["min_time"],
                            "max_time": s["max_time"],
                        },
                    }
                )
            self._datasets_cache = {
                "database": AIS_DATABASE,
                "tables": tables,
                "ship_types": self._distinct(cur, "type", 30),
                "ports": self._distinct(cur, "current_port", 40),
            }
        return self._datasets_cache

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
        """Query vessel summary stats and uniformly sampled trajectory points."""
        mmsi_int = int(mmsi)
        if mmsi_int <= 0:
            raise ValueError("mmsi 必须为正整数")
        limit = check_limit(limit, MAX_TRACK_POINTS)
        meta = get_dataset(dataset)
        export_path = _resolve_export_path(export_csv) if export_csv else None
        params: dict[str, Any] = {"mmsi": mmsi_int}
        where = build_where(
            ["mmsi = %(mmsi)s"], params, start_time=start_time, end_time=end_time
        )

        with self._readonly_cursor() as cur:
            summary = self._exec(
                cur,
                f"SELECT {meta.summary_select} FROM {meta.qualified} WHERE {where}",
                params,
            )
            total = sum(int(r.get("total_points") or 0) for r in summary)
            if total == 0:
                return {
                    "dataset": dataset,
                    "mmsi": mmsi_int,
                    "total_points": 0,
                    "summary": [],
                    "points": [],
                }
            points, export_info = self._fetch_track_points(
                cur, meta, where, params, total, limit, export_path
            )
        return {
            "dataset": dataset,
            "mmsi": mmsi_int,
            "total_points": total,
            "sampled_points": len(points),
            "summary": summary,
            "points": points,
            **export_info,
        }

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
        """Query vessels inside a bounding box via PostGIS GiST spatial index."""
        if not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90):
            raise ValueError(
                "经纬度边界框不合法（需满足 min < max 且在有效经纬度范围内）"
            )
        limit, meta = check_limit(limit), get_dataset(dataset)
        params: dict[str, Any] = {
            "min_lon": min_lon,
            "max_lon": max_lon,
            "min_lat": min_lat,
            "max_lat": max_lat,
        }
        where = build_where(
            [
                "geom && ST_MakeEnvelope(%(min_lon)s, %(min_lat)s, %(max_lon)s, %(max_lat)s, 4326)",
                "lon BETWEEN %(min_lon)s AND %(max_lon)s",
                "lat BETWEEN %(min_lat)s AND %(max_lat)s",
            ],
            params,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
        )
        extra = (
            "count(*) AS point_count, round(avg(lon)::numeric, 4) AS avg_lon, "
            "round(avg(lat)::numeric, 4) AS avg_lat, max(length) AS length, max(dwt) AS dwt"
        )
        with self._readonly_cursor() as cur:
            vessels = self._query_vessels(
                cur,
                meta.qualified,
                where,
                params,
                extra,
                "point_count DESC, mmsi",
                limit,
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
        """Query port traffic summary by ship class and top vessels."""
        port = (port_name or "").strip()
        if not port:
            raise ValueError("port_name 不能为空")
        limit, meta = check_limit(limit), get_dataset(dataset)
        op = "ILIKE" if port.lower() != port.upper() else "LIKE"
        params: dict[str, Any] = {"port_like": f"%{escape_like(port)}%"}
        port_filter = (
            f"(current_port {op} %(port_like)s ESCAPE '\\' "
            f"OR target_port {op} %(port_like)s ESCAPE '\\')"
        )
        where = build_where(
            [port_filter],
            params,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
        )
        extra = "count(*) AS point_count, max(current_port) AS current_port, max(target_port) AS target_port"
        with self._readonly_cursor() as cur:
            by_class = self._exec(
                cur,
                f"SELECT current_port, type AS ship_type, count(DISTINCT mmsi) AS vessel_count, "
                f"count(*) AS point_count FROM {meta.qualified} WHERE {where} "
                "GROUP BY current_port, type ORDER BY vessel_count DESC LIMIT 50",
                params,
            )
            vessels = self._query_vessels(
                cur, meta.qualified, where, params, extra, "point_count DESC", limit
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
        """Query typhoon track, wind radii, and affected vessels within N nm."""
        if not 1 <= max_distance_nm <= 500:
            raise ValueError("max_distance_nm 必须在 1 到 500 海里之间")
        limit = check_limit(limit)

        track_params: dict[str, Any] = {}
        track_cond = build_where(
            [],
            track_params,
            start_time=start_time,
            end_time=end_time,
            time_col=TYPHOON_WIND.time_col,
        )
        track_where = f"WHERE {track_cond}" if track_cond else ""

        params: dict[str, Any] = {"max_dist": max_distance_nm}
        where = build_where(
            ["distance_to_typhoon_nm <= %(max_dist)s"],
            params,
            start_time=start_time,
            end_time=end_time,
            ship_type=ship_type,
            in_port=in_port,
        )
        extra = (
            "round(min(distance_to_typhoon_nm)::numeric, 2) AS closest_distance_nm, "
            "max(current_port) AS current_port, max(target_port) AS target_port, max(is_in_port) AS in_port_flag"
        )
        with self._readonly_cursor() as cur:
            track = self._exec(
                cur,
                f"SELECT {', '.join(TYPHOON_WIND.columns)} FROM {TYPHOON_WIND.qualified} "
                f"{track_where} ORDER BY {TYPHOON_WIND.time_col}",
                track_params,
            )
            stats = self._exec(
                cur,
                f"SELECT type AS ship_type, is_in_port, count(DISTINCT mmsi) AS vessel_count, "
                f"round(min(distance_to_typhoon_nm)::numeric, 2) AS min_distance_nm, "
                f"round(avg(speed)::numeric, 2) AS avg_speed "
                f"FROM {TYPHOON_AIS.qualified} WHERE {where} GROUP BY type, is_in_port ORDER BY vessel_count DESC",
                params,
            )
            vessels = self._query_vessels(
                cur,
                TYPHOON_AIS.qualified,
                where,
                params,
                extra,
                "closest_distance_nm ASC",
                limit,
            )
        return {
            "max_distance_nm": max_distance_nm,
            "typhoon_track": track,
            "impact_summary": stats,
            "closest_vessels": vessels,
        }

    def run_readonly_sql(
        self, sql: str, *, limit: int = 50, export_csv: str | None = None
    ) -> dict:
        """Execute a single read-only SELECT/WITH analytical query on `ship_ais`."""
        limit, cleaned = check_limit(limit, MAX_SQL_ROWS), _sanitize_readonly_sql(sql)
        export_path = _resolve_export_path(export_csv) if export_csv else None
        fetch_limit = MAX_EXPORT_ROWS if export_path else limit
        with self._readonly_cursor() as cur:
            # Keep params=None so literal '%' (e.g. LIKE '%厦门%') in user SQL is not parsed as placeholders.
            rows = self._exec(
                cur, f"SELECT * FROM (\n{cleaned}\n) AS _ais_q LIMIT {fetch_limit}"
            )
        if export_path:
            return {
                "database": AIS_DATABASE,
                **write_csv(export_path, rows),
                "preview_rows": rows[: min(10, limit)],
            }
        return {
            "database": AIS_DATABASE,
            "row_count": len(rows),
            "limit": limit,
            "rows": rows,
        }
