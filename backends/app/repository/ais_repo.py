"""纯 AIS Parquet 只读仓储（基于嵌入式 DuckDB：多数据集视图、只读 SQL AST 护栏与 CSV 导出）。"""

from __future__ import annotations

import copy
import csv
import re
import threading
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from ..config.settings import DEFAULT_AIS_DATA_DIR, WORKSPACE_DIR
from ._duckdb_common import (
    STATEMENT_TIMEOUT_SEC,
    escape_like,
    exec_duckdb,
    find_parquet_files,
    open_duckdb_views,
    parse_utc_timestamp,
)

AIS_ENGINE = "duckdb-parquet"
MAX_SQL_ROWS = 200
MAX_EXPORT_ROWS = 50_000
MAX_TRACK_POINTS = 150

AIS_COLUMNS = (
    "mmsi", "updatetime", "lon", "lat", "speed", "course",
    "status", "draught", "destination", "ship_class", "matched_port", "port_event",
)
DEFAULT_DATASETS = frozenset({"ais_all", "ais_2023_06", "ais_2023_07"})

_TRACK_SELECT = (
    "mmsi, updatetime, round(lon, 5) AS lon, round(lat, 5) AS lat, "
    "round(speed, 2) AS speed, round(course, 1) AS course, "
    "status, round(draught, 1) AS draught, destination, ship_class, matched_port, port_event"
)
_SUMMARY_SELECT = (
    "max(ship_class) AS ship_class, round(avg(NULLIF(draught, 0)), 2) AS avg_draught, "
    "count(*) AS total_points, min(updatetime) AS first_seen, max(updatetime) AS last_seen, "
    "round(avg(speed), 2) AS avg_speed, round(max(speed), 2) AS max_speed"
)
_VESSEL_AGG_BASE = (
    "mmsi, max(ship_class) AS ship_class, min(updatetime) AS first_seen, "
    "max(updatetime) AS last_seen, round(avg(speed), 2) AS avg_speed"
)

_FORBIDDEN_AST_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Alter, exp.Create, exp.Merge,
    exp.Command, exp.Copy, exp.Into, exp.Grant, exp.Revoke, exp.TruncateTable,
    exp.Pragma, exp.Set, exp.Attach, exp.Detach, exp.LoadData,
)
_FORBIDDEN_SQL_FUNCS = frozenset({
    "read_parquet", "parquet_scan", "parquet_metadata", "parquet_schema", "parquet_file_metadata",
    "read_csv", "read_csv_auto", "read_json", "read_json_auto", "read_ndjson", "read_text",
    "read_blob", "glob", "getenv", "current_setting", "sqlite_scan", "sqlite_attach",
    "postgres_scan", "postgres_attach", "mysql_scan", "iceberg_scan", "delta_scan",
    "http_get", "query", "query_table",
})
_FORBIDDEN_FUNC_PREFIXES = ("duckdb_", "pragma_", "pg_")

_YEAR_DIR_RE = re.compile(r"^(?:year=)?(\d{4})$", re.IGNORECASE)
_MONTH_DIR_RE = re.compile(r"^(?:month=)?(0?[1-9]|1[0-2])$", re.IGNORECASE)
_WORKSPACE_SCOPE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}(?:/[A-Za-z0-9_-]{1,64}){0,2}$")
_CURRENT_WORKSPACE_SCOPE: ContextVar[str | None] = ContextVar("ais_workspace_scope", default=None)


@dataclass(frozen=True)
class _DatasetMeta:
    name: str
    description: str
    files: tuple[Path, ...]


def _extract_year_month(rel_parts: tuple[str, ...]) -> tuple[int, int] | None:
    year = month = None
    for part in rel_parts[:-1]:
        if year is None and (m := _YEAR_DIR_RE.match(part)):
            year = int(m.group(1))
        elif year is not None and month is None and (m := _MONTH_DIR_RE.match(part)):
            month = int(m.group(1))
    return (year, month) if year is not None and month is not None else None


def _discover_datasets(data_dir: Path) -> dict[str, _DatasetMeta]:
    """递归扫描 AIS 目录，按 YYYY/MM 分区（兼容 year=/month= 与平铺文件）构建视图清单。"""
    files = find_parquet_files(data_dir)
    if not files:
        return {}
    root = data_dir.resolve()
    datasets: dict[str, _DatasetMeta] = {
        "ais_all": _DatasetMeta("ais_all", "全部纯 AIS 数据集合并视图（覆盖所有已挂载年月分区）", tuple(files))
    }
    monthly: dict[tuple[int, int], list[Path]] = {}
    flat: list[Path] = []
    for fp in files:
        if ym := _extract_year_month(fp.relative_to(root).parts):
            monthly.setdefault(ym, []).append(fp)
        else:
            flat.append(fp)

    for (yr, mo), group in sorted(monthly.items()):
        name = f"ais_{yr:04d}_{mo:02d}"
        datasets[name] = _DatasetMeta(name, f"{yr:04d} 年 {mo:02d} 月纯 AIS 船舶轨迹与在港状态数据", tuple(group))
    for fp in flat:
        clean = re.sub(r"[^a-z0-9_]+", "_", fp.stem.lower()).strip("_") or "dataset"
        name = clean if clean.startswith("ais_") else f"ais_{clean}"
        while name in datasets:
            name = f"{name}_2"
        datasets[name] = _DatasetMeta(name, f"纯 AIS Parquet 数据集（{fp.name}）", (fp,))
    return datasets


def _check_limit(limit: int, maximum: int = MAX_SQL_ROWS) -> int:
    if not 1 <= limit <= maximum:
        raise ValueError(f"limit 必须在 1 到 {maximum} 之间")
    return int(limit)


def _build_where(
    base: list[str],
    params: dict[str, Any],
    *,
    start_time: str | None = None,
    end_time: str | None = None,
    ship_type: str | None = None,
    in_port: int | None = None,
) -> str:
    t_start = parse_utc_timestamp(start_time, "start_time")
    t_end = parse_utc_timestamp(end_time, "end_time")
    if t_start and t_end and t_start > t_end:
        raise ValueError("start_time 不能晚于 end_time")

    conds = list(base)
    if t_start:
        conds.append("updatetime >= CAST($start_time AS TIMESTAMP)")
        params["start_time"] = t_start.isoformat(sep=" ")
    if t_end:
        conds.append("updatetime <= CAST($end_time AS TIMESTAMP)")
        params["end_time"] = t_end.isoformat(sep=" ")
    if ship_type:
        conds.append("lower(ship_class) = lower($ship_type)")
        params["ship_type"] = ship_type.strip()
    if in_port is not None:
        if in_port not in (0, 1):
            raise ValueError("in_port 必须是 0（在航/开阔海）或 1（在港）")
        conds.append("port_event <> 'Open_Sea'" if in_port == 1 else "port_event = 'Open_Sea'")
    return " AND ".join(conds)


def _uniform_sample_indices(total: int, limit: int) -> list[int]:
    if total <= 0:
        return []
    if total <= limit:
        return list(range(total))
    return [total - 1] if limit == 1 else [round(i * (total - 1) / (limit - 1)) for i in range(limit)]


def _sanitize_readonly_sql(sql: str, *, allowed_tables: AbstractSet[str] = DEFAULT_DATASETS) -> str:
    """用 sqlglot 校验单条 DuckDB 只读查询、禁用外部文件/系统函数与视图白名单。"""
    cleaned = (sql or "").strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("SQL 查询不能为空")
    try:
        statements = [s for s in sqlglot.parse(cleaned, read="duckdb") if s is not None]
    except ParseError as exc:
        raise ValueError(f"SQL 语法解析失败：{exc}") from exc

    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise ValueError("仅允许执行单条 SELECT / WITH 只读查询")

    stmt = statements[0]
    if stmt.find(_FORBIDDEN_AST_NODES) is not None:
        raise ValueError("查询包含不允许的写入、DDL、导出或管理语句")

    for func in stmt.find_all(exp.Func):
        fname = (func.name if isinstance(func, exp.Anonymous) else (func.sql_name() or func.name or "")).lower()
        if fname in _FORBIDDEN_SQL_FUNCS or fname.startswith(_FORBIDDEN_FUNC_PREFIXES):
            raise ValueError(f"禁止调用外部文件或敏感系统函数：{fname}")

    allowed = {name.lower() for name in allowed_tables}
    ctes = {cte.alias_or_name.lower() for cte in stmt.find_all(exp.CTE)}
    for table in stmt.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise ValueError("禁止在 FROM/JOIN 中直接调用表函数或外部文件路径")  # noqa: TRY004
        if table.catalog:
            raise ValueError(f"禁止跨库查询：{table.sql(dialect='duckdb')}")
        if table.db and table.db.lower() != "main":
            raise ValueError(f"禁止访问非授权模式：{table.sql(dialect='duckdb')}")
        name = table.name.lower()
        if name not in allowed and (table.db or name not in ctes):
            raise ValueError(f"仅允许查询已注册的 AIS 视图（{', '.join(sorted(allowed))}），禁止访问：{name}")
    return cleaned


def sanitize_workspace_scope(scope: str | None) -> str | None:
    if not scope:
        return None
    cleaned = str(scope).strip().replace("\\", "/").strip("/")
    if not cleaned or not _WORKSPACE_SCOPE_RE.fullmatch(cleaned):
        raise ValueError("工作区隔离标识格式无效")
    return cleaned


def set_workspace_scope(scope: str | None) -> Token[str | None]:
    return _CURRENT_WORKSPACE_SCOPE.set(sanitize_workspace_scope(scope))


def reset_workspace_scope(token: Token[str | None]) -> None:
    _CURRENT_WORKSPACE_SCOPE.reset(token)


def _resolve_export_path(filename: str, workspace_dir: Path, *, scope: str | None = None) -> Path:
    name = Path(filename.strip()).name
    if not name or name in (".", "..") or not name.lower().endswith(".csv"):
        raise ValueError("export_csv 必须是以 .csv 结尾的文件名（如 track_201006210.csv）")
    base = workspace_dir.resolve()
    eff_scope = sanitize_workspace_scope(scope if scope is not None else _CURRENT_WORKSPACE_SCOPE.get())
    target_dir = (base / eff_scope).resolve() if eff_scope else base
    if not target_dir.is_relative_to(base):
        raise ValueError("export_csv 工作区隔离目录越界")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / name
    if target.is_symlink():
        raise ValueError("export_csv 不允许写入符号链接文件")
    path = target.resolve()
    if not path.is_relative_to(target_dir):
        raise ValueError("export_csv 路径超出 workspace 工作区")
    return path


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    columns = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        if columns:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    return {
        "exported_csv": str(path),
        "workspace_file": path.name,
        "exported_rows": len(rows),
        "exported_columns": columns,
    }


class AISRepository:
    """面向本地 Parquet 纯 AIS 数据的只读 DuckDB 仓储。"""

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_AIS_DATA_DIR,
        *,
        workspace_dir: Path = WORKSPACE_DIR,
    ) -> None:
        self._data_dir = Path(data_dir).expanduser()
        self._workspace_dir = Path(workspace_dir)
        self._datasets_cache: dict[str, Any] | None = None
        self._lock = threading.Lock()

    @contextmanager
    def _readonly_conn(self) -> Iterator[tuple[duckdb.DuckDBPyConnection, dict[str, _DatasetMeta]]]:
        datasets = _discover_datasets(self._data_dir)
        if not datasets:
            raise ValueError(f"AIS 数据目录 {self._data_dir} 中未找到 Parquet 文件，请检查 AIS_DATA_DIR 配置")
        views = {meta.name: meta.files for meta in datasets.values()}
        with open_duckdb_views(
            views,
            timeout_seconds=STATEMENT_TIMEOUT_SEC,
            timeout_message=f"AIS 查询超过 {int(STATEMENT_TIMEOUT_SEC)} 秒超时限制，请缩小时间或区域范围",
        ) as conn:
            yield conn, datasets

    @staticmethod
    def _pick_dataset(dataset: str, datasets: dict[str, _DatasetMeta]) -> _DatasetMeta:
        if dataset not in datasets:
            raise ValueError(f"dataset 无效：{dataset}，可选值：{', '.join(datasets)}")
        return datasets[dataset]

    def _distinct(
        self,
        conn: duckdb.DuckDBPyConnection,
        col: str,
        limit: int,
        *,
        exclude: str | None = None,
        order_by_vessels: bool = False,
    ) -> list[str]:
        extra = f" AND {col} <> $exclude" if exclude is not None else ""
        params = {"limit": limit, **({"exclude": exclude} if exclude is not None else {})}
        where = f"WHERE {col} IS NOT NULL AND trim(CAST({col} AS VARCHAR)) <> ''{extra}"
        if order_by_vessels:
            sql = f"SELECT {col} FROM ais_all {where} GROUP BY {col} ORDER BY count(DISTINCT mmsi) DESC, {col} LIMIT $limit"
        else:
            sql = f"SELECT DISTINCT {col} FROM ais_all {where} ORDER BY {col} LIMIT $limit"
        return [str(r[col]) for r in exec_duckdb(conn, sql, params)]

    def _sample_track_points(
        self, conn: duckdb.DuckDBPyConnection, table: str, where: str, params: dict[str, Any], total: int, limit: int
    ) -> list[dict[str, Any]]:
        rns = [i + 1 for i in _uniform_sample_indices(total, limit)]
        rows = exec_duckdb(
            conn,
            f"WITH ordered AS (SELECT {_TRACK_SELECT}, row_number() OVER (ORDER BY updatetime, lon, lat) AS rn "
            f"FROM {table} WHERE {where}) SELECT * FROM ordered WHERE list_contains($rns, rn) ORDER BY rn",
            {**params, "rns": rns},
        )
        for row in rows:
            row.pop("rn", None)
        return rows

    def list_datasets(self) -> dict[str, Any]:
        """返回已挂载纯 AIS Parquet 视图的字段、行数、时间跨度、船型、港口与港态概览。"""
        with self._lock:
            if self._datasets_cache is not None:
                return copy.deepcopy(self._datasets_cache)
        root = self._data_dir.resolve()
        with self._readonly_conn() as (conn, datasets):
            tables = []
            for meta in datasets.values():
                s = exec_duckdb(
                    conn,
                    f"SELECT min(updatetime) AS min_time, max(updatetime) AS max_time, "
                    f"count(*) AS row_count, count(DISTINCT mmsi) AS vessel_count FROM {meta.name}",
                )[0]
                tables.append({
                    "table": meta.name,
                    "dataset": meta.name,
                    "description": meta.description,
                    "files": [fp.relative_to(root).as_posix() if fp.is_relative_to(root) else fp.name for fp in meta.files],
                    "columns": list(AIS_COLUMNS),
                    "row_count": int(s["row_count"] or 0),
                    "vessel_count": int(s["vessel_count"] or 0),
                    "time_range": {"min_time": s["min_time"], "max_time": s["max_time"]},
                })
            snapshot = {
                "engine": AIS_ENGINE,
                "timezone": "UTC",
                "data_dir": str(self._data_dir),
                "tables": tables,
                "ship_types": self._distinct(conn, "ship_class", 30),
                "ports": self._distinct(conn, "matched_port", 60, exclude="Open_Sea", order_by_vessels=True),
                "port_events": self._distinct(conn, "port_event", 20),
            }
        with self._lock:
            self._datasets_cache = snapshot
        return copy.deepcopy(snapshot)

    def get_vessel_track(
        self,
        mmsi: int,
        *,
        dataset: str = "ais_all",
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 60,
        export_csv: str | None = None,
        workspace_scope: str | None = None,
    ) -> dict[str, Any]:
        """查询单船历史 AIS 轨迹，返回航行汇总统计、均匀抽样轨迹点及可选 CSV 导出。"""
        mmsi_int = int(mmsi)
        if mmsi_int <= 0:
            raise ValueError("mmsi 必须为正整数")
        limit = _check_limit(limit, MAX_TRACK_POINTS)
        export_path = _resolve_export_path(export_csv, self._workspace_dir, scope=workspace_scope) if export_csv else None
        params: dict[str, Any] = {"mmsi": mmsi_int}
        where = _build_where(["mmsi = $mmsi"], params, start_time=start_time, end_time=end_time)

        with self._readonly_conn() as (conn, datasets):
            table = self._pick_dataset(dataset, datasets).name
            summary = exec_duckdb(conn, f"SELECT {_SUMMARY_SELECT} FROM {table} WHERE {where}", params)
            total = sum(int(r.get("total_points") or 0) for r in summary)
            if total == 0:
                return {"dataset": dataset, "mmsi": mmsi_int, "total_points": 0, "summary": [], "points": []}

            export_info: dict[str, Any] = {}
            if export_path or total <= limit:
                rows = exec_duckdb(
                    conn,
                    f"SELECT {_TRACK_SELECT} FROM {table} WHERE {where} ORDER BY updatetime, lon, lat LIMIT $max_rows",
                    {**params, "max_rows": MAX_EXPORT_ROWS},
                )
                if export_path:
                    truncated = total > len(rows)
                    export_info = {**_write_csv(export_path, rows), "export_truncated": truncated}
                    points = (
                        self._sample_track_points(conn, table, where, params, total, limit)
                        if truncated
                        else [rows[i] for i in _uniform_sample_indices(len(rows), limit)]
                    )
                else:
                    points = rows
            else:
                points = self._sample_track_points(conn, table, where, params, total, limit)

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
        dataset: str = "ais_all",
        start_time: str | None = None,
        end_time: str | None = None,
        ship_type: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """查询经纬度矩形海域与时间窗口内的区域统计及代表船舶明细。"""
        if not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90):
            raise ValueError("经纬度边界框不合法（需满足 min < max 且在有效经纬度范围内）")
        limit = _check_limit(limit)
        params: dict[str, Any] = {"min_lon": min_lon, "max_lon": max_lon, "min_lat": min_lat, "max_lat": max_lat}
        where = _build_where(
            ["lon BETWEEN $min_lon AND $max_lon", "lat BETWEEN $min_lat AND $max_lat"],
            params, start_time=start_time, end_time=end_time, ship_type=ship_type,
        )
        with self._readonly_conn() as (conn, datasets):
            table = self._pick_dataset(dataset, datasets).name
            stats = exec_duckdb(
                conn,
                f"SELECT count(DISTINCT mmsi) AS total_vessels, count(*) AS total_points, "
                f"round(avg(speed), 2) AS avg_speed FROM {table} WHERE {where}",
                params,
            )[0]
            dist = exec_duckdb(
                conn,
                f"SELECT ship_class AS ship_type, count(DISTINCT mmsi) AS vessel_count, count(*) AS point_count "
                f"FROM {table} WHERE {where} GROUP BY ship_class ORDER BY vessel_count DESC LIMIT 20",
                params,
            )
            vessels = exec_duckdb(
                conn,
                f"SELECT {_VESSEL_AGG_BASE}, count(*) AS point_count, round(avg(lon), 4) AS avg_lon, "
                f"round(avg(lat), 4) AS avg_lat, round(max(draught), 1) AS max_draught "
                f"FROM {table} WHERE {where} GROUP BY mmsi ORDER BY point_count DESC, mmsi LIMIT $limit",
                {**params, "limit": limit},
            )
        return {
            "dataset": dataset,
            "bbox": [min_lon, min_lat, max_lon, max_lat],
            "total_vessels": int(stats["total_vessels"] or 0),
            "total_points": int(stats["total_points"] or 0),
            "avg_speed": stats["avg_speed"],
            "ship_type_distribution": dist,
            "returned_vessels": len(vessels),
            "vessels": vessels,
        }

    def query_port_activity(
        self,
        port_name: str,
        *,
        dataset: str = "ais_all",
        start_time: str | None = None,
        end_time: str | None = None,
        ship_type: str | None = None,
        in_port: int | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """查询指定港口的在港、在港停泊与目的港在航船舶统计及代表船舶明细。"""
        port = (port_name or "").strip()
        if not port:
            raise ValueError("port_name 不能为空")
        limit = _check_limit(limit)
        params: dict[str, Any] = {"port_like": f"%{escape_like(port)}%"}

        in_port_cond = "(matched_port ILIKE $port_like ESCAPE '\\' AND port_event <> 'Open_Sea')"
        stopped_cond = "(matched_port ILIKE $port_like ESCAPE '\\' AND port_event = 'In_Port_Stopped')"
        bound_cond = "(destination ILIKE $port_like ESCAPE '\\' AND port_event = 'Open_Sea')"
        port_filter = (
            "matched_port ILIKE $port_like ESCAPE '\\'"
            if in_port == 1
            else "(matched_port ILIKE $port_like ESCAPE '\\' OR destination ILIKE $port_like ESCAPE '\\')"
        )
        where = _build_where(
            [port_filter], params, start_time=start_time, end_time=end_time, ship_type=ship_type, in_port=in_port
        )
        agg_counts = (
            f"count(DISTINCT mmsi) AS total_vessels, "
            f"count(DISTINCT mmsi) FILTER (WHERE {in_port_cond}) AS in_port_vessels, "
            f"count(DISTINCT mmsi) FILTER (WHERE {stopped_cond}) AS stopped_in_port_vessels, "
            f"count(DISTINCT mmsi) FILTER (WHERE {bound_cond}) AS bound_for_port_vessels, "
            f"count(*) AS total_points"
        )
        with self._readonly_conn() as (conn, datasets):
            table = self._pick_dataset(dataset, datasets).name
            s = exec_duckdb(conn, f"SELECT {agg_counts} FROM {table} WHERE {where}", params)[0]
            by_class = exec_duckdb(
                conn,
                f"SELECT ship_class AS ship_type, {agg_counts} FROM {table} WHERE {where} "
                "GROUP BY ship_class ORDER BY in_port_vessels DESC, total_vessels DESC LIMIT 50",
                params,
            )
            vessels = exec_duckdb(
                conn,
                f"SELECT {_VESSEL_AGG_BASE}, count(*) AS point_count, "
                f"max(CASE WHEN matched_port <> 'Open_Sea' THEN matched_port END) AS matched_port, "
                f"max(destination) AS destination, "
                f"max(CASE WHEN {in_port_cond} THEN 1 ELSE 0 END) AS was_in_port, "
                f"max(CASE WHEN {stopped_cond} THEN 1 ELSE 0 END) AS was_stopped_in_port "
                f"FROM {table} WHERE {where} GROUP BY mmsi "
                "ORDER BY was_stopped_in_port DESC, was_in_port DESC, point_count DESC LIMIT $limit",
                {**params, "limit": limit},
            )
        return {
            "dataset": dataset,
            "port_query": port_name,
            "port_summary": {k: int(s[k] or 0) for k in ("total_vessels", "in_port_vessels", "stopped_in_port_vessels", "bound_for_port_vessels", "total_points")},
            "summary_by_class": by_class,
            "returned_vessels": len(vessels),
            "vessels": vessels,
        }

    def run_readonly_sql(
        self,
        sql: str,
        *,
        limit: int = 50,
        export_csv: str | None = None,
        workspace_scope: str | None = None,
    ) -> dict[str, Any]:
        """执行单条只读 DuckDB SELECT/WITH 查询（支持导出最多 5 万行至 workspace CSV）。"""
        limit = _check_limit(limit, MAX_SQL_ROWS)
        export_path = _resolve_export_path(export_csv, self._workspace_dir, scope=workspace_scope) if export_csv else None
        fetch_limit = MAX_EXPORT_ROWS + 1 if export_path else limit
        with self._readonly_conn() as (conn, datasets):
            cleaned = _sanitize_readonly_sql(sql, allowed_tables=datasets.keys())
            rows = exec_duckdb(conn, f"SELECT * FROM (\n{cleaned}\n) AS _ais_q LIMIT {fetch_limit}")
        if export_path:
            exported = rows[:MAX_EXPORT_ROWS]
            return {
                "engine": AIS_ENGINE,
                **_write_csv(export_path, exported),
                "export_truncated": len(rows) > MAX_EXPORT_ROWS,
                "preview_rows": exported[: min(10, limit)],
            }
        return {"engine": AIS_ENGINE, "row_count": len(rows), "limit": limit, "rows": rows}
