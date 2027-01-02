"""纯 AIS Parquet 只读仓储（基于嵌入式 DuckDB：多数据集视图、只读 SQL AST 护栏与 CSV 导出）。"""

from __future__ import annotations

import copy
import csv
import math
import re
import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import datetime, timedelta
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
MAX_TRACK_V2_POINTS = 1000
SNAPSHOT_CACHE_SIZE = 48
MAX_RENDER_VESSELS = 2500

AIS_COLUMNS = (
    "mmsi", "updatetime", "lon", "lat", "speed", "course",
    "status", "draught", "destination", "ship_class", "matched_port", "port_event",
)
DEFAULT_DATASETS = frozenset({"ais_all", "ais_2023_06", "ais_2023_07"})

_TRACK_SELECT = (
    "mmsi, updatetime, round(CAST(lon AS DOUBLE), 5) AS lon, round(CAST(lat AS DOUBLE), 5) AS lat, "
    "round(CAST(speed AS DOUBLE), 2) AS speed, round(CAST(course AS DOUBLE), 1) AS course, "
    "status, round(CAST(draught AS DOUBLE), 1) AS draught, destination, ship_class, matched_port, port_event"
)
_SUMMARY_SELECT = (
    "max(ship_class) AS ship_class, round(CAST(avg(NULLIF(draught, 0)) AS DOUBLE), 2) AS avg_draught, "
    "count(*) AS total_points, min(updatetime) AS first_seen, max(updatetime) AS last_seen, "
    "round(CAST(avg(speed) AS DOUBLE), 2) AS avg_speed, round(CAST(max(speed) AS DOUBLE), 2) AS max_speed"
)
_VESSEL_AGG_BASE = (
    "mmsi, max(ship_class) AS ship_class, min(updatetime) AS first_seen, "
    "max(updatetime) AS last_seen, round(CAST(avg(speed) AS DOUBLE), 2) AS avg_speed"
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


def _haversine_nm(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r_nm = 3440.065
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * r_nm * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _parse_iso_dt(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).strip())
    except ValueError:
        return None


def _bboxes_intersect(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]


def _normalize_polygon(
    polygon: Sequence[Sequence[float]] | None,
) -> tuple[list[tuple[float, float]], tuple[float, float, float, float]] | None:
    """校验并规整多边形顶点 [[lon, lat], ...]，返回顶点列表与其外包经纬度矩形。"""
    if not polygon:
        return None
    pts: list[tuple[float, float]] = []
    for raw in polygon:
        if len(raw) < 2:
            raise ValueError("多边形顶点必须为 [lon, lat] 二元组")
        lon, lat = float(raw[0]), float(raw[1])
        if not (math.isfinite(lon) and math.isfinite(lat) and -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
            raise ValueError("多边形顶点经纬度超出合法范围")
        pts.append((lon, lat))
    if len(pts) >= 2 and abs(pts[0][0] - pts[-1][0]) < 1e-9 and abs(pts[0][1] - pts[-1][1]) < 1e-9:
        pts.pop()
    if len(pts) < 3:
        raise ValueError("多边形至少需要 3 个不重合顶点")
    if len(pts) > 64:
        raise ValueError("多边形顶点数不能超过 64 个")
    lons = [p[0] for p in pts]
    lats = [p[1] for p in pts]
    bbox = (min(lons), min(lats), max(lons), max(lats))
    if bbox[2] - bbox[0] < 1e-6 or bbox[3] - bbox[1] < 1e-6:
        raise ValueError("多边形退化为线或点，面积过小")
    return pts, bbox


def _point_in_polygon(lon: float, lat: float, poly: Sequence[tuple[float, float]]) -> bool:
    """射线法精确判断经纬度点是否位于多边形内部或边界上。"""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        # 边界点直接视为在区域内
        dx = xj - xi
        dy = yj - yi
        cross = (lon - xi) * dy - (lat - yi) * dx
        if abs(cross) <= 1e-9:
            if min(xi, xj) - 1e-9 <= lon <= max(xi, xj) + 1e-9 and min(yi, yj) - 1e-9 <= lat <= max(yi, yj) + 1e-9:
                return True
        if (yi > lat) != (yj > lat):
            x_intersect = (xj - xi) * (lat - yi) / (yj - yi) + xi
            if lon < x_intersect:
                inside = not inside
        j = i
    return inside


def _build_polygon_sql(poly: Sequence[tuple[float, float]]) -> str:
    """生成 DuckDB 向量化点在多边形内判断 SQL（零外部扩展，跳过水平边防除零）。"""
    terms: list[str] = []
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dy = y2 - y1
        if abs(dy) < 1e-12:
            continue
        dx = x2 - x1
        terms.append(
            f"(CASE WHEN ((lat > {y1:.8f}) <> (lat > {y2:.8f})) "
            f"AND (lon < ({dx:.8f}) * (lat - {y1:.8f}) / ({dy:.8f}) + {x1:.8f}) THEN 1 ELSE 0 END)"
        )
    if not terms:
        return "FALSE"
    return f"(({' + '.join(terms)}) % 2 = 1)"


def _normalize_circle(
    circle: tuple[float, float, float] | Sequence[float] | None,
) -> tuple[float, float, float, tuple[float, float, float, float]] | None:
    """校验圆形选区 (center_lon, center_lat, radius_nm)，并返回其外包经纬度边界框。"""
    if circle is None:
        return None
    if len(circle) != 3:
        raise ValueError("圆形选区必须包含 [center_lon, center_lat, radius_nm]")
    clon, clat, r_nm = float(circle[0]), float(circle[1]), float(circle[2])
    if not (-180.0 <= clon <= 180.0 and -90.0 <= clat <= 90.0):
        raise ValueError("圆心经纬度超出合法范围")
    if not (0.5 <= r_nm <= 600.0):
        raise ValueError("圆形半径必须在 0.5 到 600 海里之间")
    d_lat = r_nm / 60.0
    cos_lat = max(0.08, math.cos(math.radians(min(85.0, abs(clat)))))
    d_lon = d_lat / cos_lat
    bbox = (
        max(-180.0, clon - d_lon),
        max(-90.0, clat - d_lat),
        min(180.0, clon + d_lon),
        min(90.0, clat + d_lat),
    )
    return clon, clat, r_nm, bbox


def _build_circle_sql(center_lon: float, center_lat: float, radius_nm: float) -> str:
    """生成 DuckDB 精确大圆距离 (Haversine <= radius_nm) 判断 SQL。"""
    return (
        f"(3440.065 * 2.0 * asin(sqrt(least(1.0, "
        f"pow(sin(radians(lat - {center_lat:.8f}) / 2.0), 2) "
        f"+ cos(radians(lat)) * cos(radians({center_lat:.8f})) "
        f"* pow(sin(radians(lon - {center_lon:.8f}) / 2.0), 2)"
        f"))) <= {radius_nm:.6f})"
    )


def _filter_snapshot_vessel(
    vessel: dict[str, Any],
    *,
    bbox: tuple[float, float, float, float] | None,
    ship_types_lower: set[str] | None,
    statuses_set: set[str] | None,
    min_speed: float | None,
    max_speed: float | None,
    include_missing_speed: bool,
    min_draught: float | None,
    max_draught: float | None,
    include_missing_draught: bool,
    mmsi_query: str | None,
) -> bool:
    lon = vessel.get("lon")
    lat = vessel.get("lat")
    if lon is None or lat is None:
        return False
    if bbox is not None:
        if not (bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]):
            return False
    if mmsi_query:
        if mmsi_query not in str(vessel.get("mmsi", "")):
            return False
    if ship_types_lower is not None:
        sc = str(vessel.get("ship_class") or "").strip().lower() or "unknown"
        if sc not in ship_types_lower:
            return False
    if statuses_set is not None:
        st = str(vessel.get("status") or "").strip()
        if st not in statuses_set:
            return False
    if min_speed is not None or max_speed is not None:
        spd = vessel.get("speed")
        if spd is None:
            if not include_missing_speed:
                return False
        else:
            if min_speed is not None and spd < min_speed:
                return False
            if max_speed is not None and spd > max_speed:
                return False
    if min_draught is not None or max_draught is not None:
        dr = vessel.get("draught")
        if dr is None or dr <= 0:
            if not include_missing_draught:
                return False
        else:
            if min_draught is not None and dr < min_draught:
                return False
            if max_draught is not None and dr > max_draught:
                return False
    return True


def _build_grid_clusters(
    vessels: list[dict[str, Any]],
    zoom: float,
) -> list[dict[str, Any]]:
    """服务端网格聚合：保证各网格计数之和严格等于视野内筛选后船舶总数。"""
    if not vessels:
        return []
    z_clamped = max(1.0, min(14.0, float(zoom)))
    cell_deg = max(0.06, min(2.4, 34.0 / (2.0 ** z_clamped)))
    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for v in vessels:
        lon = float(v["lon"])
        lat = float(v["lat"])
        key = (math.floor(lon / cell_deg), math.floor(lat / cell_deg))
        buckets.setdefault(key, []).append(v)

    clusters: list[dict[str, Any]] = []
    for (gx, gy), items in buckets.items():
        count = len(items)
        if count == 1:
            only = items[0]
            lon = float(only["lon"])
            lat = float(only["lat"])
            sc = str(only.get("ship_class") or "Unknown")
            clusters.append({
                "id": f"c_{gx}_{gy}",
                "lon": round(lon, 5),
                "lat": round(lat, 5),
                "count": 1,
                "bbox": [round(lon - 0.04, 5), round(lat - 0.04, 5), round(lon + 0.04, 5), round(lat + 0.04, 5)],
                "dominant_class": sc,
                "class_counts": {sc: 1},
                "single_mmsi": str(only["mmsi"]),
                "single_course": only.get("course"),
            })
            continue

        sum_lon = sum(float(it["lon"]) for it in items)
        sum_lat = sum(float(it["lat"]) for it in items)
        min_lon = min(float(it["lon"]) for it in items)
        max_lon = max(float(it["lon"]) for it in items)
        min_lat = min(float(it["lat"]) for it in items)
        max_lat = max(float(it["lat"]) for it in items)
        if max_lon - min_lon < 0.02:
            min_lon -= 0.02
            max_lon += 0.02
        if max_lat - min_lat < 0.02:
            min_lat -= 0.02
            max_lat += 0.02
        class_counts: dict[str, int] = {}
        for it in items:
            sc = str(it.get("ship_class") or "Unknown")
            class_counts[sc] = class_counts.get(sc, 0) + 1
        dominant = max(class_counts.items(), key=lambda kv: kv[1])[0]
        clusters.append({
            "id": f"c_{gx}_{gy}",
            "lon": round(sum_lon / count, 5),
            "lat": round(sum_lat / count, 5),
            "count": count,
            "bbox": [round(min_lon, 5), round(min_lat, 5), round(max_lon, 5), round(max_lat, 5)],
            "dominant_class": dominant,
            "class_counts": class_counts,
            "single_mmsi": None,
            "single_course": None,
        })
    clusters.sort(key=lambda c: c["count"], reverse=True)
    return clusters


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
        self._coverage_meta_cache: dict[str, Any] | None = None
        self._snapshot_cache: OrderedDict[tuple[str, str, int], list[dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()
        self._snapshot_lock = threading.Lock()

    @contextmanager
    def _readonly_conn(
        self,
        *,
        timeout_seconds: float | None = None,
    ) -> Iterator[tuple[duckdb.DuckDBPyConnection, dict[str, _DatasetMeta]]]:
        datasets = _discover_datasets(self._data_dir)
        if not datasets:
            raise ValueError(f"AIS 数据目录 {self._data_dir} 中未找到 Parquet 文件，请检查 AIS_DATA_DIR 配置")
        views = {meta.name: meta.files for meta in datasets.values()}
        eff_timeout = float(timeout_seconds) if timeout_seconds is not None else STATEMENT_TIMEOUT_SEC
        with open_duckdb_views(
            views,
            timeout_seconds=eff_timeout,
            timeout_message=f"AIS 查询超过 {int(eff_timeout)} 秒超时限制，请缩小时间或区域范围",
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
                f"WITH _matched AS ("
                f"  SELECT mmsi, updatetime, lon, lat, speed, course, status, draught, ship_class "
                f"  FROM {table} WHERE {where} "
                f"  AND lon IS NOT NULL AND lat IS NOT NULL"
                f"), "
                f"_latest AS ("
                f"  SELECT mmsi, "
                f"    round(CAST(lon AS DOUBLE), 5) AS lon, "
                f"    round(CAST(lat AS DOUBLE), 5) AS lat, "
                f"    round(CAST(speed AS DOUBLE), 2) AS speed, "
                f"    round(CAST(course AS DOUBLE), 1) AS course, "
                f"    status, "
                f"    ship_class, "
                f"    updatetime AS report_time "
                f"  FROM _matched "
                f"  QUALIFY row_number() OVER (PARTITION BY mmsi ORDER BY updatetime DESC, lon ASC, lat ASC) = 1"
                f"), "
                f"_agg AS ("
                f"  SELECT mmsi, count(*) AS point_count, "
                f"    min(updatetime) AS first_seen, max(updatetime) AS last_seen, "
                f"    round(CAST(avg(speed) AS DOUBLE), 2) AS avg_speed, "
                f"    round(CAST(max(NULLIF(draught, 0)) AS DOUBLE), 1) AS max_draught "
                f"  FROM _matched GROUP BY mmsi"
                f") "
                f"SELECT a.mmsi, l.ship_class, a.first_seen, a.last_seen, a.avg_speed, "
                f"  a.point_count, l.lon, l.lat, l.speed, l.course, l.status, l.report_time, a.max_draught "
                f"FROM _agg a JOIN _latest l ON a.mmsi = l.mmsi "
                f"ORDER BY a.point_count DESC, a.mmsi LIMIT $limit",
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

    # ------------------------------------------------------------------
    # AIS v2: 覆盖元数据 / 时刻快照与服务端网格聚合 / 单船详情 / 轨迹断线 / 时段框选
    # ------------------------------------------------------------------

    def get_coverage_meta(self, *, dataset: str = "ais_all") -> dict[str, Any]:
        """返回 AIS 数据集真实时间范围、空间覆盖边界、有效船型及航行状态（带内存缓存）。"""
        with self._lock:
            if dataset == "ais_all" and self._coverage_meta_cache is not None:
                return copy.deepcopy(self._coverage_meta_cache)
        with self._readonly_conn() as (conn, datasets):
            table = self._pick_dataset(dataset, datasets).name
            s = exec_duckdb(
                conn,
                f"SELECT min(updatetime) AS min_time, max(updatetime) AS max_time, "
                f"min(lon) AS min_lon, max(lon) AS max_lon, "
                f"min(lat) AS min_lat, max(lat) AS max_lat, "
                f"count(*) AS row_count, count(DISTINCT mmsi) AS vessel_count "
                f"FROM {table} WHERE lon BETWEEN -180 AND 180 AND lat BETWEEN -90 AND 90",
            )[0]
            ship_types = [
                str(r["ship_class"])
                for r in exec_duckdb(
                    conn,
                    f"SELECT DISTINCT ship_class FROM {table} "
                    "WHERE ship_class IS NOT NULL AND trim(CAST(ship_class AS VARCHAR)) <> '' "
                    "ORDER BY ship_class LIMIT 30",
                )
            ]
            statuses = [
                str(r["status"])
                for r in exec_duckdb(
                    conn,
                    f"SELECT status FROM {table} "
                    "WHERE status IS NOT NULL AND trim(CAST(status AS VARCHAR)) <> '' "
                    "GROUP BY status ORDER BY count(*) DESC, status LIMIT 30",
                )
            ]
        bbox = (
            [
                round(float(s["min_lon"]), 4),
                round(float(s["min_lat"]), 4),
                round(float(s["max_lon"]), 4),
                round(float(s["max_lat"]), 4),
            ]
            if s["min_lon"] is not None and s["max_lon"] is not None and s["min_lat"] is not None and s["max_lat"] is not None
            else None
        )
        result = {
            "dataset": dataset,
            "engine": AIS_ENGINE,
            "timezone": "UTC",
            "row_count": int(s["row_count"] or 0),
            "vessel_count": int(s["vessel_count"] or 0),
            "time_range": {"min_time": s["min_time"], "max_time": s["max_time"]},
            "bbox": bbox,
            "ship_types": ship_types,
            "statuses": statuses,
        }
        if dataset == "ais_all":
            with self._lock:
                self._coverage_meta_cache = result
        return copy.deepcopy(result)

    def _load_full_sea_snapshot(
        self,
        at_dt: datetime,
        *,
        dataset: str = "ais_all",
        max_age_min: int = 15,
    ) -> list[dict[str, Any]]:
        """加载并 LRU 缓存某一 UTC 时刻全海域各船最近一条真实 AIS 船位（绝不使用未来点或历史均值）。"""
        at_key = at_dt.isoformat(sep=" ")
        cache_key = (dataset, at_key, int(max_age_min))
        with self._snapshot_lock:
            cached = self._snapshot_cache.get(cache_key)
            if cached is not None:
                self._snapshot_cache.move_to_end(cache_key)
                return cached

        window_start = at_dt - timedelta(minutes=max_age_min)
        params = {
            "window_start": window_start.isoformat(sep=" "),
            "at_time": at_key,
        }
        with self._readonly_conn() as (conn, datasets):
            table = self._pick_dataset(dataset, datasets).name
            # 严格按单条最新有效位置报文取值，绝不跨时刻用 arg_max 混入旧航速/旧航向
            rows = exec_duckdb(
                conn,
                f"SELECT mmsi, "
                f"round(CAST(lon AS DOUBLE), 5) AS lon, "
                f"round(CAST(lat AS DOUBLE), 5) AS lat, "
                f"round(CAST(speed AS DOUBLE), 2) AS speed, "
                f"round(CAST(course AS DOUBLE), 1) AS course, "
                f"status, "
                f"round(CAST(draught AS DOUBLE), 1) AS draught, "
                f"destination, "
                f"ship_class, "
                f"matched_port, "
                f"port_event, "
                f"updatetime AS report_time "
                f"FROM {table} "
                f"WHERE updatetime > CAST($window_start AS TIMESTAMP) "
                f"AND updatetime <= CAST($at_time AS TIMESTAMP) "
                f"AND lon IS NOT NULL AND lat IS NOT NULL "
                f"AND lon BETWEEN -180 AND 180 AND lat BETWEEN -90 AND 90 "
                f"QUALIFY row_number() OVER (PARTITION BY mmsi ORDER BY updatetime DESC, lon ASC, lat ASC) = 1",
                params,
            )

        for row in rows:
            rep_dt = _parse_iso_dt(row.get("report_time"))
            row["age_sec"] = int(max(0.0, (at_dt - rep_dt).total_seconds())) if rep_dt else None
            # 统一将 0 或负数吃水标注为 None（AIS 报文 0 代表缺失/未报告），保留原始合法正值
            if row.get("draught") is not None and float(row["draught"]) <= 0:
                row["draught"] = None

        with self._snapshot_lock:
            self._snapshot_cache[cache_key] = rows
            self._snapshot_cache.move_to_end(cache_key)
            while len(self._snapshot_cache) > SNAPSHOT_CACHE_SIZE:
                self._snapshot_cache.popitem(last=False)
        return rows

    def load_moment_vessels(
        self,
        at_dt: datetime,
        *,
        dataset: str = "ais_all",
        max_age_min: int = 15,
    ) -> list[dict[str, Any]]:
        """对外暴露同口径的全海域单时刻真实船位快照（供台风当前帧选船复用，含 LRU 缓存）。"""
        return self._load_full_sea_snapshot(at_dt, dataset=dataset, max_age_min=max_age_min)

    @staticmethod
    def _resolve_at_dt(at_time: str | None, t_range: dict[str, Any]) -> datetime:
        if at_time:
            at_dt = parse_utc_timestamp(at_time, "at_time")
            if at_dt is None:
                raise ValueError("at_time 无效")
            return at_dt
        at_dt = _parse_iso_dt(t_range.get("max_time"))
        if at_dt is None:
            raise ValueError("AIS 数据集中没有有效时间记录")
        return at_dt

    def query_vessel_snapshot(
        self,
        *,
        at_time: str | None = None,
        max_age_min: int = 15,
        min_lon: float | None = None,
        min_lat: float | None = None,
        max_lon: float | None = None,
        max_lat: float | None = None,
        polygon: Sequence[Sequence[float]] | None = None,
        circle: Sequence[float] | None = None,
        ship_types: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        min_speed: float | None = None,
        max_speed: float | None = None,
        include_missing_speed: bool = False,
        min_draught: float | None = None,
        max_draught: float | None = None,
        include_missing_draught: bool = False,
        mmsi_query: str | None = None,
        zoom: float = 6.0,
        render_mode: str = "auto",
        sort_by: str = "speed_desc",
        page: int = 1,
        page_size: int = 25,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """按 UTC 时刻查询视野内船舶真实船位快照：支持服务端网格聚合、全量多条件筛选与精确分页。"""
        if not 1 <= max_age_min <= 240:
            raise ValueError("max_age_min 必须在 1 到 240 分钟之间")
        if not 1 <= page_size <= 200:
            raise ValueError("page_size 必须在 1 到 200 之间")
        page = max(1, int(page))

        meta = self.get_coverage_meta(dataset=dataset)
        data_bbox = meta.get("bbox")
        t_range = meta.get("time_range") or {}
        at_dt = self._resolve_at_dt(at_time, t_range)

        norm_poly_pair = _normalize_polygon(polygon) if polygon else None
        norm_poly = norm_poly_pair[0] if norm_poly_pair else None
        norm_circle = _normalize_circle(circle) if (circle is not None and norm_poly is None) else None

        bbox: tuple[float, float, float, float] | None = None
        if norm_poly_pair is not None:
            bbox = norm_poly_pair[1]
        elif norm_circle is not None:
            bbox = norm_circle[3]
        elif any(v is not None for v in (min_lon, min_lat, max_lon, max_lat)):
            if min_lon is None or min_lat is None or max_lon is None or max_lat is None:
                raise ValueError("min_lon/min_lat/max_lon/max_lat 必须同时提供或同时省略")
            lo_lon, lo_lat = float(min_lon), float(min_lat)
            hi_lon, hi_lat = float(max_lon), float(max_lat)
            if not (-180 <= lo_lon < hi_lon <= 180 and -90 <= lo_lat < hi_lat <= 90):
                raise ValueError("经纬度边界框不合法（需满足 min < max 且在有效经纬度范围内）")
            bbox = (lo_lon, lo_lat, hi_lon, hi_lat)

        coverage_status = "covered"
        if bbox is not None and data_bbox is not None:
            d_tuple = (float(data_bbox[0]), float(data_bbox[1]), float(data_bbox[2]), float(data_bbox[3]))
            if not _bboxes_intersect(bbox, d_tuple):
                coverage_status = "outside_coverage"

        min_dt = _parse_iso_dt(t_range.get("min_time"))
        max_dt = _parse_iso_dt(t_range.get("max_time"))
        time_status = "in_range"
        if min_dt and at_dt < min_dt:
            time_status = "outside_time_range"
        elif max_dt and at_dt > max_dt + timedelta(minutes=max_age_min):
            time_status = "outside_time_range"

        all_ships = self._load_full_sea_snapshot(at_dt, dataset=dataset, max_age_min=max_age_min)

        ship_types_lower = {s.strip().lower() for s in ship_types if s and s.strip()} if ship_types else None
        if ship_types_lower is not None and not ship_types_lower:
            ship_types_lower = None
        statuses_set = {s.strip() for s in statuses if s and s.strip()} if statuses else None
        if statuses_set is not None and not statuses_set:
            statuses_set = None
        mmsi_clean = (mmsi_query or "").strip() or None

        in_bbox_unfiltered = 0
        missing_draught_in_view = 0
        missing_speed_in_view = 0
        sea_filtered_count = 0
        matched: list[dict[str, Any]] = []

        for v in all_ships:
            in_view = True
            if bbox is not None:
                lon, lat = v.get("lon"), v.get("lat")
                in_view = lon is not None and lat is not None and bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]
                if in_view and norm_poly is not None:
                    in_view = _point_in_polygon(float(lon), float(lat), norm_poly)
                elif in_view and norm_circle is not None:
                    in_view = _haversine_nm(norm_circle[0], norm_circle[1], float(lon), float(lat)) <= norm_circle[2]
            if in_view:
                in_bbox_unfiltered += 1
                if v.get("draught") is None:
                    missing_draught_in_view += 1
                if v.get("speed") is None:
                    missing_speed_in_view += 1

            if _filter_snapshot_vessel(
                v,
                bbox=None,
                ship_types_lower=ship_types_lower,
                statuses_set=statuses_set,
                min_speed=min_speed,
                max_speed=max_speed,
                include_missing_speed=include_missing_speed,
                min_draught=min_draught,
                max_draught=max_draught,
                include_missing_draught=include_missing_draught,
                mmsi_query=mmsi_clean,
            ):
                sea_filtered_count += 1
                if in_view:
                    matched.append(v)

        ship_type_counts: dict[str, int] = {}
        status_counts: dict[str, int] = {}
        for v in matched:
            sc = str(v.get("ship_class") or "").strip() or "Unknown"
            ship_type_counts[sc] = ship_type_counts.get(sc, 0) + 1
            st = str(v.get("status") or "").strip() or "未知"
            status_counts[st] = status_counts.get(st, 0) + 1

        def _num_or(row: dict[str, Any], key: str, fallback: float) -> float:
            val = row.get(key)
            return float(val) if val is not None else fallback

        if sort_by == "draught_desc":
            matched.sort(key=lambda r: (-_num_or(r, "draught", -1.0), int(r["mmsi"])))
        elif sort_by == "age_asc":
            matched.sort(key=lambda r: (_num_or(r, "age_sec", 1e9), int(r["mmsi"])))
        elif sort_by == "mmsi_asc":
            matched.sort(key=lambda r: int(r["mmsi"]))
        else:
            matched.sort(key=lambda r: (-_num_or(r, "speed", -1.0), int(r["mmsi"])))

        total_in_view = len(matched)
        total_pages = max(1, math.ceil(total_in_view / page_size))
        eff_page = min(page, total_pages)
        start_idx = (eff_page - 1) * page_size
        list_items = matched[start_idx : start_idx + page_size]

        mode_clean = (render_mode or "auto").strip().lower()
        use_clusters = (
            mode_clean == "clusters"
            or (mode_clean == "auto" and (zoom < 9.5 or (zoom < 10.5 and total_in_view > 500)))
        )

        if use_clusters:
            clusters = _build_grid_clusters(matched, zoom)
            vessels_payload: list[dict[str, Any]] = []
            render_truncated = False
            actual_mode = "clusters"
        else:
            clusters = []
            render_truncated = total_in_view > MAX_RENDER_VESSELS
            vessels_payload = matched[:MAX_RENDER_VESSELS]
            actual_mode = "vessels"

        return {
            "dataset": dataset,
            "timezone": "UTC",
            "at_time": at_dt.isoformat(sep=" "),
            "max_age_min": int(max_age_min),
            "bbox": list(bbox) if bbox is not None else data_bbox,
            "dataset_bbox": data_bbox,
            "coverage_status": coverage_status,
            "time_status": time_status,
            "render_mode": actual_mode,
            "render_truncated": render_truncated,
            "total_in_view": total_in_view,
            "in_view_unfiltered": in_bbox_unfiltered,
            "total_sea_wide": sea_filtered_count,
            "sea_wide_unfiltered": len(all_ships),
            "missing_draught_in_view": missing_draught_in_view,
            "missing_speed_in_view": missing_speed_in_view,
            "ship_type_counts": ship_type_counts,
            "status_counts": status_counts,
            "clusters": clusters,
            "vessels": vessels_payload,
            "page": eff_page,
            "page_size": page_size,
            "total_pages": total_pages,
            "list_items": list_items,
        }

    def get_vessel_detail(
        self,
        mmsi: int,
        *,
        at_time: str | None = None,
        max_age_min: int = 15,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """查询单船完整档案、当前时刻真实状态（绝不用未来点填充）及有记录日期与最近时刻提示。"""
        mmsi_int = int(mmsi)
        if mmsi_int <= 0:
            raise ValueError("mmsi 必须为正整数")
        if not 1 <= max_age_min <= 240:
            raise ValueError("max_age_min 必须在 1 到 240 分钟之间")

        meta = self.get_coverage_meta(dataset=dataset)
        at_dt = self._resolve_at_dt(at_time, meta.get("time_range") or {})

        at_key = at_dt.isoformat(sep=" ")
        window_start = (at_dt - timedelta(minutes=max_age_min)).isoformat(sep=" ")

        with self._readonly_conn() as (conn, datasets):
            table = self._pick_dataset(dataset, datasets).name
            summary_row = exec_duckdb(
                conn,
                f"SELECT count(*) AS total_points, "
                f"min(updatetime) AS first_seen, max(updatetime) AS last_seen, "
                f"arg_max(ship_class, updatetime) AS ship_class, "
                f"round(CAST(avg(NULLIF(draught, 0)) AS DOUBLE), 2) AS avg_draught, "
                f"round(CAST(avg(speed) AS DOUBLE), 2) AS avg_speed, round(CAST(max(speed) AS DOUBLE), 2) AS max_speed, "
                f"arg_max(destination, updatetime) AS latest_destination, "
                f"arg_max(matched_port, updatetime) AS latest_port "
                f"FROM {table} WHERE mmsi = $mmsi",
                {"mmsi": mmsi_int},
            )[0]

            total_points = int(summary_row.get("total_points") or 0)
            if total_points == 0:
                return {
                    "dataset": dataset,
                    "timezone": "UTC",
                    "mmsi": str(mmsi_int),
                    "found": False,
                    "at_time": at_key,
                    "present_at_time": False,
                    "at_time_state": None,
                    "summary": None,
                    "available_dates": [],
                    "nearest_report_time": None,
                    "nearest_hint": None,
                }

            dates_rows = exec_duckdb(
                conn,
                f"SELECT DISTINCT strftime(updatetime, '%Y-%m-%d') AS d "
                f"FROM {table} WHERE mmsi = $mmsi ORDER BY d",
                {"mmsi": mmsi_int},
            )
            available_dates = [str(r["d"]) for r in dates_rows if r.get("d")]

            # 严格只取 <= at_time 且在窗口内的最新真实点
            snap_rows = exec_duckdb(
                conn,
                f"SELECT {_TRACK_SELECT}, updatetime AS report_time "
                f"FROM {table} "
                f"WHERE mmsi = $mmsi "
                f"AND updatetime > CAST($window_start AS TIMESTAMP) "
                f"AND updatetime <= CAST($at_time AS TIMESTAMP) "
                f"ORDER BY updatetime DESC LIMIT 1",
                {"mmsi": mmsi_int, "window_start": window_start, "at_time": at_key},
            )

            at_time_state: dict[str, Any] | None = None
            nearest_hint: dict[str, Any] | None = None
            nearest_report_time: str | None = None

            if snap_rows:
                row = snap_rows[0]
                if row.get("draught") is not None and float(row["draught"]) <= 0:
                    row["draught"] = None
                rep_dt = _parse_iso_dt(row.get("report_time"))
                row["age_sec"] = int(max(0.0, (at_dt - rep_dt).total_seconds())) if rep_dt else None
                at_time_state = row
                nearest_report_time = str(row["report_time"])
            else:
                before_rows = exec_duckdb(
                    conn,
                    f"SELECT updatetime AS report_time, round(CAST(lon AS DOUBLE), 5) AS lon, round(CAST(lat AS DOUBLE), 5) AS lat "
                    f"FROM {table} WHERE mmsi = $mmsi AND updatetime <= CAST($at_time AS TIMESTAMP) "
                    f"ORDER BY updatetime DESC LIMIT 1",
                    {"mmsi": mmsi_int, "at_time": at_key},
                )
                after_rows = exec_duckdb(
                    conn,
                    f"SELECT updatetime AS report_time, round(CAST(lon AS DOUBLE), 5) AS lon, round(CAST(lat AS DOUBLE), 5) AS lat "
                    f"FROM {table} WHERE mmsi = $mmsi AND updatetime > CAST($at_time AS TIMESTAMP) "
                    f"ORDER BY updatetime ASC LIMIT 1",
                    {"mmsi": mmsi_int, "at_time": at_key},
                )
                candidates: list[tuple[float, str, dict[str, Any]]] = []
                for direction, rows in (("before", before_rows), ("after", after_rows)):
                    if rows:
                        rdt = _parse_iso_dt(rows[0].get("report_time"))
                        if rdt is not None:
                            candidates.append((abs((rdt - at_dt).total_seconds()), direction, rows[0]))
                if candidates:
                    candidates.sort(key=lambda item: item[0])
                    delta_sec, direction, chosen = candidates[0]
                    nearest_report_time = str(chosen["report_time"])
                    nearest_hint = {
                        "report_time": nearest_report_time,
                        "direction": direction,
                        "delta_sec": int(delta_sec),
                        "lon": chosen.get("lon"),
                        "lat": chosen.get("lat"),
                    }

        return {
            "dataset": dataset,
            "timezone": "UTC",
            "mmsi": str(mmsi_int),
            "found": True,
            "at_time": at_key,
            "max_age_min": int(max_age_min),
            "present_at_time": at_time_state is not None,
            "at_time_state": at_time_state,
            "summary": summary_row,
            "available_dates": available_dates,
            "nearest_report_time": nearest_report_time,
            "nearest_hint": nearest_hint,
        }

    def get_vessel_track_v2(
        self,
        mmsi: int,
        *,
        dataset: str = "ais_all",
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 500,
        gap_minutes: float = 30.0,
        downsample: bool = True,
    ) -> dict[str, Any]:
        """查询单船 UTC 时间窗轨迹：自动识别真实断线区间（>gap_minutes）、按段保真抽样并计算航程与航速统计。
        传 downsample=False 时返回原始完整有序报文（上限 20 万行），供沿途气象与暴露指标全量精确计算。"""
        mmsi_int = int(mmsi)
        if mmsi_int <= 0:
            raise ValueError("mmsi 必须为正整数")
        if downsample:
            limit = _check_limit(limit, MAX_TRACK_V2_POINTS)
        if gap_minutes < 1.0:
            raise ValueError("gap_minutes 必须 >= 1")

        params: dict[str, Any] = {"mmsi": mmsi_int}
        where = _build_where(["mmsi = $mmsi"], params, start_time=start_time, end_time=end_time)

        with self._readonly_conn() as (conn, datasets):
            table = self._pick_dataset(dataset, datasets).name
            summary = exec_duckdb(conn, f"SELECT {_SUMMARY_SELECT} FROM {table} WHERE {where}", params)
            total = sum(int(r.get("total_points") or 0) for r in summary)
            if total == 0:
                return {
                    "dataset": dataset,
                    "timezone": "UTC",
                    "mmsi": str(mmsi_int),
                    "start_time": start_time,
                    "end_time": end_time,
                    "total_points": 0,
                    "sampled_points": 0,
                    "sampled": False,
                    "gap_minutes": gap_minutes,
                    "gap_count": 0,
                    "gaps": [],
                    "segment_count": 0,
                    "total_distance_nm": 0.0,
                    "speed_stats": {"min": None, "max": None, "avg": None},
                    "summary": [],
                    "points": [],
                }

            max_rows = 200_000 if not downsample else MAX_EXPORT_ROWS
            rows = exec_duckdb(
                conn,
                f"SELECT {_TRACK_SELECT} FROM {table} WHERE {where} "
                f"ORDER BY updatetime ASC, lon ASC, lat ASC LIMIT $max_rows",
                {**params, "max_rows": max_rows},
            )

        # 在全量有序轨迹点上先做真实断线识别与航程/航速统计，避免抽样制造假断线或漏掉真断线
        gap_sec_threshold = float(gap_minutes) * 60.0
        raw_segments: list[list[dict[str, Any]]] = []
        gaps: list[dict[str, Any]] = []
        total_distance_nm = 0.0
        speeds: list[float] = []

        prev_dt: datetime | None = None
        prev_row: dict[str, Any] | None = None
        for row in rows:
            if row.get("draught") is not None and float(row["draught"]) <= 0:
                row["draught"] = None
            if row.get("speed") is not None:
                speeds.append(float(row["speed"]))
            cur_dt = _parse_iso_dt(row.get("updatetime"))
            if not raw_segments:
                raw_segments.append([row])
            elif prev_dt is not None and cur_dt is not None and (cur_dt - prev_dt).total_seconds() > gap_sec_threshold:
                gaps.append({
                    "start_time": prev_row["updatetime"] if prev_row else None,
                    "end_time": row["updatetime"],
                    "duration_min": round((cur_dt - prev_dt).total_seconds() / 60.0, 1),
                    "from_lon": prev_row["lon"] if prev_row else None,
                    "from_lat": prev_row["lat"] if prev_row else None,
                    "to_lon": row["lon"],
                    "to_lat": row["lat"],
                })
                raw_segments.append([row])
            else:
                if (
                    prev_row is not None
                    and prev_row.get("lon") is not None
                    and prev_row.get("lat") is not None
                    and row.get("lon") is not None
                    and row.get("lat") is not None
                ):
                    total_distance_nm += _haversine_nm(
                        float(prev_row["lon"]), float(prev_row["lat"]),
                        float(row["lon"]), float(row["lat"]),
                    )
                raw_segments[-1].append(row)
            prev_dt = cur_dt
            prev_row = row

        # 按段分配配额抽样（保证每段首尾完整，绝不跨断线拼接）；downsample=False 时原样返回全量有序点
        raw_count = len(rows)
        out_points: list[dict[str, Any]] = []
        if (not downsample) or raw_count <= limit:
            for seg_idx, seg in enumerate(raw_segments):
                for pt in seg:
                    out_points.append({**pt, "segment_id": seg_idx})
        else:
            seg_count = len(raw_segments)
            min_per_seg = 2 if limit >= seg_count * 2 else 1
            remaining_budget = max(0, limit - seg_count * min_per_seg)
            for seg_idx, seg in enumerate(raw_segments):
                extra = round(remaining_budget * (len(seg) / raw_count))
                quota = min(len(seg), min_per_seg + extra)
                idxs = _uniform_sample_indices(len(seg), max(1, quota))
                for idx in idxs:
                    out_points.append({**seg[idx], "segment_id": seg_idx})

        return {
            "dataset": dataset,
            "timezone": "UTC",
            "mmsi": str(mmsi_int),
            "start_time": start_time or (rows[0]["updatetime"] if rows else None),
            "end_time": end_time or (rows[-1]["updatetime"] if rows else None),
            "total_points": total,
            "sampled_points": len(out_points),
            "sampled": len(out_points) < total,
            "gap_minutes": gap_minutes,
            "gap_count": len(gaps),
            "gaps": gaps,
            "segment_count": len(raw_segments),
            "total_distance_nm": round(total_distance_nm, 2),
            "speed_stats": {
                "min": round(min(speeds), 2) if speeds else None,
                "max": round(max(speeds), 2) if speeds else None,
                "avg": round(sum(speeds) / len(speeds), 2) if speeds else None,
            },
            "summary": summary,
            "points": out_points,
        }

    def query_period_area(
        self,
        min_lon: float | None = None,
        max_lon: float | None = None,
        min_lat: float | None = None,
        max_lat: float | None = None,
        *,
        polygon: Sequence[Sequence[float]] | None = None,
        circle: Sequence[float] | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        ship_types: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        min_speed: float | None = None,
        max_speed: float | None = None,
        include_missing_speed: bool = False,
        min_draught: float | None = None,
        max_draught: float | None = None,
        include_missing_draught: bool = False,
        page: int = 1,
        page_size: int = 25,
        dataset: str = "ais_all",
    ) -> dict[str, Any]:
        """查询固定矩形、圆形或多边形区域在 UTC 时段内曾出现过的去重船舶列表（位置取区域内最后一条真实报位，并附航行状态分布与口径说明）。"""
        norm_poly_pair = _normalize_polygon(polygon) if polygon else None
        norm_circle = _normalize_circle(circle) if (circle is not None and norm_poly_pair is None) else None
        if norm_poly_pair is not None:
            norm_poly, (lo_lon, lo_lat, hi_lon, hi_lat) = norm_poly_pair
            shape_name = "polygon"
        elif norm_circle is not None:
            norm_poly = None
            lo_lon, lo_lat, hi_lon, hi_lat = norm_circle[3]
            shape_name = "circle"
        else:
            norm_poly = None
            shape_name = "rectangle"
            if min_lon is None or max_lon is None or min_lat is None or max_lat is None:
                raise ValueError("必须提供合法的矩形经纬度边界、圆形选区或至少 3 个顶点的多边形")
            lo_lon, hi_lon = float(min_lon), float(max_lon)
            lo_lat, hi_lat = float(min_lat), float(max_lat)
            if not (-180 <= lo_lon < hi_lon <= 180 and -90 <= lo_lat < hi_lat <= 90):
                raise ValueError("经纬度边界框不合法（需满足 min < max 且在有效经纬度范围内）")
        if not 1 <= page_size <= 200:
            raise ValueError("page_size 必须在 1 到 200 之间")
        page = max(1, int(page))

        meta = self.get_coverage_meta(dataset=dataset)
        data_bbox = meta.get("bbox")
        coverage_status = "covered"
        if data_bbox is not None:
            d_tuple = (float(data_bbox[0]), float(data_bbox[1]), float(data_bbox[2]), float(data_bbox[3]))
            if not _bboxes_intersect((lo_lon, lo_lat, hi_lon, hi_lat), d_tuple):
                coverage_status = "outside_coverage"

        params: dict[str, Any] = {
            "min_lon": lo_lon,
            "max_lon": hi_lon,
            "min_lat": lo_lat,
            "max_lat": hi_lat,
        }
        conds = ["lon BETWEEN $min_lon AND $max_lon", "lat BETWEEN $min_lat AND $max_lat"]
        if norm_poly is not None:
            conds.append(_build_polygon_sql(norm_poly))
        elif norm_circle is not None:
            conds.append(_build_circle_sql(norm_circle[0], norm_circle[1], norm_circle[2]))
        if ship_types:
            cleaned_types = [s.strip().lower() for s in ship_types if s and s.strip()]
            if cleaned_types:
                if "unknown" in cleaned_types:
                    conds.append(
                        "(list_contains($ship_types, lower(coalesce(nullif(trim(CAST(ship_class AS VARCHAR)), ''), 'unknown'))))"
                    )
                else:
                    conds.append("list_contains($ship_types, lower(ship_class))")
                params["ship_types"] = cleaned_types
        if statuses:
            cleaned_statuses = [s.strip() for s in statuses if s and s.strip()]
            if cleaned_statuses:
                conds.append("list_contains($statuses, status)")
                params["statuses"] = cleaned_statuses
        if min_speed is not None or max_speed is not None:
            spd_parts: list[str] = []
            if min_speed is not None:
                spd_parts.append("speed >= $min_speed")
                params["min_speed"] = float(min_speed)
            if max_speed is not None:
                spd_parts.append("speed <= $max_speed")
                params["max_speed"] = float(max_speed)
            spd_expr = " AND ".join(spd_parts)
            conds.append(f"(({spd_expr}) OR speed IS NULL)" if include_missing_speed else f"(speed IS NOT NULL AND {spd_expr})")
        if min_draught is not None or max_draught is not None:
            dr_parts: list[str] = []
            if min_draught is not None:
                dr_parts.append("draught >= $min_draught")
                params["min_draught"] = float(min_draught)
            if max_draught is not None:
                dr_parts.append("draught <= $max_draught")
                params["max_draught"] = float(max_draught)
            dr_expr = " AND ".join(dr_parts)
            conds.append(
                f"((draught > 0 AND {dr_expr}) OR draught IS NULL OR draught <= 0)"
                if include_missing_draught
                else f"(draught IS NOT NULL AND draught > 0 AND {dr_expr})"
            )

        where = _build_where(conds, params, start_time=start_time, end_time=end_time)

        with self._readonly_conn() as (conn, datasets):
            table = self._pick_dataset(dataset, datasets).name
            # 严格按区域内最后一条真实报文取各字段，绝不跨报文混入旧航速
            rows = exec_duckdb(
                conn,
                f"WITH _matched AS ("
                f"  SELECT mmsi, updatetime, lon, lat, speed, course, status, draught, destination, ship_class "
                f"  FROM {table} WHERE {where}"
                f"), "
                f"_latest AS ("
                f"  SELECT mmsi, "
                f"    ship_class, "
                f"    round(CAST(lon AS DOUBLE), 5) AS lon, "
                f"    round(CAST(lat AS DOUBLE), 5) AS lat, "
                f"    round(CAST(speed AS DOUBLE), 2) AS speed, "
                f"    round(CAST(course AS DOUBLE), 1) AS course, "
                f"    status, "
                f"    CASE WHEN draught IS NOT NULL AND draught > 0 THEN round(CAST(draught AS DOUBLE), 1) ELSE NULL END AS draught, "
                f"    destination "
                f"  FROM _matched "
                f"  QUALIFY row_number() OVER (PARTITION BY mmsi ORDER BY updatetime DESC, lon ASC, lat ASC) = 1"
                f"), "
                f"_agg AS ("
                f"  SELECT mmsi, "
                f"    min(updatetime) AS first_seen, "
                f"    max(updatetime) AS last_seen, "
                f"    round(CAST(avg(speed) AS DOUBLE), 2) AS avg_speed, "
                f"    count(*) AS point_count "
                f"  FROM _matched GROUP BY mmsi"
                f") "
                f"SELECT a.mmsi, l.ship_class, a.first_seen, a.last_seen, "
                f"  l.lon, l.lat, l.speed, l.course, l.status, l.draught, l.destination, "
                f"  a.avg_speed, a.point_count "
                f"FROM _agg a JOIN _latest l ON a.mmsi = l.mmsi "
                f"ORDER BY a.last_seen DESC, a.point_count DESC, a.mmsi ASC",
                params,
            )

        total_vessels = len(rows)
        total_points = sum(int(r.get("point_count") or 0) for r in rows)
        ship_type_counts: dict[str, int] = {}
        status_counts: dict[str, int] = {}
        for r in rows:
            sc = str(r.get("ship_class") or "").strip() or "Unknown"
            ship_type_counts[sc] = ship_type_counts.get(sc, 0) + 1
            st = str(r.get("status") or "").strip() or "未知"
            status_counts[st] = status_counts.get(st, 0) + 1
            r["report_time"] = r.get("last_seen")

        total_pages = max(1, math.ceil(total_vessels / page_size))
        eff_page = min(page, total_pages)
        start_idx = (eff_page - 1) * page_size
        paged = rows[start_idx : start_idx + page_size]

        return {
            "dataset": dataset,
            "timezone": "UTC",
            "mode": "period",
            "shape": shape_name,
            "bbox": [lo_lon, lo_lat, hi_lon, hi_lat],
            "polygon": [[round(p[0], 5), round(p[1], 5)] for p in norm_poly] if norm_poly is not None else None,
            "circle": (
                {"lon": round(norm_circle[0], 5), "lat": round(norm_circle[1], 5), "radius_nm": round(norm_circle[2], 2)}
                if norm_circle is not None
                else None
            ),
            "coverage_status": coverage_status,
            "time_window": {"start_time": start_time, "end_time": end_time},
            "total_vessels": total_vessels,
            "total_points": total_points,
            "ship_type_counts": ship_type_counts,
            "status_counts": status_counts,
            "methodology": "按 MMSI 在选定 UTC 时段及精确边界内去重统计；单船坐标与航行状态取该船在区域内的最后一条真实 AIS 报位（绝不使用平均经纬度）。",
            "page": eff_page,
            "page_size": page_size,
            "total_pages": total_pages,
            "vessels": paged,
        }
