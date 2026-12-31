"""IHO S-100 电子海图只读仓储门面（OpenS100-skia 桥接 S-101 矢量 + h5py 直读 S-102 5m 水深）。

内部实现按职责拆分为 `backends/app/repository/chart/` 子包：
- `constants.py`：共享常量、比例尺优选、数据结构与属性提取；
- `map_layers.py`：S-98 无缝多图幅分层 GeoJSON 导出；
- `compliance.py`：沿航线走廊的 S-102 UKC 剖面与 S-101 法规合规审查。
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
import threading
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from shapely import make_valid
from shapely.geometry import Point, box, shape
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from ..config.settings import (
    DEFAULT_CHART_DATA_DIR,
    DEFAULT_OPENS100_BRIDGE_BIN,
    DEFAULT_OPENS100_FC_PATH,
)
from .chart import (
    _FEATURE_GROUPS,
    _HDF5_LOCK,
    CHART_ENGINE,
    MAX_BBOX_SAMPLES_SIDE,
    NM_TO_M,
    S102_NODATA_ABS,
    _attr_float,
    _attr_int,
    _attr_str,
    _extract_attr_float,
    _extract_feature_name,
    _haversine_m,
    _S101CellIndex,
    _S102GridMeta,
    _safe_float,
    is_transit_prohibited_zone,
    resolve_active_map_cells,
    select_best_scale_cells,
)
from .chart import (
    check_route_compliance as _check_route_compliance_impl,
)
from .chart import (
    export_map_layers as _export_map_layers_impl,
)

logger = logging.getLogger(__name__)

__all__ = [
    "CHART_ENGINE",
    "ChartRepository",
    "is_transit_prohibited_zone",
    "main",
    "select_best_scale_cells",
]


class ChartRepository:
    """面向本地 IHO S-101（OpenS100-skia 桥接）与 S-102（HDF5 5m 水深）的只读电子海图仓储。"""

    def __init__(
        self,
        chart_dir: str | Path = DEFAULT_CHART_DATA_DIR,
        *,
        opens100_bridge_bin: str | Path | None = DEFAULT_OPENS100_BRIDGE_BIN,
        opens100_fc_path: str | Path | None = DEFAULT_OPENS100_FC_PATH,
    ) -> None:
        self._chart_dir = Path(chart_dir).expanduser()
        self._bridge_bin = Path(opens100_bridge_bin).expanduser() if opens100_bridge_bin else None
        self._fc_path = Path(opens100_fc_path).expanduser() if opens100_fc_path else None
        self._cache_lock = threading.Lock()
        self._s101_cache: dict[str, _S101CellIndex] = {}
        self._s102_meta_cache: dict[Path, tuple[float, _S102GridMeta]] = {}
        self._map_layers_cache: tuple[tuple[tuple[str, float], ...], dict[str, Any]] | None = None

    @property
    def s101_dir(self) -> Path:
        return self._chart_dir / "s101"

    @property
    def s102_dir(self) -> Path:
        return self._chart_dir / "s102"

    @property
    def processed_dir(self) -> Path:
        return self._chart_dir / "processed"

    def bridge_ready(self) -> bool:
        return bool(
            self._bridge_bin
            and self._bridge_bin.is_file()
            and self._fc_path
            and self._fc_path.is_file()
        )

    def _discover_s101_raw(self) -> list[Path]:
        if not self.s101_dir.is_dir():
            return []
        return sorted(p for p in self.s101_dir.iterdir() if p.is_file() and p.suffix == ".000")

    def _discover_s102_files(self) -> list[Path]:
        if not self.s102_dir.is_dir():
            return []
        seen: dict[str, Path] = {}
        for p in self.s102_dir.iterdir():
            if p.is_file() and p.suffix.lower() == ".h5":
                seen[str(p.resolve()).lower()] = p
        return sorted(seen.values(), key=lambda x: x.name.lower())

    def _discover_s101_geojson(self) -> list[Path]:
        if not self.processed_dir.is_dir():
            return []
        return sorted(
            p for p in self.processed_dir.iterdir() if p.is_file() and p.suffix.lower() == ".geojson"
        )

    def _export_single_s101(self, raw_path: Path, out_path: Path) -> dict[str, Any]:
        if not self.bridge_ready():
            raise FileNotFoundError(
                f"OpenS100-skia 桥接程序或要素目录未就绪：bridge={self._bridge_bin}, fc={self._fc_path}"
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(self._bridge_bin), "export-s101", str(self._fc_path), str(raw_path), "-"]
        proc = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
        if proc.returncode != 0:
            err_bytes = proc.stderr or proc.stdout
            detail = err_bytes.decode("utf-8", errors="replace").strip() if err_bytes else f"exit={proc.returncode}"
            raise RuntimeError(f"OpenS100-skia 导出 {raw_path.name} 失败：{detail[:300]}")
        payload_text = proc.stdout.decode("utf-8")
        parsed = json.loads(payload_text)
        tmp_path = out_path.with_suffix(".geojson.tmp")
        tmp_path.write_text(payload_text, encoding="utf-8")
        tmp_path.replace(out_path)
        meta = dict(parsed.get("metadata") or {})
        return {
            "ok": True,
            "cell_id": meta.get("cell_id", raw_path.stem),
            "product_id": meta.get("product_id", "S-101"),
            "bounds": meta.get("bounds"),
            "exported_features": meta.get("exported_features", len(parsed.get("features") or [])),
            "unique_feature_types": len(meta.get("feature_type_counts") or {}),
            "output": str(out_path),
        }

    def build_s101_cache(self, *, force: bool = False) -> dict[str, Any]:
        """调用 OpenS100-skia 无头桥接程序将 s101/*.000 导出为空间索引 GeoJSON 缓存。"""
        raw_files = self._discover_s101_raw()
        built: list[dict[str, Any]] = []
        skipped: list[str] = []
        errors: list[dict[str, str]] = []
        for raw in raw_files:
            out = self.processed_dir / f"{raw.stem}.geojson"
            if not force and out.is_file() and out.stat().st_mtime >= raw.stat().st_mtime:
                skipped.append(raw.stem)
                continue
            try:
                built.append(self._export_single_s101(raw, out))
            except Exception as exc:  # noqa: BLE001
                logger.warning("S-101 导出失败 %s: %s", raw.name, exc)
                errors.append({"cell_id": raw.stem, "error": str(exc)})
        with self._cache_lock:
            self._s101_cache.clear()
            self._map_layers_cache = None
        return {
            "ok": not errors,
            "engine": CHART_ENGINE,
            "bridge_bin": str(self._bridge_bin) if self._bridge_bin else None,
            "fc_path": str(self._fc_path) if self._fc_path else None,
            "raw_count": len(raw_files),
            "built": built,
            "skipped": skipped,
            "errors": errors,
        }

    def _ensure_s101_loaded(self) -> list[_S101CellIndex]:
        raw_files = self._discover_s101_raw()
        if raw_files and self.bridge_ready():
            needs_build = any(
                not (self.processed_dir / f"{r.stem}.geojson").is_file()
                or (self.processed_dir / f"{r.stem}.geojson").stat().st_mtime < r.stat().st_mtime
                for r in raw_files
            )
            if needs_build:
                self.build_s101_cache(force=False)

        geojson_files = self._discover_s101_geojson()
        loaded: list[_S101CellIndex] = []
        with self._cache_lock:
            active_ids: set[str] = set()
            for gj_path in geojson_files:
                cell_id = gj_path.stem
                active_ids.add(cell_id)
                mtime = gj_path.stat().st_mtime
                cached = self._s101_cache.get(cell_id)
                if cached is not None and cached.cache_mtime == mtime:
                    loaded.append(cached)
                    continue
                payload = json.loads(gj_path.read_text(encoding="utf-8"))
                meta = dict(payload.get("metadata") or {})
                meta.setdefault("cell_id", cell_id)
                records: list[dict[str, Any]] = []
                geoms: list[BaseGeometry] = []
                for feat in payload.get("features") or []:
                    geom_raw = feat.get("geometry")
                    if not geom_raw:
                        continue
                    try:
                        geom = shape(geom_raw)
                        if not geom.is_valid:
                            geom = make_valid(geom)
                    except Exception:
                        continue
                    if geom.is_empty:
                        continue
                    props = dict(feat.get("properties") or {})
                    records.append(
                        {
                            "id": feat.get("id") or f"{cell_id}:{props.get('rcid')}",
                            "cell_id": props.get("cell_id") or cell_id,
                            "rcid": props.get("rcid"),
                            "feature_code": str(props.get("feature_code") or "Unknown"),
                            "geometry_type": str(props.get("geometry_type") or geom.geom_type),
                            "attributes": dict(props.get("attributes") or {}),
                            "sounding_count": props.get("sounding_count"),
                            "sounding_min_m": props.get("sounding_min_m"),
                            "sounding_max_m": props.get("sounding_max_m"),
                        }
                    )
                    geoms.append(geom)
                idx = _S101CellIndex(
                    cell_id=cell_id,
                    cache_path=gj_path,
                    cache_mtime=mtime,
                    metadata=meta,
                    records=records,
                    geometries=geoms,
                    tree=STRtree(geoms),
                )
                self._s101_cache[cell_id] = idx
                loaded.append(idx)
            for stale in set(self._s101_cache) - active_ids:
                self._s101_cache.pop(stale, None)
        return loaded

    def _load_s102_metas(self) -> list[_S102GridMeta]:
        metas: list[_S102GridMeta] = []
        for h5_path in self._discover_s102_files():
            mtime = h5_path.stat().st_mtime
            cached = self._s102_meta_cache.get(h5_path)
            if cached is not None and cached[0] == mtime:
                metas.append(cached[1])
                continue
            with _HDF5_LOCK, h5py.File(h5_path, "r") as f:
                product_spec = _attr_str(f.attrs.get("productSpecification", "INT.IHO.S-102"))
                issue_date = _attr_str(f.attrs.get("issueDate", ""))
                bathy_root = f["BathymetryCoverage"]
                inst_name = sorted(k for k in bathy_root.keys() if k.startswith("BathymetryCoverage"))[0]
                inst = bathy_root[inst_name]
                grp_name = sorted(k for k in inst.keys() if k.startswith("Group_"))[0]
                grp = inst[grp_name]
                vals_ds = grp["values"]
                origin_lon = _attr_float(inst.attrs["gridOriginLongitude"])
                origin_lat = _attr_float(inst.attrs["gridOriginLatitude"])
                spacing_lon = _attr_float(inst.attrs["gridSpacingLongitudinal"])
                spacing_lat = _attr_float(inst.attrs["gridSpacingLatitudinal"])
                cols = _attr_int(inst.attrs.get("numPointsLongitudinal", vals_ds.shape[1]))
                rows = _attr_int(inst.attrs.get("numPointsLatitudinal", vals_ds.shape[0]))
                end_lon = origin_lon + (cols - 1) * spacing_lon
                end_lat = origin_lat + (rows - 1) * spacing_lat
                min_d = _safe_float(grp.attrs.get("minimumDepth"), digits=2)
                max_d = _safe_float(grp.attrs.get("maximumDepth"), digits=2)
                if min_d is not None and abs(min_d) >= S102_NODATA_ABS:
                    min_d = None
                if max_d is not None and abs(max_d) >= S102_NODATA_ABS:
                    max_d = None
                meta = _S102GridMeta(
                    path=h5_path,
                    dataset_id=h5_path.stem,
                    product_spec=product_spec,
                    issue_date=issue_date,
                    group_path=f"BathymetryCoverage/{inst_name}/{grp_name}/values",
                    origin_lon=origin_lon,
                    origin_lat=origin_lat,
                    spacing_lon=spacing_lon,
                    spacing_lat=spacing_lat,
                    cols=cols,
                    rows=rows,
                    min_lon=min(origin_lon, end_lon),
                    max_lon=max(origin_lon, end_lon),
                    min_lat=min(origin_lat, end_lat),
                    max_lat=max(origin_lat, end_lat),
                    min_depth_m=min_d,
                    max_depth_m=max_d,
                )
            self._s102_meta_cache[h5_path] = (mtime, meta)
            metas.append(meta)
        return metas

    def export_map_layers(self, *, simplify_tol: float = 0.00008) -> dict[str, Any]:
        """导出面向前端 MapLibre GL 渲染的无缝分层 S-101 GeoJSON。"""
        cells = self._ensure_s101_loaded()
        metas = self._load_s102_metas()
        active_cells, focus_bounds, clip_box = resolve_active_map_cells(cells, metas)
        cache_key = tuple((c.cell_id, c.cache_mtime) for c in active_cells)
        with self._cache_lock:
            if self._map_layers_cache is not None and self._map_layers_cache[0] == cache_key:
                return self._map_layers_cache[1]
        payload = _export_map_layers_impl(active_cells, metas, focus_bounds, clip_box, simplify_tol=simplify_tol)
        with self._cache_lock:
            self._map_layers_cache = (cache_key, payload)
        return payload

    def list_chart_datasets(self) -> dict[str, Any]:
        """列出所有已挂载的 S-101 矢量海图图幅与 S-102 高精度水深网格。"""
        s101_cells = self._ensure_s101_loaded()
        s102_metas = self._load_s102_metas()
        s101_list = []
        for cell in s101_cells:
            counts = dict(cell.metadata.get("feature_type_counts") or {})
            top_types = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
            bounds_raw = cell.metadata.get("bounds") or []
            bounds = (
                {
                    "min_lon": bounds_raw[0],
                    "min_lat": bounds_raw[1],
                    "max_lon": bounds_raw[2],
                    "max_lat": bounds_raw[3],
                }
                if len(bounds_raw) == 4
                else None
            )
            s101_list.append(
                {
                    "cell_id": cell.cell_id,
                    "product_id": cell.metadata.get("product_id", "S-101"),
                    "dataset_title": cell.metadata.get("dataset_title", ""),
                    "edition": cell.metadata.get("edition", ""),
                    "reference_date": cell.metadata.get("reference_date", ""),
                    "bounds": bounds,
                    "exported_features": len(cell.records),
                    "unique_feature_types": len(counts),
                    "top_feature_types": dict(top_types),
                }
            )
        return {
            "engine": CHART_ENGINE,
            "chart_dir": str(self._chart_dir),
            "opens100_bridge_ready": self.bridge_ready(),
            "s101_count": len(s101_list),
            "s101_cells": s101_list,
            "s102_count": len(s102_metas),
            "s102_grids": [m.to_summary() for m in s102_metas],
            "available_feature_groups": {k: sorted(v) for k, v in _FEATURE_GROUPS.items()},
        }

    def _sample_s102_points(
        self,
        meta: _S102GridMeta,
        coords: list[tuple[float, float]],
    ) -> tuple[list[float | None], list[float | None]]:
        """批量在单个 S-102 网格中 O(1) 索引查询一批 (lat, lon) 的精确水深与不确定度。"""
        depths: list[float | None] = [None] * len(coords)
        uncerts: list[float | None] = [None] * len(coords)
        indexed: list[tuple[int, int, int]] = []
        for idx, (lat, lon) in enumerate(coords):
            if not meta.contains(lat, lon):
                continue
            col = round((lon - meta.origin_lon) / meta.spacing_lon)
            row = round((lat - meta.origin_lat) / meta.spacing_lat)
            if 0 <= row < meta.rows and 0 <= col < meta.cols:
                indexed.append((idx, row, col))
        if not indexed:
            return depths, uncerts
        with _HDF5_LOCK, h5py.File(meta.path, "r") as f:
            ds = f[meta.group_path]
            for idx, row, col in indexed:
                cell = ds[row, col]
                d_val = float(cell["depth"])
                u_val = float(cell["uncertainty"])
                if not math.isnan(d_val) and not math.isinf(d_val) and abs(d_val) < S102_NODATA_ABS:
                    depths[idx] = round(d_val, 3)
                if not math.isnan(u_val) and not math.isinf(u_val) and abs(u_val) < S102_NODATA_ABS:
                    uncerts[idx] = round(u_val, 3)
        return depths, uncerts

    def _query_s101_depth_fallback(
        self,
        lat: float,
        lon: float,
        *,
        search_radius_nm: float = 0.15,
    ) -> dict[str, Any] | None:
        """当 S-102 在某点为 NoData 或超出范围时，按 S-98 比例尺优先回退查询 S-101 DepthArea/DredgedArea 与邻近 Sounding。"""
        cells = self._ensure_s101_loaded()
        if not cells:
            return None
        dlat = (search_radius_nm * NM_TO_M) / 111_320.0
        dlon = dlat / max(0.1, math.cos(math.radians(lat)))
        active_cells = select_best_scale_cells(cells, lon - dlon, lat - dlat, lon + dlon, lat + dlat)
        if not active_cells:
            return None

        pt = Point(lon, lat)
        search_box = box(lon - dlon, lat - dlat, lon + dlon, lat + dlat)
        max_dist_m = search_radius_nm * NM_TO_M

        band_match: tuple[int, str, str, float | None, float | None] | None = None
        on_land = False
        nearest_sounding: tuple[float, float, str] | None = None  # (dist_m, depth_m, cell_id)
        nearby_min_sounding: float | None = None

        for cell_rank, cell in enumerate(active_cells):
            for idx_raw in cell.tree.query(pt, predicate="intersects"):
                idx = int(idx_raw)
                rec = cell.records[idx]
                fcode = rec["feature_code"]
                geom = cell.geometries[idx]
                if not geom.covers(pt):
                    continue
                if fcode in {"DepthArea", "DredgedArea"}:
                    attrs = rec["attributes"]
                    d_min = _extract_attr_float(attrs, "depthRangeMinimumValue", "valueOfSounding")
                    d_max = _extract_attr_float(attrs, "depthRangeMaximumValue")
                    # 优先选择更高比例尺图幅；同图幅优先 DredgedArea
                    priority = cell_rank * 2 + (0 if fcode == "DredgedArea" else 1)
                    if band_match is None or priority < band_match[0]:
                        band_match = (priority, cell.cell_id, fcode, d_min, d_max)
                elif fcode == "LandArea":
                    on_land = True

            for idx_raw in cell.tree.query(search_box, predicate="intersects"):
                idx = int(idx_raw)
                rec = cell.records[idx]
                if rec["feature_code"] != "Sounding":
                    continue
                geom = cell.geometries[idx]
                pts_to_check: list[tuple[float, float, float]] = []
                if geom.geom_type == "Point" and geom.has_z:
                    x, y, z = geom.x, geom.y, geom.z
                    pts_to_check.append((x, y, z))
                elif geom.geom_type == "MultiPoint" and geom.has_z:
                    for sub in geom.geoms:
                        pts_to_check.append((sub.x, sub.y, sub.z))
                elif rec.get("sounding_min_m") is not None:
                    c = geom.centroid
                    pts_to_check.append((c.x, c.y, float(rec["sounding_min_m"])))

                for sx, sy, sz in pts_to_check:
                    depth_val = _safe_float(sz, digits=3)
                    if depth_val is None:
                        continue
                    dist_m = _haversine_m(lat, lon, sy, sx)
                    if dist_m > max_dist_m:
                        continue
                    if nearby_min_sounding is None or depth_val < nearby_min_sounding:
                        nearby_min_sounding = depth_val
                    if nearest_sounding is None or dist_m < nearest_sounding[0]:
                        nearest_sounding = (dist_m, depth_val, cell.cell_id)

        # 若点位于陆地且不落在任何水深面内，不做水深回退
        if on_land and band_match is None:
            return None
        if band_match is None and nearest_sounding is None:
            return None

        band_min = band_match[3] if band_match else None
        band_max = band_match[4] if band_match else None
        near_depth = nearest_sounding[1] if nearest_sounding else None
        near_dist = round(nearest_sounding[0], 1) if nearest_sounding else None

        # 保守参考水深：同时存在水深带下界与最近水深点时，取较安全（较小）值；否则取可用项
        candidates = [v for v in (band_min, near_depth) if v is not None]
        ref_depth = round(min(candidates), 3) if candidates else None

        return {
            "source": "S-101",
            "cell_id": band_match[1] if band_match else (nearest_sounding[2] if nearest_sounding else ""),
            "feature_code": band_match[2] if band_match else "Sounding",
            "depth_band_min_m": band_min,
            "depth_band_max_m": band_max,
            "nearest_sounding_m": near_depth,
            "nearest_sounding_dist_m": near_dist,
            "nearby_sounding_min_m": nearby_min_sounding,
            "reference_depth_m": ref_depth,
        }

    def query_s102_depth(
        self,
        lat: float,
        lon: float,
        *,
        max_lat: float | None = None,
        max_lon: float | None = None,
        draft_m: float | None = None,
        tide_m: float = 0.0,
        squat_m: float = 0.0,
        safety_margin_m: float = 0.5,
    ) -> dict[str, Any]:
        """查询 S-102 5m 精细水深（单点精确采样或矩形海域统计），单点无有效 S-102 值时自动回退至 S-101 参考水深。"""
        if (max_lat is None) != (max_lon is None):
            raise ValueError("max_lat 与 max_lon 必须同时传入或同时省略")
        metas = self._load_s102_metas()
        if not metas:
            raise FileNotFoundError(f"未在 {self.s102_dir} 找到 S-102 HDF5 水深文件")

        if max_lat is None and max_lon is None:
            for meta in metas:
                if not meta.contains(lat, lon):
                    continue
                col = max(0, min(meta.cols - 1, round((lon - meta.origin_lon) / meta.spacing_lon)))
                row = max(0, min(meta.rows - 1, round((lat - meta.origin_lat) / meta.spacing_lat)))
                r0, r1 = max(0, row - 2), min(meta.rows, row + 3)
                c0, c1 = max(0, col - 2), min(meta.cols, col + 3)
                with _HDF5_LOCK, h5py.File(meta.path, "r") as f:
                    patch = f[meta.group_path][r0:r1, c0:c1]
                center_d = float(patch[row - r0, col - c0]["depth"])
                center_u = float(patch[row - r0, col - c0]["uncertainty"])
                depth_m = None if (math.isnan(center_d) or abs(center_d) >= S102_NODATA_ABS) else round(center_d, 3)
                uncert_m = None if (math.isnan(center_u) or abs(center_u) >= S102_NODATA_ABS) else round(center_u, 3)
                p_depths = patch["depth"].astype(np.float64)
                valid_patch = p_depths[np.isfinite(p_depths) & (np.abs(p_depths) < S102_NODATA_ABS)]
                local_min = round(float(valid_patch.min()), 3) if valid_patch.size else None
                local_max = round(float(valid_patch.max()), 3) if valid_patch.size else None
                ref_depth = depth_m if depth_m is not None else local_min
                out: dict[str, Any] = {
                    "mode": "point",
                    "depth_source": "s102" if ref_depth is not None else "none",
                    "dataset_id": meta.dataset_id,
                    "product_specification": meta.product_spec,
                    "query_point": {"lat": round(lat, 6), "lon": round(lon, 6)},
                    "matched_grid_node": {
                        "lat": round(meta.origin_lat + row * meta.spacing_lat, 6),
                        "lon": round(meta.origin_lon + col * meta.spacing_lon, 6),
                        "row": row,
                        "col": col,
                    },
                    "approx_resolution_m": meta.approx_resolution_m,
                    "chart_depth_m": depth_m,
                    "uncertainty_m": uncert_m,
                    "local_5x5_min_depth_m": local_min,
                    "local_5x5_max_depth_m": local_max,
                    "local_5x5_valid_ratio": round(float(valid_patch.size) / float(p_depths.size), 3),
                }
                if ref_depth is None:
                    fallback = self._query_s101_depth_fallback(lat, lon)
                    if fallback is not None:
                        out["depth_source"] = "s101_fallback"
                        out["s101_fallback"] = fallback
                        out["note"] = "S-102 该位置无有效格网，已回退至 S-101 电子海图参考水深"
                        fb_ref = fallback.get("reference_depth_m")
                        if draft_m is not None and fb_ref is not None:
                            eff_depth = round(fb_ref + tide_m, 3)
                            ukc = round(eff_depth - draft_m - squat_m, 3)
                            out["ukc_assessment"] = {
                                "source": "s101_fallback",
                                "reference_depth_m": fb_ref,
                                "tide_m": tide_m,
                                "effective_depth_m": eff_depth,
                                "draft_m": draft_m,
                                "squat_m": squat_m,
                                "safety_margin_m": safety_margin_m,
                                "ukc_m": ukc,
                                "safe": ukc >= safety_margin_m,
                            }
                    else:
                        out["note"] = "该坐标在 S-102 网格中无有效水深（可能位于陆地、岸线外或未测区）"
                elif draft_m is not None:
                    eff_depth = round(ref_depth + tide_m, 3)
                    ukc = round(eff_depth - draft_m - squat_m, 3)
                    out["ukc_assessment"] = {
                        "source": "s102",
                        "reference_depth_m": ref_depth,
                        "tide_m": tide_m,
                        "effective_depth_m": eff_depth,
                        "draft_m": draft_m,
                        "squat_m": squat_m,
                        "safety_margin_m": safety_margin_m,
                        "ukc_m": ukc,
                        "safe": ukc >= safety_margin_m,
                    }
                return out
            out_oob: dict[str, Any] = {
                "mode": "point",
                "covered": False,
                "depth_source": "none",
                "query_point": {"lat": round(lat, 6), "lon": round(lon, 6)},
                "message": "查询点超出当前已挂载 S-102 水深网格覆盖范围",
                "available_bounds": [m.to_summary()["bounds"] for m in metas],
            }
            fallback = self._query_s101_depth_fallback(lat, lon)
            if fallback is not None:
                out_oob["depth_source"] = "s101_fallback"
                out_oob["s101_fallback"] = fallback
                out_oob["note"] = "查询点超出 S-102 网格范围，已回退至 S-101 电子海图参考水深"
                fb_ref = fallback.get("reference_depth_m")
                if draft_m is not None and fb_ref is not None:
                    eff_depth = round(fb_ref + tide_m, 3)
                    ukc = round(eff_depth - draft_m - squat_m, 3)
                    out_oob["ukc_assessment"] = {
                        "source": "s101_fallback",
                        "reference_depth_m": fb_ref,
                        "tide_m": tide_m,
                        "effective_depth_m": eff_depth,
                        "draft_m": draft_m,
                        "squat_m": squat_m,
                        "safety_margin_m": safety_margin_m,
                        "ukc_m": ukc,
                        "safe": ukc >= safety_margin_m,
                    }
            return out_oob

        min_lat, hi_lat = min(lat, max_lat), max(lat, max_lat)  # type: ignore[type-var]
        min_lon, hi_lon = min(lon, max_lon), max(lon, max_lon)  # type: ignore[type-var]
        for meta in metas:
            if not meta.intersects(min_lat, hi_lat, min_lon, hi_lon):
                continue
            r_a = round((min_lat - meta.origin_lat) / meta.spacing_lat)
            r_b = round((hi_lat - meta.origin_lat) / meta.spacing_lat)
            c_a = round((min_lon - meta.origin_lon) / meta.spacing_lon)
            c_b = round((hi_lon - meta.origin_lon) / meta.spacing_lon)
            r0, r1 = max(0, min(r_a, r_b)), min(meta.rows - 1, max(r_a, r_b))
            c0, c1 = max(0, min(c_a, c_b)), min(meta.cols - 1, max(c_a, c_b))
            row_step = max(1, math.ceil((r1 - r0 + 1) / MAX_BBOX_SAMPLES_SIDE))
            col_step = max(1, math.ceil((c1 - c0 + 1) / MAX_BBOX_SAMPLES_SIDE))
            with _HDF5_LOCK, h5py.File(meta.path, "r") as f:
                sub = f[meta.group_path][r0 : r1 + 1 : row_step, c0 : c1 + 1 : col_step]["depth"]
            arr = sub.astype(np.float64)
            valid_mask = np.isfinite(arr) & (np.abs(arr) < S102_NODATA_ABS)
            valid_vals = arr[valid_mask]
            out = {
                "mode": "area",
                "dataset_id": meta.dataset_id,
                "product_specification": meta.product_spec,
                "query_bbox": {
                    "min_lat": round(min_lat, 6),
                    "max_lat": round(hi_lat, 6),
                    "min_lon": round(min_lon, 6),
                    "max_lon": round(hi_lon, 6),
                },
                "sampling_stride": [row_step, col_step],
                "sampled_cells": int(arr.size),
                "valid_cells": int(valid_vals.size),
                "coverage_ratio": round(float(valid_vals.size) / float(arr.size), 4) if arr.size else 0.0,
            }
            if valid_vals.size == 0:
                out["note"] = "所选海域内无有效 S-102 水深测点"
                return out
            min_idx_flat = int(np.argmin(np.where(valid_mask, arr, np.inf)))
            min_r_rel, min_c_rel = divmod(min_idx_flat, arr.shape[1])
            min_depth = round(float(valid_vals.min()), 3)
            out.update(
                {
                    "min_depth_m": min_depth,
                    "p10_depth_m": round(float(np.percentile(valid_vals, 10)), 3),
                    "median_depth_m": round(float(np.median(valid_vals)), 3),
                    "max_depth_m": round(float(valid_vals.max()), 3),
                    "shallowest_point": {
                        "lat": round(meta.origin_lat + (r0 + min_r_rel * row_step) * meta.spacing_lat, 6),
                        "lon": round(meta.origin_lon + (c0 + min_c_rel * col_step) * meta.spacing_lon, 6),
                        "depth_m": min_depth,
                    },
                }
            )
            if draft_m is not None:
                eff_min = round(min_depth + tide_m, 3)
                ukc_min = round(eff_min - draft_m - squat_m, 3)
                req_depth = draft_m + squat_m + safety_margin_m - tide_m
                out["ukc_assessment"] = {
                    "min_effective_depth_m": eff_min,
                    "min_ukc_m": ukc_min,
                    "required_chart_depth_m": round(req_depth, 3),
                    "unsafe_cell_ratio": round(float(np.mean(valid_vals < req_depth)), 4),
                    "all_cells_safe": ukc_min >= safety_margin_m,
                }
            return out
        return {
            "mode": "area",
            "covered": False,
            "query_bbox": {
                "min_lat": round(min_lat, 6),
                "max_lat": round(hi_lat, 6),
                "min_lon": round(min_lon, 6),
                "max_lon": round(hi_lon, 6),
            },
            "message": "查询区域超出当前已挂载 S-102 水深网格覆盖范围",
            "available_bounds": [m.to_summary()["bounds"] for m in metas],
        }

    def _expand_feature_filter(self, feature_types: list[str] | None) -> set[str] | None:
        if not feature_types:
            return None
        expanded: set[str] = set()
        for raw in feature_types:
            token = raw.strip()
            if not token:
                continue
            low = token.lower()
            if low in _FEATURE_GROUPS:
                expanded.update(c.lower() for c in _FEATURE_GROUPS[low])
            else:
                expanded.add(low)
        return expanded or None

    def query_chart_features(
        self,
        *,
        lat: float | None = None,
        lon: float | None = None,
        radius_nm: float = 1.0,
        min_lat: float | None = None,
        max_lat: float | None = None,
        min_lon: float | None = None,
        max_lon: float | None = None,
        feature_types: list[str] | None = None,
        cell_id: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """在指定坐标半径或矩形海域内检索 S-101 电子海图要素。"""
        use_bbox = all(v is not None for v in (min_lat, max_lat, min_lon, max_lon))
        use_point = lat is not None and lon is not None
        if not use_bbox and not use_point:
            raise ValueError("请提供 (lat, lon) 中心点或 (min_lat, max_lat, min_lon, max_lon) 矩形范围")
        if use_bbox:
            lo_lat, hi_lat = min(min_lat, max_lat), max(min_lat, max_lat)  # type: ignore[type-var]
            lo_lon, hi_lon = min(min_lon, max_lon), max(min_lon, max_lon)  # type: ignore[type-var]
            query_geom: BaseGeometry = box(lo_lon, lo_lat, hi_lon, hi_lat)
            center_pt: tuple[float, float] | None = None
        else:
            assert lat is not None and lon is not None
            dlat = (radius_nm * NM_TO_M) / 111_320.0
            dlon = dlat / max(0.1, math.cos(math.radians(lat)))
            query_geom = box(lon - dlon, lat - dlat, lon + dlon, lat + dlat)
            center_pt = (lat, lon)

        cells = self._ensure_s101_loaded()
        if not cells:
            raise FileNotFoundError(f"未找到可用 S-101 缓存，请先确认 {self.s101_dir} 存在 .000 文件并执行 chart build")

        type_filter = self._expand_feature_filter(feature_types)
        matches: list[tuple[float, dict[str, Any]]] = []
        type_counts: dict[str, int] = {}
        for cell in cells:
            if cell_id and cell.cell_id.lower() != cell_id.strip().lower():
                continue
            for idx_raw in cell.tree.query(query_geom, predicate="intersects"):
                idx = int(idx_raw)
                rec = cell.records[idx]
                fcode = rec["feature_code"]
                if type_filter is not None and fcode.lower() not in type_filter:
                    continue
                geom = cell.geometries[idx]
                dist_nm = 0.0
                if center_pt is not None:
                    pt_geom = Point(center_pt[1], center_pt[0])
                    if not geom.contains(pt_geom):
                        dist_nm = round((geom.distance(pt_geom) * 111_320.0) / NM_TO_M, 3)
                        if dist_nm > radius_nm * 1.15:
                            continue
                type_counts[fcode] = type_counts.get(fcode, 0) + 1
                g_bounds = geom.bounds
                centroid = geom.centroid
                entry: dict[str, Any] = {
                    "id": rec["id"],
                    "cell_id": rec["cell_id"],
                    "feature_code": fcode,
                    "geometry_type": rec["geometry_type"],
                    "name": _extract_feature_name(rec["attributes"]),
                    "centroid": {"lat": round(centroid.y, 6), "lon": round(centroid.x, 6)},
                    "bounds": {
                        "min_lon": round(g_bounds[0], 6),
                        "min_lat": round(g_bounds[1], 6),
                        "max_lon": round(g_bounds[2], 6),
                        "max_lat": round(g_bounds[3], 6),
                    },
                    "attributes": rec["attributes"],
                }
                if center_pt is not None:
                    entry["distance_nm"] = dist_nm
                if rec.get("sounding_count") is not None:
                    entry["sounding_summary"] = {
                        "count": rec["sounding_count"],
                        "min_depth_m": rec["sounding_min_m"],
                        "max_depth_m": rec["sounding_max_m"],
                    }
                matches.append((dist_nm, entry))

        matches.sort(key=lambda item: (item[0], item[1]["feature_code"], item[1]["id"]))
        trimmed = [item[1] for item in matches[:limit]]
        return {
            "engine": CHART_ENGINE,
            "query_mode": "bbox" if use_bbox else "radius",
            "total_matched": len(matches),
            "returned": len(trimmed),
            "type_counts": dict(sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "features": trimmed,
        }

    def check_route_compliance(
        self,
        waypoints: list[tuple[float, float] | list[float]],
        *,
        draft_m: float = 5.0,
        tide_m: float = 0.0,
        squat_m: float = 0.0,
        safety_margin_m: float = 0.5,
        sample_step_m: float = 50.0,
        corridor_width_m: float = 100.0,
        no_go_zones: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """沿给定航路点序列执行 S-102 5m 精细水深/UKC 剖面校核与 S-101 障碍/法规合规审查。"""
        return _check_route_compliance_impl(
            waypoints,
            s101_cells=self._ensure_s101_loaded(),
            s102_metas=self._load_s102_metas(),
            sample_s102_fn=self._sample_s102_points,
            draft_m=draft_m,
            tide_m=tide_m,
            squat_m=squat_m,
            safety_margin_m=safety_margin_m,
            sample_step_m=sample_step_m,
            corridor_width_m=corridor_width_m,
            no_go_zones=no_go_zones,
        )

    def sample_route_profile(
        self,
        waypoints: list[tuple[float, float] | list[float]],
        *,
        draft_m: float = 7.5,
        tide_m: float = 0.5,
        squat_m: float = 0.0,
        safety_margin_m: float = 0.8,
        num_samples: int = 96,
    ) -> dict[str, Any]:
        """沿航路点均匀采样水深与 UKC 剖面（优先 S-102 5m 精细格网，空缺处自动回退 S-101）。"""
        if len(waypoints) < 2:
            raise ValueError("waypoints 至少需要 2 个 [lat, lon] 坐标点")
        pts = [(float(p[0]), float(p[1])) for p in waypoints]
        cum_m = [0.0]
        for i in range(len(pts) - 1):
            cum_m.append(cum_m[-1] + _haversine_m(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]))
        total_m = cum_m[-1]
        count = max(12, min(200, int(num_samples)))

        sample_coords: list[tuple[float, float]] = []
        sample_dists_nm: list[float] = []
        if total_m <= 1.0:
            sample_coords = [pts[0], pts[-1]]
            sample_dists_nm = [0.0, 0.0]
        else:
            leg = 0
            for k in range(count):
                target_m = (total_m * k) / (count - 1)
                while leg < len(pts) - 2 and cum_m[leg + 1] < target_m:
                    leg += 1
                leg_len = max(1e-6, cum_m[leg + 1] - cum_m[leg])
                frac = max(0.0, min(1.0, (target_m - cum_m[leg]) / leg_len))
                lat_v = pts[leg][0] + (pts[leg + 1][0] - pts[leg][0]) * frac
                lon_v = pts[leg][1] + (pts[leg + 1][1] - pts[leg][1]) * frac
                sample_coords.append((lat_v, lon_v))
                sample_dists_nm.append(round(target_m / NM_TO_M, 3))

        s102_depths: list[float | None] = [None] * len(sample_coords)
        metas = self._load_s102_metas()
        for meta in metas:
            d_batch, _ = self._sample_s102_points(meta, sample_coords)
            for idx, val in enumerate(d_batch):
                if val is not None and s102_depths[idx] is None:
                    s102_depths[idx] = val

        req_depth = round(draft_m + squat_m + safety_margin_m - tide_m, 3)
        profile_points: list[dict[str, Any]] = []
        valid_depths: list[float] = []
        valid_ukcs: list[float] = []
        violation_count = 0

        for idx, (lat_v, lon_v) in enumerate(sample_coords):
            d_val = s102_depths[idx]
            src = "s102"
            if d_val is None:
                fb = self._query_s101_depth_fallback(lat_v, lon_v)
                if fb is not None and fb.get("reference_depth_m") is not None:
                    d_val = float(fb["reference_depth_m"])
                    src = "s101_fallback"
                else:
                    src = "none"
            eff_d = round(d_val + tide_m, 3) if d_val is not None else None
            ukc = round(eff_d - draft_m - squat_m, 3) if eff_d is not None else None
            is_safe = bool(ukc >= safety_margin_m) if ukc is not None else None
            if d_val is not None:
                valid_depths.append(d_val)
            if ukc is not None:
                valid_ukcs.append(ukc)
                if ukc < safety_margin_m:
                    violation_count += 1
            profile_points.append(
                {
                    "distance_nm": sample_dists_nm[idx],
                    "lat": round(lat_v, 6),
                    "lon": round(lon_v, 6),
                    "depth_m": round(d_val, 2) if d_val is not None else None,
                    "effective_depth_m": eff_d,
                    "ukc_m": ukc,
                    "source": src,
                    "safe": is_safe,
                }
            )

        return {
            "total_distance_nm": round(total_m / NM_TO_M, 3),
            "draft_m": draft_m,
            "tide_m": tide_m,
            "squat_m": squat_m,
            "safety_margin_m": safety_margin_m,
            "required_chart_depth_m": req_depth,
            "min_depth_m": round(min(valid_depths), 2) if valid_depths else None,
            "max_depth_m": round(max(valid_depths), 2) if valid_depths else None,
            "min_ukc_m": round(min(valid_ukcs), 2) if valid_ukcs else None,
            "violation_count": violation_count,
            "points": profile_points,
        }


def main() -> None:
    """CLI 子命令入口：`python -m backends.app.cli chart --build / --info`。"""
    import argparse

    from ..config.settings import Settings

    parser = argparse.ArgumentParser(description="IHO S-100 电子海图索引构建与检查")
    parser.add_argument("--build", action="store_true", help="调用 OpenS100-skia 桥接程序导出 S-101 空间缓存")
    parser.add_argument("--force", action="store_true", help="强制重新导出全部 S-101 图幅")
    parser.add_argument("--info", action="store_true", help="打印已挂载 S-101 / S-102 海图目录概览")
    args = parser.parse_args()

    cfg = Settings.load()
    repo = ChartRepository(
        cfg.chart_data_dir,
        opens100_bridge_bin=cfg.opens100_bridge_bin,
        opens100_fc_path=cfg.opens100_fc_path,
    )
    if args.build:
        print(json.dumps(repo.build_s101_cache(force=args.force), ensure_ascii=False, indent=2))
    if args.info or not args.build:
        print(json.dumps(repo.list_chart_datasets(), ensure_ascii=False, indent=2))
