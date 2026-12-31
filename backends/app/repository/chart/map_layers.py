"""IHO S-98 无缝多图幅分层 GeoJSON 导出（去重叠裁剪 + 跨图幅融合消缝）。"""

from __future__ import annotations

from typing import Any

from shapely import make_valid
from shapely.geometry import Point, box, mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .constants import (
    _extract_attr_float,
    _extract_feature_name,
    _S101CellIndex,
    _S102GridMeta,
    is_transit_prohibited_zone,
    select_best_scale_cells,
)

_DISPLAY_CODES: dict[str, str] = {
    "LandArea": "land",
    "DepthArea": "depth",
    "Fairway": "corridor",
    "TrafficSeparationSchemeLanePart": "corridor",
    "DeepWaterRoutePart": "corridor",
    "RecommendedTrafficLanePart": "lane_arrow",
    "TwoWayRoutePart": "corridor",
    "DredgedArea": "corridor",
    "AnchorageArea": "anchorage",
    "RestrictedArea": "restricted",
    "RestrictedAreaNavigational": "restricted",
    "RestrictedAreaRegulatory": "restricted",
    "TrafficSeparationZone": "restricted_entry",
    "SeparationZoneOrLine": "restricted_entry",
    "CautionArea": "caution",
    "PrecautionaryArea": "caution",
    "Wreck": "hazard",
    "Obstruction": "hazard",
    "UnderwaterAwashRock": "hazard",
    "FoulGround": "hazard",
    "OffshorePlatform": "hazard",
    "Bridge": "hazard",
    "LateralBuoy": "aids",
    "LateralBeacon": "aids",
    "CardinalBuoy": "aids",
    "SafeWaterBuoy": "aids",
    "SpecialPurposeGeneralBuoy": "aids",
}


def resolve_active_map_cells(
    cells: list[_S101CellIndex],
    metas: list[_S102GridMeta],
) -> tuple[list[_S101CellIndex], list[float], BaseGeometry | None]:
    """按 S-98 优先原则筛选用于前端地图展示的主图幅与裁剪范围。"""
    if metas:
        m0 = metas[0]
        active_cells = select_best_scale_cells(cells, m0.min_lon, m0.min_lat, m0.max_lon, m0.max_lat)
        s102_suffix = m0.dataset_id[-7:]
        active_cells = sorted(
            active_cells,
            key=lambda c: (0 if c.cell_id.endswith(s102_suffix) else 1, c.cell_id),
        )
        focus_bounds = [round(m0.min_lon, 6), round(m0.min_lat, 6), round(m0.max_lon, 6), round(m0.max_lat, 6)]
        clip_box: BaseGeometry | None = box(
            m0.min_lon - 0.05, m0.min_lat - 0.04, m0.max_lon + 0.05, m0.max_lat + 0.04
        )
        return active_cells, focus_bounds, clip_box
    return sorted(cells, key=lambda c: c.cell_id), [121.48, 31.29, 121.76, 31.46], None


def export_map_layers(
    active_cells: list[_S101CellIndex],
    metas: list[_S102GridMeta],
    focus_bounds: list[float],
    clip_box: BaseGeometry | None,
    *,
    simplify_tol: float = 0.00008,
) -> dict[str, Any]:
    """导出面向前端 MapLibre GL 渲染的无缝分层 S-101 GeoJSON。"""

    def _cell_coverage_geom(cell: _S101CellIndex) -> BaseGeometry | None:
        dc_geoms = [
            cell.geometries[i]
            for i, r in enumerate(cell.records)
            if r["feature_code"] == "DataCoverage" and not cell.geometries[i].is_empty
        ]
        if dc_geoms:
            g = unary_union([dg if dg.is_valid else make_valid(dg) for dg in dc_geoms])
            return g if g.is_valid else make_valid(g)
        b = cell.metadata.get("bounds")
        if isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b):
            return box(float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        return None

    def _clean_geom(g: BaseGeometry) -> BaseGeometry:
        if not g.is_valid:
            g = make_valid(g)
        if simplify_tol > 0 and g.geom_type in {"Polygon", "MultiPolygon", "LineString", "MultiLineString"}:
            g = g.simplify(simplify_tol, preserve_topology=True)
            if not g.is_valid:
                g = make_valid(g)
        return g

    def _extract_polygonal(g: BaseGeometry) -> BaseGeometry | None:
        if g.is_empty:
            return None
        if g.geom_type in {"Polygon", "MultiPolygon"}:
            return g
        if g.geom_type == "GeometryCollection":
            polys = [sub for sub in g.geoms if sub.geom_type in {"Polygon", "MultiPolygon"} and not sub.is_empty]
            return unary_union(polys) if polys else None
        return None

    def _extract_linear(g: BaseGeometry) -> BaseGeometry | None:
        if g.is_empty:
            return None
        if g.geom_type in {"LineString", "MultiLineString"}:
            return g
        if g.geom_type == "GeometryCollection":
            lines = [sub for sub in g.geoms if sub.geom_type in {"LineString", "MultiLineString"} and not sub.is_empty]
            return unary_union(lines) if lines else None
        return None

    cell_coverages: list[BaseGeometry] = []
    for cell in active_cells:
        cov = _cell_coverage_geom(cell)
        if cov is not None and not cov.is_empty:
            cell_coverages.append(cov)
    total_coverage = unary_union(cell_coverages) if cell_coverages else None
    neatline_mask = (
        unary_union([cov.boundary for cov in cell_coverages]).buffer(0.00025) if cell_coverages else None
    )
    outer_frame_mask = (
        total_coverage.boundary.buffer(0.00025) if total_coverage is not None and not total_coverage.is_empty else None
    )

    features: list[dict[str, Any]] = []
    layer_counts: dict[str, int] = {}
    seen_ids: set[str] = set()

    land_polys: list[BaseGeometry] = []
    depth_bands: dict[tuple[float | None, float | None], list[BaseGeometry]] = {}
    corridor_polys: list[BaseGeometry] = []
    arrow_buckets: set[tuple[int, int, int]] = set()
    # 离散水深点按 ~280m 格网执行“宁浅勿深”抽稀，保留每个格网最浅测深点
    sounding_buckets: dict[tuple[int, int], tuple[float, float, float, str]] = {}
    covered_so_far: BaseGeometry | None = None

    for cell in active_cells:
        cell_cov = _cell_coverage_geom(cell)
        indices = (
            [int(i) for i in cell.tree.query(clip_box, predicate="intersects")]
            if clip_box is not None
            else list(range(len(cell.records)))
        )
        for idx in indices:
            rec = cell.records[idx]
            if rec["id"] in seen_ids:
                continue
            fcode = rec["feature_code"]
            if fcode == "Sounding":
                seen_ids.add(rec["id"])
                geom = cell.geometries[idx]
                if geom.is_empty:
                    continue
                pts: list[tuple[float, float, float]] = []
                if geom.geom_type == "Point" and geom.has_z:
                    pts.append((geom.x, geom.y, geom.z))
                elif geom.geom_type == "MultiPoint" and geom.has_z:
                    for sub in geom.geoms:
                        pts.append((sub.x, sub.y, sub.z))
                for sx, sy, sz in pts:
                    if not (sz == sz) or abs(sz) > 9999.0:
                        continue
                    if clip_box is not None and not clip_box.contains(Point(sx, sy)):
                        continue
                    if covered_so_far is not None:
                        try:
                            if covered_so_far.contains(Point(sx, sy)):
                                continue
                        except Exception:
                            pass
                    skey = (round(sx / 0.0028), round(sy / 0.0028))
                    prev = sounding_buckets.get(skey)
                    if prev is None or sz < prev[2]:
                        sounding_buckets[skey] = (sx, sy, round(float(sz), 1), rec["cell_id"])
                continue
            group = _DISPLAY_CODES.get(fcode)
            if not group:
                continue
            seen_ids.add(rec["id"])
            attrs = rec["attributes"]
            if group == "restricted":
                group = "restricted_entry" if is_transit_prohibited_zone(fcode, attrs) else "restricted_anchor"

            geom = cell.geometries[idx]
            if geom.is_empty:
                continue

            if covered_so_far is not None:
                try:
                    if geom.geom_type in {"Point", "MultiPoint"}:
                        if covered_so_far.contains(geom):
                            continue
                    elif geom.intersects(covered_so_far):
                        geom = geom.difference(covered_so_far)
                        if geom.is_empty:
                            continue
                except Exception:
                    pass

            geom = _clean_geom(geom)
            if geom.is_empty:
                continue

            if group == "land":
                poly = _extract_polygonal(geom)
                if poly is not None:
                    land_polys.append(poly)
                continue
            if group == "depth":
                poly = _extract_polygonal(geom)
                if poly is not None:
                    d_min = _extract_attr_float(attrs, "depthRangeMinimumValue", "valueOfSounding")
                    d_max = _extract_attr_float(attrs, "depthRangeMaximumValue")
                    depth_bands.setdefault((d_min, d_max), []).append(poly)
                continue
            if group == "corridor":
                poly = _extract_polygonal(geom)
                if poly is not None:
                    corridor_polys.append(poly)

            name = _extract_feature_name(attrs) or ""
            d_min = _extract_attr_float(attrs, "depthRangeMinimumValue", "valueOfSounding")
            d_max = _extract_attr_float(attrs, "depthRangeMaximumValue")
            orient = _extract_attr_float(attrs, "orientationValue")
            raw_rest = attrs.get("restriction")
            restriction_text = (
                ", ".join(str(x) for x in raw_rest)
                if isinstance(raw_rest, list)
                else (str(raw_rest) if raw_rest else "")
            )
            info_raw = attrs.get("information.text")
            info_text = (
                " / ".join(str(x) for x in info_raw if str(x).strip().lower() != "note")
                if isinstance(info_raw, list)
                else (str(info_raw) if info_raw else "")
            )

            if group == "lane_arrow":
                if orient is None:
                    continue
                pt_c = geom.centroid
                bkey = (round(pt_c.x / 0.008), round(pt_c.y / 0.008), round(orient / 30.0))
                if bkey in arrow_buckets:
                    continue
                arrow_buckets.add(bkey)

            layer_counts[group] = layer_counts.get(group, 0) + 1
            features.append(
                {
                    "type": "Feature",
                    "id": rec["id"],
                    "properties": {
                        "id": rec["id"],
                        "cell_id": rec["cell_id"],
                        "feature_code": fcode,
                        "layer_group": group,
                        "name": name,
                        "depth_min": d_min,
                        "depth_max": d_max,
                        "orientation": orient,
                        "restriction": restriction_text,
                        "info": info_text[:240],
                    },
                    "geometry": mapping(geom.centroid if group == "lane_arrow" else geom),
                }
            )

            # 对带流向角的有向分道通航航道多边形补充内部流向箭头点，方便海图直观展示上/下水单向车道
            if (
                group == "corridor"
                and orient is not None
                and fcode in {"TrafficSeparationSchemeLanePart", "DeepWaterRoutePart"}
            ):
                poly_for_arrow = _extract_polygonal(geom)
                if poly_for_arrow is not None and poly_for_arrow.area >= 1e-6:
                    rep_pt = poly_for_arrow.representative_point()
                    bkey = (round(rep_pt.x / 0.009), round(rep_pt.y / 0.009), round(orient / 30.0))
                    if bkey not in arrow_buckets:
                        arrow_buckets.add(bkey)
                        layer_counts["lane_arrow"] = layer_counts.get("lane_arrow", 0) + 1
                        features.append(
                            {
                                "type": "Feature",
                                "id": f"{rec['id']}:arrow",
                                "properties": {
                                    "id": f"{rec['id']}:arrow",
                                    "cell_id": rec["cell_id"],
                                    "feature_code": fcode,
                                    "layer_group": "lane_arrow",
                                    "name": name,
                                    "depth_min": None,
                                    "depth_max": None,
                                    "orientation": orient,
                                    "restriction": "",
                                    "info": "",
                                },
                                "geometry": mapping(rep_pt),
                            }
                        )

            if group in {"anchorage", "restricted_anchor"} and neatline_mask is not None:
                poly = _extract_polygonal(geom)
                if poly is not None:
                    edge = _extract_linear(poly.boundary.difference(neatline_mask))
                    if edge is not None and not edge.is_empty:
                        edge_group = f"{group}_edge"
                        layer_counts[edge_group] = layer_counts.get(edge_group, 0) + 1
                        features.append(
                            {
                                "type": "Feature",
                                "id": f"{rec['id']}:edge",
                                "properties": {
                                    "id": f"{rec['id']}:edge",
                                    "cell_id": rec["cell_id"],
                                    "feature_code": fcode,
                                    "layer_group": edge_group,
                                    "name": name,
                                    "depth_min": None,
                                    "depth_max": None,
                                    "orientation": None,
                                    "restriction": restriction_text,
                                    "info": "",
                                },
                                "geometry": mapping(edge),
                            }
                        )

        if cell_cov is not None:
            covered_so_far = cell_cov if covered_so_far is None else unary_union([covered_so_far, cell_cov])

    if land_polys:
        land_poly = _extract_polygonal(_clean_geom(unary_union(land_polys)))
        if land_poly is not None:
            layer_counts["land"] = 1
            features.append(
                {
                    "type": "Feature",
                    "id": "merged:land",
                    "properties": {
                        "id": "merged:land",
                        "cell_id": "merged",
                        "feature_code": "LandArea",
                        "layer_group": "land",
                        "name": "陆地",
                        "depth_min": None,
                        "depth_max": None,
                        "orientation": None,
                        "restriction": "",
                        "info": "",
                    },
                    "geometry": mapping(land_poly),
                }
            )
            coast = land_poly.boundary.difference(outer_frame_mask) if outer_frame_mask is not None else land_poly.boundary
            coast_line = _extract_linear(coast)
            if coast_line is not None and not coast_line.is_empty:
                layer_counts["land_edge"] = 1
                features.append(
                    {
                        "type": "Feature",
                        "id": "merged:land_edge",
                        "properties": {
                            "id": "merged:land_edge",
                            "cell_id": "merged",
                            "feature_code": "Coastline",
                            "layer_group": "land_edge",
                            "name": "海岸线",
                            "depth_min": None,
                            "depth_max": None,
                            "orientation": None,
                            "restriction": "",
                            "info": "",
                        },
                        "geometry": mapping(coast_line),
                    }
                )

    for band_idx, ((d_min, d_max), polys) in enumerate(
        sorted(depth_bands.items(), key=lambda kv: (-999.0 if kv[0][0] is None else kv[0][0]))
    ):
        band_poly = _extract_polygonal(_clean_geom(unary_union(polys)))
        if band_poly is None:
            continue
        layer_counts["depth"] = layer_counts.get("depth", 0) + 1
        features.append(
            {
                "type": "Feature",
                "id": f"merged:depth:{band_idx}",
                "properties": {
                    "id": f"merged:depth:{band_idx}",
                    "cell_id": "merged",
                    "feature_code": "DepthArea",
                    "layer_group": "depth",
                    "name": f"水深带 {d_min}~{d_max}m",
                    "depth_min": d_min,
                    "depth_max": d_max,
                    "orientation": None,
                    "restriction": "",
                    "info": "",
                },
                "geometry": mapping(band_poly),
            }
        )
        contour = band_poly.boundary.difference(outer_frame_mask) if outer_frame_mask is not None else band_poly.boundary
        contour_line = _extract_linear(contour)
        if contour_line is not None and not contour_line.is_empty:
            layer_counts["depth_edge"] = layer_counts.get("depth_edge", 0) + 1
            features.append(
                {
                    "type": "Feature",
                    "id": f"merged:depth_edge:{band_idx}",
                    "properties": {
                        "id": f"merged:depth_edge:{band_idx}",
                        "cell_id": "merged",
                        "feature_code": "DepthContour",
                        "layer_group": "depth_edge",
                        "name": "",
                        "depth_min": d_min,
                        "depth_max": d_max,
                        "orientation": None,
                        "restriction": "",
                        "info": "",
                    },
                    "geometry": mapping(contour_line),
                }
            )

    if corridor_polys:
        corr_union = _clean_geom(unary_union(corridor_polys))
        corr_edge = corr_union.boundary.difference(outer_frame_mask) if outer_frame_mask is not None else corr_union.boundary
        corr_line = _extract_linear(corr_edge)
        if corr_line is not None and not corr_line.is_empty:
            layer_counts["corridor_edge"] = 1
            features.append(
                {
                    "type": "Feature",
                    "id": "merged:corridor_edge",
                    "properties": {
                        "id": "merged:corridor_edge",
                        "cell_id": "merged",
                        "feature_code": "Fairway",
                        "layer_group": "corridor_edge",
                        "name": "航道外边界",
                        "depth_min": None,
                        "depth_max": None,
                        "orientation": None,
                        "restriction": "",
                        "info": "",
                    },
                    "geometry": mapping(corr_line),
                }
            )

    for s_idx, (sx, sy, sz, scell) in enumerate(sounding_buckets.values()):
        layer_counts["sounding"] = layer_counts.get("sounding", 0) + 1
        features.append(
            {
                "type": "Feature",
                "id": f"sounding:{s_idx}",
                "properties": {
                    "id": f"sounding:{s_idx}",
                    "cell_id": scell,
                    "feature_code": "Sounding",
                    "layer_group": "sounding",
                    "name": f"{sz:.1f}",
                    "depth_min": sz,
                    "depth_max": sz,
                    "orientation": None,
                    "restriction": "",
                    "info": "",
                },
                "geometry": {"type": "Point", "coordinates": [round(sx, 6), round(sy, 6)]},
            }
        )

    return {
        "type": "FeatureCollection",
        "bounds": focus_bounds,
        "s102_bounds": [m.to_summary()["bounds"] for m in metas],
        "cells": [c.cell_id for c in active_cells],
        "layer_counts": layer_counts,
        "feature_count": len(features),
        "features": features,
    }
