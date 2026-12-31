"""IHO S-100 电子海图共享常量、数据结构、比例尺优选与属性提取辅助函数。"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

CHART_ENGINE = "opens100-skia+h5py+shapely"
EARTH_RADIUS_M = 6_371_000.0
NM_TO_M = 1852.0
S102_NODATA_ABS = 1e5
MAX_ROUTE_SAMPLES = 4000
MAX_BBOX_SAMPLES_SIDE = 1200

_HDF5_LOCK = threading.Lock()  # HDF5 C 库非完全线程安全，读取 S-102 时串行保护

_FEATURE_GROUPS: dict[str, frozenset[str]] = {
    "hazard": frozenset(
        {
            "LandArea",
            "Wreck",
            "Obstruction",
            "UnderwaterAwashRock",
            "FoulGround",
            "RestrictedArea",
            "RestrictedAreaNavigational",
            "RestrictedAreaRegulatory",
            "CautionArea",
            "PrecautionaryArea",
            "Bridge",
            "OffshorePlatform",
        }
    ),
    "navigation": frozenset(
        {
            "Fairway",
            "TrafficSeparationSchemeLanePart",
            "TrafficSeparationZone",
            "TrafficSeparationLine",
            "SeparationZoneOrLine",
            "TrafficSeparationSchemeBoundary",
            "DeepWaterRoutePart",
            "RecommendedTrack",
            "RecommendedTrafficLanePart",
            "TwoWayRoutePart",
            "AnchorageArea",
            "Berth",
            "HarbourAreaAdministrative",
        }
    ),
    "depth": frozenset({"DepthArea", "DepthContour", "Sounding", "DredgedArea", "UnsurveyedArea"}),
    "aids": frozenset(
        {
            "LateralBeacon",
            "LateralBuoy",
            "CardinalBeacon",
            "CardinalBuoy",
            "SafeWaterBuoy",
            "SpecialPurposeGeneralBeacon",
            "SpecialPurposeGeneralBuoy",
            "IsolatedDangerBuoy",
            "LightAllAround",
            "LightSectored",
            "Lighthouse",
        }
    ),
}

_CRITICAL_HAZARD_CODES = frozenset(
    {"LandArea", "Wreck", "Obstruction", "UnderwaterAwashRock", "FoulGround", "OffshorePlatform"}
)
_REGULATORY_ZONE_CODES = frozenset(
    {
        "RestrictedArea",
        "RestrictedAreaNavigational",
        "RestrictedAreaRegulatory",
        "CautionArea",
        "PrecautionaryArea",
        "AnchorageArea",
        "MilitaryPracticeArea",
        "Bridge",
        "CableSubmarine",
        "PipelineSubmarineOnLand",
        "TrafficSeparationZone",
        "SeparationZoneOrLine",
    }
)
_NAV_CORRIDOR_CODES = frozenset(
    {
        "Fairway",
        "TrafficSeparationSchemeLanePart",
        "DeepWaterRoutePart",
        "TwoWayRoutePart",
        "RecommendedTrack",
        "RecommendedTrafficLanePart",
        "DredgedArea",
    }
)

_TRANSIT_BLOCK_KEYWORDS = (
    "entry prohibited",
    "entry restricted",
    "area to be avoided",
    "transit prohibited",
    "navigation prohibited",
)

_COMPLIANCE_ATTR_KEYS: tuple[str, ...] = (
    "restriction",
    "categoryOfRestrictedArea",
    "categoryOfWreck",
    "categoryOfObstruction",
    "categoryOfPipelinePipe",
    "categoryOfCable",
    "categoryOfAnchorage",
    "categoryOfBridge",
    "product",
    "orientationValue",
    "valueOfSounding",
    "waterLevelEffect",
    "verticalClearanceFixed",
    "verticalClearanceOpen",
    "horizontalClearanceFixed",
    "trafficFlow",
    "status",
)


def is_transit_prohibited_zone(feature_code: str, attrs: dict[str, Any]) -> bool:
    """按 S-101 属性语义判断该受限区域是否禁止航行通过（区分 Entry Prohibited 与禁锚/禁渔区）。"""
    if feature_code in {"TrafficSeparationZone", "SeparationZoneOrLine"}:
        return True
    if feature_code not in {"RestrictedArea", "RestrictedAreaNavigational", "RestrictedAreaRegulatory"}:
        return False
    raw = attrs.get("restriction")
    if not raw:
        return False
    values = [str(v).strip().lower() for v in (raw if isinstance(raw, list) else [raw])]
    return any(any(kw in val for kw in _TRANSIT_BLOCK_KEYWORDS) for val in values)


def _cell_area_deg2(meta: dict[str, Any]) -> float:
    bounds = meta.get("bounds")
    if isinstance(bounds, list) and len(bounds) == 4 and all(isinstance(v, (int, float)) for v in bounds):
        return max(1e-9, abs(float(bounds[2]) - float(bounds[0])) * abs(float(bounds[3]) - float(bounds[1])))
    return 1e9


def select_best_scale_cells(
    cells: list[_S101CellIndex],
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
) -> list[_S101CellIndex]:
    """按 IHO S-98 比例尺优先原则筛选覆盖目标区域的最高精度 S-101 图幅（避免低比例尺旧图岸线误封高精航道）。"""
    overlapping: list[tuple[float, _S101CellIndex]] = []
    for cell in cells:
        b = cell.metadata.get("bounds")
        if isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b):
            if b[2] < min_lon or b[0] > max_lon or b[3] < min_lat or b[1] > max_lat:
                continue
        overlapping.append((_cell_area_deg2(cell.metadata), cell))
    if len(overlapping) <= 1:
        return [c for _, c in overlapping]
    overlapping.sort(key=lambda item: item[0])
    finest_area = overlapping[0][0]
    fine_cells = [c for area, c in overlapping if area <= finest_area * 10.0]
    return fine_cells or [c for _, c in overlapping]


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """计算两经纬度点之间的球面距离（米）。"""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def _safe_float(val: Any, digits: int = 3) -> float | None:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, digits)


def _extract_attr_float(attrs: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        raw = attrs.get(key)
        if isinstance(raw, list) and raw:
            raw = raw[0]
        val = _safe_float(raw, digits=4)
        if val is not None:
            return val
    return None


def _extract_feature_name(attrs: dict[str, Any]) -> str | None:
    for key in ("featureName.name", "name", "information.text"):
        val = attrs.get(key)
        if isinstance(val, list):
            parts = [str(v).strip() for v in val if str(v).strip() and str(v).strip().lower() != "note"]
            if parts:
                return " / ".join(dict.fromkeys(parts))
        elif isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _attr_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return _attr_str(value.reshape(-1)[0])
        return ", ".join(_attr_str(x) for x in value.reshape(-1))
    return str(value)


def _attr_float(value: Any) -> float:
    if isinstance(value, np.ndarray):
        return float(value.reshape(-1)[0])
    return float(value)


def _attr_int(value: Any) -> int:
    if isinstance(value, np.ndarray):
        return int(value.reshape(-1)[0])
    return int(value)


def _compact_compliance_feature(
    rec: dict[str, Any],
    geom: BaseGeometry,
    *,
    include_centroid: bool = False,
) -> dict[str, Any]:
    """提取合规核验所需的精简 S-101 要素摘要，剔除 scaleMinimum / language 等冗余元数据。"""
    attrs = rec["attributes"]
    name = _extract_feature_name(attrs)
    brief: dict[str, Any] = {
        "id": rec["id"],
        "feature_code": rec["feature_code"],
    }
    if name:
        brief["name"] = name
    if include_centroid:
        centroid = geom.centroid
        brief["centroid"] = {"lat": round(centroid.y, 6), "lon": round(centroid.x, 6)}

    compact_attrs: dict[str, Any] = {}
    for key in _COMPLIANCE_ATTR_KEYS:
        val = attrs.get(key)
        if val not in (None, "", []):
            compact_attrs[key] = val

    raw_info = attrs.get("information.text")
    info_items = raw_info if isinstance(raw_info, list) else ([raw_info] if raw_info else [])
    name_norm = (name or "").lower()
    notes = [
        str(x).strip()
        for x in info_items
        if str(x).strip()
        and str(x).strip().lower() != "note"
        and (not name_norm or str(x).strip().lower() not in name_norm)
    ]
    if notes:
        brief["note"] = " / ".join(dict.fromkeys(notes))[:180]
    if compact_attrs:
        brief["attributes"] = compact_attrs
    return brief


@dataclass(frozen=True)
class _S102GridMeta:
    path: Path
    dataset_id: str
    product_spec: str
    issue_date: str
    group_path: str
    origin_lon: float
    origin_lat: float
    spacing_lon: float
    spacing_lat: float
    cols: int
    rows: int
    min_lon: float
    max_lon: float
    min_lat: float
    max_lat: float
    min_depth_m: float | None
    max_depth_m: float | None

    @property
    def approx_resolution_m(self) -> float:
        mid_lat = (self.min_lat + self.max_lat) / 2.0
        dy = abs(self.spacing_lat) * 111_320.0
        dx = abs(self.spacing_lon) * 111_320.0 * math.cos(math.radians(mid_lat))
        return round((dx + dy) / 2.0, 2)

    def contains(self, lat: float, lon: float) -> bool:
        return self.min_lat <= lat <= self.max_lat and self.min_lon <= lon <= self.max_lon

    def intersects(self, min_lat: float, max_lat: float, min_lon: float, max_lon: float) -> bool:
        return (
            self.min_lat <= max_lat
            and self.max_lat >= min_lat
            and self.min_lon <= max_lon
            and self.max_lon >= min_lon
        )

    def to_summary(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "file_name": self.path.name,
            "product_specification": self.product_spec,
            "issue_date": self.issue_date,
            "shape": [self.rows, self.cols],
            "approx_resolution_m": self.approx_resolution_m,
            "bounds": {
                "min_lon": round(self.min_lon, 6),
                "min_lat": round(self.min_lat, 6),
                "max_lon": round(self.max_lon, 6),
                "max_lat": round(self.max_lat, 6),
            },
            "min_depth_m": self.min_depth_m,
            "max_depth_m": self.max_depth_m,
        }


@dataclass
class _S101CellIndex:
    cell_id: str
    cache_path: Path
    cache_mtime: float
    metadata: dict[str, Any]
    records: list[dict[str, Any]]
    geometries: list[BaseGeometry]
    tree: STRtree
