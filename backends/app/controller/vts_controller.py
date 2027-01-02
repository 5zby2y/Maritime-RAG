"""HTTP endpoints for AIS vessel situation and typhoon/marine weather situation layers on the VTS dashboard."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import BaseModel, Field

from ..algorithms.registry import build_default_model_registry
from ..common.exceptions import AppError, ErrorCode
from ..repository.ais_repo import AISRepository
from ..repository.spatial_repo import SpatialRepository
from ..repository.weather_repo import WeatherRepository
from ..service.analytics_service import AnalyticsService
from ..service.avoidance_service import TyphoonAvoidanceService

router = APIRouter(prefix="/api/vts", tags=["VTS Situation"])
_GRID_METRIC_PATTERN = "^(density|activity_hours|distance_nm|mean_speed)$"


async def _run_validated[T](func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """在工作线程执行仓储查询，并将业务参数 ValueError 统一转换为 HTTP 422。"""
    try:
        return await asyncio.to_thread(func, *args, **kwargs)
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


class VesselExposureCompareRequest(BaseModel):
    mmsis: list[str] = Field(min_length=1, max_length=10)
    start_time: str | None = None
    end_time: str | None = None
    storm: str | None = None
    gap_minutes: int = Field(default=30, ge=5, le=360)
    wind_threshold_kt: float = Field(default=34.0, ge=5.0, le=120.0)
    swh_threshold_m: float = Field(default=4.0, ge=0.5, le=20.0)


class SpatialAreaSpec(BaseModel):
    name: str = Field(default="自定义研究海域", max_length=60)
    bbox: list[float] | None = None
    min_lon: float | None = None
    min_lat: float | None = None
    max_lon: float | None = None
    max_lat: float | None = None
    polygon: list[list[float]] | None = None
    circle: list[float] | None = None  # [lon, lat, radius_nm]


class SpatialCommonFilters(BaseModel):
    cell_deg: float = Field(default=0.1, ge=0.02, le=1.0)
    ship_types: list[str] | None = None
    statuses: list[str] | None = None
    min_speed: float | None = Field(default=None, ge=0.0, le=80.0)
    max_speed: float | None = Field(default=None, ge=0.0, le=80.0)
    gap_minutes: int = Field(default=30, ge=5, le=360)

    def common_kwargs(self) -> dict[str, Any]:
        return {
            "cell_deg": self.cell_deg,
            "ship_types": self.ship_types,
            "statuses": self.statuses,
            "min_speed": self.min_speed,
            "max_speed": self.max_speed,
            "gap_minutes": self.gap_minutes,
        }


class SpatialRegionFilters(SpatialCommonFilters):
    metric: str = Field(default="density", pattern=_GRID_METRIC_PATTERN)
    bbox: list[float] | None = None
    polygon: list[list[float]] | None = None
    circle: list[float] | None = None

    def region_kwargs(self) -> dict[str, Any]:
        lo_lon, lo_lat, hi_lon, hi_lat = _unpack_bbox(self.bbox)
        return {
            **self.common_kwargs(),
            "metric": self.metric,
            "min_lon": lo_lon,
            "min_lat": lo_lat,
            "max_lon": hi_lon,
            "max_lat": hi_lat,
            "polygon": self.polygon,
            "circle": self.circle,
        }


class ComparePeriodsRequest(SpatialRegionFilters):
    start_a: str
    end_a: str
    start_b: str
    end_b: str
    label_a: str = "基期 A"
    label_b: str = "对比期 B"


class CompareAreasRequest(SpatialCommonFilters):
    area_a: SpatialAreaSpec
    area_b: SpatialAreaSpec
    start_time: str | None = None
    end_time: str | None = None
    dwell_speed_kn: float = Field(default=1.0, ge=0.0, le=10.0)
    min_dwell_minutes: int = Field(default=30, ge=5, le=1440)


class CompareTyphoonRequest(SpatialRegionFilters):
    storm: str = Field(min_length=1)
    stage_hours: int = Field(default=48, ge=12, le=168)
    impact_mode: str = Field(default="r34", pattern="^(r34|radius|custom)$")
    impact_radius_nm: float = Field(default=200.0, ge=50.0, le=500.0)
    buffer_hours: int = Field(default=0, ge=0, le=72)
    before_start: str | None = None
    before_end: str | None = None
    during_start: str | None = None
    during_end: str | None = None
    after_start: str | None = None
    after_end: str | None = None

# 精选重点港口预设（匹配本地 2023-06~07 闽台及华东沿海 AIS 数据覆盖区）
PORT_PRESETS: list[dict[str, Any]] = [
    {"code": "XIAMEN", "label": "厦门港 (XIAMEN)", "bbox": [117.80, 24.20, 118.45, 24.65]},
    {"code": "FUZHOU", "label": "福州港 (FUZHOU)", "bbox": [119.20, 25.80, 119.95, 26.35]},
    {"code": "QUANZHOU", "label": "泉州港 (QUANZHOU)", "bbox": [118.55, 24.65, 119.10, 25.05]},
    {"code": "NINGDE", "label": "宁德港 (NINGDE)", "bbox": [119.45, 26.40, 120.20, 26.90]},
    {"code": "WENZHOU", "label": "温州港 (WENZHOU)", "bbox": [120.65, 27.75, 121.35, 28.25]},
    {"code": "SHANTOU", "label": "汕头港 (SHANTOU)", "bbox": [116.55, 23.10, 117.05, 23.50]},
    {"code": "KAOHSIUNG", "label": "高雄港 (KAOHSIUNG)", "bbox": [120.05, 22.40, 120.45, 22.80]},
    {"code": "KEELUNG", "label": "基隆港 (KEELUNG)", "bbox": [121.60, 25.05, 122.00, 25.35]},
]


def get_ais_repo(request: Request) -> AISRepository:
    repo = request.app.state.container.ais_repo
    if repo is None:
        raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "AIS 仓储未初始化")
    return repo


def get_weather_repo(request: Request) -> WeatherRepository:
    repo = request.app.state.container.weather_repo
    if repo is None:
        raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "海洋气象仓储未初始化")
    return repo


def get_spatial_repo(request: Request) -> SpatialRepository:
    ais = get_ais_repo(request)
    container_repo = getattr(request.app.state.container, "spatial_repo", None)
    if container_repo is not None and container_repo._ais is ais:
        return container_repo
    repo: SpatialRepository | None = getattr(request.app.state, "_spatial_repo", None)
    if repo is None or repo._ais is not ais:
        repo = SpatialRepository(ais)
        request.app.state._spatial_repo = repo
    return repo


def get_analytics_service(request: Request) -> AnalyticsService:
    ais = get_ais_repo(request)
    weather = getattr(request.app.state.container, "weather_repo", None)
    container_svc = getattr(request.app.state.container, "analytics_service", None)
    if container_svc is not None and container_svc._ais is ais:
        return container_svc
    svc: AnalyticsService | None = getattr(request.app.state, "_analytics_service", None)
    if svc is None or svc._ais is not ais or svc._weather is not weather:
        reg = getattr(request.app.state.container, "model_registry", None) or build_default_model_registry(
            request.app.state.container.settings
        )
        svc = AnalyticsService(ais, reg, weather_repo=weather)
        request.app.state._analytics_service = svc
    return svc


class TyphoonAvoidancePlanRequest(BaseModel):
    storm_id: str = Field(default="doksuri_2023", min_length=1)
    route_id: int | None = Field(default=None, ge=0, le=359)
    origin_lon: float | None = Field(default=None, ge=110.0, le=138.0)
    origin_lat: float | None = Field(default=None, ge=10.0, le=30.0)
    dest_lon: float | None = Field(default=None, ge=110.0, le=138.0)
    dest_lat: float | None = Field(default=None, ge=10.0, le=30.0)
    depart_time_utc: str | None = None
    risk_alpha: float = Field(default=0.20, ge=0.05, le=1.0)
    forecast_source: str = Field(default="adeck", pattern="^(adeck|ec52)$")


def get_avoidance_service(request: Request) -> TyphoonAvoidanceService:
    container_svc = getattr(request.app.state.container, "avoidance_service", None)
    if container_svc is not None:
        return container_svc
    svc: TyphoonAvoidanceService | None = getattr(request.app.state, "_avoidance_service", None)
    if svc is None:
        reg = getattr(request.app.state.container, "model_registry", None) or build_default_model_registry(
            request.app.state.container.settings
        )
        svc = TyphoonAvoidanceService(request.app.state.container.settings, reg)
        request.app.state._avoidance_service = svc
    return svc


AisDep = Annotated[AISRepository, Depends(get_ais_repo)]
WeatherDep = Annotated[WeatherRepository, Depends(get_weather_repo)]
SpatialDep = Annotated[SpatialRepository, Depends(get_spatial_repo)]
AnalyticsDep = Annotated[AnalyticsService, Depends(get_analytics_service)]
AvoidanceDep = Annotated[TyphoonAvoidanceService, Depends(get_avoidance_service)]


def _parse_circle_params(
    circle_lon: float | None,
    circle_lat: float | None,
    circle_radius_nm: float | None,
) -> tuple[float, float, float] | None:
    if circle_lon is None and circle_lat is None and circle_radius_nm is None:
        return None
    if circle_lon is None or circle_lat is None or circle_radius_nm is None:
        raise ValueError("circle_lon、circle_lat、circle_radius_nm 必须同时提供")
    return (float(circle_lon), float(circle_lat), float(circle_radius_nm))


def _split_csv_param(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    return parts or None


def _parse_polygon_param(raw: str | None) -> list[list[float]] | None:
    """解析多边形查询参数：支持 'lon,lat;lon,lat;...' 或 JSON 数组 '[[lon,lat],...]'。"""
    if not raw or not raw.strip():
        return None
    cleaned = raw.strip()
    if cleaned.startswith("["):
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError("polygon JSON 格式无效") from exc
        if not isinstance(parsed, list):
            raise ValueError("polygon 必须为顶点数组")
        return [[float(p[0]), float(p[1])] for p in parsed]
    pts: list[list[float]] = []
    for seg in cleaned.split(";"):
        seg = seg.strip()
        if not seg:
            continue
        pair = [s.strip() for s in seg.split(",")]
        if len(pair) != 2:
            raise ValueError("polygon 顶点格式应为 lon,lat;lon,lat;...")
        pts.append([float(pair[0]), float(pair[1])])
    return pts or None


def _parse_shape_query(
    polygon: str | None,
    circle_lon: float | None,
    circle_lat: float | None,
    circle_radius_nm: float | None,
) -> tuple[list[list[float]] | None, tuple[float, float, float] | None]:
    try:
        return _parse_polygon_param(polygon), _parse_circle_params(circle_lon, circle_lat, circle_radius_nm)
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


def _spatial_filter_params(
    start_time: str | None = None,
    end_time: str | None = None,
    min_lon: float | None = None,
    min_lat: float | None = None,
    max_lon: float | None = None,
    max_lat: float | None = None,
    polygon: str | None = None,
    circle_lon: float | None = None,
    circle_lat: float | None = None,
    circle_radius_nm: float | None = None,
    ship_types: str | None = None,
    statuses: str | None = None,
    min_speed: Annotated[float | None, Query(ge=0.0, le=80.0)] = None,
    max_speed: Annotated[float | None, Query(ge=0.0, le=80.0)] = None,
    gap_minutes: Annotated[int, Query(ge=5, le=360)] = 30,
) -> dict[str, Any]:
    poly_pts, circle_val = _parse_shape_query(polygon, circle_lon, circle_lat, circle_radius_nm)
    return {
        "start_time": start_time,
        "end_time": end_time,
        "min_lon": min_lon,
        "min_lat": min_lat,
        "max_lon": max_lon,
        "max_lat": max_lat,
        "polygon": poly_pts,
        "circle": circle_val,
        "ship_types": _split_csv_param(ship_types),
        "statuses": _split_csv_param(statuses),
        "min_speed": min_speed,
        "max_speed": max_speed,
        "gap_minutes": gap_minutes,
    }


SpatialFiltersDep = Annotated[dict[str, Any], Depends(_spatial_filter_params)]


def _parse_mmsi(raw: str) -> int:
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


@router.get("/coverage")
async def get_data_coverage(request: Request) -> dict[str, Any]:
    """返回平台挂载的全部空间数据有效覆盖范围（AIS / S-101 / S-102 / ERA5 / 台风），供 M12 图上可视化展示。"""
    container = request.app.state.container
    items: list[dict[str, Any]] = []

    if container.ais_repo is not None:
        try:
            meta = await asyncio.to_thread(container.ais_repo.get_coverage_meta)
            if meta.get("bbox"):
                tr = meta.get("time_range") or {}
                items.append({
                    "id": "ais",
                    "label": "历史 AIS 船舶轨迹",
                    "color": "#0284c7",
                    "bbox": meta["bbox"],
                    "time_range": tr,
                    "summary": f"{int(meta.get('row_count') or 0):,} 条记录 · {int(meta.get('vessel_count') or 0):,} 艘船",
                })
        except Exception:  # noqa: BLE001
            pass

    if container.chart_repo is not None:
        try:
            layers = await asyncio.to_thread(container.chart_repo.export_map_layers)
            if layers.get("bounds"):
                items.append({
                    "id": "s101",
                    "label": "S-101 电子海图 (吴淞口)",
                    "color": "#0f766e",
                    "bbox": layers["bounds"],
                    "time_range": None,
                    "summary": f"{len(layers.get('cells') or [])} 幅 ENC 图幅 · {int(layers.get('feature_count') or 0)} 要素",
                })
            s102_boxes = layers.get("s102_bounds") or []
            if s102_boxes:
                lo_lon = min(float(b["min_lon"]) for b in s102_boxes)
                lo_lat = min(float(b["min_lat"]) for b in s102_boxes)
                hi_lon = max(float(b["max_lon"]) for b in s102_boxes)
                hi_lat = max(float(b["max_lat"]) for b in s102_boxes)
                items.append({
                    "id": "s102",
                    "label": "S-102 5m 精细水深格网",
                    "color": "#059669",
                    "bbox": [round(lo_lon, 5), round(lo_lat, 5), round(hi_lon, 5), round(hi_lat, 5)],
                    "boxes": [
                        [float(b["min_lon"]), float(b["min_lat"]), float(b["max_lon"]), float(b["max_lat"])]
                        for b in s102_boxes
                    ],
                    "time_range": None,
                    "summary": f"{len(s102_boxes)} 块 5m 高精度测深格网",
                })
        except Exception:  # noqa: BLE001
            pass

    if container.weather_repo is not None:
        try:
            era5 = await asyncio.to_thread(container.weather_repo.get_era5_coverage)
            if era5 and era5.get("bbox"):
                items.append({
                    "id": "era5",
                    "label": "ERA5 海洋风浪再分析",
                    "color": "#7c3aed",
                    "bbox": era5["bbox"],
                    "time_range": era5.get("time_range"),
                    "summary": f"{int(era5.get('file_count') or 0)} 份风场/海浪 NetCDF (逐时)",
                })
        except Exception:  # noqa: BLE001
            pass

    return {"timezone": "UTC", "datasets": items}


@router.get("/ais/meta")
async def get_ais_meta(ais: AisDep) -> dict[str, Any]:
    meta = await asyncio.to_thread(ais.get_coverage_meta)
    return {
        **meta,
        "port_presets": PORT_PRESETS,
    }


@router.get("/ais/snapshot")
async def get_ais_snapshot(
    ais: AisDep,
    at_time: str | None = None,
    max_age_min: Annotated[int, Query(ge=1, le=240)] = 15,
    min_lon: float | None = None,
    min_lat: float | None = None,
    max_lon: float | None = None,
    max_lat: float | None = None,
    polygon: str | None = None,
    circle_lon: float | None = None,
    circle_lat: float | None = None,
    circle_radius_nm: float | None = None,
    ship_types: str | None = None,
    statuses: str | None = None,
    min_speed: float | None = None,
    max_speed: float | None = None,
    include_missing_speed: bool = False,
    min_draught: float | None = None,
    max_draught: float | None = None,
    include_missing_draught: bool = False,
    mmsi: str | None = None,
    zoom: Annotated[float, Query(ge=1.0, le=20.0)] = 6.0,
    render_mode: str = "auto",
    sort_by: str = "speed_desc",
    page: Annotated[int, Query(ge=1, le=10000)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 25,
) -> dict[str, Any]:
    poly_pts, circle_val = _parse_shape_query(polygon, circle_lon, circle_lat, circle_radius_nm)
    return await _run_validated(
        ais.query_vessel_snapshot,
        at_time=at_time,
        max_age_min=max_age_min,
        min_lon=min_lon,
        min_lat=min_lat,
        max_lon=max_lon,
        max_lat=max_lat,
        polygon=poly_pts,
        circle=circle_val,
        ship_types=_split_csv_param(ship_types),
        statuses=_split_csv_param(statuses),
        min_speed=min_speed,
        max_speed=max_speed,
        include_missing_speed=include_missing_speed,
        min_draught=min_draught,
        max_draught=max_draught,
        include_missing_draught=include_missing_draught,
        mmsi_query=mmsi,
        zoom=zoom,
        render_mode=render_mode,
        sort_by=sort_by,
        page=page,
        page_size=page_size,
    )


@router.get("/ais/vessel/{mmsi}")
async def get_ais_vessel_detail(
    mmsi: str,
    ais: AisDep,
    at_time: str | None = None,
    max_age_min: Annotated[int, Query(ge=1, le=240)] = 15,
) -> dict[str, Any]:
    return await _run_validated(
        ais.get_vessel_detail,
        _parse_mmsi(mmsi),
        at_time=at_time,
        max_age_min=max_age_min,
    )


@router.get("/ais/area")
async def query_ais_period_area(
    ais: AisDep,
    min_lon: float | None = None,
    min_lat: float | None = None,
    max_lon: float | None = None,
    max_lat: float | None = None,
    polygon: str | None = None,
    circle_lon: float | None = None,
    circle_lat: float | None = None,
    circle_radius_nm: float | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    ship_types: str | None = None,
    statuses: str | None = None,
    min_speed: float | None = None,
    max_speed: float | None = None,
    include_missing_speed: bool = False,
    min_draught: float | None = None,
    max_draught: float | None = None,
    include_missing_draught: bool = False,
    page: Annotated[int, Query(ge=1, le=10000)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 25,
) -> dict[str, Any]:
    poly_pts, circle_val = _parse_shape_query(polygon, circle_lon, circle_lat, circle_radius_nm)
    return await _run_validated(
        ais.query_period_area,
        min_lon,
        max_lon,
        min_lat,
        max_lat,
        polygon=poly_pts,
        circle=circle_val,
        start_time=start_time,
        end_time=end_time,
        ship_types=_split_csv_param(ship_types),
        statuses=_split_csv_param(statuses),
        min_speed=min_speed,
        max_speed=max_speed,
        include_missing_speed=include_missing_speed,
        min_draught=min_draught,
        max_draught=max_draught,
        include_missing_draught=include_missing_draught,
        page=page,
        page_size=page_size,
    )


@router.get("/ais/track/{mmsi}")
async def get_ais_vessel_track(
    mmsi: str,
    ais: AisDep,
    start_time: str | None = None,
    end_time: str | None = None,
    gap_minutes: Annotated[float, Query(ge=1.0, le=720.0)] = 30.0,
    limit: Annotated[int, Query(ge=10, le=1000)] = 400,
) -> dict[str, Any]:
    return await _run_validated(
        ais.get_vessel_track_v2,
        _parse_mmsi(mmsi),
        start_time=start_time,
        end_time=end_time,
        limit=limit,
        gap_minutes=gap_minutes,
    )


@router.get("/weather/era5/field")
async def get_era5_weather_field(
    weather: WeatherDep,
    field: str = "wind",
    at_time: str = "2023-07-26 12:00:00",
    min_lon: float | None = None,
    min_lat: float | None = None,
    max_lon: float | None = None,
    max_lat: float | None = None,
    max_dim: Annotated[int, Query(ge=16, le=160)] = 84,
    arrow_target: Annotated[int, Query(ge=6, le=28)] = 16,
) -> dict[str, Any]:
    return await _run_validated(
        weather.get_era5_field,
        field,
        at_time,
        min_lon=min_lon,
        min_lat=min_lat,
        max_lon=max_lon,
        max_lat=max_lat,
        max_dim=max_dim,
        arrow_target=arrow_target,
    )


@router.get("/weather/era5/point")
async def get_era5_weather_point(
    weather: WeatherDep,
    lat: Annotated[float, Query(ge=-90.0, le=90.0)],
    lon: Annotated[float, Query(ge=-180.0, le=180.0)],
    at_time: str = "2023-07-26 12:00:00",
) -> dict[str, Any]:
    return await _run_validated(weather.get_era5_point, lat, lon, at_time)


def _optional_ais_repo(request: Request) -> AISRepository | None:
    container = getattr(request.app.state, "container", None)
    return getattr(container, "ais_repo", None)


async def _safe_ais_meta(request: Request) -> dict[str, Any] | None:
    ais = _optional_ais_repo(request)
    if ais is None:
        return None
    try:
        return await asyncio.to_thread(ais.get_coverage_meta)
    except Exception:  # noqa: BLE001
        return None


@router.get("/weather/typhoons")
async def list_typhoons(
    request: Request,
    weather: WeatherDep,
    basin: str | None = "WP",
    year: int | None = None,
    q: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 120,
) -> dict[str, Any]:
    basin_raw = (basin or "").strip().upper()
    basin_clean = None if (not basin_raw or basin_raw == "ALL") else basin_raw
    q_clean = (q or "").strip() or None
    data = await asyncio.to_thread(
        weather.list_typhoons,
        year=year,
        basin=basin_clean,
        name=q_clean,
        limit=limit,
    )
    ais_meta = await _safe_ais_meta(request)
    items = list(data.get("typhoons") or [])
    # 基于真实 AIS 时间范围与空间覆盖边界判断可联动状态，绝不按年份月份字符串臆断
    for it in items:
        ov = WeatherRepository.check_storm_ais_overlap(it, ais_meta)
        it["ais_linked"] = ov["ais_linked"]
        it["overlap_window"] = ov["overlap_window"]
    items.sort(
        key=lambda it: (
            0 if it.get("ais_linked") else 1,
            -int(str(it.get("start_time") or "0")[:4] or 0),
            -float(it.get("peak_wind_kt") or 0),
        )
    )
    return {
        "typhoons": items,
        "returned_count": len(items),
        "era5_coverage": data.get("era5_coverage"),
        "ais_coverage": {
            "time_range": ais_meta.get("time_range"),
            "bbox": ais_meta.get("bbox"),
        }
        if ais_meta
        else None,
    }


@router.get("/weather/typhoons/{storm}")
async def get_typhoon_detail(
    request: Request,
    storm: str,
    weather: WeatherDep,
) -> dict[str, Any]:
    try:
        track = await asyncio.to_thread(weather.get_typhoon_track, storm.strip())
    except ValueError as exc:
        raise AppError(ErrorCode.NOT_FOUND, str(exc)) from None

    storm_meta = dict(track.get("storm") or {})
    ais_meta = await _safe_ais_meta(request)
    ov = WeatherRepository.check_storm_ais_overlap(storm_meta, ais_meta)
    storm_meta["ais_linked"] = ov["ais_linked"]
    storm_meta["overlap_window"] = ov["overlap_window"]

    return {
        "storm": storm_meta,
        "track": track.get("track") or [],
        "point_count": track.get("point_count", 0),
        "ais_linked": ov["ais_linked"],
        "overlap_window": ov["overlap_window"],
    }


@router.get("/weather/typhoons/{storm}/vessels")
async def screen_typhoon_vessels(
    request: Request,
    storm: str,
    weather: WeatherDep,
    mode: Annotated[str, Query(pattern="^(moment|period)$")] = "moment",
    at_time: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    filter_mode: Annotated[str, Query(pattern="^(r34|r50|r64|radius)$")] = "r34",
    max_distance_nm: Annotated[float, Query(ge=10.0, le=600.0)] = 200.0,
    max_age_min: Annotated[int, Query(ge=1, le=240)] = 15,
    ship_types: str | None = None,
    statuses: str | None = None,
    min_speed: Annotated[float | None, Query(ge=0.0, le=80.0)] = None,
    max_speed: Annotated[float | None, Query(ge=0.0, le=80.0)] = None,
    gap_minutes: Annotated[int, Query(ge=5, le=360)] = 30,
    page: Annotated[int, Query(ge=1, le=500)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 20,
) -> dict[str, Any]:
    """B20-B24: 台风影响船舶筛查（明确区分当前帧 moment 与期间去重 period，支持 R34/R50/R64 风圈与半径、全量计数及分页）。"""
    ais = _optional_ais_repo(request)
    common_kwargs = {
        "filter_mode": filter_mode,
        "max_distance_nm": max_distance_nm,
        "ship_types": _split_csv_param(ship_types),
        "statuses": _split_csv_param(statuses),
        "min_speed": min_speed,
        "max_speed": max_speed,
        "page": page,
        "page_size": page_size,
        "ais_repo": ais,
    }
    if mode == "moment":
        if not at_time:
            raise AppError(ErrorCode.VALIDATION_FAILED, "当前帧筛查 (mode=moment) 必须提供 at_time（UTC）")
        return await _run_validated(
            weather.screen_typhoon_vessels_moment,
            storm.strip(),
            at_time,
            max_age_min=max_age_min,
            **common_kwargs,
        )
    return await _run_validated(
        weather.screen_typhoon_vessels_period,
        storm.strip(),
        start_time=start_time,
        end_time=end_time,
        gap_minutes=gap_minutes,
        **common_kwargs,
    )


@router.get("/weather/vessel-exposure/{mmsi}")
async def get_vessel_along_track_exposure(
    request: Request,
    mmsi: str,
    weather: WeatherDep,
    start_time: str | None = None,
    end_time: str | None = None,
    storm: str | None = None,
    gap_minutes: Annotated[int, Query(ge=5, le=360)] = 30,
    max_points: Annotated[int, Query(ge=20, le=500)] = 240,
    wind_threshold_kt: Annotated[float, Query(ge=5.0, le=120.0)] = 34.0,
    swh_threshold_m: Annotated[float, Query(ge=0.5, le=20.0)] = 4.0,
) -> dict[str, Any]:
    """B13-B19: 单船沿途 ERA5 风速/波高/涌浪时空匹配 + 台风中心距离与风圈比序列 + 缺报不累计的暴露统计。"""
    return await _run_validated(
        weather.analyze_vessel_along_track_weather,
        mmsi.strip(),
        start_time=start_time,
        end_time=end_time,
        storm=storm.strip() if storm and storm.strip() else None,
        gap_minutes=gap_minutes,
        max_points=max_points,
        wind_threshold_kt=wind_threshold_kt,
        swh_threshold_m=swh_threshold_m,
        ais_repo=_optional_ais_repo(request),
    )


@router.post("/weather/vessels-compare")
async def compare_vessels_weather_exposure(
    request: Request,
    payload: VesselExposureCompareRequest,
    weather: WeatherDep,
) -> dict[str, Any]:
    """B25: 同一台风与同一时间窗下多船航行与风浪/风圈暴露对比。"""
    return await _run_validated(
        weather.compare_vessels_exposure,
        payload.mmsis,
        start_time=payload.start_time,
        end_time=payload.end_time,
        storm=payload.storm.strip() if payload.storm and payload.storm.strip() else None,
        gap_minutes=payload.gap_minutes,
        wind_threshold_kt=payload.wind_threshold_kt,
        swh_threshold_m=payload.swh_threshold_m,
        ais_repo=_optional_ais_repo(request),
    )


@router.get("/spatial/grid")
async def get_spatial_grid(
    spatial: SpatialDep,
    filters: SpatialFiltersDep,
    cell_deg: Annotated[float, Query(ge=0.02, le=1.0)] = 0.1,
    metric: Annotated[str, Query(pattern=_GRID_METRIC_PATTERN)] = "density",
) -> dict[str, Any]:
    """C01-C05: 固定地理网格空间统计（去重船数/活动船时/航行距离/时间加权平均航速/船型分布）。"""
    return await _run_validated(spatial.query_spatial_grid, cell_deg=cell_deg, metric=metric, **filters)


@router.get("/spatial/grid/cell")
async def get_spatial_grid_cell_detail(
    spatial: SpatialDep,
    filters: SpatialFiltersDep,
    gx: int,
    gy: int,
    cell_deg: Annotated[float, Query(ge=0.02, le=1.0)] = 0.1,
    page: Annotated[int, Query(ge=1, le=5000)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 20,
) -> dict[str, Any]:
    """C06: 点击任意统计网格查看指标详情及与 C01 100% 同口径的去重船舶分页清单。"""
    return await _run_validated(
        spatial.query_grid_cell_detail,
        gx=gx,
        gy=gy,
        cell_deg=cell_deg,
        page=page,
        page_size=page_size,
        **filters,
    )


@router.get("/spatial/area/trend")
async def get_spatial_area_trend(
    spatial: SpatialDep,
    filters: SpatialFiltersDep,
    bucket: Annotated[str, Query(pattern="^(hour|day)$")] = "hour",
) -> dict[str, Any]:
    """C12: 自定义区域（矩形/圆形/多边形）按小时/天分桶的交通时间趋势，明确区分 no_data 与真实零值。"""
    return await _run_validated(spatial.query_area_trend, bucket=bucket, **filters)


@router.get("/spatial/area/flow-dwell")
async def get_spatial_area_flow_dwell(
    spatial: SpatialDep,
    filters: SpatialFiltersDep,
    dwell_speed_kn: Annotated[float, Query(ge=0.0, le=10.0)] = 1.0,
    min_dwell_minutes: Annotated[int, Query(ge=5, le=1440)] = 30,
    sort_by: Annotated[str, Query(pattern="^(dwell_desc|inside_desc|entries_desc)$")] = "dwell_desc",
    scope: Annotated[str, Query(pattern="^(all|dwelling)$")] = "all",
    page: Annotated[int, Query(ge=1, le=5000)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 20,
) -> dict[str, Any]:
    """C10-C11: 自定义研究海域进入/离开/通过统计与停留时长/停留船舶分析（支持 scope=all|dwelling 分页）。"""
    return await _run_validated(
        spatial.query_area_flow_dwell,
        dwell_speed_kn=dwell_speed_kn,
        min_dwell_minutes=min_dwell_minutes,
        sort_by=sort_by,
        scope=scope,
        page=page,
        page_size=page_size,
        **filters,
    )


@router.get("/spatial/area/flow-dwell/export")
async def export_spatial_area_flow_dwell_csv(
    spatial: SpatialDep,
    filters: SpatialFiltersDep,
    scope: Annotated[str, Query(pattern="^(all|dwelling)$")] = "all",
    dwell_speed_kn: Annotated[float, Query(ge=0.0, le=10.0)] = 1.0,
    min_dwell_minutes: Annotated[int, Query(ge=5, le=1440)] = 30,
    sort_by: Annotated[str, Query(pattern="^(dwell_desc|inside_desc|entries_desc)$")] = "dwell_desc",
) -> Response:
    """C20: 全量无截断导出自定义研究海域全部进出船舶（scope=all）或全部停留船舶（scope=dwelling）CSV。"""
    csv_text, count, filename = await _run_validated(
        spatial.export_area_flow_dwell_csv,
        scope=scope,
        dwell_speed_kn=dwell_speed_kn,
        min_dwell_minutes=min_dwell_minutes,
        sort_by=sort_by,
        **filters,
    )
    return Response(
        content=csv_text.encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Total-Exported": str(count),
            "X-Export-Scope": scope,
        },
    )


@router.get("/spatial/area/report")
async def get_spatial_area_report(
    spatial: SpatialDep,
    filters: SpatialFiltersDep,
    area_name: str = "自定义研究海域",
    dwell_speed_kn: Annotated[float, Query(ge=0.0, le=10.0)] = 1.0,
    min_dwell_minutes: Annotated[int, Query(ge=5, le=1440)] = 30,
    cell_deg: Annotated[float, Query(ge=0.02, le=1.0)] = 0.1,
) -> dict[str, Any]:
    """C13: 一键生成自定义区域分析报告（汇总统计、进出停留、趋势、空间热点与可下载 Markdown）。"""
    return await _run_validated(
        spatial.generate_area_report,
        area_name=area_name.strip()[:60] or "自定义研究海域",
        dwell_speed_kn=dwell_speed_kn,
        min_dwell_minutes=min_dwell_minutes,
        cell_deg=cell_deg,
        **filters,
    )


def _unpack_bbox(bbox: list[float] | None) -> tuple[float | None, float | None, float | None, float | None]:
    if not bbox:
        return None, None, None, None
    if len(bbox) != 4:
        raise AppError(ErrorCode.VALIDATION_FAILED, "bbox 必须为 [min_lon, min_lat, max_lon, max_lat]")
    return float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])


@router.post("/spatial/compare/periods")
async def compare_spatial_periods(
    payload: ComparePeriodsRequest,
    spatial: SpatialDep,
) -> dict[str, Any]:
    """C14 + C16 + C18: 同海域双时段对比、逐格密度增减热力图与航路空间偏移分析。"""
    return await _run_validated(
        spatial.compare_periods,
        start_a=payload.start_a,
        end_a=payload.end_a,
        start_b=payload.start_b,
        end_b=payload.end_b,
        label_a=payload.label_a,
        label_b=payload.label_b,
        **payload.region_kwargs(),
    )


@router.post("/spatial/compare/areas")
async def compare_spatial_areas(
    payload: CompareAreasRequest,
    spatial: SpatialDep,
) -> dict[str, Any]:
    """C15: 同一 UTC 时段下双区域交通对比（含面积归一化密度强度、进出与停留统计）。"""
    return await _run_validated(
        spatial.compare_areas,
        area_a=payload.area_a.model_dump(exclude_none=True),
        area_b=payload.area_b.model_dump(exclude_none=True),
        start_time=payload.start_time,
        end_time=payload.end_time,
        dwell_speed_kn=payload.dwell_speed_kn,
        min_dwell_minutes=payload.min_dwell_minutes,
        **payload.common_kwargs(),
    )


@router.post("/spatial/compare/typhoon")
async def compare_spatial_typhoon_stages(
    payload: CompareTyphoonRequest,
    spatial: SpatialDep,
    weather: WeatherDep,
) -> dict[str, Any]:
    """C17 + C16 + C18: 台风影响前/中/后三阶段交通对比、密度增减图与航路偏移分析。"""
    bw = (payload.before_start, payload.before_end) if (payload.before_start and payload.before_end) else None
    dw = (payload.during_start, payload.during_end) if (payload.during_start and payload.during_end) else None
    aw = (payload.after_start, payload.after_end) if (payload.after_start and payload.after_end) else None
    return await _run_validated(
        spatial.compare_typhoon_stages,
        storm=payload.storm.strip(),
        weather_repo=weather,
        stage_hours=payload.stage_hours,
        impact_mode=payload.impact_mode,
        impact_radius_nm=payload.impact_radius_nm,
        buffer_hours=payload.buffer_hours,
        before_window=bw,
        during_window=dw,
        after_window=aw,
        **payload.region_kwargs(),
    )


# ==================== Phase 1 科研分析与轨迹质控接口 ====================


@router.get("/analytics/models")
async def list_research_models(
    analytics: AnalyticsDep,
    stage: str | None = None,
    include_hash: bool = False,
) -> dict[str, Any]:
    """查询统一科研模型注册表（版本号、环境路径、本机可用性、延迟加载状态及可选 SHA-256 指纹）。"""
    return await _run_validated(
        analytics.list_research_models,
        stage=stage,
        include_hash=include_hash,
    )


@router.get("/analytics/clean-track")
async def clean_vessel_ais_track(
    analytics: AnalyticsDep,
    mmsi: Annotated[str, Query(min_length=1)],
    start_time: str | None = None,
    end_time: str | None = None,
    dataset: str = "ais_all",
    max_points: Annotated[int, Query(ge=50, le=10000)] = 1500,
    enable_local_reversal: bool = True,
) -> dict[str, Any]:
    """非破坏性单船 AIS 跳点与短跳点簇清洗（保留原始轨迹，独立返回清洗轨与剔除跳点明细）。"""
    return await _run_validated(
        analytics.clean_vessel_track,
        mmsi=mmsi,
        start_time=start_time,
        end_time=end_time,
        dataset=dataset,
        max_points=max_points,
        enable_local_reversal=enable_local_reversal,
    )


@router.get("/analytics/seakeeping")
async def assess_vessel_seakeeping(
    analytics: AnalyticsDep,
    mmsi: Annotated[str, Query(min_length=1)],
    start_time: str | None = None,
    end_time: str | None = None,
    storm: str | None = None,
    loa_m: Annotated[float | None, Query(ge=30.0, le=450.0)] = None,
    beam_m: Annotated[float | None, Query(ge=5.0, le=80.0)] = None,
    draught_m: Annotated[float | None, Query(ge=1.0, le=28.0)] = None,
    roll_period_s: Annotated[float | None, Query(ge=4.0, le=35.0)] = None,
    gap_minutes: Annotated[int, Query(ge=5, le=360)] = 30,
    dataset: str = "ais_all",
) -> dict[str, Any]:
    """Phase 4: 沿途 IMO MSC.1/Circ.1228 C1/C2 稳性校核 + 方向性风浪失速/油耗 + ITTC/Fujiwara/SNNM 阻力功估算。"""
    return await _run_validated(
        analytics.assess_vessel_seakeeping,
        mmsi=mmsi,
        start_time=start_time,
        end_time=end_time,
        storm=storm,
        loa_m=loa_m,
        beam_m=beam_m,
        draught_m=draught_m,
        roll_period_s=roll_period_s,
        gap_minutes=gap_minutes,
        dataset=dataset,
    )


# ==================== Phase 5 远海台风多策略避台规划（CVaR-HRL + Rolling DP） ====================


@router.get("/avoidance/scenarios")
async def list_typhoon_avoidance_scenarios(
    avoidance: AvoidanceDep,
) -> dict[str, Any]:
    """列出远海台风避台可用预报场景（8 场台风）、预设代表航线与 CVaR 风险偏好模型状态。"""
    return await _run_validated(avoidance.list_scenarios)


@router.post("/avoidance/plan")
async def plan_typhoon_avoidance_route(
    payload: TyphoonAvoidancePlanRequest,
    avoidance: AvoidanceDep,
) -> dict[str, Any]:
    """运行 CVaR-HRL 多策略避台 + Rolling DP 走廊绕航 + 原航线跟航三方案因果对比推演。"""
    return await _run_validated(
        avoidance.plan_typhoon_avoidance,
        storm_id=payload.storm_id,
        route_id=payload.route_id,
        origin_lon=payload.origin_lon,
        origin_lat=payload.origin_lat,
        dest_lon=payload.dest_lon,
        dest_lat=payload.dest_lat,
        depart_time_utc=payload.depart_time_utc,
        risk_alpha=payload.risk_alpha,
        forecast_source=payload.forecast_source,
    )
