"""HTTP endpoints for AIS vessel situation and typhoon/marine weather situation layers on the VTS dashboard."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from ..common.exceptions import AppError, ErrorCode
from ..repository.ais_repo import AISRepository
from ..repository.weather_repo import WeatherRepository

router = APIRouter(prefix="/api/vts", tags=["VTS Situation"])


class VesselExposureCompareRequest(BaseModel):
    mmsis: list[str] = Field(min_length=1, max_length=10)
    start_time: str | None = None
    end_time: str | None = None
    storm: str | None = None
    gap_minutes: int = Field(default=30, ge=5, le=360)
    wind_threshold_kt: float = Field(default=34.0, ge=5.0, le=120.0)
    swh_threshold_m: float = Field(default=4.0, ge=0.5, le=20.0)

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


AisDep = Annotated[AISRepository, Depends(get_ais_repo)]
WeatherDep = Annotated[WeatherRepository, Depends(get_weather_repo)]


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
    try:
        return await asyncio.to_thread(
            ais.query_vessel_snapshot,
            at_time=at_time,
            max_age_min=max_age_min,
            min_lon=min_lon,
            min_lat=min_lat,
            max_lon=max_lon,
            max_lat=max_lat,
            polygon=_parse_polygon_param(polygon),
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
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


@router.get("/ais/vessel/{mmsi}")
async def get_ais_vessel_detail(
    mmsi: str,
    ais: AisDep,
    at_time: str | None = None,
    max_age_min: Annotated[int, Query(ge=1, le=240)] = 15,
) -> dict[str, Any]:
    try:
        mmsi_int = int(mmsi.strip())
        return await asyncio.to_thread(
            ais.get_vessel_detail,
            mmsi_int,
            at_time=at_time,
            max_age_min=max_age_min,
        )
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


@router.get("/ais/area")
async def query_ais_period_area(
    ais: AisDep,
    min_lon: float | None = None,
    min_lat: float | None = None,
    max_lon: float | None = None,
    max_lat: float | None = None,
    polygon: str | None = None,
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
    try:
        return await asyncio.to_thread(
            ais.query_period_area,
            min_lon,
            max_lon,
            min_lat,
            max_lat,
            polygon=_parse_polygon_param(polygon),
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
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


@router.get("/ais/track/{mmsi}")
async def get_ais_vessel_track(
    mmsi: str,
    ais: AisDep,
    start_time: str | None = None,
    end_time: str | None = None,
    gap_minutes: Annotated[float, Query(ge=1.0, le=720.0)] = 30.0,
    limit: Annotated[int, Query(ge=10, le=1000)] = 400,
) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            ais.get_vessel_track_v2,
            int(mmsi.strip()),
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            gap_minutes=gap_minutes,
        )
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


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
    try:
        return await asyncio.to_thread(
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
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


@router.get("/weather/era5/point")
async def get_era5_weather_point(
    weather: WeatherDep,
    lat: Annotated[float, Query(ge=-90.0, le=90.0)],
    lon: Annotated[float, Query(ge=-180.0, le=180.0)],
    at_time: str = "2023-07-26 12:00:00",
) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(weather.get_era5_point, lat, lon, at_time)
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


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
    include_impact: bool = False,
    max_distance_nm: Annotated[float, Query(ge=20.0, le=500.0)] = 200.0,
    limit: Annotated[int, Query(ge=1, le=120)] = 60,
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

    impact: dict[str, Any] | None = None
    impact_status = "not_requested"
    if include_impact:
        if not ov["ais_linked"]:
            impact_status = "outside_coverage"
        else:
            try:
                imp_raw = await asyncio.to_thread(
                    weather.query_typhoon_impact,
                    storm.strip(),
                    max_distance_nm=max_distance_nm,
                    limit=limit,
                )
                impact = imp_raw
                impact_status = "ok" if imp_raw.get("closest_vessels") else "zero_hits"
            except ValueError as exc:
                raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None

    return {
        "storm": storm_meta,
        "track": track.get("track") or [],
        "point_count": track.get("point_count", 0),
        "ais_linked": ov["ais_linked"],
        "overlap_window": ov["overlap_window"],
        "impact_status": impact_status,
        "impact": impact,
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
    gap_minutes: Annotated[int, Query(ge=5, le=360)] = 60,
    page: Annotated[int, Query(ge=1, le=500)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 20,
) -> dict[str, Any]:
    """B20-B24: 台风影响船舶筛查（明确区分当前帧 moment 与期间去重 period，支持 R34/R50/R64 风圈与半径、全量计数及分页）。"""
    ais = _optional_ais_repo(request)
    try:
        if mode == "moment":
            if not at_time:
                raise ValueError("当前帧筛查 (mode=moment) 必须提供 at_time（UTC）")
            return await asyncio.to_thread(
                weather.screen_typhoon_vessels_moment,
                storm.strip(),
                at_time,
                filter_mode=filter_mode,
                max_distance_nm=max_distance_nm,
                max_age_min=max_age_min,
                ship_types=_split_csv_param(ship_types),
                statuses=_split_csv_param(statuses),
                min_speed=min_speed,
                max_speed=max_speed,
                page=page,
                page_size=page_size,
                ais_repo=ais,
            )
        return await asyncio.to_thread(
            weather.screen_typhoon_vessels_period,
            storm.strip(),
            filter_mode=filter_mode,
            max_distance_nm=max_distance_nm,
            start_time=start_time,
            end_time=end_time,
            ship_types=_split_csv_param(ship_types),
            statuses=_split_csv_param(statuses),
            min_speed=min_speed,
            max_speed=max_speed,
            gap_minutes=gap_minutes,
            page=page,
            page_size=page_size,
            ais_repo=ais,
        )
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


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
    ais = _optional_ais_repo(request)
    try:
        return await asyncio.to_thread(
            weather.analyze_vessel_along_track_weather,
            mmsi.strip(),
            start_time=start_time,
            end_time=end_time,
            storm=storm.strip() if storm and storm.strip() else None,
            gap_minutes=gap_minutes,
            max_points=max_points,
            wind_threshold_kt=wind_threshold_kt,
            swh_threshold_m=swh_threshold_m,
            ais_repo=ais,
        )
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


@router.post("/weather/vessels-compare")
async def compare_vessels_weather_exposure(
    request: Request,
    payload: VesselExposureCompareRequest,
    weather: WeatherDep,
) -> dict[str, Any]:
    """B25: 同一台风与同一时间窗下多船航行与风浪/风圈暴露对比。"""
    ais = _optional_ais_repo(request)
    try:
        return await asyncio.to_thread(
            weather.compare_vessels_exposure,
            payload.mmsis,
            start_time=payload.start_time,
            end_time=payload.end_time,
            storm=payload.storm.strip() if payload.storm and payload.storm.strip() else None,
            gap_minutes=payload.gap_minutes,
            wind_threshold_kt=payload.wind_threshold_kt,
            swh_threshold_m=payload.swh_threshold_m,
            ais_repo=ais,
        )
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None
