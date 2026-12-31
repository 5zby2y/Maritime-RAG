"""HTTP endpoints for AIS vessel situation and typhoon/marine weather situation layers on the VTS dashboard."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request

from ..common.exceptions import AppError, ErrorCode
from ..repository.ais_repo import AISRepository
from ..repository.weather_repo import WeatherRepository

router = APIRouter(prefix="/api/vts", tags=["VTS Situation"])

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


@router.get("/weather/typhoons")
async def list_typhoons(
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
    items = list(data.get("typhoons") or [])
    # 优先置顶与本地 AIS 时间窗口（2023-06~07）重合的台风，便于一键体验风圈+受影响船联动
    for it in items:
        st = str(it.get("start_time") or "")
        en = str(it.get("end_time") or "")
        it["ais_linked"] = ("2023-07" in st) or ("2023-07" in en) or ("2023-06-30" in en)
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
    }


@router.get("/weather/typhoons/{storm}")
async def get_typhoon_detail(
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

    impact: dict[str, Any] | None = None
    storm_meta = track.get("storm") or {}
    st = str(storm_meta.get("start_time") or "")
    en = str(storm_meta.get("end_time") or "")
    overlaps_ais = ("2023-06" in st) or ("2023-07" in st) or ("2023-06" in en) or ("2023-07" in en)
    if include_impact and overlaps_ais:
        try:
            imp_raw = await asyncio.to_thread(
                weather.query_typhoon_impact,
                storm.strip(),
                max_distance_nm=max_distance_nm,
                limit=limit,
            )
            if imp_raw.get("closest_vessels"):
                impact = imp_raw
        except Exception:  # noqa: BLE001
            impact = None

    return {
        "storm": track.get("storm"),
        "track": track.get("track") or [],
        "point_count": track.get("point_count", 0),
        "impact": impact,
    }
