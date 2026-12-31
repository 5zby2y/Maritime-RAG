"""HTTP endpoints for shore-based VTS electronic chart display, S-102 depth inspection, and interactive routing."""

from __future__ import annotations

import asyncio
import math
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from ..common.exceptions import AppError, ErrorCode
from ..repository.chart_repo import ChartRepository
from ..service.routing_service import RoutingService

router = APIRouter(prefix="/api/chart", tags=["Chart & VTS"])


def get_chart_repo(request: Request) -> ChartRepository:
    repo = request.app.state.container.chart_repo
    if repo is None:
        raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "S-100 电子海图仓储未初始化")
    return repo


def get_routing_service(request: Request) -> RoutingService:
    svc = request.app.state.container.routing_service
    if svc is None:
        raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "S-100 路径规划服务未初始化")
    return svc


ChartDep = Annotated[ChartRepository, Depends(get_chart_repo)]
RoutingDep = Annotated[RoutingService, Depends(get_routing_service)]


class RouteTargetPayload(BaseModel):
    id: str = "VIS_042"
    name: str | None = None
    ship_type: str | None = None
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    cog: float = Field(default=0.0, ge=0.0, le=360.0)
    sog: float = Field(default=0.0, ge=0.0, le=60.0)
    avoid_side: Literal["astern", "any"] = "astern"


class NoGoZonePayload(BaseModel):
    id: str | None = None
    label: str | None = None
    lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    radius_nm: float = Field(default=0.25, gt=0.0, le=20.0)
    polygon: list[list[float]] | None = None


class RouteCandidatesRequest(BaseModel):
    own_ship_name: str | None = None
    start_lat: float = Field(ge=-90.0, le=90.0)
    start_lon: float = Field(ge=-180.0, le=180.0)
    goal_lat: float = Field(ge=-90.0, le=90.0)
    goal_lon: float = Field(ge=-180.0, le=180.0)
    draft_m: float = Field(default=7.5, ge=0.0, le=40.0)
    tide_m: float = Field(default=0.5, ge=-10.0, le=20.0)
    squat_m: float = Field(default=0.0, ge=0.0, le=5.0)
    safety_margin_m: float = Field(default=0.8, ge=0.0, le=10.0)
    max_speed_kn: float = Field(default=10.0, gt=0.5, le=40.0)
    min_dcpa_nm: float = Field(default=0.4, ge=0.05, le=10.0)
    dynamic_targets: list[RouteTargetPayload] = Field(default_factory=list)
    no_go_zones: list[NoGoZonePayload] = Field(default_factory=list)


class RouteProfileRequest(BaseModel):
    waypoints: list[list[float]] = Field(min_length=2, max_length=200)
    draft_m: float = Field(default=7.5, ge=0.0, le=40.0)
    tide_m: float = Field(default=0.5, ge=-10.0, le=20.0)
    squat_m: float = Field(default=0.0, ge=0.0, le=5.0)
    safety_margin_m: float = Field(default=0.8, ge=0.0, le=10.0)
    num_samples: int = Field(default=96, ge=12, le=200)


class SelectPlanRequest(BaseModel):
    plan_id: str = Field(min_length=1)
    session_id: str | None = None
    override_max_speed_kn: float | None = Field(default=None, gt=0.5, le=40.0)
    min_dcpa_nm: float | None = Field(default=None, ge=0.05, le=10.0)
    colregs_role: Literal["normal", "give_way", "stand_on", "head_on", "overtaking"] = "normal"
    legal_citations: list[str] = Field(default_factory=list)
    rationale: str = ""
    draft_m: float | None = Field(default=None, ge=0.0, le=40.0)
    tide_m: float | None = Field(default=None, ge=-10.0, le=20.0)
    safety_margin_m: float | None = Field(default=None, ge=0.0, le=10.0)
    no_go_zones: list[NoGoZonePayload] | None = None
    dynamic_targets: list[RouteTargetPayload] | None = None


class ReviewDecisionRequest(BaseModel):
    action: Literal["approve", "reject"]
    reviewer: str = Field(default="VTS值班员", max_length=60)
    comment: str = Field(default="", max_length=300)


@router.get("/overview")
async def chart_overview(chart: ChartDep, routing: RoutingDep) -> dict[str, Any]:
    datasets = await asyncio.to_thread(chart.list_chart_datasets)
    try:
        coverage = await asyncio.to_thread(routing.get_routing_coverage)
    except FileNotFoundError:
        coverage = None
    return {"datasets": datasets, "routing_coverage": coverage}


@router.get("/layers")
async def chart_layers(chart: ChartDep) -> dict[str, Any]:
    return await asyncio.to_thread(chart.export_map_layers)


@router.get("/depth")
async def query_point_depth(
    chart: ChartDep,
    lat: Annotated[float, Query(ge=-90.0, le=90.0)],
    lon: Annotated[float, Query(ge=-180.0, le=180.0)],
    draft_m: Annotated[float | None, Query(ge=0.0, le=40.0)] = 7.5,
    tide_m: Annotated[float, Query(ge=-10.0, le=20.0)] = 0.5,
    safety_margin_m: Annotated[float, Query(ge=0.0, le=10.0)] = 0.8,
) -> dict[str, Any]:
    depth = await asyncio.to_thread(
        chart.query_s102_depth,
        lat,
        lon,
        draft_m=draft_m,
        tide_m=tide_m,
        safety_margin_m=safety_margin_m,
    )
    nearby = await asyncio.to_thread(
        chart.query_chart_features,
        lat=lat,
        lon=lon,
        radius_nm=0.15,
        feature_types=["navigation", "hazard"],
        limit=6,
    )
    return {"depth": depth, "nearby_features": nearby.get("features") or []}


@router.post("/route/candidates")
async def create_route_candidates(body: RouteCandidatesRequest, routing: RoutingDep) -> dict[str, Any]:
    targets = [t.model_dump(exclude_none=True) for t in body.dynamic_targets] if body.dynamic_targets else None
    zones = [z.model_dump(exclude_none=True) for z in body.no_go_zones] if body.no_go_zones else None
    return await asyncio.to_thread(
        routing.generate_route_candidates,
        body.start_lat,
        body.start_lon,
        body.goal_lat,
        body.goal_lon,
        draft_m=body.draft_m,
        tide_m=body.tide_m,
        squat_m=body.squat_m,
        safety_margin_m=body.safety_margin_m,
        max_speed_kn=body.max_speed_kn,
        min_dcpa_nm=body.min_dcpa_nm,
        dynamic_targets=targets,
        no_go_zones=zones,
    )


@router.post("/route/profile")
async def get_route_profile(body: RouteProfileRequest, chart: ChartDep) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            chart.sample_route_profile,
            body.waypoints,
            draft_m=body.draft_m,
            tide_m=body.tide_m,
            squat_m=body.squat_m,
            safety_margin_m=body.safety_margin_m,
            num_samples=body.num_samples,
        )
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


@router.post("/route/select")
async def select_route_plan(body: SelectPlanRequest, routing: RoutingDep) -> dict[str, Any]:
    zones = (
        [z.model_dump(exclude_none=True) for z in body.no_go_zones]
        if body.no_go_zones is not None
        else None
    )
    targets = (
        [t.model_dump(exclude_none=True) for t in body.dynamic_targets]
        if body.dynamic_targets is not None
        else None
    )
    try:
        return await asyncio.to_thread(
            routing.select_and_validate_plan,
            body.plan_id,
            override_max_speed_kn=body.override_max_speed_kn,
            min_dcpa_nm=body.min_dcpa_nm,
            colregs_role=body.colregs_role,
            legal_citations=body.legal_citations,
            rationale=body.rationale,
            draft_m=body.draft_m,
            tide_m=body.tide_m,
            safety_margin_m=body.safety_margin_m,
            no_go_zones=zones,
            dynamic_targets=targets,
            session_id=body.session_id,
        )
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None


@router.get("/plans/recent")
async def recent_plans(
    routing: RoutingDep,
    limit: Annotated[int, Query(ge=1, le=30)] = 9,
) -> dict[str, Any]:
    items = await asyncio.to_thread(routing.list_recent_plans, limit=limit)
    return {"items": items}


@router.get("/decisions")
async def list_decisions(
    routing: RoutingDep,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int | None, Query(ge=1, le=100)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    status: Annotated[Literal["all", "passed", "pending", "approved", "blocked"], Query()] = "all",
    session_id: str | None = None,
) -> dict[str, Any]:
    effective_size = page_size if page_size is not None else limit
    offset = (page - 1) * effective_size
    status_filter = None if status == "all" else status
    total = await asyncio.to_thread(
        routing.count_decisions,
        session_id=session_id,
        status_filter=status_filter,
    )
    items = await asyncio.to_thread(
        routing.list_decisions,
        limit=effective_size,
        offset=offset,
        session_id=session_id,
        status_filter=status_filter,
    )
    total_pages = max(1, math.ceil(total / effective_size)) if total > 0 else 1
    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": effective_size,
        "total_pages": total_pages,
    }


@router.get("/decisions/{decision_id}")
async def get_decision_detail(decision_id: str, routing: RoutingDep) -> dict[str, Any]:
    item = await asyncio.to_thread(routing.get_decision, decision_id)
    if item is None:
        raise AppError(ErrorCode.NOT_FOUND, f"未找到决策单：{decision_id}")
    return item


@router.delete("/decisions/{decision_id}")
async def delete_decision_item(decision_id: str, routing: RoutingDep) -> dict[str, Any]:
    deleted = await asyncio.to_thread(routing.delete_decision, decision_id)
    if not deleted:
        raise AppError(ErrorCode.NOT_FOUND, f"未找到决策单：{decision_id}")
    return {"deleted": True, "decision_id": decision_id}


@router.post("/decisions/{decision_id}/review")
async def review_decision_item(
    decision_id: str,
    body: ReviewDecisionRequest,
    routing: RoutingDep,
) -> dict[str, Any]:
    try:
        updated = await asyncio.to_thread(
            routing.review_decision,
            decision_id,
            action=body.action,
            reviewer=body.reviewer,
            comment=body.comment,
        )
    except ValueError as exc:
        raise AppError(ErrorCode.VALIDATION_FAILED, str(exc)) from None
    if updated is None:
        raise AppError(ErrorCode.NOT_FOUND, f"未找到决策单：{decision_id}")
    return updated


@router.delete("/decisions")
async def clear_decision_items(
    routing: RoutingDep,
    status: Annotated[Literal["all", "passed", "pending", "approved", "blocked"], Query()] = "all",
    session_id: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    status_filter = None if status == "all" else status
    count = await asyncio.to_thread(
        routing.clear_decisions,
        session_id=session_id,
        status_filter=status_filter,
    )
    return {"deleted_count": count, "status": status}
