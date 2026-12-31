"""AIS v2 单元测试与 FastAPI 接口集成测试（覆盖 PRD v2 准确性、分页、聚合、断线与时刻/时段口径）。"""

from __future__ import annotations

from pathlib import Path

import duckdb
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backends.app.config.container import AppContainer
from backends.app.config.settings import Settings
from backends.app.controller import vts_controller
from backends.app.handler.exception_handler import install_exception_handlers
from backends.app.repository.ais_repo import AISRepository


def _create_synthetic_ais_dir(tmp_path: Path) -> Path:
    ais_dir = tmp_path / "ais" / "2023" / "07"
    ais_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = ais_dir / "ais_2023_07.parquet"

    rows: list[tuple[object, ...]] = [
        # Ship A (413000001): 10:00 -> 10:10 -> 10:20(future relative to 10:12)
        (413000001, "2023-07-15 10:00:00", 118.00, 24.00, 10.0, 90.0, "机动船在航", 8.5, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (413000001, "2023-07-15 10:10:00", 118.20, 24.20, 12.0, 95.0, "机动船在航", 8.5, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (413000001, "2023-07-15 10:20:00", 119.90, 25.90, 14.0, 45.0, "机动船在航", 8.5, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        # Ship B (413000002): only present on July 10 & July 12 (absent at 2023-07-15 10:12)
        (413000002, "2023-07-10 08:00:00", 118.30, 24.30, 9.0, 180.0, "机动船在航", 10.0, "FUZHOU", "Tanker", "Open_Sea", "Open_Sea"),
        (413000002, "2023-07-12 09:00:00", 118.35, 24.35, 0.0, 0.0, "锚泊", 0.0, "FUZHOU", "Tanker", "FUZHOU", "In_Port_Stopped"),
        # Ship C (413000003): track with 45-minute missing-report gap (10:02 -> 10:47)
        (413000003, "2023-07-15 10:00:00", 118.10, 24.10, 8.0, 45.0, "机动船在航", 6.0, "KAOHSIUNG", "Bulk", "Open_Sea", "Open_Sea"),
        (413000003, "2023-07-15 10:01:00", 118.11, 24.11, 8.5, 45.0, "机动船在航", 6.0, "KAOHSIUNG", "Bulk", "Open_Sea", "Open_Sea"),
        (413000003, "2023-07-15 10:02:00", 118.12, 24.12, 9.0, 45.0, "机动船在航", 6.0, "KAOHSIUNG", "Bulk", "Open_Sea", "Open_Sea"),
        (413000003, "2023-07-15 10:47:00", 118.25, 24.25, 11.0, 50.0, "机动船在航", 6.0, "KAOHSIUNG", "Bulk", "Open_Sea", "Open_Sea"),
        (413000003, "2023-07-15 10:48:00", 118.26, 24.26, 11.5, 50.0, "机动船在航", 6.0, "KAOHSIUNG", "Bulk", "Open_Sea", "Open_Sea"),
        # Ship D (413000004): inside rect [117.0, 23.0, 117.5, 23.5] at 09:00, left rect by 10:10
        (413000004, "2023-07-15 09:00:00", 117.20, 23.20, 10.0, 90.0, "机动船在航", 7.0, "SHANTOU", "General_Cargo", "Open_Sea", "Open_Sea"),
        (413000004, "2023-07-15 09:10:00", 117.30, 23.25, 10.5, 90.0, "机动船在航", 7.0, "SHANTOU", "General_Cargo", "Open_Sea", "Open_Sea"),
        (413000004, "2023-07-15 10:10:00", 119.50, 24.80, 11.0, 90.0, "机动船在航", 7.0, "SHANTOU", "General_Cargo", "Open_Sea", "Open_Sea"),
        # Ship E (413000005): stationary (speed=0.0, draught=0 missing) inside rect at 10:10
        (413000005, "2023-07-15 10:10:00", 117.25, 23.25, 0.0, 120.0, "锚泊", 0.0, "SHANTOU", "Gas_Carrier", "SHANTOU", "In_Port_Stopped"),
    ]

    # Add 40 vessels in Taiwan Strait box [119.0, 24.0, 120.0, 25.0] at 2023-07-15 10:11:00 for pagination & clustering tests
    for idx in range(40):
        mmsi = 413100000 + idx
        lon = 119.05 + (idx % 10) * 0.08
        lat = 24.05 + (idx // 10) * 0.15
        ship_class = ["Container", "Tanker", "Bulk", "General_Cargo"][idx % 4]
        speed = round(2.0 + idx * 0.3, 2)
        draught = 0.0 if idx % 5 == 0 else round(5.0 + (idx % 8), 1)
        rows.append(
            (mmsi, "2023-07-15 10:11:00", lon, lat, speed, float((idx * 15) % 360), "机动船在航", draught, "XIAMEN", ship_class, "Open_Sea", "Open_Sea")
        )

    conn = duckdb.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE ais_tmp (
            mmsi BIGINT,
            updatetime TIMESTAMP,
            lon DOUBLE,
            lat DOUBLE,
            speed DOUBLE,
            course DOUBLE,
            status VARCHAR,
            draught DOUBLE,
            destination VARCHAR,
            ship_class VARCHAR,
            matched_port VARCHAR,
            port_event VARCHAR
        )
        """
    )
    conn.executemany(
        "INSERT INTO ais_tmp VALUES (?, CAST(? AS TIMESTAMP), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.execute(f"COPY ais_tmp TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    conn.close()
    return tmp_path / "ais"


def test_ais_v2_snapshot_no_future_and_no_average(tmp_path: Path) -> None:
    """严禁使用未来报位填充过去时刻，严禁使用历史平均经纬度作为船位。"""
    repo = AISRepository(_create_synthetic_ais_dir(tmp_path))
    snap = repo.query_vessel_snapshot(
        at_time="2023-07-15 10:12:00",
        max_age_min=15,
        min_lon=117.8,
        min_lat=23.8,
        max_lon=118.5,
        max_lat=24.5,
        zoom=11.0,
    )
    assert snap["render_mode"] == "vessels"
    by_mmsi = {int(v["mmsi"]): v for v in snap["vessels"]}
    assert 413000001 in by_mmsi
    ship_a = by_mmsi[413000001]
    # 必须严格等于 10:10:00 的真实报位 (118.20, 24.20)，绝非均值 (118.10, 24.10) 或未来点 (119.90, 25.90)
    assert ship_a["lon"] == 118.2
    assert ship_a["lat"] == 24.2
    assert ship_a["report_time"] == "2023-07-15 10:10:00"
    assert ship_a["age_sec"] == 120


def test_ais_v2_detail_absent_at_time_and_available_dates(tmp_path: Path) -> None:
    """当前时刻无报位的船舶应清晰返回无报位、有记录日期列表及最近可跳转时刻。"""
    repo = AISRepository(_create_synthetic_ais_dir(tmp_path))
    detail = repo.get_vessel_detail(413000002, at_time="2023-07-15 10:12:00", max_age_min=15)
    assert detail["found"] is True
    assert detail["present_at_time"] is False
    assert detail["at_time_state"] is None
    assert detail["available_dates"] == ["2023-07-10", "2023-07-12"]
    assert detail["nearest_report_time"] == "2023-07-12 09:00:00"

    missing = repo.get_vessel_detail(999999999, at_time="2023-07-15 10:12:00")
    assert missing["found"] is False
    assert missing["at_time_state"] is None


def test_ais_v2_40_vessels_pagination_cluster_sum_and_filters(tmp_path: Path) -> None:
    """覆盖 40 船真分页（可选第 31 艘）、服务端网格聚合计数精确守恒、吃水缺失单独控制与覆盖外判定。"""
    repo = AISRepository(_create_synthetic_ais_dir(tmp_path))
    # 远缩放聚合模式 + 第 2 页（每页 25 条，第 31 艘在第 2 页第 6 条）
    snap_p2 = repo.query_vessel_snapshot(
        at_time="2023-07-15 10:12:00",
        max_age_min=15,
        min_lon=119.0,
        min_lat=24.0,
        max_lon=120.0,
        max_lat=25.0,
        zoom=6.5,
        page=2,
        page_size=25,
    )
    assert snap_p2["coverage_status"] == "covered"
    assert snap_p2["render_mode"] == "clusters"
    assert snap_p2["total_in_view"] == 41  # 40 + Ship D at (119.5, 24.8)
    assert sum(c["count"] for c in snap_p2["clusters"]) == snap_p2["total_in_view"]
    assert snap_p2["page"] == 2 and snap_p2["total_pages"] == 2
    assert len(snap_p2["list_items"]) == 16  # 41 - 25 = 16

    # 吃水筛选：排除缺失 vs 包含缺失
    no_missing = repo.query_vessel_snapshot(
        at_time="2023-07-15 10:12:00",
        min_lon=119.0,
        min_lat=24.0,
        max_lon=120.0,
        max_lat=25.0,
        min_draught=5.0,
        include_missing_draught=False,
        zoom=11.0,
    )
    with_missing = repo.query_vessel_snapshot(
        at_time="2023-07-15 10:12:00",
        min_lon=119.0,
        min_lat=24.0,
        max_lon=120.0,
        max_lat=25.0,
        min_draught=5.0,
        include_missing_draught=True,
        zoom=11.0,
    )
    assert with_missing["total_in_view"] == no_missing["total_in_view"] + 8  # 40 / 5 = 8 missing draught ships
    assert no_missing["missing_draught_in_view"] == 8

    # 吴淞口区域必须识别为 outside_coverage
    outside = repo.query_vessel_snapshot(
        at_time="2023-07-15 10:12:00",
        min_lon=121.48,
        min_lat=31.30,
        max_lon=121.76,
        max_lat=31.45,
        zoom=12.0,
    )
    assert outside["coverage_status"] == "outside_coverage"
    assert outside["total_in_view"] == 0


def test_ais_v2_track_gap_detection(tmp_path: Path) -> None:
    """超过 30 分钟的 AIS 报位缺失区间必须拆分为独立轨迹段并记录 gap 详情。"""
    repo = AISRepository(_create_synthetic_ais_dir(tmp_path))
    track = repo.get_vessel_track_v2(
        413000003,
        start_time="2023-07-15 09:50:00",
        end_time="2023-07-15 11:00:00",
        gap_minutes=30.0,
    )
    assert track["total_points"] == 5
    assert track["gap_count"] == 1
    assert track["segment_count"] == 2
    assert track["gaps"][0]["duration_min"] == 45.0
    assert [p["segment_id"] for p in track["points"]] == [0, 0, 0, 1, 1]
    assert track["total_distance_nm"] > 0


def test_ais_v2_rectangle_moment_vs_period_distinction(tmp_path: Path) -> None:
    """同一矩形区域内，时刻在场口径与时段去重口径必须严格区分（进入后离开的船仅出现在时段列表）。"""
    repo = AISRepository(_create_synthetic_ais_dir(tmp_path))
    moment = repo.query_vessel_snapshot(
        at_time="2023-07-15 10:12:00",
        max_age_min=15,
        min_lon=117.0,
        min_lat=23.0,
        max_lon=117.5,
        max_lat=23.5,
        zoom=12.0,
    )
    period = repo.query_period_area(
        117.0,
        117.5,
        23.0,
        23.5,
        start_time="2023-07-15 08:00:00",
        end_time="2023-07-15 10:15:00",
    )
    assert moment["total_in_view"] == 1
    assert int(moment["list_items"][0]["mmsi"]) == 413000005
    # 0 节静止船舶的 speed=0.0 必须保留，不能误判为缺失
    assert moment["list_items"][0]["speed"] == 0.0

    assert period["total_vessels"] == 2
    period_by_mmsi = {int(v["mmsi"]): v for v in period["vessels"]}
    assert set(period_by_mmsi.keys()) == {413000004, 413000005}
    # 时段内 Ship D 的位置必须是其在区域内最后一条真实报位 (117.30, 23.25)，绝非均值 (117.25, 23.225)
    assert period_by_mmsi[413000004]["lon"] == 117.3
    assert period_by_mmsi[413000004]["lat"] == 23.25


def test_ais_v2_fastapi_endpoints(tmp_path: Path) -> None:
    """验证 /api/vts/ais/meta、snapshot、vessel、track、area 全部 HTTP 接口及参数校验。"""
    repo = AISRepository(_create_synthetic_ais_dir(tmp_path))
    app = FastAPI()
    app.state.container = AppContainer(settings=Settings(), ais_repo=repo)
    install_exception_handlers(app)
    app.include_router(vts_controller.router)
    client = TestClient(app)

    meta_res = client.get("/api/vts/ais/meta")
    assert meta_res.status_code == 200
    meta = meta_res.json()
    assert meta["timezone"] == "UTC"
    assert meta["vessel_count"] == 45
    assert len(meta["bbox"]) == 4

    snap_res = client.get(
        "/api/vts/ais/snapshot",
        params={"at_time": "2023-07-15 10:12:00", "ship_types": "Container,Tanker", "zoom": 10.5},
    )
    assert snap_res.status_code == 200
    assert snap_res.json()["render_mode"] == "vessels"

    detail_res = client.get("/api/vts/ais/vessel/413000001", params={"at_time": "2023-07-15 10:12:00"})
    assert detail_res.status_code == 200 and detail_res.json()["present_at_time"] is True

    track_res = client.get(
        "/api/vts/ais/track/413000003",
        params={"start_time": "2023-07-15 09:50:00", "end_time": "2023-07-15 11:00:00", "gap_minutes": 30},
    )
    assert track_res.status_code == 200 and track_res.json()["gap_count"] == 1

    area_res = client.get(
        "/api/vts/ais/area",
        params={
            "min_lon": 117.0,
            "min_lat": 23.0,
            "max_lon": 117.5,
            "max_lat": 23.5,
            "start_time": "2023-07-15 08:00:00",
            "end_time": "2023-07-15 10:15:00",
        },
    )
    assert area_res.status_code == 200 and area_res.json()["total_vessels"] == 2

    # 非法 MMSI 返回 422
    bad_mmsi = client.get("/api/vts/ais/vessel/not_a_number")
    assert bad_mmsi.status_code == 422

    # 覆盖范围总览接口 M12
    cov_res = client.get("/api/vts/coverage")
    assert cov_res.status_code == 200
    datasets = cov_res.json()["datasets"]
    assert any(d["id"] == "ais" and len(d["bbox"]) == 4 for d in datasets)


def test_ais_v2_polygon_exact_point_in_polygon(tmp_path: Path) -> None:
    """多边形选船必须严格按点在多边形内过滤（剔除外包矩形角落中的外部船，时段末位取多边形内真实报位）。"""
    repo = AISRepository(_create_synthetic_ais_dir(tmp_path))
    # 三角形 [(117.0, 23.0), (117.45, 23.0), (117.0, 23.45)]：
    # Ship D 09:00=(117.20, 23.20) 在三角形内 (0.20+0.20=0.40<0.45)，09:10=(117.30, 23.25) 在三角形外 (0.55>0.45)
    # Ship E 10:10=(117.25, 23.25) 在外包矩形内但在三角形外 (0.50>0.45)
    tri = [[117.0, 23.0], [117.45, 23.0], [117.0, 23.45]]

    moment = repo.query_vessel_snapshot(at_time="2023-07-15 10:12:00", max_age_min=15, polygon=tri, zoom=12.0)
    assert moment["total_in_view"] == 0

    period = repo.query_period_area(
        polygon=tri,
        start_time="2023-07-15 08:00:00",
        end_time="2023-07-15 10:15:00",
    )
    assert period["shape"] == "polygon"
    assert period["total_vessels"] == 1
    ship_d = period["vessels"][0]
    assert int(ship_d["mmsi"]) == 413000004
    assert ship_d["lon"] == 117.2
    assert ship_d["lat"] == 23.2

    # HTTP polygon 参数端到端校验
    app = FastAPI()
    app.state.container = AppContainer(settings=Settings(), ais_repo=repo)
    install_exception_handlers(app)
    app.include_router(vts_controller.router)
    client = TestClient(app)
    poly_str = ";".join(f"{lon},{lat}" for lon, lat in tri)
    http_moment = client.get("/api/vts/ais/snapshot", params={"at_time": "2023-07-15 10:12:00", "polygon": poly_str, "zoom": 12})
    assert http_moment.status_code == 200 and http_moment.json()["total_in_view"] == 0
    http_period = client.get(
        "/api/vts/ais/area",
        params={"polygon": poly_str, "start_time": "2023-07-15 08:00:00", "end_time": "2023-07-15 10:15:00"},
    )
    assert http_period.status_code == 200 and http_period.json()["total_vessels"] == 1


def test_ais_v2_snapshot_no_stale_speed_from_older_packet_and_real_area_coords(tmp_path: Path) -> None:
    """回归核查：最新报文 speed 为 NULL 时绝不能混入旧报文的 12kn 航速，且 AI 区域查询返回最新真实坐标而非均值。"""
    ais_dir = tmp_path / "ais_stale" / "2023" / "07"
    ais_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = ais_dir / "ais_2023_07.parquet"

    conn = duckdb.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE ais_tmp (
            mmsi BIGINT, updatetime TIMESTAMP, lon DOUBLE, lat DOUBLE,
            speed DOUBLE, course DOUBLE, status VARCHAR, draught DOUBLE,
            destination VARCHAR, ship_class VARCHAR, matched_port VARCHAR, port_event VARCHAR
        )
        """
    )
    conn.executemany(
        "INSERT INTO ais_tmp VALUES (?, CAST(? AS TIMESTAMP), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            # 06:00 航速 12.0 kn，06:05 位置更新但航速缺失 (NULL)
            (413888001, "2023-07-15 06:00:00", 119.00, 24.00, 12.0, 90.0, "机动船在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
            (413888001, "2023-07-15 06:05:00", 119.10, 24.10, None, None, "机动船在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        ],
    )
    conn.execute(f"COPY ais_tmp TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    conn.close()

    repo = AISRepository(tmp_path / "ais_stale")

    # 1. 快照必须取 06:05 整条报文，speed 为 None，不得混入 06:00 的 12.0
    snap = repo.query_vessel_snapshot(at_time="2023-07-15 06:05:00", max_age_min=15, zoom=12.0)
    assert snap["total_in_view"] == 1
    ship = snap["list_items"][0]
    assert ship["lon"] == 119.1 and ship["lat"] == 24.1
    assert ship["speed"] is None and ship["course"] is None

    # 2. 最低 10 节筛选（不含缺速）必须剔除该船
    snap_filtered = repo.query_vessel_snapshot(
        at_time="2023-07-15 06:05:00",
        max_age_min=15,
        min_speed=10.0,
        include_missing_speed=False,
        zoom=12.0,
    )
    assert snap_filtered["total_in_view"] == 0

    # 3. AI 区域查询 (query_area_vessels) 必须返回最新真实坐标 (119.1, 24.1)，绝非均值 (119.05, 24.05)
    ai_area = repo.query_area_vessels(
        118.5, 119.5, 23.5, 24.5,
        start_time="2023-07-15 05:50:00",
        end_time="2023-07-15 06:10:00",
    )
    assert ai_area["total_vessels"] == 1
    v = ai_area["vessels"][0]
    assert v["lon"] == 119.1 and v["lat"] == 24.1
    assert "avg_lon" not in v and "avg_lat" not in v


