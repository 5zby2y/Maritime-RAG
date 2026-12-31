"""第三轮 Round 3A（C01-C09, C12）GFW 风格空间网格统计、圆形研究区与时间趋势自动化测试。"""

from __future__ import annotations

import math
from pathlib import Path

import duckdb
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backends.app.config.container import AppContainer
from backends.app.config.settings import Settings
from backends.app.controller import vts_controller
from backends.app.handler.exception_handler import install_exception_handlers
from backends.app.repository.ais_repo import AISRepository
from backends.app.repository.spatial_repo import SpatialRepository, traverse_grid_segment


def _write_synthetic_ais_parquet(parquet_path: Path, rows: list[tuple]) -> None:
    """将测试行写入与真实 AIS 数据同结构的 Parquet 文件。"""
    con = duckdb.connect(":memory:")
    con.execute(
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
    con.executemany(
        "INSERT INTO ais_tmp VALUES (?, CAST(? AS TIMESTAMP), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.execute(f"COPY ais_tmp TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    con.close()


def _haversine_nm(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 3440.065
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def test_traverse_grid_segment_conservation():
    # 同格
    same = traverse_grid_segment(120.02, 24.02, 120.08, 24.08, 0.1)
    assert same == [(1200, 240, 1.0)]

    # 水平跨两格（精确各半）
    horiz = traverse_grid_segment(120.02, 24.05, 120.18, 24.05, 0.1)
    by_cell = {(gx, gy): frac for gx, gy, frac in horiz}
    assert set(by_cell.keys()) == {(1200, 240), (1201, 240)}
    assert by_cell[(1200, 240)] == pytest.approx(0.5, abs=1e-6)
    assert by_cell[(1201, 240)] == pytest.approx(0.5, abs=1e-6)
    assert sum(by_cell.values()) == pytest.approx(1.0, abs=1e-9)

    # 对角跨多格
    diag = traverse_grid_segment(120.01, 24.01, 120.34, 24.27, 0.1)
    assert sum(f for _, _, f in diag) == pytest.approx(1.0, abs=1e-9)
    assert len(diag) >= 4


def test_spatial_grid_conservation_gap_exclusion_and_cell_parity(tmp_path: Path):
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "test_grid.parquet"

    # Ship A (Container):
    #   10:00 -> 10:20 (20 min <= 30m) 从 (120.02, 24.05) 跨格至 (120.18, 24.05)，速度 12.0 kn -> (1200,240) 与 (1201,240) 各 10 min
    #   10:20 -> 11:50 (90 min > 30m 长缺报!) 必须排除，不计入任何网格的船时或航程
    #   11:50 -> 12:05 (15 min <= 30m) 同格 (1201, 240) 内 (120.18, 24.05) -> (120.19, 24.06)，速度 8.0 kn
    # Ship B (未知船型 NULL):
    #   10:00 -> 10:30 (30 min <= 30m) 同格 (1200, 240) 内 (120.03, 24.04) -> (120.05, 24.04)，速度 6.0 kn
    rows = [
        (412000001, "2023-07-25 10:00:00", 120.02, 24.05, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "XIAMEN", "open"),
        (412000001, "2023-07-25 10:20:00", 120.18, 24.05, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "XIAMEN", "open"),
        (412000001, "2023-07-25 11:50:00", 120.18, 24.05, 8.0, 45.0, "在航", 8.0, "XIAMEN", "Container", "XIAMEN", "open"),
        (412000001, "2023-07-25 12:05:00", 120.19, 24.06, 8.0, 45.0, "在航", 8.0, "XIAMEN", "Container", "XIAMEN", "open"),
        (412000002, "2023-07-25 10:00:00", 120.03, 24.04, 6.0, 90.0, "锚泊", 5.0, "FUZHOU", None, "FUZHOU", "open"),
        (412000002, "2023-07-25 10:30:00", 120.05, 24.04, 6.0, 90.0, "锚泊", 5.0, "FUZHOU", None, "FUZHOU", "open"),
    ]
    _write_synthetic_ais_parquet(pq, rows)

    ais_repo = AISRepository(ais_dir)
    spatial = SpatialRepository(ais_repo)

    res = spatial.query_spatial_grid(
        start_time="2023-07-25 09:00:00",
        end_time="2023-07-25 13:00:00",
        cell_deg=0.1,
        metric="density",
        gap_minutes=30,
    )

    assert res["coverage_status"] == "covered"
    assert res["totals"]["total_vessels"] == 2
    assert res["totals"]["total_cells"] == 2

    # 1. C02 船时守恒 + 长缺报排除验证
    expected_hours = (20 + 15 + 30) / 60.0  # 1.0833 h
    assert res["totals"]["total_activity_hours"] == pytest.approx(expected_hours, abs=0.005)
    assert res["totals"]["excluded_gap_count"] == 1
    assert res["totals"]["excluded_gap_hours"] == pytest.approx(1.5, abs=0.005)
    assert sum(c["activity_hours"] for c in res["cells"]) == pytest.approx(res["totals"]["total_activity_hours"], abs=0.005)

    # 2. C03 跨格航程严格守恒验证
    d_cross = _haversine_nm(120.02, 24.05, 120.18, 24.05)
    d_a2 = _haversine_nm(120.18, 24.05, 120.19, 24.06)
    d_b = _haversine_nm(120.03, 24.04, 120.05, 24.04)
    expected_dist = d_cross + d_a2 + d_b
    assert res["totals"]["total_distance_nm"] == pytest.approx(expected_dist, abs=0.02)
    assert sum(c["distance_nm"] for c in res["cells"]) == pytest.approx(expected_dist, abs=0.02)

    cells_map = {(c["gx"], c["gy"]): c for c in res["cells"]}
    c0 = cells_map[(1200, 240)]
    c1 = cells_map[(1201, 240)]

    # 格 (1200, 240): Ship A (10m @ 12kn, 0.5*d_cross) + Ship B (30m @ 6kn, d_b)
    assert c0["vessel_count"] == 2
    assert c0["activity_hours"] == pytest.approx((10 + 30) / 60.0, abs=0.005)
    assert c0["distance_nm"] == pytest.approx(0.5 * d_cross + d_b, abs=0.015)
    # C04 时间加权平均航速 = (12*10 + 6*30) / 40 = 7.5 kn
    assert c0["mean_speed_kn"] == pytest.approx(7.5, abs=0.05)
    assert c0["speed_sample_count"] == 2

    # 格 (1201, 240): Ship A (10m @ 12kn + 15m @ 8kn) -> 时间加权平均 = (120 + 120) / 25 = 9.6 kn
    assert c1["vessel_count"] == 1
    assert c1["activity_hours"] == pytest.approx((10 + 15) / 60.0, abs=0.005)
    assert c1["distance_nm"] == pytest.approx(0.5 * d_cross + d_a2, abs=0.015)
    assert c1["mean_speed_kn"] == pytest.approx(9.6, abs=0.05)

    # 3. C06 点击网格与 C01 100% 同口径核对
    for (gx, gy), cell in cells_map.items():
        det = spatial.query_grid_cell_detail(
            gx=gx,
            gy=gy,
            start_time="2023-07-25 09:00:00",
            end_time="2023-07-25 13:00:00",
            cell_deg=0.1,
            gap_minutes=30,
        )
        assert det["total_vessels"] == cell["vessel_count"]
        assert det["cell"]["vessel_count"] == cell["vessel_count"]
        assert sum(v["activity_hours"] for v in det["vessels"]) == pytest.approx(cell["activity_hours"], abs=0.005)

    # 4. C05 未知船型 ("Unknown") 筛选
    res_unk = spatial.query_spatial_grid(
        start_time="2023-07-25 09:00:00",
        end_time="2023-07-25 13:00:00",
        cell_deg=0.1,
        ship_types=["Unknown"],
    )
    assert res_unk["totals"]["total_vessels"] == 1
    assert res_unk["cells"][0]["dominant_ship_class"] == "Unknown"


def test_circle_area_selection_moment_period_and_status_counts(tmp_path: Path):
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "test_circle.parquet"

    # 圆心 (120.0, 24.0), 半径 30 nm:
    #   Ship Inside (120.0, 24.0) -> 距圆心 0 nm (在圆内)
    #   Ship Corner (120.5, 24.5) -> 在外接矩形 [119.45..120.55, 23.5..24.5] 内，但球面距离约 40.7 nm > 30 nm (必须被精确排除)
    rows = [
        (413000001, "2023-07-25 12:00:00", 120.0, 24.0, 10.0, 180.0, "在航", 7.0, "XIAMEN", "Container", "XIAMEN", "open"),
        (413000002, "2023-07-25 12:00:00", 120.5, 24.5, 0.2, 0.0, "锚泊", 6.0, "XIAMEN", "Tanker", "XIAMEN", "open"),
    ]
    _write_synthetic_ais_parquet(pq, rows)
    repo = AISRepository(ais_dir)

    snap = repo.query_vessel_snapshot(
        at_time="2023-07-25 12:05:00",
        circle=(120.0, 24.0, 30.0),
        render_mode="vessels",
    )
    assert snap["total_in_view"] == 1
    assert str(snap["list_items"][0]["mmsi"]) == "413000001"
    assert snap["status_counts"] == {"在航": 1}

    period = repo.query_period_area(
        circle=(120.0, 24.0, 30.0),
        start_time="2023-07-25 11:00:00",
        end_time="2023-07-25 13:00:00",
    )
    assert period["total_vessels"] == 1
    assert str(period["vessels"][0]["mmsi"]) == "413000001"
    assert period["status_counts"] == {"在航": 1}
    assert period["circle"]["radius_nm"] == 30.0
    assert "去重统计" in period["methodology"]


def test_area_trend_distinguishes_no_data_vs_zero_vs_ok(tmp_path: Path):
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "test_trend.parquet"

    # 数据集时间范围: 2023-07-25 10:15:00 ~ 2023-07-25 13:45:00
    # 10:00 与 13:00 桶有船；11:00 与 12:00 桶为数据集覆盖内的真实零值 (zero)；08/09/15 桶为超出数据集无数据 (no_data)
    rows = [
        (414000001, "2023-07-25 10:15:00", 120.1, 24.1, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "XIAMEN", "open"),
        (414000001, "2023-07-25 10:35:00", 120.15, 24.1, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "XIAMEN", "open"),
        (414000002, "2023-07-25 13:20:00", 120.12, 24.12, 12.0, 180.0, "在航", 8.0, "XIAMEN", "Container", "XIAMEN", "open"),
        (414000002, "2023-07-25 13:45:00", 120.12, 24.08, 12.0, 180.0, "在航", 8.0, "XIAMEN", "Container", "XIAMEN", "open"),
    ]
    _write_synthetic_ais_parquet(pq, rows)
    spatial = SpatialRepository(AISRepository(ais_dir))

    # 1. 按小时分桶
    hr = spatial.query_area_trend(
        bucket="hour",
        start_time="2023-07-25 08:00:00",
        end_time="2023-07-25 15:00:00",
        min_lon=119.5,
        max_lon=121.0,
        min_lat=23.5,
        max_lat=25.0,
    )
    by_t = {b["bucket_time"]: b for b in hr["buckets"]}
    assert by_t["2023-07-25 08:00:00"]["data_status"] == "no_data"
    assert by_t["2023-07-25 08:00:00"]["vessel_count"] is None
    assert by_t["2023-07-25 09:00:00"]["data_status"] == "no_data"
    assert by_t["2023-07-25 10:00:00"]["data_status"] == "ok"
    assert by_t["2023-07-25 10:00:00"]["vessel_count"] == 1
    assert by_t["2023-07-25 11:00:00"]["data_status"] == "zero"
    assert by_t["2023-07-25 11:00:00"]["vessel_count"] == 0
    assert by_t["2023-07-25 12:00:00"]["data_status"] == "zero"
    assert by_t["2023-07-25 13:00:00"]["data_status"] == "ok"
    assert by_t["2023-07-25 15:00:00"]["data_status"] == "no_data"
    assert hr["summary"]["no_data_buckets"] >= 3
    assert hr["summary"]["zero_buckets"] == 2

    # 2. 按天分桶
    day = spatial.query_area_trend(
        bucket="day",
        start_time="2023-07-24 00:00:00",
        end_time="2023-07-26 23:00:00",
        min_lon=119.5,
        max_lon=121.0,
        min_lat=23.5,
        max_lat=25.0,
    )
    by_d = {b["bucket_time"]: b for b in day["buckets"]}
    assert by_d["2023-07-24 00:00:00"]["data_status"] == "no_data"
    assert by_d["2023-07-25 00:00:00"]["data_status"] == "ok"
    assert by_d["2023-07-25 00:00:00"]["vessel_count"] == 2
    assert by_d["2023-07-26 00:00:00"]["data_status"] == "no_data"

    # 3. 空间覆盖外全部为 no_data（绝不误报为 0 艘）
    out_space = spatial.query_area_trend(
        bucket="hour",
        start_time="2023-07-25 10:00:00",
        end_time="2023-07-25 13:00:00",
        min_lon=140.0,
        max_lon=142.0,
        min_lat=35.0,
        max_lat=37.0,
    )
    assert all(b["data_status"] == "no_data" for b in out_space["buckets"])
    assert out_space["summary"]["covered_buckets"] == 0


def test_spatial_fastapi_http_endpoints(tmp_path: Path):
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "test_http.parquet"
    rows = [
        (415000001, "2023-07-25 12:00:00", 120.02, 24.02, 11.0, 90.0, "在航", 7.5, "XIAMEN", "Container", "XIAMEN", "open"),
        (415000001, "2023-07-25 12:20:00", 120.08, 24.02, 11.0, 90.0, "在航", 7.5, "XIAMEN", "Container", "XIAMEN", "open"),
        (415000002, "2023-07-25 12:10:00", 120.70, 24.70, 0.0, 0.0, "锚泊", 6.0, "XIAMEN", "Tanker", "XIAMEN", "open"),
    ]
    _write_synthetic_ais_parquet(pq, rows)

    app = FastAPI()
    install_exception_handlers(app)
    app.state.container = AppContainer(settings=Settings(), ais_repo=AISRepository(ais_dir))
    app.include_router(vts_controller.router)
    client = TestClient(app)

    # 1. 圆形选船（快照 + 时段）
    r_snap = client.get(
        "/api/vts/ais/snapshot",
        params={"at_time": "2023-07-25 12:25:00", "circle_lon": 120.05, "circle_lat": 24.02, "circle_radius_nm": 15, "render_mode": "vessels"},
    )
    assert r_snap.status_code == 200
    assert r_snap.json()["total_in_view"] == 1
    assert r_snap.json()["status_counts"] == {"在航": 1}

    r_area = client.get(
        "/api/vts/ais/area",
        params={"start_time": "2023-07-25 11:00:00", "end_time": "2023-07-25 13:00:00", "circle_lon": 120.05, "circle_lat": 24.02, "circle_radius_nm": 15},
    )
    assert r_area.status_code == 200
    assert r_area.json()["total_vessels"] == 1
    assert r_area.json()["status_counts"] == {"在航": 1}

    # 缺失圆形参数校验
    r_bad = client.get("/api/vts/ais/area", params={"circle_lon": 120.05})
    assert r_bad.status_code in (400, 422)

    # 2. 空间网格统计 + 单格下钻
    r_grid = client.get(
        "/api/vts/spatial/grid",
        params={"start_time": "2023-07-25 11:00:00", "end_time": "2023-07-25 13:00:00", "cell_deg": 0.1, "metric": "activity_hours"},
    )
    assert r_grid.status_code == 200
    g_data = r_grid.json()
    assert g_data["totals"]["total_vessels"] == 2
    assert len(g_data["cells"]) == 2

    r_cell = client.get(
        "/api/vts/spatial/grid/cell",
        params={"gx": 1200, "gy": 240, "start_time": "2023-07-25 11:00:00", "end_time": "2023-07-25 13:00:00", "cell_deg": 0.1},
    )
    assert r_cell.status_code == 200
    assert r_cell.json()["total_vessels"] == 1
    assert r_cell.json()["vessels"][0]["mmsi"] == "415000001"

    # 3. 区域时间趋势
    r_trend = client.get(
        "/api/vts/spatial/area/trend",
        params={
            "bucket": "hour",
            "start_time": "2023-07-25 11:00:00",
            "end_time": "2023-07-25 13:00:00",
            "circle_lon": 120.05,
            "circle_lat": 24.02,
            "circle_radius_nm": 15,
        },
    )
    assert r_trend.status_code == 200
    t_data = r_trend.json()
    assert t_data["shape"] == "circle"
    statuses = {b["bucket_time"]: b["data_status"] for b in t_data["buckets"]}
    assert statuses["2023-07-25 11:00:00"] == "no_data"
    assert statuses["2023-07-25 12:00:00"] == "ok"
    assert statuses["2023-07-25 13:00:00"] == "no_data"


# =========================================================================
# Round 3B (C10-C11, C13-C18) 自动化测试
# =========================================================================


def test_area_flow_and_dwell_exact_transitions_and_gap_safety(tmp_path: Path):
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "test_flow_dwell.parquet"

    # 研究区矩形: lon [120.0, 120.5], lat [24.0, 24.5]
    rows = [
        # Ship 1: 外->内->内->外 完整通过（无缺报，高速 12 kn，不停留）
        (416000001, "2023-07-25 10:00:00", 119.90, 24.20, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (416000001, "2023-07-25 10:15:00", 120.10, 24.20, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (416000001, "2023-07-25 10:30:00", 120.40, 24.20, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (416000001, "2023-07-25 10:45:00", 120.60, 24.20, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        # Ship 2: 外->内后低速锚泊停留 45 分钟，时段末仍在区内
        (416000002, "2023-07-25 10:00:00", 119.90, 24.30, 8.0, 90.0, "在航", 6.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
        (416000002, "2023-07-25 10:15:00", 120.20, 24.30, 0.2, 0.0, "锚泊", 6.0, "XIAMEN", "Bulk", "XIAMEN", "In_Port_Stopped"),
        (416000002, "2023-07-25 10:35:00", 120.20, 24.30, 0.2, 0.0, "锚泊", 6.0, "XIAMEN", "Bulk", "XIAMEN", "In_Port_Stopped"),
        (416000002, "2023-07-25 11:00:00", 120.20, 24.30, 0.1, 0.0, "锚泊", 6.0, "XIAMEN", "Bulk", "XIAMEN", "In_Port_Stopped"),
        # Ship 3: 进入后发生 90 分钟长缺报，再出现在区外 -> 不得伪造为完整通过
        (416000003, "2023-07-25 10:00:00", 119.90, 24.40, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
        (416000003, "2023-07-25 10:15:00", 120.15, 24.40, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
        (416000003, "2023-07-25 11:45:00", 120.65, 24.40, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
    ]
    _write_synthetic_ais_parquet(pq, rows)
    spatial = SpatialRepository(AISRepository(ais_dir))

    res = spatial.query_area_flow_dwell(
        start_time="2023-07-25 09:30:00",
        end_time="2023-07-25 12:30:00",
        min_lon=120.0,
        max_lon=120.5,
        min_lat=24.0,
        max_lat=24.5,
        gap_minutes=30,
        dwell_speed_kn=1.0,
        min_dwell_minutes=30,
    )

    assert res["coverage_status"] == "covered"
    fs = res["flow_summary"]
    ds = res["dwell_summary"]
    assert fs["total_vessels"] == 3
    assert fs["total_entries"] == 3
    assert fs["total_exits"] == 1  # Ship 3 缺报跨边界不计有效离开
    assert fs["total_transits"] == 1  # 仅 Ship 1 构成无断报完整通过
    assert fs["gap_broken_visits"] == 1
    assert fs["ended_inside_vessels"] == 1  # Ship 2
    assert ds["dwelling_vessel_count"] == 1

    by_mmsi = {v["mmsi"]: v for v in res["vessels"]}
    assert by_mmsi["416000001"]["transits"] == 1
    assert by_mmsi["416000001"]["is_dwelling"] is False
    assert by_mmsi["416000002"]["is_dwelling"] is True
    assert by_mmsi["416000002"]["dwell_hours"] == pytest.approx(0.75, abs=0.02)
    assert by_mmsi["416000003"]["transits"] == 0

    # C13 区域分析报告聚合
    rep = spatial.generate_area_report(
        area_name="台湾海峡测试研究区",
        start_time="2023-07-25 09:30:00",
        end_time="2023-07-25 12:30:00",
        min_lon=120.0,
        max_lon=120.5,
        min_lat=24.0,
        max_lat=24.5,
        cell_deg=0.1,
    )
    assert rep["area_name"] == "台湾海峡测试研究区"
    assert rep["overview"]["total_vessels"] == 3
    assert rep["flow_summary"]["total_transits"] == 1
    assert rep["dwell_summary"]["dwelling_vessel_count"] == 1
    assert "# 区域海上交通分析报告：台湾海峡测试研究区" in rep["markdown_report"]
    assert "重点停留船舶" in rep["markdown_report"]


def test_compare_periods_delta_corridor_shift_and_dual_areas(tmp_path: Path):
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "test_compare.parquet"

    # 基期 A (07-23): 2 艘船在东侧航道 (lon=120.55, lat=24.25) 航行 30 分钟
    # 对比期 B (07-26): 1 艘船向西偏移至西侧航道 (lon=119.55, lat=24.25) 航行 30 分钟
    rows = [
        (417000001, "2023-07-23 10:00:00", 120.52, 24.25, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (417000001, "2023-07-23 10:30:00", 120.58, 24.25, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (417000002, "2023-07-23 10:00:00", 120.53, 24.26, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
        (417000002, "2023-07-23 10:30:00", 120.57, 24.26, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
        (417000003, "2023-07-26 10:00:00", 119.52, 24.25, 8.0, 270.0, "在航", 7.5, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (417000003, "2023-07-26 10:30:00", 119.58, 24.25, 8.0, 270.0, "在航", 7.5, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
    ]
    _write_synthetic_ais_parquet(pq, rows)
    spatial = SpatialRepository(AISRepository(ais_dir))

    # C14 + C16 + C18 双时段对比
    cmp_p = spatial.compare_periods(
        start_a="2023-07-23 00:00:00",
        end_a="2023-07-24 00:00:00",
        start_b="2023-07-26 00:00:00",
        end_b="2023-07-27 00:00:00",
        cell_deg=0.1,
        metric="density",
    )
    assert cmp_p["kpi_deltas"]["vessels_delta"] == -1
    assert cmp_p["kpi_deltas"]["vessels_pct"] == pytest.approx(-50.0, abs=0.1)
    assert cmp_p["delta_stats"]["increased_cells"] == 1
    assert cmp_p["delta_stats"]["decreased_cells"] == 1

    # 质心由 120.55°E 向正西移至 119.55°E（约 54.7 nm, 方向 正西 (W)）
    cent = cmp_p["corridor_shift"]["centroid"]
    assert cent is not None
    assert cent["shift_nm"] == pytest.approx(54.7, abs=2.0)
    assert cent["direction_label"] == "正西 (W)"
    assert len(cmp_p["corridor_shift"]["lon_profile"]) >= 2

    # C15 双区域对比（东侧小高密区 vs 西侧大空区）
    cmp_a = spatial.compare_areas(
        area_a={"name": "东侧窄航道", "bbox": [120.4, 24.1, 120.7, 24.4]},
        area_b={"name": "西侧宽海域", "bbox": [119.0, 24.0, 120.0, 25.0]},
        start_time="2023-07-23 00:00:00",
        end_time="2023-07-27 00:00:00",
    )
    assert cmp_a["area_a"]["totals"]["total_vessels"] == 2
    assert cmp_a["area_b"]["totals"]["total_vessels"] == 1
    assert cmp_a["area_a"]["vessels_per_100nm2"] > cmp_a["area_b"]["vessels_per_100nm2"]


def test_round3b_typhoon_stages_and_http_endpoints(tmp_path: Path):
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "test_ty_stages.parquet"
    rows = [
        # 前 (07-24): 2 艘船
        (418000001, "2023-07-24 10:00:00", 120.20, 24.20, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (418000001, "2023-07-24 10:20:00", 120.25, 24.20, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (418000002, "2023-07-24 12:00:00", 120.22, 24.22, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
        (418000002, "2023-07-24 12:20:00", 120.26, 24.22, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
        # 中 (07-26): 1 艘船降速避风
        (418000001, "2023-07-26 10:00:00", 119.80, 24.20, 5.0, 270.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (418000001, "2023-07-26 10:20:00", 119.82, 24.20, 5.0, 270.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        # 后 (07-28): 恢复 2 艘船
        (418000001, "2023-07-28 10:00:00", 120.20, 24.20, 11.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (418000001, "2023-07-28 10:20:00", 120.24, 24.20, 11.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (418000003, "2023-07-28 11:00:00", 120.21, 24.21, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
        (418000003, "2023-07-28 11:20:00", 120.25, 24.21, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
    ]
    _write_synthetic_ais_parquet(pq, rows)

    class _StubWeatherRepo:
        def get_typhoon_track(self, storm: str):
            return {
                "storm": {
                    "sid": "2023201N13134",
                    "name": "DOKSURI",
                    "start_time": "2023-07-25 12:00:00",
                    "end_time": "2023-07-27 12:00:00",
                    "min_lon": 119.0,
                    "max_lon": 122.0,
                    "min_lat": 22.0,
                    "max_lat": 25.0,
                },
                "track": [{"obs_time": "2023-07-26 12:00:00", "lon": 120.0, "lat": 24.0, "max_wind_kt": 115.0}],
            }

        @staticmethod
        def check_storm_ais_overlap(storm_meta, ais_meta):
            return {
                "ais_linked": True,
                "overlap_window": {"start": "2023-07-25 12:00:00", "end": "2023-07-27 12:00:00"},
            }

    app = FastAPI()
    install_exception_handlers(app)
    app.state.container = AppContainer(
        settings=Settings(),
        ais_repo=AISRepository(ais_dir),
        weather_repo=_StubWeatherRepo(),  # type: ignore[arg-type]
    )
    app.include_router(vts_controller.router)
    client = TestClient(app)

    r_fd = client.get(
        "/api/vts/spatial/area/flow-dwell",
        params={"min_lon": 119.5, "max_lon": 120.5, "min_lat": 24.0, "max_lat": 24.5, "start_time": "2023-07-24 00:00:00", "end_time": "2023-07-28 23:00:00"},
    )
    assert r_fd.status_code == 200
    assert r_fd.json()["flow_summary"]["total_vessels"] == 3

    r_rep = client.get(
        "/api/vts/spatial/area/report",
        params={"area_name": "HTTP测试区", "min_lon": 119.5, "max_lon": 120.5, "min_lat": 24.0, "max_lat": 24.5, "start_time": "2023-07-24 00:00:00", "end_time": "2023-07-28 23:00:00"},
    )
    assert r_rep.status_code == 200
    assert r_rep.json()["area_name"] == "HTTP测试区"

    r_cp = client.post(
        "/api/vts/spatial/compare/periods",
        json={"start_a": "2023-07-24 00:00:00", "end_a": "2023-07-25 00:00:00", "start_b": "2023-07-26 00:00:00", "end_b": "2023-07-27 00:00:00", "metric": "density"},
    )
    assert r_cp.status_code == 200
    assert r_cp.json()["kpi_deltas"]["vessels_delta"] == -1

    r_ca = client.post(
        "/api/vts/spatial/compare/areas",
        json={
            "area_a": {"name": "东区", "bbox": [120.1, 24.1, 120.4, 24.4]},
            "area_b": {"name": "西区", "bbox": [119.7, 24.1, 119.95, 24.4]},
            "start_time": "2023-07-24 00:00:00",
            "end_time": "2023-07-28 23:00:00",
        },
    )
    assert r_ca.status_code == 200
    assert r_ca.json()["area_a"]["totals"]["total_vessels"] == 3
    assert r_ca.json()["area_b"]["totals"]["total_vessels"] == 1

    r_ty = client.post(
        "/api/vts/spatial/compare/typhoon",
        json={"storm": "DOKSURI", "stage_hours": 48, "metric": "density"},
    )
    assert r_ty.status_code == 200
    ty_data = r_ty.json()
    assert ty_data["status"] == "ok"
    assert ty_data["stages"]["before"]["totals"]["total_vessels"] == 2
    assert ty_data["stages"]["during"]["totals"]["total_vessels"] == 1
    assert ty_data["stages"]["after"]["totals"]["total_vessels"] == 2
    assert ty_data["during_vs_before"]["kpi_deltas"]["vessels_delta"] == -1


# =========================================================================
# 复核 d195cac 专项回归测试（P0 无覆盖可比性 / P0 跨界返区一致性 / P1 线性裁剪与跨桶 / P1 全量导出）
# =========================================================================


def test_audit_d195cac_incomparable_no_coverage_vs_valid_zero_control(tmp_path: Path):
    """P0: 无覆盖窗口禁止输出 -100% 与虚假减少格；有覆盖但真实 0 船允许得出 -100%；部分截断提供有效时长与单位小时活动率。"""
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "test_incomparable.parquet"
    # 数据集范围: 2023-07-24 00:00:00 ~ 2023-07-27 12:00:00, lon 120.0..120.4, lat 24.0..24.4
    rows = [
        (419000001, "2023-07-24 10:00:00", 120.12, 24.12, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (419000001, "2023-07-24 10:20:00", 120.18, 24.12, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (419000002, "2023-07-27 12:00:00", 120.15, 24.15, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
    ]
    _write_synthetic_ais_parquet(pq, rows)
    spatial = SpatialRepository(AISRepository(ais_dir))

    # 1. 对比期 B 完全超出数据集终点 -> 不可比
    cmp_out = spatial.compare_periods(
        start_a="2023-07-24 00:00:00",
        end_a="2023-07-25 00:00:00",
        start_b="2023-07-28 00:00:00",
        end_b="2023-07-29 00:00:00",
        cell_deg=0.1,
        metric="density",
    )
    assert cmp_out["period_b"]["coverage_status"] == "outside_time_range"
    assert cmp_out["comparable"] is False
    assert cmp_out["incomparable_reason"]
    assert all(v is None for v in cmp_out["kpi_deltas"].values())
    assert cmp_out["delta_cells"] == []
    assert cmp_out["delta_stats"]["decreased_cells"] == 0
    assert cmp_out["corridor_shift"]["centroid"] is None

    # 2. 对照组：对比期 B 在覆盖时段内且经筛选确实 0 艘 -> 允许得出 -100%
    cmp_zero = spatial.compare_periods(
        start_a="2023-07-24 00:00:00",
        end_a="2023-07-25 00:00:00",
        start_b="2023-07-25 12:00:00",
        end_b="2023-07-26 12:00:00",
        cell_deg=0.1,
        metric="density",
    )
    assert cmp_zero["period_b"]["coverage_status"] == "covered"
    assert cmp_zero["comparable"] is True
    assert cmp_zero["kpi_deltas"]["vessels_pct"] == pytest.approx(-100.0, abs=0.1)
    assert cmp_zero["kpi_deltas"]["activity_hours_pct"] == pytest.approx(-100.0, abs=0.1)
    assert cmp_zero["kpi_deltas"]["distance_nm_pct"] == pytest.approx(-100.0, abs=0.1)
    assert cmp_zero["delta_stats"]["decreased_cells"] >= 1

    # 3. 双区域对比：区域 B 在数据空间覆盖外 -> 不可比
    cmp_area_out = spatial.compare_areas(
        area_a={"name": "有效区 A", "bbox": [120.0, 24.0, 120.4, 24.4]},
        area_b={"name": "无覆盖区 B", "bbox": [140.0, 35.0, 141.0, 36.0]},
        start_time="2023-07-24 00:00:00",
        end_time="2023-07-25 00:00:00",
    )
    assert cmp_area_out["area_b"]["coverage_status"] == "outside_coverage"
    assert cmp_area_out["comparable"] is False
    assert cmp_area_out["incomparable_reason"]
    assert all(v is None for v in cmp_area_out["deltas"].values())
    assert cmp_area_out["area_b"]["vessels_per_100nm2"] is None

    # 4. 台风结束后无可用 AIS 时段（after = 0 小时, outside_time_range） -> after_vs_before 不可比
    class _EndEdgeStormRepo:
        def get_typhoon_track(self, storm: str):
            return {
                "storm": {
                    "sid": "2023END",
                    "name": "EDGE_TY",
                    "start_time": "2023-07-25 12:00:00",
                    "end_time": "2023-07-27 12:00:00",
                    "min_lon": 119.5,
                    "max_lon": 121.0,
                    "min_lat": 23.5,
                    "max_lat": 25.0,
                },
                "track": [{"obs_time": "2023-07-26 18:00:00", "lon": 120.2, "lat": 24.2, "max_wind_kt": 100.0}],
            }

        @staticmethod
        def check_storm_ais_overlap(storm_meta, ais_meta):
            return {
                "ais_linked": True,
                "overlap_window": {"start": "2023-07-25 12:00:00", "end": "2023-07-27 12:00:00"},
            }

    ty_res = spatial.compare_typhoon_stages(
        storm="EDGE_TY",
        weather_repo=_EndEdgeStormRepo(),
        stage_hours=48,
        metric="density",
    )
    assert ty_res["stages"]["after"]["duration_hours"] == 0.0
    assert ty_res["stages"]["after"]["coverage_status"] == "outside_time_range"
    after_diff = ty_res["after_vs_before"]
    assert after_diff["comparable"] is False
    assert after_diff["incomparable_reason"]
    assert all(v is None for v in after_diff["kpi_deltas"].values())
    assert after_diff["delta_cells"] == []
    assert after_diff["delta_stats"]["decreased_cells"] == 0


def test_audit_d195cac_exit_reenter_parity_across_grid_trend_flow_report(tmp_path: Path):
    """P0: 出区再返回场景（10:00 120.09 -> 10:10 120.11 -> 10:20 120.09），网格/趋势/进出/报告活动时间与航程 100% 一致。"""
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "test_reenter.parquet"
    rows = [
        (420000001, "2023-07-25 10:00:00", 120.09, 24.05, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (420000001, "2023-07-25 10:10:00", 120.11, 24.05, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (420000001, "2023-07-25 10:20:00", 120.09, 24.05, 10.0, 270.0, "在航", 7.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
    ]
    _write_synthetic_ais_parquet(pq, rows)
    spatial = SpatialRepository(AISRepository(ais_dir))

    area_kw = dict(
        start_time="2023-07-25 09:00:00",
        end_time="2023-07-25 11:00:00",
        min_lon=120.00,
        max_lon=120.10,
        min_lat=24.00,
        max_lat=24.10,
        gap_minutes=30,
    )
    grid = spatial.query_spatial_grid(cell_deg=0.1, metric="activity_hours", **area_kw)
    trend = spatial.query_area_trend(bucket="hour", **area_kw)
    fd = spatial.query_area_flow_dwell(**area_kw)
    rep = spatial.generate_area_report(area_name="返区一致性测试", cell_deg=0.1, **area_kw)

    expected_h = 10.0 / 60.0  # 0.1667 h
    expected_dist = 2.0 * _haversine_nm(120.09, 24.05, 120.10, 24.05)  # ~1.096 nm

    assert grid["totals"]["total_activity_hours"] == pytest.approx(expected_h, abs=0.002)
    assert trend["summary"]["total_activity_hours"] == pytest.approx(expected_h, abs=0.002)
    assert fd["dwell_summary"]["total_inside_hours"] == pytest.approx(expected_h, abs=0.002)
    assert rep["overview"]["total_activity_hours"] == pytest.approx(expected_h, abs=0.002)
    assert grid["totals"]["total_distance_nm"] == pytest.approx(expected_dist, abs=0.02)
    assert fd["vessels"][0]["inside_dist_nm"] == pytest.approx(expected_dist, abs=0.02)
    assert fd["flow_summary"]["total_exits"] == 1
    assert fd["flow_summary"]["total_entries"] == 1


def test_audit_d195cac_linear_crossing_hour_midnight_split_circle_and_concave_polygon(tmp_path: Path):
    """P1: 非对称越界线性求交（非 50% 折半）、跨整点与跨午夜切段、圆形与凹多边形求交验证。"""
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "test_clip_split.parquet"
    rows = [
        # 1. 非对称越界: 119.99 -> 120.03 (20 min), 边界 120.00 -> 区外 5 min, 区内 15 min (0.25 h)
        (421000001, "2023-07-25 10:00:00", 119.99, 24.05, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (421000001, "2023-07-25 10:20:00", 120.03, 24.05, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        # 2. 跨 UTC 整点: 10:50 -> 11:10 (20 min) 全在区内 -> 10:00 桶 0.167h, 11:00 桶 0.167h
        (421000002, "2023-07-25 10:50:00", 120.02, 24.05, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
        (421000002, "2023-07-25 11:10:00", 120.06, 24.05, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
        # 3. 跨 UTC 午夜: 23:45 -> 00:15 (30 min) 全在区内 -> 07-25 日桶 0.25h, 07-26 日桶 0.25h
        (421000003, "2023-07-25 23:45:00", 120.03, 24.06, 8.0, 90.0, "在航", 6.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
        (421000003, "2023-07-26 00:15:00", 120.07, 24.06, 8.0, 90.0, "在航", 6.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
        # 4. 凹多边形 (U形) 水平横穿两侧臂: 121.05 -> 121.95 (30 min), 凹槽在 [121.30, 121.70]
        (421000004, "2023-07-25 14:00:00", 121.05, 24.80, 12.0, 90.0, "在航", 7.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (421000004, "2023-07-25 14:30:00", 121.95, 24.80, 12.0, 90.0, "在航", 7.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
    ]
    _write_synthetic_ais_parquet(pq, rows)
    spatial = SpatialRepository(AISRepository(ais_dir))

    # 验收 1: 非对称越界 0.25h（Grid == Trend == Flow/Dwell）
    kw_asym = dict(
        start_time="2023-07-25 10:00:00",
        end_time="2023-07-25 10:30:00",
        min_lon=120.00,
        max_lon=120.10,
        min_lat=24.00,
        max_lat=24.10,
        gap_minutes=30,
    )
    g1 = spatial.query_spatial_grid(cell_deg=0.1, **kw_asym)
    t1 = spatial.query_area_trend(bucket="hour", **kw_asym)
    fd1 = spatial.query_area_flow_dwell(**kw_asym)
    assert g1["totals"]["total_activity_hours"] == pytest.approx(0.25, abs=0.002)
    assert t1["summary"]["total_activity_hours"] == pytest.approx(0.25, abs=0.002)
    assert fd1["dwell_summary"]["total_inside_hours"] == pytest.approx(0.25, abs=0.002)

    # 验收 2: 跨整点 10:50 -> 11:10 精确均分到 10:00 与 11:00 两桶（各 ~0.167h）
    t_hr = spatial.query_area_trend(
        bucket="hour",
        start_time="2023-07-25 10:30:00",
        end_time="2023-07-25 11:30:00",
        min_lon=120.00,
        max_lon=120.10,
        min_lat=24.00,
        max_lat=24.10,
        gap_minutes=30,
    )
    by_hr = {b["bucket_time"]: b for b in t_hr["buckets"]}
    assert by_hr["2023-07-25 10:00:00"]["activity_hours"] == pytest.approx(10.0 / 60.0, abs=0.002)
    assert by_hr["2023-07-25 11:00:00"]["activity_hours"] == pytest.approx(10.0 / 60.0, abs=0.002)

    # 验收 3: 跨 UTC 午夜 23:45 -> 00:15 精确均分到 07-25 与 07-26 两日桶（各 0.25h）
    t_day = spatial.query_area_trend(
        bucket="day",
        start_time="2023-07-25 23:00:00",
        end_time="2023-07-26 02:00:00",
        min_lon=120.00,
        max_lon=120.10,
        min_lat=24.00,
        max_lat=24.10,
        gap_minutes=30,
    )
    by_day = {b["bucket_time"]: b for b in t_day["buckets"]}
    assert by_day["2023-07-25 00:00:00"]["activity_hours"] == pytest.approx(0.25, abs=0.002)
    assert by_day["2023-07-26 00:00:00"]["activity_hours"] == pytest.approx(0.25, abs=0.002)

    # 验收 4: 凹 U 形多边形横穿（两端在左右臂内，中段 [121.30, 121.70] 在凹槽区外，占比 0.4/0.9）
    u_poly = [
        [121.00, 24.00],
        [122.00, 24.00],
        [122.00, 25.00],
        [121.70, 25.00],
        [121.70, 24.50],
        [121.30, 24.50],
        [121.30, 25.00],
        [121.00, 25.00],
    ]
    kw_u = dict(
        start_time="2023-07-25 13:30:00",
        end_time="2023-07-25 15:00:00",
        polygon=u_poly,
        gap_minutes=30,
    )
    g_u = spatial.query_spatial_grid(cell_deg=0.1, **kw_u)
    t_u = spatial.query_area_trend(bucket="hour", **kw_u)
    fd_u = spatial.query_area_flow_dwell(**kw_u)
    # 121.05..121.30 (0.25°) + 121.70..121.95 (0.25°) = 0.50° / 0.90° of 0.5h = 5/18 h ≈ 0.2778 h
    expected_u_h = 0.5 * (0.50 / 0.90)
    assert g_u["totals"]["total_activity_hours"] == pytest.approx(expected_u_h, abs=0.003)
    assert t_u["summary"]["total_activity_hours"] == pytest.approx(expected_u_h, abs=0.003)
    assert fd_u["dwell_summary"]["total_inside_hours"] == pytest.approx(expected_u_h, abs=0.003)


def test_audit_d195cac_flow_dwell_full_export_mixed_zero_and_over_30_dwelling(tmp_path: Path):
    """P1: 进出停留导出按范围区分 all / dwelling，验证单页混合、零停留、35 艘停留 (>30上限) 与多页全量导出零漏船。"""
    import csv
    import io

    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "test_export_35.parquet"
    rows = []
    # 35 艘停留船（低速 0.2 kn 锚泊 45 min）+ 2 艘高速过境船（12 kn 不停留）= 共 37 艘
    for i in range(1, 36):
        mmsi = 422000000 + i
        lon = 120.10 + (i % 7) * 0.03
        lat = 24.10 + (i // 7) * 0.03
        rows.append((mmsi, "2023-07-25 10:00:00", lon, lat, 0.2, 0.0, "锚泊", 6.0, "XIAMEN", "Bulk", "XIAMEN", "In_Port_Stopped"))
        rows.append((mmsi, "2023-07-25 10:25:00", lon, lat, 0.2, 0.0, "锚泊", 6.0, "XIAMEN", "Bulk", "XIAMEN", "In_Port_Stopped"))
        rows.append((mmsi, "2023-07-25 10:45:00", lon, lat, 0.1, 0.0, "锚泊", 6.0, "XIAMEN", "Bulk", "XIAMEN", "In_Port_Stopped"))
    for j in range(1, 3):
        mmsi = 422900000 + j
        rows.append((mmsi, "2023-07-25 10:00:00", 119.90, 24.20 + j * 0.02, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"))
        rows.append((mmsi, "2023-07-25 10:20:00", 120.20, 24.20 + j * 0.02, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"))
        rows.append((mmsi, "2023-07-25 10:40:00", 120.60, 24.20 + j * 0.02, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"))
    _write_synthetic_ais_parquet(pq, rows)

    app = FastAPI()
    install_exception_handlers(app)
    app.state.container = AppContainer(settings=Settings(), ais_repo=AISRepository(ais_dir))
    app.include_router(vts_controller.router)
    client = TestClient(app)

    base_params = {
        "min_lon": 120.0,
        "max_lon": 120.5,
        "min_lat": 24.0,
        "max_lat": 24.5,
        "start_time": "2023-07-25 09:30:00",
        "end_time": "2023-07-25 11:30:00",
        "dwell_speed_kn": 1.0,
        "min_dwell_minutes": 30,
    }

    # 1. 后端全量导出 scope=all -> 全部 37 艘不漏船
    exp_all = client.get("/api/vts/spatial/area/flow-dwell/export", params={**base_params, "scope": "all"})
    assert exp_all.status_code == 200
    assert exp_all.headers["x-total-exported"] == "37"
    parsed_all = list(csv.DictReader(io.StringIO(exp_all.text.lstrip("\ufeff"))))
    assert len({r["mmsi"] for r in parsed_all}) == 37

    # 2. 后端全量导出 scope=dwelling -> 全部 35 艘（突破原 30 艘硬截断）
    exp_dw = client.get("/api/vts/spatial/area/flow-dwell/export", params={**base_params, "scope": "dwelling"})
    assert exp_dw.status_code == 200
    assert exp_dw.headers["x-total-exported"] == "35"
    parsed_dw = list(csv.DictReader(io.StringIO(exp_dw.text.lstrip("\ufeff"))))
    assert len({r["mmsi"] for r in parsed_dw}) == 35
    assert all(r["is_dwelling"] == "1" for r in parsed_dw)

    # 3. 仅筛选高速船（0 艘停留）：scope=all 导出 2 艘，scope=dwelling 导出 0 艘
    exp_fast_all = client.get("/api/vts/spatial/area/flow-dwell/export", params={**base_params, "min_speed": 5.0, "scope": "all"})
    exp_fast_dw = client.get("/api/vts/spatial/area/flow-dwell/export", params={**base_params, "min_speed": 5.0, "scope": "dwelling"})
    assert exp_fast_all.headers["x-total-exported"] == "2"
    assert exp_fast_dw.headers["x-total-exported"] == "0"

    # 4. 多页分页 scope=dwelling (page_size=15) 取齐 3 页 == 35 艘唯一 MMSI
    collected_dw: set[str] = set()
    for p in (1, 2, 3):
        r_p = client.get("/api/vts/spatial/area/flow-dwell", params={**base_params, "scope": "dwelling", "page": p, "page_size": 15})
        assert r_p.status_code == 200
        body = r_p.json()
        assert body["total_vessels"] == 35
        assert body["total_pages"] == 3
        collected_dw.update(v["mmsi"] for v in body["vessels"])
    assert len(collected_dw) == 35


def test_typhoon_stages_r34_physical_impact_window_buffer_and_daily_norm(tmp_path: Path):
    """C17 重构回归：按目标研究区 R34 大风圈识别真实影响期（不被远处风速峰值误导），支持隔离缓冲与不等长日均归一化。"""
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir()
    pq = ais_dir / "test_ty_r34.parquet"
    # 覆盖 2023-07-23 00:00 ~ 2023-07-30 00:00，研究区 [117..119, 21..23]
    rows = [
        # 2023-07-25（影响前）：2 艘船各航行 0.5h，总 1.0 h
        (415000001, "2023-07-25 10:00:00", 118.12, 22.12, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (415000001, "2023-07-25 10:30:00", 118.18, 22.12, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (415000002, "2023-07-25 14:00:00", 118.22, 22.22, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
        (415000002, "2023-07-25 14:30:00", 118.28, 22.22, 10.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
        # 2023-07-27（真正受影响中）：仅 1 艘船 0.25h
        (415000003, "2023-07-27 12:00:00", 118.12, 22.12, 6.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (415000003, "2023-07-27 12:15:00", 118.15, 22.12, 6.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        # 2023-07-29（真正影响后恢复）：2 艘船恢复，加边界锚点撑满时间范围
        (415000001, "2023-07-23 00:00:00", 125.0, 17.0, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (415000001, "2023-07-29 06:00:00", 118.12, 22.12, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (415000001, "2023-07-29 06:30:00", 118.18, 22.12, 12.0, 90.0, "在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
        (415000002, "2023-07-29 12:00:00", 118.22, 22.22, 11.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
        (415000002, "2023-07-29 12:30:00", 118.28, 22.22, 11.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
        (415000002, "2023-07-30 00:00:00", 118.28, 22.22, 11.0, 90.0, "在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
    ]
    _write_synthetic_ais_parquet(pq, rows)
    spatial = SpatialRepository(AISRepository(ais_dir))

    class _RealisticDoksuriRepo:
        @staticmethod
        def get_typhoon_track(storm: str):
            return {
                "storm": {
                    "sid": "2023202N14132",
                    "name": "DOKSURI",
                    "start_time": "2023-07-24 00:00:00",
                    "end_time": "2023-07-28 18:00:00",
                    "peak_wind_kt": 130.0,
                },
                "track": [
                    # 远处吕宋以东强风峰值（距研究区 >380 nm，绝不能被误选为影响中！）
                    {"obs_time": "2023-07-25 00:00:00", "lon": 124.8, "lat": 17.5, "max_wind_kt": 130.0, "r34_ne": 150.0, "r34_se": 150.0, "r34_sw": 150.0, "r34_nw": 150.0},
                    {"obs_time": "2023-07-26 00:00:00", "lon": 122.0, "lat": 19.0, "max_wind_kt": 105.0, "r34_ne": 130.0, "r34_se": 130.0, "r34_sw": 130.0, "r34_nw": 130.0},
                    # 真正 R34 覆盖研究区 [117..119, 21..23]：07-27 00:00 ~ 07-28 00:00（步长 6h -> 结束 07-28 06:00，30h）
                    {"obs_time": "2023-07-27 00:00:00", "lon": 119.5, "lat": 21.0, "max_wind_kt": 85.0, "r34_ne": 110.0, "r34_se": 110.0, "r34_sw": 110.0, "r34_nw": 110.0},
                    {"obs_time": "2023-07-27 06:00:00", "lon": 119.2, "lat": 21.5, "max_wind_kt": 90.0, "r34_ne": 110.0, "r34_se": 110.0, "r34_sw": 110.0, "r34_nw": 110.0},
                    {"obs_time": "2023-07-27 12:00:00", "lon": 119.0, "lat": 22.0, "max_wind_kt": 100.0, "r34_ne": 110.0, "r34_se": 110.0, "r34_sw": 110.0, "r34_nw": 110.0},
                    {"obs_time": "2023-07-27 18:00:00", "lon": 118.9, "lat": 22.8, "max_wind_kt": 95.0, "r34_ne": 90.0, "r34_se": 90.0, "r34_sw": 90.0, "r34_nw": 90.0},
                    {"obs_time": "2023-07-28 00:00:00", "lon": 118.7, "lat": 24.0, "max_wind_kt": 80.0, "r34_ne": 80.0, "r34_se": 80.0, "r34_sw": 80.0, "r34_nw": 80.0},
                    # 北上深入内陆远离研究区
                    {"obs_time": "2023-07-28 06:00:00", "lon": 118.2, "lat": 26.5, "max_wind_kt": 55.0, "r34_ne": 50.0, "r34_se": 50.0, "r34_sw": 50.0, "r34_nw": 50.0},
                    {"obs_time": "2023-07-28 12:00:00", "lon": 117.5, "lat": 28.5, "max_wind_kt": 30.0, "r34_ne": None, "r34_se": None, "r34_sw": None, "r34_nw": None},
                ],
            }

        @staticmethod
        def check_storm_ais_overlap(storm_meta, ais_meta):
            return {
                "ais_linked": True,
                "overlap_window": {"start": "2023-07-24 00:00:00", "end": "2023-07-28 18:00:00"},
            }

    # 1. R34 自动识别：应精准锁定 07-27 00:00 ~ 07-28 06:00（30h），影响后从 07-28 06:00 开始，绝不混入 07-27！
    res = spatial.compare_typhoon_stages(
        storm="DOKSURI",
        weather_repo=_RealisticDoksuriRepo(),
        stage_hours=48,
        impact_mode="r34",
        buffer_hours=0,
        metric="activity_hours",
        min_lon=117.0,
        max_lon=119.0,
        min_lat=21.0,
        max_lat=23.0,
    )
    det = res["impact_detection"]
    assert det["mode"] == "r34"
    assert det["matched"] is True
    assert det["closest_dist_nm"] == 0.0
    assert res["stages"]["during"]["time_window"]["start_time"] == "2023-07-27 00:00:00"
    assert res["stages"]["during"]["time_window"]["end_time"] == "2023-07-28 06:00:00"
    assert res["stages"]["before"]["time_window"]["end_time"] == "2023-07-27 00:00:00"
    assert res["stages"]["after"]["time_window"]["start_time"] == "2023-07-28 06:00:00"
    assert res["stages"]["before"]["totals"]["total_vessels"] == 2
    assert res["stages"]["during"]["totals"]["total_vessels"] == 1
    assert res["stages"]["after"]["totals"]["total_vessels"] == 2
    # 不等长窗口（48h vs 30h）且指标为 activity_hours -> delta_cells 已日均归一化
    assert res["during_vs_before"]["duration_truncated"] is True
    assert res["during_vs_before"]["delta_normalized_by_duration"] is True

    # 2. 隔离缓冲 buffer_hours=12：before 提前 12h 结束，after 延后 12h 开始
    res_buf = spatial.compare_typhoon_stages(
        storm="DOKSURI",
        weather_repo=_RealisticDoksuriRepo(),
        stage_hours=24,
        impact_mode="r34",
        buffer_hours=12,
        metric="density",
        min_lon=117.0,
        max_lon=119.0,
        min_lat=21.0,
        max_lat=23.0,
    )
    assert res_buf["stages"]["before"]["time_window"]["end_time"] == "2023-07-26 12:00:00"
    assert res_buf["stages"]["after"]["time_window"]["start_time"] == "2023-07-28 18:00:00"


