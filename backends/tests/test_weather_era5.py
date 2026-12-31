"""Round 2A (B01-B12) ERA5 气象场/点查与台风多维检索单元测试 + FastAPI 接口集成测试。"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import xarray as xr
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backends.app.config.container import AppContainer
from backends.app.config.settings import Settings
from backends.app.controller import vts_controller
from backends.app.handler.exception_handler import install_exception_handlers
from backends.app.repository.weather_repo import WeatherRepository


def _create_synthetic_weather_dir(tmp_path: Path) -> Path:
    weather_dir = tmp_path / "weather"
    era5_dir = weather_dir / "era5" / "2023" / "07"
    typhoon_dir = weather_dir / "typhoon"
    era5_dir.mkdir(parents=True, exist_ok=True)
    typhoon_dir.mkdir(parents=True, exist_ok=True)

    times = np.array(["2023-07-27T11:00:00", "2023-07-27T12:00:00"], dtype="datetime64[ns]")
    lats = np.array([26.0, 25.0, 24.0, 23.0], dtype=np.float32)  # 北→南降序，与真实 ERA5 一致
    lons = np.array([118.0, 119.0, 120.0, 121.0], dtype=np.float32)

    # oper_2023_07.nc: u10=-10 m/s (东风吹向西), v10=0 m/s, msl=99500 Pa
    u10 = np.full((2, 4, 4), -10.0, dtype=np.float32)
    v10 = np.zeros((2, 4, 4), dtype=np.float32)
    msl = np.full((2, 4, 4), 99500.0, dtype=np.float32)
    oper_ds = xr.Dataset(
        data_vars={
            "u10": (("valid_time", "latitude", "longitude"), u10),
            "v10": (("valid_time", "latitude", "longitude"), v10),
            "msl": (("valid_time", "latitude", "longitude"), msl),
        },
        coords={"valid_time": times, "latitude": lats, "longitude": lons},
    )
    oper_ds.to_netcdf(era5_dir / "oper_2023_07.nc", engine="netcdf4")

    # wave_2023_07.nc: 左上角 [26N, 118E] 设为陆地 NaN；mdts 跨 0°/360° (355° 与 5°) 验证圆周插值
    swh = np.full((2, 4, 4), 3.2, dtype=np.float32)
    shts = np.full((2, 4, 4), 1.8, dtype=np.float32)
    mdts = np.full((2, 4, 4), 355.0, dtype=np.float32)
    mdts[:, :, 2:] = 5.0  # lon=119 为 355°, lon=120 为 5°, 中点 lon=119.5 应插值为 0° (而非 180°)
    swh[:, 0, 0] = np.nan
    shts[:, 0, 0] = np.nan
    mdts[:, 0, 0] = np.nan
    wave_ds = xr.Dataset(
        data_vars={
            "swh": (("valid_time", "latitude", "longitude"), swh),
            "shts": (("valid_time", "latitude", "longitude"), shts),
            "mdts": (("valid_time", "latitude", "longitude"), mdts),
        },
        coords={"valid_time": times, "latitude": lats, "longitude": lons},
    )
    wave_ds.to_netcdf(era5_dir / "wave_2023_07.nc", engine="netcdf4")

    # 台风 Parquet（覆盖多年份、多海盆与 SID 检索）
    ty_parquet = typhoon_dir / "typhoons_test.parquet"
    conn = duckdb.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE ty_tmp (
            sid VARCHAR,
            name VARCHAR,
            basin VARCHAR,
            obs_time TIMESTAMP,
            lat DOUBLE,
            lon DOUBLE,
            max_wind_kt DOUBLE,
            min_pres_hpa DOUBLE,
            storm_speed_kt DOUBLE,
            storm_dir_deg DOUBLE,
            r34_ne DOUBLE, r34_se DOUBLE, r34_sw DOUBLE, r34_nw DOUBLE,
            r50_ne DOUBLE, r50_se DOUBLE, r50_sw DOUBLE, r50_nw DOUBLE,
            r64_ne DOUBLE, r64_se DOUBLE, r64_sw DOUBLE, r64_nw DOUBLE
        )
        """
    )
    ty_rows = [
        ("2023201N14135", "DOKSURI", "WP", "2023-07-27 06:00:00", 21.8, 119.2, 95.0, 945.0, 10.0, 325.0, 160.0, 150.0, 140.0, 150.0, 80.0, 75.0, 70.0, 75.0, 40.0, 35.0, 35.0, 40.0),
        ("2023201N14135", "DOKSURI", "WP", "2023-07-27 12:00:00", 22.8, 118.8, 100.0, 940.0, 11.0, 330.0, 165.0, 155.0, 145.0, 155.0, 85.0, 80.0, 75.0, 80.0, 45.0, 40.0, 40.0, 45.0),
        ("2023228N12255", "HILARY", "EP", "2023-08-18 12:00:00", 17.5, -108.0, 115.0, 940.0, 12.0, 335.0, 140.0, 120.0, 110.0, 130.0, None, None, None, None, None, None, None, None),
        ("2024298N12142", "KONG-REY", "WP", "2024-10-30 12:00:00", 20.5, 123.4, 120.0, 925.0, 14.0, 315.0, 200.0, 180.0, 170.0, 190.0, 100.0, 90.0, 85.0, 95.0, 50.0, 45.0, 45.0, 50.0),
    ]
    conn.executemany(
        "INSERT INTO ty_tmp VALUES (?, ?, ?, CAST(? AS TIMESTAMP), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ty_rows,
    )
    conn.execute(f"COPY ty_tmp TO '{ty_parquet.as_posix()}' (FORMAT PARQUET)")
    conn.close()
    return weather_dir


def _build_test_client(tmp_path: Path) -> TestClient:
    weather_dir = _create_synthetic_weather_dir(tmp_path)
    ais_dir = tmp_path / "ais"
    ais_dir.mkdir(parents=True, exist_ok=True)
    repo = WeatherRepository(weather_dir, ais_data_dir=ais_dir)
    app = FastAPI()
    app.state.container = AppContainer(settings=Settings(), weather_repo=repo)
    install_exception_handlers(app)
    app.include_router(vts_controller.router)
    return TestClient(app)


def test_era5_field_wind_wave_swell_and_bounds(tmp_path: Path) -> None:
    weather_dir = _create_synthetic_weather_dir(tmp_path)
    repo = WeatherRepository(weather_dir, ais_data_dir=tmp_path / "ais")

    wind = repo.get_era5_field("wind", "2023-07-27 12:15:00", min_lon=118.0, min_lat=23.0, max_lon=121.0, max_lat=26.0)
    assert wind["coverage_status"] == "covered"
    assert wind["unit"] == "kt"
    assert wind["vector_source"] == "wind_10m"
    assert wind["matched_time"] == "2023-07-27 12:00:00"
    assert wind["rows"] == 4 and wind["cols"] == 4
    assert abs(wind["stats"]["max"] - 19.44) < 0.05
    assert len(wind["vectors"]) > 0
    # u10=-10, v10=0 -> 风吹向正西 (flow_deg=270°, 来向 from_deg=90° 正东风)
    assert abs(wind["vectors"][0]["flow_deg"] - 270.0) < 0.5
    assert abs(wind["vectors"][0]["from_deg"] - 90.0) < 0.5

    wave = repo.get_era5_field("wave", "2023-07-27 12:00:00")
    assert wave["coverage_status"] == "covered"
    assert wave["unit"] == "m"
    assert wave["vector_source"] == "total_swell"
    assert wave["values"][0] is None  # [26N, 118E] 陆地掩膜 -> None
    assert abs(wave["stats"]["max"] - 3.2) < 0.05

    swell = repo.get_era5_field("swell", "2023-07-27 12:00:00")
    assert swell["coverage_status"] == "covered"
    assert abs(swell["stats"]["max"] - 1.8) < 0.05

    out_time = repo.get_era5_field("wind", "2024-10-30 12:00:00")
    assert out_time["coverage_status"] == "outside_time_range"

    out_bbox = repo.get_era5_field("wind", "2023-07-27 12:00:00", min_lon=140.0, min_lat=40.0, max_lon=145.0, max_lat=45.0)
    assert out_bbox["coverage_status"] == "outside_coverage"


def test_era5_point_bilinear_circular_angle_and_land_mask(tmp_path: Path) -> None:
    weather_dir = _create_synthetic_weather_dir(tmp_path)
    repo = WeatherRepository(weather_dir, ais_data_dir=tmp_path / "ais")

    # (24.5N, 119.5E) 恰好位于 355° (lon=119) 与 5° (lon=120) 中间 -> 圆周均值应为 0°/360° (靠近 0°)
    pt = repo.get_era5_point(24.5, 119.5, "2023-07-27 12:00:00")
    assert pt["coverage_status"] == "covered"
    assert pt["wind"] is not None
    assert abs(pt["wind"]["speed_ms"] - 10.0) < 0.05
    assert pt["wind"]["beaufort"] == 5
    assert pt["wind"]["compass_16"] == "E"
    assert pt["pressure_hpa"] == 995.0
    assert pt["wave"] == {"swh_m": 3.2}
    assert pt["swell"] is not None
    assert pt["swell"]["shts_m"] == 1.8
    mdts_deg = pt["swell"]["mdts_deg"]
    assert mdts_deg is not None
    assert min(mdts_deg, 360.0 - mdts_deg) < 1.0  # 杜绝 180° 错误平均
    assert pt["swell"]["compass_16"] == "N"
    assert pt["note"] is None

    # 陆地掩膜格点 (26.0N, 118.0E): swh/shts 全 NaN -> 返回风压 + 中文掩膜提示
    land = repo.get_era5_point(26.0, 118.0, "2023-07-27 12:00:00")
    assert land["coverage_status"] == "covered"
    assert land["wind"] is not None
    assert land["pressure_hpa"] == 995.0
    assert land["wave"] is None
    assert land["note"] is not None and "掩膜" in land["note"]


def test_typhoon_search_and_vts_weather_http_endpoints(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    # B01/B02/B03 HTTP 网格查询
    r_field = client.get("/api/vts/weather/era5/field", params={"field": "wind", "at_time": "2023-07-27 12:00:00"})
    assert r_field.status_code == 200
    assert r_field.json()["coverage_status"] == "covered"

    # B04 HTTP 单点查询
    r_pt = client.get("/api/vts/weather/era5/point", params={"lat": 24.5, "lon": 119.5, "at_time": "2023-07-27 12:00:00"})
    assert r_pt.status_code == 200
    assert r_pt.json()["pressure_hpa"] == 995.0

    # B07 全海盆 + 年份 + SID 编号多维检索
    r_all_2023 = client.get("/api/vts/weather/typhoons", params={"basin": "ALL", "year": 2023})
    assert r_all_2023.status_code == 200
    names_2023 = {t["name"] for t in r_all_2023.json()["typhoons"]}
    assert names_2023 == {"DOKSURI", "HILARY"}

    r_sid = client.get("/api/vts/weather/typhoons", params={"basin": "ALL", "q": "2023201"})
    assert r_sid.status_code == 200
    storms = r_sid.json()["typhoons"]
    assert len(storms) == 1 and storms[0]["name"] == "DOKSURI"

    r_wp_2024 = client.get("/api/vts/weather/typhoons", params={"basin": "WP", "year": 2024})
    assert r_wp_2024.status_code == 200
    assert [t["name"] for t in r_wp_2024.json()["typhoons"]] == ["KONG-REY"]


def _create_round2b_synthetic_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """构造 Round 2B 全面回归夹具：多于 60 艘船、跨帧移出风圈、最近距离与最小 R34 比分离、2 小时缺报与零半径风圈。"""
    weather_dir = _create_synthetic_weather_dir(tmp_path)
    # 覆写台风 Parquet：增加 06:00/12:00 半径差异以及一条 2023-07 东太平洋非重合台风用于验证真实空间交集
    ty_parquet = weather_dir / "typhoon" / "typhoons_test.parquet"
    conn = duckdb.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE ty_tmp (
            sid VARCHAR, name VARCHAR, basin VARCHAR, obs_time TIMESTAMP,
            lat DOUBLE, lon DOUBLE, max_wind_kt DOUBLE, min_pres_hpa DOUBLE,
            storm_speed_kt DOUBLE, storm_dir_deg DOUBLE,
            r34_ne DOUBLE, r34_se DOUBLE, r34_sw DOUBLE, r34_nw DOUBLE,
            r50_ne DOUBLE, r50_se DOUBLE, r50_sw DOUBLE, r50_nw DOUBLE,
            r64_ne DOUBLE, r64_se DOUBLE, r64_sw DOUBLE, r64_nw DOUBLE
        )
        """
    )
    conn.executemany(
        "INSERT INTO ty_tmp VALUES (?, ?, ?, CAST(? AS TIMESTAMP), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            # 06:00 DOKSURI 在 (24.0N, 119.5E), NE R34=100nm, SE R34=0(测试零半径缺测), NW R34=120nm
            ("2023201N14135", "DOKSURI", "WP", "2023-07-27 06:00:00", 24.0, 119.5, 90.0, 950.0, 10.0, 330.0, 100.0, 0.0, 120.0, 120.0, 50.0, 0.0, 60.0, 60.0, 25.0, 0.0, 30.0, 30.0),
            # 12:00 DOKSURI 在 (24.0N, 119.5E), NE R34 扩张到 220nm（使 Ship Y 在 12:00 距离更远但 R34 比更小！）
            ("2023201N14135", "DOKSURI", "WP", "2023-07-27 12:00:00", 24.0, 119.5, 100.0, 940.0, 11.0, 330.0, 220.0, 120.0, 120.0, 120.0, 90.0, 60.0, 60.0, 60.0, 45.0, 30.0, 30.0, 30.0),
            # 同在 2023-07 但位于东太平洋 (-108E) 的风暴：时间重合但空间不重合 -> ais_linked 必须为 False!
            ("2023202N15252", "CALVIN", "EP", "2023-07-27 06:00:00", 15.0, -108.0, 75.0, 980.0, 12.0, 280.0, 100.0, 90.0, 80.0, 90.0, None, None, None, None, None, None, None, None),
        ],
    )
    conn.execute(f"COPY ty_tmp TO '{ty_parquet.as_posix()}' (FORMAT PARQUET)")

    ais_dir = tmp_path / "ais_r2b" / "2023" / "07"
    ais_dir.mkdir(parents=True, exist_ok=True)
    ais_parquet = ais_dir / "ais_2023_07.parquet"

    rows: list[tuple[object, ...]] = [
        # Ship X (413900001): 06:05 在台风中心附近 (dist=0nm, R64内)，12:00 已远航至 (26.0N, 124.0E) (>260nm, 在 R34 外)
        (413900001, "2023-07-27 06:05:00", 119.50, 24.00, 14.0, 70.0, "机动船在航", 8.0, "KAOHSIUNG", "Container", "Open_Sea", "Open_Sea"),
        (413900001, "2023-07-27 12:00:00", 124.00, 26.00, 15.0, 70.0, "机动船在航", 8.0, "KAOHSIUNG", "Container", "Open_Sea", "Open_Sea"),
        # Ship Y (413900002): NE 象限 —— 06:00 距 ~85nm (R34=100 -> ratio=0.85)，12:00 距 ~96nm (R34=220 -> ratio=0.44)
        # 且 11:00 -> 11:20 正常 (20m), 11:20 -> 13:20 缺报 2 小时 (gap_minutes=30 绝不计入暴露) -> 13:20
        (413900002, "2023-07-27 06:00:00", 120.50, 25.00, 12.0, 45.0, "机动船在航", 9.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
        (413900002, "2023-07-27 11:00:00", 120.70, 25.10, 11.0, 45.0, "机动船在航", 9.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
        (413900002, "2023-07-27 11:20:00", 120.72, 25.12, 10.5, 45.0, "机动船在航", 9.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
        (413900002, "2023-07-27 12:00:00", 120.75, 25.15, 10.0, 45.0, "机动船在航", 9.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
        # Ship Z (413900003): 位于 SE 象限 (23.5N, 120.0E)，06:00 时 SE r34=0 -> 必须标记 insufficient_radii 且 r34_ratio=None
        (413900003, "2023-07-27 06:00:00", 120.00, 23.50, 9.0, 135.0, "机动船在航", 7.0, "SHANTOU", "Bulk", "Open_Sea", "Open_Sea"),
    ]
    # 再构造 62 艘位于 R34 内的船舶（11:55 UTC），验证全量去重计数 > 60 且分页完整不截断
    for i in range(62):
        mmsi = 413910000 + i
        lon = 119.6 + (i % 10) * 0.08
        lat = 24.1 + (i // 10) * 0.08
        rows.append(
            (mmsi, "2023-07-27 11:55:00", lon, lat, 11.0, 80.0, "机动船在航", 7.5, "XIAMEN", "Container", "Open_Sea", "Open_Sea")
        )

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
        rows,
    )
    conn.execute(f"COPY ais_tmp TO '{ais_parquet.as_posix()}' (FORMAT PARQUET)")
    conn.close()
    return weather_dir, tmp_path / "ais_r2b"


def test_typhoon_screening_moment_vs_period_over_60_and_spatiotemporal_link(tmp_path: Path) -> None:
    """回归核查：当前帧/期间分模式、>60艘不截断分页、最近距离与最小R34比分离、超期/缺数据显式状态及真实时空交集。"""
    from backends.app.repository.ais_repo import AISRepository

    weather_dir, ais_dir = _create_round2b_synthetic_fixture(tmp_path)
    ais_repo = AISRepository(ais_dir)
    weather_repo = WeatherRepository(weather_dir, ais_data_dir=ais_dir)

    app = FastAPI()
    app.state.container = AppContainer(settings=Settings(), ais_repo=ais_repo, weather_repo=weather_repo)
    install_exception_handlers(app)
    app.include_router(vts_controller.router)
    client = TestClient(app)

    # 1. 真实时空交集：同在 2023-07 的东太平洋风暴 CALVIN 不得误标 ais_linked=True
    r_list = client.get("/api/vts/weather/typhoons", params={"basin": "ALL", "year": 2023})
    assert r_list.status_code == 200
    by_name = {t["name"]: t for t in r_list.json()["typhoons"]}
    assert by_name["DOKSURI"]["ais_linked"] is True
    assert by_name["CALVIN"]["ais_linked"] is False

    # 2. B20 当前帧 12:00 R34 选船：Ship X 在 12:00 已移出 R34，不得混用 06:05 旧位置；总数 63 艘 (>60) 支持分页
    r_m1 = client.get(
        "/api/vts/weather/typhoons/DOKSURI/vessels",
        params={"mode": "moment", "at_time": "2023-07-27 12:00:00", "filter_mode": "r34", "page": 1, "page_size": 20},
    )
    assert r_m1.status_code == 200
    m1 = r_m1.json()
    assert m1["status"] == "ok"
    assert m1["total_matched"] == 63  # 62 艘 + Ship Y (Ship X 在 12:00 已在 R34 外)
    assert m1["returned_count"] == 20
    assert m1["total_pages"] == 4
    all_moment_mmsis = {v["mmsi"] for v in m1["map_vessels"]}
    assert "413900001" not in all_moment_mmsis
    assert "413900002" in all_moment_mmsis

    # 第 4 页应返回剩余 3 艘
    r_m4 = client.get(
        "/api/vts/weather/typhoons/DOKSURI/vessels",
        params={"mode": "moment", "at_time": "2023-07-27 12:00:00", "filter_mode": "r34", "page": 4, "page_size": 20},
    )
    assert r_m4.status_code == 200 and r_m4.json()["returned_count"] == 3

    # 3. 06:00 帧验证 SE 零半径 -> Ship Z 必须被标为 insufficient_radii（绝不误算为圈内或除以零）
    r_m06 = client.get(
        "/api/vts/weather/typhoons/DOKSURI/vessels",
        params={"mode": "moment", "at_time": "2023-07-27 06:05:00", "filter_mode": "radius", "max_distance_nm": 200},
    )
    assert r_m06.status_code == 200
    m06_by_mmsi = {v["mmsi"]: v for v in r_m06.json()["vessels"]}
    assert m06_by_mmsi["413900003"]["ring_status"] == "insufficient_radii"
    assert m06_by_mmsi["413900003"]["r34_ratio"] is None

    # 4. 超出台风生命周期必须返回显式 outside_lifecycle 状态
    r_out = client.get(
        "/api/vts/weather/typhoons/DOKSURI/vessels",
        params={"mode": "moment", "at_time": "2023-07-30 12:00:00", "filter_mode": "r34"},
    )
    assert r_out.status_code == 200 and r_out.json()["status"] == "outside_lifecycle"

    # 5. B21/B23/B24 期间去重筛查：包含 Ship X (06:05 命中) + Ship Y + 62 艘 = 64 艘，且 Ship Y 的最近距离帧与最小 R34 比帧分别记录！
    r_p = client.get(
        "/api/vts/weather/typhoons/DOKSURI/vessels",
        params={
            "mode": "period",
            "filter_mode": "r34",
            "start_time": "2023-07-27 05:00:00",
            "end_time": "2023-07-27 13:00:00",
            "gap_minutes": 30,
            "page": 1,
            "page_size": 100,
        },
    )
    assert r_p.status_code == 200
    pdata = r_p.json()
    assert pdata["status"] == "ok"
    assert pdata["total_matched"] == 64
    p_by_mmsi = {v["mmsi"]: v for v in pdata["vessels"]}
    assert p_by_mmsi["413900001"]["closest_ais_time"] == "2023-07-27 06:05:00"
    assert p_by_mmsi["413900001"]["closest_distance_nm"] == 0.0

    # Ship Y: 06:00 距离最近，11:00 匹配 12:00 扩张风圈 (R34=220nm) 且距离小于 12:00 -> 最小 R34 比在 11:00，两个关键帧不同！
    ship_y = p_by_mmsi["413900002"]
    assert ship_y["closest_ais_time"] == "2023-07-27 06:00:00"
    assert ship_y["min_r34_ratio_time"] == "2023-07-27 11:00:00"
    assert ship_y["min_r34_ratio"] < ship_y["closest_r34_ratio"]
    # Ship Y 在 06:00->11:00 (5h gap > 30m) 和 11:20->12:00 (40m > 30m) 均为缺报未知，仅 11:00->11:20 (20m = 0.33h) 计入有效暴露！
    assert abs(ship_y["observed_hours"] - 0.33) <= 0.02
    assert abs(ship_y["r34_exposure_hours"] - 0.33) <= 0.02
    assert ship_y["unknown_gap_hours"] >= 5.5


def test_along_track_weather_exposure_gaps_and_multi_vessel_compare(tmp_path: Path) -> None:
    """验证 B13-B19 单船沿途风浪/台风暴露（含缺报不累计）与 B25 多船暴露对比。"""
    from backends.app.repository.ais_repo import AISRepository

    weather_dir, ais_dir = _create_round2b_synthetic_fixture(tmp_path)
    ais_repo = AISRepository(ais_dir)
    weather_repo = WeatherRepository(weather_dir, ais_data_dir=ais_dir)

    app = FastAPI()
    app.state.container = AppContainer(settings=Settings(), ais_repo=ais_repo, weather_repo=weather_repo)
    install_exception_handlers(app)
    app.include_router(vts_controller.router)
    client = TestClient(app)

    # B13-B19: Ship Y 沿途气象与杜苏芮距离/风圈比
    r_exp = client.get(
        "/api/vts/weather/vessel-exposure/413900002",
        params={
            "start_time": "2023-07-27 05:00:00",
            "end_time": "2023-07-27 13:00:00",
            "storm": "DOKSURI",
            "gap_minutes": 30,
        },
    )
    assert r_exp.status_code == 200
    exp_body = r_exp.json()
    assert len(exp_body["series"]) == 4
    exp_sum = exp_body["exposure"]
    assert exp_sum["max_wind_kt"] is not None and abs(exp_sum["max_wind_kt"] - 19.44) < 0.1
    assert exp_sum["max_swh_m"] == 3.2
    assert exp_sum["max_swell_m"] == 1.8
    assert exp_sum["min_typhoon_dist_time"] == "2023-07-27 06:00:00"
    assert exp_sum["min_r34_ratio_time"] == "2023-07-27 11:00:00"
    assert abs(exp_sum["observed_hours"] - 0.33) <= 0.02
    assert abs(exp_sum["r34_exposure_hours"] - 0.33) <= 0.02
    assert exp_sum["unknown_gap_hours"] >= 5.5

    # B25: 同台风同时窗多船对比
    r_cmp = client.post(
        "/api/vts/weather/vessels-compare",
        json={
            "mmsis": ["413900001", "413900002", "413900003"],
            "start_time": "2023-07-27 05:00:00",
            "end_time": "2023-07-27 13:00:00",
            "storm": "DOKSURI",
            "gap_minutes": 30,
        },
    )
    assert r_cmp.status_code == 200
    cmp_body = r_cmp.json()
    assert len(cmp_body["vessels"]) == 3
    # 按最近台风距离升序排列，Ship X (0.0nm) 排首位
    assert cmp_body["vessels"][0]["mmsi"] == "413900001"
    assert cmp_body["vessels"][0]["min_typhoon_dist_nm"] == 0.0


def test_audit_36aac9c_full_track_sampling_invariance_and_exact_extrema(tmp_path: Path) -> None:
    """36aac9c 复核 P0 回归：
    1) 连续 96 小时每分钟一条（5761 点），绘制 180/240/500 点均须报有效 96.0h、未知 0.0h；
    2) 361 点等速向东在 06:01 穿过台风中心，绘制 180/240 点及多船对比均须报最近 0.0nm 且 06:01 强制保留在图中。
    """
    from datetime import datetime, timedelta

    from backends.app.repository.ais_repo import AISRepository

    weather_dir = _create_synthetic_weather_dir(tmp_path)
    ty_parquet = weather_dir / "typhoon" / "typhoons_test.parquet"
    conn = duckdb.connect(":memory:")
    conn.execute(
        """
        CREATE TABLE ty_tmp (
            sid VARCHAR, name VARCHAR, basin VARCHAR, obs_time TIMESTAMP,
            lat DOUBLE, lon DOUBLE, max_wind_kt DOUBLE, min_pres_hpa DOUBLE,
            storm_speed_kt DOUBLE, storm_dir_deg DOUBLE,
            r34_ne DOUBLE, r34_se DOUBLE, r34_sw DOUBLE, r34_nw DOUBLE,
            r50_ne DOUBLE, r50_se DOUBLE, r50_sw DOUBLE, r50_nw DOUBLE,
            r64_ne DOUBLE, r64_se DOUBLE, r64_sw DOUBLE, r64_nw DOUBLE
        )
        """
    )
    conn.executemany(
        "INSERT INTO ty_tmp VALUES (?, ?, ?, CAST(? AS TIMESTAMP), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("2023999N24119", "TESTSTORM", "WP", "2023-07-24 00:00:00", 24.0, 119.5, 90.0, 950.0, 10.0, 90.0, 120.0, 120.0, 120.0, 120.0, 60.0, 60.0, 60.0, 60.0, 30.0, 30.0, 30.0, 30.0),
            ("2023999N24119", "TESTSTORM", "WP", "2023-07-27 06:00:00", 24.0, 119.5, 90.0, 950.0, 10.0, 90.0, 120.0, 120.0, 120.0, 120.0, 60.0, 60.0, 60.0, 60.0, 30.0, 30.0, 30.0, 30.0),
            ("2023999N24119", "TESTSTORM", "WP", "2023-07-27 12:00:00", 24.0, 119.5, 90.0, 950.0, 10.0, 90.0, 120.0, 120.0, 120.0, 120.0, 60.0, 60.0, 60.0, 60.0, 30.0, 30.0, 30.0, 30.0),
            ("2023999N24119", "TESTSTORM", "WP", "2023-07-28 00:00:00", 24.0, 119.5, 90.0, 950.0, 10.0, 90.0, 120.0, 120.0, 120.0, 120.0, 60.0, 60.0, 60.0, 60.0, 30.0, 30.0, 30.0, 30.0),
        ],
    )
    conn.execute(f"COPY ty_tmp TO '{ty_parquet.as_posix()}' (FORMAT PARQUET)")

    ais_dir = tmp_path / "ais_96h" / "2023" / "07"
    ais_dir.mkdir(parents=True, exist_ok=True)
    ais_parquet = ais_dir / "ais_2023_07.parquet"

    rows: list[tuple[object, ...]] = []
    # Ship 1: 连续 96 小时每分钟一条（5761 点），零缺口
    t0 = datetime(2023, 7, 24, 0, 0, 0)
    for m in range(96 * 60 + 1):
        ts = (t0 + timedelta(minutes=m)).isoformat(sep=" ")
        rows.append((413700001, ts, 119.60, 24.10, 12.0, 90.0, "机动船在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"))

    # Ship 2: 361 点等速向东（06:00 -> 12:00 每分钟 1 点），06:01 精准穿过台风中心 (24.0N, 119.5E)
    t_cross = datetime(2023, 7, 27, 6, 0, 0)
    for m in range(361):
        ts = (t_cross + timedelta(minutes=m)).isoformat(sep=" ")
        lon = 119.50 + (m - 1) * 0.005  # m=1 (06:01:00) 恰好 lon=119.50, lat=24.00 -> dist=0.0nm
        rows.append((413700002, ts, lon, 24.00, 15.0, 90.0, "机动船在航", 8.5, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"))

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
        rows,
    )
    conn.execute(f"COPY ais_tmp TO '{ais_parquet.as_posix()}' (FORMAT PARQUET)")
    conn.close()

    ais_repo = AISRepository(tmp_path / "ais_96h")
    weather_repo = WeatherRepository(weather_dir, ais_data_dir=tmp_path / "ais_96h")

    # 用例 1: 96h × 1min，无论 max_points=180 / 240 / 500，有效时长必须全部严格等于 96.0h，未知 0.0h
    for mp in (180, 240, 500):
        res = weather_repo.analyze_vessel_along_track_weather(
            "413700001",
            start_time="2023-07-24 00:00:00",
            end_time="2023-07-28 00:00:00",
            gap_minutes=30,
            max_points=mp,
            ais_repo=ais_repo,
        )
        assert res["raw_point_count"] == 5761
        assert res["sampled_point_count"] <= mp
        assert res["exposure"]["observed_hours"] == 96.0
        assert res["exposure"]["unknown_gap_hours"] == 0.0
        assert res["exposure"]["gap_count"] == 0

    # 用例 2: 361 点 06:01 穿过中心，无论 180/240 点还是多船对比，最近距离必为 0.0nm 且 06:01 保留在 series 中
    for mp in (180, 240):
        res2 = weather_repo.analyze_vessel_along_track_weather(
            "413700002",
            start_time="2023-07-27 06:00:00",
            end_time="2023-07-27 12:00:00",
            storm="TESTSTORM",
            gap_minutes=30,
            max_points=mp,
            ais_repo=ais_repo,
        )
        assert res2["exposure"]["min_typhoon_dist_nm"] == 0.0
        assert res2["exposure"]["min_typhoon_dist_time"] == "2023-07-27 06:01:00"
        assert any(p["time_utc"] == "2023-07-27 06:01:00" and p["typhoon_dist_nm"] == 0.0 for p in res2["series"])

    cmp_res = weather_repo.compare_vessels_exposure(
        ["413700001", "413700002"],
        start_time="2023-07-27 06:00:00",
        end_time="2023-07-27 12:00:00",
        storm="TESTSTORM",
        gap_minutes=30,
        ais_repo=ais_repo,
    )
    by_m = {v["mmsi"]: v for v in cmp_res["vessels"]}
    assert by_m["413700002"]["min_typhoon_dist_nm"] == 0.0
    assert by_m["413700002"]["min_typhoon_dist_time"] == "2023-07-27 06:01:00"


def test_audit_36aac9c_gap_parity_zero_overlap_and_strict_bounds(tmp_path: Path) -> None:
    """36aac9c 复核 P0/P1 回归：
    3) 统一 gap_minutes 下，期间筛查、单船暴露与多船对比的 R34 暴露完全一致；
    4) 10 分钟从已知 R34 圈内进入半径未知象限 -> r34_unknown_hours=0.17, r34_exposure_hours=0.0（零重叠）；
    5) 台风仅 06:00 & 12:00 两帧 -> 04:00 与 14:00 均返回 outside_lifecycle（不外延 3 小时）。
    """
    from backends.app.repository.ais_repo import AISRepository

    weather_dir, ais_dir = _create_round2b_synthetic_fixture(tmp_path)
    # 覆写 AIS：构造精确的 10 分钟已知->未知半径切换船 + 40 分钟间隔船 + 04:00/14:00 边界外船
    ais_parquet = ais_dir / "2023" / "07" / "ais_2023_07.parquet"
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
            # Ship A (413600001): 06:00 在 NE 象限已知 R34 圈内 (dist~25nm <= 100nm)，06:10 进入 SE 象限 (r34_se=0 未知!)
            (413600001, "2023-07-27 06:00:00", 119.80, 24.30, 12.0, 160.0, "机动船在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
            (413600001, "2023-07-27 06:10:00", 119.80, 23.70, 12.0, 160.0, "机动船在航", 8.0, "XIAMEN", "Container", "Open_Sea", "Open_Sea"),
            # Ship B (413600002): 06:00 -> 06:20 (20m) -> 07:00 (40m 间隔) 全在 NE 圈内
            (413600002, "2023-07-27 06:00:00", 119.80, 24.30, 11.0, 90.0, "机动船在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
            (413600002, "2023-07-27 06:20:00", 119.82, 24.32, 11.0, 90.0, "机动船在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
            (413600002, "2023-07-27 07:00:00", 119.85, 24.35, 11.0, 90.0, "机动船在航", 7.0, "XIAMEN", "Bulk", "Open_Sea", "Open_Sea"),
            # Ship C (413600003): 仅在台风观测边界外 04:00 和 14:00 出现
            (413600003, "2023-07-27 04:00:00", 119.60, 24.10, 10.0, 90.0, "机动船在航", 6.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
            (413600003, "2023-07-27 14:00:00", 119.60, 24.10, 10.0, 90.0, "机动船在航", 6.0, "XIAMEN", "Tanker", "Open_Sea", "Open_Sea"),
        ],
    )
    conn.execute(f"COPY ais_tmp TO '{ais_parquet.as_posix()}' (FORMAT PARQUET)")
    conn.close()

    ais_repo = AISRepository(ais_dir)
    weather_repo = WeatherRepository(weather_dir, ais_data_dir=ais_dir)

    # 3) 统一 gap_minutes（分别测 30m 与 60m），期间筛查 / 单船 / 多船三处 R34 暴露完全一致！
    for gm, expected_r34 in ((30, 0.33), (60, 1.0)):
        p_res = weather_repo.screen_typhoon_vessels_period(
            "DOKSURI", filter_mode="r34", start_time="2023-07-27 06:00:00", end_time="2023-07-27 12:00:00", gap_minutes=gm, ais_repo=ais_repo
        )
        p_b = {v["mmsi"]: v for v in p_res["vessels"]}["413600002"]
        s_b = weather_repo.analyze_vessel_along_track_weather(
            "413600002", start_time="2023-07-27 06:00:00", end_time="2023-07-27 12:00:00", storm="DOKSURI", gap_minutes=gm, ais_repo=ais_repo
        )["exposure"]
        c_b = weather_repo.compare_vessels_exposure(
            ["413600002"], start_time="2023-07-27 06:00:00", end_time="2023-07-27 12:00:00", storm="DOKSURI", gap_minutes=gm, ais_repo=ais_repo
        )["vessels"][0]
        assert p_b["r34_exposure_hours"] == expected_r34
        assert s_b["r34_exposure_hours"] == expected_r34
        assert c_b["r34_exposure_hours"] == expected_r34

    # 4) 10 分钟已知圈内 -> 半径未知象限：零重叠（r34_unknown_hours=0.17, r34_exposure_hours=0.0）
    p_all = weather_repo.screen_typhoon_vessels_period(
        "DOKSURI", filter_mode="r34", start_time="2023-07-27 06:00:00", end_time="2023-07-27 12:00:00", gap_minutes=30, ais_repo=ais_repo
    )
    p_a = {v["mmsi"]: v for v in p_all["vessels"]}["413600001"]
    s_a = weather_repo.analyze_vessel_along_track_weather(
        "413600001", start_time="2023-07-27 06:00:00", end_time="2023-07-27 12:00:00", storm="DOKSURI", gap_minutes=30, ais_repo=ais_repo
    )["exposure"]
    assert p_a["r34_unknown_hours"] == 0.17 and p_a["r34_exposure_hours"] == 0.0 and p_a["r34_known_hours"] == 0.0
    assert s_a["r34_unknown_hours"] == 0.17 and s_a["r34_exposure_hours"] == 0.0 and s_a["r34_known_hours"] == 0.0

    # 5) 严格观测边界 [06:00, 12:00]：04:00 和 14:00 均返回 outside_lifecycle，且期间筛查不包含 Ship C
    m_04 = weather_repo.screen_typhoon_vessels_moment("DOKSURI", "2023-07-27 04:00:00", filter_mode="r34", ais_repo=ais_repo)
    m_14 = weather_repo.screen_typhoon_vessels_moment("DOKSURI", "2023-07-27 14:00:00", filter_mode="r34", ais_repo=ais_repo)
    assert m_04["status"] == "outside_lifecycle" and m_04["total_matched"] == 0
    assert m_14["status"] == "outside_lifecycle" and m_14["total_matched"] == 0

    p_wide = weather_repo.screen_typhoon_vessels_period(
        "DOKSURI", filter_mode="radius", max_distance_nm=200, start_time="2023-07-27 03:00:00", end_time="2023-07-27 16:00:00", gap_minutes=30, ais_repo=ais_repo
    )
    assert "413600003" not in {v["mmsi"] for v in p_wide["vessels"]}


