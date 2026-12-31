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
