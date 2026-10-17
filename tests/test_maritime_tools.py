"""Geometry and dataset-backed maritime tools; WGS84 degrees, knots, nautical miles."""
import math
import shutil
import tempfile
from pathlib import Path

import pytest

from conftest import PROJECT_ROOT
import maritime_tools as tools


@pytest.fixture
def data_root():
    """Project-local CSV root; the system temp dir is not writable here."""
    path = Path(tempfile.mkdtemp(dir=PROJECT_ROOT / 'tests'))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_distance_nm_one_degree_of_longitude_at_the_equator():
    assert tools.distance_nm(0, 0, 0, 1) == pytest.approx(60.0, abs=0.2)


def test_distance_nm_is_symmetric_and_zero_for_identical_points():
    assert tools.distance_nm(31.2, 121.5, 31.2, 121.5) == pytest.approx(0.0, abs=1e-9)
    assert tools.distance_nm(31.2, 121.5, 30.0, 122.0) == pytest.approx(
        tools.distance_nm(30.0, 122.0, 31.2, 121.5), abs=1e-9)


def test_distance_nm_rejects_out_of_range_coordinates():
    with pytest.raises(ValueError, match='经纬度超出范围'):
        tools.distance_nm(91, 0, 0, 0)
    with pytest.raises(ValueError, match='经纬度超出范围'):
        tools.distance_nm(0, 0, 0, 181)


def test_bearing_north_east_south_west():
    origin = {'lat': 0.0, 'lon': 0.0}
    assert math.degrees(tools.bearing(origin, {'lat': 1.0, 'lon': 0.0})) == pytest.approx(0.0, abs=0.1)
    assert math.degrees(tools.bearing(origin, {'lat': 0.0, 'lon': 1.0})) == pytest.approx(90.0, abs=0.1)


def test_compare_routes_flags_only_points_off_the_reference():
    reference = [{'lat': 0.0, 'lon': 0.0}, {'lat': 1.0, 'lon': 0.0}]
    actual = [{'lat': 0.0, 'lon': 0.0}, {'lat': 0.5, 'lon': 0.5}, {'lat': 1.0, 'lon': 0.0}]
    result = tools.compare_routes(actual, reference)
    assert result['distances_nm'][0] == pytest.approx(0.0, abs=1e-6)
    assert result['distances_nm'][2] == pytest.approx(0.0, abs=1e-6)
    assert result['distances_nm'][1] == pytest.approx(30.0, abs=0.5)
    assert result['method'] == 'nearest_great_circle_segment'


def test_compare_routes_rejects_sparse_or_empty_input():
    with pytest.raises(ValueError, match='实际轨迹需1到2000点'):
        tools.compare_routes([], [{'lat': 0.0, 'lon': 0.0}, {'lat': 1.0, 'lon': 0.0}])
    with pytest.raises(ValueError, match='参考航路单段超过1000海里'):
        tools.compare_routes([{'lat': 0.0, 'lon': 0.0}],
                             [{'lat': 0.0, 'lon': 0.0}, {'lat': 30.0, 'lon': 0.0}])


def test_detect_deviation_uses_the_threshold_and_reports_ratio():
    reference = [{'lat': 0.0, 'lon': 0.0}, {'lat': 1.0, 'lon': 0.0}]
    actual = [{'lat': 0.0, 'lon': 0.0}, {'lat': 0.5, 'lon': 0.5}]
    result = tools.detect_deviation(actual, reference, threshold_nm=1)
    assert result['deviation_indices'] == [1]
    assert result['deviation_ratio'] == pytest.approx(0.5)
    with pytest.raises(ValueError, match='偏航阈值必须为正数'):
        tools.detect_deviation(actual, reference, threshold_nm=0)


def test_calculate_cpa_tcpa_head_on_encounter():
    own = {'lat': 0.0, 'lon': 0.0, 'sog': 10, 'cog': 0}
    target = {'lat': 0.1, 'lon': 0.0, 'sog': 10, 'cog': 180}
    result = tools.calculate_cpa_tcpa(own, target)
    assert result['dcpa_nm'] == pytest.approx(0.0, abs=1e-6)
    assert result['tcpa_minutes'] == pytest.approx(18.0, abs=0.5)
    assert result['closest_within_horizon_nm'] == pytest.approx(0.0, abs=1e-6)


def test_calculate_cpa_tcpa_parallel_targets_never_close():
    own = {'lat': 0.0, 'lon': 0.0, 'sog': 10, 'cog': 0}
    target = {'lat': 0.0, 'lon': 0.05, 'sog': 10, 'cog': 0}
    result = tools.calculate_cpa_tcpa(own, target)
    assert result['dcpa_nm'] == pytest.approx(3.0, abs=0.1)


def test_calculate_cpa_tcpa_rejects_invalid_ship_state():
    with pytest.raises(ValueError, match='速度或航向无效'):
        tools.calculate_cpa_tcpa({'lat': 0, 'lon': 0, 'sog': -1, 'cog': 0},
                                 {'lat': 0.1, 'lon': 0, 'sog': 10, 'cog': 180})
    with pytest.raises(ValueError, match='工具适用于100海里内'):
        tools.calculate_cpa_tcpa({'lat': 0, 'lon': 0, 'sog': 10, 'cog': 0},
                                 {'lat': 5.0, 'lon': 0, 'sog': 10, 'cog': 180})


def test_timestamp_requires_a_timezone():
    assert tools.timestamp('2026-10-07T00:00:00Z').tzinfo is not None
    with pytest.raises(ValueError, match='时间必须包含时区'):
        tools.timestamp('2026-10-07T00:00:00')


def test_read_dataset_reports_missing_configuration(data_root, monkeypatch):
    monkeypatch.setattr(tools, 'DATA_ROOT', data_root)
    with pytest.raises(ValueError, match='尚未配置数据文件'):
        tools.read_dataset('ports.csv')


def test_query_port_matches_configured_csv(data_root, monkeypatch):
    (data_root / 'ports.csv').write_text(
        'name,lat,lon\nShanghai,31.23,121.47\nNingbo,29.87,121.55\n', encoding='utf-8')
    monkeypatch.setattr(tools, 'DATA_ROOT', data_root)
    result = tools.query_port('shang')
    assert [row['name'] for row in result['matches']] == ['Shanghai']
    assert result['source'] == 'data/structured/ports.csv'
    with pytest.raises(ValueError, match='港口名不能为空'):
        tools.query_port('   ')


def test_query_ship_track_filters_by_mmsi_and_time(data_root, monkeypatch):
    (data_root / 'ais.csv').write_text(
        'mmsi,timestamp,lat,lon,sog,cog\n'
        '413000001,2026-10-07T00:00:00Z,31.0,121.0,12.0,45.0\n'
        '413000001,2026-10-07T01:00:00Z,31.1,121.1,12.5,46.0\n'
        '413000002,2026-10-07T00:30:00Z,30.0,122.0,8.0,90.0\n', encoding='utf-8')
    monkeypatch.setattr(tools, 'DATA_ROOT', data_root)
    result = tools.query_ship_track('413000001', '2026-10-07T00:00:00Z', '2026-10-07T02:00:00Z')
    assert result['total'] == 2
    assert [p['timestamp'] for p in result['points']] == [
        '2026-10-07T00:00:00Z', '2026-10-07T01:00:00Z']
    with pytest.raises(ValueError, match='时间区间或limit不合法'):
        tools.query_ship_track('413000001', '2026-10-07T02:00:00Z', '2026-10-07T00:00:00Z')


def test_query_weather_picks_the_closest_observation(data_root, monkeypatch):
    (data_root / 'weather.csv').write_text(
        'timestamp,lat,lon,wind_speed_m_s\n'
        '2026-10-07T00:00:00Z,31.0,121.0,8.0\n'
        '2026-10-07T00:10:00Z,31.9,121.9,3.0\n', encoding='utf-8')
    monkeypatch.setattr(tools, 'DATA_ROOT', data_root)
    result = tools.query_weather(31.05, 121.05, '2026-10-07T00:05:00Z')
    assert result['match']['observation']['wind_speed_m_s'] == '8.0'
    assert result['match']['distance_nm'] < 10
    with pytest.raises(ValueError, match='匹配范围不合法'):
        tools.query_weather(31.05, 121.05, '2026-10-07T00:05:00Z', max_distance_nm=0)
