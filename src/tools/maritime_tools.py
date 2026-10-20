"""Data-backed maritime tools; coordinates WGS84, speed knots, angles degrees."""

import csv
from datetime import datetime, timezone
import math
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[2] / "data/structured"
EARTH_NM = 3440.065


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("时间必须包含时区，例如2026-10-07T00:00:00Z")
    return dt.astimezone(timezone.utc)


def coordinate(lat, lon):
    if (
        not math.isfinite(lat)
        or not math.isfinite(lon)
        or not -90 <= lat <= 90
        or not -180 <= lon <= 180
    ):
        raise ValueError("经纬度超出范围")


def distance_nm(a_lat, a_lon, b_lat, b_lon):
    coordinate(a_lat, a_lon)
    coordinate(b_lat, b_lon)
    lat1, lat2 = math.radians(a_lat), math.radians(b_lat)
    dlat, dlon = lat2 - lat1, math.radians(b_lon - a_lon)
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_NM * math.asin(math.sqrt(min(1, max(0, value))))


def read_dataset(filename, root=None):
    # Resolved per call so tests and callers can point DATA_ROOT elsewhere.
    path = Path(root or DATA_ROOT) / filename
    if not path.is_file():
        raise ValueError(f"尚未配置数据文件：data/structured/{filename}，请参阅数据格式说明")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def query_ship_track(mmsi: str, start: str, end: str, limit: int = 500) -> dict:
    """查询已配置ais.csv中的AIS轨迹。起止时间须带时区，不是实时AIS服务。"""
    begin, finish = timestamp(start), timestamp(end)
    if begin > finish or type(limit) is not int or not 1 <= limit <= 2000:
        raise ValueError("时间区间或limit不合法")
    points = []
    for row in read_dataset("ais.csv"):
        if row["mmsi"] == str(mmsi) and begin <= timestamp(row["timestamp"]) <= finish:
            point = {k: float(row[k]) for k in ("lat", "lon", "sog", "cog")}
            coordinate(point["lat"], point["lon"])
            if not math.isfinite(point["sog"]) or point["sog"] < 0 or not 0 <= point["cog"] < 360:
                raise ValueError("AIS速度或航向无效")
            points.append({"timestamp": row["timestamp"], **point})
    points.sort(key=lambda p: timestamp(p["timestamp"]))
    return {
        "mmsi": mmsi,
        "points": points[:limit],
        "total": len(points),
        "truncated": len(points) > limit,
        "source": "data/structured/ais.csv",
    }


def query_weather(
    lat: float, lon: float, time: str, max_distance_nm: float = 30, max_time_hours: float = 3
) -> dict:
    """从配置weather.csv匹配附近时间和位置的气象观测，保留距离和时间差；无匹配不推测。"""
    coordinate(lat, lon)
    moment = timestamp(time)
    if not 0 < max_distance_nm <= 300 or not 0 < max_time_hours <= 72:
        raise ValueError("匹配范围不合法")
    matches = []
    for row in read_dataset("weather.csv"):
        distance = distance_nm(lat, lon, float(row["lat"]), float(row["lon"]))
        hours = abs((timestamp(row["timestamp"]) - moment).total_seconds()) / 3600
        if distance <= max_distance_nm and hours <= max_time_hours:
            matches.append(
                {
                    "observation": row,
                    "distance_nm": distance,
                    "time_difference_hours": hours,
                    "match_cost": distance / max_distance_nm + hours / max_time_hours,
                }
            )
    best = min(matches, key=lambda r: r["match_cost"]) if matches else None
    return {
        "match": best,
        "source": "data/structured/weather.csv",
        "note": "离散观测匹配，不进行气象插值或实时预报",
    }


def bearing(a, b):
    lat1, lat2 = math.radians(a["lat"]), math.radians(b["lat"])
    dlon = math.radians(b["lon"] - a["lon"])
    return math.atan2(
        math.sin(dlon) * math.cos(lat2),
        math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon),
    )


def segment_distance(point, a, b):
    length = distance_nm(a["lat"], a["lon"], b["lat"], b["lon"]) / EARTH_NM
    delta = distance_nm(a["lat"], a["lon"], point["lat"], point["lon"]) / EARTH_NM
    if length < 1e-12:
        return delta * EARTH_NM
    angle = bearing(a, point) - bearing(a, b)
    along = math.atan2(math.sin(delta) * math.cos(angle), math.cos(delta))
    if along < 0:
        return delta * EARTH_NM
    if along > length:
        return distance_nm(b["lat"], b["lon"], point["lat"], point["lon"])
    return abs(math.asin(max(-1, min(1, math.sin(delta) * math.sin(angle))))) * EARTH_NM


def compare_routes(actual: list[dict], reference: list[dict]) -> dict:
    """比较实际轨迹到参考航路折线的距离，单位海里；不等同于对齐时间的航迹比较。"""
    if not actual or len(reference) < 2 or len(actual) > 2000 or len(reference) > 2000:
        raise ValueError("实际轨迹需1到2000点，参考航路需2到2000点")
    for point in actual + reference:
        coordinate(point["lat"], point["lon"])
    if any(
        distance_nm(a["lat"], a["lon"], b["lat"], b["lon"]) > 1000
        for a, b in zip(reference, reference[1:])
    ):
        raise ValueError("参考航路单段超过1000海里，请提供更密的航路点")
    distances = [
        min(segment_distance(p, a, b) for a, b in zip(reference, reference[1:])) for p in actual
    ]
    return {
        "distances_nm": distances,
        "max_distance_nm": max(distances),
        "mean_distance_nm": sum(distances) / len(distances),
        "method": "nearest_great_circle_segment",
    }


def detect_deviation(actual: list[dict], reference: list[dict], threshold_nm: float = 1) -> dict:
    """按到参考航路的距离阈值标记偏航点；几何规则工具，不是训练好的行为识别模型。"""
    if not math.isfinite(threshold_nm) or threshold_nm <= 0:
        raise ValueError("偏航阈值必须为正数")
    result = compare_routes(actual, reference)
    indices = [i for i, d in enumerate(result["distances_nm"]) if d > threshold_nm]
    return {
        **result,
        "threshold_nm": threshold_nm,
        "deviation_indices": indices,
        "deviation_ratio": len(indices) / len(actual),
    }


def calculate_cpa_tcpa(own: dict, target: dict, horizon_minutes: float = 60) -> dict:
    """恒速恒向假设下计算DCPA/TCPA。own/target含lat,lon,sog(节),cog(度)，适用近距离。"""
    for ship in (own, target):
        coordinate(ship["lat"], ship["lon"])
        if not math.isfinite(ship["sog"]) or ship["sog"] < 0 or not 0 <= ship["cog"] < 360:
            raise ValueError("速度或航向无效")
    separation = distance_nm(own["lat"], own["lon"], target["lat"], target["lon"])
    if (
        separation > 100
        or abs(own["lat"]) > 80
        or abs(target["lat"]) > 80
        or not 0 < horizon_minutes <= 1440
    ):
        raise ValueError("工具适用于100海里内、纬度80度内；时间窗须为0到1440分钟")
    east = (
        ((target["lon"] - own["lon"] + 180) % 360 - 180)
        * 60
        * math.cos(math.radians((own["lat"] + target["lat"]) / 2))
    )
    north = (target["lat"] - own["lat"]) * 60

    def velocity(s):
        angle = math.radians(s["cog"])
        return s["sog"] * math.sin(angle), s["sog"] * math.cos(angle)

    ov, tv = velocity(own), velocity(target)
    vx, vy = tv[0] - ov[0], tv[1] - ov[1]
    square = vx * vx + vy * vy
    tcpa = -(east * vx + north * vy) / square if square > 1e-12 else None
    bounded = min(horizon_minutes / 60, max(0, tcpa)) if tcpa is not None else 0
    return {
        "dcpa_nm": math.hypot(east + vx * tcpa, north + vy * tcpa)
        if tcpa is not None
        else math.hypot(east, north),
        "tcpa_minutes": tcpa * 60 if tcpa is not None else None,
        "closest_within_horizon_nm": math.hypot(east + vx * bounded, north + vy * bounded),
        "time_within_horizon_minutes": bounded * 60,
        "horizon_minutes": horizon_minutes,
        "assumption": "局部平面近似，双方保持当前航速航向；负TCPA表示会遇已过",
    }


def query_port(name: str) -> dict:
    """查询配置ports.csv中港口资料，返回原始数据和来源，不代替实时航行通告。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("港口名不能为空")
    name = name.strip()
    return {
        "matches": [
            r for r in read_dataset("ports.csv") if name.casefold() in r["name"].casefold()
        ],
        "source": "data/structured/ports.csv",
    }
