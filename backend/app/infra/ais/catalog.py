"""AIS dataset metadata and projections shared by track and summary queries."""

from dataclasses import dataclass

_BASE_TRACK_COLS = (
    "mmsi, updatetime, "
    "round(lon::numeric, 5) AS lon, round(lat::numeric, 5) AS lat, "
    "round(speed::numeric, 2) AS speed, round(course::numeric, 1) AS course"
)
_BASE_SUMMARY_COLS = (
    "max(type) AS vessel_type, max(length) AS length, max(width) AS width, max(dwt) AS dwt, "
    "count(*) AS total_points, min(updatetime) AS first_seen, max(updatetime) AS last_seen, "
    "round(avg(speed)::numeric, 2) AS avg_speed"
)


@dataclass(frozen=True)
class TableMeta:
    qualified: str
    dataset: str | None
    time_col: str
    description: str
    columns: tuple[str, ...]
    track_extra_cols: str = ""
    summary_extra_col: str = ""

    @property
    def track_select(self) -> str:
        return (
            f"{_BASE_TRACK_COLS}, {self.track_extra_cols}"
            if self.track_extra_cols
            else _BASE_TRACK_COLS
        )

    @property
    def summary_select(self) -> str:
        return (
            f"{_BASE_SUMMARY_COLS}, {self.summary_extra_col}"
            if self.summary_extra_col
            else _BASE_SUMMARY_COLS
        )


TABLES: tuple[TableMeta, ...] = (
    TableMeta(
        qualified="ais_data.ships_global_port",
        dataset="ship_ais",
        time_col="updatetime",
        description="常规期 AIS 船舶点位、主尺度及港口归属",
        columns=(
            "mmsi",
            "updatetime",
            "lon",
            "lat",
            "speed",
            "course",
            "heading",
            "draught",
            "rot",
            "dwt",
            "type",
            "width",
            "length",
            "current_port",
            "target_port",
            "is_in_port",
        ),
        track_extra_cols="heading, draught, type, length, width, dwt, current_port, target_port, is_in_port",
        summary_extra_col="round(max(speed)::numeric, 2) AS max_speed",
    ),
    TableMeta(
        qualified="ais_data.typhoon_wind_radii",
        dataset=None,
        time_col="obs_time",
        description="台风中心经纬度及 34/50/64 节四象限风圈半径",
        columns=(
            "id",
            "obs_time",
            "lat",
            "lon",
            "r34_ne",
            "r34_se",
            "r34_sw",
            "r34_nw",
            "r50_ne",
            "r50_se",
            "r50_sw",
            "r50_nw",
            "r64_ne",
            "r64_se",
            "r64_sw",
            "r64_nw",
        ),
    ),
    TableMeta(
        qualified="typhoon.ais_full_trajectory_500nm",
        dataset="typhoon",
        time_col="updatetime",
        description="进入台风 500 海里范围的船舶完整轨迹、港口归属及距台风距离",
        columns=(
            "mmsi",
            "updatetime",
            "lon",
            "lat",
            "speed",
            "course",
            "heading",
            "draught",
            "rot",
            "dwt",
            "type",
            "width",
            "length",
            "current_port",
            "target_port",
            "is_in_port",
            "distance_to_typhoon_nm",
        ),
        track_extra_cols="type, current_port, target_port, is_in_port, distance_to_typhoon_nm",
        summary_extra_col="round(min(distance_to_typhoon_nm)::numeric, 2) AS min_typhoon_dist_nm",
    ),
)

_BY_DATASET: dict[str, TableMeta] = {t.dataset: t for t in TABLES if t.dataset}
DATASET_TABLES: dict[str, str] = {k: v.qualified for k, v in _BY_DATASET.items()}
TYPHOON_WIND: TableMeta = next(
    t for t in TABLES if t.qualified == "ais_data.typhoon_wind_radii"
)
TYPHOON_AIS: TableMeta = _BY_DATASET["typhoon"]


def get_dataset(dataset: str) -> TableMeta:
    meta = _BY_DATASET.get(dataset)
    if meta is None:
        raise ValueError("dataset 必须是 ship_ais 或 typhoon")
    return meta
