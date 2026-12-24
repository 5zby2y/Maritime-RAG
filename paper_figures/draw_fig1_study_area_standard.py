"""
Generate Figure 1 (Standard Map Compliant Version): Study area and spatial extent
(研究区域及空间范围 — 符合《中国舰船研究》等中文核心期刊审图规范版)

Does NOT overwrite the original draw_fig1_study_area.py or its outputs.
Outputs:
  - Fig1_Study_Area_Standard.png (600 dpi)
  - Fig1_Study_Area_Standard.svg (editable vector, text preserved as <text>)

Map Data Sources & Compliance:
  1. China territory, coastlines, Taiwan Island, Diaoyu Islands (钓鱼岛及其附属岛屿),
     and South China Sea islands:
       Tianditu / National Platform for Common Geospatial Information Services
       (自然资源部国家地理信息公共服务平台，审图号 GS(2024)0650号, CGCS2000 EPSG:4490),
       unmodified boundary (standard_map_data/China_mask_GS2024_0650.gpkg).
  2. South China Sea Ten-Dash Line (南海十段线 / 海洋国界线):
       Standard China maritime boundary vector (standard_map_data/china_datav_100000_full.geojson,
       adcode=100000_JD), unmodified.
  3. Neighboring foreign coastlines outside China (Philippines, Ryukyu/Japan, SE Asia):
       GSHHS physical coastlines filtered strictly outside China's standard polygon
       so China's coastlines and islands are rendered 100% from GS(2024)0650.
  4. Inset map ("区位图"):
       Displays China's COMPLETE territory (70°E–146°E, 1°N–56°N) including all 10
       segments of the South China Sea ten-dash line, Taiwan, and Diaoyu Islands.
"""

import os
import json
import warnings
import numpy as np
import geopandas as gpd
from shapely import make_valid
from shapely.geometry import box, shape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, Polygon
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore", message="Glyph .* missing from font")
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths (separate output names; original Fig1 files are never touched)
# ---------------------------------------------------------------------------
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
STD_DATA_DIR = os.path.join(OUT_DIR, "standard_map_data")

CHINA_STD_GPKG = os.path.join(STD_DATA_DIR, "China_mask_GS2024_0650.gpkg")
CHINA_TEN_DASH_JSON = os.path.join(STD_DATA_DIR, "china_datav_100000_full.geojson")

CARTOPY_DATA = r"C:\Users\Administrator\.local\share\cartopy\shapefiles"
GSHHS_MAIN_SHP = os.path.join(CARTOPY_DATA, "gshhs", "i", "GSHHS_i_L1.shp")
GSHHS_INSET_SHP = os.path.join(CARTOPY_DATA, "gshhs", "l", "GSHHS_l_L1.shp")

# Approval number note (keep False so the note is placed in Word caption per journal style)
APPROVAL_NO = "GS(2024)0650号"
SHOW_BOTTOM_NOTE = False

# ---------------------------------------------------------------------------
# Geographic Parameters (strictly matching paper Section 1.1)
# ---------------------------------------------------------------------------
MAIN_LON_MIN, MAIN_LON_MAX = 112.79, 135.59
MAIN_LAT_MIN, MAIN_LAT_MAX = 10.78, 29.49

# Actual study area boundary (EXACT, NOT rounded to integers)
STUDY_LON_MIN, STUDY_LON_MAX = 114.16, 133.68
STUDY_LAT_MIN, STUDY_LAT_MAX = 12.17, 28.10

# Inset map extent: COMPLETE China territory + East & Southeast Asia + full ten-dash line
# Top extended to 61°N so "区位图" title sits cleanly above China's northernmost border (53.6°N)
INSET_LON_MIN, INSET_LON_MAX = 69.0, 146.0
INSET_LAT_MIN, INSET_LAT_MAX = 1.0, 61.0

# Recommended academic color palette
COLOR_OCEAN = "#F4FAFD"
COLOR_LAND = "#ECECEA"
COLOR_COAST = "#666666"
COLOR_STUDY_BORDER = "#B94F35"
COLOR_GRID = "#DCE3E8"
COLOR_TEXT = "#333333"
COLOR_BG = "#FFFFFF"
COLOR_FRAME = "#444444"
COLOR_TEN_DASH = "#4D4D4D"   # Standard cartographic dark gray for national maritime boundary
COLOR_CHINA_BORDER = "#595959"

# ---------------------------------------------------------------------------
# Typography: Chinese Journal Standard (宋体 + Times New Roman)
# ---------------------------------------------------------------------------
plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "none"  # Preserve editable <text> in SVG
plt.rcParams["figure.facecolor"] = COLOR_BG
plt.rcParams["savefig.facecolor"] = COLOR_BG


def extract_polygons(gdf):
    """Keep only valid Polygon/MultiPolygon parts to prevent degenerate clip points."""
    polys = []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        geom = make_valid(geom)
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            polys.append(geom)
        elif geom.geom_type == "GeometryCollection":
            for part in geom.geoms:
                if part.geom_type in ("Polygon", "MultiPolygon") and not part.is_empty:
                    polys.append(part)
    return gpd.GeoDataFrame(geometry=polys, crs=gdf.crs)


def load_china_standard_and_ten_dash():
    """Load unmodified GS(2024)0650 China standard polygon + official 10-dash line."""
    china_gdf = gpd.read_file(CHINA_STD_GPKG)
    china_gdf["geometry"] = china_gdf.geometry.apply(make_valid)

    with open(CHINA_TEN_DASH_JSON, "r", encoding="utf-8") as f:
        dv = json.load(f)
    jd_geoms = [
        make_valid(shape(feat["geometry"]))
        for feat in dv["features"]
        if feat.get("properties", {}).get("adcode") == "100000_JD"
    ]
    ten_dash_gdf = gpd.GeoDataFrame(geometry=jd_geoms, crs="EPSG:4490")
    return china_gdf, ten_dash_gdf


def load_foreign_land(shp_path, china_union, lon_min, lon_max, lat_min, lat_max, pad=1.0):
    """
    Load neighboring foreign land polygons strictly outside China's standard map
    so China's mainland, Taiwan, Diaoyu Islands, and SCS islands come 100% from GS(2024)0650.
    """
    gdf = gpd.read_file(shp_path)
    clip_box = box(lon_min - pad, lat_min - pad, lon_max + pad, lat_max + pad)
    clipped = extract_polygons(gdf.clip(clip_box))

    # Subtract China's buffered standard territory so there is zero double-coastline
    # around Mainland China, Taiwan, Penghu, Dongsha, Huangyan, and Diaoyu Islands
    china_buf = china_union.buffer(0.06)
    foreign_polys = []
    for geom in clipped.geometry:
        diff = make_valid(geom).difference(china_buf)
        if diff.is_empty:
            continue
        if diff.geom_type in ("Polygon", "MultiPolygon"):
            foreign_polys.append(diff)
        elif diff.geom_type == "GeometryCollection":
            for part in diff.geoms:
                if part.geom_type in ("Polygon", "MultiPolygon") and not part.is_empty:
                    foreign_polys.append(part)
    return gpd.GeoDataFrame(geometry=foreign_polys, crs=clipped.crs)


def draw_north_arrow(ax, lon_center, lat_base, height_deg=1.95, half_width_deg=0.45):
    """Draw a clean academic cartographic north arrow (N + upward arrow)."""
    tip_y = lat_base + height_deg
    notch_y = lat_base + height_deg * 0.26

    left_poly = Polygon(
        [
            (lon_center, tip_y),
            (lon_center - half_width_deg, lat_base),
            (lon_center, notch_y),
        ],
        closed=True,
        facecolor=COLOR_TEXT,
        edgecolor=COLOR_TEXT,
        linewidth=0.65,
        zorder=9,
    )
    right_poly = Polygon(
        [
            (lon_center, tip_y),
            (lon_center + half_width_deg, lat_base),
            (lon_center, notch_y),
        ],
        closed=True,
        facecolor=COLOR_BG,
        edgecolor=COLOR_TEXT,
        linewidth=0.65,
        zorder=9,
    )
    ax.add_patch(left_poly)
    ax.add_patch(right_poly)

    ax.text(
        lon_center,
        tip_y + 0.26,
        "N",
        fontsize=9.0,
        fontweight="bold",
        fontfamily="Times New Roman",
        color=COLOR_TEXT,
        ha="center",
        va="bottom",
        zorder=10,
    )


def main():
    china_gdf, ten_dash_gdf = load_china_standard_and_ten_dash()
    china_union = china_gdf.geometry.union_all()

    # Clip China standard map & ten-dash line to main map extent
    main_box = box(MAIN_LON_MIN - 0.5, MAIN_LAT_MIN - 0.5, MAIN_LON_MAX + 0.5, MAIN_LAT_MAX + 0.5)
    china_main = extract_polygons(china_gdf.clip(main_box))
    ten_dash_main = extract_polygons(ten_dash_gdf.clip(main_box))

    # Neighboring foreign landmasses (Philippines, Ryukyu/Japan, etc.)
    foreign_main = load_foreign_land(
        GSHHS_MAIN_SHP, china_union, MAIN_LON_MIN, MAIN_LON_MAX, MAIN_LAT_MIN, MAIN_LAT_MAX, pad=0.5
    )

    # Inset map layers (complete China territory + neighboring Asia)
    inset_box = box(INSET_LON_MIN - 1.0, INSET_LAT_MIN - 1.0, INSET_LON_MAX + 1.0, INSET_LAT_MAX + 1.0)
    china_inset = extract_polygons(china_gdf.clip(inset_box))
    foreign_inset = load_foreign_land(
        GSHHS_INSET_SHP, china_union, INSET_LON_MIN, INSET_LON_MAX, INSET_LAT_MIN, INSET_LAT_MAX, pad=1.0
    )

    # Physical figure size: 14.2 cm x 11.8 cm (Chinese core journal standard wide figure)
    fig_w_in = 14.2 / 2.54
    fig_h_in = 11.8 / 2.54
    fig, ax = plt.subplots(figsize=(fig_w_in, fig_h_in), dpi=600)
    fig.patch.set_facecolor(COLOR_BG)
    ax.set_facecolor(COLOR_OCEAN)

    # Exact display extent & mid-latitude cosine aspect correction
    ax.set_xlim(MAIN_LON_MIN, MAIN_LON_MAX)
    ax.set_ylim(MAIN_LAT_MIN, MAIN_LAT_MAX)
    mid_lat = 0.5 * (MAIN_LAT_MIN + MAIN_LAT_MAX)
    ax.set_aspect(1.0 / np.cos(np.radians(mid_lat)))

    # Graticule ticks: Lon 114°E–134°E (step 2°), Lat 12°N–28°N (step 2°)
    lon_ticks = np.arange(114, 135, 2)
    lat_ticks = np.arange(12, 29, 2)
    ax.set_xticks(lon_ticks)
    ax.set_yticks(lat_ticks)
    ax.set_xticklabels([f"{int(x)}°E" for x in lon_ticks], fontsize=8.0, color=COLOR_TEXT)
    ax.set_yticklabels([f"{int(y)}°N" for y in lat_ticks], fontsize=8.0, color=COLOR_TEXT)

    # Light graticule gridlines
    ax.grid(True, which="major", color=COLOR_GRID, linestyle="-", linewidth=0.55, zorder=1)

    # Plot neighboring foreign landmasses (same neutral physical land tone)
    if len(foreign_main) > 0:
        foreign_main.plot(
            ax=ax,
            facecolor=COLOR_LAND,
            edgecolor=COLOR_COAST,
            linewidth=0.50,
            zorder=3,
        )

    # Plot official GS(2024)0650 China standard territory (Mainland, Taiwan, Diaoyu, SCS islands)
    china_main.plot(
        ax=ax,
        facecolor=COLOR_LAND,
        edgecolor=COLOR_COAST,
        linewidth=0.58,
        zorder=4,
    )

    # Subtle graticule across land as well for coordinate reading
    for x in lon_ticks:
        ax.axvline(x, color=COLOR_GRID, linewidth=0.42, alpha=0.55, zorder=4.5)
    for y in lat_ticks:
        ax.axhline(y, color=COLOR_GRID, linewidth=0.42, alpha=0.55, zorder=4.5)

    # Plot official South China Sea Ten-Dash Line (十段线, unmodified standard geometry)
    ten_dash_main.plot(
        ax=ax,
        facecolor=COLOR_TEN_DASH,
        edgecolor=COLOR_TEN_DASH,
        linewidth=0.70,
        zorder=5.5,
    )

    # Plot exact study area boundary rectangle (114.16°E–133.68°E, 12.17°N–28.10°N)
    study_rect = Rectangle(
        (STUDY_LON_MIN, STUDY_LAT_MIN),
        STUDY_LON_MAX - STUDY_LON_MIN,
        STUDY_LAT_MAX - STUDY_LAT_MIN,
        facecolor="none",
        edgecolor=COLOR_STUDY_BORDER,
        linewidth=1.55,
        zorder=6.5,
    )
    ax.add_patch(study_rect)

    # Axis titles
    ax.set_xlabel("经度", fontsize=9.5, color=COLOR_TEXT, labelpad=6)
    ax.set_ylabel("纬度", fontsize=9.5, color=COLOR_TEXT, labelpad=6)

    for spine in ax.spines.values():
        spine.set_edgecolor(COLOR_FRAME)
        spine.set_linewidth(0.8)
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=3.2,
        width=0.7,
        colors=COLOR_TEXT,
        pad=3.0,
        top=False,
        right=False,
    )

    # -----------------------------------------------------------------------
    # Place Name Annotations
    # Includes 台湾岛, 钓鱼岛 (critical for Chinese core journal review), 南海, 菲律宾群岛
    # Carefully positioned to avoid overlapping coastlines, gridlines, or ten-dash line!
    # -----------------------------------------------------------------------
    # 台湾岛 (placed cleanly in Taiwan Strait / west-southwest or clear east-south of 10th dash)
    # Note: 10th dash sits at 122.50–122.80°E, 23.45–24.59°N, so placing 台湾岛 at (122.15, 22.85)
    # sits cleanly in open ocean right next to Taiwan, completely clear of the 10th dash!
    ax.text(
        122.18,
        22.82,
        "台湾岛",
        fontsize=8.5,
        color=COLOR_TEXT,
        ha="left",
        va="center",
        zorder=8,
    )

    # 钓鱼岛 (explicitly annotated beside Diaoyu Island at 123.47°E, 25.74°N for map compliance)
    ax.annotate(
        "钓鱼岛",
        xy=(123.51, 25.76),
        xytext=(124.25, 26.55),
        fontsize=8.0,
        color=COLOR_TEXT,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.55, shrinkA=1.5, shrinkB=2.5),
        zorder=8,
    )

    # 南海
    ax.text(
        116.85,
        17.00,
        "南海",
        fontsize=9.5,
        color=COLOR_TEXT,
        ha="center",
        va="center",
        zorder=8,
    )

    # 菲律宾群岛
    ax.text(
        124.25,
        15.00,
        "菲律宾群岛",
        fontsize=8.5,
        color=COLOR_TEXT,
        ha="left",
        va="center",
        zorder=8,
    )

    # -----------------------------------------------------------------------
    # Top-left Legend: "研究区边界" & "南海十段线"
    # Placed inside upper-left corner over inland SE China, clear of red border
    # -----------------------------------------------------------------------
    legend_handles = [
        mpatches.Patch(
            facecolor="none",
            edgecolor=COLOR_STUDY_BORDER,
            linewidth=1.55,
            label="研究区边界",
        ),
        Line2D(
            [0],
            [0],
            color=COLOR_TEN_DASH,
            linewidth=2.0,
            linestyle=(0, (2.6, 1.8)),
            label="南海十段线",
        ),
    ]
    leg = ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.075, 0.908),
        frameon=True,
        facecolor=COLOR_BG,
        edgecolor="#999999",
        framealpha=0.96,
        fancybox=False,
        fontsize=8.0,
        handlelength=1.7,
        handleheight=0.75,
        borderpad=0.45,
        handletextpad=0.55,
        labelspacing=0.38,
    )
    leg.get_frame().set_linewidth(0.6)
    for text in leg.get_texts():
        text.set_color(COLOR_TEXT)
    leg.set_zorder(10)

    # -----------------------------------------------------------------------
    # Lower-right North Arrow (inside study box over open Pacific ocean)
    # -----------------------------------------------------------------------
    draw_north_arrow(ax, lon_center=131.85, lat_base=13.55, height_deg=1.95, half_width_deg=0.45)

    # -----------------------------------------------------------------------
    # Upper-right Inset Map: "区位图"
    # Shows COMPLETE China territory (70°E–146°E, 1°N–56°N) + ALL 10 dashes
    # of the South China Sea ten-dash line + East & Southeast Asia contours!
    # -----------------------------------------------------------------------
    inset_ax = ax.inset_axes([0.580, 0.655, 0.322, 0.255], zorder=10)
    inset_ax.set_anchor("NE")
    inset_ax.set_facecolor(COLOR_OCEAN)
    inset_ax.set_xlim(INSET_LON_MIN, INSET_LON_MAX)
    inset_ax.set_ylim(INSET_LAT_MIN, INSET_LAT_MAX)
    inset_mid_lat = 0.5 * (INSET_LAT_MIN + INSET_LAT_MAX)
    inset_ax.set_aspect(1.0 / np.cos(np.radians(inset_mid_lat)))

    # Neighboring Asian landmasses
    if len(foreign_inset) > 0:
        foreign_inset.plot(
            ax=inset_ax,
            facecolor="#F1F1EF",
            edgecolor="#999999",
            linewidth=0.28,
            zorder=2,
        )

    # Complete China territory from GS(2024)0650 (unmodified)
    china_inset.plot(
        ax=inset_ax,
        facecolor=COLOR_LAND,
        edgecolor=COLOR_CHINA_BORDER,
        linewidth=0.42,
        zorder=3,
    )

    # Complete ALL 10 dashes of South China Sea ten-dash line on inset map
    ten_dash_gdf.plot(
        ax=inset_ax,
        facecolor=COLOR_TEN_DASH,
        edgecolor=COLOR_TEN_DASH,
        linewidth=0.45,
        zorder=4,
    )

    # Exact study area extent rectangle on inset map
    inset_ax.add_patch(
        Rectangle(
            (STUDY_LON_MIN, STUDY_LAT_MIN),
            STUDY_LON_MAX - STUDY_LON_MIN,
            STUDY_LAT_MAX - STUDY_LAT_MIN,
            facecolor=COLOR_STUDY_BORDER,
            alpha=0.14,
            edgecolor="none",
            zorder=5,
        )
    )
    inset_ax.add_patch(
        Rectangle(
            (STUDY_LON_MIN, STUDY_LAT_MIN),
            STUDY_LON_MAX - STUDY_LON_MIN,
            STUDY_LAT_MAX - STUDY_LAT_MIN,
            facecolor="none",
            edgecolor=COLOR_STUDY_BORDER,
            linewidth=1.05,
            zorder=6,
        )
    )

    inset_ax.set_xticks([])
    inset_ax.set_yticks([])
    for spine in inset_ax.spines.values():
        spine.set_edgecolor("#666666")
        spine.set_linewidth(0.7)

    inset_ax.text(
        0.5,
        0.96,
        "区位图",
        transform=inset_ax.transAxes,
        fontsize=8.0,
        color=COLOR_TEXT,
        ha="center",
        va="top",
        bbox=dict(
            boxstyle="square,pad=0.18",
            facecolor=COLOR_BG,
            edgecolor="none",
            alpha=0.90,
        ),
        zorder=8,
    )

    # -----------------------------------------------------------------------
    # Optional Standard-Map Approval Note (审图号图注, centered cleanly below x-axis)
    # -----------------------------------------------------------------------
    if SHOW_BOTTOM_NOTE:
        ax.text(
            0.5,
            -0.145,
            f"注：底图基于自然资源部标准地图服务（审图号：{APPROVAL_NO}）制作，底图边界无修改。",
            transform=ax.transAxes,
            fontsize=7.5,
            color="#444444",
            ha="center",
            va="top",
            zorder=10,
        )

    plt.tight_layout(pad=0.45)

    png_path = os.path.join(OUT_DIR, "Fig1_Study_Area_Standard.png")
    svg_path = os.path.join(OUT_DIR, "Fig1_Study_Area_Standard.svg")

    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.07)
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)

    print(f"Saved: {png_path} ({os.path.getsize(png_path) / 1024:.1f} KB)")
    print(f"Saved: {svg_path} ({os.path.getsize(svg_path) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
