"""
Generate Figure 1: Study area and spatial extent (研究区域及空间范围)
Outputs:
  - Fig1_Study_Area.png (600 dpi)
  - Fig1_Study_Area.svg (editable vector, text preserved as <text>)

Data source:
  GSHHS (Global Self-consistent, Hierarchical, High-resolution Geography Database,
  NOAA/NGDC, Wessel & Smith) physical land/coastline polygons (no political borders).
"""

import os
import warnings
import numpy as np
import geopandas as gpd
from shapely.geometry import box

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, Polygon

# Suppress benign font-fallback warnings when mixing Times New Roman and SimSun
warnings.filterwarnings("ignore", message="Glyph .* missing from font")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CARTOPY_DATA = r"C:\Users\Administrator\.local\share\cartopy\shapefiles"
GSHHS_MAIN_SHP = os.path.join(CARTOPY_DATA, "gshhs", "i", "GSHHS_i_L1.shp")
GSHHS_INSET_SHP = os.path.join(CARTOPY_DATA, "gshhs", "l", "GSHHS_l_L1.shp")

# ---------------------------------------------------------------------------
# Parameters (strictly matching paper Section 1.1 & specification)
# ---------------------------------------------------------------------------
# Main map display extent
MAIN_LON_MIN, MAIN_LON_MAX = 112.79, 135.59
MAIN_LAT_MIN, MAIN_LAT_MAX = 10.78, 29.49

# Actual study area boundary (EXACT, not rounded to integers)
STUDY_LON_MIN, STUDY_LON_MAX = 114.16, 133.68
STUDY_LAT_MIN, STUDY_LAT_MAX = 12.17, 28.10

# Inset map extent (East Asia & Southeast Asia)
INSET_LON_MIN, INSET_LON_MAX = 92.0, 148.0
INSET_LAT_MIN, INSET_LAT_MAX = 2.0, 52.0

# Recommended color palette
COLOR_OCEAN = "#F4FAFD"
COLOR_LAND = "#ECECEA"
COLOR_COAST = "#666666"
COLOR_STUDY_BORDER = "#B94F35"
COLOR_GRID = "#DCE3E8"
COLOR_TEXT = "#333333"
COLOR_BG = "#FFFFFF"
COLOR_FRAME = "#444444"

# ---------------------------------------------------------------------------
# Typography: Chinese Journal Standard (宋体 + Times New Roman)
# Double-column figure width = 14.0 cm; font sizes strictly 7.5 pt - 9.5 pt
# ---------------------------------------------------------------------------
plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "none"  # Preserve editable <text> in SVG
plt.rcParams["figure.facecolor"] = COLOR_BG
plt.rcParams["savefig.facecolor"] = COLOR_BG


def load_clipped_land(shp_path, lon_min, lon_max, lat_min, lat_max, pad=1.0):
    """Load real physical coastline polygons clipped cleanly to the map extent."""
    gdf = gpd.read_file(shp_path)
    clip_box = box(lon_min - pad, lat_min - pad, lon_max + pad, lat_max + pad)
    clipped = gdf.clip(clip_box)
    # Keep only polygonal geometries (drop degenerate boundary Point/LineString artifacts)
    polys = []
    for geom in clipped.geometry:
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            polys.append(geom)
        elif geom.geom_type == "GeometryCollection":
            for part in geom.geoms:
                if part.geom_type in ("Polygon", "MultiPolygon") and not part.is_empty:
                    polys.append(part)
    return gpd.GeoDataFrame(geometry=polys, crs=gdf.crs)


def draw_north_arrow(ax, lon_center, lat_base, height_deg=2.05, half_width_deg=0.48):
    """Draw a clean academic cartographic north arrow (N + upward arrow)."""
    tip_y = lat_base + height_deg
    notch_y = lat_base + height_deg * 0.26

    # Left half (filled dark gray)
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
    # Right half (white fill with dark gray outline)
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

    # Letter N above the arrow tip (Times New Roman bold)
    ax.text(
        lon_center,
        tip_y + 0.28,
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
    land_main = load_clipped_land(
        GSHHS_MAIN_SHP, MAIN_LON_MIN, MAIN_LON_MAX, MAIN_LAT_MIN, MAIN_LAT_MAX, pad=0.5
    )
    land_inset = load_clipped_land(
        GSHHS_INSET_SHP, INSET_LON_MIN, INSET_LON_MAX, INSET_LAT_MIN, INSET_LAT_MAX, pad=1.0
    )

    # Figure physical size: 14.0 cm x 11.4 cm (Chinese journal standard wide figure)
    fig_w_in = 14.0 / 2.54
    fig_h_in = 11.4 / 2.54
    fig, ax = plt.subplots(figsize=(fig_w_in, fig_h_in), dpi=600)
    fig.patch.set_facecolor(COLOR_BG)

    # Set ocean background
    ax.set_facecolor(COLOR_OCEAN)

    # Set exact display bounds and true aspect ratio at mid-latitude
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
    ax.grid(
        True,
        which="major",
        color=COLOR_GRID,
        linestyle="-",
        linewidth=0.55,
        zorder=1,
    )

    # Plot real land polygons and coastlines
    land_main.plot(
        ax=ax,
        facecolor=COLOR_LAND,
        edgecolor=COLOR_COAST,
        linewidth=0.52,
        zorder=3,
    )

    # Draw subtle gridlines faintly over land too? No, keeping gridlines at zorder=1
    # (visible cleanly across ocean, unbroken by coastlines) or zorder=4 with subtle alpha.
    # Actually, faint dashed/solid gridlines across the whole frame at zorder=4 with alpha=0.55
    # makes reading coordinates over mainland China easy without cluttering coastlines.
    for x in lon_ticks:
        ax.axvline(x, color=COLOR_GRID, linewidth=0.45, alpha=0.65, zorder=4)
    for y in lat_ticks:
        ax.axhline(y, color=COLOR_GRID, linewidth=0.45, alpha=0.65, zorder=4)

    # Study area boundary rectangle (EXACT coordinates from Section 1.1)
    study_rect = Rectangle(
        (STUDY_LON_MIN, STUDY_LAT_MIN),
        STUDY_LON_MAX - STUDY_LON_MIN,
        STUDY_LAT_MAX - STUDY_LAT_MIN,
        facecolor="none",
        edgecolor=COLOR_STUDY_BORDER,
        linewidth=1.55,
        zorder=6,
        label="研究区边界",
    )
    ax.add_patch(study_rect)

    # Axis titles
    ax.set_xlabel("经度", fontsize=9.5, color=COLOR_TEXT, labelpad=6)
    ax.set_ylabel("纬度", fontsize=9.5, color=COLOR_TEXT, labelpad=6)

    # Clean spines & ticks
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
    # Place Name Annotations (ONLY the 3 specified: 台湾岛, 南海, 菲律宾群岛)
    # Positioned cleanly between graticule lines for maximum legibility
    # -----------------------------------------------------------------------
    # 台湾岛 (placed in open ocean just east of Taiwan Island, between 22°N & 24°N)
    ax.text(
        122.25,
        23.15,
        "台湾岛",
        fontsize=8.5,
        color=COLOR_TEXT,
        ha="left",
        va="center",
        zorder=8,
    )

    # 南海 (centered in open South China Sea, between 16°N/18°N and 116°E/118°E)
    ax.text(
        117.00,
        17.00,
        "南海",
        fontsize=9.5,
        color=COLOR_TEXT,
        ha="center",
        va="center",
        zorder=8,
    )

    # 菲律宾群岛 (placed adjacent to Luzon / Philippine archipelago, between 14°N & 16°N)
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
    # Top-left Legend: "研究区边界"
    # Placed neatly inside upper-left corner over SE China inland, clear of red border
    # -----------------------------------------------------------------------
    legend_handle = mpatches.Patch(
        facecolor="none",
        edgecolor=COLOR_STUDY_BORDER,
        linewidth=1.55,
        label="研究区边界",
    )
    leg = ax.legend(
        handles=[legend_handle],
        loc="upper left",
        bbox_to_anchor=(0.076, 0.906),
        frameon=True,
        facecolor=COLOR_BG,
        edgecolor="#999999",
        framealpha=0.96,
        fancybox=False,
        fontsize=8.0,
        handlelength=1.6,
        handleheight=0.72,
        borderpad=0.42,
        handletextpad=0.55,
    )
    leg.get_frame().set_linewidth(0.6)
    for text in leg.get_texts():
        text.set_color(COLOR_TEXT)
    leg.set_zorder(10)

    # -----------------------------------------------------------------------
    # Lower-right North Arrow (inside study box, open Pacific ocean, clear of border)
    # -----------------------------------------------------------------------
    draw_north_arrow(ax, lon_center=131.85, lat_base=13.55, height_deg=1.95, half_width_deg=0.46)

    # -----------------------------------------------------------------------
    # Upper-right Inset Map: "区位图" (East Asia & Southeast Asia)
    # Anchored cleanly inside upper-right corner of the study area so the red
    # study-area boundary remains completely unbroken and visible
    # -----------------------------------------------------------------------
    inset_ax = ax.inset_axes([0.655, 0.635, 0.246, 0.273], zorder=10)
    inset_ax.set_anchor("NE")
    inset_ax.set_facecolor(COLOR_OCEAN)
    inset_ax.set_xlim(INSET_LON_MIN, INSET_LON_MAX)
    inset_ax.set_ylim(INSET_LAT_MIN, INSET_LAT_MAX)
    inset_mid_lat = 0.5 * (INSET_LAT_MIN + INSET_LAT_MAX)
    inset_ax.set_aspect(1.0 / np.cos(np.radians(inset_mid_lat)))

    land_inset.plot(
        ax=inset_ax,
        facecolor=COLOR_LAND,
        edgecolor=COLOR_COAST,
        linewidth=0.35,
        zorder=2,
    )

    # Highlight actual study area rectangle on inset map
    inset_study_rect = Rectangle(
        (STUDY_LON_MIN, STUDY_LAT_MIN),
        STUDY_LON_MAX - STUDY_LON_MIN,
        STUDY_LAT_MAX - STUDY_LAT_MIN,
        facecolor=COLOR_STUDY_BORDER,
        alpha=0.14,
        edgecolor="none",
        zorder=4,
    )
    inset_study_outline = Rectangle(
        (STUDY_LON_MIN, STUDY_LAT_MIN),
        STUDY_LON_MAX - STUDY_LON_MIN,
        STUDY_LAT_MAX - STUDY_LAT_MIN,
        facecolor="none",
        edgecolor=COLOR_STUDY_BORDER,
        linewidth=1.1,
        zorder=5,
    )
    inset_ax.add_patch(inset_study_rect)
    inset_ax.add_patch(inset_study_outline)

    # Remove ticks on inset map
    inset_ax.set_xticks([])
    inset_ax.set_yticks([])
    for spine in inset_ax.spines.values():
        spine.set_edgecolor("#666666")
        spine.set_linewidth(0.7)

    # Inset map title "区位图" cleanly centered near top of inset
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
            boxstyle="square,pad=0.20",
            facecolor=COLOR_BG,
            edgecolor="none",
            alpha=0.90,
        ),
        zorder=8,
    )

    plt.tight_layout(pad=0.4)

    png_path = os.path.join(OUT_DIR, "Fig1_Study_Area.png")
    svg_path = os.path.join(OUT_DIR, "Fig1_Study_Area.svg")

    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    print(f"Saved: {png_path} ({os.path.getsize(png_path) / 1024:.1f} KB)")
    print(f"Saved: {svg_path} ({os.path.getsize(svg_path) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
