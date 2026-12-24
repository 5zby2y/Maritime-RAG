"""
Generate Figure 4 (Fig4_Method_Framework.svg & Fig4_Method_Framework.png)
Exact 1:1 editable vector SVG recreation of the user's target framework diagram.
Every box (<rect>), connector (<line>/<polyline>), arrowhead (<polygon>), and
text (<text>/<tspan>) is an independent, cleanly grouped editable vector object.
"""

import os
import subprocess
from xml.sax.saxutils import escape

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SVG_PATH = os.path.join(OUT_DIR, "Fig4_Method_Framework.svg")
PNG_PATH = os.path.join(OUT_DIR, "Fig4_Method_Framework.png")

# Exact dimensions matching original proportions (with clean white margin)
W = 780
H = 556
OX = 10  # slight outer margin offset
OY = 8

# Exact pixel-sampled palette from user's target diagram
C_BG = "#FFFFFF"
C_NODE_FILL = "#FFFFFF"
C_NODE_STROKE = "#4D4E4E"
C_BRANCH_STROKE = "#7398CC"
C_BRANCH_TITLE = "#3868B2"
C_AUX_FILL = "#EDF1F9"
C_AUX_STROKE = "#89A6CE"
C_ARROW = "#1A1A1A"
C_TITLE = "#171717"
C_SUB = "#333333"

FONT_FAMILY = "'Microsoft YaHei', 'PingFang SC', 'SimHei', sans-serif"


def arrow_head_down(x, y, size=6.5, half_w=4.0):
    """Crisp solid downward triangle arrowhead with tip at (x, y)."""
    pts = f"{x:.2f},{y:.2f} {x - half_w:.2f},{y - size:.2f} {x + half_w:.2f},{y - size:.2f}"
    return f'<polygon points="{pts}" fill="{C_ARROW}"/>'


def arrow_head_left(x, y, size=6.5, half_w=4.0):
    """Crisp solid leftward triangle arrowhead with tip at (x, y)."""
    pts = f"{x:.2f},{y:.2f} {x + size:.2f},{y - half_w:.2f} {x + size:.2f},{y + half_w:.2f}"
    return f'<polygon points="{pts}" fill="{C_ARROW}"/>'


def arrow_head_right(x, y, size=6.5, half_w=4.0):
    """Crisp solid rightward triangle arrowhead with tip at (x, y)."""
    pts = f"{x:.2f},{y:.2f} {x - size:.2f},{y - half_w:.2f} {x - size:.2f},{y + half_w:.2f}"
    return f'<polygon points="{pts}" fill="{C_ARROW}"/>'


def build_svg():
    # Shift helper
    def X(v):
        return v + OX

    def Y(v):
        return v + OY

    # Core layout coordinates (pixel-matched to user's diagram)
    cx_mid = X(356.5)
    cx_left = X(187.5)
    cx_right = X(514.0)

    # Top nodes
    n1_x, n1_y, n1_w, n1_h = X(248), Y(4), 217, 31
    n2_x, n2_y, n2_w, n2_h = X(248), Y(54), 217, 45

    # Split bar
    y_split = Y(113)

    # Dashed parallel branch boxes
    bl_x, bl_y, bl_w, bl_h = X(30), Y(130), 315, 244
    br_x, br_y, br_w, br_h = X(378), Y(130), 272, 244

    # Left inner nodes (L1, L2, L3)
    lx, lw = X(44), 287
    l1_y, l1_h = Y(160), 62
    l2_y, l2_h = Y(242), 48
    l3_y, l3_h = Y(311), 47

    # Right inner nodes (R1, R2, R3)
    rx, rw = X(392), 244
    r1_y, r1_h = Y(160), 60
    r2_y, r2_h = Y(242), 48
    r3_y, r3_h = Y(311), 47

    # Far-right auxiliary box: 正常参考航段
    ar_x, ar_y, ar_w, ar_h = X(666), Y(171), 86, 39

    # Bottom merge bar
    y_merge = Y(385)

    # Bottom-left auxiliary box: 异常持续性信息
    ac_x, ac_y, ac_w, ac_h = X(47), Y(409), 124, 44

    # Core fusion box: 航段级异常证据融合
    fu_x, fu_y, fu_w, fu_h = X(231), Y(405), 255, 51
    cx_fu = fu_x + fu_w / 2.0

    # Output box: 异常检测结果
    out_x, out_y, out_w, out_h = X(236), Y(478), 245, 54

    lines = [
        f'<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'  <defs>',
        f'    <style>',
        f'      .title {{ font-family: {FONT_FAMILY}; font-weight: 700; fill: {C_TITLE}; text-anchor: middle; }}',
        f'      .sub {{ font-family: {FONT_FAMILY}; font-weight: 400; fill: {C_SUB}; text-anchor: middle; }}',
        f'      .branch-title {{ font-family: {FONT_FAMILY}; font-weight: 700; font-size: 14px; fill: {C_BRANCH_TITLE}; text-anchor: middle; }}',
        f'      .aux-title {{ font-family: {FONT_FAMILY}; font-weight: 500; fill: {C_TITLE}; text-anchor: middle; }}',
        f'      .node-box {{ fill: {C_NODE_FILL}; stroke: {C_NODE_STROKE}; stroke-width: 1.25; }}',
        f'      .aux-box {{ fill: {C_AUX_FILL}; stroke: {C_AUX_STROKE}; stroke-width: 1.35; }}',
        f'      .branch-box {{ fill: {C_BG}; stroke: {C_BRANCH_STROKE}; stroke-width: 1.25; stroke-dasharray: 5,3.5; }}',
        f'      .connector {{ fill: none; stroke: {C_ARROW}; stroke-width: 1.3; stroke-linecap: butt; stroke-linejoin: miter; }}',
        f'    </style>',
        f'  </defs>',
        f'',
        f'  <!-- Pure White Background -->',
        f'  <rect id="background" x="0" y="0" width="{W}" height="{H}" fill="{C_BG}"/>',
        f'',
        f'  <!-- Parallel Branch Dashed Containers -->',
        f'  <g id="branch-geometry">',
        f'    <rect class="branch-box" x="{bl_x}" y="{bl_y}" width="{bl_w}" height="{bl_h}" rx="16" ry="16"/>',
        f'    <text class="branch-title" x="{cx_left}" y="{Y(150)}">几何异常识别</text>',
        f'  </g>',
        f'  <g id="branch-geography">',
        f'    <rect class="branch-box" x="{br_x}" y="{br_y}" width="{br_w}" height="{br_h}" rx="16" ry="16"/>',
        f'    <text class="branch-title" x="{cx_right}" y="{Y(150)}">地理航行模式</text>',
        f'  </g>',
        f'',
        f'  <!-- Top Input & Windowing Nodes -->',
        f'  <g id="node-input-ais">',
        f'    <rect class="node-box" x="{n1_x}" y="{n1_y}" width="{n1_w}" height="{n1_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="14" x="{cx_mid}" y="{n1_y + 20.5}">预处理后的AIS航段</text>',
        f'  </g>',
        f'  <g id="node-behavior-window">',
        f'    <rect class="node-box" x="{n2_x}" y="{n2_y}" width="{n2_w}" height="{n2_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="14" x="{cx_mid}" y="{n2_y + 20}">行为窗口构建</text>',
        f'    <text class="sub" font-size="11.5" x="{cx_mid}" y="{n2_y + 37.5}">12 h窗口，2 h步长</text>',
        f'  </g>',
        f'',
        f'  <!-- Left Branch Nodes -->',
        f'  <g id="node-L1-multiscale-geometry">',
        f'    <rect class="node-box" x="{lx}" y="{l1_y}" width="{lw}" height="{l1_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_left}" y="{l1_y + 19}">多尺度轨迹几何表征</text>',
        f'    <text class="sub" font-size="10.8" x="{cx_left}" y="{l1_y + 37.5}">'
        f'<tspan font-weight="700" fill="{C_TITLE}">全局特征：</tspan>'
        f'<tspan>横向偏离、推进效率、反向运动、方向变化</tspan></text>',
        f'    <text class="sub" font-size="10.8" x="{cx_left}" y="{l1_y + 54}">'
        f'<tspan font-weight="700" fill="{C_TITLE}">局部特征：</tspan>'
        f'<tspan>Top3转角、20 km局部转向、局部推进效率</tspan></text>',
        f'  </g>',
        f'  <g id="node-L2-geometry-detection">',
        f'    <rect class="node-box" x="{lx}" y="{l2_y}" width="{lw}" height="{l2_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_left}" y="{l2_y + 21}">几何异常检测</text>',
        f'    <text class="sub" font-size="11.5" x="{cx_left}" y="{l2_y + 39}">Isolation Forest</text>',
        f'  </g>',
        f'  <g id="node-L3-geometry-evidence">',
        f'    <rect class="node-box" x="{lx}" y="{l3_y}" width="{lw}" height="{l3_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_left}" y="{l3_y + 20.5}">几何异常证据</text>',
        f'    <text class="sub" font-size="11.5" x="{cx_left}" y="{l3_y + 38.5}">几何可疑 / 几何高异常</text>',
        f'  </g>',
        f'',
        f'  <!-- Right Branch Nodes -->',
        f'  <g id="node-R1-geo-pattern-modeling">',
        f'    <rect class="node-box" x="{rx}" y="{r1_y}" width="{rw}" height="{r1_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_right}" y="{r1_y + 24}">地理航行模式建模</text>',
        f'    <text class="sub" font-size="11" x="{cx_right}" y="{r1_y + 44}">0.25° × 0.25°网格、8方向状态、Markov转移</text>',
        f'  </g>',
        f'  <g id="node-R2-geo-deviation">',
        f'    <rect class="node-box" x="{rx}" y="{r2_y}" width="{rw}" height="{r2_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_right}" y="{r2_y + 21}">地理偏离度计算</text>',
        f'    <text class="sub" font-size="11" x="{cx_right}" y="{r2_y + 39}">位置分布、方向分布、状态转移偏离</text>',
        f'  </g>',
        f'  <g id="node-R3-geo-evidence">',
        f'    <rect class="node-box" x="{rx}" y="{r3_y}" width="{rw}" height="{r3_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_right}" y="{r3_y + 20.5}">地理证据</text>',
        f'    <text class="sub" font-size="11.5" x="{cx_right}" y="{r3_y + 38.5}">地理可疑 / 地理高偏离</text>',
        f'  </g>',
        f'',
        f'  <!-- Auxiliary Input: Normal Reference Segments (Right) -->',
        f'  <g id="node-aux-normal-ref">',
        f'    <rect class="aux-box" x="{ar_x}" y="{ar_y}" width="{ar_w}" height="{ar_h}" rx="5" ry="5"/>',
        f'    <text class="aux-title" font-size="12" x="{ar_x + ar_w / 2.0}" y="{ar_y + 24}">正常参考航段</text>',
        f'  </g>',
        f'',
        f'  <!-- Auxiliary Input: Anomaly Persistence Info (Bottom-Left) -->',
        f'  <g id="node-aux-persistence">',
        f'    <rect class="aux-box" x="{ac_x}" y="{ac_y}" width="{ac_w}" height="{ac_h}" rx="5" ry="5"/>',
        f'    <text class="aux-title" font-size="12" x="{ac_x + ac_w / 2.0}" y="{ac_y + 19.5}">异常持续性信息</text>',
        f'    <text class="sub" font-size="10.8" x="{ac_x + ac_w / 2.0}" y="{ac_y + 35.5}">连续异常窗口数</text>',
        f'  </g>',
        f'',
        f'  <!-- Core Node: Segment-Level Evidence Fusion -->',
        f'  <g id="node-evidence-fusion">',
        f'    <rect class="aux-box" x="{fu_x}" y="{fu_y}" width="{fu_w}" height="{fu_h}" rx="6" ry="6"/>',
        f'    <text class="title" font-size="14.5" x="{cx_fu}" y="{fu_y + 23}">航段级异常证据融合</text>',
        f'    <text class="sub" font-size="11.5" x="{cx_fu}" y="{fu_y + 41.5}">几何为主，地理辅助，持续性补充</text>',
        f'  </g>',
        f'',
        f'  <!-- Bottom Output Node -->',
        f'  <g id="node-output-result">',
        f'    <rect class="node-box" x="{out_x}" y="{out_y}" width="{out_w}" height="{out_h}" rx="6" ry="6"/>',
        f'    <text class="title" font-size="15" x="{cx_fu}" y="{out_y + 24.5}">异常检测结果</text>',
        f'    <text class="sub" font-size="12" x="{cx_fu}" y="{out_y + 44}">正常 / 可疑异常 / 高置信异常</text>',
        f'  </g>',
        f'',
        f'  <!-- Connectors & Arrowheads -->',
        f'  <g id="connectors">',
        # N1 -> N2
        f'    <line class="connector" x1="{cx_mid}" y1="{n1_y + n1_h}" x2="{cx_mid}" y2="{n2_y - 5.5}"/>',
        f'    {arrow_head_down(cx_mid, n2_y)}',
        # N2 -> split -> Left & Right dashed boxes
        f'    <line class="connector" x1="{cx_mid}" y1="{n2_y + n2_h}" x2="{cx_mid}" y2="{y_split}"/>',
        f'    <line class="connector" x1="{cx_left}" y1="{y_split}" x2="{cx_right}" y2="{y_split}"/>',
        f'    <line class="connector" x1="{cx_left}" y1="{y_split}" x2="{cx_left}" y2="{bl_y - 5.5}"/>',
        f'    {arrow_head_down(cx_left, bl_y)}',
        f'    <line class="connector" x1="{cx_right}" y1="{y_split}" x2="{cx_right}" y2="{br_y - 5.5}"/>',
        f'    {arrow_head_down(cx_right, br_y)}',
        # Left branch internal arrows
        f'    <line class="connector" x1="{cx_left}" y1="{l1_y + l1_h}" x2="{cx_left}" y2="{l2_y - 5.5}"/>',
        f'    {arrow_head_down(cx_left, l2_y)}',
        f'    <line class="connector" x1="{cx_left}" y1="{l2_y + l2_h}" x2="{cx_left}" y2="{l3_y - 5.5}"/>',
        f'    {arrow_head_down(cx_left, l3_y)}',
        # Right branch internal arrows
        f'    <line class="connector" x1="{cx_right}" y1="{r1_y + r1_h}" x2="{cx_right}" y2="{r2_y - 5.5}"/>',
        f'    {arrow_head_down(cx_right, r2_y)}',
        f'    <line class="connector" x1="{cx_right}" y1="{r2_y + r2_h}" x2="{cx_right}" y2="{r3_y - 5.5}"/>',
        f'    {arrow_head_down(cx_right, r3_y)}',
        # Right Aux -> R1
        f'    <line class="connector" x1="{ar_x}" y1="{ar_y + ar_h / 2.0}" x2="{rx + rw + 5.5}" y2="{ar_y + ar_h / 2.0}"/>',
        f'    {arrow_head_left(rx + rw, ar_y + ar_h / 2.0)}',
        # Bottom merge bracket: L3 & R3 -> Fusion
        f'    <polyline class="connector" points="{cx_left},{l3_y + l3_h} {cx_left},{y_merge} {cx_right},{y_merge} {cx_right},{r3_y + r3_h}"/>',
        f'    <line class="connector" x1="{cx_fu}" y1="{y_merge}" x2="{cx_fu}" y2="{fu_y - 5.5}"/>',
        f'    {arrow_head_down(cx_fu, fu_y)}',
        # Left Aux -> Fusion
        f'    <line class="connector" x1="{ac_x + ac_w}" y1="{ac_y + ac_h / 2.0}" x2="{fu_x - 5.5}" y2="{ac_y + ac_h / 2.0}"/>',
        f'    {arrow_head_right(fu_x, ac_y + ac_h / 2.0)}',
        # Fusion -> Output
        f'    <line class="connector" x1="{cx_fu}" y1="{fu_y + fu_h}" x2="{cx_fu}" y2="{out_y - 5.5}"/>',
        f'    {arrow_head_down(cx_fu, out_y)}',
        f'  </g>',
        f'</svg>',
    ]
    return "\n".join(lines) + "\n"


def render_png_from_svg_via_edge(svg_path, png_path, scale=4):
    """Render the exact SVG to a high-res PNG using headless Microsoft Edge if available."""
    edge_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    edge_exe = next((p for p in edge_candidates if os.path.exists(p)), None)
    if not edge_exe:
        return False

    # Create temporary HTML wrapper that renders the SVG at exact pixel size with zero scrollbars
    html_path = os.path.join(OUT_DIR, "_render_svg_tmp.html")
    svg_url = "file:///" + svg_path.replace("\\", "/")
    html = (
        f'<!DOCTYPE html><html><head><meta charset="utf-8">'
        f'<style>html,body{{margin:0;padding:0;background:#fff;overflow:hidden;}}'
        f'img{{display:block;width:{W}px;height:{H}px;}}</style></head>'
        f'<body><img src="{svg_url}"/></body></html>'
    )
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    try:
        html_url = "file:///" + html_path.replace("\\", "/")
        cmd = [
            edge_exe,
            "--headless=new",
            "--disable-gpu",
            f"--window-size={W},{H}",
            f"--force-device-scale-factor={scale}",
            f"--screenshot={png_path}",
            "--hide-scrollbars",
            html_url,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        # Stamp 600 DPI metadata onto the rendered high-res PNG
        from PIL import Image
        with Image.open(png_path) as im:
            im.save(png_path, dpi=(600, 600))
        return True
    finally:
        if os.path.exists(html_path):
            os.remove(html_path)


def main():
    svg_content = build_svg()
    with open(SVG_PATH, "w", encoding="utf-8") as f:
        f.write(svg_content)
    print(f"Saved: {SVG_PATH} ({os.path.getsize(SVG_PATH) / 1024:.1f} KB)")

    ok = render_png_from_svg_via_edge(SVG_PATH, PNG_PATH, scale=5)
    if ok:
        print(f"Saved: {PNG_PATH} ({os.path.getsize(PNG_PATH) / 1024:.1f} KB)")
    else:
        print("Edge not found for PNG rasterization.")


if __name__ == "__main__":
    main()
