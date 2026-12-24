"""
Generate Figure 4 Revised (Fig4_Method_Framework_v2.svg & Fig4_Method_Framework_v2.png)
Does NOT overwrite the original draw_fig4_method_framework.py or its outputs.

Clean, balanced, publication-grade layout preserving the crisp pure-white visual
aesthetic of v1 while fixing both methodological flows with zero visual clutter:
  1. Direct symmetric split from "预处理后的AIS航段":
       - Left path enters "几何异常识别" ("行为窗口构建" -> "多尺度轨迹几何表征"
         -> "几何异常检测" -> "几何异常证据").
       - Right path bypasses windowing and feeds complete preprocessed segments
         directly into "地理偏离度计算".
       - Inside "地理航行模式", "正常参考航段" -> "地理航行模式建模" feeds
         downward as prior input into "地理偏离度计算" -> "地理证据".
  2. Closed causal loop for "异常持续性信息":
       - Single centered stem from "几何异常证据" branches cleanly at the merge bar
         to feed both "航段级异常证据融合" and "异常持续性信息" -> "航段级异常证据融合".
"""

import os
import subprocess

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SVG_PATH = os.path.join(OUT_DIR, "Fig4_Method_Framework_v2.svg")
PNG_PATH = os.path.join(OUT_DIR, "Fig4_Method_Framework_v2.png")

# Compact, well-proportioned canvas (equal 30 px left & right outer margins)
W = 768
H = 568

# Exact visual palette matching approved v1 diagram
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
    pts = f"{x:.2f},{y:.2f} {x - half_w:.2f},{y - size:.2f} {x + half_w:.2f},{y - size:.2f}"
    return f'<polygon points="{pts}" fill="{C_ARROW}"/>'


def arrow_head_left(x, y, size=6.5, half_w=4.0):
    pts = f"{x:.2f},{y:.2f} {x + size:.2f},{y - half_w:.2f} {x + size:.2f},{y + half_w:.2f}"
    return f'<polygon points="{pts}" fill="{C_ARROW}"/>'


def arrow_head_right(x, y, size=6.5, half_w=4.0):
    pts = f"{x:.2f},{y:.2f} {x - size:.2f},{y - half_w:.2f} {x - size:.2f},{y + half_w:.2f}"
    return f'<polygon points="{pts}" fill="{C_ARROW}"/>'


def build_svg():
    # -----------------------------------------------------------------------
    # Balanced Twin-Branch Layout (centered blue titles, open white center gutter)
    # -----------------------------------------------------------------------
    b_w = 320.0             # Identical dashed box width for both branches
    node_w = 292.0          # Identical inner node width for both branches
    gutter = 38.0           # Clean open white space between twin boxes (NO center line!)

    bl_x = 30.0
    br_x = bl_x + b_w + gutter           # 388.0 (right edge = 708.0)
    cx_left = bl_x + b_w / 2.0           # 190.0
    cx_right = br_x + b_w / 2.0          # 548.0
    cx_mid = 0.5 * (cx_left + cx_right)  # 369.0

    lx = cx_left - node_w / 2.0          # 44.0
    rx = cx_right - node_w / 2.0         # 402.0

    # Outer-right sleek channel for 预处理后的AIS航段 -> 地理偏离度计算
    x_right_ch = br_x + b_w + 28.0       # 736.0 (right outer margin = 32 px, matches left 30 px!)

    # Top input node (centered on cx_mid)
    n1_w, n1_h = 228.0, 34.0
    n1_x, n1_y = cx_mid - n1_w / 2.0, 14.0
    y_n1_mid = n1_y + n1_h / 2.0         # 31.0

    # Twin dashed branch containers (identical top, bottom, width, height!)
    b_y = 68.0
    r1_y, r1_h = 102.0, 44.0             # 102 .. 146
    r2_y, r2_h = 162.0, 60.0             # 162 .. 222
    r3_y, r3_h = 238.0, 46.0             # 238 .. 284
    r4_y, r4_h = 300.0, 46.0             # 300 .. 346
    b_h = 294.0                          # 68.0 .. 362.0

    y_r3_mid = r3_y + r3_h / 2.0         # 261.0

    # Normal reference node width inside Row 1 Right (balanced with Row 1 Left)
    ref_w = 224.0
    ref_x = cx_right - ref_w / 2.0

    # Two distinct vertical levels below dashed boxes so L3 -> 异常持续性信息
    # branches strictly from L3's own stem BEFORE L3 merges with R3 at y_merge!
    y_ac_branch = 374.0
    y_merge = 390.0

    # Bottom-left auxiliary node: 异常持续性信息 (aligned with L3 left edge!)
    ac_w, ac_h = 144.0, 46.0
    ac_x, ac_y = lx, 413.0               # 44 .. 188
    cx_ac = ac_x + ac_w / 2.0            # 116.0
    y_ac_mid = ac_y + ac_h / 2.0         # 436.0

    # Core fusion node (centered on cx_mid)
    fu_w, fu_h = 264.0, 52.0
    fu_x, fu_y = cx_mid - fu_w / 2.0, 410.0  # 237 .. 501 (gap from ac = 49 px!)

    # Bottom output node (centered on cx_mid)
    out_w, out_h = 248.0, 54.0
    out_x, out_y = cx_mid - out_w / 2.0, 488.0  # 488 .. 542

    lines = [
        f'<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'  <defs>',
        f'    <style>',
        f'      .title {{ font-family: {FONT_FAMILY}; font-weight: 700; fill: {C_TITLE}; text-anchor: middle; }}',
        f'      .sub {{ font-family: {FONT_FAMILY}; font-weight: 400; fill: {C_SUB}; text-anchor: middle; }}',
        f'      .branch-title {{ font-family: {FONT_FAMILY}; font-weight: 700; font-size: 14px; fill: {C_BRANCH_TITLE}; text-anchor: middle; }}',
        f'      .aux-title {{ font-family: {FONT_FAMILY}; font-weight: 600; fill: {C_TITLE}; text-anchor: middle; }}',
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
        f'  <!-- Twin Parallel Branch Dashed Containers (centered blue titles, identical size) -->',
        f'  <g id="branch-geometry">',
        f'    <rect class="branch-box" x="{bl_x}" y="{b_y}" width="{b_w}" height="{b_h}" rx="16" ry="16"/>',
        f'    <text class="branch-title" x="{cx_left}" y="{b_y + 22}">几何异常识别</text>',
        f'  </g>',
        f'  <g id="branch-geography">',
        f'    <rect class="branch-box" x="{br_x}" y="{b_y}" width="{b_w}" height="{b_h}" rx="16" ry="16"/>',
        f'    <text class="branch-title" x="{cx_right}" y="{b_y + 22}">地理航行模式</text>',
        f'  </g>',
        f'',
        f'  <!-- Top Input Node -->',
        f'  <g id="node-input-ais">',
        f'    <rect class="node-box" x="{n1_x}" y="{n1_y}" width="{n1_w}" height="{n1_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="14" x="{cx_mid}" y="{n1_y + 22}">预处理后的AIS航段</text>',
        f'  </g>',
        f'',
        f'  <!-- Left Branch Nodes (4 aligned rows) -->',
        f'  <g id="node-L0-behavior-window">',
        f'    <rect class="node-box" x="{lx}" y="{r1_y}" width="{node_w}" height="{r1_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_left}" y="{r1_y + 19.5}">行为窗口构建</text>',
        f'    <text class="sub" font-size="11.2" x="{cx_left}" y="{r1_y + 36.5}">12 h窗口，2 h步长</text>',
        f'  </g>',
        f'  <g id="node-L1-multiscale-geometry">',
        f'    <rect class="node-box" x="{lx}" y="{r2_y}" width="{node_w}" height="{r2_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_left}" y="{r2_y + 18.5}">多尺度轨迹几何表征</text>',
        f'    <text class="sub" font-size="10.8" x="{cx_left}" y="{r2_y + 36.5}">'
        f'<tspan font-weight="700" fill="{C_TITLE}">全局特征：</tspan>'
        f'<tspan>横向偏离、推进效率、反向运动、方向变化</tspan></text>',
        f'    <text class="sub" font-size="10.8" x="{cx_left}" y="{r2_y + 52.5}">'
        f'<tspan font-weight="700" fill="{C_TITLE}">局部特征：</tspan>'
        f'<tspan>Top3转角、20 km局部转向、局部推进效率</tspan></text>',
        f'  </g>',
        f'  <g id="node-L2-geometry-detection">',
        f'    <rect class="node-box" x="{lx}" y="{r3_y}" width="{node_w}" height="{r3_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_left}" y="{r3_y + 20}">几何异常检测</text>',
        f'    <text class="sub" font-size="11.5" x="{cx_left}" y="{r3_y + 38}">Isolation Forest</text>',
        f'  </g>',
        f'  <g id="node-L3-geometry-evidence">',
        f'    <rect class="node-box" x="{lx}" y="{r4_y}" width="{node_w}" height="{r4_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_left}" y="{r4_y + 20}">几何异常证据</text>',
        f'    <text class="sub" font-size="11.5" x="{cx_left}" y="{r4_y + 38}">几何可疑 / 几何高异常</text>',
        f'  </g>',
        f'',
        f'  <!-- Right Branch Nodes (4 aligned rows: Prior chain + Deviation + Evidence) -->',
        f'  <g id="node-R0-normal-ref">',
        f'    <rect class="aux-box" x="{ref_x}" y="{r1_y + 3}" width="{ref_w}" height="{r1_h - 6}" rx="5" ry="5"/>',
        f'    <text class="aux-title" font-size="13" x="{cx_right}" y="{r1_y + 26.5}">正常参考航段</text>',
        f'  </g>',
        f'  <g id="node-R1-geo-pattern-modeling">',
        f'    <rect class="node-box" x="{rx}" y="{r2_y}" width="{node_w}" height="{r2_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_right}" y="{r2_y + 24}">地理航行模式建模</text>',
        f'    <text class="sub" font-size="11" x="{cx_right}" y="{r2_y + 44}">0.25° × 0.25°网格、8方向状态、Markov转移</text>',
        f'  </g>',
        f'  <g id="node-R2-geo-deviation">',
        f'    <rect class="node-box" x="{rx}" y="{r3_y}" width="{node_w}" height="{r3_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_right}" y="{r3_y + 20}">地理偏离度计算</text>',
        f'    <text class="sub" font-size="11" x="{cx_right}" y="{r3_y + 38}">位置分布、方向分布、状态转移偏离</text>',
        f'  </g>',
        f'  <g id="node-R3-geo-evidence">',
        f'    <rect class="node-box" x="{rx}" y="{r4_y}" width="{node_w}" height="{r4_h}" rx="5" ry="5"/>',
        f'    <text class="title" font-size="13.5" x="{cx_right}" y="{r4_y + 20}">地理证据</text>',
        f'    <text class="sub" font-size="11.5" x="{cx_right}" y="{r4_y + 38}">地理可疑 / 地理高偏离</text>',
        f'  </g>',
        f'',
        f'  <!-- Bottom-Left Auxiliary Node: Anomaly Persistence Info (closed loop from L3) -->',
        f'  <g id="node-aux-persistence">',
        f'    <rect class="aux-box" x="{ac_x}" y="{ac_y}" width="{ac_w}" height="{ac_h}" rx="5" ry="5"/>',
        f'    <text class="aux-title" font-size="12.5" x="{cx_ac}" y="{ac_y + 20.5}">异常持续性信息</text>',
        f'    <text class="sub" font-size="11" x="{cx_ac}" y="{ac_y + 37}">连续异常窗口数</text>',
        f'  </g>',
        f'',
        f'  <!-- Core Node: Segment-Level Evidence Fusion -->',
        f'  <g id="node-evidence-fusion">',
        f'    <rect class="aux-box" x="{fu_x}" y="{fu_y}" width="{fu_w}" height="{fu_h}" rx="6" ry="6"/>',
        f'    <text class="title" font-size="14.5" x="{cx_mid}" y="{fu_y + 23.5}">航段级异常证据融合</text>',
        f'    <text class="sub" font-size="11.5" x="{cx_mid}" y="{fu_y + 42}">几何为主，地理辅助，持续性补充</text>',
        f'  </g>',
        f'',
        f'  <!-- Bottom Output Node -->',
        f'  <g id="node-output-result">',
        f'    <rect class="node-box" x="{out_x}" y="{out_y}" width="{out_w}" height="{out_h}" rx="6" ry="6"/>',
        f'    <text class="title" font-size="15" x="{cx_mid}" y="{out_y + 24.5}">异常检测结果</text>',
        f'    <text class="sub" font-size="12" x="{cx_mid}" y="{out_y + 44}">正常 / 可疑异常 / 高置信异常</text>',
        f'  </g>',
        f'',
        f'  <!-- Connectors & Arrowheads (100% planar, zero crossings, clean open center!) -->',
        f'  <g id="connectors">',
        # 1. N1 left side -> top border of Left Dashed Box (right above centered title)
        f'    <polyline class="connector" points="{n1_x},{y_n1_mid} {cx_left},{y_n1_mid} {cx_left},{b_y - 5.5}"/>',
        f'    {arrow_head_down(cx_left, b_y)}',
        # 2. N1 right side -> outer-right clean path -> directly into right edge of 地理偏离度计算 (R2)
        f'    <polyline class="connector" points="{n1_x + n1_w},{y_n1_mid} {x_right_ch},{y_n1_mid} {x_right_ch},{y_r3_mid} {rx + node_w + 5.5},{y_r3_mid}"/>',
        f'    {arrow_head_left(rx + node_w, y_r3_mid)}',
        # 3. Left branch internal arrows: L0 -> L1 -> L2 -> L3
        f'    <line class="connector" x1="{cx_left}" y1="{r1_y + r1_h}" x2="{cx_left}" y2="{r2_y - 5.5}"/>',
        f'    {arrow_head_down(cx_left, r2_y)}',
        f'    <line class="connector" x1="{cx_left}" y1="{r2_y + r2_h}" x2="{cx_left}" y2="{r3_y - 5.5}"/>',
        f'    {arrow_head_down(cx_left, r3_y)}',
        f'    <line class="connector" x1="{cx_left}" y1="{r3_y + r3_h}" x2="{cx_left}" y2="{r4_y - 5.5}"/>',
        f'    {arrow_head_down(cx_left, r4_y)}',
        # 4. Right branch internal arrows: R0 (正常参考航段) -> R1 (模式建模) -> R2 (偏离度计算) -> R3 (地理证据)
        f'    <line class="connector" x1="{cx_right}" y1="{r1_y + r1_h - 3}" x2="{cx_right}" y2="{r2_y - 5.5}"/>',
        f'    {arrow_head_down(cx_right, r2_y)}',
        f'    <line class="connector" x1="{cx_right}" y1="{r2_y + r2_h}" x2="{cx_right}" y2="{r3_y - 5.5}"/>',
        f'    {arrow_head_down(cx_right, r3_y)}',
        f'    <line class="connector" x1="{cx_right}" y1="{r3_y + r3_h}" x2="{cx_right}" y2="{r4_y - 5.5}"/>',
        f'    {arrow_head_down(cx_right, r4_y)}',
        # 5. Bottom clean single-stem exit from L3 & R3:
        #    - L3 stem first branches LEFT at y_ac_branch (strictly above y_merge!) into 异常持续性信息
        #    - Then L3 & R3 merge symmetrically at y_merge into top center of 航段级异常证据融合
        f'    <polyline class="connector" points="{cx_left},{y_ac_branch} {cx_ac},{y_ac_branch} {cx_ac},{ac_y - 5.5}"/>',
        f'    {arrow_head_down(cx_ac, ac_y)}',
        f'    <polyline class="connector" points="{cx_left},{r4_y + r4_h} {cx_left},{y_merge} {cx_right},{y_merge} {cx_right},{r4_y + r4_h}"/>',
        f'    <line class="connector" x1="{cx_mid}" y1="{y_merge}" x2="{cx_mid}" y2="{fu_y - 5.5}"/>',
        f'    {arrow_head_down(cx_mid, fu_y)}',
        # 6. 异常持续性信息 -> 航段级异常证据融合
        f'    <line class="connector" x1="{ac_x + ac_w}" y1="{y_ac_mid}" x2="{fu_x - 5.5}" y2="{y_ac_mid}"/>',
        f'    {arrow_head_right(fu_x, y_ac_mid)}',
        # 7. Fusion -> Output
        f'    <line class="connector" x1="{cx_mid}" y1="{fu_y + fu_h}" x2="{cx_mid}" y2="{out_y - 5.5}"/>',
        f'    {arrow_head_down(cx_mid, out_y)}',
        f'  </g>',
        f'</svg>',
    ]
    return "\n".join(lines) + "\n"


def render_png_from_svg_via_edge(svg_path, png_path, scale=5):
    """Render the exact SVG to a 600 dpi high-res PNG using headless Microsoft Edge."""
    edge_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    edge_exe = next((p for p in edge_candidates if os.path.exists(p)), None)
    if not edge_exe:
        return False

    html_path = os.path.join(OUT_DIR, "_render_svg_v2_tmp.html")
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
