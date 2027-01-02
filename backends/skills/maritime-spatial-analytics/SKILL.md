---
name: maritime-spatial-analytics
description: 海上交通空间统计（网格密度/船时/航程/均速）、自定义海域进出停留、台风前/中/后三阶段物理影响对比（R34 大风圈/警戒半径）以及单船 AIS 跳点非破坏性清洗与科研模型状态核查工作流。
---

# 空间交通统计与 AIS 轨迹质控工作流

## 适用边界

- **适用**：海域船舶密度/活动时长/航程/均速分布、指定海域进出与停留统计、台风影响前/中/后海上交通演变与航路质心偏移、单船 AIS 轨迹跳点清洗与质量诊断、查看系统已挂载科研模型版本与可用状态。
- **不适用**：纯法规条文核验（请走 `maritime-rule-research`）、单船 S-100 进出港精细航线规划（直接调用 `routing__*`）。

## 工具选用规范

1. **台风前后交通对比（优先 `spatial__compare_typhoon_stages`）**
   - 默认使用 `impact_mode="r34"`（按台风 34 节大风圈实际覆盖研究区的起止时段自动划分「影响中」，「影响后」严格从风圈离开后开始）。
   - 如果用户指定了具体海域（如台湾海峡南部、厦门港周边），务必传入 `min_lon / min_lat / max_lon / max_lat`，避免全海域大框稀释局部过境特征。
   - 若工具返回 `comparable: false` 或 `coverage_status != "covered"`，**严禁**编造下降百分比或结论，必须如实说明超出本地 AIS 覆盖范围。
   - 若返回 `duration_truncated: true`，须优先引用 `rate_comparison`（单位小时船时 `h/h`、单位小时航程 `nm/h` 及变化率），并明确提示不等长窗口下不可将去重船数直接除以小时换算。
2. **空间网格与海域进出停留**
   - 查海域密度/船时/航程/均速分布调用 `spatial__query_spatial_grid`。
   - 查特定海域进出、穿越与锚泊/低速停留船舶调用 `spatial__query_area_flow_dwell`。
3. **单船 AIS 跳点清洗、物理耐波稳性与模型核查**
   - 怀疑单船轨迹存在 GPS 漂移、瞬移跳点或假折返噪点时，调用 `analytics__clean_ais_track_jumps`；回答中须说明**原始轨迹已完整保留、清洗结果独立生成**，并列出剔除点数、清洗前后航程（nm）与 `turn_angle_p95` 变化。
   - 需评估单船在风浪/台风下的 **IMO MSC.1/Circ.1228 C1（骑浪/横甩）与 C2（谐摇/参数横摇、`T_R/T_E`）稳性风险**、方向性波浪失速及 **ITTC-1957 + Fujiwara + SNNM 分项阻力功** 时，调用 `analytics__assess_vessel_seakeeping`（关联台风时务必传入 `storm` 以启用内核风速修正）；回答中须明确区分「估算有效阻力功 kWh（带船型参数假设及 SNNM 域外警告）」与「三次方代理油耗（吨）」，若 `mwd_mwp_coverage_pct < 100%` 须如实披露波周期覆盖情况。
   - 需核查科研模型资产路径、版本号或加载状态时，调用 `analytics__list_research_models`。

## 输出规范

- 所有时间一律明确标注 **UTC**。
- 关键数字必须严格来自工具返回的 JSON 证据，明确区分「时刻在场船数」与「时段去重船数」。
- 涉及台风三阶段对比时，须同时列出物理判定依据（`impact_detection.criterion_label`、最近距离与最近时刻）及前/中/后三段准确起止 UTC 时间。
