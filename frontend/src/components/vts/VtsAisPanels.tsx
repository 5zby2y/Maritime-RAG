import { useState } from 'react';
import {
  fmtFixed,
  formatAgeLabel,
  formatUtcShort,
  formatUtcString,
  getSpatialLegendStops,
  interpolateTrackAtUtc,
  LAYER_GROUPS,
  MAX_PINNED_VESSELS,
  parseUtcMs,
  polygonAreaNm2,
  SHIP_CLASS_COLORS,
  shipClassColor as shipColor,
  shipClassLabel as shipLabel,
  SPATIAL_METRIC_META,
  SPEED_COLOR_BANDS,
} from '../../lib/mapLayers';
import {
  exportSpatialGridCsv,
  exportSpatialGridGeoJson,
} from '../../lib/spatialExport';
import { countActiveFilters, vtsStore, type VtsState } from '../../lib/vtsStore';
import type {
  AisSortBy,
  BasemapStyle,
  LayerToggleKey,
  MapContextChip,
  SpatialGridMetric,
  SpatialGridScope,
  TrackWindowPreset,
} from '../../types/vts';
import Icon from '../Icon';
import UtcDateTimePicker from './UtcDateTimePicker';
import { SavedAnalysesTab, SpatialCompareTab } from './VtsSpatialComparePanel';

interface PanelProps {
  state: VtsState;
  onAskNow: (question: string, context?: MapContextChip | null) => void;
}

const BASEMAP_OPTIONS: Array<{ key: BasemapStyle; label: string; desc: string }> = [
  { key: 'osm', label: '街道地图', desc: '带陆地与港口地名' },
  { key: 'chart', label: '简洁海图', desc: '突出海洋与船舶' },
];

const S100_OVERLAY_KEYS: LayerToggleKey[] = [
  'depth',
  'soundings',
  'corridor',
  'arrows',
  'anchorage',
  'restricted',
  'hazards',
  'aids',
  's102frame',
];

// =========================================================================
// 1. 船位面板：统一船舶详情卡 + HiFleet 船舶筛选/分页列表
// =========================================================================
export function VesselsPanel({ state, onAskNow }: PanelProps) {
  const [mmsiInput, setMmsiInput] = useState('');
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [showAllStatuses, setShowAllStatuses] = useState(false);
  const [customStart, setCustomStart] = useState(() => state.aisWindowStart);
  const [customEnd, setCustomEnd] = useState(() => state.aisWindowEnd);

  const minTimeUtc = state.aisMeta?.time_range?.min_time;
  const maxTimeUtc = state.aisMeta?.time_range?.max_time;

  function applyRangeStart(nextStart: string) {
    if (!nextStart) return;
    const sMs = parseUtcMs(nextStart);
    const eMs = parseUtcMs(state.aisWindowEnd);
    const maxMs = parseUtcMs(maxTimeUtc);
    if (sMs == null) return;
    let effEnd = state.aisWindowEnd;
    if (eMs == null || sMs >= eMs) {
      const targetEndMs = maxMs != null ? Math.min(maxMs, sMs + 24 * 3600_000) : sMs + 24 * 3600_000;
      effEnd = formatUtcString(Math.max(sMs + 3600_000, targetEndMs));
    }
    vtsStore.setAisCustomWindow(nextStart, effEnd);
  }

  function applyRangeEnd(nextEnd: string) {
    if (!nextEnd) return;
    const eMs = parseUtcMs(nextEnd);
    const sMs = parseUtcMs(state.aisWindowStart);
    const minMs = parseUtcMs(minTimeUtc);
    if (eMs == null) return;
    let effStart = state.aisWindowStart;
    if (sMs == null || eMs <= sMs) {
      const targetStartMs = minMs != null ? Math.max(minMs, eMs - 24 * 3600_000) : eMs - 24 * 3600_000;
      effStart = formatUtcString(Math.min(eMs - 3600_000, targetStartMs));
    }
    vtsStore.setAisCustomWindow(effStart, nextEnd);
  }

  // ---------- 子视图 A：统一单船详情卡片 ----------
  if (state.selectedVesselMmsi) {
    const mmsi = state.selectedVesselMmsi;
    const detail = state.selectedVesselDetail;
    const track = state.selectedVesselTrack;
    const pinned = state.pinnedVessels.find((v) => v.mmsi === mmsi);
    const isFollowing = state.followMmsi === mmsi;
    const pos = detail?.at_time_state;
    const backLabel =
      state.vesselReturnContext?.panel === 'area'
        ? '返回区域选船'
        : state.vesselReturnContext?.panel === 'fleet'
          ? '返回我的船舶'
          : '返回船位列表';

    return (
      <section className="vts-section">
        <div className="vts-vessel-card-nav">
          <button type="button" className="vts-back-btn" onClick={() => vtsStore.backFromVesselDetail()}>
            <Icon name="arrowLeft" />
            <span>{backLabel}</span>
          </button>
          <span className="vts-mono vts-card-mmsi-tag">MMSI {mmsi}</span>
        </div>

        {state.selectedVesselLoading && !detail && (
          <div className="vts-empty-state">
            <p>正在检索船舶 {mmsi} 的实时档案…</p>
          </div>
        )}

        {state.selectedVesselError && (
          <div className="vts-banner error">
            <div className="vts-banner-row">
              <strong>查询失败</strong>
              <button
                type="button"
                className="vts-chip-btn"
                onClick={() => void vtsStore.selectVessel(mmsi, { keepReturnContext: true })}
              >
                重试
              </button>
            </div>
            <div className="vts-banner-sub">{state.selectedVesselError}</div>
          </div>
        )}

        {detail && !detail.found && (
          <div className="vts-banner warn">
            <strong>数据集中未找到船舶 {mmsi}</strong>
            <div className="vts-banner-sub">请核对 MMSI 号码（当前数据集覆盖 2023-06-30 ~ 2023-07-31 UTC 共 11,052 艘船）。</div>
          </div>
        )}

        {detail && detail.found && (
          <>
            <div className="vts-vessel-hero">
              <div className="vts-vessel-hero-top">
                <span className="vts-ship-badge" style={{ '--ship-color': shipColor(detail.summary?.ship_class) } as React.CSSProperties}>
                  <i />
                  {shipLabel(detail.summary?.ship_class)}
                </span>
                <span className="vts-hero-pills">
                  {state.selectedVesselLoading && <span className="vts-pill">更新中…</span>}
                  <span className={detail.present_at_time ? 'vts-pill ok' : 'vts-pill warn'}>
                    {detail.present_at_time ? '当前时刻在场' : '该时刻无报位'}
                  </span>
                </span>
              </div>
              {state.aisAtTime && detail.at_time && detail.at_time.slice(0, 16) !== state.aisAtTime.slice(0, 16) && (
                <div className="vts-muted-line vts-mono">
                  当前显示时刻：{detail.at_time.slice(0, 19)} UTC（同步至 {state.aisAtTime.slice(0, 19)} UTC 中）
                </div>
              )}

              {detail.present_at_time && pos ? (
                <>
                  <div className="vts-kpi-grid">
                    <div>
                      <small>航速</small>
                      <b className="vts-mono">{fmtFixed(pos.speed, 1, ' kn', '缺失')}</b>
                    </div>
                    <div>
                      <small>航向 (COG)</small>
                      <b className="vts-mono">{fmtFixed(pos.course, 1, '°', '缺失')}</b>
                    </div>
                    <div>
                      <small>吃水</small>
                      <b className="vts-mono">{fmtFixed(pos.draught, 1, ' m', '缺失')}</b>
                    </div>
                    <div>
                      <small>航行状态</small>
                      <b title={pos.status || '未知'}>{pos.status || '未知'}</b>
                    </div>
                  </div>
                  <div className="vts-vessel-meta-rows vts-mono">
                    <div>
                      <span>真实位置</span>
                      <b>{pos.lat.toFixed(4)}°N, {pos.lon.toFixed(4)}°E</b>
                    </div>
                    <div>
                      <span>报位时刻</span>
                      <b>{pos.report_time.slice(0, 19)} UTC · {formatAgeLabel(pos.age_sec)}</b>
                    </div>
                    <div>
                      <span>目的港 / 港区</span>
                      <b>{pos.destination || detail.summary?.latest_destination || '-'} / {pos.matched_port || 'Open_Sea'}</b>
                    </div>
                  </div>
                </>
              ) : (
                <div className="vts-absent-box">
                  <p>
                    在当前观测时刻 <code className="vts-mono">{detail.at_time} UTC</code> 前 {detail.max_age_min ?? state.aisMaxAgeMin} 分钟内无报位（绝不使用未来点或历史均值填充）。
                  </p>
                  {detail.available_dates.length > 0 && (
                    <div className="vts-avail-dates">
                      <small>有记录日期 (UTC)：</small>
                      <div className="vts-date-chips">
                        {detail.available_dates.slice(0, 12).map((d) => (
                          <span key={d} className="vts-code vts-mono">{d}</span>
                        ))}
                        {detail.available_dates.length > 12 && (
                          <span className="vts-code">+{detail.available_dates.length - 12} 天</span>
                        )}
                      </div>
                    </div>
                  )}
                  {detail.nearest_report_time && (
                    <button
                      type="button"
                      className="vts-btn-primary sm full"
                      onClick={() => void vtsStore.jumpToVesselNearestTime(mmsi)}
                    >
                      跳到最近有记录的时刻 ({detail.nearest_report_time.slice(0, 16)} UTC)
                    </button>
                  )}
                </div>
              )}

              {/* HiFleet 5 大快捷操作入口 */}
              <div className="vts-vessel-actions-grid">
                <button
                  type="button"
                  className="vts-chip-btn primary"
                  disabled={state.selectedVesselTrackLoading}
                  onClick={() => void vtsStore.loadSelectedVesselTrack(mmsi, { fitBounds: true, openTray: true })}
                >
                  {state.selectedVesselTrackLoading ? '加载中…' : '历史轨迹'}
                </button>
                <button
                  type="button"
                  className={pinned ? 'vts-chip-btn active-pin' : 'vts-chip-btn'}
                  onClick={() =>
                    pinned
                      ? vtsStore.unpinVessel(mmsi)
                      : void vtsStore.pinVessel(mmsi, detail.summary?.ship_class || null)
                  }
                >
                  {pinned ? '已收藏/固定' : '收藏/固定'}
                </button>
                <button
                  type="button"
                  className={isFollowing ? 'vts-chip-btn primary' : 'vts-chip-btn'}
                  onClick={() => vtsStore.toggleFollowVessel(mmsi)}
                >
                  {isFollowing ? '取消跟随' : '跟随'}
                </button>
                <button
                  type="button"
                  className="vts-chip-btn primary"
                  disabled={state.vesselExposureLoading}
                  onClick={() => void vtsStore.loadVesselExposure(mmsi, { openTray: true })}
                >
                  {state.vesselExposureLoading ? '匹配气象…' : '沿途风浪'}
                </button>
                <button
                  type="button"
                  className="vts-chip-btn"
                  onClick={() => {
                    if (!pinned) void vtsStore.pinVessel(mmsi, detail.summary?.ship_class || null);
                    vtsStore.openBottomTray('speed');
                    vtsStore.setActivePanel('fleet');
                  }}
                >
                  多船对比
                </button>
                <button
                  type="button"
                  className={
                    state.cleanedTrackOverlay?.mmsi === mmsi ? 'vts-chip-btn primary' : 'vts-chip-btn'
                  }
                  disabled={state.cleanedTrackLoading}
                  onClick={() => void vtsStore.runCleanVesselTrack(mmsi)}
                >
                  {state.cleanedTrackLoading ? '清洗中…' : '跳点清洗'}
                </button>
                <button
                  type="button"
                  className={
                    state.seakeepingData?.mmsi === mmsi ? 'vts-chip-btn primary' : 'vts-chip-btn'
                  }
                  disabled={state.seakeepingLoading}
                  onClick={() => void vtsStore.runSeakeepingAssessment(mmsi)}
                >
                  {state.seakeepingLoading ? '耐波计算…' : '耐波稳性'}
                </button>
                <button
                  type="button"
                  className="vts-chip-btn"
                  onClick={() =>
                    onAskNow(
                      `请分析 MMSI ${mmsi}（${shipLabel(detail.summary?.ship_class)}）在 ${state.aisWindowStart} 至 ${state.aisWindowEnd} UTC 期间的航行轨迹特征、速度变化、航行状态与通航风险。`,
                      {
                        type: 'ais_vessel',
                        label: `船舶 ${mmsi} · ${shipLabel(detail.summary?.ship_class)}`,
                        payload: {
                          mmsi,
                          ship_class: detail.summary?.ship_class,
                          at_time: detail.at_time,
                          present_at_time: detail.present_at_time,
                          position: pos,
                          time_window: { start: state.aisWindowStart, end: state.aisWindowEnd },
                        },
                      },
                    )
                  }
                >
                  AI 分析
                </button>
              </div>
            </div>

            {state.cleanedTrackError && (
              <div className="vts-banner error">{state.cleanedTrackError}</div>
            )}

            {state.cleanedTrackOverlay && state.cleanedTrackOverlay.mmsi === mmsi && (
              <div className="vts-subcard compact">
                <div className="vts-section-head">
                  <label className="vts-inline-check">
                    <input
                      type="checkbox"
                      checked={state.cleanedTrackVisible}
                      onChange={(e) => vtsStore.setCleanedTrackVisible(e.target.checked)}
                    />
                    <strong>AIS 跳点清洗对比（原轨已保留）</strong>
                  </label>
                  <button
                    type="button"
                    className="vts-mini-link danger"
                    onClick={() => vtsStore.clearCleanedTrack()}
                  >
                    清除叠加
                  </button>
                </div>
                <div className="vts-grid-cell-kpis vts-mono">
                  <div>
                    <small>原始 / 清洗点数</small>
                    <b>
                      {state.cleanedTrackOverlay.diagnostics.raw_point_count} →{' '}
                      {state.cleanedTrackOverlay.diagnostics.cleaned_point_count}
                    </b>
                  </div>
                  <div>
                    <small>剔除跳点</small>
                    <b
                      className={
                        state.cleanedTrackOverlay.diagnostics.removed_count > 0
                          ? 'vts-delta-neg'
                          : ''
                      }
                    >
                      {state.cleanedTrackOverlay.diagnostics.removed_count} 点 (
                      {state.cleanedTrackOverlay.diagnostics.removed_ratio_pct}%)
                    </b>
                  </div>
                  <div>
                    <small>清洗前后航程</small>
                    <b>
                      {state.cleanedTrackOverlay.diagnostics.raw_distance_nm.toFixed(1)} →{' '}
                      {state.cleanedTrackOverlay.diagnostics.cleaned_distance_nm.toFixed(1)} nm
                    </b>
                  </div>
                  <div>
                    <small>转向角 P95 (500m)</small>
                    <b>
                      {state.cleanedTrackOverlay.diagnostics.raw_turn_angle_p95.toFixed(1)}° →{' '}
                      {state.cleanedTrackOverlay.diagnostics.cleaned_turn_angle_p95.toFixed(1)}°
                    </b>
                  </div>
                </div>
                <div className="vts-method-note vts-mono">
                  初筛：{state.cleanedTrackOverlay.diagnostics.screen_reason} · 绿虚线=清洗轨 · 红圆点=剔除跳点 · 算法 {state.cleanedTrackOverlay.algorithm_version}
                </div>
              </div>
            )}

            {state.seakeepingError && (
              <div className="vts-banner error">{state.seakeepingError}</div>
            )}

            {state.seakeepingData && state.seakeepingData.mmsi === mmsi && state.seakeepingData.status === 'ok' && (
              <div className="vts-subcard compact">
                <div className="vts-section-head">
                  <label className="vts-inline-check">
                    <input
                      type="checkbox"
                      checked={state.seakeepingVisible}
                      onChange={(e) => vtsStore.setSeakeepingVisible(e.target.checked)}
                    />
                    <strong>IMO 耐波稳性与阻力功评估</strong>
                  </label>
                  <button
                    type="button"
                    className="vts-mini-link danger"
                    onClick={() => vtsStore.clearSeakeeping()}
                  >
                    清除
                  </button>
                </div>
                <div className="vts-grid-cell-kpis vts-mono">
                  <div>
                    <small>IMO C1 骑浪 / C2 共振</small>
                    <b
                      className={
                        (state.seakeepingData.imo_stability?.total_violation_hours ?? 0) > 0
                          ? 'vts-delta-neg'
                          : 'vts-delta-pos'
                      }
                    >
                      {state.seakeepingData.imo_stability?.c1_surf_riding_hours.toFixed(1) ?? '0.0'}h /{' '}
                      {state.seakeepingData.imo_stability?.c2_resonance_roll_hours.toFixed(1) ?? '0.0'}h
                    </b>
                  </div>
                  <div>
                    <small>峰值 T_R/T_E 比值</small>
                    <b>
                      {state.seakeepingData.imo_stability?.max_t_r_over_t_e != null
                        ? state.seakeepingData.imo_stability.max_t_r_over_t_e.toFixed(2)
                        : '—'}
                    </b>
                  </div>
                  <div>
                    <small>波浪失速(均/峰)</small>
                    <b>
                      {state.seakeepingData.speed_and_fuel?.mean_speed_loss_pct != null
                        ? `${state.seakeepingData.speed_and_fuel.mean_speed_loss_pct.toFixed(1)}% / ${state.seakeepingData.speed_and_fuel.max_speed_loss_pct?.toFixed(1) ?? '—'}%`
                        : '—'}
                    </b>
                  </div>
                  <div>
                    <small>油耗代理 (三次方)</small>
                    <b>
                      {state.seakeepingData.speed_and_fuel?.estimated_fuel_proxy_tons != null
                        ? `${state.seakeepingData.speed_and_fuel.estimated_fuel_proxy_tons.toFixed(2)} t`
                        : '—'}
                    </b>
                  </div>
                </div>

                {state.seakeepingData.resistance_work?.status === 'ok' ? (
                  <div className="vts-method-note vts-mono" style={{ marginTop: 6 }}>
                    有效推进阻力功 (ITTC/Fujiwara/SNNM)：总{' '}
                    <b>{state.seakeepingData.resistance_work.total_effective_work_kwh?.toFixed(0)} kWh</b>（静水{' '}
                    {state.seakeepingData.resistance_work.water_kwh?.toFixed(0)} · 风{' '}
                    {state.seakeepingData.resistance_work.air_kwh?.toFixed(0)} · 浪{' '}
                    {state.seakeepingData.resistance_work.wave_kwh?.toFixed(0)}）
                    {state.seakeepingData.resistance_work.domain_warnings.length > 0 && (
                      <div style={{ color: '#b45309', marginTop: 2 }}>
                        适用域提示：{state.seakeepingData.resistance_work.domain_warnings.join('、')}
                      </div>
                    )}
                    {state.seakeepingData.resistance_work.assumption_notice && (
                      <div style={{ marginTop: 2 }}>
                        {state.seakeepingData.resistance_work.assumption_notice}
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="vts-method-note">
                    阻力功：{state.seakeepingData.resistance_work?.message || '当前时段缺少真实 mwp 波周期覆盖'}
                  </div>
                )}

                {state.seakeepingData.data_coverage && (
                  <div className="vts-method-note vts-mono">
                    波向/波周期实测覆盖 {state.seakeepingData.data_coverage.mwd_mwp_coverage_pct}% · 台风核心风场修正{' '}
                    {state.seakeepingData.data_coverage.typhoon_core_wind_corrected_points} 点 · 风险事件{' '}
                    {state.seakeepingData.risk_events.length} 处
                  </div>
                )}

                {state.seakeepingData.risk_events.length > 0 && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 4, marginTop: 6 }}>
                    {state.seakeepingData.risk_events.slice(0, 5).map((ev) => (
                      <button
                        key={`${ev.time_utc}_${ev.lon}_${ev.lat}`}
                        type="button"
                        className="vts-chip-btn"
                        style={{ justifyContent: 'space-between', width: '100%' }}
                        onClick={() => vtsStore.flyToPoint(ev.lon, ev.lat, 9.5)}
                      >
                        <span>
                          {ev.c1_surf_riding && ev.c2_resonance_roll
                            ? 'C1+C2'
                            : ev.c1_surf_riding
                              ? 'C1 骑浪'
                              : 'C2 共振'}
                          {' · '}
                          {ev.time_utc.slice(5, 16)}
                        </span>
                        <span className="vts-mono" style={{ fontSize: 11 }}>
                          SWH {ev.swh_m?.toFixed(1) ?? '—'}m · T_R/T_E {ev.t_r_over_t_e?.toFixed(2) ?? '—'}
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* 轨迹时间窗快捷预设 + 自定义 UTC 区间 */}
            <div className="vts-subcard">
              <div className="vts-section-head">
                <span>轨迹时间范围 (UTC)</span>
                <div className="vts-preset-pills">
                  {(['6h', '24h', '48h', '72h', 'custom'] as TrackWindowPreset[]).map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      className={state.aisWindowPreset === preset ? 'vts-chip-btn primary' : 'vts-chip-btn'}
                      onClick={() => {
                        if (preset === 'custom') {
                          setCustomStart(state.aisWindowStart);
                          setCustomEnd(state.aisWindowEnd);
                        }
                        vtsStore.setAisWindowPreset(preset);
                      }}
                    >
                      {preset === 'custom' ? '自定义' : preset}
                    </button>
                  ))}
                </div>
              </div>

              {state.aisWindowPreset === 'custom' ? (
                <div className="vts-custom-time-box">
                  <div className="vts-input-group">
                    <span>开始时间 (UTC)</span>
                    <UtcDateTimePicker
                      value={customStart}
                      min={minTimeUtc}
                      max={maxTimeUtc}
                      label="轨迹开始时间 (UTC)"
                      onChange={setCustomStart}
                    />
                  </div>
                  <div className="vts-input-group">
                    <span>结束时间 (UTC)</span>
                    <UtcDateTimePicker
                      value={customEnd}
                      min={minTimeUtc}
                      max={maxTimeUtc}
                      label="轨迹结束时间 (UTC)"
                      onChange={setCustomEnd}
                    />
                  </div>
                  <button
                    type="button"
                    className="vts-btn-primary sm"
                    onClick={() => vtsStore.setAisCustomWindow(customStart, customEnd)}
                  >
                    应用 UTC 时间窗
                  </button>
                </div>
              ) : (
                <div className="vts-muted-line vts-mono">
                  {state.aisWindowStart.slice(0, 16)} ~ {state.aisWindowEnd.slice(0, 16)} UTC
                </div>
              )}
            </div>

            {/* 轨迹统计与缺失断线提示 */}
            {track && track.points.length > 0 && (
              <div className="vts-subcard">
                <div className="vts-section-head">
                  <span>已加载轨迹概览</span>
                  <span className={track.sampled ? 'vts-pill warn' : 'vts-pill ok'}>
                    {track.sampled
                      ? `抽样 ${track.sampled_points}/${track.total_points} 点`
                      : `完整 ${track.total_points ?? track.points.length} 点`}
                  </span>
                </div>
                <div className="vts-kpi-grid">
                  <div>
                    <small>累计航程</small>
                    <b className="vts-mono">{track.total_distance_nm ?? '-'} nm</b>
                  </div>
                  <div>
                    <small>最高航速</small>
                    <b className="vts-mono">{fmtFixed(track.speed_stats?.max, 1, ' kn')}</b>
                  </div>
                  <div>
                    <small>平均航速</small>
                    <b className="vts-mono">{fmtFixed(track.speed_stats?.avg, 1, ' kn')}</b>
                  </div>
                  <div>
                    <small>信号断线</small>
                    <b className="vts-mono">{track.gap_count ?? 0} 处</b>
                  </div>
                </div>
                {(track.gap_count ?? 0) > 0 && (
                  <div className="vts-muted-line">
                    已识别 {track.gap_count} 处超过 {track.gap_minutes ?? 30} 分钟的 AIS 报位缺失区间（图上与曲线均按断线虚线区分）。
                  </div>
                )}
                <div className="vts-action-bar">
                  <button
                    type="button"
                    className="vts-chip-btn primary"
                    onClick={() => vtsStore.openBottomTray('speed')}
                  >
                    航速曲线联动
                  </button>
                  <button
                    type="button"
                    className="vts-chip-btn"
                    onClick={() => vtsStore.openBottomTray('timeline')}
                  >
                    时间轴回放
                  </button>
                  <label className="vts-inline-check">
                    <input
                      type="checkbox"
                      checked={state.aisTrackSpeedColor}
                      onChange={(e) => vtsStore.setAisTrackSpeedColor(e.target.checked)}
                    />
                    <span>航速着色</span>
                  </label>
                </div>
              </div>
            )}

            {/* 数据集全周期档案摘要 */}
            {detail.summary && (
              <div className="vts-subcard">
                <div className="vts-section-head">
                  <span>数据集档案概览</span>
                  <span className="vts-mono">{detail.summary.total_points?.toLocaleString()} 点</span>
                </div>
                <div className="vts-muted-line vts-mono">
                  首见：{detail.summary.first_seen?.slice(0, 16)} UTC
                </div>
                <div className="vts-muted-line vts-mono">
                  末见：{detail.summary.last_seen?.slice(0, 16)} UTC
                </div>
              </div>
            )}
          </>
        )}
      </section>
    );
  }

  // ---------- 子视图 B：HiFleet 视野船舶搜索、筛选与分页列表 ----------
  const snap = state.aisSnapshot;
  const filters = state.aisFilters;
  const activeFilterCount = countActiveFilters(filters);
  const shipTypes = state.aisMeta?.ship_types || [];
  const allStatuses = state.aisMeta?.statuses || [];
  const visibleStatuses = showAllStatuses
    ? allStatuses
    : Array.from(new Set([...allStatuses.slice(0, 8), ...filters.statuses]));

  const toggleShipType = (t: string) => {
    const next = filters.shipTypes.includes(t)
      ? filters.shipTypes.filter((x) => x !== t)
      : [...filters.shipTypes, t];
    vtsStore.setAisFilters({ shipTypes: next });
  };

  const toggleStatus = (st: string) => {
    const next = filters.statuses.includes(st)
      ? filters.statuses.filter((x) => x !== st)
      : [...filters.statuses, st];
    vtsStore.setAisFilters({ statuses: next });
  };

  return (
    <section className="vts-section">
      {/* MMSI 精准定位 + 筛选开关 */}
      <div className="vts-search-inline">
        <input
          type="text"
          className="vts-mono"
          placeholder="输入 MMSI 查看船舶档案与轨迹…"
          value={mmsiInput}
          onChange={(e) => setMmsiInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && mmsiInput.trim()) {
              void vtsStore.selectVessel(mmsiInput.trim(), { flyIfPresent: true, openPanel: true });
            }
          }}
        />
        <button
          type="button"
          className="vts-btn-primary sm"
          disabled={!mmsiInput.trim()}
          onClick={() => void vtsStore.selectVessel(mmsiInput.trim(), { flyIfPresent: true, openPanel: true })}
        >
          定位
        </button>
      </div>

      {/* 起止时间范围选择器（UTC，与底部 GFW 时间轴双向同步） */}
      <div className="vts-time-card">
        <div className="vts-section-head">
          <span className="vts-time-card-label">
            <span className="vts-hist-tag">时间范围</span>
            <span>起点 / 终点 (UTC)</span>
          </span>
          <button
            type="button"
            className="vts-mini-link"
            onClick={() => vtsStore.openBottomTray('timeline')}
          >
            打开时间轴
          </button>
        </div>

        <div className="vts-input-group">
          <span>起点</span>
          <UtcDateTimePicker
            value={state.aisWindowStart}
            min={minTimeUtc}
            max={maxTimeUtc}
            disabled={state.aisSnapshotLoading}
            label="选择起始时间 (UTC)"
            onChange={applyRangeStart}
          />
        </div>

        <div className="vts-input-group">
          <span>终点</span>
          <UtcDateTimePicker
            value={state.aisWindowEnd}
            min={minTimeUtc}
            max={maxTimeUtc}
            disabled={state.aisSnapshotLoading}
            label="选择结束时间 (UTC)"
            onChange={applyRangeEnd}
          />
        </div>

        {state.aisMeta?.time_range && (
          <div className="vts-time-range-hint vts-mono">
            范围：{state.aisMeta.time_range.min_time.slice(0, 16)} ~ {state.aisMeta.time_range.max_time.slice(0, 16)} UTC
          </div>
        )}
      </div>

      {/* 历史时刻摘要条 + 快速定位海域（仅移动视野，不限制筛选） */}
      <div className="vts-ais-kpi-strip">
        <div>
          <small>当前视野在场</small>
          <b className="vts-mono">{snap ? snap.total_in_view.toLocaleString() : '-'} 艘</b>
        </div>
        <div>
          <small>全海域在场</small>
          <b className="vts-mono">{snap ? snap.total_sea_wide.toLocaleString() : '-'} 艘</b>
        </div>
        <div>
          <small>呈现模式</small>
          <b>{snap ? (snap.render_mode === 'clusters' ? '网格聚合' : '独立船位') : '-'}</b>
        </div>
      </div>

      <div className="vts-toolbar-row">
        <button
          type="button"
          className={filtersOpen || activeFilterCount > 0 ? 'vts-chip-btn primary' : 'vts-chip-btn'}
          onClick={() => setFiltersOpen((v) => !v)}
        >
          <Icon name="filter" />
          <span>多维筛选{activeFilterCount > 0 ? ` (${activeFilterCount})` : ''}</span>
        </button>
        {activeFilterCount > 0 && (
          <button type="button" className="vts-mini-link danger" onClick={() => vtsStore.resetAisFilters()}>
            重置
          </button>
        )}
        <select
          className="vts-compact-select"
          aria-label="快速跳转参考海域"
          value=""
          onChange={(e) => {
            if (e.target.value === '__ALL__') vtsStore.flyToAisCoverage();
            else if (e.target.value) vtsStore.flyToPortPreset(e.target.value);
          }}
        >
          <option value="">快速跳转海域…</option>
          <option value="__ALL__">全 AIS 覆盖海域（台湾海峡周边）</option>
          {state.aisPorts.map((p) => (
            <option key={p.code} value={p.code}>
              {p.label}
            </option>
          ))}
        </select>
      </div>

      {/* 可折叠多条件筛选区（地图、聚合计数与列表严格同口径） */}
      {filtersOpen && (
        <div className="vts-filter-box">
          <div className="vts-filter-group">
            <small>船型筛选</small>
            <div className="vts-filter-chips">
              {shipTypes.map((cls) => {
                const active = filters.shipTypes.includes(cls);
                const cnt = snap?.ship_type_counts?.[cls];
                return (
                  <button
                    key={cls}
                    type="button"
                    className={active ? 'vts-filter-chip active' : 'vts-filter-chip'}
                    onClick={() => toggleShipType(cls)}
                  >
                    <i style={{ background: shipColor(cls) }} />
                    <span>{shipLabel(cls)}</span>
                    {cnt != null && <em className="vts-mono">{cnt}</em>}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="vts-filter-group">
            <div className="vts-section-head">
              <small>航行状态（共 {allStatuses.length} 种）</small>
              {allStatuses.length > 8 && (
                <button
                  type="button"
                  className="vts-mini-link"
                  onClick={() => setShowAllStatuses((v) => !v)}
                >
                  {showAllStatuses ? '收起' : `展开全部 (${allStatuses.length})`}
                </button>
              )}
            </div>
            <div className="vts-filter-chips">
              {visibleStatuses.map((st) => {
                const active = filters.statuses.includes(st);
                return (
                  <button
                    key={st}
                    type="button"
                    className={active ? 'vts-filter-chip active' : 'vts-filter-chip'}
                    onClick={() => toggleStatus(st)}
                  >
                    <span>{st}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="vts-grid-2">
            <label className="vts-input-group">
              <span>最低航速 (kn)</span>
              <input
                type="number"
                step="0.5"
                min="0"
                placeholder="如 1"
                value={filters.minSpeed}
                onChange={(e) => vtsStore.setAisFilters({ minSpeed: e.target.value })}
              />
            </label>
            <label className="vts-input-group">
              <span>最高航速 (kn)</span>
              <input
                type="number"
                step="0.5"
                min="0"
                placeholder="如 25"
                value={filters.maxSpeed}
                onChange={(e) => vtsStore.setAisFilters({ maxSpeed: e.target.value })}
              />
            </label>
          </div>

          <div className="vts-grid-2">
            <label className="vts-input-group">
              <span>最小吃水 (m)</span>
              <input
                type="number"
                step="0.5"
                min="0"
                placeholder="如 5"
                value={filters.minDraught}
                onChange={(e) => vtsStore.setAisFilters({ minDraught: e.target.value })}
              />
            </label>
            <label className="vts-input-group">
              <span>最大吃水 (m)</span>
              <input
                type="number"
                step="0.5"
                min="0"
                placeholder="如 18"
                value={filters.maxDraught}
                onChange={(e) => vtsStore.setAisFilters({ maxDraught: e.target.value })}
              />
            </label>
          </div>

          <div className="vts-filter-foot">
            <label className="vts-inline-check">
              <input
                type="checkbox"
                checked={filters.includeMissingDraught}
                onChange={(e) => vtsStore.setAisFilters({ includeMissingDraught: e.target.checked })}
              />
              <span>吃水筛选时包含缺失船{snap ? ` (${snap.missing_draught_in_view})` : ''}</span>
            </label>
            <div className="vts-grid-2">
              <label className="vts-input-group">
                <span>报位有效窗</span>
                <select
                  value={state.aisMaxAgeMin}
                  onChange={(e) => vtsStore.setAisMaxAgeMin(Number(e.target.value))}
                >
                  <option value={10}>前 10 分钟</option>
                  <option value={15}>前 15 分钟</option>
                  <option value={30}>前 30 分钟</option>
                  <option value={60}>前 60 分钟</option>
                </select>
              </label>
              <label className="vts-input-group">
                <span>列表排序</span>
                <select
                  value={filters.sortBy}
                  onChange={(e) => vtsStore.setAisFilters({ sortBy: e.target.value as AisSortBy })}
                >
                  <option value="speed_desc">航速由高到低</option>
                  <option value="draught_desc">吃水由深到浅</option>
                  <option value="age_asc">报位最新优先</option>
                  <option value="mmsi_asc">MMSI 升序</option>
                </select>
              </label>
            </div>
          </div>
        </div>
      )}

      {/* 严格区分：查询失败 / 超出数据覆盖区 / 零匹配结果 */}
      {state.aisMetaError && (
        <div className="vts-banner error">
          <div className="vts-banner-row">
            <strong>AIS 服务初始化失败</strong>
            <button type="button" className="vts-chip-btn" onClick={() => void vtsStore.initAisWorkspace()}>
              重试
            </button>
          </div>
          <div className="vts-banner-sub">{state.aisMetaError}</div>
        </div>
      )}

      {state.aisSnapshotError && (
        <div className="vts-banner error">
          <div className="vts-banner-row">
            <strong>船位快照查询失败</strong>
            <button type="button" className="vts-chip-btn" onClick={() => void vtsStore.fetchAisSnapshot()}>
              重试
            </button>
          </div>
          <div className="vts-banner-sub">{state.aisSnapshotError}</div>
        </div>
      )}

      {snap && snap.coverage_status === 'outside_coverage' && (
        <div className="vts-banner warn">
          <div className="vts-banner-row">
            <strong>当前视野不在历史 AIS 覆盖区内</strong>
            <button type="button" className="vts-chip-btn primary" onClick={() => vtsStore.flyToAisCoverage()}>
              定位至有数据海域
            </button>
          </div>
          <div className="vts-banner-sub">
            历史 AIS 覆盖台湾海峡及东海/南海周边（114.2°E–133.7°E, 12.2°N–28.1°N）。
          </div>
        </div>
      )}

      {snap && snap.coverage_status === 'covered' && snap.total_in_view === 0 && !state.aisSnapshotLoading && (
        <div className="vts-empty-state">
          <p>{activeFilterCount > 0 ? '当前筛选条件在视野内无匹配船舶' : '当前视野在此时刻暂无船舶报位'}</p>
          <div className="vts-empty-actions">
            {activeFilterCount > 0 && (
              <button type="button" className="vts-chip-btn primary" onClick={() => vtsStore.resetAisFilters()}>
                重置筛选条件
              </button>
            )}
            <button type="button" className="vts-chip-btn" onClick={() => vtsStore.flyToAisCoverage()}>
              查看全覆盖海域
            </button>
          </div>
        </div>
      )}

      {/* 视野船舶列表 + 真分页 */}
      {snap && snap.list_items.length > 0 && (
        <>
          <div className="vts-section-head">
            <span>视野内船舶列表（当前时刻快照）</span>
            <button
              type="button"
              className="vts-mini-link"
              onClick={() =>
                onAskNow(
                  `请分析当前视野（${state.aisAtTime} UTC，视野内共 ${snap.total_in_view} 艘在场船舶）的船型分布与交通态势重点。`,
                  {
                    type: 'ais_area',
                    label: `视野态势 · ${snap.total_in_view} 艘`,
                    payload: {
                      at_time: snap.at_time,
                      bbox: snap.bbox,
                      total_in_view: snap.total_in_view,
                      ship_type_counts: snap.ship_type_counts,
                    },
                  },
                )
              }
            >
              AI 解读当前视野
            </button>
          </div>

          <div className="vts-vessel-list">
            {snap.list_items.map((v) => {
              const mmsiStr = String(v.mmsi);
              const isPinned = state.pinnedVessels.some((p) => p.mmsi === mmsiStr);
              return (
                <button
                  key={mmsiStr}
                  type="button"
                  className="vts-vessel-row-v2"
                  onClick={() =>
                    void vtsStore.selectVessel(mmsiStr, {
                      flyIfPresent: true,
                      openPanel: true,
                      returnContext: { panel: 'vessels', page: snap.page },
                    })
                  }
                >
                  <div className="vts-vr-top">
                    <span className="vts-vr-title">
                      <i className="vts-swatch-dot" style={{ background: shipColor(v.ship_class) }} />
                      <strong className="vts-mono">{mmsiStr}</strong>
                      {isPinned && <span className="vts-mini-pin-tag">已固定</span>}
                    </span>
                    <span className="vts-vr-speed vts-mono">
                      {fmtFixed(v.speed, 1, ' kn')}
                    </span>
                  </div>
                  <div className="vts-vr-sub">
                    <span>{shipLabel(v.ship_class)}</span>
                    <span>{v.status || '未知状态'}</span>
                    <span className="vts-mono">
                      {v.course != null ? `${Math.round(v.course)}°` : '-'}
                      {v.draught != null ? ` · ${fmtFixed(v.draught, 1, 'm')}` : ''}
                    </span>
                  </div>
                </button>
              );
            })}
          </div>

          <div className="vts-pager">
            <span className="vts-mono">
              第 {snap.page} / {snap.total_pages} 页 · 共 {snap.total_in_view} 艘
            </span>
            <div className="vts-pager-controls">
              <button
                type="button"
                className="vts-chip-btn"
                disabled={snap.page <= 1 || state.aisSnapshotLoading}
                onClick={() => vtsStore.setAisListPage(snap.page - 1)}
              >
                上一页
              </button>
              <button
                type="button"
                className="vts-chip-btn"
                disabled={snap.page >= snap.total_pages || state.aisSnapshotLoading}
                onClick={() => vtsStore.setAisListPage(snap.page + 1)}
              >
                下一页
              </button>
            </div>
          </div>
        </>
      )}
    </section>
  );
}

// =========================================================================
// 2. 区域与空间分析面板：C07-C09/C12 自定义区域（矩形/圆形/多边形 + 保存海域 + 趋势） & C01-C06 固定空间统计网格
// =========================================================================
const SPATIAL_METRICS: SpatialGridMetric[] = ['density', 'activity_hours', 'distance_nm', 'mean_speed'];
const GRID_STEP_OPTIONS = [0.05, 0.1, 0.25, 0.5] as const;
const CIRCLE_RADIUS_PRESETS = [15, 30, 60, 100] as const;

export function AreaAnalysisPanel({ state, onAskNow }: PanelProps) {
  const [areaNameInput, setAreaNameInput] = useState('');
  const rect = state.analysisRect;
  const subTab = state.areaSubTab;
  const drawingRect = state.clickMode === 'draw_analysis_rect';
  const drawingCircle = state.clickMode === 'draw_analysis_circle';
  const drawingPoly = state.clickMode === 'draw_analysis_poly';

  const gridData = state.spatialGridData;
  const activeMetricMeta = SPATIAL_METRIC_META[state.spatialGridMetric];
  const shipClassesAll = Array.from(
    new Set([...(state.aisMeta?.ship_types || ['Container', 'Tanker', 'Bulk', 'Gas_Carrier', 'General_Cargo']), 'Unknown']),
  );

  function toggleGridShipType(cls: string) {
    const cur = state.aisFilters.shipTypes;
    const next = cur.includes(cls) ? cur.filter((x) => x !== cls) : [...cur, cls];
    vtsStore.setAisFilters({ shipTypes: next });
  }

  function shapeLabel(shape: 'rectangle' | 'circle' | 'polygon') {
    if (shape === 'circle') return '圆形';
    if (shape === 'polygon') return '多边形';
    return '矩形';
  }

  return (
    <section className="vts-section">
      {/* 顶层四页签切换：区域与进出 / 密度网格 / 时空对比 / 方案存档 */}
      <div className="vts-segmented cols-4" role="tablist" aria-label="空间分析模式">
        <button
          type="button"
          role="tab"
          aria-selected={subTab === 'custom'}
          className={subTab === 'custom' ? 'active' : ''}
          onClick={() => vtsStore.setAreaSubTab('custom')}
        >
          区域进出
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={subTab === 'grid'}
          className={subTab === 'grid' ? 'active' : ''}
          onClick={() => vtsStore.setAreaSubTab('grid')}
        >
          密度网格{state.spatialGridVisible ? '●' : ''}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={subTab === 'compare'}
          className={subTab === 'compare' ? 'active' : ''}
          onClick={() => vtsStore.setAreaSubTab('compare')}
        >
          时空对比{state.deltaLayerVisible ? '●' : ''}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={subTab === 'saved'}
          className={subTab === 'saved' ? 'active' : ''}
          onClick={() => vtsStore.setAreaSubTab('saved')}
        >
          存档({state.savedAnalyses.length})
        </button>
      </div>

      {/* ============================ 子页签 1：自定义研究区域 (C07-C09, C12) ============================ */}
      {subTab === 'custom' && (
        <>
          <div className="vts-section-head">
            <span>选择绘制方式（矩形 / 圆形 / 多边形）</span>
            {rect && (
              <button type="button" className="vts-mini-link danger" onClick={() => vtsStore.clearAnalysisRect()}>
                清除选区
              </button>
            )}
          </div>

          <div className="vts-area-mode-grid cols-3">
            <button
              type="button"
              className={drawingRect ? 'vts-area-mode-card active' : 'vts-area-mode-card'}
              onClick={() => (drawingRect ? vtsStore.cancelInteractionMode() : vtsStore.startAnalysisRectDraw())}
            >
              <strong>▭ 矩形</strong>
              <small>{drawingRect ? '点两对角点…' : '两点框选'}</small>
            </button>

            <button
              type="button"
              className={drawingCircle ? 'vts-area-mode-card active' : 'vts-area-mode-card'}
              onClick={() => (drawingCircle ? vtsStore.cancelInteractionMode() : vtsStore.startAnalysisCircleDraw())}
            >
              <strong>◯ 圆形</strong>
              <small>{drawingCircle ? '点圆心定位…' : `半径 ${state.analysisCircleRadiusNm}nm`}</small>
            </button>

            <button
              type="button"
              className={drawingPoly ? 'vts-area-mode-card active' : 'vts-area-mode-card'}
              onClick={() => (drawingPoly ? vtsStore.cancelInteractionMode() : vtsStore.startAnalysisPolyDraw())}
            >
              <strong>⬠ 多边形</strong>
              <small>{drawingPoly ? `已选 ${state.draftAnalysisPoly.length} 点` : '逐点闭合'}</small>
            </button>
          </div>

          {(drawingCircle || rect?.shape === 'circle') && (
            <div className="vts-subcard compact">
              <div className="vts-section-head">
                <span>圆形半径设置 (海里 nm)</span>
                <span className="vts-muted-line">Haversine 精确测距</span>
              </div>
              <div className="vts-circle-radius-row">
                <input
                  type="number"
                  min={1}
                  max={500}
                  step={1}
                  value={state.analysisCircleRadiusNm}
                  onChange={(e) => vtsStore.setAnalysisCircleRadiusNm(e.target.value)}
                  aria-label="圆形选区半径海里"
                />
                <div className="vts-preset-pills">
                  {CIRCLE_RADIUS_PRESETS.map((r) => (
                    <button
                      key={r}
                      type="button"
                      className={Number(state.analysisCircleRadiusNm) === r ? 'vts-pill-mini active' : 'vts-pill-mini'}
                      onClick={() => {
                        vtsStore.setAnalysisCircleRadiusNm(String(r));
                        if (rect?.shape === 'circle' && rect.circle) {
                          vtsStore.setAnalysisCircle(rect.circle.lat, rect.circle.lon, r);
                        }
                      }}
                    >
                      {r}nm
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {drawingPoly && (
            <div className="vts-banner info">
              <span>多边形已选 {state.draftAnalysisPoly.length} 个顶点</span>
              <div className="vts-banner-btns">
                <button
                  type="button"
                  className="vts-chip-btn"
                  disabled={state.draftAnalysisPoly.length === 0}
                  onClick={() => vtsStore.undoAnalysisPolyVertex()}
                >
                  撤销
                </button>
                <button
                  type="button"
                  className="vts-chip-btn primary"
                  disabled={state.draftAnalysisPoly.length < 3}
                  onClick={() => vtsStore.finishAnalysisPolyDraw()}
                >
                  闭合查询
                </button>
              </div>
            </div>
          )}

          {/* C08: 已保存研究海域管理 */}
          <div className="vts-subcard compact">
            <div className="vts-section-head">
              <span>已保存研究海域 ({state.savedStudyAreas.length})</span>
              {!rect && state.savedStudyAreas.length === 0 && (
                <span className="vts-muted-line">绘制后可命名保存</span>
              )}
            </div>
            {rect && (
              <form
                className="vts-inline-form"
                onSubmit={(e) => {
                  e.preventDefault();
                  vtsStore.saveCurrentStudyArea(areaNameInput);
                  setAreaNameInput('');
                }}
              >
                <input
                  type="text"
                  maxLength={32}
                  placeholder="命名当前海域（如 台湾海峡中段）…"
                  value={areaNameInput}
                  onChange={(e) => setAreaNameInput(e.target.value)}
                />
                <button type="submit" className="vts-chip-btn primary">
                  保存
                </button>
              </form>
            )}
            {state.savedStudyAreas.length > 0 && (
              <div className="vts-saved-areas-list">
                {state.savedStudyAreas.map((a) => (
                  <div key={a.id} className="vts-saved-area-row">
                    <button
                      type="button"
                      className="vts-saved-area-load"
                      onClick={() => vtsStore.loadSavedStudyArea(a.id)}
                    >
                      <span className="vts-shape-pill">{shapeLabel(a.shape)}</span>
                      <strong>{a.name}</strong>
                      {a.circle && <small className="vts-mono">R={a.circle.radius_nm}nm</small>}
                    </button>
                    <button
                      type="button"
                      className="vts-icon-btn xs"
                      title="删除已保存海域"
                      onClick={() => vtsStore.deleteSavedStudyArea(a.id)}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          {!rect ? (
            <div className="vts-empty-state">
              <p>请选择上方「矩形 / 圆形 / 多边形」绘制研究海域</p>
              <small>
                研究区域固定于地理坐标（平移/缩放不改变选区），与航线禁航区完全独立；也可直接查看全海域的交通时间趋势或切换至「空间密度网格」。
              </small>
              <div className="vts-empty-actions">
                <button
                  type="button"
                  className="vts-chip-btn primary"
                  onClick={() => void vtsStore.fetchAreaTrend({ openTray: true })}
                >
                  查看全海域时间趋势 (C12)
                </button>
              </div>
            </div>
          ) : (
            <>
              <div className="vts-subcard">
                <div className="vts-section-head">
                  <span>
                    {rect.shape === 'polygon' && rect.polygon
                      ? `多边形选区 · ${rect.polygon.length} 顶点 · ${polygonAreaNm2(rect.polygon).toFixed(1)} nm²`
                      : rect.shape === 'circle' && rect.circle
                        ? `圆形选区 · 半径 ${rect.circle.radius_nm} nm (≈ ${(Math.PI * rect.circle.radius_nm * rect.circle.radius_nm).toFixed(0)} nm²)`
                        : '矩形选区（不随平移变动）'}
                  </span>
                  <button
                    type="button"
                    className="vts-mini-link"
                    onClick={() => vtsStore.flyToBounds(rect.bbox)}
                  >
                    居中查看
                  </button>
                </div>
                <div className="vts-muted-line vts-mono">
                  {rect.shape === 'circle' && rect.circle
                    ? `圆心 ${rect.circle.lat.toFixed(3)}°N, ${rect.circle.lon.toFixed(3)}°E · R=${rect.circle.radius_nm} nm`
                    : `${rect.bbox[1].toFixed(3)}°N ~ ${rect.bbox[3].toFixed(3)}°N · ${rect.bbox[0].toFixed(3)}°E ~ ${rect.bbox[2].toFixed(3)}°E`}
                </div>
                <div className="vts-action-bar">
                  <button
                    type="button"
                    className="vts-chip-btn primary"
                    onClick={() => void vtsStore.generateAreaReport()}
                  >
                    <Icon name="file" />
                    <span>生成报告 (C13)</span>
                  </button>
                  <button
                    type="button"
                    className="vts-chip-btn"
                    onClick={() => void vtsStore.fetchAreaTrend({ openTray: true })}
                  >
                    <Icon name="chartLine" />
                    <span>时间趋势 (C12)</span>
                  </button>
                  <button
                    type="button"
                    className="vts-chip-btn"
                    onClick={() => {
                      vtsStore.setAreaSubTab('grid');
                      void vtsStore.fetchSpatialGrid({ scope: 'area' });
                    }}
                  >
                    区内密度网格
                  </button>
                  <button
                    type="button"
                    className="vts-chip-btn"
                    disabled={(rect.tab === 'moment' ? rect.momentVessels : rect.periodVessels).length === 0}
                    onClick={() =>
                      vtsStore.pinBatchVessels(rect.tab === 'moment' ? rect.momentVessels : rect.periodVessels)
                    }
                  >
                    固定前 3 艘
                  </button>
                  <button
                    type="button"
                    className="vts-chip-btn"
                    onClick={() =>
                      onAskNow(
                        `请分析${shapeLabel(rect.shape)}研究海域（范围 ${rect.bbox[1].toFixed(2)}°N~${rect.bbox[3].toFixed(2)}°N, ${rect.bbox[0].toFixed(2)}°E~${rect.bbox[2].toFixed(2)}°E）在 ${state.aisAtTime} UTC 时刻在场 ${rect.momentTotal} 艘、时段内曾出现 ${rect.periodTotal} 艘船舶的交通密度与监管建议。`,
                        {
                          type: 'ais_area',
                          label: `${shapeLabel(rect.shape)}选区 · 在场${rect.momentTotal}/时段${rect.periodTotal}`,
                          payload: {
                            shape: rect.shape,
                            bbox: rect.bbox,
                            circle: rect.circle,
                            polygon: rect.polygon?.map(([lat, lon]) => [lon, lat]),
                            at_time: state.aisAtTime,
                            moment_total: rect.momentTotal,
                            period_total: rect.periodTotal,
                            time_window: { start: state.aisWindowStart, end: state.aisWindowEnd },
                          },
                        },
                      )
                    }
                  >
                    <Icon name="sparkle" />
                    <span>AI 分析</span>
                  </button>
                </div>
              </div>

              {rect.coverageStatus === 'outside_coverage' && (
                <div className="vts-banner warn">
                  <strong>该研究区域位于历史 AIS 数据覆盖范围之外</strong>
                </div>
              )}

              {rect.error && <div className="vts-banner error">{rect.error}</div>}

              {/* 严格区分：时刻在场 vs 时段内曾出现 */}
              <div className="vts-segmented" role="tablist" aria-label="区域统计口径切换">
                <button
                  type="button"
                  role="tab"
                  aria-selected={rect.tab === 'moment'}
                  className={rect.tab === 'moment' ? 'active' : ''}
                  onClick={() => vtsStore.setAnalysisRectTab('moment')}
                >
                  当前时刻在场 ({rect.momentTotal})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={rect.tab === 'period'}
                  className={rect.tab === 'period' ? 'active' : ''}
                  onClick={() => vtsStore.setAnalysisRectTab('period')}
                >
                  时段内曾出现 ({rect.periodTotal})
                </button>
              </div>

              <div className="vts-muted-line vts-mono">
                {rect.tab === 'moment'
                  ? `时刻口径：${state.aisAtTime.slice(0, 16)} UTC（前 ${state.aisMaxAgeMin}m 有效报位）`
                  : `时段去重口径：${state.aisWindowStart.slice(5, 16)} ~ ${state.aisWindowEnd.slice(5, 16)} UTC`}
              </div>

              {/* C09: 船型构成芯片 */}
              {Object.keys(rect.tab === 'moment' ? rect.momentShipTypeCounts : rect.periodShipTypeCounts).length > 0 && (
                <div className="vts-filter-group">
                  <small>船型分布 (C09)</small>
                  <div className="vts-filter-chips">
                    {Object.entries(rect.tab === 'moment' ? rect.momentShipTypeCounts : rect.periodShipTypeCounts).map(
                      ([cls, cnt]) => (
                        <span key={cls} className="vts-stat-chip">
                          <i style={{ background: shipColor(cls) }} />
                          {shipLabel(cls)} <b className="vts-mono">{cnt}</b>
                        </span>
                      ),
                    )}
                  </div>
                </div>
              )}

              {/* C09: 航行状态构成芯片 */}
              {Object.keys(rect.tab === 'moment' ? rect.momentStatusCounts : rect.periodStatusCounts).length > 0 && (
                <div className="vts-filter-group">
                  <small>航行状态分布 (C09)</small>
                  <div className="vts-filter-chips">
                    {Object.entries(rect.tab === 'moment' ? rect.momentStatusCounts : rect.periodStatusCounts)
                      .slice(0, 8)
                      .map(([st, cnt]) => (
                        <span key={st} className="vts-stat-chip">
                          {st} <b className="vts-mono">{cnt}</b>
                        </span>
                      ))}
                  </div>
                </div>
              )}

              {rect.tab === 'period' && rect.methodology && (
                <div className="vts-method-note">{rect.methodology}</div>
              )}

              {/* Round 3B C10-C11: 区域进出统计与停留时长分析 */}
              <div className="vts-subcard compact">
                <div className="vts-section-head">
                  <strong>进出通过与停留分析 (C10–C11)</strong>
                  <button
                    type="button"
                    className="vts-chip-btn primary"
                    disabled={state.areaFlowDwellLoading}
                    onClick={() => void vtsStore.fetchAreaFlowDwell({ page: 1 })}
                  >
                    {state.areaFlowDwellLoading ? '计算中…' : state.areaFlowDwell ? '刷新' : '计算进出/停留'}
                  </button>
                </div>

                <div className="vts-grid-2">
                  <label className="vts-input-group">
                    <span>停留航速阈值 (kn)</span>
                    <select
                      value={state.areaDwellSpeedKn}
                      onChange={(e) => void vtsStore.fetchAreaFlowDwell({ dwellSpeedKn: Number(e.target.value), page: 1 })}
                    >
                      <option value={0.5}>≤ 0.5 kn (严格停泊)</option>
                      <option value={1.0}>≤ 1.0 kn (标准停留)</option>
                      <option value={2.0}>≤ 2.0 kn (低速徘徊)</option>
                    </select>
                  </label>
                  <label className="vts-input-group">
                    <span>最短停留判定</span>
                    <select
                      value={state.areaMinDwellMinutes}
                      onChange={(e) =>
                        void vtsStore.fetchAreaFlowDwell({ minDwellMinutes: Number(e.target.value), page: 1 })
                      }
                    >
                      <option value={15}>≥ 15 分钟</option>
                      <option value={30}>≥ 30 分钟</option>
                      <option value={60}>≥ 60 分钟</option>
                      <option value={180}>≥ 3 小时</option>
                    </select>
                  </label>
                </div>

                {state.areaFlowDwellError && <div className="vts-banner error">{state.areaFlowDwellError}</div>}

                {state.areaFlowDwell && (
                  <>
                    <div className="vts-ais-kpi-strip" style={{ marginTop: 6 }}>
                      <div>
                        <small>进入 / 离开</small>
                        <b className="vts-mono">
                          {state.areaFlowDwell.flow_summary.total_entries} / {state.areaFlowDwell.flow_summary.total_exits}
                        </b>
                      </div>
                      <div>
                        <small>完整通过</small>
                        <b className="vts-mono">{state.areaFlowDwell.flow_summary.total_transits} 次</b>
                      </div>
                      <div>
                        <small>停留船 / 时长</small>
                        <b className="vts-mono">
                          {state.areaFlowDwell.dwell_summary.dwelling_vessel_count}艘 ·{' '}
                          {state.areaFlowDwell.dwell_summary.total_dwell_hours.toFixed(1)}h
                        </b>
                      </div>
                    </div>

                    <div className="vts-muted-line vts-mono" style={{ marginTop: 4 }}>
                      初在区内 {state.areaFlowDwell.flow_summary.started_inside_vessels} 艘 · 末仍在区内{' '}
                      {state.areaFlowDwell.flow_summary.ended_inside_vessels} 艘 · 均停留{' '}
                      {state.areaFlowDwell.dwell_summary.mean_dwell_hours.toFixed(2)}h / 最长{' '}
                      {state.areaFlowDwell.dwell_summary.max_dwell_hours.toFixed(2)}h
                    </div>

                    <div className="vts-action-bar" style={{ marginTop: 4 }}>
                      <button
                        type="button"
                        className="vts-chip-btn"
                        onClick={() => void vtsStore.exportAreaFlowDwell('all')}
                      >
                        <Icon name="download" />
                        <span>导出全部进出 ({state.areaFlowDwell.flow_summary.total_vessels})</span>
                      </button>
                      <button
                        type="button"
                        className="vts-chip-btn"
                        onClick={() => void vtsStore.exportAreaFlowDwell('dwelling')}
                      >
                        <Icon name="download" />
                        <span>仅导出停留 ({state.areaFlowDwell.dwell_summary.dwelling_vessel_count})</span>
                      </button>
                      <select
                        className="vts-compact-select"
                        aria-label="停留船舶排序"
                        value={state.areaFlowSortBy}
                        onChange={(e) =>
                          void vtsStore.fetchAreaFlowDwell({
                            sortBy: e.target.value as 'dwell_desc' | 'inside_desc' | 'entries_desc',
                            page: 1,
                          })
                        }
                      >
                        <option value="dwell_desc">按停留时长降序</option>
                        <option value="inside_desc">按区内总时长降序</option>
                        <option value="entries_desc">按进入次数降序</option>
                      </select>
                    </div>

                    {state.areaFlowDwell.vessels.length > 0 && (
                      <div className="vts-vessel-list" style={{ marginTop: 5 }}>
                        {state.areaFlowDwell.vessels.slice(0, 6).map((v) => (
                          <button
                            key={v.mmsi}
                            type="button"
                            className="vts-vessel-row-v2"
                            onClick={() =>
                              void vtsStore.selectVessel(v.mmsi, { openPanel: true, loadTrack: true })
                            }
                          >
                            <div className="vts-vr-top">
                              <span className="vts-vr-title">
                                <i className="vts-swatch-dot" style={{ background: shipColor(v.ship_class) }} />
                                <strong className="vts-mono">{v.mmsi}</strong>
                                {v.is_dwelling && <span className="vts-mini-pin-tag">停留</span>}
                              </span>
                              <span className="vts-vr-speed vts-mono">停留 {v.dwell_hours.toFixed(2)} h</span>
                            </div>
                            <div className="vts-vr-sub vts-mono">
                              <span>区内 {v.inside_hours.toFixed(2)}h</span>
                              <span>
                                进{v.entries}/出{v.exits}/过{v.transits}
                              </span>
                              <span>{v.latest_status}</span>
                            </div>
                          </button>
                        ))}
                      </div>
                    )}
                    <div className="vts-method-note">{state.areaFlowDwell.methodology}</div>
                  </>
                )}
              </div>

              {rect.loading ? (
                <div className="vts-empty-state">
                  <p>正在统计研究海域船舶…</p>
                </div>
              ) : rect.tab === 'moment' ? (
                rect.momentVessels.length === 0 ? (
                  <div className="vts-empty-state">
                    <p>当前时刻该{shapeLabel(rect.shape)}区域内无在场船舶</p>
                    <small>可切换至「时段内曾出现」查看该时段经过此海域的船舶。</small>
                  </div>
                ) : (
                  <>
                    <div className="vts-vessel-list">
                      {rect.momentVessels.map((v) => {
                        const mmsiStr = String(v.mmsi);
                        return (
                          <button
                            key={mmsiStr}
                            type="button"
                            className="vts-vessel-row-v2"
                            onClick={() =>
                              void vtsStore.selectVessel(mmsiStr, {
                                flyIfPresent: true,
                                openPanel: true,
                                returnContext: { panel: 'area', page: rect.momentPage, areaTab: 'moment' },
                              })
                            }
                          >
                            <div className="vts-vr-top">
                              <span className="vts-vr-title">
                                <i className="vts-swatch-dot" style={{ background: shipColor(v.ship_class) }} />
                                <strong className="vts-mono">{mmsiStr}</strong>
                              </span>
                              <span className="vts-vr-speed vts-mono">{fmtFixed(v.speed, 1, ' kn')}</span>
                            </div>
                            <div className="vts-vr-sub">
                              <span>{shipLabel(v.ship_class)}</span>
                              <span>{v.status || '未知'}</span>
                              <span className="vts-mono">{formatAgeLabel(v.age_sec)}</span>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                    <div className="vts-pager">
                      <span className="vts-mono">
                        {rect.momentPage} / {rect.momentTotalPages} 页
                      </span>
                      <div className="vts-pager-controls">
                        <button
                          type="button"
                          className="vts-chip-btn"
                          disabled={rect.momentPage <= 1}
                          onClick={() => vtsStore.setAnalysisRectPage(rect.momentPage - 1)}
                        >
                          上一页
                        </button>
                        <button
                          type="button"
                          className="vts-chip-btn"
                          disabled={rect.momentPage >= rect.momentTotalPages}
                          onClick={() => vtsStore.setAnalysisRectPage(rect.momentPage + 1)}
                        >
                          下一页
                        </button>
                      </div>
                    </div>
                  </>
                )
              ) : rect.periodVessels.length === 0 ? (
                <div className="vts-empty-state">
                  <p>所选 UTC 时段内该{shapeLabel(rect.shape)}区域无船舶记录</p>
                </div>
              ) : (
                <>
                  <div className="vts-vessel-list">
                    {rect.periodVessels.map((v) => {
                      const mmsiStr = String(v.mmsi);
                      return (
                        <button
                          key={mmsiStr}
                          type="button"
                          className="vts-vessel-row-v2"
                          onClick={() =>
                            void vtsStore.selectVessel(mmsiStr, {
                              flyIfPresent: false,
                              openPanel: true,
                              loadTrack: true,
                              returnContext: { panel: 'area', page: rect.periodPage, areaTab: 'period' },
                            })
                          }
                        >
                          <div className="vts-vr-top">
                            <span className="vts-vr-title">
                              <i className="vts-swatch-dot" style={{ background: shipColor(v.ship_class) }} />
                              <strong className="vts-mono">{mmsiStr}</strong>
                            </span>
                            <span className="vts-vr-speed vts-mono">{v.point_count} 点</span>
                          </div>
                          <div className="vts-vr-sub">
                            <span>{shipLabel(v.ship_class)}</span>
                            <span className="vts-mono">末见 {formatUtcShort(v.last_seen)}</span>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                  <div className="vts-pager">
                    <span className="vts-mono">
                      {rect.periodPage} / {rect.periodTotalPages} 页
                    </span>
                    <div className="vts-pager-controls">
                      <button
                        type="button"
                        className="vts-chip-btn"
                        disabled={rect.periodPage <= 1}
                        onClick={() => vtsStore.setAnalysisRectPage(rect.periodPage - 1)}
                      >
                        上一页
                      </button>
                      <button
                        type="button"
                        className="vts-chip-btn"
                        disabled={rect.periodPage >= rect.periodTotalPages}
                        onClick={() => vtsStore.setAnalysisRectPage(rect.periodPage + 1)}
                      >
                        下一页
                      </button>
                    </div>
                  </div>
                </>
              )}
            </>
          )}
        </>
      )}

      {/* ============================ 子页签 2：固定空间统计网格 (C01-C06) ============================ */}
      {subTab === 'grid' && (
        <>
          <div className="vts-subcard compact">
            <div className="vts-section-head">
              <label className="vts-inline-check">
                <input
                  type="checkbox"
                  checked={state.spatialGridVisible}
                  onChange={(e) => vtsStore.setSpatialGridVisible(e.target.checked)}
                />
                <strong>叠加固定空间统计网格 (GFW)</strong>
              </label>
              <button
                type="button"
                className="vts-chip-btn primary"
                disabled={state.spatialGridLoading}
                onClick={() => void vtsStore.fetchSpatialGrid()}
              >
                {state.spatialGridLoading ? '计算中…' : '计算/刷新'}
              </button>
            </div>
            <div className="vts-muted-line vts-mono">
              UTC 窗：{state.aisWindowStart.slice(5, 16)} ~ {state.aisWindowEnd.slice(5, 16)} · 断线 ≤ {state.aisGapMinutes}m
            </div>

            {/* C01-C04 指标切换 */}
            <div className="vts-grid-metric-tabs">
              {SPATIAL_METRICS.map((m) => (
                <button
                  key={m}
                  type="button"
                  className={state.spatialGridMetric === m ? 'vts-chip-btn primary' : 'vts-chip-btn'}
                  onClick={() => vtsStore.setSpatialGridMetric(m)}
                >
                  {SPATIAL_METRIC_META[m].short}
                </button>
              ))}
            </div>

            {/* 网格步长与统计范围 */}
            <div className="vts-grid-2">
              <label className="vts-input-group">
                <span>固定网格步长</span>
                <select
                  value={state.spatialGridCellDeg}
                  onChange={(e) => vtsStore.setSpatialGridCellDeg(Number(e.target.value))}
                >
                  {GRID_STEP_OPTIONS.map((deg) => (
                    <option key={deg} value={deg}>
                      {deg}° (约 {(deg * 60).toFixed(0)} nm)
                    </option>
                  ))}
                </select>
              </label>
              <label className="vts-input-group">
                <span>统计海域范围</span>
                <select
                  value={state.spatialGridScope}
                  onChange={(e) => vtsStore.setSpatialGridScope(e.target.value as SpatialGridScope)}
                >
                  <option value="all">全 AIS 覆盖海域</option>
                  <option value="viewport">当前地图视野</option>
                  <option value="area" disabled={!rect}>
                    当前研究区{rect ? ` (${shapeLabel(rect.shape)})` : ' (未绘制)'}
                  </option>
                </select>
              </label>
            </div>

            {/* C05 船型空间分布筛选（含未知船型） */}
            <div className="vts-filter-group">
              <div className="vts-section-head">
                <small>船型筛选 (C05 · 同步全局口径)</small>
                {state.aisFilters.shipTypes.length > 0 && (
                  <button
                    type="button"
                    className="vts-mini-link danger"
                    onClick={() => vtsStore.setAisFilters({ shipTypes: [] })}
                  >
                    全部船型
                  </button>
                )}
              </div>
              <div className="vts-filter-chips">
                {shipClassesAll.map((cls) => {
                  const active = state.aisFilters.shipTypes.includes(cls);
                  return (
                    <button
                      key={cls}
                      type="button"
                      className={active ? 'vts-filter-chip active' : 'vts-filter-chip'}
                      onClick={() => toggleGridShipType(cls)}
                    >
                      <i style={{ background: shipColor(cls) }} />
                      <span>{shipLabel(cls)}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {state.spatialGridError && <div className="vts-banner error">{state.spatialGridError}</div>}

          {!gridData && !state.spatialGridLoading && (
            <div className="vts-empty-state">
              <p>开启上方开关或点击「计算/刷新」生成固定网格空间热力图</p>
              <small>
                支持去重船数 (C01)、跨格守恒船时 (C02)、跨格分段航程 (C03)、时间加权平均航速 (C04) 及点击网格下钻船舶清单 (C06)。
              </small>
            </div>
          )}

          {gridData && (
            <>
              <div className="vts-ais-kpi-strip">
                <div>
                  <small>去重总船数</small>
                  <b className="vts-mono">{gridData.totals.total_vessels.toLocaleString()}</b>
                </div>
                <div>
                  <small>累计活动船时</small>
                  <b className="vts-mono">{gridData.totals.total_activity_hours.toFixed(1)} h</b>
                </div>
                <div>
                  <small>累计分段航程</small>
                  <b className="vts-mono">{gridData.totals.total_distance_nm.toFixed(0)} nm</b>
                </div>
              </div>

              <div className="vts-action-bar">
                <button
                  type="button"
                  className="vts-chip-btn"
                  onClick={() => exportSpatialGridGeoJson(gridData)}
                >
                  <Icon name="download" />
                  <span>导出网格 GeoJSON (C20)</span>
                </button>
                <button
                  type="button"
                  className="vts-chip-btn"
                  onClick={() => exportSpatialGridCsv(gridData)}
                >
                  导出 CSV
                </button>
              </div>

              {/* 网格图例与透明口径说明 */}
              <div className="vts-subcard compact">
                <div className="vts-section-head">
                  <span>{activeMetricMeta.label}色标 ({gridData.totals.total_cells} 有效网格)</span>
                  <span className="vts-muted-line vts-mono">
                    P95: {gridData.value_stats.p95 ?? '-'} {activeMetricMeta.unit}
                  </span>
                </div>
                <div className="vts-grid-legend-strip">
                  {getSpatialLegendStops(
                    state.spatialGridMetric,
                    gridData.value_stats.p95 ?? gridData.value_stats.max ?? 10,
                  ).map((s) => (
                    <span key={s.label} className="vts-legend-item vts-mono">
                      <i className="sw" style={{ background: s.color }} />
                      {s.label}
                    </span>
                  ))}
                </div>
                <div className="vts-method-note">
                  {gridData.methodology[state.spatialGridMetric] || gridData.methodology.grid}
                  {gridData.totals.excluded_gap_count > 0 && (
                    <> · 已排除 {gridData.totals.excluded_gap_count} 段长缺报（共 {gridData.totals.excluded_gap_hours.toFixed(1)} h）</>
                  )}
                </div>
              </div>

              {/* C06: 点击网格后的明细卡片（与 C01 100% 同口径） */}
              {state.selectedGridCell ? (
                <div className="vts-subcard">
                  <div className="vts-section-head">
                    <strong>
                      网格详情 ({state.selectedGridCell.gx}, {state.selectedGridCell.gy})
                    </strong>
                    <button
                      type="button"
                      className="vts-mini-link"
                      onClick={() => vtsStore.clearSelectedGridCell()}
                    >
                      返回热点列表
                    </button>
                  </div>

                  {state.gridCellLoading ? (
                    <div className="vts-muted-line">正在加载网格船舶明细…</div>
                  ) : state.gridCellError ? (
                    <div className="vts-banner error">{state.gridCellError}</div>
                  ) : state.gridCellDetail ? (
                    <>
                      <div className="vts-muted-line vts-mono">
                        {state.gridCellDetail.cell.bbox[1].toFixed(2)}°N~{state.gridCellDetail.cell.bbox[3].toFixed(2)}°N ·{' '}
                        {state.gridCellDetail.cell.bbox[0].toFixed(2)}°E~{state.gridCellDetail.cell.bbox[2].toFixed(2)}°E
                      </div>
                      <div className="vts-grid-cell-kpis vts-mono">
                        <div>
                          <small>去重船数</small>
                          <b>{state.gridCellDetail.cell.vessel_count} 艘</b>
                        </div>
                        <div>
                          <small>活动船时</small>
                          <b>{state.gridCellDetail.cell.activity_hours.toFixed(2)} h</b>
                        </div>
                        <div>
                          <small>分段航程</small>
                          <b>{state.gridCellDetail.cell.distance_nm.toFixed(1)} nm</b>
                        </div>
                        <div>
                          <small>时间加权均速</small>
                          <b>
                            {fmtFixed(state.gridCellDetail.cell.mean_speed_kn, 1, ' kn')}
                            <em> ({state.gridCellDetail.cell.speed_sample_count}段)</em>
                          </b>
                        </div>
                      </div>

                      {Object.keys(state.gridCellDetail.cell.ship_type_counts || {}).length > 0 && (
                        <div className="vts-filter-chips">
                          {Object.entries(state.gridCellDetail.cell.ship_type_counts).map(([cls, cnt]) => (
                            <span key={cls} className="vts-stat-chip">
                              <i style={{ background: shipColor(cls) }} />
                              {shipLabel(cls)} <b className="vts-mono">{cnt}</b>
                            </span>
                          ))}
                        </div>
                      )}

                      <div className="vts-vessel-list">
                        {state.gridCellDetail.vessels.map((v) => (
                          <button
                            key={v.mmsi}
                            type="button"
                            className="vts-vessel-row-v2"
                            onClick={() =>
                              void vtsStore.selectVessel(v.mmsi, {
                                flyIfPresent: false,
                                openPanel: true,
                                loadTrack: true,
                                returnContext: { panel: 'area', page: 1 },
                              })
                            }
                          >
                            <div className="vts-vr-top">
                              <span className="vts-vr-title">
                                <i className="vts-swatch-dot" style={{ background: shipColor(v.ship_class) }} />
                                <strong className="vts-mono">{v.mmsi}</strong>
                              </span>
                              <span className="vts-vr-speed vts-mono">{v.activity_hours.toFixed(2)} h</span>
                            </div>
                            <div className="vts-vr-sub vts-mono">
                              <span>{shipLabel(v.ship_class)}</span>
                              <span>{v.distance_nm.toFixed(1)} nm</span>
                              <span>{fmtFixed(v.mean_speed_kn, 1, ' kn')}</span>
                            </div>
                          </button>
                        ))}
                      </div>

                      {state.gridCellDetail.total_pages > 1 && (
                        <div className="vts-pager">
                          <span className="vts-mono">
                            {state.gridCellDetail.page} / {state.gridCellDetail.total_pages} 页 · 共 {state.gridCellDetail.total_vessels} 艘
                          </span>
                          <div className="vts-pager-controls">
                            <button
                              type="button"
                              className="vts-chip-btn"
                              disabled={state.gridCellDetail.page <= 1}
                              onClick={() =>
                                void vtsStore.selectSpatialGridCell(
                                  state.selectedGridCell!.gx,
                                  state.selectedGridCell!.gy,
                                  state.gridCellDetail!.page - 1,
                                )
                              }
                            >
                              上一页
                            </button>
                            <button
                              type="button"
                              className="vts-chip-btn"
                              disabled={state.gridCellDetail.page >= state.gridCellDetail.total_pages}
                              onClick={() =>
                                void vtsStore.selectSpatialGridCell(
                                  state.selectedGridCell!.gx,
                                  state.selectedGridCell!.gy,
                                  state.gridCellDetail!.page + 1,
                                )
                              }
                            >
                              下一页
                            </button>
                          </div>
                        </div>
                      )}
                    </>
                  ) : null}
                </div>
              ) : (
                <>
                  <div className="vts-section-head">
                    <span>热点网格 Top 10（按{activeMetricMeta.short}排序 · 点击地图网格亦可查船）</span>
                  </div>
                  <div className="vts-vessel-list">
                    {gridData.cells.slice(0, 10).map((c) => (
                      <button
                        key={c.cell_id}
                        type="button"
                        className="vts-vessel-row-v2"
                        onClick={() =>
                          void vtsStore.selectSpatialGridCell(c.gx, c.gy, 1, { openPanel: true, flyToCell: true })
                        }
                      >
                        <div className="vts-vr-top">
                          <span className="vts-vr-title vts-mono">
                            <i className="vts-swatch-dot" style={{ background: shipColor(c.dominant_ship_class) }} />
                            <strong>
                              {c.center_lat.toFixed(2)}°N, {c.center_lon.toFixed(2)}°E
                            </strong>
                          </span>
                          <span className="vts-vr-speed vts-mono">
                            {state.spatialGridMetric === 'density'
                              ? `${c.vessel_count} 艘`
                              : state.spatialGridMetric === 'activity_hours'
                                ? `${c.activity_hours.toFixed(1)} h`
                                : state.spatialGridMetric === 'distance_nm'
                                  ? `${c.distance_nm.toFixed(1)} nm`
                                  : fmtFixed(c.mean_speed_kn, 1, ' kn')}
                          </span>
                        </div>
                        <div className="vts-vr-sub vts-mono">
                          <span>{c.vessel_count} 艘</span>
                          <span>{c.activity_hours.toFixed(1)} h</span>
                          <span>{c.distance_nm.toFixed(1)} nm</span>
                          <span>{fmtFixed(c.mean_speed_kn, 1, ' kn')}</span>
                        </div>
                      </button>
                    ))}
                  </div>
                </>
              )}
            </>
          )}
        </>
      )}

      {/* ============================ 子页签 3：时空对比分析 (C14-C18) ============================ */}
      {subTab === 'compare' && <SpatialCompareTab state={state} onAskNow={onAskNow} />}

      {/* ============================ 子页签 4：分析方案保存与复现 (C19) ============================ */}
      {subTab === 'saved' && <SavedAnalysesTab state={state} />}
    </section>
  );
}

// =========================================================================
// 3. 我的船舶面板：多船收藏、自定义分组与固定轨迹叠加对比 (A09 / A10)
// =========================================================================
export function FleetPanel({ state, onAskNow }: PanelProps) {
  const [addMmsi, setAddMmsi] = useState('');
  const [newGroupName, setNewGroupName] = useState('');
  const [creatingGroup, setCreatingGroup] = useState(false);
  const curMs = parseUtcMs(state.aisAtTime);

  const activeGroup =
    state.activeVesselGroupId === 'all'
      ? null
      : state.vesselGroups.find((g) => g.id === state.activeVesselGroupId) || null;

  const displayedPinned = activeGroup
    ? state.pinnedVessels.filter((v) => activeGroup.mmsis.includes(v.mmsi))
    : state.pinnedVessels;

  function groupIdOf(mmsi: string): string {
    const found = state.vesselGroups.find((g) => g.mmsis.includes(mmsi));
    return found?.id || 'default';
  }

  return (
    <section className="vts-section">
      {/* A10: 自定义关注分组切换与管理 */}
      <div className="vts-group-bar">
        <div className="vts-filter-chips">
          <button
            type="button"
            className={state.activeVesselGroupId === 'all' ? 'vts-filter-chip active' : 'vts-filter-chip'}
            onClick={() => vtsStore.setActiveVesselGroup('all')}
          >
            <span>全部关注</span>
            <em className="vts-mono">{state.pinnedVessels.length}</em>
          </button>
          {state.vesselGroups.map((g) => {
            const active = state.activeVesselGroupId === g.id;
            const cnt = state.pinnedVessels.filter((v) => g.mmsis.includes(v.mmsi)).length;
            return (
              <span key={g.id} className="vts-group-pill-wrap">
                <button
                  type="button"
                  className={active ? 'vts-filter-chip active' : 'vts-filter-chip'}
                  onClick={() => vtsStore.setActiveVesselGroup(g.id)}
                >
                  <span>{g.name}</span>
                  <em className="vts-mono">{cnt}</em>
                </button>
                {!g.builtin && (
                  <button
                    type="button"
                    className="vts-group-del"
                    title={`删除分组「${g.name}」`}
                    aria-label={`删除分组 ${g.name}`}
                    onClick={() => vtsStore.deleteVesselGroup(g.id)}
                  >
                    ×
                  </button>
                )}
              </span>
            );
          })}
          <button
            type="button"
            className="vts-chip-btn"
            onClick={() => setCreatingGroup((v) => !v)}
          >
            + 新建分组
          </button>
        </div>

        {creatingGroup && (
          <div className="vts-search-inline">
            <input
              type="text"
              placeholder="输入分组名称（如 杜苏芮重点船）…"
              value={newGroupName}
              onChange={(e) => setNewGroupName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && newGroupName.trim()) {
                  vtsStore.createVesselGroup(newGroupName);
                  setNewGroupName('');
                  setCreatingGroup(false);
                }
              }}
            />
            <button
              type="button"
              className="vts-btn-primary sm"
              disabled={!newGroupName.trim()}
              onClick={() => {
                vtsStore.createVesselGroup(newGroupName);
                setNewGroupName('');
                setCreatingGroup(false);
              }}
            >
              创建
            </button>
          </div>
        )}
      </div>

      <div className="vts-search-inline">
        <input
          type="text"
          className="vts-mono"
          placeholder="输入 MMSI 收藏并固定轨迹…"
          value={addMmsi}
          onChange={(e) => setAddMmsi(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && addMmsi.trim()) {
              void vtsStore.pinVessel(addMmsi.trim());
              setAddMmsi('');
            }
          }}
        />
        <button
          type="button"
          className="vts-btn-primary sm"
          disabled={!addMmsi.trim() || state.pinnedVessels.length >= MAX_PINNED_VESSELS}
          onClick={() => {
            void vtsStore.pinVessel(addMmsi.trim());
            setAddMmsi('');
          }}
        >
          固定
        </button>
      </div>

      <div className="vts-section-head">
        <span>
          {activeGroup ? `分组「${activeGroup.name}」` : '全部固定对比船舶'} ({displayedPinned.length}/{MAX_PINNED_VESSELS})
        </span>
        {state.pinnedVessels.length > 0 && (
          <button type="button" className="vts-mini-link danger" onClick={() => vtsStore.clearPinnedVessels()}>
            全部清空
          </button>
        )}
      </div>

      {displayedPinned.length === 0 ? (
        <div className="vts-empty-state">
          <p>{activeGroup ? `分组「${activeGroup.name}」下暂无船舶` : '暂无收藏或固定的船舶'}</p>
          <small>
            在“船位”或“区域分析”中点击任意船舶并选择「收藏/固定」，即可归类到自定义分组并长期叠加多船轨迹与航速/航向曲线。
          </small>
        </div>
      ) : (
        <>
          <div className="vts-action-bar">
            <button
              type="button"
              className="vts-btn-primary sm"
              onClick={() => vtsStore.openBottomTray('speed')}
            >
              多船航行曲线对比
            </button>
            <button
              type="button"
              className="vts-btn-ghost sm"
              onClick={() =>
                onAskNow(
                  `请对比分析已固定的 ${displayedPinned.length} 艘船舶（MMSI：${displayedPinned.map((v) => v.mmsi).join('、')}）在 ${state.aisWindowStart} ~ ${state.aisWindowEnd} UTC 期间的轨迹走向、航速差异与协同/会遇特征。`,
                  {
                    type: 'ais_fleet',
                    label: `多船对比 (${displayedPinned.length} 艘)`,
                    payload: {
                      mmsis: displayedPinned.map((v) => v.mmsi),
                      time_window: { start: state.aisWindowStart, end: state.aisWindowEnd },
                    },
                  },
                )
              }
            >
              <Icon name="sparkle" />
              <span>AI 对比</span>
            </button>
          </div>

          <div className="vts-card-stack">
            {displayedPinned.map((p) => {
              const live = curMs != null && p.track ? interpolateTrackAtUtc(p.track, curMs) : null;
              const isFollowing = state.followMmsi === p.mmsi;
              return (
                <div key={p.mmsi} className={p.visible ? 'vts-pin-card' : 'vts-pin-card dimmed'}>
                  <div className="vts-pin-top">
                    <span className="vts-pin-color" style={{ background: p.color }} />
                    <button
                      type="button"
                      className="vts-pin-mmsi vts-mono"
                      onClick={() =>
                        void vtsStore.selectVessel(p.mmsi, {
                          flyIfPresent: true,
                          openPanel: true,
                          returnContext: { panel: 'fleet', page: 1 },
                        })
                      }
                    >
                      {p.mmsi}
                    </button>
                    <span className="vts-pin-class">{shipLabel(p.ship_class)}</span>
                    <div className="vts-pin-btns">
                      <button
                        type="button"
                        className="vts-icon-btn sm"
                        title={p.visible ? '隐藏该船轨迹' : '显示该船轨迹'}
                        onClick={() => vtsStore.togglePinnedVisibility(p.mmsi)}
                      >
                        <Icon name={p.visible ? 'eye' : 'eyeOff'} />
                      </button>
                      <button
                        type="button"
                        className="vts-icon-btn sm danger"
                        title="移出收藏"
                        onClick={() => vtsStore.unpinVessel(p.mmsi)}
                      >
                        <Icon name="close" />
                      </button>
                    </div>
                  </div>

                  {p.loading ? (
                    <div className="vts-muted-line">正在加载轨迹…</div>
                  ) : p.error ? (
                    <div className="vts-muted-line" style={{ color: 'var(--vts-danger-text)' }}>{p.error}</div>
                  ) : (
                    <div className="vts-pin-meta vts-mono">
                      <span>航程 {p.track?.total_distance_nm ?? 0} nm</span>
                      <span>
                        {live?.status === 'active'
                          ? `${fmtFixed(live.speed, 1, ' kn')} · ${live.course != null ? `${Math.round(live.course)}°` : '-'}`
                          : live?.status === 'gap'
                            ? `信号缺失 (${live.durationMin}m)`
                            : '当前时刻无轨迹'}
                      </span>
                      {(p.track?.gap_count ?? 0) > 0 && <span>断线 {p.track?.gap_count}</span>}
                    </div>
                  )}

                  <div className="vts-pin-actions">
                    <button
                      type="button"
                      className={isFollowing ? 'vts-chip-btn primary' : 'vts-chip-btn'}
                      onClick={() => vtsStore.toggleFollowVessel(p.mmsi)}
                    >
                      {isFollowing ? '跟随中' : '跟随'}
                    </button>
                    <button
                      type="button"
                      className="vts-chip-btn"
                      onClick={() =>
                        void vtsStore.selectVessel(p.mmsi, {
                          flyIfPresent: true,
                          openPanel: true,
                          loadTrack: true,
                          returnContext: { panel: 'fleet', page: 1 },
                        })
                      }
                    >
                      详情与轨迹
                    </button>
                    <button
                      type="button"
                      className="vts-chip-btn"
                      onClick={() => void vtsStore.loadVesselExposure(p.mmsi, { openTray: true })}
                    >
                      沿途风浪
                    </button>
                    <select
                      className="vts-pin-group-select"
                      aria-label={`修改船舶 ${p.mmsi} 所属分组`}
                      value={groupIdOf(p.mmsi)}
                      onChange={(e) => vtsStore.assignVesselToGroup(p.mmsi, e.target.value)}
                    >
                      {state.vesselGroups.map((g) => (
                        <option key={g.id} value={g.id}>
                          {g.name}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              );
            })}
          </div>

          {displayedPinned.length >= 2 && (
            <div className="vts-toolbar-row">
              <button
                type="button"
                className="vts-btn-primary sm"
                disabled={state.vesselCompareLoading}
                onClick={() => void vtsStore.runVesselExposureCompare(displayedPinned.map((v) => v.mmsi))}
              >
                {state.vesselCompareLoading ? '对比计算中…' : `多船风浪暴露对比 (${displayedPinned.length} 船)`}
              </button>
              <button
                type="button"
                className="vts-chip-btn"
                onClick={() => vtsStore.openBottomTray('speed')}
              >
                航行曲线对比
              </button>
            </div>
          )}

          {state.vesselCompareError && <div className="vts-banner error">{state.vesselCompareError}</div>}

          {state.vesselCompare && state.vesselCompare.vessels.length > 0 && (
            <div className="vts-subcard">
              <div className="vts-section-head">
                <span>
                  多船暴露对比{state.vesselCompare.storm ? ` · ${state.vesselCompare.storm.name}` : ''}
                </span>
                <button type="button" className="vts-mini-link" onClick={() => vtsStore.clearVesselCompare()}>
                  关闭
                </button>
              </div>
              <div className="vts-compare-table-wrap">
                <table className="vts-compare-table vts-mono">
                  <thead>
                    <tr>
                      <th>MMSI</th>
                      <th>最大风</th>
                      <th>最大浪</th>
                      <th>近台风</th>
                      <th>R34暴露</th>
                      <th>缺报</th>
                    </tr>
                  </thead>
                  <tbody>
                    {state.vesselCompare.vessels.map((row) => (
                      <tr key={row.mmsi}>
                        <td>
                          <button
                            type="button"
                            className="vts-mini-link"
                            onClick={() => void vtsStore.loadVesselExposure(row.mmsi, { openTray: true })}
                          >
                            {row.mmsi}
                          </button>
                        </td>
                        <td>{row.max_wind_kt != null ? `${row.max_wind_kt}kt` : '-'}</td>
                        <td>{row.max_swh_m != null ? `${row.max_swh_m}m` : '-'}</td>
                        <td>{row.min_typhoon_dist_nm != null ? `${row.min_typhoon_dist_nm}nm` : '-'}</td>
                        <td>{row.r34_exposure_hours > 0 ? `${row.r34_exposure_hours}h` : '0h'}</td>
                        <td>{row.unknown_gap_hours > 0 ? `${row.unknown_gap_hours}h` : '0'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}

// =========================================================================
// 4. 图层管理面板：底图 + 船舶图层与图例 + 气象图层 + S-100 电子海图
// =========================================================================
export function LayersPanel({ state }: { state: VtsState }) {
  return (
    <section className="vts-section">
      <div className="vts-section-head">
        <span>底图样式</span>
      </div>
      <div className="vts-basemap-grid">
        {BASEMAP_OPTIONS.map((opt) => (
          <button
            key={opt.key}
            type="button"
            className={state.basemap === opt.key ? 'vts-basemap-btn active' : 'vts-basemap-btn'}
            onClick={() => vtsStore.setBasemap(opt.key)}
          >
            <span className={`vts-basemap-swatch ${opt.key}`} />
            <strong>{opt.label}</strong>
            <small>{opt.desc}</small>
          </button>
        ))}
      </div>

      <div className="vts-section-head">
        <span>地图叠加层</span>
      </div>
      <div className="vts-layer-stack">
        <label className="vts-toggle-row" title="控制地图上是否显示船舶图标与远景数量聚合">
          <input
            type="checkbox"
            checked={state.aisLayerVisible}
            onChange={(e) => vtsStore.setAisLayerVisible(e.target.checked)}
          />
          <span>显示海上船舶</span>
        </label>
        <label className="vts-toggle-row" title="勾选后轨迹按航速快慢分段变色；取消则单色显示">
          <input
            type="checkbox"
            checked={state.aisTrackSpeedColor}
            onChange={(e) => vtsStore.setAisTrackSpeedColor(e.target.checked)}
          />
          <span>轨迹按航速变色</span>
        </label>
        <label className="vts-toggle-row" title="控制已选台风的路径线与风圈是否在地图上显示">
          <input
            type="checkbox"
            checked={state.typhoonVisible}
            onChange={(e) => vtsStore.setTyphoonVisible(e.target.checked)}
          />
          <span>显示台风与风圈</span>
        </label>
        <div className="vts-subcard">
          <div className="vts-section-head">
            <span>海洋气象图层</span>
          </div>
          <div className="vts-segmented full">
            {(
              [
                ['none', '关闭'],
                ['wind', '风场'],
                ['wave', '波浪'],
                ['swell', '涌浪'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                className={state.weatherField === k ? 'active' : ''}
                onClick={() => vtsStore.setWeatherField(k)}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="vts-subcard">
        <div className="vts-section-head">
          <span>船型颜色</span>
        </div>
        <div className="vts-legend-grid">
          {Object.entries(SHIP_CLASS_COLORS).map(([cls, color]) => (
            <span key={cls} className="vts-legend-row">
              <i style={{ background: color }} />
              <span>{shipLabel(cls)}</span>
            </span>
          ))}
        </div>
      </div>

      <div className="vts-subcard">
        <div className="vts-section-head">
          <span>轨迹航速颜色</span>
        </div>
        <div className="vts-legend-grid">
          {SPEED_COLOR_BANDS.map((b) => (
            <span key={b.label} className="vts-legend-row">
              <i style={{ background: b.color }} />
              <span className="vts-mono">{b.label}</span>
            </span>
          ))}
        </div>
      </div>

      <div className="vts-section-head">
        <span>数据覆盖范围</span>
      </div>
      <div className="vts-layer-stack">
        <label className="vts-toggle-row" title="在地图上画出 AIS、气象与海图各自的有效数据范围框">
          <input
            type="checkbox"
            checked={state.showDataCoverage}
            onChange={(e) => vtsStore.setShowDataCoverage(e.target.checked)}
          />
          <span>显示数据边界框</span>
        </label>
        {state.dataCoverage.length > 0 && (
          <div className="vts-cov-list">
            {state.dataCoverage.map((item) => (
              <div key={item.id} className="vts-cov-card">
                <div className="vts-cov-top">
                  <span className="vts-cov-title">
                    <i style={{ background: item.color }} />
                    <strong>{item.label}</strong>
                  </span>
                  <button
                    type="button"
                    className="vts-chip-btn"
                    onClick={() => vtsStore.focusDataCoverage(item)}
                  >
                    定位
                  </button>
                </div>
                <div className="vts-cov-meta">{item.summary}</div>
                <div className="vts-cov-meta vts-mono">
                  {item.bbox[1].toFixed(2)}°N–{item.bbox[3].toFixed(2)}°N, {item.bbox[0].toFixed(2)}°E–{item.bbox[2].toFixed(2)}°E
                </div>
                {item.time_range?.min_time && item.time_range?.max_time && (
                  <div className="vts-cov-meta vts-mono">
                    {item.time_range.min_time.slice(0, 16)} ~ {item.time_range.max_time.slice(0, 16)} UTC
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="vts-section-head">
        <span>吴淞口海图要素</span>
      </div>
      <div className="vts-layer-switches">
        {S100_OVERLAY_KEYS.map((key) => (
          <label key={key} className="vts-layer-check">
            <input
              type="checkbox"
              checked={state.layersOn[key]}
              onChange={() => vtsStore.toggleLayer(key)}
            />
            <span>{LAYER_GROUPS[key].label}</span>
          </label>
        ))}
      </div>
    </section>
  );
}
