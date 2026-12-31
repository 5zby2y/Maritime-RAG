import { useMemo, useState } from 'react';
import {
  findNearestTyphoonPointAtUtc,
  formatWindByUnit,
  getWeatherLegendStops,
  parseUtcMs,
  RING_STATUS_META,
  SHIP_CLASS_COLORS,
  SHIP_CLASS_LABELS,
  TYPHOON_INTENSITY_LEGEND,
  typhoonIntensityOf,
} from '../../lib/mapLayers';
import { vtsStore, type VtsState } from '../../lib/vtsStore';
import type {
  Era5FieldMode,
  MapContextChip,
  TyphoonFilterMode,
  TyphoonScreenMode,
  WindUnit,
} from '../../types/vts';
import Icon from '../Icon';

interface Props {
  state: VtsState;
  onAskNow: (question: string, context?: MapContextChip | null) => void;
}

const FIELD_MODES: Array<{ key: Era5FieldMode; label: string }> = [
  { key: 'none', label: '关闭' },
  { key: 'wind', label: '风场' },
  { key: 'wave', label: '波浪' },
  { key: 'swell', label: '涌浪' },
];

const WIND_UNITS: Array<{ key: WindUnit; label: string }> = [
  { key: 'kt', label: '节 (kt)' },
  { key: 'ms', label: 'm/s' },
  { key: 'bft', label: '蒲福风级' },
];

const BASIN_OPTIONS: Array<{ value: string; label: string }> = [
  { value: 'WP', label: '西北太平洋 (WP)' },
  { value: 'ALL', label: '全部海盆' },
  { value: 'EP', label: '东太平洋 (EP)' },
  { value: 'NA', label: '北大西洋 (NA)' },
  { value: 'NI', label: '北印度洋 (NI)' },
  { value: 'SI', label: '南印度洋 (SI)' },
  { value: 'SP', label: '南太平洋 (SP)' },
];

const YEAR_OPTIONS = ['', '2025', '2024', '2023', '2022'] as const;

const FILTER_MODES: Array<{ key: TyphoonFilterMode; label: string }> = [
  { key: 'r34', label: 'R34 圈内' },
  { key: 'r50', label: 'R50 圈内' },
  { key: 'r64', label: 'R64 圈内' },
  { key: 'radius', label: '指定半径' },
];

function formatQuad(ne?: number | null, se?: number | null, sw?: number | null, nw?: number | null): string | null {
  const vals = [ne, se, sw, nw];
  if (!vals.some((v) => typeof v === 'number' && v > 0)) return null;
  const f = (v?: number | null) => (typeof v === 'number' && v > 0 ? `${Math.round(v)}` : '-');
  return `NE ${f(ne)} / SE ${f(se)} / SW ${f(sw)} / NW ${f(nw)} nm`;
}

function shipLabel(cls: string | null | undefined): string {
  return cls ? SHIP_CLASS_LABELS[cls] || cls : '未知';
}

function shipColor(cls: string | null | undefined): string {
  return cls ? SHIP_CLASS_COLORS[cls] || '#475569' : '#475569';
}

export default function VtsWeatherPanel({ state, onAskNow }: Props) {
  const [searchDraft, setSearchDraft] = useState(state.typhoonSearch);
  const [radiusDraft, setRadiusDraft] = useState(String(state.typhoonMaxDistanceNm));

  const curAtMs = parseUtcMs(state.aisAtTime);
  const liveSynced = useMemo(() => {
    if (!state.typhoonTrack.length || curAtMs == null) return null;
    return findNearestTyphoonPointAtUtc(state.typhoonTrack, curAtMs);
  }, [state.typhoonTrack, curAtMs]);

  const peakNode = useMemo(() => {
    if (!state.typhoonTrack.length) return null;
    let peak = state.typhoonTrack[0];
    for (const p of state.typhoonTrack) {
      if ((p.max_wind_kt ?? -1) > (peak.max_wind_kt ?? -1)) peak = p;
    }
    return peak;
  }, [state.typhoonTrack]);

  // 与地图严格统一：生命周期内显示实时匹配帧，超期时明确标注“历史峰值摘要”
  const displayNode = liveSynced ? liveSynced.point : peakNode;
  const isHistoricalSummary = Boolean(state.typhoonTrack.length > 0 && !liveSynced);
  const displayIntensity = displayNode ? typhoonIntensityOf(displayNode.max_wind_kt) : null;

  const fieldData = state.weatherFieldData;
  const isWind = state.weatherField === 'wind';
  const activeLegend = state.weatherField !== 'none' ? getWeatherLegendStops(state.weatherField, state.windUnit) : [];
  const screen = state.typhoonScreenData;

  function runTyphoonSearch() {
    void vtsStore.loadTyphoons({ q: searchDraft, force: true });
  }

  function applyRadius() {
    const num = Number.parseFloat(radiusDraft);
    if (Number.isFinite(num) && num >= 10 && num <= 600) {
      vtsStore.setTyphoonMaxDistanceNm(num);
    }
  }

  const pageFrom = screen && screen.total_matched > 0 ? (screen.page - 1) * screen.page_size + 1 : 0;
  const pageTo = screen && screen.total_matched > 0 ? Math.min(screen.total_matched, pageFrom + screen.returned_count - 1) : 0;

  return (
    <section className="vts-section">
      {/* ===== B1: ERA5 气象图层控制 (B01-B06) ===== */}
      <div className="vts-subcard">
        <div className="vts-section-head">
          <span>ERA5 海洋气象图层（与 UTC 时间轴同步）</span>
          {state.weatherFieldLoading && <span className="vts-mini-spin" aria-hidden="true" />}
        </div>

        <div className="vts-segmented full" role="tablist" aria-label="选择气象要素图层">
          {FIELD_MODES.map((m) => (
            <button
              key={m.key}
              type="button"
              role="tab"
              aria-selected={state.weatherField === m.key}
              className={state.weatherField === m.key ? 'active' : ''}
              onClick={() => vtsStore.setWeatherField(m.key)}
            >
              {m.label}
            </button>
          ))}
        </div>

        <div className="vts-weather-ctrl-row">
          <button
            type="button"
            className={state.clickMode === 'weather_probe' ? 'vts-chip-btn primary' : 'vts-chip-btn'}
            onClick={() => vtsStore.toggleWeatherProbeMode()}
          >
            <Icon name="crosshair" />
            <span>{state.clickMode === 'weather_probe' ? '点图查气象中…' : '气象点查'}</span>
          </button>

          {state.weatherField !== 'none' && (
            <label className="vts-inline-check">
              <input
                type="checkbox"
                checked={state.weatherArrowsVisible}
                onChange={(e) => vtsStore.setWeatherArrowsVisible(e.target.checked)}
              />
              <span>{isWind ? '风向箭头' : '涌浪方向箭头'}</span>
            </label>
          )}
        </div>

        {state.weatherField !== 'none' && (
          <>
            <div className="vts-weather-sliders">
              <label className="vts-slider-row">
                <span>透明度</span>
                <input
                  type="range"
                  min={20}
                  max={90}
                  value={Math.round(state.weatherOpacity * 100)}
                  onChange={(e) => vtsStore.setWeatherOpacity(Number(e.target.value) / 100)}
                />
                <code className="vts-mono">{Math.round(state.weatherOpacity * 100)}%</code>
              </label>

              {isWind && (
                <div className="vts-unit-row">
                  <span>风速单位</span>
                  <div className="vts-preset-pills">
                    {WIND_UNITS.map((u) => (
                      <button
                        key={u.key}
                        type="button"
                        className={state.windUnit === u.key ? 'vts-chip-btn primary' : 'vts-chip-btn'}
                        onClick={() => vtsStore.setWindUnit(u.key)}
                      >
                        {u.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {state.weatherFieldError && <div className="vts-banner error">{state.weatherFieldError}</div>}

            {fieldData?.coverage_status === 'outside_time_range' ? (
              <div className="vts-banner warn">
                <div className="vts-banner-row">
                  <strong>当前 UTC 超出 ERA5 覆盖时段</strong>
                  <button
                    type="button"
                    className="vts-chip-btn primary"
                    onClick={() =>
                      vtsStore.setAisAtTime('2023-07-27 12:00:00', { refreshSnapshot: true, refreshDetail: true, silent: false })
                    }
                  >
                    跳至 07-27
                  </button>
                </div>
                <div className="vts-banner-sub vts-mono">本地 ERA5 覆盖 2023-06-30 ~ 2023-07-31 UTC</div>
              </div>
            ) : fieldData?.coverage_status === 'covered' ? (
              <div className="vts-weather-meta">
                <div className="vts-weather-ramp">
                  {activeLegend.map((stop) => (
                    <span key={stop.label} className="vts-ramp-stop vts-mono">
                      <i style={{ background: stop.color }} />
                      {stop.label}
                    </span>
                  ))}
                </div>
                <div className="vts-muted-line vts-mono">
                  ERA5 整点 {fieldData.matched_time?.slice(0, 16)} UTC · 视野最大{' '}
                  {isWind
                    ? formatWindByUnit(fieldData.stats.max, state.windUnit)
                    : `${fieldData.stats.max ?? '-'} m`}
                </div>
                {state.weatherField === 'wave' && (
                  <div className="vts-muted-line">
                    注：有效波高取 swh，箭头参考涌浪方向 mdts（当前数据集不含独立合成波向）。
                  </div>
                )}
              </div>
            ) : null}
          </>
        )}
      </div>

      {/* ===== B2: 台风专题开关与结构化详情卡 (B07-B12) ===== */}
      <label className="vts-toggle-row">
        <input
          type="checkbox"
          checked={state.typhoonVisible}
          onChange={(e) => vtsStore.setTyphoonVisible(e.target.checked)}
        />
        <span>在当前海域叠加台风路径与四象限风圈</span>
      </label>

      {state.selectedTyphoon && (
        <div className="vts-vessel-hero">
          <div className="vts-vessel-hero-top">
            <span className="vts-ship-badge" style={{ '--ship-color': displayIntensity?.color || '#dc2626' } as React.CSSProperties}>
              <i />
              {state.selectedTyphoon.name}
              <small className="vts-mono" style={{ fontWeight: 500, color: 'var(--vts-text-muted)' }}>
                {state.selectedTyphoon.basin || 'WP'}
              </small>
            </span>
            {displayIntensity && (
              <span
                className="vts-pill"
                style={{ background: `${displayIntensity.color}22`, color: displayIntensity.color }}
              >
                {displayIntensity.code} · {displayIntensity.label}
              </span>
            )}
          </div>

          {isHistoricalSummary && (
            <div className="vts-banner warn">
              <div className="vts-banner-row">
                <strong>当前 UTC 超出台风生命周期</strong>
                <button
                  type="button"
                  className="vts-chip-btn primary"
                  onClick={() => vtsStore.syncTimelineToTyphoon({ atPeak: true, play: false })}
                >
                  跳至台风时段
                </button>
              </div>
              <div className="vts-banner-sub">
                地图已保留历史路径并清除当前风圈；下方数值为历史峰值参考摘要。
              </div>
            </div>
          )}

          {displayNode && (
            <>
              <div className="vts-kpi-grid">
                <div>
                  <small>最大风速</small>
                  <b className="vts-mono">{displayNode.max_wind_kt != null ? `${displayNode.max_wind_kt} kt` : '-'}</b>
                </div>
                <div>
                  <small>中心气压</small>
                  <b className="vts-mono">{displayNode.min_pres_hpa != null ? `${displayNode.min_pres_hpa}` : '-'}</b>
                </div>
                <div>
                  <small>移动速度</small>
                  <b className="vts-mono">{displayNode.storm_speed_kt != null ? `${displayNode.storm_speed_kt} kt` : '-'}</b>
                </div>
                <div>
                  <small>移向</small>
                  <b className="vts-mono">{displayNode.storm_dir_deg != null ? `${Math.round(displayNode.storm_dir_deg)}°` : '-'}</b>
                </div>
              </div>

              <div className="vts-vessel-meta-rows vts-mono">
                <div>
                  <span>{isHistoricalSummary ? '历史峰值时刻' : '当前匹配帧'}</span>
                  <b>{displayNode.obs_time.slice(0, 16)} UTC</b>
                </div>
                <div>
                  <span>中心位置</span>
                  <b>
                    {displayNode.lat.toFixed(2)}°N, {displayNode.lon.toFixed(2)}°E
                  </b>
                </div>
                {formatQuad(displayNode.r34_ne, displayNode.r34_se, displayNode.r34_sw, displayNode.r34_nw) && (
                  <div>
                    <span>R34 (7级圈)</span>
                    <b>{formatQuad(displayNode.r34_ne, displayNode.r34_se, displayNode.r34_sw, displayNode.r34_nw)}</b>
                  </div>
                )}
                {formatQuad(displayNode.r50_ne, displayNode.r50_se, displayNode.r50_sw, displayNode.r50_nw) && (
                  <div>
                    <span>R50 (10级圈)</span>
                    <b>{formatQuad(displayNode.r50_ne, displayNode.r50_se, displayNode.r50_sw, displayNode.r50_nw)}</b>
                  </div>
                )}
                {formatQuad(displayNode.r64_ne, displayNode.r64_se, displayNode.r64_sw, displayNode.r64_nw) && (
                  <div>
                    <span>R64 (12级圈)</span>
                    <b>{formatQuad(displayNode.r64_ne, displayNode.r64_se, displayNode.r64_sw, displayNode.r64_nw)}</b>
                  </div>
                )}
              </div>
            </>
          )}

          <div className="vts-typhoon-actions-grid">
            <button
              type="button"
              className="vts-chip-btn primary"
              disabled={state.typhoonTrack.length < 2}
              onClick={() => vtsStore.syncTimelineToTyphoon({ play: true })}
            >
              同步回放
            </button>
            <button
              type="button"
              className="vts-chip-btn"
              disabled={state.typhoonTrack.length < 2}
              onClick={() => vtsStore.syncTimelineToTyphoon({ atPeak: true, play: false })}
            >
              强度曲线
            </button>
            <button
              type="button"
              className="vts-chip-btn"
              disabled={state.typhoonTrack.length === 0}
              onClick={() => vtsStore.flyToSelectedTyphoon()}
            >
              定位全径
            </button>
            <button
              type="button"
              className="vts-chip-btn"
              onClick={() =>
                onAskNow(
                  `请结合台风 ${state.selectedTyphoon?.name}（峰值风速 ${state.selectedTyphoon?.peak_wind_kt ?? '-'} kt，最低气压 ${state.selectedTyphoon?.min_pres_hpa ?? '-'} hPa，时段 ${state.selectedTyphoon?.start_time} ~ ${state.selectedTyphoon?.end_time} UTC）的路径强度特征，分析周边海域船舶防台避风建议与值班监管重点。`,
                )
              }
            >
              AI 防台
            </button>
          </div>

          <div className="vts-ty-legend">
            {TYPHOON_INTENSITY_LEGEND.map((item) => (
              <span key={item.code} className="vts-ty-legend-chip">
                <i style={{ background: item.color }} />
                {item.code}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* ===== B4: 台风影响船舶与四象限风圈筛查 (B20-B26) ===== */}
      {state.selectedTyphoon && (
        <div className="vts-subcard">
          <div className="vts-section-head">
            <label className="vts-inline-check">
              <input
                type="checkbox"
                checked={state.typhoonIncludeImpact}
                onChange={(e) => vtsStore.setTyphoonIncludeImpact(e.target.checked)}
              />
              <span><strong>台风影响船舶筛查 (B20–B26)</strong></span>
            </label>
            {state.typhoonScreenLoading && <span className="vts-mini-spin" aria-hidden="true" />}
          </div>

          {state.typhoonIncludeImpact && (
            <>
              {/* 明确区分：当前帧(moment) vs 期间曾进入(period) */}
              <div className="vts-segmented full" role="tablist" aria-label="台风选船口径">
                {(
                  [
                    { key: 'moment', label: '当前帧在场 (B20)' },
                    { key: 'period', label: '期间曾进入 (B21)' },
                  ] as Array<{ key: TyphoonScreenMode; label: string }>
                ).map((m) => (
                  <button
                    key={m.key}
                    type="button"
                    role="tab"
                    aria-selected={state.typhoonScreenMode === m.key}
                    className={state.typhoonScreenMode === m.key ? 'active' : ''}
                    onClick={() => vtsStore.setTyphoonScreenMode(m.key)}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              {/* R34 / R50 / R64 四象限风圈 或 自定义海里半径 */}
              <div className="vts-filter-chips">
                {FILTER_MODES.map((fm) => (
                  <button
                    key={fm.key}
                    type="button"
                    className={state.typhoonFilterMode === fm.key ? 'vts-filter-chip active' : 'vts-filter-chip'}
                    onClick={() => vtsStore.setTyphoonFilterMode(fm.key)}
                  >
                    <span>{fm.label}</span>
                  </button>
                ))}
              </div>

              {/* 公共缺报断线阈值（期间筛查 / 单船沿途气象 / 多船对比 / 轨迹严格共用同一参数） */}
              <div className="vts-unit-row">
                <span>缺报断线阈值</span>
                <div className="vts-preset-pills">
                  {([15, 30, 60, 120] as const).map((gm) => (
                    <button
                      key={gm}
                      type="button"
                      className={state.aisGapMinutes === gm ? 'vts-chip-btn primary' : 'vts-chip-btn'}
                      onClick={() => vtsStore.setAisGapMinutes(gm)}
                    >
                      {gm}m
                    </button>
                  ))}
                </div>
              </div>

              {state.typhoonFilterMode === 'radius' && (
                <div className="vts-search-inline">
                  <input
                    type="number"
                    min={10}
                    max={600}
                    step={10}
                    className="vts-mono"
                    value={radiusDraft}
                    onChange={(e) => setRadiusDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') applyRadius();
                    }}
                    placeholder="距离半径 (nm)"
                  />
                  <button type="button" className="vts-btn-primary sm" onClick={applyRadius}>
                    应用半径(nm)
                  </button>
                </div>
              )}

              {/* 错误、超出覆盖、超期、零命中分别呈现，绝不将异常折叠为空 */}
              {state.typhoonScreenError && (
                <div className="vts-banner error">
                  <div className="vts-banner-row">
                    <strong>筛查计算失败</strong>
                    <button
                      type="button"
                      className="vts-chip-btn"
                      onClick={() => void vtsStore.fetchTyphoonScreening({ page: state.typhoonScreenPage })}
                    >
                      重试
                    </button>
                  </div>
                  <div className="vts-banner-sub">{state.typhoonScreenError}</div>
                </div>
              )}

              {!state.typhoonScreenError && screen && (
                <>
                  {screen.status === 'outside_lifecycle' ? (
                    <div className="vts-banner warn">
                      <div className="vts-banner-row">
                        <strong>当前时刻超出台风生命周期</strong>
                        <button
                          type="button"
                          className="vts-chip-btn primary"
                          onClick={() => vtsStore.syncTimelineToTyphoon({ atPeak: true, play: false })}
                        >
                          同步台风时刻
                        </button>
                      </div>
                      <div className="vts-banner-sub">{screen.message}</div>
                    </div>
                  ) : screen.status === 'outside_coverage' ? (
                    <div className="vts-banner warn">
                      <strong>超出本地 AIS 数据覆盖范围</strong>
                      <div className="vts-banner-sub">{screen.message}</div>
                    </div>
                  ) : (
                    <>
                      {/* 各风圈全量去重计数汇总 */}
                      <div className="vts-ring-summary vts-mono">
                        <span style={{ color: '#9333ea' }}>R64: {screen.ring_counts.inside_r64}</span>
                        <span style={{ color: '#dc2626' }}>R50: {screen.ring_counts.inside_r50}</span>
                        <span style={{ color: '#ea580c' }}>R34: {screen.ring_counts.inside_r34}</span>
                        <span>半径内: {screen.ring_counts.within_radius}</span>
                        {screen.ring_counts.insufficient_radii > 0 && (
                          <span style={{ color: '#64748b' }}>缺圈: {screen.ring_counts.insufficient_radii}</span>
                        )}
                      </div>

                      <div className="vts-section-head">
                        <span className="vts-mono">
                          {screen.total_matched === 0
                            ? '零命中（0 艘）'
                            : `共 ${screen.total_matched} 艘，已展示第 ${pageFrom}–${pageTo} 艘`}
                        </span>
                        {screen.vessels.length >= 2 && (
                          <button
                            type="button"
                            className="vts-chip-btn primary"
                            disabled={state.vesselCompareLoading}
                            onClick={() =>
                              void vtsStore.runVesselExposureCompare(screen.vessels.slice(0, 6).map((v) => v.mmsi))
                            }
                          >
                            {state.vesselCompareLoading ? '对比中…' : '对比前 6 船'}
                          </button>
                        )}
                      </div>

                      {screen.status === 'zero_hits' ? (
                        <div className="vts-empty-state">
                          <p>{screen.message || '当前条件下无命中船舶'}</p>
                        </div>
                      ) : (
                        <>
                          <div className="vts-vessel-list">
                            {screen.vessels.map((v) => {
                              const isMoment = screen.mode === 'moment';
                              const distNm = isMoment ? v.distance_nm ?? 0 : v.closest_distance_nm ?? 0;
                              const aisTime = isMoment ? v.report_time || screen.at_time || '' : v.closest_ais_time || '';
                              const vLat = isMoment ? v.lat : v.closest_lat ?? v.lat;
                              const vLon = isMoment ? v.lon : v.closest_lon ?? v.lon;
                              const sLat = isMoment ? v.storm_lat ?? 0 : v.closest_storm_lat ?? 0;
                              const sLon = isMoment ? v.storm_lon ?? 0 : v.closest_storm_lon ?? 0;
                              const sObs = isMoment ? v.storm_obs_time : v.closest_storm_obs_time;
                              const quad = isMoment ? v.quadrant : v.closest_quadrant;
                              const ringKey = isMoment ? v.ring_status || 'outside' : v.closest_ring_status || 'outside';
                              const ringMeta = RING_STATUS_META[ringKey] || { label: ringKey, color: '#475569' };
                              const r34Ratio = isMoment ? v.r34_ratio : v.closest_r34_ratio;
                              const hasSeparateMinRatio =
                                !isMoment &&
                                v.min_r34_ratio != null &&
                                v.min_r34_ratio_time &&
                                v.min_r34_ratio_time !== v.closest_ais_time;

                              return (
                                <div key={v.mmsi} className="vts-screen-vessel-card">
                                  <div className="vts-vr-top">
                                    <span className="vts-vr-title">
                                      <i className="vts-swatch-dot" style={{ background: shipColor(v.ship_class) }} />
                                      <strong className="vts-mono">{v.mmsi}</strong>
                                      <small>{shipLabel(v.ship_class)}</small>
                                    </span>
                                    <span
                                      className="vts-pill"
                                      style={{ background: `${ringMeta.color}1e`, color: ringMeta.color }}
                                    >
                                      {ringMeta.label}
                                    </span>
                                  </div>

                                  <div className="vts-screen-metrics vts-mono">
                                    <span>
                                      {isMoment ? '距中心' : '最近'} <b>{distNm.toFixed(1)} nm</b>
                                      {quad ? ` (${quad})` : ''}
                                    </span>
                                    {r34Ratio != null && (
                                      <span>
                                        R34比 <b>{r34Ratio.toFixed(2)}</b>
                                      </span>
                                    )}
                                    {!isMoment && (
                                      <span>
                                        R34暴露 <b>{(v.r34_exposure_hours ?? 0).toFixed(1)}h</b>
                                      </span>
                                    )}
                                  </div>

                                  <div className="vts-vr-sub vts-mono">
                                    <span>{isMoment ? '报位' : '最近帧'} {aisTime.slice(5, 19)} UTC</span>
                                    {!isMoment && (v.unknown_gap_hours ?? 0) > 0 && (
                                      <span>缺报未知 {(v.unknown_gap_hours ?? 0).toFixed(1)}h</span>
                                    )}
                                  </div>

                                  {hasSeparateMinRatio && (
                                    <div className="vts-vr-sub vts-mono" style={{ color: '#7c3aed' }}>
                                      <span>
                                        最小 R34 比 {v.min_r34_ratio?.toFixed(2)} @ {v.min_r34_ratio_time?.slice(5, 16)} UTC
                                      </span>
                                    </div>
                                  )}

                                  <div className="vts-screen-actions">
                                    <button
                                      type="button"
                                      className="vts-chip-btn primary"
                                      onClick={() =>
                                        vtsStore.restoreTyphoonKeyMoment({
                                          mmsi: v.mmsi,
                                          aisTime,
                                          vesselLat: vLat,
                                          vesselLon: vLon,
                                          stormLat: sLat,
                                          stormLon: sLon,
                                          distanceNm: distNm,
                                          r34Ratio,
                                          quadrant: quad,
                                          stormObsTime: sObs,
                                          label: isMoment ? '当前帧位置' : '最近观测时刻',
                                          loadExposure: true,
                                        })
                                      }
                                    >
                                      {isMoment ? '定位连线' : '还原最近帧'}
                                    </button>
                                    {hasSeparateMinRatio &&
                                      v.min_r34_ratio_lat != null &&
                                      v.min_r34_ratio_lon != null &&
                                      v.min_r34_ratio_storm_lat != null &&
                                      v.min_r34_ratio_storm_lon != null && (
                                        <button
                                          type="button"
                                          className="vts-chip-btn"
                                          onClick={() =>
                                            vtsStore.restoreTyphoonKeyMoment({
                                              mmsi: v.mmsi,
                                              aisTime: v.min_r34_ratio_time!,
                                              vesselLat: v.min_r34_ratio_lat!,
                                              vesselLon: v.min_r34_ratio_lon!,
                                              stormLat: v.min_r34_ratio_storm_lat!,
                                              stormLon: v.min_r34_ratio_storm_lon!,
                                              distanceNm: v.min_r34_ratio_dist_nm ?? distNm,
                                              r34Ratio: v.min_r34_ratio,
                                              quadrant: v.min_r34_ratio_quadrant,
                                              stormObsTime: v.min_r34_ratio_storm_obs_time,
                                              label: '最小风圈比时刻',
                                              loadExposure: true,
                                            })
                                          }
                                        >
                                          最小比帧
                                        </button>
                                      )}
                                    <button
                                      type="button"
                                      className="vts-chip-btn"
                                      onClick={() => {
                                        void vtsStore.selectVessel(v.mmsi, { openPanel: false, loadTrack: true });
                                        void vtsStore.loadVesselExposure(v.mmsi, { openTray: true });
                                      }}
                                    >
                                      沿途风浪
                                    </button>
                                  </div>
                                </div>
                              );
                            })}
                          </div>

                          {screen.total_pages > 1 && (
                            <div className="vts-pager">
                              <span className="vts-mono">
                                {screen.page} / {screen.total_pages} 页
                              </span>
                              <div className="vts-pager-controls">
                                <button
                                  type="button"
                                  className="vts-chip-btn"
                                  disabled={screen.page <= 1}
                                  onClick={() => vtsStore.setTyphoonScreenPage(screen.page - 1)}
                                >
                                  上一页
                                </button>
                                <button
                                  type="button"
                                  className="vts-chip-btn"
                                  disabled={screen.page >= screen.total_pages}
                                  onClick={() => vtsStore.setTyphoonScreenPage(screen.page + 1)}
                                >
                                  下一页
                                </button>
                              </div>
                            </div>
                          )}
                        </>
                      )}
                    </>
                  )}
                </>
              )}

              {/* B25: 同台风同时窗多船暴露对比结果 */}
              {state.vesselCompareError && <div className="vts-banner error">{state.vesselCompareError}</div>}
              {state.vesselCompare && state.vesselCompare.vessels.length > 0 && (
                <div className="vts-compare-block">
                  <div className="vts-section-head">
                    <span>多船环境暴露对比 (B25)</span>
                    <button type="button" className="vts-mini-link" onClick={() => vtsStore.clearVesselCompare()}>
                      收起
                    </button>
                  </div>
                  <div className="vts-compare-table-wrap">
                    <table className="vts-compare-table vts-mono">
                      <thead>
                        <tr>
                          <th>MMSI</th>
                          <th>最近nm</th>
                          <th>最小比</th>
                          <th>R34h</th>
                          <th>峰值风</th>
                          <th>峰值浪</th>
                        </tr>
                      </thead>
                      <tbody>
                        {state.vesselCompare.vessels.map((row) => (
                          <tr key={row.mmsi}>
                            <td>
                              <button
                                type="button"
                                className="vts-mini-link"
                                onClick={() => {
                                  if (
                                    row.min_typhoon_dist_time &&
                                    row.min_typhoon_dist_lat != null &&
                                    row.min_typhoon_dist_lon != null &&
                                    row.min_typhoon_storm_lat != null &&
                                    row.min_typhoon_storm_lon != null &&
                                    row.min_typhoon_dist_nm != null
                                  ) {
                                    vtsStore.restoreTyphoonKeyMoment({
                                      mmsi: row.mmsi,
                                      aisTime: row.min_typhoon_dist_time,
                                      vesselLat: row.min_typhoon_dist_lat,
                                      vesselLon: row.min_typhoon_dist_lon,
                                      stormLat: row.min_typhoon_storm_lat,
                                      stormLon: row.min_typhoon_storm_lon,
                                      distanceNm: row.min_typhoon_dist_nm,
                                      r34Ratio: row.min_r34_ratio,
                                      stormObsTime: row.min_typhoon_storm_obs_time,
                                      label: '最近观测时刻',
                                      loadExposure: true,
                                    });
                                  } else {
                                    void vtsStore.loadVesselExposure(row.mmsi, { openTray: true });
                                  }
                                }}
                              >
                                {row.mmsi}
                              </button>
                            </td>
                            <td>{row.min_typhoon_dist_nm != null ? row.min_typhoon_dist_nm.toFixed(1) : '-'}</td>
                            <td>{row.min_r34_ratio != null ? row.min_r34_ratio.toFixed(2) : '-'}</td>
                            <td>{row.r34_exposure_hours.toFixed(1)}</td>
                            <td>{row.max_wind_kt != null ? `${row.max_wind_kt.toFixed(0)}kt` : '-'}</td>
                            <td>{row.max_swh_m != null ? `${row.max_swh_m.toFixed(1)}m` : '-'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {state.typhoonError && <div className="vts-banner error">{state.typhoonError}</div>}

      {/* B07: 台风多维检索（海盆 + 年份 + 名称/编号） */}
      <div className="vts-grid-2">
        <label className="vts-input-group">
          <span>海盆筛选</span>
          <select
            value={state.typhoonBasin}
            onChange={(e) => void vtsStore.loadTyphoons({ basin: e.target.value, force: true })}
          >
            {BASIN_OPTIONS.map((b) => (
              <option key={b.value} value={b.value}>
                {b.label}
              </option>
            ))}
          </select>
        </label>
        <label className="vts-input-group">
          <span>年份筛选</span>
          <select
            value={state.typhoonYear}
            onChange={(e) => void vtsStore.loadTyphoons({ year: e.target.value, force: true })}
          >
            {YEAR_OPTIONS.map((y) => (
              <option key={y || 'all'} value={y}>
                {y ? `${y} 年` : '全部年份'}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className="vts-search-inline">
        <input
          type="text"
          placeholder="搜台风英文名或编号（如 DOKSURI / 2023201）…"
          value={searchDraft}
          onChange={(e) => setSearchDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') runTyphoonSearch();
          }}
        />
        <button type="button" className="vts-btn-primary sm" disabled={state.typhoonLoading} onClick={runTyphoonSearch}>
          检索
        </button>
      </div>

      <div className="vts-section-head">
        <span>历史台风目录（点击叠加，保持当前视野）</span>
        <span className="vts-count-pill">{state.typhoons.length} 个</span>
      </div>

      <div className="vts-card-stack">
        {state.typhoons.map((t) => {
          const active = state.selectedTyphoon?.sid === t.sid;
          const peakSt = typhoonIntensityOf(t.peak_wind_kt);
          return (
            <div key={t.sid} className={active ? 'vts-typhoon-card active' : 'vts-typhoon-card'}>
              <button
                type="button"
                className="vts-typhoon-select"
                onClick={() => void vtsStore.loadTyphoonDetail(t.sid, state.typhoonIncludeImpact, { fitBounds: false })}
              >
                <div className="vts-typhoon-top">
                  <span className="vts-vr-title">
                    <i className="vts-swatch-dot" style={{ background: peakSt.color }} />
                    <strong>{t.name}</strong>
                  </span>
                  {t.ais_linked && (
                    <span
                      className="vts-pill ok"
                      title={
                        t.overlap_window
                          ? `与本地 AIS 时空交集：${t.overlap_window.start.slice(0, 16)} ~ ${t.overlap_window.end.slice(0, 16)} UTC`
                          : '与本地 AIS 存在时空覆盖交集'
                      }
                    >
                      AIS 可联动
                    </span>
                  )}
                </div>
                <div className="vts-typhoon-meta vts-mono">
                  <span>{t.start_time.slice(0, 10)}</span>
                  {t.peak_wind_kt != null && <span>{t.peak_wind_kt} kt</span>}
                  {t.min_pres_hpa != null && <span>{t.min_pres_hpa} hPa</span>}
                </div>
              </button>
              <button
                type="button"
                className="vts-chip-btn"
                title="叠加并缩放到完整台风路径"
                onClick={() => void vtsStore.loadTyphoonDetail(t.sid, state.typhoonIncludeImpact, { fitBounds: true })}
              >
                看全径
              </button>
            </div>
          );
        })}
      </div>
    </section>
  );
}
