import { useMemo, useState } from 'react';
import {
  findNearestTyphoonPointAtUtc,
  formatWindByUnit,
  getWeatherLegendStops,
  parseUtcMs,
  TYPHOON_INTENSITY_LEGEND,
  typhoonIntensityOf,
} from '../../lib/mapLayers';
import { vtsStore, type VtsState } from '../../lib/vtsStore';
import type { Era5FieldMode, MapContextChip, WindUnit } from '../../types/vts';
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

function formatQuad(ne?: number | null, se?: number | null, sw?: number | null, nw?: number | null): string | null {
  const vals = [ne, se, sw, nw];
  if (!vals.some((v) => typeof v === 'number' && v > 0)) return null;
  const f = (v?: number | null) => (typeof v === 'number' && v > 0 ? `${Math.round(v)}` : '-');
  return `NE ${f(ne)} / SE ${f(se)} / SW ${f(sw)} / NW ${f(nw)} nm`;
}

export default function VtsWeatherPanel({ state, onAskNow }: Props) {
  const [searchDraft, setSearchDraft] = useState(state.typhoonSearch);

  const curAtMs = parseUtcMs(state.aisAtTime);
  const syncedNode = useMemo(() => {
    if (!state.typhoonTrack.length) return null;
    if (curAtMs != null) {
      const hit = findNearestTyphoonPointAtUtc(state.typhoonTrack, curAtMs);
      if (hit) return hit.point;
    }
    // 若当前 UTC 不在台风时段内，展示其最强时刻节点作为摘要参考
    let peak = state.typhoonTrack[0];
    for (const p of state.typhoonTrack) {
      if ((p.max_wind_kt ?? -1) > (peak.max_wind_kt ?? -1)) peak = p;
    }
    return peak;
  }, [state.typhoonTrack, curAtMs]);

  const syncedIntensity = syncedNode ? typhoonIntensityOf(syncedNode.max_wind_kt) : null;
  const fieldData = state.weatherFieldData;
  const isWind = state.weatherField === 'wind';
  const activeLegend = state.weatherField !== 'none' ? getWeatherLegendStops(state.weatherField, state.windUnit) : [];

  function runTyphoonSearch() {
    void vtsStore.loadTyphoons({ q: searchDraft, force: true });
  }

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
                      vtsStore.setAisAtTime('2023-07-27 12:00:00', { refreshSnapshot: true, silent: false })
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
                  整点 {fieldData.matched_time?.slice(0, 16)} UTC · 视野最大{' '}
                  {isWind
                    ? formatWindByUnit(fieldData.stats.max, state.windUnit)
                    : `${fieldData.stats.max ?? '-'} m`}
                </div>
                {state.weatherField === 'wave' && (
                  <div className="vts-muted-line">
                    注：当前 ERA5 浪场为有效波高 swh，方向箭头参考涌浪方向 mdts（数据集不含独立合成波向）。
                  </div>
                )}
              </div>
            ) : null}
          </>
        )}
      </div>

      {/* ===== B2: 台风专题 (B07-B12) ===== */}
      <label className="vts-toggle-row">
        <input
          type="checkbox"
          checked={state.typhoonVisible}
          onChange={(e) => vtsStore.setTyphoonVisible(e.target.checked)}
        />
        <span>在当前海域叠加台风路径与四象限风圈</span>
      </label>

      <label className="vts-toggle-row">
        <input
          type="checkbox"
          checked={state.typhoonIncludeImpact}
          onChange={(e) => {
            const checked = e.target.checked;
            if (state.selectedTyphoon) {
              void vtsStore.loadTyphoonDetail(state.selectedTyphoon.sid, checked, { fitBounds: false });
            } else {
              vtsStore.patch({ typhoonIncludeImpact: checked });
            }
          }}
        />
        <span>高亮台风附近 AIS 船舶（{state.typhoonImpactVessels.length} 艘）</span>
      </label>

      {/* B10: 当前选中台风结构化详情卡 */}
      {state.selectedTyphoon && (
        <div className="vts-vessel-hero">
          <div className="vts-vessel-hero-top">
            <span className="vts-ship-badge" style={{ '--ship-color': syncedIntensity?.color || '#dc2626' } as React.CSSProperties}>
              <i />
              {state.selectedTyphoon.name}
              <small className="vts-mono" style={{ fontWeight: 500, color: 'var(--vts-text-muted)' }}>
                {state.selectedTyphoon.basin || 'WP'}
              </small>
            </span>
            {syncedIntensity && (
              <span
                className="vts-pill"
                style={{ background: `${syncedIntensity.color}22`, color: syncedIntensity.color }}
              >
                {syncedIntensity.code} · {syncedIntensity.label}
              </span>
            )}
          </div>

          {syncedNode && (
            <>
              <div className="vts-kpi-grid">
                <div>
                  <small>最大风速</small>
                  <b className="vts-mono">{syncedNode.max_wind_kt != null ? `${syncedNode.max_wind_kt} kt` : '-'}</b>
                </div>
                <div>
                  <small>中心气压</small>
                  <b className="vts-mono">{syncedNode.min_pres_hpa != null ? `${syncedNode.min_pres_hpa}` : '-'}</b>
                </div>
                <div>
                  <small>移动速度</small>
                  <b className="vts-mono">{syncedNode.storm_speed_kt != null ? `${syncedNode.storm_speed_kt} kt` : '-'}</b>
                </div>
                <div>
                  <small>移向</small>
                  <b className="vts-mono">{syncedNode.storm_dir_deg != null ? `${Math.round(syncedNode.storm_dir_deg)}°` : '-'}</b>
                </div>
              </div>

              <div className="vts-vessel-meta-rows vts-mono">
                <div>
                  <span>参考时刻</span>
                  <b>{syncedNode.obs_time.slice(0, 16)} UTC</b>
                </div>
                <div>
                  <span>中心位置</span>
                  <b>
                    {syncedNode.lat.toFixed(2)}°N, {syncedNode.lon.toFixed(2)}°E
                  </b>
                </div>
                {formatQuad(syncedNode.r34_ne, syncedNode.r34_se, syncedNode.r34_sw, syncedNode.r34_nw) && (
                  <div>
                    <span>R34 (7级圈)</span>
                    <b>{formatQuad(syncedNode.r34_ne, syncedNode.r34_se, syncedNode.r34_sw, syncedNode.r34_nw)}</b>
                  </div>
                )}
                {formatQuad(syncedNode.r50_ne, syncedNode.r50_se, syncedNode.r50_sw, syncedNode.r50_nw) && (
                  <div>
                    <span>R50 (10级圈)</span>
                    <b>{formatQuad(syncedNode.r50_ne, syncedNode.r50_se, syncedNode.r50_sw, syncedNode.r50_nw)}</b>
                  </div>
                )}
                {formatQuad(syncedNode.r64_ne, syncedNode.r64_se, syncedNode.r64_sw, syncedNode.r64_nw) && (
                  <div>
                    <span>R64 (12级圈)</span>
                    <b>{formatQuad(syncedNode.r64_ne, syncedNode.r64_se, syncedNode.r64_sw, syncedNode.r64_nw)}</b>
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
                  {t.ais_linked && <span className="vts-pill ok">含 2023 AIS</span>}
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
