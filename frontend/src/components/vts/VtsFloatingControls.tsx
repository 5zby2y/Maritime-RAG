import { useMemo, useState } from 'react';
import {
  formatDms,
  formatUtcShort,
  getDeltaLegendStops,
  getSpatialLegendStops,
  getWeatherLegendStops,
  SHIP_CLASS_COLORS,
  SHIP_CLASS_LABELS,
  SPATIAL_METRIC_META,
} from '../../lib/mapLayers';
import { vtsStore, type VtsState } from '../../lib/vtsStore';
import type { MapContextChip } from '../../types/vts';
import Icon from '../Icon';

interface Props {
  state: VtsState;
  chartMeta: { cells: string[]; count: number } | null;
  copilotBusy: boolean;
  onAskNow: (question: string, context?: MapContextChip | null) => void;
}

const QUICK_PLACES: Array<{ label: string; hint: string; lat: number; lon: number; isWusong?: boolean }> = [
  { label: '台湾海峡中段', hint: '历史 AIS 核心航道', lat: 24.3, lon: 119.2 },
  { label: '厦门港海域', hint: '仅定位海域', lat: 24.44, lon: 118.08 },
  { label: '高雄港海域', hint: '仅定位海域', lat: 22.61, lon: 120.26 },
  { label: '上海吴淞口', hint: 'S-100 电子海图航线区', lat: 31.405, lon: 121.525, isWusong: true },
];

export default function VtsFloatingControls({ state, chartMeta, copilotBusy, onAskNow }: Props) {
  const [query, setQuery] = useState('');
  const [searchFocused, setSearchFocused] = useState(false);

  const parsedCoord = useMemo(() => {
    const m = query.trim().match(/^(-?\d{1,2}(?:\.\d+)?)\s*[,，\s]\s*(-?\d{1,3}(?:\.\d+)?)$/);
    if (!m) return null;
    const lat = Number.parseFloat(m[1]);
    const lon = Number.parseFloat(m[2]);
    if (lat >= -90 && lat <= 90 && lon >= -180 && lon <= 180) return { lat, lon };
    return null;
  }, [query]);

  const parsedMmsi = useMemo(() => {
    const trimmed = query.trim();
    return /^\d{7,10}$/.test(trimmed) ? trimmed : null;
  }, [query]);

  const matchedTyphoon = useMemo(() => {
    const text = query.trim().toLowerCase();
    if (!text || text.length < 2) return null;
    return state.typhoons.find((t) => t.name.toLowerCase().includes(text) || t.sid.toLowerCase().includes(text)) || null;
  }, [query, state.typhoons]);

  const matchedPlace = useMemo(() => {
    const text = query.trim();
    if (!text) return null;
    return QUICK_PLACES.find((p) => p.label.includes(text)) || null;
  }, [query]);

  function handleSearchSubmit(e: React.FormEvent) {
    e.preventDefault();
    const text = query.trim();
    if (!text) return;
    setSearchFocused(false);
    if (parsedCoord) {
      if (parsedCoord.lat >= 31.2 && parsedCoord.lat <= 31.55 && parsedCoord.lon >= 121.35 && parsedCoord.lon <= 121.9) {
        void vtsStore.probePoint(parsedCoord.lat, parsedCoord.lon);
      } else {
        vtsStore.flyToPoint(parsedCoord.lon, parsedCoord.lat, 11.2);
      }
      return;
    }
    if (parsedMmsi) {
      void vtsStore.selectVessel(parsedMmsi, { flyIfPresent: true, openPanel: true });
      return;
    }
    if (matchedTyphoon) {
      vtsStore.patch({ activePanel: 'weather' });
      void vtsStore.loadTyphoonDetail(matchedTyphoon.sid, state.typhoonIncludeImpact, { fitBounds: true });
      return;
    }
    if (matchedPlace) {
      if (matchedPlace.isWusong) {
        vtsStore.flyToWusong();
      } else {
        vtsStore.flyToPoint(matchedPlace.lon, matchedPlace.lat, 10.2);
      }
      return;
    }
    // 普通自然语言需由用户显式点击下拉中的“问 AI”，回车优先给出提示而非擅自触发 AI
    setSearchFocused(true);
  }

  const drawerOpen = state.activePanel !== null;
  const snap = state.aisSnapshot;

  return (
    <>
      {/* 左上悬浮统一搜索框 + 历史数据 UTC 时刻标牌（自动避让抽屉） */}
      <div className={drawerOpen ? 'vts-float-top-left shifted' : 'vts-float-top-left'}>
        <div className="vts-float-search-wrap">
          <form className="vts-search-box" onSubmit={handleSearchSubmit}>
            <Icon name="search" />
            <input
              type="text"
              value={query}
              placeholder="搜 MMSI / 坐标 (24.4, 118.1) / 台风 / 海域…"
              onFocus={() => {
                setSearchFocused(true);
                if (!state.typhoons.length) void vtsStore.loadTyphoons();
              }}
              onBlur={() => window.setTimeout(() => setSearchFocused(false), 180)}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query && (
              <button type="button" className="vts-search-clear" onClick={() => setQuery('')} aria-label="清除搜索">
                ×
              </button>
            )}
          </form>

          {searchFocused && (
            <div className="vts-search-dropdown">
              {parsedMmsi && (
                <button
                  type="button"
                  className="vts-search-opt highlight"
                  onMouseDown={() => {
                    setSearchFocused(false);
                    void vtsStore.selectVessel(parsedMmsi, { flyIfPresent: true, openPanel: true });
                  }}
                >
                  <Icon name="ais" />
                  <span>
                    打开船舶详情档案 <b className="vts-mono">{parsedMmsi}</b>
                  </span>
                </button>
              )}
              {parsedCoord && (
                <button
                  type="button"
                  className="vts-search-opt highlight"
                  onMouseDown={() => {
                    setSearchFocused(false);
                    if (
                      parsedCoord.lat >= 31.2 &&
                      parsedCoord.lat <= 31.55 &&
                      parsedCoord.lon >= 121.35 &&
                      parsedCoord.lon <= 121.9
                    ) {
                      void vtsStore.probePoint(parsedCoord.lat, parsedCoord.lon);
                    } else {
                      vtsStore.flyToPoint(parsedCoord.lon, parsedCoord.lat, 11.2);
                    }
                  }}
                >
                  <Icon name="crosshair" />
                  <span>
                    定位坐标 <b className="vts-mono">{parsedCoord.lat}, {parsedCoord.lon}</b>
                  </span>
                </button>
              )}
              {matchedTyphoon && (
                <button
                  type="button"
                  className="vts-search-opt highlight"
                  onMouseDown={() => {
                    setSearchFocused(false);
                    vtsStore.patch({ activePanel: 'weather' });
                    void vtsStore.loadTyphoonDetail(matchedTyphoon.sid, state.typhoonIncludeImpact, { fitBounds: true });
                  }}
                >
                  <Icon name="typhoon" />
                  <span>
                    叠加台风 <b>{matchedTyphoon.name}</b> ({matchedTyphoon.start_time.slice(0, 10)})
                  </span>
                </button>
              )}
              {query.trim() && (
                <button
                  type="button"
                  className="vts-search-opt"
                  onMouseDown={() => {
                    setSearchFocused(false);
                    onAskNow(query.trim());
                  }}
                >
                  <Icon name="sparkle" />
                  <span>问 AI 副驾驶：“{query.trim()}”</span>
                </button>
              )}
              <div className="vts-search-group-label">快速海域定位（仅移动视野，不限制筛选）</div>
              {QUICK_PLACES.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  className="vts-search-opt"
                  onMouseDown={() => {
                    setQuery(p.label);
                    setSearchFocused(false);
                    if (p.isWusong) vtsStore.flyToWusong();
                    else vtsStore.flyToPoint(p.lon, p.lat, 10.2);
                  }}
                >
                  <Icon name="map" />
                  <span>{p.label}</span>
                  <small>{p.hint}</small>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* 历史数据 UTC 时刻标牌 + 当前视野船舶统计 */}
        {state.aisAtTime && (
          <button
            type="button"
            className="vts-utc-pill"
            title="历史 AIS 观测时刻（UTC）· 点击展开/切换底部全局时间轴"
            onClick={() =>
              state.bottomTrayOpen && state.bottomTrayTab === 'timeline'
                ? vtsStore.closeBottomTray()
                : vtsStore.openBottomTray('timeline')
            }
          >
            <span className="vts-hist-tag">历史数据</span>
            <code className="vts-mono">{state.aisAtTime.slice(0, 16)} UTC</code>
            {snap && state.aisLayerVisible && (
              <span className="vts-utc-count vts-mono">
                {snap.coverage_status === 'outside_coverage'
                  ? '视野外'
                  : `视野 ${snap.total_in_view} 艘${snap.render_mode === 'clusters' ? ' (聚合)' : ''}`}
              </span>
            )}
            {state.aisSnapshotLoading && <span className="vts-mini-spin" aria-hidden="true" />}
          </button>
        )}
      </div>

      {/* 右上悬浮 AI 副驾驶入口 */}
      <div className={state.copilotOpen ? 'vts-float-topright copilot-open' : 'vts-float-topright'}>
        <button
          type="button"
          className={state.copilotOpen ? 'vts-ai-fab active' : 'vts-ai-fab'}
          aria-pressed={state.copilotOpen}
          onClick={() => vtsStore.toggleCopilot()}
        >
          {copilotBusy ? <span className="spinner" /> : <Icon name="sparkle" />}
          <span>{state.copilotOpen ? '收起 AI 副驾驶' : 'AI 法规副驾驶'}</span>
        </button>
      </div>

      {/* 右侧紧凑竖向海图工具条 */}
      <div className={state.copilotOpen ? 'vts-right-tools copilot-open' : 'vts-right-tools'}>
        <div className="vts-tool-stack">
          <button
            type="button"
            className={state.activePanel === 'layers' ? 'vts-map-tool active' : 'vts-map-tool'}
            aria-pressed={state.activePanel === 'layers'}
            title="图层管理（底图 / 船位 / 气象 / S-100）"
            onClick={() => vtsStore.setActivePanel('layers')}
          >
            <Icon name="layers" />
          </button>
          <button
            type="button"
            className={
              state.activePanel === 'area' ||
              state.clickMode === 'draw_analysis_rect' ||
              state.clickMode === 'draw_analysis_circle' ||
              state.clickMode === 'draw_analysis_poly'
                ? 'vts-map-tool active'
                : 'vts-map-tool'
            }
            aria-pressed={state.activePanel === 'area'}
            title="区域与空间分析（矩形 / 圆形 / 多边形选船与密度网格）"
            onClick={() => vtsStore.openAreaPanel()}
          >
            <Icon name="rectSelect" />
          </button>
          <button
            type="button"
            className={state.clickMode === 'measure' ? 'vts-map-tool active' : 'vts-map-tool'}
            aria-pressed={state.clickMode === 'measure'}
            title="海图测距与真方位测量"
            onClick={() => vtsStore.toggleMeasureMode()}
          >
            <Icon name="ruler" />
          </button>
          <button
            type="button"
            className="vts-map-tool"
            title={state.mode === 's100' ? '回到吴淞口 S-100 主控海图区' : '定位至全部历史 AIS 数据海域'}
            onClick={() => (state.mode === 's100' ? vtsStore.flyToWusong() : vtsStore.flyToAisCoverage())}
          >
            <Icon name="crosshair" />
          </button>
          <button
            type="button"
            className="vts-map-tool"
            title="指北复位"
            onClick={() => vtsStore.sendMapCommand('reset_north')}
          >
            <Icon name="compass" />
          </button>
        </div>

        <div className="vts-tool-stack">
          <button
            type="button"
            className="vts-map-tool"
            title="放大海图"
            onClick={() => vtsStore.sendMapCommand('zoom_in')}
          >
            <Icon name="plus" />
          </button>
          <button
            type="button"
            className="vts-map-tool"
            title="缩小海图"
            onClick={() => vtsStore.sendMapCommand('zoom_out')}
          >
            <Icon name="minus" />
          </button>
        </div>
      </div>

      {/* 左下航海 HUD：坐标 + 船型图例（AIS 模式）或水深图例（航线模式） */}
      {!state.bottomTrayOpen && (
        <div className={drawerOpen ? 'vts-hud-bottom shifted' : 'vts-hud-bottom'}>
          <div className="vts-hud-coords">
            <span className="vts-status-dot" />
            {state.cursorLatLon ? (
              <code className="vts-mono">{formatDms(state.cursorLatLon[0], state.cursorLatLon[1])}</code>
            ) : (
              <span>移动鼠标查看经纬度</span>
            )}
          </div>

          {state.weatherField !== 'none' ? (
            <div className="vts-depth-legend" aria-label="ERA5 气象色带图例">
              <strong style={{ fontSize: '10.5px', color: 'var(--vts-text)' }}>
                {state.weatherField === 'wind' ? '10m风' : state.weatherField === 'wave' ? '有效波高' : '涌浪'}
              </strong>
              {getWeatherLegendStops(state.weatherField, state.windUnit).map((stop) => (
                <span key={stop.label} className="vts-legend-item vts-mono">
                  <i className="sw" style={{ background: stop.color }} />
                  {stop.label}
                </span>
              ))}
              {state.weatherFieldData?.matched_time && (
                <span className="vts-hud-meta vts-mono">{state.weatherFieldData.matched_time.slice(5, 16)} UTC</span>
              )}
            </div>
          ) : state.deltaLayerVisible &&
            ((state.compareKind === 'typhoon' && state.typhoonCompareData?.status === 'ok') ||
              (state.compareKind === 'periods' && state.periodCompareData)) ? (
            (() => {
              const activeDiff =
                state.compareKind === 'typhoon'
                  ? state.typhoonCompareDiffView === 'after'
                    ? state.typhoonCompareData?.after_vs_before
                    : state.typhoonCompareData?.during_vs_before
                  : state.periodCompareData;
              if (!activeDiff) return null;
              return (
                <div className="vts-depth-legend" aria-label="密度变化图例">
                  <strong style={{ fontSize: '10.5px', color: 'var(--vts-text)' }}>
                    Δ{SPATIAL_METRIC_META[activeDiff.metric].short}
                  </strong>
                  {getDeltaLegendStops(
                    activeDiff.metric,
                    activeDiff.delta_stats.p95_abs || activeDiff.delta_stats.max_abs || 1,
                  ).map((stop) => (
                    <span key={stop.label} className="vts-legend-item vts-mono">
                      <i className="sw" style={{ background: stop.color }} />
                      {stop.label}
                    </span>
                  ))}
                  <span className="vts-hud-meta vts-mono">蓝减 / 红增</span>
                </div>
              );
            })()
          ) : state.spatialGridVisible && state.spatialGridData && state.spatialGridData.cells.length > 0 ? (
            <div className="vts-depth-legend" aria-label="空间统计网格图例">
              <strong style={{ fontSize: '10.5px', color: 'var(--vts-text)' }}>
                {SPATIAL_METRIC_META[state.spatialGridMetric].short}({state.spatialGridCellDeg}°)
              </strong>
              {getSpatialLegendStops(
                state.spatialGridMetric,
                state.spatialGridData.value_stats.p95 ?? state.spatialGridData.value_stats.max ?? 10,
              ).map((stop) => (
                <span key={stop.label} className="vts-legend-item vts-mono">
                  <i className="sw" style={{ background: stop.color }} />
                  {stop.label}
                </span>
              ))}
              <span className="vts-hud-meta vts-mono">
                {state.spatialGridData.totals.total_cells} 格 · 点击网格查船
              </span>
            </div>
          ) : state.mode === 's100' ? (
            <>
              <div className="vts-depth-legend" aria-label="水深面图例">
                <span className="vts-legend-item"><i className="sw d2" />0-2m</span>
                <span className="vts-legend-item"><i className="sw d5" />2-5m</span>
                <span className="vts-legend-item"><i className="sw d10" />5-10m</span>
                <span className="vts-legend-item"><i className="sw d20" />&gt;10m</span>
              </div>
              {chartMeta && (
                <span className="vts-hud-meta" title={chartMeta.cells.join(' · ')}>
                  S-101 ({chartMeta.cells.length}幅) + S-102 (5m)
                </span>
              )}
            </>
          ) : (
            <>
              <div className="vts-depth-legend" aria-label="AIS 船型图例">
                {(['Container', 'Tanker', 'Bulk', 'Gas_Carrier', 'General_Cargo'] as const).map((cls) => (
                  <span key={cls} className="vts-legend-item">
                    <i className="sw" style={{ background: SHIP_CLASS_COLORS[cls] }} />
                    {SHIP_CLASS_LABELS[cls]}
                  </span>
                ))}
              </div>
              {state.aisMeta && (
                <span className="vts-hud-meta vts-mono">
                  AIS {formatUtcShort(state.aisMeta.time_range.min_time)} ~ {formatUtcShort(state.aisMeta.time_range.max_time)}
                </span>
              )}
            </>
          )}

          {state.aisAtTime && (
            <button
              type="button"
              className="vts-hud-timeline-btn"
              onClick={() => vtsStore.openBottomTray('timeline')}
              title="展开底部全局 UTC 时间轴与航速曲线"
            >
              <Icon name="clock" />
              <span>时间轴</span>
            </button>
          )}
        </div>
      )}
    </>
  );
}
