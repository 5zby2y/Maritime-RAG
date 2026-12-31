import { useMemo, useState } from 'react';
import {
  fmtFixed,
  getDeltaLegendStops,
  SHIP_CLASS_COLORS,
  SHIP_CLASS_LABELS,
  SPATIAL_METRIC_META,
} from '../../lib/mapLayers';
import {
  exportDeltaGridCsv,
  exportDeltaGridGeoJson,
  exportJsonReport,
} from '../../lib/spatialExport';
import { vtsStore, type VtsState } from '../../lib/vtsStore';
import type {
  CorridorShiftInfo,
  MapContextChip,
  SavedAnalysisSnapshot,
  SpatialGridMetric,
  SpatialKpiDeltas,
  TyphoonStageDiff,
} from '../../types/vts';
import Icon from '../Icon';
import UtcDateTimePicker from './UtcDateTimePicker';

interface Props {
  state: VtsState;
  onAskNow: (question: string, context?: MapContextChip | null) => void;
}

const COMPARE_METRICS: SpatialGridMetric[] = ['density', 'activity_hours', 'distance_nm', 'mean_speed'];
const STEP_OPTS = [0.05, 0.1, 0.25, 0.5] as const;

const PRESET_COMPARE_AREAS: Array<{
  id: string;
  name: string;
  bbox: [number, number, number, number];
}> = [
  { id: 'preset_tw_north', name: '台湾海峡北段', bbox: [118.6, 24.4, 121.2, 26.2] },
  { id: 'preset_tw_south', name: '台湾海峡南段', bbox: [117.4, 22.4, 120.2, 24.4] },
  { id: 'preset_xiamen', name: '厦门港及近海', bbox: [117.7, 24.0, 118.8, 24.9] },
  { id: 'preset_kaohsiung', name: '高雄港及近海', bbox: [119.7, 22.1, 120.8, 23.0] },
];

function fmtDelta(val: number | null | undefined, unit = '', digits = 1): string {
  if (val == null || !Number.isFinite(val)) return '-';
  const sign = val > 0 ? '+' : '';
  return `${sign}${digits === 0 ? Math.round(val) : val.toFixed(digits)}${unit}`;
}

function fmtPct(pct: number | null | undefined): string {
  if (pct == null || !Number.isFinite(pct)) return '';
  return ` (${pct > 0 ? '+' : ''}${pct.toFixed(1)}%)`;
}

function deltaToneClass(val: number | null | undefined): string {
  if (val == null || Math.abs(val) <= 1e-6) return '';
  return val > 0 ? 'vts-delta-pos' : 'vts-delta-neg';
}

function CorridorShiftCard({
  shift,
  metric,
  labelA,
  labelB,
}: {
  shift: CorridorShiftInfo;
  metric: SpatialGridMetric;
  labelA: string;
  labelB: string;
}) {
  const [axis, setAxis] = useState<'lon' | 'lat'>('lon');
  const profile = axis === 'lon' ? shift.lon_profile : shift.lat_profile;
  const maxBandVal = Math.max(1, ...profile.flatMap((b) => [b.val_a, b.val_b]));
  const unit = SPATIAL_METRIC_META[metric].unit;

  return (
    <div className="vts-subcard compact">
      <div className="vts-section-head">
        <strong>航路空间偏移分析 (C18)</strong>
        <div className="vts-preset-pills">
          <button
            type="button"
            className={axis === 'lon' ? 'vts-pill-mini active' : 'vts-pill-mini'}
            onClick={() => setAxis('lon')}
          >
            经度断面
          </button>
          <button
            type="button"
            className={axis === 'lat' ? 'vts-pill-mini active' : 'vts-pill-mini'}
            onClick={() => setAxis('lat')}
          >
            纬度断面
          </button>
        </div>
      </div>

      {shift.centroid ? (
        <div className="vts-centroid-banner vts-mono">
          <span>
            交通活动质心偏移 <b>{shift.centroid.shift_nm.toFixed(1)} nm</b> · 方向{' '}
            <b>{shift.centroid.direction_label}</b> ({shift.centroid.bearing_deg}°)
          </span>
          <small>
            {shift.centroid.from_lat.toFixed(2)}°N, {shift.centroid.from_lon.toFixed(2)}°E →{' '}
            {shift.centroid.to_lat.toFixed(2)}°N, {shift.centroid.to_lon.toFixed(2)}°E（图中紫虚线）
          </small>
        </div>
      ) : (
        <div className="vts-muted-line">两期有效网格不足，暂无质心偏移矢量</div>
      )}

      {profile.length > 0 && (
        <div className="vts-corridor-bars">
          <div className="vts-corridor-legend">
            <span>
              <i style={{ background: '#0284c7' }} />
              {labelA}
            </span>
            <span>
              <i style={{ background: '#ea580c' }} />
              {labelB}
            </span>
          </div>
          {profile.slice(0, 8).map((b) => (
            <div key={b.band} className="vts-corridor-row">
              <span className="vts-corridor-band vts-mono">{b.band}</span>
              <div className="vts-corridor-tracks">
                <div className="vts-corridor-bar a" style={{ width: `${Math.min(100, (b.val_a / maxBandVal) * 100)}%` }} />
                <div className="vts-corridor-bar b" style={{ width: `${Math.min(100, (b.val_b / maxBandVal) * 100)}%` }} />
              </div>
              <span className={`vts-corridor-diff vts-mono ${deltaToneClass(b.delta)}`}>
                {b.delta > 0 ? '+' : ''}
                {b.delta.toFixed(0)}
              </span>
            </div>
          ))}
        </div>
      )}

      {(shift.top_increased_cells.length > 0 || shift.top_decreased_cells.length > 0) && (
        <div className="vts-grid-2">
          <div>
            <small className="vts-delta-pos">增幅 Top 3 通道格</small>
            <div className="vts-hotspot-mini-list">
              {shift.top_increased_cells.slice(0, 3).map((c) => (
                <button
                  key={c.cell_id}
                  type="button"
                  className="vts-hotspot-mini-btn vts-mono"
                  onClick={() => vtsStore.flyToBounds(c.bbox)}
                >
                  <span>
                    {c.center_lat.toFixed(2)}°N, {c.center_lon.toFixed(2)}°E
                  </span>
                  <b className="vts-delta-pos">
                    +{metric === 'density' ? Math.round(c.delta) : c.delta.toFixed(1)}
                    {unit}
                  </b>
                </button>
              ))}
            </div>
          </div>
          <div>
            <small className="vts-delta-neg">减幅 Top 3 通道格</small>
            <div className="vts-hotspot-mini-list">
              {shift.top_decreased_cells.slice(0, 3).map((c) => (
                <button
                  key={c.cell_id}
                  type="button"
                  className="vts-hotspot-mini-btn vts-mono"
                  onClick={() => vtsStore.flyToBounds(c.bbox)}
                >
                  <span>
                    {c.center_lat.toFixed(2)}°N, {c.center_lon.toFixed(2)}°E
                  </span>
                  <b className="vts-delta-neg">
                    {metric === 'density' ? Math.round(c.delta) : c.delta.toFixed(1)}
                    {unit}
                  </b>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function DeltaSummaryBlock({
  diff,
  labelA,
  labelB,
  exportStem,
  kpis,
}: {
  diff: TyphoonStageDiff;
  labelA: string;
  labelB: string;
  exportStem: string;
  kpis?: SpatialKpiDeltas;
}) {
  const dKpi = kpis || diff.kpi_deltas;
  const maxRef = diff.delta_stats.p95_abs || diff.delta_stats.max_abs || 1;
  return (
    <>
      <div className="vts-subcard compact">
        <div className="vts-section-head">
          <label className="vts-inline-check">
            <input
              type="checkbox"
              checked={vtsStore.snapshot().deltaLayerVisible}
              onChange={(e) => vtsStore.setDeltaLayerVisible(e.target.checked)}
            />
            <strong>叠加密度变化热力图 (C16)</strong>
          </label>
          <span className="vts-muted-line vts-mono">
            +{diff.delta_stats.increased_cells} / -{diff.delta_stats.decreased_cells} 格
          </span>
        </div>

        <div className="vts-grid-legend-strip">
          {getDeltaLegendStops(diff.metric, maxRef).map((s) => (
            <span key={s.label} className="vts-legend-item vts-mono">
              <i className="sw" style={{ background: s.color }} />
              {s.label}
            </span>
          ))}
        </div>

        <div className="vts-grid-cell-kpis vts-mono">
          <div>
            <small>去重船数变化</small>
            <b className={deltaToneClass(dKpi.vessels_delta)}>
              {fmtDelta(dKpi.vessels_delta, ' 艘', 0)}
              {fmtPct(dKpi.vessels_pct)}
            </b>
          </div>
          <div>
            <small>活动船时变化</small>
            <b className={deltaToneClass(dKpi.activity_hours_delta)}>
              {fmtDelta(dKpi.activity_hours_delta, ' h', 1)}
              {fmtPct(dKpi.activity_hours_pct)}
            </b>
          </div>
          <div>
            <small>航行距离变化</small>
            <b className={deltaToneClass(dKpi.distance_nm_delta)}>
              {fmtDelta(dKpi.distance_nm_delta, ' nm', 0)}
              {fmtPct(dKpi.distance_nm_pct)}
            </b>
          </div>
          <div>
            <small>加权均速变化</small>
            <b className={deltaToneClass(dKpi.mean_speed_delta)}>
              {fmtDelta(dKpi.mean_speed_delta, ' kn', 2)}
            </b>
          </div>
        </div>

        <div className="vts-action-bar">
          <button
            type="button"
            className="vts-chip-btn"
            onClick={() =>
              exportDeltaGridGeoJson(diff.delta_cells, {
                title: exportStem,
                metric: diff.metric,
                labelA,
                labelB,
              })
            }
          >
            <Icon name="download" />
            <span>导出变化 GeoJSON</span>
          </button>
          <button
            type="button"
            className="vts-chip-btn"
            onClick={() => exportDeltaGridCsv(diff.delta_cells, exportStem)}
          >
            导出变化 CSV
          </button>
        </div>
      </div>

      <CorridorShiftCard shift={diff.corridor_shift} metric={diff.metric} labelA={labelA} labelB={labelB} />
    </>
  );
}

export function SpatialCompareTab({ state, onAskNow }: Props) {
  const minTimeUtc = state.aisMeta?.time_range?.min_time;
  const maxTimeUtc = state.aisMeta?.time_range?.max_time;

  const [useCurrentArea, setUseCurrentArea] = useState(Boolean(state.analysisRect));
  const [startA, setStartA] = useState('2023-07-23 00:00:00');
  const [endA, setEndA] = useState('2023-07-25 00:00:00');
  const [startB, setStartB] = useState('2023-07-26 00:00:00');
  const [endB, setEndB] = useState('2023-07-28 00:00:00');

  const linkedTyphoons = useMemo(
    () => state.typhoons.filter((t) => t.ais_linked),
    [state.typhoons],
  );
  const defaultStormSid =
    state.selectedTyphoon?.ais_linked
      ? state.selectedTyphoon.sid
      : linkedTyphoons[0]?.sid || state.typhoons[0]?.sid || 'DOKSURI';
  const [stormInput, setStormInput] = useState('');
  const effectiveStorm = stormInput || defaultStormSid;
  const [stageHours, setStageHours] = useState(48);

  // C15 双区域候选列表（已保存海域 + 当前绘制区 + 内置台湾海峡对照区）
  const areaChoices = useMemo(() => {
    const out: Array<{
      id: string;
      name: string;
      bbox?: [number, number, number, number];
      polygon?: [number, number][];
      circle?: { lat: number; lon: number; radius_nm: number };
    }> = [];
    if (state.analysisRect) {
      out.push({
        id: '__current__',
        name: `当前研究区 (${state.analysisRect.shape === 'circle' ? '圆' : state.analysisRect.shape === 'polygon' ? '多边形' : '矩形'})`,
        bbox: state.analysisRect.bbox,
        polygon: state.analysisRect.polygon,
        circle: state.analysisRect.circle,
      });
    }
    state.savedStudyAreas.forEach((a) => {
      out.push({
        id: a.id,
        name: `[已存] ${a.name}`,
        bbox: a.bbox,
        polygon: a.polygon,
        circle: a.circle,
      });
    });
    PRESET_COMPARE_AREAS.forEach((p) => {
      out.push({ id: p.id, name: p.name, bbox: p.bbox });
    });
    return out;
  }, [state.analysisRect, state.savedStudyAreas]);

  const [areaAId, setAreaAId] = useState(() => (state.analysisRect ? '__current__' : 'preset_tw_north'));
  const [areaBId, setAreaBId] = useState('preset_tw_south');

  const kind = state.compareKind;

  return (
    <>
      {/* 三大时空对比模式切换 */}
      <div className="vts-segmented" role="tablist" aria-label="时空对比类型">
        <button
          type="button"
          role="tab"
          aria-selected={kind === 'typhoon'}
          className={kind === 'typhoon' ? 'active' : ''}
          onClick={() => vtsStore.setCompareKind('typhoon')}
        >
          台风前后 (C17)
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={kind === 'periods'}
          className={kind === 'periods' ? 'active' : ''}
          onClick={() => vtsStore.setCompareKind('periods')}
        >
          双时段 (C14)
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={kind === 'areas'}
          className={kind === 'areas' ? 'active' : ''}
          onClick={() => vtsStore.setCompareKind('areas')}
        >
          双区域 (C15)
        </button>
      </div>

      {/* 公共网格指标与步长参数（台风/双时段共用） */}
      {kind !== 'areas' && (
        <div className="vts-subcard compact">
          <div className="vts-grid-metric-tabs">
            {COMPARE_METRICS.map((m) => (
              <button
                key={m}
                type="button"
                className={state.compareMetric === m ? 'vts-chip-btn primary' : 'vts-chip-btn'}
                onClick={() => vtsStore.setCompareMetric(m)}
              >
                {SPATIAL_METRIC_META[m].short}
              </button>
            ))}
          </div>
          <div className="vts-grid-2">
            <label className="vts-input-group">
              <span>对比网格步长</span>
              <select
                value={state.compareCellDeg}
                onChange={(e) => vtsStore.setCompareCellDeg(Number(e.target.value))}
              >
                {STEP_OPTS.map((d) => (
                  <option key={d} value={d}>
                    {d}°
                  </option>
                ))}
              </select>
            </label>
            <label className="vts-inline-check" style={{ alignSelf: 'end', paddingBottom: 6 }}>
              <input
                type="checkbox"
                disabled={!state.analysisRect}
                checked={useCurrentArea && Boolean(state.analysisRect)}
                onChange={(e) => setUseCurrentArea(e.target.checked)}
              />
              <span>{state.analysisRect ? '限定当前研究区' : '全海域 (未绘区)'}</span>
            </label>
          </div>
        </div>
      )}

      {/* ==================== C17: 台风前 / 中 / 后三阶段对比 ==================== */}
      {kind === 'typhoon' && (
        <>
          <div className="vts-subcard compact">
            <div className="vts-grid-2">
              <label className="vts-input-group">
                <span>选择联动台风</span>
                <select value={effectiveStorm} onChange={(e) => setStormInput(e.target.value)}>
                  {linkedTyphoons.length > 0 ? (
                    linkedTyphoons.map((t) => (
                      <option key={t.sid} value={t.sid}>
                        {t.name} ({t.start_time.slice(0, 10)})
                      </option>
                    ))
                  ) : (
                    <option value="DOKSURI">DOKSURI (2023-07)</option>
                  )}
                </select>
              </label>
              <label className="vts-input-group">
                <span>单阶段时长</span>
                <select value={stageHours} onChange={(e) => setStageHours(Number(e.target.value))}>
                  <option value={24}>24 小时 / 阶段</option>
                  <option value={48}>48 小时 / 阶段</option>
                  <option value={72}>72 小时 / 阶段</option>
                </select>
              </label>
            </div>
            <div className="vts-action-bar">
              <button
                type="button"
                className="vts-btn-primary sm"
                disabled={state.compareLoading}
                onClick={() =>
                  void vtsStore.runTyphoonCompare({
                    storm: effectiveStorm,
                    stageHours,
                    useCurrentArea: useCurrentArea && Boolean(state.analysisRect),
                  })
                }
              >
                {state.compareLoading ? '正在对比三阶段…' : '执行台风前/中/后对比'}
              </button>
              {state.typhoonCompareData && (
                <button
                  type="button"
                  className="vts-chip-btn"
                  onClick={() =>
                    exportJsonReport(
                      `typhoon_compare_${state.typhoonCompareData!.storm.name}.json`,
                      state.typhoonCompareData!,
                    )
                  }
                >
                  导出 JSON
                </button>
              )}
            </div>
          </div>

          {state.compareError && <div className="vts-banner error">{state.compareError}</div>}

          {state.typhoonCompareData && state.typhoonCompareData.status === 'outside_coverage' && (
            <div className="vts-banner warn">{state.typhoonCompareData.message}</div>
          )}

          {state.typhoonCompareData && state.typhoonCompareData.status === 'ok' && state.typhoonCompareData.stages && (
            <>
              <div className="vts-subcard compact">
                <div className="vts-section-head">
                  <strong>台风 {state.typhoonCompareData.storm.name} 三阶段交通统计</strong>
                  <button
                    type="button"
                    className="vts-mini-link"
                    onClick={() => {
                      const d = state.typhoonCompareData!;
                      const st = d.stages!;
                      onAskNow(
                        `请解读台风 ${d.storm.name} 影响前（${st.before.totals.total_vessels}艘 / ${st.before.totals.total_activity_hours.toFixed(0)}船时）、影响中（${st.during.totals.total_vessels}艘 / ${st.during.totals.total_activity_hours.toFixed(0)}船时）与影响后（${st.after.totals.total_vessels}艘 / ${st.after.totals.total_activity_hours.toFixed(0)}船时）的海上交通密度与航路质心偏移特征。`,
                      );
                    }}
                  >
                    AI 解读
                  </button>
                </div>

                <div className="vts-compare-table-wrap">
                  <table className="vts-compare-table vts-mono">
                    <thead>
                      <tr>
                        <th>阶段</th>
                        <th>船数</th>
                        <th>船时 (h)</th>
                        <th>航程 (nm)</th>
                        <th>均速</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(['before', 'during', 'after'] as const).map((sk) => {
                        const s = state.typhoonCompareData!.stages![sk];
                        return (
                          <tr key={sk}>
                            <td>
                              <b>{s.label}</b>
                              <div className="vts-stage-time">
                                {s.time_window.start_time.slice(5, 13)}~{s.time_window.end_time.slice(5, 13)} ({s.duration_hours}h)
                              </div>
                            </td>
                            <td>{s.totals.total_vessels}</td>
                            <td>{s.totals.total_activity_hours.toFixed(0)}</td>
                            <td>{s.totals.total_distance_nm.toFixed(0)}</td>
                            <td>{fmtFixed(s.totals.weighted_mean_speed_kn, 1, 'kn')}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {(state.typhoonCompareData.notes || []).length > 0 && (
                  <div className="vts-method-note">{state.typhoonCompareData.notes!.join('；')}</div>
                )}

                <div className="vts-segmented" style={{ marginTop: 6 }}>
                  <button
                    type="button"
                    className={state.typhoonCompareDiffView === 'during' ? 'active' : ''}
                    onClick={() => vtsStore.setTyphoonCompareDiffView('during')}
                  >
                    影响中 vs 影响前
                  </button>
                  <button
                    type="button"
                    className={state.typhoonCompareDiffView === 'after' ? 'active' : ''}
                    onClick={() => vtsStore.setTyphoonCompareDiffView('after')}
                  >
                    影响后 vs 影响前
                  </button>
                </div>
              </div>

              {(() => {
                const diff =
                  state.typhoonCompareDiffView === 'after'
                    ? state.typhoonCompareData.after_vs_before
                    : state.typhoonCompareData.during_vs_before;
                if (!diff) return null;
                return (
                  <DeltaSummaryBlock
                    diff={diff}
                    labelA="台风前"
                    labelB={state.typhoonCompareDiffView === 'after' ? '台风后' : '台风中'}
                    exportStem={`typhoon_${state.typhoonCompareData.storm.name}_${state.typhoonCompareDiffView}_vs_before`}
                  />
                );
              })()}
            </>
          )}
        </>
      )}

      {/* ==================== C14: 同区域双时段对比 ==================== */}
      {kind === 'periods' && (
        <>
          <div className="vts-subcard compact">
            <div className="vts-section-head">
              <span>基期 A（UTC）</span>
              <button
                type="button"
                className="vts-mini-link"
                onClick={() => {
                  setStartA('2023-07-23 00:00:00');
                  setEndA('2023-07-25 00:00:00');
                  setStartB('2023-07-26 00:00:00');
                  setEndB('2023-07-28 00:00:00');
                }}
              >
                填入杜苏芮前/中示例
              </button>
            </div>
            <div className="vts-grid-2">
              <UtcDateTimePicker value={startA} min={minTimeUtc} max={maxTimeUtc} onChange={setStartA} label="A 起始" />
              <UtcDateTimePicker value={endA} min={minTimeUtc} max={maxTimeUtc} onChange={setEndA} label="A 结束" />
            </div>
            <div className="vts-section-head" style={{ marginTop: 4 }}>
              <span>对比期 B（UTC）</span>
            </div>
            <div className="vts-grid-2">
              <UtcDateTimePicker value={startB} min={minTimeUtc} max={maxTimeUtc} onChange={setStartB} label="B 起始" />
              <UtcDateTimePicker value={endB} min={minTimeUtc} max={maxTimeUtc} onChange={setEndB} label="B 结束" />
            </div>
            <div className="vts-action-bar">
              <button
                type="button"
                className="vts-btn-primary sm"
                disabled={state.compareLoading}
                onClick={() =>
                  void vtsStore.runPeriodCompare({
                    startA,
                    endA,
                    startB,
                    endB,
                    useCurrentArea: useCurrentArea && Boolean(state.analysisRect),
                  })
                }
              >
                {state.compareLoading ? '正在对比两期…' : '执行双时段对比'}
              </button>
              {state.periodCompareData && (
                <button
                  type="button"
                  className="vts-chip-btn"
                  onClick={() =>
                    exportJsonReport(
                      `period_compare_${state.periodCompareData!.period_a.time_window.start_time.slice(0, 10)}.json`,
                      state.periodCompareData!,
                    )
                  }
                >
                  导出 JSON
                </button>
              )}
            </div>
          </div>

          {state.compareError && <div className="vts-banner error">{state.compareError}</div>}

          {state.periodCompareData && (
            <>
              <div className="vts-compare-table-wrap">
                <table className="vts-compare-table vts-mono">
                  <thead>
                    <tr>
                      <th>指标</th>
                      <th>基期 A</th>
                      <th>对比期 B</th>
                      <th>变化 Δ</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>去重船数</td>
                      <td>{state.periodCompareData.period_a.totals.total_vessels}</td>
                      <td>{state.periodCompareData.period_b.totals.total_vessels}</td>
                      <td className={deltaToneClass(state.periodCompareData.kpi_deltas.vessels_delta)}>
                        {fmtDelta(state.periodCompareData.kpi_deltas.vessels_delta, '', 0)}
                      </td>
                    </tr>
                    <tr>
                      <td>活动船时 (h)</td>
                      <td>{state.periodCompareData.period_a.totals.total_activity_hours.toFixed(1)}</td>
                      <td>{state.periodCompareData.period_b.totals.total_activity_hours.toFixed(1)}</td>
                      <td className={deltaToneClass(state.periodCompareData.kpi_deltas.activity_hours_delta)}>
                        {fmtDelta(state.periodCompareData.kpi_deltas.activity_hours_delta, '', 1)}
                      </td>
                    </tr>
                    <tr>
                      <td>航行距离 (nm)</td>
                      <td>{state.periodCompareData.period_a.totals.total_distance_nm.toFixed(0)}</td>
                      <td>{state.periodCompareData.period_b.totals.total_distance_nm.toFixed(0)}</td>
                      <td className={deltaToneClass(state.periodCompareData.kpi_deltas.distance_nm_delta)}>
                        {fmtDelta(state.periodCompareData.kpi_deltas.distance_nm_delta, '', 0)}
                      </td>
                    </tr>
                    <tr>
                      <td>加权均速 (kn)</td>
                      <td>{fmtFixed(state.periodCompareData.period_a.totals.weighted_mean_speed_kn, 1)}</td>
                      <td>{fmtFixed(state.periodCompareData.period_b.totals.weighted_mean_speed_kn, 1)}</td>
                      <td className={deltaToneClass(state.periodCompareData.kpi_deltas.mean_speed_delta)}>
                        {fmtDelta(state.periodCompareData.kpi_deltas.mean_speed_delta, '', 2)}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <DeltaSummaryBlock
                diff={state.periodCompareData}
                labelA={state.periodCompareData.period_a.label}
                labelB={state.periodCompareData.period_b.label}
                exportStem={`period_delta_${state.periodCompareData.period_a.time_window.start_time.slice(0, 10)}_vs_${state.periodCompareData.period_b.time_window.start_time.slice(0, 10)}`}
              />
            </>
          )}
        </>
      )}

      {/* ==================== C15: 同时段双区域对比 ==================== */}
      {kind === 'areas' && (
        <>
          <div className="vts-subcard compact">
            <div className="vts-muted-line vts-mono">
              统一 UTC 时段：{state.aisWindowStart.slice(5, 16)} ~ {state.aisWindowEnd.slice(5, 16)}
            </div>
            <div className="vts-grid-2">
              <label className="vts-input-group">
                <span>研究区域 A</span>
                <select value={areaAId} onChange={(e) => setAreaAId(e.target.value)}>
                  {areaChoices.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="vts-input-group">
                <span>研究区域 B</span>
                <select value={areaBId} onChange={(e) => setAreaBId(e.target.value)}>
                  {areaChoices.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.name}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <div className="vts-action-bar">
              <button
                type="button"
                className="vts-btn-primary sm"
                disabled={state.compareLoading}
                onClick={() => {
                  const a = areaChoices.find((x) => x.id === areaAId) || areaChoices[0];
                  const b = areaChoices.find((x) => x.id === areaBId) || areaChoices[1] || areaChoices[0];
                  if (!a || !b) return;
                  void vtsStore.runAreaCompare({ areaA: a, areaB: b });
                }}
              >
                {state.compareLoading ? '正在对比两海域…' : '执行双区域对比'}
              </button>
              {state.areaCompareData && (
                <button
                  type="button"
                  className="vts-chip-btn"
                  onClick={() =>
                    exportJsonReport(
                      `area_compare_${state.areaCompareData!.time_window.start_time.slice(0, 10)}.json`,
                      state.areaCompareData!,
                    )
                  }
                >
                  导出 JSON
                </button>
              )}
            </div>
          </div>

          {state.compareError && <div className="vts-banner error">{state.compareError}</div>}

          {state.areaCompareData && (
            <div className="vts-subcard compact">
              <div className="vts-section-head">
                <strong>双区域综合指标对照</strong>
                <span className="vts-muted-line">含面积归一化强度</span>
              </div>
              <div className="vts-compare-table-wrap">
                <table className="vts-compare-table vts-mono">
                  <thead>
                    <tr>
                      <th>指标</th>
                      <th>{state.areaCompareData.area_a.name.slice(0, 8)}</th>
                      <th>{state.areaCompareData.area_b.name.slice(0, 8)}</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>海域面积 (nm²)</td>
                      <td>{state.areaCompareData.area_a.area_nm2.toFixed(0)}</td>
                      <td>{state.areaCompareData.area_b.area_nm2.toFixed(0)}</td>
                    </tr>
                    <tr>
                      <td>去重船数</td>
                      <td>{state.areaCompareData.area_a.totals.total_vessels}</td>
                      <td>{state.areaCompareData.area_b.totals.total_vessels}</td>
                    </tr>
                    <tr>
                      <td>单位密度 (艘/100nm²)</td>
                      <td>{state.areaCompareData.area_a.vessels_per_100nm2.toFixed(1)}</td>
                      <td>{state.areaCompareData.area_b.vessels_per_100nm2.toFixed(1)}</td>
                    </tr>
                    <tr>
                      <td>活动船时 (h)</td>
                      <td>{state.areaCompareData.area_a.totals.total_activity_hours.toFixed(1)}</td>
                      <td>{state.areaCompareData.area_b.totals.total_activity_hours.toFixed(1)}</td>
                    </tr>
                    <tr>
                      <td>加权均速 (kn)</td>
                      <td>{fmtFixed(state.areaCompareData.area_a.totals.weighted_mean_speed_kn, 1)}</td>
                      <td>{fmtFixed(state.areaCompareData.area_b.totals.weighted_mean_speed_kn, 1)}</td>
                    </tr>
                    <tr>
                      <td>进 / 出 / 完整通过</td>
                      <td>
                        {state.areaCompareData.area_a.flow_summary.total_entries}/
                        {state.areaCompareData.area_a.flow_summary.total_exits}/
                        {state.areaCompareData.area_a.flow_summary.total_transits}
                      </td>
                      <td>
                        {state.areaCompareData.area_b.flow_summary.total_entries}/
                        {state.areaCompareData.area_b.flow_summary.total_exits}/
                        {state.areaCompareData.area_b.flow_summary.total_transits}
                      </td>
                    </tr>
                    <tr>
                      <td>停留船数 / 停留时长</td>
                      <td>
                        {state.areaCompareData.area_a.dwell_summary.dwelling_vessel_count}艘 /{' '}
                        {state.areaCompareData.area_a.dwell_summary.total_dwell_hours.toFixed(1)}h
                      </td>
                      <td>
                        {state.areaCompareData.area_b.dwell_summary.dwelling_vessel_count}艘 /{' '}
                        {state.areaCompareData.area_b.dwell_summary.total_dwell_hours.toFixed(1)}h
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <div className="vts-grid-2" style={{ marginTop: 6 }}>
                {[state.areaCompareData.area_a, state.areaCompareData.area_b].map((side) => (
                  <div key={side.name} className="vts-filter-group">
                    <small>{side.name} 船型</small>
                    <div className="vts-filter-chips">
                      {Object.entries(side.ship_type_counts)
                        .slice(0, 4)
                        .map(([cls, cnt]) => (
                          <span key={cls} className="vts-stat-chip">
                            <i style={{ background: SHIP_CLASS_COLORS[cls] || SHIP_CLASS_COLORS.Unknown }} />
                            {SHIP_CLASS_LABELS[cls] || cls} <b className="vts-mono">{cnt}</b>
                          </span>
                        ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </>
  );
}

// =========================================================================
// C19: 分析结果与查询方案保存与一键复现页签
// =========================================================================
const SNAP_KIND_LABELS: Record<SavedAnalysisSnapshot['kind'], string> = {
  grid: '密度网格',
  area: '区域分析',
  compare_periods: '双时段对比',
  compare_areas: '双区域对比',
  compare_typhoon: '台风前后对比',
};

export function SavedAnalysesTab({ state }: { state: VtsState }) {
  const [nameInput, setNameInput] = useState('');

  return (
    <>
      <div className="vts-subcard compact">
        <div className="vts-section-head">
          <strong>保存当前空间分析方案 (C19)</strong>
        </div>
        <div className="vts-muted-line">
          保存当前的 UTC 时间窗、筛选条件、研究区域、网格分辨率及对比配置，随时一键复现计算与图面。
        </div>
        <form
          className="vts-inline-form"
          onSubmit={(e) => {
            e.preventDefault();
            vtsStore.saveCurrentAnalysis(nameInput);
            setNameInput('');
          }}
        >
          <input
            type="text"
            maxLength={36}
            placeholder="输入方案名（如 杜苏芮台湾海峡密度对比）…"
            value={nameInput}
            onChange={(e) => setNameInput(e.target.value)}
          />
          <button type="submit" className="vts-chip-btn primary">
            保存方案
          </button>
        </form>
      </div>

      {state.savedAnalyses.length === 0 ? (
        <div className="vts-empty-state">
          <p>暂无已保存的空间分析方案</p>
          <small>在完成密度网格、自定义区域或台风前后对比后，可在此命名存档并随时复现。</small>
        </div>
      ) : (
        <div className="vts-vessel-list">
          {state.savedAnalyses.map((item) => (
            <div key={item.id} className="vts-screen-vessel-card">
              <div className="vts-vr-top">
                <span className="vts-vr-title">
                  <span className="vts-shape-pill">{SNAP_KIND_LABELS[item.kind]}</span>
                  <strong>{item.name}</strong>
                </span>
                <button
                  type="button"
                  className="vts-icon-btn xs"
                  title="删除存档"
                  onClick={() => vtsStore.deleteSavedAnalysis(item.id)}
                >
                  ×
                </button>
              </div>
              <div className="vts-muted-line vts-mono">{item.summary}</div>
              <div className="vts-screen-actions">
                <button
                  type="button"
                  className="vts-chip-btn primary"
                  onClick={() => vtsStore.restoreSavedAnalysis(item.id)}
                >
                  一键复现
                </button>
                <span className="vts-muted-line vts-mono" style={{ marginLeft: 'auto' }}>
                  {item.savedAt.slice(0, 16)}
                </span>
              </div>
            </div>
          ))}
        </div>
      )}
    </>
  );
}
