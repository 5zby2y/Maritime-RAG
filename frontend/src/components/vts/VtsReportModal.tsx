import { fmtFixed, shipClassColor, shipClassLabel } from '../../lib/mapLayers';
import { exportAreaReportMarkdown, exportJsonReport } from '../../lib/spatialExport';
import { vtsStore, type VtsState } from '../../lib/vtsStore';
import type { MapContextChip } from '../../types/vts';
import Icon from '../Icon';

interface Props {
  state: VtsState;
  onAskNow: (question: string, context?: MapContextChip | null) => void;
}

export default function VtsReportModal({ state, onAskNow }: Props) {
  if (!state.areaReportModalOpen) return null;
  const rep = state.areaReport;

  return (
    <div
      className="vts-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="自定义区域海上交通分析报告"
      onClick={() => vtsStore.closeAreaReportModal()}
    >
      <div className="vts-report-modal" onClick={(e) => e.stopPropagation()}>
        <header className="vts-report-head">
          <div>
            <h2>{rep ? `区域交通分析报告 · ${rep.area_name}` : '正在生成区域分析报告…'}</h2>
            {rep && (
              <p className="vts-mono">
                {rep.time_window.start_time.slice(0, 16)} ~ {rep.time_window.end_time.slice(0, 16)} UTC · 面积约{' '}
                {rep.area_nm2.toFixed(1)} nm² · 断线 ≤ {rep.gap_minutes}m
              </p>
            )}
          </div>
          <div className="vts-report-actions">
            {rep && (
              <>
                <button
                  type="button"
                  className="vts-chip-btn primary"
                  onClick={() => exportAreaReportMarkdown(rep)}
                >
                  <Icon name="download" />
                  <span>导出 Markdown</span>
                </button>
                <button
                  type="button"
                  className="vts-chip-btn"
                  onClick={() =>
                    exportJsonReport(`area_report_${rep.time_window.start_time.slice(0, 10)}.json`, rep)
                  }
                >
                  导出 JSON
                </button>
                <button
                  type="button"
                  className="vts-chip-btn"
                  onClick={() => {
                    vtsStore.closeAreaReportModal();
                    onAskNow(
                      `请结合以下区域分析报告给出海事交通态势研判与监管建议：${rep.area_name}（${rep.time_window.start_time}~${rep.time_window.end_time} UTC），共 ${rep.overview.total_vessels} 艘船、活动 ${rep.overview.total_activity_hours.toFixed(1)} 船时、进入 ${rep.flow_summary.total_entries} 次、离开 ${rep.flow_summary.total_exits} 次、完整通过 ${rep.flow_summary.total_transits} 次、停留船 ${rep.dwell_summary.dwelling_vessel_count} 艘（累计停留 ${rep.dwell_summary.total_dwell_hours.toFixed(1)} h）。`,
                    );
                  }}
                >
                  <Icon name="sparkle" />
                  <span>AI 研判</span>
                </button>
              </>
            )}
            <button
              type="button"
              className="vts-icon-btn sm"
              aria-label="关闭报告"
              onClick={() => vtsStore.closeAreaReportModal()}
            >
              <Icon name="close" />
            </button>
          </div>
        </header>

        <div className="vts-report-body">
          {state.areaReportLoading ? (
            <div className="vts-empty-state">
              <p>正在聚合该海域的船舶统计、进出通过、停留时长、时间趋势与空间热点格…</p>
            </div>
          ) : state.areaReportError ? (
            <div className="vts-banner error">{state.areaReportError}</div>
          ) : rep ? (
            <>
              {/* 1. 核心指标 KPI 卡 */}
              <div className="vts-report-kpi-grid vts-mono">
                <div>
                  <small>去重船舶数</small>
                  <b>{rep.overview.total_vessels} 艘</b>
                </div>
                <div>
                  <small>有效活动船时</small>
                  <b>{rep.overview.total_activity_hours.toFixed(1)} h</b>
                </div>
                <div>
                  <small>有效航行距离</small>
                  <b>{rep.overview.total_distance_nm.toFixed(0)} nm</b>
                </div>
                <div>
                  <small>加权平均航速</small>
                  <b>{fmtFixed(rep.overview.weighted_mean_speed_kn, 1, ' kn')}</b>
                </div>
                <div>
                  <small>进入 / 离开 / 完整通过</small>
                  <b>
                    {rep.flow_summary.total_entries} / {rep.flow_summary.total_exits} / {rep.flow_summary.total_transits}
                  </b>
                </div>
                <div>
                  <small>停留船 / 累计停留</small>
                  <b>
                    {rep.dwell_summary.dwelling_vessel_count} 艘 / {rep.dwell_summary.total_dwell_hours.toFixed(1)} h
                  </b>
                </div>
              </div>

              {/* 2. 船型 & 航行状态构成 */}
              <div className="vts-grid-2">
                <div className="vts-subcard compact">
                  <div className="vts-section-head">
                    <strong>船型构成</strong>
                  </div>
                  <div className="vts-filter-chips">
                    {Object.entries(rep.overview.ship_type_counts).map(([cls, cnt]) => (
                      <span key={cls} className="vts-stat-chip">
                        <i style={{ background: shipClassColor(cls) }} />
                        {shipClassLabel(cls)} <b className="vts-mono">{cnt}</b>
                      </span>
                    ))}
                  </div>
                </div>
                <div className="vts-subcard compact">
                  <div className="vts-section-head">
                    <strong>航行状态分布</strong>
                  </div>
                  <div className="vts-filter-chips">
                    {Object.entries(rep.overview.status_counts)
                      .slice(0, 8)
                      .map(([st, cnt]) => (
                        <span key={st} className="vts-stat-chip">
                          {st} <b className="vts-mono">{cnt}</b>
                        </span>
                      ))}
                  </div>
                </div>
              </div>

              {/* 3. 迷你时间趋势柱图（带完整日期/时刻横轴标签、数值与悬停详情） */}
              {rep.trend.buckets.length > 0 && (
                <div className="vts-subcard compact">
                  <div className="vts-section-head">
                    <strong>
                      交通时间趋势（按{rep.trend.bucket === 'hour' ? '小时' : '天'} · 峰值 {rep.trend.summary.peak_vessels} 艘）
                    </strong>
                    <span className="vts-muted-line vts-mono">
                      有效 {rep.trend.summary.covered_buckets} {rep.trend.bucket === 'hour' ? '小时' : '天'} / 零值{' '}
                      {rep.trend.summary.zero_buckets} / 无数据 {rep.trend.summary.no_data_buckets}
                    </span>
                  </div>
                  {(() => {
                    const bks = rep.trend.buckets;
                    const isDay = rep.trend.bucket === 'day';
                    const maxV = Math.max(1, ...bks.map((b) => b.vessel_count ?? 0));
                    const labelStep =
                      bks.length <= 16 ? 1 : bks.length <= 32 ? 2 : Math.max(1, Math.ceil(bks.length / 10));
                    const showTopVal = bks.length <= 20;
                    return (
                      <div className="vts-report-trend-chart" role="img" aria-label="区域交通时间趋势柱状图">
                        {bks.map((b, i) => {
                          const isNoData = b.data_status === 'no_data';
                          const isZero = b.data_status === 'zero';
                          const val = b.vessel_count ?? 0;
                          const pct = isNoData ? 100 : isZero ? 4 : Math.max(6, (val / maxV) * 100);
                          const shortLbl = isDay ? b.bucket_time.slice(5, 10) : b.bucket_time.slice(11, 16);
                          const showLbl = i === 0 || i === bks.length - 1 || i % labelStep === 0;
                          const tip = isNoData
                            ? `${b.bucket_time.slice(0, isDay ? 10 : 16)} UTC：无数据`
                            : `${b.bucket_time.slice(0, isDay ? 10 : 16)} UTC · ${val} 艘 · 活跃 ${b.activity_hours?.toFixed(1) ?? '0'} h · 均速 ${fmtFixed(b.mean_speed_kn, 1, ' kn')}`;
                          return (
                            <div key={b.bucket_time} className="vts-report-trend-col" title={tip}>
                              {showTopVal && (
                                <span className="vts-report-trend-val vts-mono">
                                  {isNoData ? '—' : val}
                                </span>
                              )}
                              <div className="vts-report-trend-bar-wrap">
                                <div
                                  className={
                                    isNoData
                                      ? 'vts-report-trend-bar nodata'
                                      : isZero
                                        ? 'vts-report-trend-bar zero'
                                        : 'vts-report-trend-bar ok'
                                  }
                                  style={{ height: `${pct.toFixed(1)}%` }}
                                />
                              </div>
                              <span className="vts-report-trend-lbl vts-mono">
                                {showLbl ? shortLbl : ''}
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    );
                  })()}
                </div>
              )}

              {/* 4. 重点停留船舶 & 空间热点网格 */}
              <div className="vts-grid-2">
                <div className="vts-subcard compact">
                  <div className="vts-section-head">
                    <strong>重点停留船舶 Top 8 (C11)</strong>
                    <span className="vts-muted-line vts-mono">
                      ≤{rep.dwell_summary.dwell_speed_kn}kn · ≥{rep.dwell_summary.min_dwell_minutes}m
                    </span>
                  </div>
                  {rep.dwelling_vessels.length === 0 ? (
                    <div className="vts-muted-line">该时段内暂无满足条件的停留船舶</div>
                  ) : (
                    <div className="vts-compare-table-wrap">
                      <table className="vts-compare-table vts-mono">
                        <thead>
                          <tr>
                            <th>MMSI</th>
                            <th>停留(h)</th>
                            <th>区内(h)</th>
                            <th>进/出/过</th>
                          </tr>
                        </thead>
                        <tbody>
                          {rep.dwelling_vessels.slice(0, 8).map((v) => (
                            <tr key={v.mmsi}>
                              <td>
                                <button
                                  type="button"
                                  className="vts-mini-link"
                                  onClick={() => {
                                    vtsStore.closeAreaReportModal();
                                    void vtsStore.selectVessel(v.mmsi, { openPanel: true, loadTrack: true });
                                  }}
                                >
                                  {v.mmsi}
                                </button>
                              </td>
                              <td>{v.dwell_hours.toFixed(2)}</td>
                              <td>{v.inside_hours.toFixed(2)}</td>
                              <td>
                                {v.entries}/{v.exits}/{v.transits}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                <div className="vts-subcard compact">
                  <div className="vts-section-head">
                    <strong>空间热点网格 Top 8</strong>
                    <span className="vts-muted-line">点击定位</span>
                  </div>
                  {rep.hotspot_cells.length === 0 ? (
                    <div className="vts-muted-line">暂无有效热点网格</div>
                  ) : (
                    <div className="vts-compare-table-wrap">
                      <table className="vts-compare-table vts-mono">
                        <thead>
                          <tr>
                            <th>网格中心</th>
                            <th>船数</th>
                            <th>船时(h)</th>
                            <th>均速</th>
                          </tr>
                        </thead>
                        <tbody>
                          {rep.hotspot_cells.slice(0, 8).map((c) => (
                            <tr key={c.cell_id}>
                              <td>
                                <button
                                  type="button"
                                  className="vts-mini-link"
                                  onClick={() => {
                                    vtsStore.closeAreaReportModal();
                                    vtsStore.flyToBounds(c.bbox);
                                  }}
                                >
                                  {c.center_lat.toFixed(2)}°N,{c.center_lon.toFixed(2)}°E
                                </button>
                              </td>
                              <td>{c.vessel_count}</td>
                              <td>{c.activity_hours.toFixed(1)}</td>
                              <td>{fmtFixed(c.mean_speed_kn, 1, 'kn')}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>

              {/* 5. 透明口径披露 */}
              <div className="vts-method-note">
                <div>{rep.methodology.area}</div>
                <div>{rep.methodology.flow_dwell}</div>
              </div>
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}
