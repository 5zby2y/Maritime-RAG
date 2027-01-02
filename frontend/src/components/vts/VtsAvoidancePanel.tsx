import { useEffect, useState } from 'react';
import { vtsStore, type VtsState } from '../../lib/vtsStore';
import type { AvoidancePlanItem, MapContextChip } from '../../types/vts';
import Icon from '../Icon';

interface Props {
  state: VtsState;
  onAskNow: (question: string, context?: MapContextChip | null) => void;
}

const PLAN_BADGE_STYLE: Record<string, { label: string; color: string; lineHint: string }> = {
  cvar_hrl: { label: 'CVaR-HRL 强化学习推荐', color: '#059669', lineHint: '绿实线' },
  standalone_dp: { label: 'Rolling DP 走廊绕航', color: '#d97706', lineHint: '琥珀虚线' },
  normal_follow: { label: '原航线正常跟航', color: '#64748b', lineHint: '灰点线' },
};

const SEMANTIC_BADGE: Record<string, { cls: string; short: string }> = {
  follow: { cls: 'ok', short: '顺航' },
  dp_detour: { cls: 'info', short: '走廊绕航' },
  wait_shelter: { cls: 'warn', short: '锚地避风' },
  wait_drift: { cls: 'warn', short: '降速/漂航' },
  other: { cls: '', short: '机动' },
};

function fmtNum(v: number | null | undefined, digits = 1): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return v.toFixed(digits);
}

/** 正值代表“相对原航线减少（变好）”，负值代表“增加（变差）”，避免出现 `--3.0` 双负号。 */
function fmtReduction(v: number | null | undefined, unit: string, digits = 1): { text: string; cls: string } {
  if (v == null || !Number.isFinite(v)) return { text: '—', cls: '' };
  if (Math.abs(v) < 1e-6) return { text: `0.${'0'.repeat(digits)} ${unit}`, cls: '' };
  if (v > 0) return { text: `-${v.toFixed(digits)} ${unit}`, cls: 'vts-delta-pos' };
  return { text: `+${Math.abs(v).toFixed(digits)} ${unit}`, cls: 'vts-delta-neg' };
}

export default function VtsAvoidancePanel({ state, onAskNow }: Props) {
  const scenarios = state.avoidanceScenarios;
  const planRes = state.avoidancePlan;

  const [stormId, setStormId] = useState('doksuri_2023');
  const [riskAlpha, setRiskAlpha] = useState<number>(0.2);
  const [forecastSource, setForecastSource] = useState<'adeck' | 'ec52'>('adeck');
  const [departTimeUtc, setDepartTimeUtc] = useState('');

  useEffect(() => {
    if (!scenarios && !state.avoidanceScenariosLoading && !state.avoidanceScenariosError) {
      void vtsStore.loadAvoidanceScenarios();
    }
  }, [scenarios, state.avoidanceScenariosLoading, state.avoidanceScenariosError]);

  useEffect(() => {
    if (!scenarios) return;
    if (scenarios.default_storm_id && !scenarios.storms.some((s) => s.storm_id === stormId)) {
      setStormId(scenarios.default_storm_id);
    }
  }, [scenarios, stormId]);

  const activeStorm = scenarios?.storms.find((s) => s.storm_id === stormId) || null;
  const supportsEc52 = Boolean(activeStorm?.supports_ec52);

  useEffect(() => {
    if (!supportsEc52 && forecastSource === 'ec52') {
      setForecastSource('adeck');
    }
  }, [supportsEc52, forecastSource]);

  const [oLat, oLon] = state.avoidanceOrigin;
  const [dLat, dLon] = state.avoidanceDest;

  const handleRun = () => {
    const depClean = departTimeUtc.trim() || null;
    void vtsStore.runTyphoonAvoidancePlan({
      storm_id: stormId,
      origin_lat: oLat,
      origin_lon: oLon,
      dest_lat: dLat,
      dest_lon: dLon,
      depart_time_utc: depClean,
      risk_alpha: riskAlpha,
      forecast_source: forecastSource,
    });
  };

  const hrlPlan: AvoidancePlanItem | undefined = planRes?.plans.find((p) => p.strategy_key === 'cvar_hrl');

  return (
    <div className="vts-card-stack">
      <section className="vts-section">
        <div className="vts-section-head">
          <span>起终点选择（图上直选 · CVaR-HRL 避台）</span>
          <button
            type="button"
            className="vts-mini-link"
            onClick={() => vtsStore.flyToOffshoreAvoidance()}
            title="定位到西北太平洋/台湾海峡远海避台覆盖域"
          >
            定位远海
          </button>
        </div>

        {/* 与近岸航线一致的直觉式起终点选点卡片 */}
        <div className="vts-route-box">
          <div className="vts-route-point">
            <span className="vts-dot own" />
            <div className="vts-route-point-info">
              <small>起航点</small>
              <code className="vts-mono">
                {oLat.toFixed(3)}°N, {oLon.toFixed(3)}°E
              </code>
            </div>
            <button
              type="button"
              className={state.clickMode === 'avoid_origin' ? 'vts-chip-btn active own' : 'vts-chip-btn'}
              onClick={() =>
                vtsStore.setClickMode(state.clickMode === 'avoid_origin' ? 'inspect' : 'avoid_origin')
              }
            >
              {state.clickMode === 'avoid_origin' ? '点海图…' : '选点'}
            </button>
          </div>

          <div className="vts-route-divider">
            <span className="vts-route-line" />
            <button
              type="button"
              className="vts-swap-btn"
              onClick={() => vtsStore.swapAvoidanceDirection()}
              title="互换起航点与目的港"
              aria-label="互换起终点"
            >
              <Icon name="swap" />
            </button>
          </div>

          <div className="vts-route-point">
            <span className="vts-dot dest" />
            <div className="vts-route-point-info">
              <small>目的港</small>
              <code className="vts-mono">
                {dLat.toFixed(3)}°N, {dLon.toFixed(3)}°E
              </code>
            </div>
            <button
              type="button"
              className={state.clickMode === 'avoid_dest' ? 'vts-chip-btn active dest' : 'vts-chip-btn'}
              onClick={() =>
                vtsStore.setClickMode(state.clickMode === 'avoid_dest' ? 'inspect' : 'avoid_dest')
              }
            >
              {state.clickMode === 'avoid_dest' ? '点海图…' : '选点'}
            </button>
          </div>
        </div>

        {state.avoidanceScenariosError && (
          <div className="vts-banner error">{state.avoidanceScenariosError}</div>
        )}

        <div className="vts-subcard compact">
          <label className="vts-input-group">
            <span>目标台风场景（{scenarios?.total_storms ?? 8} 场预报缓存）</span>
            <select
              value={stormId}
              onChange={(e) => setStormId(e.target.value)}
              disabled={state.avoidanceScenariosLoading}
            >
              {(scenarios?.storms || []).map((s) => (
                <option key={s.storm_id} value={s.storm_id}>
                  {s.label} · 峰值 {fmtNum(s.max_bdeck_vmax_kt, 0)}kt / 浪 {fmtNum(s.max_era_swh_m, 1)}m
                </option>
              ))}
              {!scenarios && <option value="doksuri_2023">杜苏芮 DOKSURI (2023-07)</option>}
            </select>
          </label>

          <div className="vts-grid-2" style={{ marginTop: 8 }}>
            <label className="vts-input-group">
              <span>强化学习策略偏好 (CVaR α)</span>
              <select value={String(riskAlpha)} onChange={(e) => setRiskAlpha(Number(e.target.value))}>
                <option value="0.1">α=0.10 保守避险</option>
                <option value="0.2">α=0.20 旗舰平衡</option>
                <option value="1">α=1.00 风险中性</option>
              </select>
            </label>
            <label className="vts-input-group">
              <span>在线预报源</span>
              <select
                value={forecastSource}
                onChange={(e) => setForecastSource(e.target.value as 'adeck' | 'ec52')}
              >
                <option value="adeck">ATCF A-deck 预报</option>
                <option value="ec52" disabled={!supportsEc52}>
                  EC 52成员集合{supportsEc52 ? '' : ' (仅杜苏芮)'}
                </option>
              </select>
            </label>
          </div>

          <label className="vts-input-group" style={{ marginTop: 8 }}>
            <span>启航时间 UTC（可选，留空自动匹配台风遭遇窗口）</span>
            <input
              type="text"
              className="vts-mono"
              placeholder="例如 2023-07-26 06:00:00"
              value={departTimeUtc}
              onChange={(e) => setDepartTimeUtc(e.target.value)}
            />
          </label>

          <div className="vts-action-bar" style={{ marginTop: 10 }}>
            <button
              type="button"
              className="vts-btn-primary"
              disabled={state.avoidanceLoading}
              onClick={handleRun}
            >
              {state.avoidanceLoading ? '正在运行 CVaR-HRL 强化学习避台…' : '启动 CVaR-HRL 强化学习避台规划'}
            </button>
          </div>
        </div>

        {state.avoidanceError && <div className="vts-banner error">{state.avoidanceError}</div>}
      </section>

      {planRes && (
        <section className="vts-section">
          <div className="vts-section-head">
            <label className="vts-inline-check">
              <input
                type="checkbox"
                checked={state.avoidanceVisible}
                onChange={(e) => vtsStore.setAvoidanceVisible(e.target.checked)}
              />
              <strong>{planRes.scenario.storm_label} · 避台三方案对比</strong>
            </label>
            <div style={{ display: 'flex', gap: 8 }}>
              <button
                type="button"
                className="vts-mini-link"
                onClick={() => vtsStore.flyToBounds(planRes.bbox)}
              >
                居中
              </button>
              <button
                type="button"
                className="vts-mini-link danger"
                onClick={() => vtsStore.clearAvoidancePlan()}
              >
                清除
              </button>
            </div>
          </div>

          {/* 核心降险汇总 KPI */}
          {(() => {
            const s = planRes.comparison_summary;
            const r34Fmt = fmtReduction(s.r34_reduction_vs_normal_h, 'h', 1);
            const imoFmt = fmtReduction(s.imo_reduction_vs_normal_h, 'h', 1);
            const swhFmt = fmtReduction(s.max_swh_reduction_vs_normal_m, 'm', 2);
            return (
              <div className="vts-subcard compact">
                <div className="vts-grid-cell-kpis vts-mono">
                  <div>
                    <small>综合风险变化</small>
                    <b
                      className={
                        s.risk_loss_reduction_vs_normal_pct > 0
                          ? 'vts-delta-pos'
                          : s.risk_loss_reduction_vs_normal_pct < 0
                            ? 'vts-delta-neg'
                            : ''
                      }
                    >
                      {s.risk_loss_reduction_vs_normal_pct > 0
                        ? `↓${s.risk_loss_reduction_vs_normal_pct.toFixed(1)}%`
                        : s.risk_loss_reduction_vs_normal_pct < 0
                          ? `↑${Math.abs(s.risk_loss_reduction_vs_normal_pct).toFixed(1)}%`
                          : '0.0%'}
                    </b>
                  </div>
                  <div>
                    <small>R34 入圈变化</small>
                    <b className={r34Fmt.cls}>{r34Fmt.text}</b>
                  </div>
                  <div>
                    <small>IMO 稳性变化</small>
                    <b className={imoFmt.cls}>{imoFmt.text}</b>
                  </div>
                  <div>
                    <small>峰值波高变化</small>
                    <b className={swhFmt.cls}>{swhFmt.text}</b>
                  </div>
                </div>
                <div className="vts-method-note vts-mono">
                  起航 {planRes.scenario.depart_utc} UTC · 参考航程 {planRes.scenario.total_route_nm} nm · 模型 {planRes.scenario.model_id} ({planRes.scenario.forecast_source.toUpperCase()})
                </div>
              </div>
            );
          })()}

          {/* 三方案逐项卡片对比 */}
          <div className="vts-card-stack">
            {planRes.plans.map((pl) => {
              const badge = PLAN_BADGE_STYLE[pl.strategy_key] || {
                label: pl.label,
                color: '#0f766e',
                lineHint: '轨迹',
              };
              const m = pl.metrics;
              return (
                <div key={pl.strategy_key} className="vts-subcard compact">
                  <div className="vts-section-head">
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      <span
                        style={{
                          width: 10,
                          height: 10,
                          borderRadius: 99,
                          background: badge.color,
                          display: 'inline-block',
                        }}
                      />
                      <strong>{badge.label}</strong>
                    </span>
                    <span className="vts-mono" style={{ fontSize: 11, color: '#64748b' }}>
                      {badge.lineHint} · {m.arrived ? '安全抵达' : '未抵达'}
                    </span>
                  </div>
                  <div className="vts-grid-cell-kpis vts-mono">
                    <div>
                      <small>总航时 / 延误</small>
                      <b>
                        {m.total_hours}h (+{fmtNum(m.delay_h, 1)}h)
                      </b>
                    </div>
                    <div>
                      <small>航程 / 油耗代理</small>
                      <b>
                        {fmtNum(m.total_dist_nm, 0)}nm · {fmtNum(m.fuel_tons, 1)}t
                      </b>
                    </div>
                    <div>
                      <small>峰值风 / 有效波高</small>
                      <b>
                        {fmtNum(m.max_wind_kt, 1)}kt · {fmtNum(m.max_swh_m, 2)}m
                      </b>
                    </div>
                    <div>
                      <small>R34 / IMO 超限</small>
                      <b className={m.r34_intrusion_h > 0 || m.imo_violation_h > 0 ? 'vts-delta-neg' : 'vts-delta-pos'}>
                        {fmtNum(m.r34_intrusion_h, 1)}h / {fmtNum(m.imo_violation_h, 1)}h
                      </b>
                    </div>
                  </div>
                  {m.wait_total_h > 0 && (
                    <div className="vts-method-note vts-mono">
                      主动避台等待：{fmtNum(m.wait_total_h, 1)}h（其中锚地避风 {fmtNum(m.sheltered_wait_h, 1)}h，使用锚地 {pl.shelters_used.length} 处）
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* CVaR-HRL 6小时高层策略决策时间线 */}
          {hrlPlan && hrlPlan.decision_points.length > 0 && (
            <div className="vts-subcard compact">
              <div className="vts-section-head">
                <strong>CVaR-HRL 高层策略切换节点（点击定位）</strong>
                <span className="vts-mono" style={{ fontSize: 11, color: '#64748b' }}>
                  共 {hrlPlan.action_timeline.length} 步 (6h/步)
                </span>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 5, marginTop: 6 }}>
                {hrlPlan.decision_points.map((dp) => {
                  const sem = SEMANTIC_BADGE[dp.semantic] || SEMANTIC_BADGE.other;
                  return (
                    <button
                      key={`${dp.step}_${dp.time_utc}`}
                      type="button"
                      className="vts-chip-btn"
                      style={{ justifyContent: 'space-between', width: '100%', textAlign: 'left' }}
                      onClick={() => vtsStore.flyToPoint(dp.lon, dp.lat, 7.6)}
                    >
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                        <span className={`vts-pill ${sem.cls}`}>{sem.short}</span>
                        <span>{dp.action_label_zh}</span>
                      </span>
                      <span className="vts-mono" style={{ fontSize: 11, color: '#475569' }}>
                        {dp.time_utc.slice(5, 16)} · {fmtNum(dp.max_swh_m, 1)}m
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          <div className="vts-method-note">{planRes.methodology_note}</div>

          <div className="vts-action-bar">
            <button
              type="button"
              className="vts-btn-ghost"
              onClick={() =>
                onAskNow(
                  `请结合刚推演的台风 ${planRes.scenario.storm_label}（α=${planRes.scenario.risk_alpha}，${planRes.scenario.forecast_source.toUpperCase()}）远海避台对比结果，解读 CVaR-HRL 方案相比原航线跟航（R34 减少 ${planRes.comparison_summary.r34_reduction_vs_normal_h}h，IMO 稳性超限减少 ${planRes.comparison_summary.imo_reduction_vs_normal_h}h，综合风险降幅 ${planRes.comparison_summary.risk_loss_reduction_vs_normal_pct}%）与 Rolling DP 基线的策略差异，并给出岸基防台值班建议。`,
                  {
                    type: 'plan',
                    label: `远海避台 · ${planRes.scenario.storm_label} (α=${planRes.scenario.risk_alpha})`,
                    payload: {
                      scenario: planRes.scenario,
                      comparison_summary: planRes.comparison_summary,
                      plans: planRes.plans.map((p) => ({
                        strategy_key: p.strategy_key,
                        label: p.label,
                        metrics: p.metrics,
                        decision_points: p.decision_points,
                      })),
                    },
                  },
                )
              }
            >
              <Icon name="sparkle" />
              <span>AI 解读避台方案</span>
            </button>
          </div>
        </section>
      )}
    </div>
  );
}
