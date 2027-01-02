import { useState } from 'react';
import {
  getDecisionBadge,
  parseFiniteNumber,
  polygonAreaNm2,
  SHIP_TYPE_LABELS,
  STRATEGY_COLORS,
  STRATEGY_SHORT,
} from '../../lib/mapLayers';
import {
  downloadDecisionJson,
  downloadPlanGeoJson,
  vtsStore,
  type VtsState,
} from '../../lib/vtsStore';
import type { MapContextChip, TargetShipType } from '../../types/vts';
import type { Confirmation } from '../ConfirmDialog';
import Icon from '../Icon';
import { AreaAnalysisPanel, FleetPanel, LayersPanel, VesselsPanel } from './VtsAisPanels';
import VtsAvoidancePanel from './VtsAvoidancePanel';
import VtsWeatherPanel from './VtsWeatherPanel';

interface Props {
  state: VtsState;
  sessionId: string | null;
  onAskNow: (question: string, context?: MapContextChip | null) => void;
  onConfirm: (c: Confirmation) => void;
}

const PANEL_TITLES: Record<string, { title: string; subtitle: string }> = {
  vessels: { title: '船位态势', subtitle: '视野自动刷新 · 多维筛选与单船轨迹' },
  area: { title: '空间分析', subtitle: '自定义区域、密度网格、进出停留与时空对比' },
  fleet: { title: '我的船舶', subtitle: '多船收藏固定 · 轨迹与航速同步对比' },
  weather: { title: '气象海况', subtitle: 'ERA5 风浪涌图层 · 台风专题与同步回放' },
  route: { title: '航线规划', subtitle: '近岸 S-100 避碰 · 远海台风 CVaR-HRL 避台' },
  decisions: { title: '决策中心', subtitle: 'Safety Shield 校验、人工复核与留痕' },
  layers: { title: '图层管理', subtitle: '底图、船位图例、气象与 S-100 海图' },
};

function formatDecisionTime(raw?: string): string {
  if (!raw) return '';
  const normalized = raw.includes('T') ? raw : `${raw.replace(' ', 'T')}Z`;
  const dt = new Date(normalized);
  if (Number.isNaN(dt.getTime())) return raw.replace('T', ' ').slice(0, 16);
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${dt.getFullYear()}-${pad(dt.getMonth() + 1)}-${pad(dt.getDate())} ${pad(dt.getHours())}:${pad(dt.getMinutes())}`;
}

export default function VtsSideDrawer({ state, sessionId, onAskNow, onConfirm }: Props) {
  const [paramsOpen, setParamsOpen] = useState(false);
  const [expandedDecisionId, setExpandedDecisionId] = useState<string | null>(null);

  if (!state.activePanel) return null;

  const meta = PANEL_TITLES[state.activePanel] || PANEL_TITLES.vessels;
  const { ownShip, targetShips, noGoZones, plans, selectedPlanId, shieldDecision } = state;
  const activePlan = plans.find((p) => p.plan_id === selectedPlanId) || null;
  const activeDecision =
    shieldDecision && shieldDecision.selected_plan_id === selectedPlanId ? shieldDecision : null;
  const activeDecisionBadge = activeDecision ? getDecisionBadge(activeDecision) : null;
  const plansStale =
    plans.length > 0 && state.plansScenarioVersion !== null && state.plansScenarioVersion !== state.scenarioVersion;
  const tideNum = parseFiniteNumber(ownShip.tideM, 0);
  const filterScopeLabel: Record<typeof state.decisionsFilter, string> = {
    all: '全部',
    pending: '待复核',
    approved: '已批准',
    blocked: '已拦截/驳回',
  };

  return (
    <aside className="vts-drawer" aria-label={meta.title}>
      <header className="vts-drawer-head">
        <div className="vts-drawer-title">
          <h2>{meta.title}</h2>
          <span>{meta.subtitle}</span>
        </div>
        <div className="vts-drawer-head-actions">
          {state.activePanel === 'route' && state.routeEngineMode === 's100' && (
            <button
              type="button"
              className="vts-chip-btn"
              onClick={() => vtsStore.resetWusongPreset()}
              title="恢复吴淞口标准演示起终点与参数"
            >
              复位
            </button>
          )}
          <button
            type="button"
            className="vts-icon-btn sm"
            onClick={() => vtsStore.setActivePanel(null)}
            aria-label="收起面板"
            title="收起面板"
          >
            <Icon name="chevronLeft" />
          </button>
        </div>
      </header>

      <div className="vts-drawer-body">
        {/* ===== 1. 船位（默认首页） ===== */}
        {state.activePanel === 'vessels' && <VesselsPanel state={state} onAskNow={onAskNow} />}

        {/* ===== 2. 区域分析 ===== */}
        {state.activePanel === 'area' && <AreaAnalysisPanel state={state} onAskNow={onAskNow} />}

        {/* ===== 3. 我的船舶 ===== */}
        {state.activePanel === 'fleet' && <FleetPanel state={state} onAskNow={onAskNow} />}

        {/* ===== 4. 气象海况（B1 ERA5 风浪涌图层 + B2 台风专题） ===== */}
        {state.activePanel === 'weather' && <VtsWeatherPanel state={state} onAskNow={onAskNow} />}

        {/* ===== 5. 航线规划（双模式：近岸 S-100 避碰 / 远海台风避台） ===== */}
        {state.activePanel === 'route' && (
          <>
            <div className="vts-segmented full" style={{ marginBottom: 8 }} role="tablist" aria-label="航线规划引擎模式">
              <button
                type="button"
                role="tab"
                aria-selected={state.routeEngineMode === 's100'}
                className={state.routeEngineMode === 's100' ? 'active' : ''}
                onClick={() => vtsStore.setRouteEngineMode('s100')}
              >
                近岸 S-100 避碰
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={state.routeEngineMode === 'avoidance'}
                className={state.routeEngineMode === 'avoidance' ? 'active' : ''}
                onClick={() => vtsStore.setRouteEngineMode('avoidance')}
              >
                远海台风避台
              </button>
            </div>

            {state.routeEngineMode === 'avoidance' ? (
              <VtsAvoidancePanel state={state} onAskNow={onAskNow} />
            ) : (
              <>
                <div className="vts-segmented" role="tablist" aria-label="航线规划子模块">
              <button
                type="button"
                role="tab"
                aria-selected={state.routeSubTab === 'own'}
                className={state.routeSubTab === 'own' ? 'active' : ''}
                onClick={() => vtsStore.setRouteSubTab('own')}
              >
                本船与航线
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={state.routeSubTab === 'targets'}
                className={state.routeSubTab === 'targets' ? 'active' : ''}
                onClick={() => vtsStore.setRouteSubTab('targets')}
              >
                会遇他船 ({targetShips.length})
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={state.routeSubTab === 'nogo'}
                className={state.routeSubTab === 'nogo' ? 'active' : ''}
                onClick={() => vtsStore.setRouteSubTab('nogo')}
              >
                禁航区 ({noGoZones.length})
              </button>
            </div>

            {/* 5.1 本船与候选航线 */}
            {state.routeSubTab === 'own' && (
              <>
                <section className="vts-section">
                  <div className="vts-route-box">
                    <div className="vts-route-point">
                      <span className="vts-dot own" />
                      <div className="vts-route-point-info">
                        <small>起点 · {ownShip.name}</small>
                        <code className="vts-mono">
                          {ownShip.position[0].toFixed(4)}°N, {ownShip.position[1].toFixed(4)}°E
                        </code>
                      </div>
                      <button
                        type="button"
                        className={state.clickMode === 'own_pos' ? 'vts-chip-btn active own' : 'vts-chip-btn'}
                        onClick={() => vtsStore.setClickMode(state.clickMode === 'own_pos' ? 'inspect' : 'own_pos')}
                      >
                        {state.clickMode === 'own_pos' ? '点海图…' : '选点'}
                      </button>
                    </div>

                    <div className="vts-route-divider">
                      <span className="vts-route-line" />
                      <button
                        type="button"
                        className="vts-swap-btn"
                        onClick={() => vtsStore.swapOwnShipDirection()}
                        title="互换起终点（测试对向航道）"
                        aria-label="互换起终点"
                      >
                        <Icon name="swap" />
                      </button>
                    </div>

                    <div className="vts-route-point">
                      <span className="vts-dot dest" />
                      <div className="vts-route-point-info">
                        <small>目的航路点</small>
                        <code className="vts-mono">
                          {ownShip.destination[0].toFixed(4)}°N, {ownShip.destination[1].toFixed(4)}°E
                        </code>
                      </div>
                      <button
                        type="button"
                        className={state.clickMode === 'own_dest' ? 'vts-chip-btn active dest' : 'vts-chip-btn'}
                        onClick={() => vtsStore.setClickMode(state.clickMode === 'own_dest' ? 'inspect' : 'own_dest')}
                      >
                        {state.clickMode === 'own_dest' ? '点海图…' : '选点'}
                      </button>
                    </div>
                  </div>

                  <div className="vts-param-summary">
                    <button
                      type="button"
                      className="vts-param-summary-btn"
                      aria-expanded={paramsOpen}
                      onClick={() => setParamsOpen((v) => !v)}
                    >
                      <span className="vts-param-summary-text">
                        <strong>{ownShip.name}</strong>
                        <span className="vts-mono">
                          吃水 {ownShip.draftM}m · 潮高 {tideNum >= 0 ? `+${ownShip.tideM}` : ownShip.tideM}m · {ownShip.speedKn}kn · UKC≥{ownShip.safetyMarginM}m
                        </span>
                      </span>
                      <span className={paramsOpen ? 'vts-caret open' : 'vts-caret'}>
                        <Icon name="chevronDown" />
                      </span>
                    </button>

                    {paramsOpen && (
                      <div className="vts-param-editor">
                        <div className="vts-grid-2">
                          <label className="vts-input-group">
                            <span>船名</span>
                            <input
                              type="text"
                              value={ownShip.name}
                              onChange={(e) => vtsStore.updateOwnShip({ name: e.target.value })}
                            />
                          </label>
                          <label className="vts-input-group">
                            <span>MMSI</span>
                            <input
                              type="text"
                              className="vts-mono"
                              value={ownShip.mmsi}
                              onChange={(e) => vtsStore.updateOwnShip({ mmsi: e.target.value })}
                            />
                          </label>
                        </div>
                        <div className="vts-grid-4">
                          <label className="vts-input-group">
                            <span>吃水(m)</span>
                            <input
                              type="number"
                              step="0.1"
                              min="1"
                              max="22"
                              value={ownShip.draftM}
                              onChange={(e) => vtsStore.updateOwnShip({ draftM: e.target.value })}
                            />
                          </label>
                          <label className="vts-input-group">
                            <span>潮高(m)</span>
                            <input
                              type="number"
                              step="0.1"
                              min="-3"
                              max="6"
                              value={ownShip.tideM}
                              onChange={(e) => vtsStore.updateOwnShip({ tideM: e.target.value })}
                            />
                          </label>
                          <label className="vts-input-group">
                            <span>航速(kn)</span>
                            <input
                              type="number"
                              step="0.5"
                              min="2"
                              max="24"
                              value={ownShip.speedKn}
                              onChange={(e) => vtsStore.updateOwnShip({ speedKn: e.target.value })}
                            />
                          </label>
                          <label className="vts-input-group">
                            <span>最小UKC</span>
                            <input
                              type="number"
                              step="0.1"
                              min="0.3"
                              max="5"
                              value={ownShip.safetyMarginM}
                              onChange={(e) => vtsStore.updateOwnShip({ safetyMarginM: e.target.value })}
                            />
                          </label>
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="vts-cta-row">
                    <button
                      type="button"
                      className="vts-btn-primary full"
                      disabled={state.planning}
                      onClick={() => void vtsStore.planRoutes()}
                    >
                      {state.planning ? '正在计算安全航道与水深…' : '生成合规航线方案'}
                    </button>
                    {plans.length > 0 && (
                      <button
                        type="button"
                        className="vts-btn-ghost danger"
                        onClick={() => vtsStore.clearRoutes()}
                        title="清除图上全部候选航线"
                      >
                        清除
                      </button>
                    )}
                  </div>
                </section>

                {state.planError && <div className="vts-banner error">{state.planError}</div>}

                {plansStale && (
                  <div className="vts-banner warn">
                    <div className="vts-banner-row">
                      <strong>航行约束已变更，当前方案已过期</strong>
                      <button
                        type="button"
                        className="vts-chip-btn primary"
                        disabled={state.planning}
                        onClick={() => void vtsStore.planRoutes()}
                      >
                        重新规划
                      </button>
                    </div>
                    {state.scenarioDirtyNote && (
                      <div className="vts-banner-sub">变更项：{state.scenarioDirtyNote}（需重新规划后才能签批）</div>
                    )}
                  </div>
                )}

                {activeDecision && activeDecisionBadge && (
                  <div
                    className={
                      activeDecisionBadge.tone === 'ok'
                        ? 'vts-banner ok'
                        : activeDecisionBadge.tone === 'warn'
                          ? 'vts-banner warn'
                          : 'vts-banner error'
                    }
                  >
                    <div className="vts-banner-row">
                      <strong>{activeDecisionBadge.title}</strong>
                      <div className="vts-banner-btns">
                        <button type="button" className="vts-chip-btn" onClick={() => downloadDecisionJson(activeDecision)}>
                          JSON
                        </button>
                        {activePlan && (
                          <button
                            type="button"
                            className="vts-chip-btn"
                            onClick={() => downloadPlanGeoJson(activePlan, activeDecision)}
                          >
                            GeoJSON
                          </button>
                        )}
                      </div>
                    </div>
                    <div className="vts-banner-sub vts-mono">{activeDecision.decision_id}</div>
                    {activeDecision.shield_issues.length > 0 && (
                      <div className="vts-banner-sub">拦截原因：{activeDecision.shield_issues.join('；')}</div>
                    )}
                    {activeDecisionBadge.canApprove && (
                      <div className="vts-banner-review-row">
                        <button
                          type="button"
                          className="vts-chip-btn primary"
                          onClick={() => void vtsStore.reviewDecision(activeDecision.decision_id, 'approve', sessionId)}
                        >
                          人工批准下发
                        </button>
                        <button
                          type="button"
                          className="vts-chip-btn danger"
                          onClick={() => void vtsStore.reviewDecision(activeDecision.decision_id, 'reject', sessionId)}
                        >
                          人工驳回
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {plans.length > 0 && (
                  <section className="vts-section">
                    <div className="vts-section-head">
                      <span>候选方案对比</span>
                      <span className="vts-count-pill">{plans.length} 条</span>
                    </div>

                    <div className="vts-plan-list">
                      {plans.map((p) => {
                        const active = p.plan_id === selectedPlanId;
                        const wrongWay = p.metrics.tss_wrong_way_count ?? 0;
                        const sepCross = p.metrics.separation_crossing_count ?? 0;
                        const corrPct = p.metrics.corridor_coverage_pct;
                        return (
                          <div
                            key={p.plan_id}
                            className={active ? 'vts-plan-item active' : 'vts-plan-item'}
                            style={{ '--plan-accent': STRATEGY_COLORS[p.strategy] || '#0f766e' } as React.CSSProperties}
                          >
                            <button
                              type="button"
                              className="vts-plan-select"
                              onClick={() => vtsStore.selectPlan(p.plan_id)}
                            >
                              <div className="vts-plan-head">
                                <span className="vts-plan-swatch" />
                                <strong>{STRATEGY_SHORT[p.strategy] || p.strategy}</strong>
                                <span className={p.metrics.compliant ? 'vts-pill ok' : 'vts-pill danger'}>
                                  {p.metrics.compliant ? '合规' : wrongWay > 0 ? `逆行 ${wrongWay}` : p.metrics.risk_level}
                                </span>
                              </div>
                              <div className="vts-kpi-grid">
                                <div>
                                  <small>航程</small>
                                  <b className="vts-mono">{p.metrics.distance_nm} nm</b>
                                </div>
                                <div>
                                  <small>最浅水深</small>
                                  <b className="vts-mono">{p.metrics.min_depth_5m_grid_m ?? '-'} m</b>
                                </div>
                                <div>
                                  <small>最小 UKC</small>
                                  <b className="vts-mono">{p.metrics.min_ukc_m ?? '-'} m</b>
                                </div>
                                <div>
                                  <small>{p.metrics.dynamic_min_dcpa_nm != null ? '最小 DCPA' : '航道覆盖'}</small>
                                  <b className="vts-mono">
                                    {p.metrics.dynamic_min_dcpa_nm != null
                                      ? `${p.metrics.dynamic_min_dcpa_nm} nm`
                                      : corrPct != null
                                        ? `${corrPct.toFixed(0)}%`
                                        : '-'}
                                  </b>
                                </div>
                              </div>
                              <div className="vts-plan-foot">
                                <span>{wrongWay === 0 && sepCross === 0 ? '零越线 · 零逆行' : `越线 ${sepCross} 处`}</span>
                                <span className="vts-mono">
                                  {p.waypoints.length} 点 · {p.metrics.recommended_max_speed_kn} kn
                                </span>
                              </div>
                            </button>
                            <button
                              type="button"
                              className="vts-plan-close"
                              title="移除此候选方案"
                              aria-label={`移除方案 ${p.plan_id}`}
                              onClick={() => vtsStore.removePlan(p.plan_id)}
                            >
                              ×
                            </button>
                          </div>
                        );
                      })}
                    </div>

                    <div className="vts-tray-launchers">
                      <button
                        type="button"
                        className={state.bottomTrayOpen && state.bottomTrayTab === 'profile' ? 'vts-chip-btn primary' : 'vts-chip-btn'}
                        disabled={!activePlan}
                        onClick={() => vtsStore.openBottomTray('profile')}
                      >
                        沿程水深剖面
                      </button>
                      <button
                        type="button"
                        className={state.bottomTrayOpen && state.bottomTrayTab === 'timeline' ? 'vts-chip-btn primary' : 'vts-chip-btn'}
                        disabled={!activePlan}
                        onClick={() => vtsStore.openBottomTray('timeline')}
                      >
                        动态会遇推演
                      </button>
                    </div>

                    <div className="vts-action-bar">
                      <button
                        type="button"
                        className="vts-btn-primary"
                        disabled={!selectedPlanId || state.validating || plansStale}
                        title={plansStale ? '当前航行约束已变更，请先点击重新规划' : '对选中方案执行安全护栏二次硬校验'}
                        onClick={() => void vtsStore.validateShield(sessionId)}
                      >
                        {state.validating ? '校验中…' : plansStale ? '约束已变 · 请重算' : '安全护栏校验'}
                      </button>
                      <button
                        type="button"
                        className="vts-btn-ghost"
                        disabled={!activePlan}
                        onClick={() => {
                          if (!activePlan) return;
                          onAskNow(
                            `请使用 get_plan_detail 查阅本船「${ownShip.name}」的候选方案 ${activePlan.plan_id}，结合《1972年国际海上避碰规则》（第9条狭水道、第10条分道通航制）与《海上交通安全法》评估其单向航道顺行合规性、UKC 裕度与会遇风险，并给出 VTS 岸基值班指令建议。`,
                            {
                              type: 'plan',
                              label: `${ownShip.name} · ${STRATEGY_SHORT[activePlan.strategy] || activePlan.plan_id}`,
                              payload: {
                                own_ship: ownShip.name,
                                plan_id: activePlan.plan_id,
                                strategy: activePlan.strategy,
                                metrics: activePlan.metrics,
                                draft_m: parseFiniteNumber(ownShip.draftM, 7.5),
                                tide_m: parseFiniteNumber(ownShip.tideM, 0.5),
                              },
                            },
                          );
                        }}
                      >
                        <Icon name="sparkle" />
                        <span>AI 研判</span>
                      </button>
                      {activePlan && (
                        <button
                          type="button"
                          className="vts-icon-btn"
                          onClick={() => downloadPlanGeoJson(activePlan, activeDecision)}
                          title="导出当前航线 GeoJSON"
                          aria-label="导出 GeoJSON"
                        >
                          <Icon name="download" />
                        </button>
                      )}
                    </div>
                  </section>
                )}
              </>
            )}

            {/* 5.2 会遇他船 */}
            {state.routeSubTab === 'targets' && (
              <section className="vts-section">
                <div className="vts-section-head">
                  <span>当前周边目标 ({targetShips.length})</span>
                  <button
                    type="button"
                    className={state.clickMode === 'add_target' ? 'vts-btn-primary sm' : 'vts-chip-btn primary'}
                    onClick={() => vtsStore.setClickMode(state.clickMode === 'add_target' ? 'inspect' : 'add_target')}
                  >
                    {state.clickMode === 'add_target' ? '点击海图放置…' : '+ 图上放置'}
                  </button>
                </div>

                {targetShips.length === 0 ? (
                  <div className="vts-empty-state">
                    <p>当前未设置会遇他船</p>
                    <small>点击右上角“图上放置”在航道附近添加动态目标，规划航线时将自动执行 COLREGs 避让约束。</small>
                  </div>
                ) : (
                  <div className="vts-card-stack">
                    {targetShips.map((t) => (
                      <div
                        key={t.id}
                        className={t.id === state.selectedTargetId ? 'vts-entity-card selected' : 'vts-entity-card'}
                      >
                        <div className="vts-entity-top">
                          <input
                            type="text"
                            className="vts-inline-title"
                            value={t.name}
                            aria-label="他船名称"
                            onChange={(e) => vtsStore.updateTargetShip(t.id, { name: e.target.value })}
                          />
                          <select
                            value={t.ship_type}
                            aria-label="船型"
                            onChange={(e) =>
                              vtsStore.updateTargetShip(t.id, { ship_type: e.target.value as TargetShipType })
                            }
                          >
                            {(Object.keys(SHIP_TYPE_LABELS) as TargetShipType[]).map((k) => (
                              <option key={k} value={k}>
                                {SHIP_TYPE_LABELS[k]}
                              </option>
                            ))}
                          </select>
                          <button
                            type="button"
                            className="vts-icon-btn sm"
                            title="在海图居中定位"
                            onClick={() => vtsStore.selectTargetShip(t.id)}
                          >
                            <Icon name="crosshair" />
                          </button>
                          <button
                            type="button"
                            className="vts-icon-btn sm danger"
                            title="移除该他船"
                            onClick={() => vtsStore.removeTargetShip(t.id)}
                          >
                            <Icon name="close" />
                          </button>
                        </div>
                        <div className="vts-grid-3">
                          <label className="vts-input-group">
                            <span>航向 (°)</span>
                            <input
                              type="number"
                              min="0"
                              max="359"
                              className="vts-mono"
                              value={t.cog}
                              onChange={(e) => vtsStore.updateTargetShip(t.id, { cog: parseFiniteNumber(e.target.value, 0) })}
                            />
                          </label>
                          <label className="vts-input-group">
                            <span>航速 (kn)</span>
                            <input
                              type="number"
                              step="0.5"
                              min="0"
                              max="30"
                              className="vts-mono"
                              value={t.sog}
                              onChange={(e) => vtsStore.updateTargetShip(t.id, { sog: parseFiniteNumber(e.target.value, 0) })}
                            />
                          </label>
                          <label className="vts-input-group">
                            <span>本船避让</span>
                            <select
                              value={t.avoid_side}
                              onChange={(e) =>
                                vtsStore.updateTargetShip(t.id, { avoid_side: e.target.value === 'any' ? 'any' : 'astern' })
                              }
                            >
                              <option value="astern">绕船尾</option>
                              <option value="any">安全距离</option>
                            </select>
                          </label>
                        </div>
                        <div className="vts-entity-foot vts-mono">
                          {t.lat.toFixed(4)}°N, {t.lon.toFixed(4)}°E
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </section>
            )}

            {/* 5.3 临时禁航区 */}
            {state.routeSubTab === 'nogo' && (
              <section className="vts-section">
                <div className="vts-draw-cards">
                  <button
                    type="button"
                    className={state.clickMode === 'draw_nogo_poly' ? 'vts-tool-card active' : 'vts-tool-card'}
                    onClick={() =>
                      state.clickMode === 'draw_nogo_poly'
                        ? vtsStore.cancelInteractionMode()
                        : vtsStore.startPolygonDraw()
                    }
                  >
                    <strong>⬠ 多边形禁航区</strong>
                    <small>
                      {state.clickMode === 'draw_nogo_poly'
                        ? `连线中 (${state.draftPolygon.length} 点)，双击闭合`
                        : '图上逐点连线划定禁航区域'}
                    </small>
                  </button>

                  <div className={state.clickMode === 'add_nogo_circle' ? 'vts-tool-card active' : 'vts-tool-card'}>
                    <button
                      type="button"
                      className="vts-tool-card-trigger"
                      onClick={() =>
                        vtsStore.setClickMode(state.clickMode === 'add_nogo_circle' ? 'inspect' : 'add_nogo_circle')
                      }
                    >
                      <strong>◯ 圆形禁航区</strong>
                      <small>{state.clickMode === 'add_nogo_circle' ? '请在海图点击圆心…' : '点击海图放置圆形管控区'}</small>
                    </button>
                    <label className="vts-radius-row">
                      <span>半径</span>
                      <input
                        type="number"
                        step="0.05"
                        min="0.05"
                        max="5"
                        className="vts-mono"
                        value={state.circleRadiusNm}
                        onChange={(e) => vtsStore.setCircleRadiusNm(e.target.value)}
                      />
                      <span>nm</span>
                    </label>
                  </div>
                </div>

                {state.clickMode === 'draw_nogo_poly' && (
                  <div className="vts-banner info">
                    <span>已选 {state.draftPolygon.length} 个顶点</span>
                    <div className="vts-banner-btns">
                      <button
                        type="button"
                        className="vts-chip-btn"
                        disabled={state.draftPolygon.length === 0}
                        onClick={() => vtsStore.undoPolygonVertex()}
                      >
                        撤销
                      </button>
                      <button
                        type="button"
                        className="vts-chip-btn primary"
                        disabled={state.draftPolygon.length < 3}
                        onClick={() => vtsStore.finishPolygonDraw()}
                      >
                        闭合
                      </button>
                    </div>
                  </div>
                )}

                <div className="vts-section-head">
                  <span>已划定区域 ({noGoZones.length})</span>
                  {noGoZones.length > 0 && (
                    <button type="button" className="vts-mini-link danger" onClick={() => vtsStore.clearNoGoZones()}>
                      全部清空
                    </button>
                  )}
                </div>

                {noGoZones.length === 0 ? (
                  <div className="vts-empty-state">
                    <p>暂无临时禁航区</p>
                    <small>绘制完成后，重新生成航线会自动绕开所有管控区域。</small>
                  </div>
                ) : (
                  <div className="vts-card-stack">
                    {noGoZones.map((z) => (
                      <div key={z.id} className="vts-nogo-item">
                        <div>
                          <span className="vts-pill warn">{z.kind === 'polygon' ? '多边形' : '圆形'}</span>
                          <strong>{z.label}</strong>
                          <small className="vts-mono">
                            {z.kind === 'polygon' && z.polygon
                              ? `${z.polygon.length} 顶点 · ${polygonAreaNm2(z.polygon).toFixed(2)} nm²`
                              : `半径 ${z.radius_nm} nm`}
                          </small>
                        </div>
                        <button
                          type="button"
                          className="vts-icon-btn sm danger"
                          onClick={() => vtsStore.removeNoGoZone(z.id)}
                          aria-label={`删除禁航区 ${z.id}`}
                        >
                          <Icon name="close" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </section>
            )}
              </>
            )}
          </>
        )}

        {/* ===== 6. 决策中心（按时间倒序真分页，完整保留全部 P0 修复） ===== */}
        {state.activePanel === 'decisions' && (
          <section className="vts-section">
            <div className="vts-decision-toolbar">
              <div className="vts-segmented" role="tablist" aria-label="按审批状态筛选">
                {(
                  [
                    ['all', '全部'],
                    ['pending', '待复核'],
                    ['approved', '已批准'],
                    ['blocked', '拦截'],
                  ] as const
                ).map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    role="tab"
                    aria-selected={state.decisionsFilter === key}
                    className={state.decisionsFilter === key ? 'active' : ''}
                    onClick={() => {
                      setExpandedDecisionId(null);
                      void vtsStore.loadDecisions(sessionId, { page: 1, status: key });
                    }}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {state.decisionsTotal > 0 && (
                <button
                  type="button"
                  className="vts-mini-link danger"
                  onClick={() =>
                    onConfirm({
                      title: `清空「${filterScopeLabel[state.decisionsFilter]}」审批记录`,
                      description: `确认永久删除当前筛选（${filterScopeLabel[state.decisionsFilter]}）下的 ${state.decisionsTotal} 条审批记录吗？不会影响其他状态的记录，此操作不可撤销。`,
                      run: async () => {
                        await vtsStore.clearDecisions(sessionId, state.decisionsFilter);
                        setExpandedDecisionId(null);
                      },
                    })
                  }
                >
                  {state.decisionsFilter === 'all' ? '清空全部' : `清空${filterScopeLabel[state.decisionsFilter]}`}
                </button>
              )}
            </div>

            {state.decisionsHistory.length === 0 ? (
              <div className="vts-empty-state">
                <p>{state.decisionsFilter === 'all' ? '暂无审批决策记录' : '该筛选条件下无记录'}</p>
                <small>在“航线规划”生成候选方案并点击“安全护栏校验”即可自动留痕。</small>
              </div>
            ) : (
              <>
                <div className="vts-card-stack">
                  {state.decisionsHistory.map((d) => {
                    const expanded = expandedDecisionId === d.decision_id;
                    const pkg = d.decision_package;
                    const c = pkg?.constraints;
                    const stratLabel = STRATEGY_SHORT[d.strategy] || d.strategy || d.selected_plan_id;
                    const createdLabel = formatDecisionTime(d.created_at);
                    const badge = getDecisionBadge(d);
                    return (
                      <div key={d.decision_id} className={expanded ? 'vts-audit-card expanded' : 'vts-audit-card'}>
                        <div className="vts-audit-top">
                          <span className={`vts-pill ${badge.tone}`} title={badge.title}>
                            {badge.short}
                          </span>
                          <span className="vts-audit-time vts-mono">{createdLabel}</span>
                        </div>
                        <div className="vts-audit-title">
                          <strong>{stratLabel}</strong>
                          <code className="vts-mono">{d.decision_id}</code>
                        </div>
                        <div className="vts-audit-metrics vts-mono">
                          <span>航程 {d.verified_metrics.distance_nm ?? '-'} nm</span>
                          <span>最浅 {d.verified_metrics.min_depth_5m_m ?? '-'} m</span>
                          <span>UKC {d.verified_metrics.min_ukc_m ?? '-'} m</span>
                        </div>
                        <div className="vts-audit-actions">
                          {badge.canApprove && (
                            <button
                              type="button"
                              className="vts-chip-btn primary"
                              onClick={() => void vtsStore.reviewDecision(d.decision_id, 'approve', sessionId)}
                            >
                              人工批准
                            </button>
                          )}
                          {badge.canApprove && (
                            <button
                              type="button"
                              className="vts-chip-btn danger"
                              onClick={() => void vtsStore.reviewDecision(d.decision_id, 'reject', sessionId)}
                            >
                              驳回
                            </button>
                          )}
                          <button type="button" className="vts-chip-btn" onClick={() => vtsStore.replayDecisionOnMap(d)}>
                            图上回放
                          </button>
                          <button
                            type="button"
                            className="vts-chip-btn"
                            onClick={() => setExpandedDecisionId(expanded ? null : d.decision_id)}
                          >
                            {expanded ? '收起' : '详情'}
                          </button>
                          <button type="button" className="vts-chip-btn" onClick={() => downloadDecisionJson(d)}>
                            JSON
                          </button>
                          <button
                            type="button"
                            className="vts-chip-btn danger"
                            onClick={() => void vtsStore.deleteDecision(d.decision_id, sessionId)}
                          >
                            删除
                          </button>
                        </div>

                        {expanded && (
                          <div className="vts-audit-detail">
                            <div className="vts-audit-kv">
                              <span>方案：{d.selected_plan_id}</span>
                              <span>航路点：{pkg?.waypoints?.length ?? '-'} 个</span>
                              {c && (
                                <>
                                  <span>吃水 / 潮高：{c.draft_m}m / {c.tide_m >= 0 ? `+${c.tide_m}` : c.tide_m}m</span>
                                  <span>限速 / DCPA：{c.max_speed_kn}kn / {c.min_dcpa_nm}nm</span>
                                </>
                              )}
                            </div>
                            {d.shield_issues && d.shield_issues.length > 0 && (
                              <div className="vts-audit-issue">拦截：{d.shield_issues.join('；')}</div>
                            )}
                            {pkg?.rationale && <div className="vts-audit-note">理由：{pkg.rationale}</div>}
                            {pkg?.legal_citations && pkg.legal_citations.length > 0 && (
                              <div className="vts-audit-note">法规：{pkg.legal_citations.join('；')}</div>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                <div className="vts-pager">
                  <span className="vts-mono">
                    {state.decisionsPage} / {state.decisionsTotalPages} 页 · 共 {state.decisionsTotal} 条
                  </span>
                  <div className="vts-pager-controls">
                    <select
                      aria-label="每页条数"
                      value={state.decisionsPageSize}
                      onChange={(e) => {
                        const nextSize = Number.parseInt(e.target.value, 10) || 5;
                        setExpandedDecisionId(null);
                        void vtsStore.loadDecisions(sessionId, { page: 1, pageSize: nextSize });
                      }}
                    >
                      <option value={5}>5/页</option>
                      <option value={10}>10/页</option>
                      <option value={20}>20/页</option>
                    </select>
                    <button
                      type="button"
                      className="vts-chip-btn"
                      disabled={state.decisionsPage <= 1}
                      onClick={() => {
                        setExpandedDecisionId(null);
                        void vtsStore.loadDecisions(sessionId, { page: state.decisionsPage - 1 });
                      }}
                    >
                      上一页
                    </button>
                    <button
                      type="button"
                      className="vts-chip-btn"
                      disabled={state.decisionsPage >= state.decisionsTotalPages}
                      onClick={() => {
                        setExpandedDecisionId(null);
                        void vtsStore.loadDecisions(sessionId, { page: state.decisionsPage + 1 });
                      }}
                    >
                      下一页
                    </button>
                  </div>
                </div>
              </>
            )}
          </section>
        )}

        {/* ===== 7. 图层管理 ===== */}
        {state.activePanel === 'layers' && <LayersPanel state={state} />}
      </div>
    </aside>
  );
}
