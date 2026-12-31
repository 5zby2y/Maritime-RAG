import { formatWindByUnit } from '../../lib/mapLayers';
import { vtsStore, type VtsState } from '../../lib/vtsStore';
import type { MapContextChip } from '../../types/vts';
import Icon from '../Icon';

interface Props {
  state: VtsState;
  anchor?: { x: number; y: number; vw: number; vh: number } | null;
  onAskNow: (question: string, context?: MapContextChip | null) => void;
}

function computePopoverStyle(anchor?: { x: number; y: number; vw: number; vh: number } | null): {
  style?: React.CSSProperties;
  placement: 'above' | 'below' | 'docked';
} {
  if (!anchor) return { placement: 'docked' };
  const cardW = 310;
  const margin = 16;
  const clampedX = Math.max(margin + cardW / 2, Math.min(anchor.vw - margin - cardW / 2, anchor.x));
  const placeBelow = anchor.y < 230;
  const top = placeBelow ? Math.min(anchor.vh - 180, anchor.y + 18) : Math.max(20, anchor.y - 18);
  return {
    placement: placeBelow ? 'below' : 'above',
    style: {
      left: `${Math.round(clampedX)}px`,
      top: `${Math.round(top)}px`,
    },
  };
}

export default function InspectCard({ state, anchor, onAskNow }: Props) {
  const { inspect, inspecting } = state;
  if (!inspect && !inspecting) return null;

  const { style, placement } = computePopoverStyle(anchor);
  const cls =
    placement === 'docked'
      ? 'vts-probe-card docked'
      : `vts-probe-card anchored ${placement}`;

  if (inspect?.kind === 'weather') {
    const pt = inspect.point;
    return (
      <aside className={cls} style={style}>
        <div className="vts-probe-head">
          <div className="vts-probe-title">
            <span className="vts-probe-badge weather">气象</span>
            <strong className="vts-mono">
              {pt.lat.toFixed(3)}°N, {pt.lon.toFixed(3)}°E
            </strong>
          </div>
          <button type="button" className="vts-close-x" onClick={() => vtsStore.setInspect(null)} aria-label="关闭气象卡片">
            ×
          </button>
        </div>
        <div className="vts-probe-body">
          {pt.coverage_status === 'outside_time_range' ? (
            <p className="vts-muted-line">
              当前观测时间超出本地 ERA5 气象覆盖范围（2023-06-30 ~ 2023-07-31 UTC）。
            </p>
          ) : pt.coverage_status === 'outside_coverage' ? (
            <p className="vts-muted-line">该坐标超出本地 ERA5 空间覆盖范围（100°E–150°E, 0°N–60°N）。</p>
          ) : (
            <>
              <div className="vts-muted-line vts-mono">ERA5 整点：{pt.matched_time} UTC</div>
              <div className="vts-probe-metrics vts-mono">
                {pt.wind && (
                  <span>
                    10m风 <b>{formatWindByUnit(pt.wind.speed_kt, state.windUnit)}</b> ({pt.wind.beaufort}级 · {pt.wind.compass_16} {pt.wind.direction_from_deg}°)
                  </span>
                )}
                {pt.pressure_hpa != null && (
                  <span>
                    气压 <b>{pt.pressure_hpa} hPa</b>
                  </span>
                )}
                {pt.wave && (
                  <span>
                    有效波高 <b>{pt.wave.swh_m} m</b>
                  </span>
                )}
                {pt.swell && pt.swell.shts_m != null && (
                  <span>
                    涌浪 <b>{pt.swell.shts_m} m</b>
                    {pt.swell.mdts_deg != null ? ` (${pt.swell.compass_16} ${pt.swell.mdts_deg}°)` : ''}
                  </span>
                )}
              </div>
              {pt.note && <p className="vts-muted-line">{pt.note}</p>}
              <div className="vts-probe-actions">
                <button
                  type="button"
                  className="vts-btn-ghost sm"
                  onClick={() =>
                    onAskNow(
                      `请结合 ${pt.matched_time} UTC 在 (${pt.lat.toFixed(3)}°N, ${pt.lon.toFixed(3)}°E) 测得的 ERA5 实况（风速 ${pt.wind?.speed_kt ?? '-'} kt / ${pt.wind?.beaufort ?? '-'} 级、气压 ${pt.pressure_hpa ?? '-'} hPa、有效波高 ${pt.wave?.swh_m ?? '-'} m、涌浪 ${pt.swell?.shts_m ?? '-'} m）评估该海域通航适航性与防风浪建议。`,
                    )
                  }
                >
                  <Icon name="sparkle" />
                  <span>AI 适航评估</span>
                </button>
              </div>
            </>
          )}
        </div>
      </aside>
    );
  }

  if (inspect?.kind === 'typhoon') {
    const { storm, point } = inspect;
    return (
      <aside className={cls} style={style}>
        <div className="vts-probe-head">
          <div className="vts-probe-title">
            <span className="vts-probe-badge typhoon">台风</span>
            <strong>
              {storm.name} · {point.obs_time.slice(5, 16)}
            </strong>
          </div>
          <button type="button" className="vts-close-x" onClick={() => vtsStore.setInspect(null)} aria-label="关闭卡片">
            ×
          </button>
        </div>
        <div className="vts-probe-body">
          <div className="vts-probe-metrics">
            <span>风速 <b>{point.max_wind_kt ?? '-'} kt</b></span>
            <span>气压 <b>{point.min_pres_hpa ?? '-'} hPa</b></span>
            <span>移速 <b>{point.storm_speed_kt ?? '-'} kn</b></span>
          </div>
          <p className="vts-muted-line vts-mono">
            {point.lat.toFixed(3)}°N, {point.lon.toFixed(3)}°E
          </p>
          <div className="vts-probe-actions">
            <button
              type="button"
              className="vts-btn-ghost sm"
              onClick={() =>
                onAskNow(`请结合台风 ${storm.name} 在 ${point.obs_time} UTC 的气象强度给出 VTS 预警与避风建议。`)
              }
            >
              <Icon name="sparkle" />
              <span>AI 防台建议</span>
            </button>
          </div>
        </div>
      </aside>
    );
  }

  return (
    <aside className={cls} style={style}>
      <div className="vts-probe-head">
        <div className="vts-probe-title">
          <span className="vts-probe-badge depth">探针</span>
          <strong className="vts-mono">
            {inspecting ? '查询水深中…' : `${inspect?.lat.toFixed(4)}°N, ${inspect?.lon.toFixed(4)}°E`}
          </strong>
        </div>
        <button type="button" className="vts-close-x" onClick={() => vtsStore.setInspect(null)} aria-label="关闭探针卡片">
          ×
        </button>
      </div>
      {inspect && (
        <div className="vts-probe-body">
          {inspect.feature && (
            <div className="vts-probe-feature">
              <div>
                <span className="vts-code">{inspect.feature.feature_code}</span>{' '}
                <strong>{inspect.feature.name || '未命名海图要素'}</strong>
              </div>
              {inspect.feature.restriction && <div className="vts-muted-line">限制：{inspect.feature.restriction}</div>}
              {inspect.feature.info && <div className="vts-muted-line">{inspect.feature.info}</div>}
            </div>
          )}

          {inspect.depth.chart_depth_m != null ? (
            <div className="vts-probe-metrics">
              <span className="vts-source-tag s102">S-102 5m</span>
              <span>水深 <b>{inspect.depth.chart_depth_m} m</b></span>
              {inspect.depth.local_5x5_min_depth_m != null && (
                <span>5×5最浅 <b>{inspect.depth.local_5x5_min_depth_m} m</b></span>
              )}
              {inspect.depth.ukc_assessment && (
                <span className={inspect.depth.ukc_assessment.safe ? 'vts-pill ok' : 'vts-pill danger'}>
                  UKC {inspect.depth.ukc_assessment.ukc_m} m · {inspect.depth.ukc_assessment.safe ? '安全' : '不足'}
                </span>
              )}
            </div>
          ) : inspect.depth.s101_fallback ? (
            <>
              <div className="vts-probe-metrics">
                <span className="vts-source-tag s101">S-101 参考</span>
                {(inspect.depth.s101_fallback.depth_band_min_m != null ||
                  inspect.depth.s101_fallback.depth_band_max_m != null) && (
                  <span>
                    水深带{' '}
                    <b>
                      {inspect.depth.s101_fallback.depth_band_min_m ?? '?'}~
                      {inspect.depth.s101_fallback.depth_band_max_m ?? '?'} m
                    </b>
                  </span>
                )}
                {inspect.depth.s101_fallback.nearest_sounding_m != null && (
                  <span>
                    水深点 <b>{inspect.depth.s101_fallback.nearest_sounding_m} m</b>
                    {inspect.depth.s101_fallback.nearest_sounding_dist_m != null
                      ? ` (${Math.round(inspect.depth.s101_fallback.nearest_sounding_dist_m)}m)`
                      : ''}
                  </span>
                )}
                {inspect.depth.ukc_assessment && (
                  <span className={inspect.depth.ukc_assessment.safe ? 'vts-pill ok' : 'vts-pill danger'}>
                    参考 UKC {inspect.depth.ukc_assessment.ukc_m} m ·{' '}
                    {inspect.depth.ukc_assessment.safe ? '安全' : '不足'}
                  </span>
                )}
              </div>
              <p className="vts-muted-line">
                {inspect.depth.note || 'S-102 该处无格网，当前为 S-101 参考水深'}
              </p>
            </>
          ) : (
            <p className="vts-muted-line">{inspect.depth.note || inspect.depth.message || '该位置无有效水深'}</p>
          )}

          {inspect.nearby_features.length > 0 && (
            <ul className="vts-nearby-list">
              {inspect.nearby_features.slice(0, 3).map((f, idx) => (
                <li key={idx}>
                  <span className="vts-code">{f.feature_code}</span>
                  <span>{f.name || '未命名要素'}</span>
                </li>
              ))}
            </ul>
          )}

          <div className="vts-probe-actions">
            <button
              type="button"
              className="vts-btn-ghost sm"
              onClick={() =>
                onAskNow(
                  inspect.feature
                    ? `请说明该海图要素（${inspect.feature.feature_code} ${inspect.feature.name || ''}）对应的通航法规要求与注意事项。`
                    : '请评估当前选中测点的水深条件、UKC 裕度与周边通航风险。',
                )
              }
            >
              <Icon name="sparkle" />
              <span>AI 研判该区域</span>
            </button>
          </div>
        </div>
      )}
    </aside>
  );
}
