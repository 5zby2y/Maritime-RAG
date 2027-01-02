import { useEffect, useMemo, useRef, useState } from 'react';
import { formatUtcString, parseUtcMs } from '../../lib/mapLayers';
import { vtsStore, type VtsState } from '../../lib/vtsStore';
import type { TrackWindowPreset } from '../../types/vts';
import Icon from '../Icon';
import UtcDateTimePicker from './UtcDateTimePicker';

interface Props {
  state: VtsState;
  compact?: boolean;
  onTogglePlay?: () => void;
  speedOptions?: readonly number[];
}

const SCALE_ITEMS: ReadonlyArray<{ preset: TrackWindowPreset; label: string }> = [
  { preset: 'all', label: '全月' },
  { preset: '7d', label: '7天' },
  { preset: '72h', label: '3天' },
  { preset: '24h', label: '1天' },
];

const MIN_SPAN_MS = 3600_000; // 最短选区 1 小时

function formatDurationZh(spanMs: number): string {
  const hours = Math.max(1, Math.round(spanMs / 3600_000));
  if (hours < 48) return `${hours} 小时`;
  const days = spanMs / 86_400_000;
  return days >= 9.95 ? `${Math.round(days)} 天` : `${days.toFixed(1).replace(/\.0$/, '')} 天`;
}

export default function VtsGfwTimebar({
  state,
  compact = false,
  onTogglePlay,
  speedOptions = [1, 2, 4, 8],
}: Props) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const [calendarOpen, setCalendarOpen] = useState(false);
  const [calStart, setCalStart] = useState('');
  const [calEnd, setCalEnd] = useState('');

  // 全数据集 UTC 起止时间
  const dsMinMs = parseUtcMs(state.aisMeta?.time_range?.min_time) ?? parseUtcMs(state.aisWindowStart) ?? 0;
  const dsMaxMs = parseUtcMs(state.aisMeta?.time_range?.max_time) ?? parseUtcMs(state.aisWindowEnd) ?? dsMinMs + 86_400_000;
  const dsSpanMs = Math.max(MIN_SPAN_MS, dsMaxMs - dsMinMs);

  const curWinStartMs = Math.max(dsMinMs, Math.min(dsMaxMs - MIN_SPAN_MS, parseUtcMs(state.aisWindowStart) ?? dsMinMs));
  const curWinEndMs = Math.max(curWinStartMs + MIN_SPAN_MS, Math.min(dsMaxMs, parseUtcMs(state.aisWindowEnd) ?? dsMaxMs));
  const curAtMs = parseUtcMs(state.aisAtTime) ?? curWinEndMs;

  // 拖拽态本地预览 [startMs, endMs]，松手时统一提交避免频繁触发 DuckDB 查询
  const [dragRange, setDragRange] = useState<[number, number] | null>(null);
  const dragModeRef = useRef<'left' | 'right' | 'move' | null>(null);
  const dragOriginRef = useRef<{ clientX: number; s0: number; e0: number; width: number }>({
    clientX: 0,
    s0: curWinStartMs,
    e0: curWinEndMs,
    width: 1,
  });

  const effStartMs = dragRange ? dragRange[0] : curWinStartMs;
  const effEndMs = dragRange ? dragRange[1] : curWinEndMs;
  const leftPct = ((effStartMs - dsMinMs) / dsSpanMs) * 100;
  const rightPct = ((effEndMs - dsMinMs) / dsSpanMs) * 100;
  const widthPct = Math.max(1.2, rightPct - leftPct);
  const playheadPct = Math.max(0, Math.min(100, ((curAtMs - dsMinMs) / dsSpanMs) * 100));

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      const mode = dragModeRef.current;
      if (!mode) return;
      const { clientX, s0, e0, width } = dragOriginRef.current;
      const deltaMs = ((e.clientX - clientX) / Math.max(1, width)) * dsSpanMs;
      // 按小时吸附，拖拽顺滑且时间戳整洁
      const snapHour = (ms: number) => Math.round(ms / 3600_000) * 3600_000;
      let nextS = s0;
      let nextE = e0;
      if (mode === 'left') {
        nextS = Math.max(dsMinMs, Math.min(e0 - MIN_SPAN_MS, snapHour(s0 + deltaMs)));
      } else if (mode === 'right') {
        nextE = Math.min(dsMaxMs, Math.max(s0 + MIN_SPAN_MS, snapHour(e0 + deltaMs)));
      } else {
        const span = e0 - s0;
        nextS = snapHour(s0 + deltaMs);
        if (nextS < dsMinMs) nextS = dsMinMs;
        if (nextS + span > dsMaxMs) nextS = dsMaxMs - span;
        nextE = nextS + span;
      }
      setDragRange([nextS, nextE]);
    };

    const onUp = () => {
      if (!dragModeRef.current) return;
      dragModeRef.current = null;
      setDragRange((prev) => {
        if (prev) {
          vtsStore.setAisCustomWindow(formatUtcString(prev[0]), formatUtcString(prev[1]));
        }
        return null;
      });
    };

    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [dsMinMs, dsMaxMs, dsSpanMs]);

  const startDrag = (mode: 'left' | 'right' | 'move', e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const rect = trackRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    vtsStore.setAisPlaybackPlaying(false);
    dragModeRef.current = mode;
    dragOriginRef.current = {
      clientX: e.clientX,
      s0: curWinStartMs,
      e0: curWinEndMs,
      width: rect.width,
    };
    setDragRange([curWinStartMs, curWinEndMs]);
  };

  const handleTrackClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (dragModeRef.current) return;
    const rect = trackRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const clickedMs = dsMinMs + frac * dsSpanMs;
    const snapped = Math.round(clickedMs / 600_000) * 600_000;
    vtsStore.setAisPlaybackPlaying(false);
    // 若点在选区内部则仅移动当前时刻；点在选区外则保持当前窗口跨度平移过去
    if (snapped >= curWinStartMs && snapped <= curWinEndMs) {
      vtsStore.setAisAtTime(formatUtcString(snapped), {
        refreshSnapshot: true,
        refreshDetail: true,
        keepWindow: true,
      });
    } else {
      const half = (curWinEndMs - curWinStartMs) / 2;
      let ns = snapped - half;
      let ne = snapped + half;
      if (ns < dsMinMs) {
        ns = dsMinMs;
        ne = Math.min(dsMaxMs, dsMinMs + 2 * half);
      }
      if (ne > dsMaxMs) {
        ne = dsMaxMs;
        ns = Math.max(dsMinMs, dsMaxMs - 2 * half);
      }
      vtsStore.setAisCustomWindow(formatUtcString(ns), formatUtcString(ne));
      vtsStore.setAisAtTime(formatUtcString(snapped), {
        refreshSnapshot: true,
        refreshDetail: true,
        keepWindow: true,
      });
    }
  };

  // 生成底部日期刻度（5 个均匀分布的 UTC 日期标签）
  const ticks = useMemo(() => {
    const out: Array<{ pct: number; label: string }> = [];
    const n = 5;
    for (let i = 0; i < n; i++) {
      const frac = i / (n - 1);
      const ms = dsMinMs + frac * dsSpanMs;
      out.push({ pct: frac * 100, label: formatUtcString(ms).slice(5, 10) });
    }
    return out;
  }, [dsMinMs, dsSpanMs]);

  // 仿 Global Fishing Watch 对称活动波纹带（有 areaTrendData 时按真实活跃度映射，无数据时展示平稳基带）
  const ribbonPath = useMemo(() => {
    const W = 600;
    const H = 26;
    const mid = H / 2;
    const td = state.areaTrendData;
    const buckets = td?.buckets || [];
    if (buckets.length >= 2) {
      const vals = buckets.map((b) => (b.data_status === 'ok' ? (b.vessel_count ?? 0) : 0));
      const maxV = Math.max(1, ...vals);
      const pts: Array<{ x: number; amp: number }> = [];
      for (let i = 0; i < buckets.length; i++) {
        const bMs = parseUtcMs(buckets[i].bucket_time);
        if (bMs == null) continue;
        const x = Math.max(0, Math.min(W, ((bMs - dsMinMs) / dsSpanMs) * W));
        const amp = 2 + (vals[i] / maxV) * (mid - 3);
        pts.push({ x, amp });
      }
      if (pts.length >= 2) {
        const top = pts.map((p, idx) => `${idx === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${(mid - p.amp).toFixed(1)}`).join(' ');
        const bot = pts
          .slice()
          .reverse()
          .map((p) => `L${p.x.toFixed(1)},${(mid + p.amp).toFixed(1)}`)
          .join(' ');
        return `${top} ${bot} Z`;
      }
    }
    return `M0,${mid - 4} L${W},${mid - 4} L${W},${mid + 4} L0,${mid + 4} Z`;
  }, [state.areaTrendData, dsMinMs, dsSpanMs]);

  const startLabel = formatUtcString(effStartMs).slice(0, 16);
  const endLabel = formatUtcString(effEndMs).slice(0, 16);
  const spanLabel = formatDurationZh(effEndMs - effStartMs);

  return (
    <div className={compact ? 'vts-gfw-bar compact' : 'vts-gfw-bar'}>
      {/* 顶部起止范围指示条 */}
      <div className="vts-gfw-range-bar vts-mono">
        <span>
          <strong>
            {startLabel} ~ {endLabel} UTC
          </strong>
          <em className="vts-gfw-span-badge">{spanLabel}</em>
        </span>
        <span className="vts-gfw-hint">
          {dragRange ? '松开鼠标应用所选时间范围…' : '拖动左右手柄缩放跨度，拖动中间区段平移时间'}
        </span>
      </div>

      <div className="vts-gfw-main">
        {/* 左侧 GFW 紧凑控制坞：播放 + 日历 + 竖排跨度 */}
        <div className="vts-gfw-left">
          {onTogglePlay && (
            <button
              type="button"
              className="vts-play-btn"
              onClick={onTogglePlay}
              aria-label={state.aisPlaybackPlaying ? '暂停播放' : '开始播放'}
              title={state.aisPlaybackPlaying ? '暂停回放' : '播放当前选定时间段'}
            >
              <Icon name={state.aisPlaybackPlaying ? 'pause' : 'play'} />
            </button>
          )}
          <div className="vts-gfw-cal-wrap">
            <button
              type="button"
              className={calendarOpen ? 'vts-icon-btn sm active' : 'vts-icon-btn sm'}
              title="自定义精确起止日期 (UTC)"
              aria-label="自定义起止日期"
              onClick={() => {
                setCalStart(formatUtcString(curWinStartMs));
                setCalEnd(formatUtcString(curWinEndMs));
                setCalendarOpen((v) => !v);
              }}
            >
              <Icon name="clock" />
            </button>
            {calendarOpen && (
              <div className="vts-gfw-cal-popover">
                <div className="vts-section-head">
                  <strong>自定义时间范围 (UTC)</strong>
                  <button type="button" className="vts-mini-link" onClick={() => setCalendarOpen(false)}>
                    关闭
                  </button>
                </div>
                <div className="vts-input-group">
                  <span>开始时间</span>
                  <UtcDateTimePicker
                    value={calStart}
                    min={state.aisMeta?.time_range?.min_time}
                    max={state.aisMeta?.time_range?.max_time}
                    label="开始时间 (UTC)"
                    onChange={setCalStart}
                  />
                </div>
                <div className="vts-input-group">
                  <span>结束时间</span>
                  <UtcDateTimePicker
                    value={calEnd}
                    min={state.aisMeta?.time_range?.min_time}
                    max={state.aisMeta?.time_range?.max_time}
                    label="结束时间 (UTC)"
                    onChange={setCalEnd}
                  />
                </div>
                <button
                  type="button"
                  className="vts-btn-primary sm"
                  style={{ width: '100%', marginTop: 6 }}
                  onClick={() => {
                    vtsStore.setAisCustomWindow(calStart, calEnd);
                    setCalendarOpen(false);
                  }}
                >
                  应用时间范围
                </button>
              </div>
            )}
          </div>

          <div className="vts-gfw-scale-stack" role="group" aria-label="快捷时间跨度">
            {SCALE_ITEMS.map((item) => (
              <button
                key={item.preset}
                type="button"
                className={state.aisWindowPreset === item.preset ? 'vts-gfw-scale-btn active' : 'vts-gfw-scale-btn'}
                onClick={() => vtsStore.setAreaTrendRange(item.preset)}
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>

        {/* 中央全数据集双向刷选时间轨道 */}
        <div className="vts-gfw-track-col">
          <div
            ref={trackRef}
            className="vts-gfw-track"
            onClick={handleTrackClick}
            role="region"
            aria-label="全局时间范围刷选条"
          >
            {/* 背景对称活动波纹 + 选区内高亮对齐波纹（仿 Global Fishing Watch） */}
            <svg className="vts-gfw-ribbon" viewBox="0 0 600 26" preserveAspectRatio="none" aria-hidden="true">
              <path d={ribbonPath} fill="rgba(15, 118, 110, 0.16)" />
            </svg>
            <svg
              className="vts-gfw-ribbon-active"
              viewBox="0 0 600 26"
              preserveAspectRatio="none"
              style={{ clipPath: `inset(0 ${Math.max(0, 100 - rightPct).toFixed(2)}% 0 ${Math.max(0, leftPct).toFixed(2)}%)` }}
              aria-hidden="true"
            >
              <path d={ribbonPath} fill="rgba(13, 148, 136, 0.62)" />
            </svg>

            {/* 选区外部弱化遮罩 */}
            <div className="vts-gfw-mask" style={{ left: 0, width: `${leftPct}%` }} />
            <div className="vts-gfw-mask" style={{ left: `${rightPct}%`, right: 0 }} />

            {/* 可拖拽高亮选区窗口 */}
            <div
              className={dragRange ? 'vts-gfw-window dragging' : 'vts-gfw-window'}
              style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
              onMouseDown={(e) => startDrag('move', e)}
              onClick={(e) => e.stopPropagation()}
              title="按住拖动平移整个时间段"
            >
              <button
                type="button"
                className="vts-gfw-handle left"
                aria-label="拖动调整开始时间"
                onMouseDown={(e) => startDrag('left', e)}
                onClick={(e) => e.stopPropagation()}
              >
                ‹
              </button>
              <button
                type="button"
                className="vts-gfw-handle right"
                aria-label="拖动调整结束时间"
                onMouseDown={(e) => startDrag('right', e)}
                onClick={(e) => e.stopPropagation()}
              >
                ›
              </button>
            </div>

            {/* 当前观测时刻指示针 */}
            <div
              className="vts-gfw-playhead"
              style={{ left: `${playheadPct}%` }}
              title={`当前观测时刻：${state.aisAtTime.slice(0, 16)} UTC`}
            />
          </div>

          <div className="vts-gfw-ticks vts-mono">
            {ticks.map((t) => (
              <span key={t.label} style={{ left: `${t.pct}%` }}>
                {t.label}
              </span>
            ))}
          </div>
        </div>

        {/* 右侧倍速控制（仅非紧凑模式显示） */}
        {!compact && (
          <div className="vts-speed-group" aria-label="回放倍速">
            {speedOptions.map((spd) => (
              <button
                key={spd}
                type="button"
                className={state.aisPlaybackSpeed === spd ? 'vts-speed-btn active' : 'vts-speed-btn'}
                onClick={() => vtsStore.setAisPlaybackSpeed(spd)}
              >
                {spd}×
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
