import { useCallback, useEffect, useState } from 'react';
import { useVtsStore, vtsStore } from '../../lib/vtsStore';
import type { ClickMode, MapContextChip } from '../../types/vts';
import ConfirmDialog, { type Confirmation } from '../ConfirmDialog';
import VtsBottomTray from './VtsBottomTray';
import VtsFloatingControls from './VtsFloatingControls';
import VtsIconRail from './VtsIconRail';
import VtsMapCanvas from './VtsMapCanvas';
import VtsReportModal from './VtsReportModal';
import VtsSideDrawer from './VtsSideDrawer';
import './vts.css';

interface VtsWorkspaceProps {
  sessionId: string | null;
  copilotBusy?: boolean;
  onAskNow: (question: string, context?: MapContextChip | null) => void;
}

const CLICK_MODE_HINTS: Record<
  Exclude<
    ClickMode,
    'inspect' | 'draw_nogo_poly' | 'measure' | 'draw_analysis_rect' | 'draw_analysis_circle' | 'draw_analysis_poly'
  >,
  string
> = {
  own_pos: '设置本船当前船位：请在海图可航水域点击定位',
  own_dest: '设置本船目的航路点：请在目标航道点击定位',
  avoid_origin: '设置远海避台起航点：请在西北太平洋/台湾海峡海上点击定位（11°N–29°N, 112°E–136°E）',
  avoid_dest: '设置远海避台目的港：请在目标海域点击定位（11°N–29°N, 112°E–136°E）',
  add_target: '放置会遇他船：请在海图点击放置船位',
  add_nogo_circle: '添加圆形禁航区：请在海图点击圆心位置',
  weather_probe: '气象点查模式：点击海图任意位置查看当前 UTC 时刻的 10m 风速、风向、气压、波高与涌浪',
};

export default function VtsWorkspace({ sessionId, copilotBusy = false, onAskNow }: VtsWorkspaceProps) {
  const state = useVtsStore();
  const [chartMeta, setChartMeta] = useState<{ cells: string[]; count: number } | null>(null);
  const [confirmAction, setConfirmAction] = useState<Confirmation | null>(null);

  const handleChartMeta = useCallback((meta: { cells: string[]; count: number } | null) => {
    setChartMeta(meta);
  }, []);

  useEffect(() => {
    if (!state.toast) return;
    const timer = window.setTimeout(() => vtsStore.clearToast(), 3200);
    return () => window.clearTimeout(timer);
  }, [state.toast]);

  return (
    <section
      className="vts-workstation"
      aria-label="岸基电子海图与智能航行态势台"
    >
      {/* 100vw × 100vh 全屏电子海图画布 */}
      <div className="vts-map-stage">
        <VtsMapCanvas state={state} onChartMeta={handleChartMeta} onAskNow={onAskNow} />

        {/* 左侧 56px 图标导航轨 + 单一业务工作抽屉 */}
        <VtsIconRail state={state} sessionId={sessionId} />
        <VtsSideDrawer
          state={state}
          sessionId={sessionId}
          onAskNow={onAskNow}
          onConfirm={setConfirmAction}
        />

        {/* 四角悬浮控件（统一搜索、AI 入口、右侧图层/工具栏、左下航海 HUD） */}
        <VtsFloatingControls
          state={state}
          chartMeta={chartMeta}
          copilotBusy={copilotBusy}
          onAskNow={onAskNow}
        />

        {/* 底部上下文托盘：沿程水深/UKC 剖面图 + 统一时间轴动态回放 */}
        <VtsBottomTray state={state} />

        {/* 交互式绘图 / 测距 / 选点顶部居中轻引导条 */}
        {state.clickMode === 'measure' && (
          <div className="vts-draw-banner" role="status">
            <span>
              <strong>海图测距模式</strong> · 已标 <b>{state.measurePoints.length}</b> 点（单击连续测距，双击完成）
            </span>
            <div className="vts-draw-banner-btns">
              <button
                type="button"
                className="vts-chip-btn"
                disabled={state.measurePoints.length === 0}
                onClick={() => vtsStore.undoMeasurePoint()}
              >
                撤销一点
              </button>
              <button
                type="button"
                className="vts-chip-btn danger"
                disabled={state.measurePoints.length === 0}
                onClick={() => vtsStore.clearMeasure()}
              >
                清除尺线
              </button>
              <button type="button" className="vts-chip-btn" onClick={() => vtsStore.cancelInteractionMode()}>
                退出 (Esc)
              </button>
            </div>
          </div>
        )}

        {state.clickMode === 'draw_nogo_poly' && (
          <div className="vts-draw-banner" role="status">
            <span>
              <strong>多边形禁航区绘制中</strong> · 已选 <b>{state.draftPolygon.length}</b> 点（单击选点，双击或点首点闭合）
            </span>
            <div className="vts-draw-banner-btns">
              <button
                type="button"
                className="vts-btn-primary sm"
                disabled={state.draftPolygon.length < 3}
                onClick={() => vtsStore.finishPolygonDraw()}
              >
                完成闭合
              </button>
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
                className="vts-chip-btn"
                onClick={() => vtsStore.cancelInteractionMode()}
              >
                取消 (Esc)
              </button>
            </div>
          </div>
        )}

        {state.clickMode === 'draw_analysis_rect' && (
          <div className="vts-draw-banner" role="status">
            <span>
              <strong>矩形选船模式</strong> ·{' '}
              {state.draftRectCorner
                ? '已选首个角点，移动鼠标点击对角点完成框选（平移地图不改变选区）'
                : '请在海图上点击首个角点开始划定分析海域'}
            </span>
            <div className="vts-draw-banner-btns">
              {state.draftRectCorner && (
                <button type="button" className="vts-chip-btn" onClick={() => vtsStore.setDraftRectCorner(null)}>
                  重选起点
                </button>
              )}
              <button type="button" className="vts-chip-btn" onClick={() => vtsStore.cancelInteractionMode()}>
                取消 (Esc)
              </button>
            </div>
          </div>
        )}

        {state.clickMode === 'draw_analysis_circle' && (
          <div className="vts-draw-banner" role="status">
            <span>
              <strong>圆形选船模式</strong> · 当前半径 <b>{state.analysisCircleRadiusNm || '30'} nm</b>（移动鼠标预览范围，点击圆心位置完成圈选）
            </span>
            <div className="vts-draw-banner-btns">
              <button type="button" className="vts-chip-btn" onClick={() => vtsStore.cancelInteractionMode()}>
                取消 (Esc)
              </button>
            </div>
          </div>
        )}

        {state.clickMode === 'draw_analysis_poly' && (
          <div className="vts-draw-banner" role="status">
            <span>
              <strong>多边形选船绘制中</strong> · 已选 <b>{state.draftAnalysisPoly.length}</b> 点（单击选点，双击或点起点闭合）
            </span>
            <div className="vts-draw-banner-btns">
              <button
                type="button"
                className="vts-btn-primary sm"
                disabled={state.draftAnalysisPoly.length < 3}
                onClick={() => vtsStore.finishAnalysisPolyDraw()}
              >
                完成闭合
              </button>
              <button
                type="button"
                className="vts-chip-btn"
                disabled={state.draftAnalysisPoly.length === 0}
                onClick={() => vtsStore.undoAnalysisPolyVertex()}
              >
                撤销
              </button>
              <button type="button" className="vts-chip-btn" onClick={() => vtsStore.cancelInteractionMode()}>
                取消 (Esc)
              </button>
            </div>
          </div>
        )}

        {state.clickMode !== 'inspect' &&
          state.clickMode !== 'draw_nogo_poly' &&
          state.clickMode !== 'measure' &&
          state.clickMode !== 'draw_analysis_rect' &&
          state.clickMode !== 'draw_analysis_circle' &&
          state.clickMode !== 'draw_analysis_poly' && (
            <div className="vts-draw-banner" role="status">
              <span>{CLICK_MODE_HINTS[state.clickMode]}</span>
              <button type="button" className="vts-chip-btn" onClick={() => vtsStore.cancelInteractionMode()}>
                取消 (Esc)
              </button>
            </div>
          )}

        {state.toast && <div className="vts-toast">{state.toast}</div>}
      </div>

      <VtsReportModal state={state} onAskNow={onAskNow} />
      <ConfirmDialog confirmation={confirmAction} onClose={() => setConfirmAction(null)} />
    </section>
  );
}
