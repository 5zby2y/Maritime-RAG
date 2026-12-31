import { useEffect, useMemo, useRef, useState } from 'react';
import {
  findNearestTyphoonPointAtUtc,
  fmtFixed,
  formatUtcShort,
  formatUtcString,
  haversineNm,
  interpolateAlongWaypoints,
  interpolateTrackAtUtc,
  offsetLatLon,
  parseFiniteNumber,
  parseUtcMs,
  STRATEGY_SHORT,
  typhoonIntensityOf,
} from '../../lib/mapLayers';
import { exportTrendCsv } from '../../lib/spatialExport';
import { vtsStore, type VtsState } from '../../lib/vtsStore';
import type { AisTrack, AisTrackPoint, TrackWindowPreset, TyphoonTrackPoint, VesselExposurePoint } from '../../types/vts';
import Icon from '../Icon';

interface Props {
  state: VtsState;
}

type NavCurveMode = 'both' | 'speed' | 'cog';

const SPEED_OPTIONS = [1, 2, 5, 10] as const;
// 真实时间轴每现实秒推进的 UTC 分钟数（1×=6分/秒, 2×=15分/秒, 5×=45分/秒, 10×=120分/秒）
const PLAYBACK_MIN_PER_SEC: Record<number, number> = {
  1: 6,
  2: 15,
  5: 45,
  10: 120,
};

interface SpeedSeries {
  mmsi: string;
  color: string;
  track: AisTrack;
  segments: AisTrackPoint[][];
}

function splitTrackSegments(track: AisTrack): AisTrackPoint[][] {
  const pts = track.points || [];
  if (!pts.length) return [];
  const gapMs = (track.gap_minutes ?? 30) * 60_000;
  const segs: AisTrackPoint[][] = [];
  let cur: AisTrackPoint[] = [];
  for (let i = 0; i < pts.length; i++) {
    const pt = pts[i];
    if (!cur.length) {
      cur.push(pt);
      continue;
    }
    const prev = cur[cur.length - 1];
    const t0 = parseUtcMs(prev.updatetime);
    const t1 = parseUtcMs(pt.updatetime);
    const isBreak =
      (prev.segment_id != null && pt.segment_id != null && prev.segment_id !== pt.segment_id) ||
      (t0 != null && t1 != null && t1 - t0 > gapMs);
    if (isBreak) {
      segs.push(cur);
      cur = [pt];
    } else {
      cur.push(pt);
    }
  }
  if (cur.length) segs.push(cur);
  return segs;
}

/** 生成航向 (COG 0-360°) 折线路径，当跨 0°/360° 跳变 (>180°) 时自动断开，避免竖直伪线 */
function buildCogPathSegments(
  seg: AisTrackPoint[],
  xOf: (ms: number) => number,
  yOf: (deg: number) => number,
): string[] {
  const paths: string[] = [];
  let curCoords: string[] = [];
  let prevDeg: number | null = null;
  for (const p of seg) {
    const ms = parseUtcMs(p.updatetime);
    if (ms == null || p.course == null || !Number.isFinite(p.course)) {
      if (curCoords.length >= 2) {
        paths.push(curCoords.map((c, idx) => `${idx === 0 ? 'M' : 'L'}${c}`).join(' '));
      }
      curCoords = [];
      prevDeg = null;
      continue;
    }
    const deg = ((p.course % 360) + 360) % 360;
    if (prevDeg != null && Math.abs(deg - prevDeg) > 180) {
      if (curCoords.length >= 2) {
        paths.push(curCoords.map((c, idx) => `${idx === 0 ? 'M' : 'L'}${c}`).join(' '));
      }
      curCoords = [];
    }
    curCoords.push(`${xOf(ms).toFixed(1)},${yOf(deg).toFixed(1)}`);
    prevDeg = deg;
  }
  if (curCoords.length >= 2) {
    paths.push(curCoords.map((c, idx) => `${idx === 0 ? 'M' : 'L'}${c}`).join(' '));
  }
  return paths;
}

/** 按缺失段与空值分段生成折线路径，绝不跨缺报或空值连线 */
function buildExposurePaths(
  pts: Array<{ pt: VesselExposurePoint; ms: number }>,
  getVal: (p: VesselExposurePoint) => number | null | undefined,
  xOf: (ms: number) => number,
  yOf: (v: number) => number,
  gapMs: number,
  wrapDeg = false,
): string[] {
  const out: string[] = [];
  let cur: string[] = [];
  let prevMs: number | null = null;
  let prevSeg: number | null = null;
  let prevVal: number | null = null;

  for (const { pt, ms } of pts) {
    const raw = getVal(pt);
    const val = raw != null && Number.isFinite(raw) ? (wrapDeg ? ((raw % 360) + 360) % 360 : raw) : null;
    const isBreak =
      val == null ||
      (prevSeg != null && pt.segment_id !== prevSeg) ||
      (prevMs != null && ms - prevMs > gapMs) ||
      (wrapDeg && prevVal != null && val != null && Math.abs(val - prevVal) > 180);
    if (isBreak) {
      if (cur.length >= 2) out.push(cur.map((c, i) => `${i === 0 ? 'M' : 'L'}${c}`).join(' '));
      cur = [];
    }
    if (val != null) {
      cur.push(`${xOf(ms).toFixed(1)},${yOf(val).toFixed(1)}`);
      prevMs = ms;
      prevSeg = pt.segment_id;
      prevVal = val;
    } else {
      prevMs = null;
      prevVal = null;
    }
  }
  if (cur.length >= 2) out.push(cur.map((c, i) => `${i === 0 ? 'M' : 'L'}${c}`).join(' '));
  return out;
}

export default function VtsBottomTray({ state }: Props) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [navCurveMode, setNavCurveMode] = useState<NavCurveMode>('both');
  const [trendMetric, setTrendMetric] = useState<'vessels' | 'hours' | 'speed'>('vessels');
  const [trendHoverIdx, setTrendHoverIdx] = useState<number | null>(null);
  const [speedHoverPt, setSpeedHoverPt] = useState<{
    mmsi: string;
    color: string;
    pt: AisTrackPoint;
    x: number;
    ySpeed: number;
    yCog: number | null;
  } | null>(null);
  const [tyHoverPt, setTyHoverPt] = useState<{
    pt: TyphoonTrackPoint;
    x: number;
    yWind: number | null;
    yPres: number | null;
  } | null>(null);
  const [expHoverPt, setExpHoverPt] = useState<{
    pt: VesselExposurePoint;
    x: number;
  } | null>(null);
  const trayRef = useRef<HTMLElement>(null);
  const [chartWidth, setChartWidth] = useState(960);
  const svgRef = useRef<SVGSVGElement>(null);
  const speedSvgRef = useRef<SVGSVGElement>(null);
  const tySvgRef = useRef<SVGSVGElement>(null);
  const expSvgRef = useRef<SVGSVGElement>(null);

  const activePlan = useMemo(
    () => state.plans.find((p) => p.plan_id === state.selectedPlanId) || null,
    [state.plans, state.selectedPlanId],
  );
  const ownSpeedKn = parseFiniteNumber(state.ownShip.speedKn, 10.0);

  // 收集当前活跃的 AIS 轨迹序列（固定船舶 + 当前选中单船）
  const speedSeries = useMemo<SpeedSeries[]>(() => {
    const list: SpeedSeries[] = [];
    const seen = new Set<string>();
    for (const p of state.pinnedVessels) {
      if (!p.visible || !p.track || p.track.points.length < 2) continue;
      seen.add(p.mmsi);
      list.push({ mmsi: p.mmsi, color: p.color, track: p.track, segments: splitTrackSegments(p.track) });
    }
    if (
      state.selectedVesselTrack &&
      state.selectedVesselTrack.points.length >= 2 &&
      !seen.has(state.selectedVesselTrack.mmsi)
    ) {
      list.push({
        mmsi: state.selectedVesselTrack.mmsi,
        color: '#0284c7',
        track: state.selectedVesselTrack,
        segments: splitTrackSegments(state.selectedVesselTrack),
      });
    }
    return list;
  }, [state.pinnedVessels, state.selectedVesselTrack]);

  const hasProfile = state.mode === 's100' && Boolean(activePlan && activePlan.waypoints.length >= 2);
  const hasEncounterTimeline = state.mode === 's100' && Boolean(activePlan && activePlan.waypoints.length >= 2);
  const hasGlobalUtcTimeline = Boolean(state.aisWindowStart && state.aisWindowEnd && state.aisAtTime);
  const hasSpeedChart = speedSeries.length > 0;
  const hasTyphoonChart = Boolean(state.typhoonVisible && state.selectedTyphoon && state.typhoonTrack.length >= 2);
  const hasExposureChart = Boolean(
    state.vesselExposureLoading ||
      state.vesselExposureError ||
      (state.vesselExposure && state.vesselExposure.series.length >= 2),
  );
  const hasTrendChart = Boolean(
    state.areaTrendLoading ||
      state.areaTrendError ||
      (state.areaTrendData && state.areaTrendData.buckets.length > 0),
  );

  const canShow =
    state.bottomTrayOpen &&
    (hasProfile || hasGlobalUtcTimeline || hasSpeedChart || hasTyphoonChart || hasExposureChart || hasTrendChart);

  const winStartMs = parseUtcMs(state.aisWindowStart) ?? 0;
  const winEndMs = parseUtcMs(state.aisWindowEnd) ?? 0;
  const curAtMs = parseUtcMs(state.aisAtTime) ?? winEndMs;
  const winSpanMs = Math.max(60_000, winEndMs - winStartMs);
  const utcProgress = Math.max(0, Math.min(1, (curAtMs - winStartMs) / winSpanMs));

  // 1. S-100 动态会遇推演播放引擎（保留原逻辑）
  useEffect(() => {
    if (!state.timelinePlaying || !canShow || state.bottomTrayTab !== 'timeline' || !hasEncounterTimeline) return;
    let rafId = 0;
    let lastTs = performance.now();
    const tick = (now: number) => {
      const dtSec = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;
      const cur = vtsStore.snapshot();
      const next = cur.timelineProgress + (dtSec * cur.timelineSpeed) / 18;
      if (next >= 1) {
        vtsStore.setTimelineProgress(1);
        vtsStore.setTimelinePlaying(false);
        return;
      }
      vtsStore.setTimelineProgress(next);
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [state.timelinePlaying, canShow, state.bottomTrayTab, hasEncounterTimeline]);

  // 2. 全局真实 UTC 时间戳回放引擎（支持 AIS 与全年份台风同步推进，后台节流刷新全海域快照）
  useEffect(() => {
    if (!state.aisPlaybackPlaying || !hasGlobalUtcTimeline) return;
    let rafId = 0;
    let lastPerf = performance.now();
    let lastSnapSync = performance.now();

    const tick = (now: number) => {
      const dtSec = Math.min(0.12, (now - lastPerf) / 1000);
      lastPerf = now;
      const cur = vtsStore.snapshot();
      const sMs = parseUtcMs(cur.aisWindowStart);
      const eMs = parseUtcMs(cur.aisWindowEnd);
      const cMs = parseUtcMs(cur.aisAtTime);
      if (sMs == null || eMs == null || cMs == null || eMs <= sMs) {
        vtsStore.setAisPlaybackPlaying(false);
        return;
      }
      const minPerSec = PLAYBACK_MIN_PER_SEC[cur.aisPlaybackSpeed] ?? 15;
      const nextMs = cMs + dtSec * minPerSec * 60_000;
      const shouldSyncSnap = now - lastSnapSync >= 1100;
      if (nextMs >= eMs) {
        vtsStore.setAisAtTime(formatUtcString(eMs), { refreshSnapshot: true, keepWindow: true, unclamped: true });
        vtsStore.setAisPlaybackPlaying(false);
        return;
      }
      if (shouldSyncSnap) lastSnapSync = now;
      vtsStore.setAisAtTime(formatUtcString(Math.round(nextMs / 1000) * 1000), {
        refreshSnapshot: shouldSyncSnap,
        keepWindow: true,
        unclamped: true,
      });
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [state.aisPlaybackPlaying, hasGlobalUtcTimeline]);

  // 预计算 S-100 动态会遇 TCPA
  const encounterMeta = useMemo(() => {
    if (!hasEncounterTimeline || !activePlan) return null;
    const endStats = interpolateAlongWaypoints(activePlan.waypoints, ownSpeedKn, 1e6);
    const totalMin = Math.max(1, endStats.totalMin);
    let minDcpaNm = Infinity;
    let tcpaFrac: number | null = null;
    let tcpaMin = 0;
    if (state.targetShips.length > 0) {
      const steps = 80;
      for (let i = 0; i <= steps; i++) {
        const frac = i / steps;
        const tMin = frac * totalMin;
        const ownPt = interpolateAlongWaypoints(activePlan.waypoints, ownSpeedKn, tMin);
        for (const tgt of state.targetShips) {
          const moved =
            tgt.sog > 0 ? offsetLatLon(tgt.lat, tgt.lon, tgt.cog, (tgt.sog * 1852 * tMin) / 60) : [tgt.lon, tgt.lat];
          const d = haversineNm([ownPt.lat, ownPt.lon], [moved[1], moved[0]]);
          if (d < minDcpaNm) {
            minDcpaNm = d;
            tcpaFrac = frac;
            tcpaMin = tMin;
          }
        }
      }
    }
    const curMin = state.timelineProgress * totalMin;
    const curOwn = interpolateAlongWaypoints(activePlan.waypoints, ownSpeedKn, curMin);
    let curClosestNm: number | null = null;
    let curClosestName = '';
    for (const tgt of state.targetShips) {
      const moved =
        tgt.sog > 0 ? offsetLatLon(tgt.lat, tgt.lon, tgt.cog, (tgt.sog * 1852 * curMin) / 60) : [tgt.lon, tgt.lat];
      const d = haversineNm([curOwn.lat, curOwn.lon], [moved[1], moved[0]]);
      if (curClosestNm == null || d < curClosestNm) {
        curClosestNm = d;
        curClosestName = tgt.name;
      }
    }
    return {
      totalMin,
      totalNm: endStats.totalNm,
      curMin,
      curHeading: Math.round(curOwn.heading),
      curClosestNm,
      curClosestName,
      minDcpaNm: Number.isFinite(minDcpaNm) ? minDcpaNm : null,
      tcpaFrac,
      tcpaMin,
    };
  }, [hasEncounterTimeline, activePlan, ownSpeedKn, state.targetShips, state.timelineProgress]);

  // 当前台风在全局 UTC 时刻的同步状态
  const syncedTyphoon = useMemo(() => {
    if (!state.typhoonVisible || !state.selectedTyphoon || !state.typhoonTrack.length) return null;
    return findNearestTyphoonPointAtUtc(state.typhoonTrack, curAtMs);
  }, [state.typhoonVisible, state.selectedTyphoon, state.typhoonTrack, curAtMs]);

  // B12 台风强度曲线预计算
  const typhoonChartGeom = useMemo(() => {
    if (!hasTyphoonChart) return null;
    const valid = state.typhoonTrack
      .map((pt) => ({ pt, ms: parseUtcMs(pt.obs_time) }))
      .filter((x): x is { pt: TyphoonTrackPoint; ms: number } => x.ms != null);
    if (valid.length < 2) return null;
    const startMs = valid[0].ms;
    const endMs = valid[valid.length - 1].ms;
    const spanMs = Math.max(3600_000, endMs - startMs);
    const winds = valid.map((x) => x.pt.max_wind_kt).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    const press = valid.map((x) => x.pt.min_pres_hpa).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    const maxWind = Math.max(70, Math.ceil(((winds.length ? Math.max(...winds) : 64) + 12) / 20) * 20);
    const minPres = press.length ? Math.floor((Math.min(...press) - 8) / 10) * 10 : 920;
    const maxPres = press.length ? Math.max(1010, Math.ceil((Math.max(...press) + 4) / 10) * 10) : 1020;
    return { valid, startMs, endMs, spanMs, maxWind, minPres, maxPres: Math.max(minPres + 20, maxPres) };
  }, [hasTyphoonChart, state.typhoonTrack]);

  // B18 单船沿途气象与台风暴露多曲线预计算
  const exposureGeom = useMemo(() => {
    const exp = state.vesselExposure;
    if (!exp || exp.series.length < 2) return null;
    const pts = exp.series
      .map((pt) => ({ pt, ms: parseUtcMs(pt.time_utc) }))
      .filter((x): x is { pt: VesselExposurePoint; ms: number } => x.ms != null);
    if (pts.length < 2) return null;
    const startMs = pts[0].ms;
    const endMs = pts[pts.length - 1].ms;
    const spanMs = Math.max(60_000, endMs - startMs);
    const maxSpeed = Math.max(
      16,
      Math.ceil((Math.max(...pts.map((x) => x.pt.speed ?? 0)) + 2) / 4) * 4,
    );
    const maxWind = Math.max(
      40,
      Math.ceil((Math.max(...pts.map((x) => x.pt.wind_speed_kt ?? 0)) + 8) / 10) * 10,
    );
    const maxWave = Math.max(
      4,
      Math.ceil(Math.max(...pts.map((x) => Math.max(x.pt.swh_m ?? 0, x.pt.swell_height_m ?? 0))) + 1),
    );
    const dists = pts.map((x) => x.pt.typhoon_dist_nm).filter((v): v is number => v != null && Number.isFinite(v));
    const ratios = pts.map((x) => x.pt.r34_ratio).filter((v): v is number => v != null && Number.isFinite(v));
    const hasTyBand = dists.length >= 2;
    const maxDist = hasTyBand ? Math.max(200, Math.ceil((Math.max(...dists) + 30) / 50) * 50) : 300;
    const maxRatio = ratios.length ? Math.max(2.0, Math.ceil((Math.max(...ratios) + 0.4) * 2) / 2) : 2.5;
    return {
      exp,
      pts,
      startMs,
      endMs,
      spanMs,
      gapMs: (exp.gap_minutes || 30) * 60_000,
      maxSpeed,
      maxWind,
      maxWave,
      hasTyBand,
      maxDist,
      maxRatio,
    };
  }, [state.vesselExposure]);

  const drawerOpen = state.activePanel !== null;

  // 同步测量底部托盘真实像素宽度，确保所有 SVG 图表与坐标轴文字严格按 1:1 比例渲染，杜绝横拉变形
  useEffect(() => {
    const el = trayRef.current;
    if (!el || !canShow) return;
    const measure = () => {
      const next = Math.max(420, Math.round(el.clientWidth - 24));
      setChartWidth((prev) => (Math.abs(prev - next) >= 2 ? next : prev));
    };
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [canShow, drawerOpen, state.bottomTrayTab]);

  if (!canShow) return null;

  const activeTab =
    state.bottomTrayTab === 'profile' && hasProfile
      ? 'profile'
      : state.bottomTrayTab === 'trend' && hasTrendChart
        ? 'trend'
        : state.bottomTrayTab === 'exposure' && hasExposureChart
          ? 'exposure'
          : state.bottomTrayTab === 'typhoon' && hasTyphoonChart
            ? 'typhoon'
            : state.bottomTrayTab === 'speed' && hasSpeedChart
              ? 'speed'
              : 'timeline';

  const profile = state.routeProfile;

  // ----- S-100 水深剖面 SVG 几何 -----
  const svgW = chartWidth;
  const svgH = 116;
  const padL = 36;
  const padR = 12;
  const padT = 10;
  const padB = 20;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  let maxDepthScale = 22;
  if (profile && profile.points.length > 0) {
    const valid = profile.points.map((p) => p.depth_m).filter((v): v is number => v != null);
    const hi = Math.max(profile.required_chart_depth_m + 3, ...(valid.length ? valid : [15]));
    maxDepthScale = Math.ceil(hi / 5) * 5;
  }

  const xOfDist = (distNm: number) =>
    padL + (profile && profile.total_distance_nm > 0 ? (distNm / profile.total_distance_nm) * plotW : 0);
  const yOfDepth = (depthM: number) =>
    padT + (Math.max(0, Math.min(maxDepthScale, depthM)) / maxDepthScale) * plotH;

  let linePath = '';
  let areaPath = '';
  if (profile && profile.points.length >= 2) {
    const coords = profile.points
      .filter((p) => p.depth_m != null)
      .map((p) => [xOfDist(p.distance_nm), yOfDepth(p.depth_m as number)] as const);
    if (coords.length >= 2) {
      linePath = coords.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
      areaPath = `${linePath} L${coords[coords.length - 1][0].toFixed(1)},${padT} L${coords[0][0].toFixed(1)},${padT} Z`;
    }
  }

  const hoveredPt =
    profile && hoverIdx != null && hoverIdx >= 0 && hoverIdx < profile.points.length
      ? profile.points[hoverIdx]
      : null;

  // ----- A06 多船航行曲线（航速 + 航向 COG 双图 / 单图）SVG 几何 -----
  let maxSpeedScale = 18;
  for (const s of speedSeries) {
    for (const p of s.track.points) {
      if (p.speed != null && p.speed > maxSpeedScale) maxSpeedScale = Math.ceil((p.speed + 2) / 4) * 4;
    }
  }
  const navSvgH = navCurveMode === 'both' ? 140 : 114;
  const speedTop = 8;
  const speedH = navCurveMode === 'both' ? 50 : navSvgH - padT - padB;
  const cogTop = navCurveMode === 'both' ? 68 : 8;
  const cogH = navCurveMode === 'both' ? 50 : navSvgH - padT - padB;
  const xOfUtc = (ms: number) => padL + Math.max(0, Math.min(1, (ms - winStartMs) / winSpanMs)) * plotW;
  const yOfSpeed = (kn: number) => speedTop + (1 - Math.max(0, Math.min(maxSpeedScale, kn)) / maxSpeedScale) * speedH;
  const yOfCog = (deg: number) => {
    const norm = ((deg % 360) + 360) % 360;
    return cogTop + (1 - norm / 360) * cogH;
  };

  // ----- B12 台风强度曲线 SVG 几何（左轴风速 kt + 右轴气压 hPa） -----
  const tySvgH = 116;
  const tyPadL = 40;
  const tyPadR = 46;
  const tyPadT = 10;
  const tyPadB = 20;
  const tyPlotW = svgW - tyPadL - tyPadR;
  const tyPlotH = tySvgH - tyPadT - tyPadB;
  const xOfTyUtc = (ms: number) =>
    tyPadL + (typhoonChartGeom ? Math.max(0, Math.min(1, (ms - typhoonChartGeom.startMs) / typhoonChartGeom.spanMs)) * tyPlotW : 0);
  const yOfTyWind = (kt: number) =>
    tyPadT + (1 - Math.max(0, Math.min(typhoonChartGeom?.maxWind ?? 120, kt)) / (typhoonChartGeom?.maxWind ?? 120)) * tyPlotH;
  const yOfTyPres = (hpa: number) => {
    const lo = typhoonChartGeom?.minPres ?? 920;
    const hi = typhoonChartGeom?.maxPres ?? 1020;
    return tyPadT + (1 - Math.max(0, Math.min(1, (hpa - lo) / Math.max(1, hi - lo)))) * tyPlotH;
  };

  function handleProfileMove(e: React.MouseEvent<SVGSVGElement>) {
    if (!profile || profile.points.length === 0 || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * svgW;
    const frac = Math.max(0, Math.min(1, (relX - padL) / plotW));
    const idx = Math.round(frac * (profile.points.length - 1));
    setHoverIdx(idx);
    const pt = profile.points[idx];
    if (pt) vtsStore.setProfileHoverCoord([pt.lat, pt.lon]);
  }

  function handleProfileLeave() {
    setHoverIdx(null);
    vtsStore.setProfileHoverCoord(null);
  }

  function findClosestSpeedPoint(clientX: number): {
    mmsi: string;
    color: string;
    pt: AisTrackPoint;
    x: number;
    ySpeed: number;
    yCog: number | null;
    ms: number;
  } | null {
    if (!speedSvgRef.current || speedSeries.length === 0) return null;
    const rect = speedSvgRef.current.getBoundingClientRect();
    const relX = ((clientX - rect.left) / Math.max(1, rect.width)) * svgW;
    const frac = Math.max(0, Math.min(1, (relX - padL) / plotW));
    const targetMs = winStartMs + frac * winSpanMs;

    // 优先匹配当前选中船舶，否则匹配第一条可见轨迹
    const primary = speedSeries.find((s) => s.mmsi === state.selectedVesselMmsi) || speedSeries[0];
    let bestPt: AisTrackPoint | null = null;
    let bestDiff = Infinity;
    let bestMs = targetMs;
    for (const p of primary.track.points) {
      const ms = parseUtcMs(p.updatetime);
      if (ms == null) continue;
      const diff = Math.abs(ms - targetMs);
      if (diff < bestDiff) {
        bestDiff = diff;
        bestPt = p;
        bestMs = ms;
      }
    }
    if (!bestPt) return null;
    return {
      mmsi: primary.mmsi,
      color: primary.color,
      pt: bestPt,
      x: xOfUtc(bestMs),
      ySpeed: yOfSpeed(bestPt.speed ?? 0),
      yCog: bestPt.course != null && Number.isFinite(bestPt.course) ? yOfCog(bestPt.course) : null,
      ms: bestMs,
    };
  }

  function handleSpeedMove(e: React.MouseEvent<SVGSVGElement>) {
    const found = findClosestSpeedPoint(e.clientX);
    if (!found) {
      setSpeedHoverPt(null);
      vtsStore.setProfileHoverCoord(null);
      return;
    }
    setSpeedHoverPt({
      mmsi: found.mmsi,
      color: found.color,
      pt: found.pt,
      x: found.x,
      ySpeed: found.ySpeed,
      yCog: found.yCog,
    });
    vtsStore.setProfileHoverCoord([found.pt.lat, found.pt.lon]);
  }

  function handleSpeedLeave() {
    setSpeedHoverPt(null);
    vtsStore.setProfileHoverCoord(null);
  }

  function handleSpeedClick(e: React.MouseEvent<SVGSVGElement>) {
    const found = findClosestSpeedPoint(e.clientX);
    if (!found) return;
    vtsStore.setAisPlaybackPlaying(false);
    vtsStore.setAisAtTime(found.pt.updatetime, { refreshSnapshot: true, refreshDetail: true, keepWindow: true });
  }

  // A06: 地图轨迹点悬停反向同步到底部航行曲线
  const mapHoverSpeedPt = (() => {
    if (speedHoverPt || !state.trackHoverTimeUtc || speedSeries.length === 0) return null;
    const targetMs = parseUtcMs(state.trackHoverTimeUtc);
    if (targetMs == null) return null;
    const primary = speedSeries.find((s) => s.mmsi === state.selectedVesselMmsi) || speedSeries[0];
    let bestPt: AisTrackPoint | null = null;
    let bestDiff = Infinity;
    let bestMs = targetMs;
    for (const p of primary.track.points) {
      const ms = parseUtcMs(p.updatetime);
      if (ms == null) continue;
      const d = Math.abs(ms - targetMs);
      if (d < bestDiff) {
        bestDiff = d;
        bestPt = p;
        bestMs = ms;
      }
    }
    if (!bestPt) return null;
    return {
      mmsi: primary.mmsi,
      color: '#059669',
      pt: bestPt,
      x: xOfUtc(bestMs),
      ySpeed: yOfSpeed(bestPt.speed ?? 0),
      yCog: bestPt.course != null && Number.isFinite(bestPt.course) ? yOfCog(bestPt.course) : null,
      fromMap: true,
    };
  })();

  const activeSpeedHover = speedHoverPt ? { ...speedHoverPt, fromMap: false } : mapHoverSpeedPt;

  // B18 沿途多曲线坐标换算与悬停/点击联动
  const expPadL = 40;
  const expPadR = 42;
  const expPlotW = svgW - expPadL - expPadR;
  const expSvgH = exposureGeom?.hasTyBand ? 184 : 134;
  const expB1Top = 6;
  const expB1H = 44;
  const expB2Top = 60;
  const expB2H = 48;
  const expB3Top = 118;
  const expB3H = 46;
  const xOfExpUtc = (ms: number) =>
    expPadL + (exposureGeom ? Math.max(0, Math.min(1, (ms - exposureGeom.startMs) / exposureGeom.spanMs)) * expPlotW : 0);
  const yOfExpSpeed = (kn: number) =>
    expB1Top + (1 - Math.max(0, Math.min(exposureGeom?.maxSpeed ?? 20, kn)) / (exposureGeom?.maxSpeed ?? 20)) * expB1H;
  const yOfExpCog = (deg: number) => expB1Top + (1 - (((deg % 360) + 360) % 360) / 360) * expB1H;
  const yOfExpWind = (kt: number) =>
    expB2Top + (1 - Math.max(0, Math.min(exposureGeom?.maxWind ?? 50, kt)) / (exposureGeom?.maxWind ?? 50)) * expB2H;
  const yOfExpWave = (m: number) =>
    expB2Top + (1 - Math.max(0, Math.min(exposureGeom?.maxWave ?? 6, m)) / (exposureGeom?.maxWave ?? 6)) * expB2H;
  const yOfExpDist = (nm: number) =>
    expB3Top + (1 - Math.max(0, Math.min(exposureGeom?.maxDist ?? 300, nm)) / (exposureGeom?.maxDist ?? 300)) * expB3H;
  const yOfExpRatio = (r: number) =>
    expB3Top + (1 - Math.max(0, Math.min(exposureGeom?.maxRatio ?? 2.5, r)) / (exposureGeom?.maxRatio ?? 2.5)) * expB3H;

  function findClosestExposurePoint(clientX: number): { pt: VesselExposurePoint; x: number } | null {
    if (!expSvgRef.current || !exposureGeom) return null;
    const rect = expSvgRef.current.getBoundingClientRect();
    const relX = ((clientX - rect.left) / Math.max(1, rect.width)) * svgW;
    const frac = Math.max(0, Math.min(1, (relX - expPadL) / expPlotW));
    const targetMs = exposureGeom.startMs + frac * exposureGeom.spanMs;
    let best = exposureGeom.pts[0];
    let bestDiff = Math.abs(best.ms - targetMs);
    for (const item of exposureGeom.pts) {
      const d = Math.abs(item.ms - targetMs);
      if (d < bestDiff) {
        best = item;
        bestDiff = d;
      }
    }
    return { pt: best.pt, x: xOfExpUtc(best.ms) };
  }

  function handleExpMove(e: React.MouseEvent<SVGSVGElement>) {
    const found = findClosestExposurePoint(e.clientX);
    if (!found) {
      setExpHoverPt(null);
      vtsStore.setProfileHoverCoord(null);
      return;
    }
    setExpHoverPt(found);
    vtsStore.setProfileHoverCoord([found.pt.lat, found.pt.lon]);
  }

  function handleExpLeave() {
    setExpHoverPt(null);
    vtsStore.setProfileHoverCoord(null);
  }

  function handleExpClick(e: React.MouseEvent<SVGSVGElement>) {
    const found = findClosestExposurePoint(e.clientX);
    if (!found || !exposureGeom) return;
    const p = found.pt;
    vtsStore.setAisPlaybackPlaying(false);
    vtsStore.setAisAtTime(p.time_utc, { refreshSnapshot: true, refreshDetail: true, keepWindow: true, unclamped: true });
    if (p.typhoon_lat != null && p.typhoon_lon != null && p.typhoon_dist_nm != null) {
      vtsStore.setTyphoonDistanceLink({
        mmsi: exposureGeom.exp.mmsi,
        vesselLat: p.lat,
        vesselLon: p.lon,
        stormLat: p.typhoon_lat,
        stormLon: p.typhoon_lon,
        distanceNm: p.typhoon_dist_nm,
        r34Ratio: p.r34_ratio,
        quadrant: p.typhoon_quadrant,
        label: '沿途气象选定时刻',
        timeUtc: p.time_utc,
        stormObsTime: p.typhoon_obs_time,
      });
    }
  }

  const activeExpHover = (() => {
    if (expHoverPt) return expHoverPt;
    if (!state.trackHoverTimeUtc || !exposureGeom) return null;
    const targetMs = parseUtcMs(state.trackHoverTimeUtc);
    if (targetMs == null) return null;
    let best = exposureGeom.pts[0];
    let bestDiff = Math.abs(best.ms - targetMs);
    for (const item of exposureGeom.pts) {
      const d = Math.abs(item.ms - targetMs);
      if (d < bestDiff) {
        best = item;
        bestDiff = d;
      }
    }
    return { pt: best.pt, x: xOfExpUtc(best.ms) };
  })();

  function findClosestTyphoonPoint(clientX: number): {
    pt: TyphoonTrackPoint;
    x: number;
    yWind: number | null;
    yPres: number | null;
  } | null {
    if (!tySvgRef.current || !typhoonChartGeom) return null;
    const rect = tySvgRef.current.getBoundingClientRect();
    const relX = ((clientX - rect.left) / Math.max(1, rect.width)) * svgW;
    const frac = Math.max(0, Math.min(1, (relX - tyPadL) / tyPlotW));
    const targetMs = typhoonChartGeom.startMs + frac * typhoonChartGeom.spanMs;
    let best = typhoonChartGeom.valid[0];
    let bestDiff = Math.abs(best.ms - targetMs);
    for (const item of typhoonChartGeom.valid) {
      const d = Math.abs(item.ms - targetMs);
      if (d < bestDiff) {
        best = item;
        bestDiff = d;
      }
    }
    return {
      pt: best.pt,
      x: xOfTyUtc(best.ms),
      yWind: best.pt.max_wind_kt != null ? yOfTyWind(best.pt.max_wind_kt) : null,
      yPres: best.pt.min_pres_hpa != null ? yOfTyPres(best.pt.min_pres_hpa) : null,
    };
  }

  function handleTyMove(e: React.MouseEvent<SVGSVGElement>) {
    const found = findClosestTyphoonPoint(e.clientX);
    if (!found) {
      setTyHoverPt(null);
      vtsStore.setProfileHoverCoord(null);
      return;
    }
    setTyHoverPt(found);
    vtsStore.setProfileHoverCoord([found.pt.lat, found.pt.lon]);
  }

  function handleTyLeave() {
    setTyHoverPt(null);
    vtsStore.setProfileHoverCoord(null);
  }

  function handleTyClick(e: React.MouseEvent<SVGSVGElement>) {
    const found = findClosestTyphoonPoint(e.clientX);
    if (!found) return;
    vtsStore.setAisPlaybackPlaying(false);
    vtsStore.setAisAtTime(found.pt.obs_time, { refreshSnapshot: true, keepWindow: false, unclamped: true });
  }

  function toggleUtcPlay() {
    if (state.aisPlaybackPlaying) {
      vtsStore.setAisPlaybackPlaying(false);
    } else {
      if (utcProgress >= 0.992) {
        vtsStore.setAisAtTime(state.aisWindowStart, { refreshSnapshot: true, keepWindow: true, unclamped: true });
      }
      vtsStore.setAisPlaybackPlaying(true);
    }
  }

  function toggleEncounterPlay() {
    if (state.timelinePlaying) {
      vtsStore.setTimelinePlaying(false);
    } else {
      if (state.timelineProgress >= 0.995) vtsStore.setTimelineProgress(0);
      vtsStore.setTimelinePlaying(true);
    }
  }

  return (
    <section
      ref={trayRef}
      className={drawerOpen ? 'vts-bottom-tray shifted' : 'vts-bottom-tray'}
      aria-label="全局 UTC 时间轴、航行曲线、台风强度与水深剖面"
    >
      <header className="vts-tray-head">
        <div className="vts-tray-tabs" role="tablist">
          {hasGlobalUtcTimeline && !hasEncounterTimeline && (
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'timeline'}
              className={activeTab === 'timeline' ? 'vts-tray-tab active' : 'vts-tray-tab'}
              onClick={() => vtsStore.setBottomTrayTab('timeline')}
            >
              <Icon name="clock" />
              <span>全局 UTC 时间轴</span>
            </button>
          )}
          {hasSpeedChart && (
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'speed'}
              className={activeTab === 'speed' ? 'vts-tray-tab active' : 'vts-tray-tab'}
              onClick={() => vtsStore.setBottomTrayTab('speed')}
            >
              <Icon name="chartLine" />
              <span>航行曲线 ({speedSeries.length} 船)</span>
            </button>
          )}
          {hasExposureChart && (
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'exposure'}
              className={activeTab === 'exposure' ? 'vts-tray-tab active' : 'vts-tray-tab'}
              onClick={() => vtsStore.setBottomTrayTab('exposure')}
            >
              <Icon name="wind" />
              <span>沿途风浪与暴露{state.vesselExposure ? ` (${state.vesselExposure.mmsi})` : ''}</span>
            </button>
          )}
          {hasTyphoonChart && (
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'typhoon'}
              className={activeTab === 'typhoon' ? 'vts-tray-tab active' : 'vts-tray-tab'}
              onClick={() => vtsStore.setBottomTrayTab('typhoon')}
            >
              <Icon name="typhoon" />
              <span>台风强度 ({state.selectedTyphoon?.name})</span>
            </button>
          )}
          {hasTrendChart && (
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'trend'}
              className={activeTab === 'trend' ? 'vts-tray-tab active' : 'vts-tray-tab'}
              onClick={() => vtsStore.setBottomTrayTab('trend')}
            >
              <Icon name="chartLine" />
              <span>区域趋势 ({state.areaTrendBucket === 'hour' ? '逐时' : '逐天'})</span>
            </button>
          )}
          {hasProfile && (
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'profile'}
              className={activeTab === 'profile' ? 'vts-tray-tab active' : 'vts-tray-tab'}
              onClick={() => vtsStore.setBottomTrayTab('profile')}
            >
              <Icon name="chartLine" />
              <span>沿程水深 / UKC 剖面</span>
            </button>
          )}
          {hasEncounterTimeline && (
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'timeline'}
              className={activeTab === 'timeline' ? 'vts-tray-tab active' : 'vts-tray-tab'}
              onClick={() => vtsStore.setBottomTrayTab('timeline')}
            >
              <Icon name="clock" />
              <span>动态会遇避碰推演</span>
            </button>
          )}
        </div>

        <div className="vts-tray-summary vts-mono">
          {activeTab === 'profile' && activePlan && (
            <>
              <span>{STRATEGY_SHORT[activePlan.strategy] || activePlan.plan_id}</span>
              {profile && (
                <>
                  <span>最浅 {profile.min_depth_m ?? '-'} m</span>
                  <span className={(profile.min_ukc_m ?? 99) < profile.safety_margin_m ? 'warn-text' : 'ok-text'}>
                    最小 UKC {profile.min_ukc_m ?? '-'} m
                  </span>
                </>
              )}
            </>
          )}
          {activeTab === 'exposure' && state.vesselExposure && (
            <>
              <span className="ok-text">MMSI {state.vesselExposure.mmsi}</span>
              <span>最大风 {state.vesselExposure.exposure.max_wind_kt ?? '-'} kt</span>
              <span>最大浪 {state.vesselExposure.exposure.max_swh_m ?? '-'} m</span>
              {state.vesselExposure.exposure.min_typhoon_dist_nm != null && (
                <span className="warn-text">近台风 {state.vesselExposure.exposure.min_typhoon_dist_nm} nm</span>
              )}
              <span>有效 {state.vesselExposure.exposure.observed_hours}h</span>
            </>
          )}
          {activeTab === 'typhoon' && state.selectedTyphoon && (
            <>
              <span className="warn-text">峰值 {state.selectedTyphoon.peak_wind_kt ?? '-'} kt</span>
              <span>最低气压 {state.selectedTyphoon.min_pres_hpa ?? '-'} hPa</span>
              <span>{state.typhoonTrack.length} 观测点</span>
            </>
          )}
          {activeTab === 'trend' && state.areaTrendData && (
            <>
              <span className="ok-text">覆盖 {state.areaTrendData.summary.covered_buckets} 桶</span>
              {state.areaTrendData.summary.zero_buckets > 0 && (
                <span>零值 {state.areaTrendData.summary.zero_buckets}</span>
              )}
              {state.areaTrendData.summary.no_data_buckets > 0 && (
                <span className="warn-text">无数据 {state.areaTrendData.summary.no_data_buckets}</span>
              )}
              <span>峰值 {state.areaTrendData.summary.peak_vessels} 艘</span>
              <div className="vts-preset-pills">
                <button
                  type="button"
                  className={state.areaTrendBucket === 'hour' ? 'vts-pill-mini active' : 'vts-pill-mini'}
                  onClick={() => vtsStore.setAreaTrendBucket('hour')}
                >
                  逐时
                </button>
                <button
                  type="button"
                  className={state.areaTrendBucket === 'day' ? 'vts-pill-mini active' : 'vts-pill-mini'}
                  onClick={() => vtsStore.setAreaTrendBucket('day')}
                >
                  逐天
                </button>
              </div>
              <div className="vts-preset-pills">
                {(
                  [
                    ['vessels', '船数'],
                    ['hours', '船时'],
                    ['speed', '均速'],
                  ] as const
                ).map(([mk, ml]) => (
                  <button
                    key={mk}
                    type="button"
                    className={trendMetric === mk ? 'vts-pill-mini active' : 'vts-pill-mini'}
                    onClick={() => setTrendMetric(mk)}
                  >
                    {ml}
                  </button>
                ))}
              </div>
              <button
                type="button"
                className="vts-pill-mini"
                title="导出趋势数据 CSV (C20)"
                onClick={() => exportTrendCsv(state.areaTrendData!)}
              >
                CSV
              </button>
            </>
          )}
          {activeTab === 'timeline' && hasEncounterTimeline && encounterMeta && (
            <>
              <span>
                T+{encounterMeta.curMin.toFixed(1)} / {encounterMeta.totalMin.toFixed(0)} min
              </span>
              <span>航向 {encounterMeta.curHeading}°</span>
              {encounterMeta.curClosestNm != null && (
                <span className={encounterMeta.curClosestNm < 0.5 ? 'warn-text' : 'ok-text'}>
                  距 {encounterMeta.curClosestName} {encounterMeta.curClosestNm.toFixed(2)} nm
                </span>
              )}
            </>
          )}
          {(activeTab === 'speed' || (activeTab === 'timeline' && !hasEncounterTimeline)) && (
            <>
              <span className="ok-text">{state.aisAtTime.slice(0, 19)} UTC</span>
              {syncedTyphoon && state.selectedTyphoon && (
                <span className="warn-text">
                  台风 {state.selectedTyphoon.name} {syncedTyphoon.point.max_wind_kt ?? '-'}kt
                </span>
              )}
              <div className="vts-preset-pills">
                {(['6h', '24h', '48h', '72h'] as TrackWindowPreset[]).map((p) => (
                  <button
                    key={p}
                    type="button"
                    className={state.aisWindowPreset === p ? 'vts-chip-btn primary' : 'vts-chip-btn'}
                    onClick={() => vtsStore.setAisWindowPreset(p)}
                  >
                    {p}
                  </button>
                ))}
              </div>
            </>
          )}
        </div>

        <button
          type="button"
          className="vts-close-x"
          onClick={() => vtsStore.closeBottomTray()}
          aria-label="收起底部面板"
          title="收起底部面板"
        >
          ×
        </button>
      </header>

      {/* ===== Tab 1: A06 多船航行曲线（航速 + 航向 COG 双向联动） ===== */}
      {activeTab === 'speed' && hasSpeedChart && (
        <div className="vts-profile-wrap">
          <div className="vts-speed-chart-bar">
            <button
              type="button"
              className="vts-chip-btn primary"
              onClick={toggleUtcPlay}
              title={state.aisPlaybackPlaying ? '暂停真实时间回放' : '播放真实时间回放'}
            >
              {state.aisPlaybackPlaying ? '暂停回放' : '播放轨迹'}
            </button>

            <div className="vts-preset-pills" role="tablist" aria-label="航行曲线模式">
              {(
                [
                  { id: 'both', label: '航速+航向' },
                  { id: 'speed', label: '仅航速' },
                  { id: 'cog', label: '仅航向' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  role="tab"
                  aria-selected={navCurveMode === m.id}
                  className={navCurveMode === m.id ? 'vts-chip-btn primary' : 'vts-chip-btn'}
                  onClick={() => setNavCurveMode(m.id)}
                >
                  {m.label}
                </button>
              ))}
            </div>

            <div className="vts-speed-legend">
              {speedSeries.map((s) => {
                const live = interpolateTrackAtUtc(s.track, curAtMs);
                return (
                  <span key={s.mmsi} className="vts-speed-legend-item vts-mono">
                    <i style={{ background: s.color }} />
                    <b>{s.mmsi}</b>
                    {live.status === 'active'
                      ? `${fmtFixed(live.speed, 1, 'kn')} · ${fmtFixed(live.course, 0, '°')}`
                      : live.status === 'gap'
                        ? '缺失断线'
                        : '窗口外'}
                  </span>
                );
              })}
            </div>
            <span className="vts-muted-line">悬停定位海图 · 点击跳转时刻</span>
          </div>

          <div className="vts-profile-chart-area" style={{ height: `${navSvgH}px` }}>
            <svg
              ref={speedSvgRef}
              className="vts-profile-svg"
              viewBox={`0 0 ${svgW} ${navSvgH}`}
              onMouseMove={handleSpeedMove}
              onMouseLeave={handleSpeedLeave}
              onClick={handleSpeedClick}
            >
              {/* 缺失断线区间浅灰警示带（贯穿全图） */}
              {speedSeries[0]?.track.gaps?.map((g, gi) => {
                const gs = parseUtcMs(g.start_time);
                const ge = parseUtcMs(g.end_time);
                if (gs == null || ge == null) return null;
                const x1 = xOfUtc(gs);
                const x2 = xOfUtc(ge);
                return (
                  <rect
                    key={gi}
                    x={x1}
                    y={speedTop}
                    width={Math.max(2, x2 - x1)}
                    height={navSvgH - speedTop - padB}
                    fill="rgba(148, 163, 184, 0.2)"
                  />
                );
              })}

              {/* 航速子图 */}
              {navCurveMode !== 'cog' && (
                <g>
                  {(navCurveMode === 'both' ? [0, 0.5, 1] : [0, 0.25, 0.5, 0.75, 1]).map((f) => {
                    const spdVal = Math.round((1 - f) * maxSpeedScale);
                    const y = speedTop + f * speedH;
                    return (
                      <g key={`spd-${f}`}>
                        <line x1={padL} x2={svgW - padR} y1={y} y2={y} stroke="var(--vts-border)" strokeWidth="1" />
                        <text x={padL - 5} y={y + 3} textAnchor="end" className="vts-svg-axis">
                          {spdVal}kn
                        </text>
                      </g>
                    );
                  })}
                  {speedSeries.map((s) =>
                    s.segments.map((seg, si) => {
                      const coords = seg
                        .map((p) => {
                          const ms = parseUtcMs(p.updatetime);
                          if (ms == null || p.speed == null) return null;
                          return `${xOfUtc(ms).toFixed(1)},${yOfSpeed(p.speed).toFixed(1)}`;
                        })
                        .filter((v): v is string => v != null);
                      if (coords.length < 2) return null;
                      const d = coords.map((c, idx) => `${idx === 0 ? 'M' : 'L'}${c}`).join(' ');
                      return (
                        <path
                          key={`spd-${s.mmsi}-${si}`}
                          d={d}
                          fill="none"
                          stroke={s.color}
                          strokeWidth={s.mmsi === state.selectedVesselMmsi ? '2.2' : '1.6'}
                        />
                      );
                    }),
                  )}
                </g>
              )}

              {/* 双图分隔虚线 */}
              {navCurveMode === 'both' && (
                <line
                  x1={padL}
                  x2={svgW - padR}
                  y1={63}
                  y2={63}
                  stroke="var(--vts-border-strong)"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                />
              )}

              {/* 航向 (COG 0°–360°) 子图 */}
              {navCurveMode !== 'speed' && (
                <g>
                  {(navCurveMode === 'both' ? [360, 180, 0] : [360, 270, 180, 90, 0]).map((deg) => {
                    const y = yOfCog(deg);
                    return (
                      <g key={`cog-${deg}`}>
                        <line x1={padL} x2={svgW - padR} y1={y} y2={y} stroke="var(--vts-border)" strokeWidth="1" />
                        <text x={padL - 5} y={y + 3} textAnchor="end" className="vts-svg-axis">
                          {deg}°
                        </text>
                      </g>
                    );
                  })}
                  {speedSeries.map((s) =>
                    s.segments.flatMap((seg, si) =>
                      buildCogPathSegments(seg, xOfUtc, yOfCog).map((d, pi) => (
                        <path
                          key={`cog-${s.mmsi}-${si}-${pi}`}
                          d={d}
                          fill="none"
                          stroke={s.color}
                          strokeOpacity={navCurveMode === 'both' ? 0.85 : 1}
                          strokeDasharray={navCurveMode === 'both' ? '4 2' : undefined}
                          strokeWidth={s.mmsi === state.selectedVesselMmsi ? '1.9' : '1.4'}
                        />
                      )),
                    ),
                  )}
                </g>
              )}

              {/* 当前全局 UTC 播放头竖线 */}
              <line
                x1={xOfUtc(curAtMs)}
                x2={xOfUtc(curAtMs)}
                y1={speedTop}
                y2={navSvgH - padB}
                stroke="#0f766e"
                strokeWidth="1.6"
              />

              {/* X轴 UTC 刻度 */}
              <text x={padL} y={navSvgH - 4} textAnchor="start" className="vts-svg-axis">
                {formatUtcShort(winStartMs)}
              </text>
              <text x={padL + plotW / 2} y={navSvgH - 4} textAnchor="middle" className="vts-svg-axis">
                {formatUtcShort(winStartMs + winSpanMs / 2)}
              </text>
              <text x={svgW - padR} y={navSvgH - 4} textAnchor="end" className="vts-svg-axis">
                {formatUtcShort(winEndMs)}
              </text>

              {/* 悬停垂线与轨迹同步亮点（双向：曲线悬停或地图轨迹反向悬停） */}
              {activeSpeedHover && (
                <g>
                  <line
                    x1={activeSpeedHover.x}
                    x2={activeSpeedHover.x}
                    y1={speedTop}
                    y2={navSvgH - padB}
                    stroke={activeSpeedHover.fromMap ? '#059669' : '#f59e0b'}
                    strokeWidth="1.4"
                    strokeDasharray="2 2"
                  />
                  {navCurveMode !== 'cog' && (
                    <circle
                      cx={activeSpeedHover.x}
                      cy={activeSpeedHover.ySpeed}
                      r="4"
                      fill={activeSpeedHover.fromMap ? '#059669' : '#f59e0b'}
                      stroke="#ffffff"
                      strokeWidth="1.4"
                    />
                  )}
                  {navCurveMode !== 'speed' && activeSpeedHover.yCog != null && (
                    <circle
                      cx={activeSpeedHover.x}
                      cy={activeSpeedHover.yCog}
                      r="3.8"
                      fill="#0284c7"
                      stroke="#ffffff"
                      strokeWidth="1.4"
                    />
                  )}
                </g>
              )}
            </svg>

            {activeSpeedHover && (
              <div className="vts-profile-hover-readout vts-mono">
                {activeSpeedHover.fromMap && <span className="ok-text">地图联动</span>}
                <span>{activeSpeedHover.mmsi}</span>
                <span>{activeSpeedHover.pt.updatetime.slice(5, 19)} UTC</span>
                <span className="ok-text">{fmtFixed(activeSpeedHover.pt.speed, 1, ' kn')}</span>
                <span>航向 {fmtFixed(activeSpeedHover.pt.course, 1, '°')}</span>
              </div>
            )}
          </div>
        </div>
      )}

      {/* ===== Tab 1.2: B13-B19 单船沿途风浪与台风暴露多曲线联动 ===== */}
      {activeTab === 'exposure' && hasExposureChart && (
        <div className="vts-profile-wrap">
          {state.vesselExposureLoading && !exposureGeom ? (
            <div className="vts-tray-loading">正在沿船舶轨迹批量匹配 ERA5 风/浪/涌浪与台风距离…</div>
          ) : state.vesselExposureError ? (
            <div className="vts-tray-loading">
              <span>{state.vesselExposureError}</span>{' '}
              <button
                type="button"
                className="vts-chip-btn primary"
                onClick={() => void vtsStore.loadVesselExposure(state.selectedVesselMmsi || undefined, { openTray: true })}
              >
                重试
              </button>
            </div>
          ) : !exposureGeom ? (
            <div className="vts-tray-loading">当前时间窗口内轨迹点不足，无法绘制沿途气象曲线</div>
          ) : (
            <>
              {/* B19 客观环境暴露统计条 */}
              <div className="vts-exp-kpi-bar vts-mono">
                <span>
                  风速峰值 <b>{exposureGeom.exp.exposure.max_wind_kt ?? '-'} kt</b>
                  {exposureGeom.exp.exposure.wind_exceed_hours > 0 && (
                    <em> (≥34kt {exposureGeom.exp.exposure.wind_exceed_hours}h)</em>
                  )}
                </span>
                <span>
                  波高峰值 <b>{exposureGeom.exp.exposure.max_swh_m ?? '-'} m</b>
                  {exposureGeom.exp.exposure.swh_exceed_hours > 0 && (
                    <em> (≥4m {exposureGeom.exp.exposure.swh_exceed_hours}h)</em>
                  )}
                </span>
                <span>涌浪峰值 <b>{exposureGeom.exp.exposure.max_swell_m ?? '-'} m</b></span>
                {exposureGeom.exp.exposure.min_typhoon_dist_nm != null && (
                  <button
                    type="button"
                    className="vts-mini-link"
                    title="点击还原最近观测距离帧"
                    onClick={() => {
                      const e = exposureGeom.exp.exposure;
                      if (
                        e.min_typhoon_dist_time &&
                        e.min_typhoon_dist_lat != null &&
                        e.min_typhoon_dist_lon != null &&
                        e.min_typhoon_storm_lat != null &&
                        e.min_typhoon_storm_lon != null
                      ) {
                        vtsStore.restoreTyphoonKeyMoment({
                          mmsi: exposureGeom.exp.mmsi,
                          aisTime: e.min_typhoon_dist_time,
                          vesselLat: e.min_typhoon_dist_lat,
                          vesselLon: e.min_typhoon_dist_lon,
                          stormLat: e.min_typhoon_storm_lat,
                          stormLon: e.min_typhoon_storm_lon,
                          distanceNm: e.min_typhoon_dist_nm!,
                          r34Ratio: e.min_r34_ratio,
                          stormObsTime: e.min_typhoon_storm_obs_time,
                          label: '最近观测时刻',
                          loadExposure: false,
                        });
                      }
                    }}
                  >
                    近台风 <b>{exposureGeom.exp.exposure.min_typhoon_dist_nm} nm</b>
                  </button>
                )}
                {exposureGeom.exp.exposure.min_r34_ratio != null && (
                  <span>
                    最小R34比 <b>{exposureGeom.exp.exposure.min_r34_ratio}</b> · R34暴露{' '}
                    <b>{exposureGeom.exp.exposure.r34_exposure_hours}h</b>
                  </span>
                )}
                <span className="vts-exp-qual">
                  观测 {exposureGeom.exp.exposure.observed_hours}h · 缺报 {exposureGeom.exp.exposure.unknown_gap_hours}h
                  {(exposureGeom.exp.exposure.r34_unknown_hours ?? 0) > 0
                    ? ` · 缺圈 ${exposureGeom.exp.exposure.r34_unknown_hours}h`
                    : ''}
                  {' · '}断线阈值 {exposureGeom.exp.gap_minutes}m · 全量 {exposureGeom.exp.raw_point_count ?? exposureGeom.exp.exposure.point_count} 点
                </span>
              </div>

              <div className="vts-profile-chart-area" style={{ height: `${expSvgH}px` }}>
                <svg
                  ref={expSvgRef}
                  className="vts-profile-svg"
                  viewBox={`0 0 ${svgW} ${expSvgH}`}
                  onMouseMove={handleExpMove}
                  onMouseLeave={handleExpLeave}
                  onClick={handleExpClick}
                >
                  {/* 缺报区间灰带（不累计暴露） */}
                  {exposureGeom.exp.gaps.map((g, gi) => {
                    const gs = parseUtcMs(g.start_time);
                    const ge = parseUtcMs(g.end_time);
                    if (gs == null || ge == null) return null;
                    const x1 = xOfExpUtc(gs);
                    const x2 = xOfExpUtc(ge);
                    return (
                      <rect
                        key={`egap-${gi}`}
                        x={x1}
                        y={expB1Top}
                        width={Math.max(2, x2 - x1)}
                        height={expSvgH - expB1Top - 16}
                        fill="rgba(148, 163, 184, 0.22)"
                      />
                    );
                  })}

                  {/* Band 1: 航速 (左蓝) + 航向 COG (右灰虚) */}
                  {[0, 1].map((f) => {
                    const y = expB1Top + f * expB1H;
                    return (
                      <g key={`eb1-${f}`}>
                        <line x1={expPadL} x2={svgW - expPadR} y1={y} y2={y} stroke="var(--vts-border)" strokeWidth="1" />
                        <text x={expPadL - 4} y={y + 3} textAnchor="end" className="vts-svg-axis">
                          {f === 0 ? `${exposureGeom.maxSpeed}kn` : '0kn'}
                        </text>
                        <text x={svgW - expPadR + 4} y={y + 3} textAnchor="start" className="vts-svg-axis">
                          {f === 0 ? '360°' : '0°'}
                        </text>
                      </g>
                    );
                  })}
                  {buildExposurePaths(exposureGeom.pts, (p) => p.speed, xOfExpUtc, yOfExpSpeed, exposureGeom.gapMs).map(
                    (d, i) => (
                      <path key={`espd-${i}`} d={d} fill="none" stroke="#0284c7" strokeWidth="1.9" />
                    ),
                  )}
                  {buildExposurePaths(exposureGeom.pts, (p) => p.course, xOfExpUtc, yOfExpCog, exposureGeom.gapMs, true).map(
                    (d, i) => (
                      <path key={`ecog-${i}`} d={d} fill="none" stroke="#64748b" strokeWidth="1.2" strokeDasharray="3 2" />
                    ),
                  )}

                  {/* Band 2: ERA5 风速 (左橙) + 有效波高 swh (右蓝) + 涌浪 shts (右青虚) */}
                  {[0, 1].map((f) => {
                    const y = expB2Top + f * expB2H;
                    return (
                      <g key={`eb2-${f}`}>
                        <line x1={expPadL} x2={svgW - expPadR} y1={y} y2={y} stroke="var(--vts-border)" strokeWidth="1" />
                        <text x={expPadL - 4} y={y + 3} textAnchor="end" className="vts-svg-axis" style={{ fill: '#ea580c' }}>
                          {f === 0 ? `${exposureGeom.maxWind}kt` : '0kt'}
                        </text>
                        <text x={svgW - expPadR + 4} y={y + 3} textAnchor="start" className="vts-svg-axis" style={{ fill: '#0284c7' }}>
                          {f === 0 ? `${exposureGeom.maxWave}m` : '0m'}
                        </text>
                      </g>
                    );
                  })}
                  {buildExposurePaths(exposureGeom.pts, (p) => p.wind_speed_kt, xOfExpUtc, yOfExpWind, exposureGeom.gapMs).map(
                    (d, i) => (
                      <path key={`ewind-${i}`} d={d} fill="none" stroke="#ea580c" strokeWidth="2.0" />
                    ),
                  )}
                  {buildExposurePaths(exposureGeom.pts, (p) => p.swh_m, xOfExpUtc, yOfExpWave, exposureGeom.gapMs).map(
                    (d, i) => (
                      <path key={`eswh-${i}`} d={d} fill="none" stroke="#0284c7" strokeWidth="1.8" />
                    ),
                  )}
                  {buildExposurePaths(exposureGeom.pts, (p) => p.swell_height_m, xOfExpUtc, yOfExpWave, exposureGeom.gapMs).map(
                    (d, i) => (
                      <path key={`esw-${i}`} d={d} fill="none" stroke="#0d9488" strokeWidth="1.4" strokeDasharray="4 2" />
                    ),
                  )}

                  {/* Band 3: 台风中心距离 (左琥珀) + R34 风圈距离比 (右紫虚，带 1.0 警戒线) */}
                  {exposureGeom.hasTyBand && (
                    <g>
                      {[0, 1].map((f) => {
                        const y = expB3Top + f * expB3H;
                        return (
                          <g key={`eb3-${f}`}>
                            <line x1={expPadL} x2={svgW - expPadR} y1={y} y2={y} stroke="var(--vts-border)" strokeWidth="1" />
                            <text x={expPadL - 4} y={y + 3} textAnchor="end" className="vts-svg-axis" style={{ fill: '#b45309' }}>
                              {f === 0 ? `${exposureGeom.maxDist}nm` : '0nm'}
                            </text>
                            <text x={svgW - expPadR + 4} y={y + 3} textAnchor="start" className="vts-svg-axis-right">
                              {f === 0 ? `${exposureGeom.maxRatio.toFixed(1)}×` : '0'}
                            </text>
                          </g>
                        );
                      })}
                      {/* R34 距离比 = 1.0 警戒线 */}
                      <line
                        x1={expPadL}
                        x2={svgW - expPadR}
                        y1={yOfExpRatio(1.0)}
                        y2={yOfExpRatio(1.0)}
                        stroke="#dc2626"
                        strokeWidth="1.1"
                        strokeDasharray="4 3"
                      />
                      {buildExposurePaths(exposureGeom.pts, (p) => p.typhoon_dist_nm, xOfExpUtc, yOfExpDist, exposureGeom.gapMs).map(
                        (d, i) => (
                          <path key={`edist-${i}`} d={d} fill="none" stroke="#d97706" strokeWidth="2.0" />
                        ),
                      )}
                      {buildExposurePaths(exposureGeom.pts, (p) => p.r34_ratio, xOfExpUtc, yOfExpRatio, exposureGeom.gapMs).map(
                        (d, i) => (
                          <path key={`erat-${i}`} d={d} fill="none" stroke="#7c3aed" strokeWidth="1.7" strokeDasharray="3 2" />
                        ),
                      )}
                    </g>
                  )}

                  {/* 当前全局 UTC 播放头 */}
                  {curAtMs >= exposureGeom.startMs && curAtMs <= exposureGeom.endMs && (
                    <line
                      x1={xOfExpUtc(curAtMs)}
                      x2={xOfExpUtc(curAtMs)}
                      y1={expB1Top}
                      y2={expSvgH - 16}
                      stroke="#0f766e"
                      strokeWidth="1.7"
                    />
                  )}

                  {/* X轴 UTC 时间 */}
                  <text x={expPadL} y={expSvgH - 3} textAnchor="start" className="vts-svg-axis">
                    {formatUtcShort(exposureGeom.startMs)}
                  </text>
                  <text x={expPadL + expPlotW / 2} y={expSvgH - 3} textAnchor="middle" className="vts-svg-axis">
                    {formatUtcShort(exposureGeom.startMs + exposureGeom.spanMs / 2)}
                  </text>
                  <text x={svgW - expPadR} y={expSvgH - 3} textAnchor="end" className="vts-svg-axis">
                    {formatUtcShort(exposureGeom.endMs)}
                  </text>

                  {/* 共享游标垂线 */}
                  {activeExpHover && (
                    <line
                      x1={activeExpHover.x}
                      x2={activeExpHover.x}
                      y1={expB1Top}
                      y2={expSvgH - 16}
                      stroke="#f59e0b"
                      strokeWidth="1.4"
                      strokeDasharray="2 2"
                    />
                  )}
                </svg>

                {activeExpHover && (
                  <div className="vts-profile-hover-readout vts-mono">
                    <span>{activeExpHover.pt.time_utc.slice(5, 19)} UTC</span>
                    <span>航速 {fmtFixed(activeExpHover.pt.speed, 1, 'kn')}</span>
                    <span>航向 {fmtFixed(activeExpHover.pt.course, 0, '°')}</span>
                    <span className="warn-text">
                      风 {activeExpHover.pt.wind_speed_kt != null ? `${activeExpHover.pt.wind_speed_kt}kt` : '-'}
                    </span>
                    <span className="ok-text">
                      浪 {activeExpHover.pt.swh_m != null ? `${activeExpHover.pt.swh_m}m` : '-'}
                      {activeExpHover.pt.swell_height_m != null ? `/涌${activeExpHover.pt.swell_height_m}m` : ''}
                    </span>
                    {activeExpHover.pt.typhoon_dist_nm != null && (
                      <span>
                        台风 {activeExpHover.pt.typhoon_dist_nm}nm
                        {activeExpHover.pt.r34_ratio != null ? ` (比${activeExpHover.pt.r34_ratio})` : ''}
                      </span>
                    )}
                    {activeExpHover.pt.era5_time && <span>ERA5 {activeExpHover.pt.era5_time.slice(11, 16)}</span>}
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      )}

      {/* ===== Tab 1.5: B12 台风强度曲线（最大风速 kt + 中心气压 hPa 双纵轴联动） ===== */}
      {activeTab === 'typhoon' && hasTyphoonChart && typhoonChartGeom && state.selectedTyphoon && (
        <div className="vts-profile-wrap">
          <div className="vts-speed-chart-bar">
            <button
              type="button"
              className="vts-chip-btn primary"
              onClick={() => vtsStore.syncTimelineToTyphoon({ play: !state.aisPlaybackPlaying })}
            >
              {state.aisPlaybackPlaying ? '暂停同步回放' : '同步回放全周期'}
            </button>
            <div className="vts-speed-legend">
              <span className="vts-speed-legend-item vts-mono">
                <i style={{ background: '#ea580c' }} />
                <b>最大风速 (左轴 kt)</b>
              </span>
              <span className="vts-speed-legend-item vts-mono">
                <i style={{ background: '#7c3aed' }} />
                <b>中心气压 (右轴 hPa)</b>
              </span>
            </div>
            <span className="vts-muted-line">悬停高亮台风中心 · 点击跳转 UTC 时刻</span>
          </div>

          <div className="vts-profile-chart-area" style={{ height: `${tySvgH}px` }}>
            <svg
              ref={tySvgRef}
              className="vts-profile-svg"
              viewBox={`0 0 ${svgW} ${tySvgH}`}
              onMouseMove={handleTyMove}
              onMouseLeave={handleTyLeave}
              onClick={handleTyClick}
            >
              {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                const y = tyPadT + f * tyPlotH;
                const windVal = Math.round((1 - f) * typhoonChartGeom.maxWind);
                const presVal = Math.round(
                  typhoonChartGeom.minPres + (1 - f) * (typhoonChartGeom.maxPres - typhoonChartGeom.minPres),
                );
                return (
                  <g key={`ty-grid-${f}`}>
                    <line x1={tyPadL} x2={svgW - tyPadR} y1={y} y2={y} stroke="var(--vts-border)" strokeWidth="1" />
                    <text x={tyPadL - 5} y={y + 3} textAnchor="end" className="vts-svg-axis">
                      {windVal}kt
                    </text>
                    <text x={svgW - tyPadR + 5} y={y + 3} textAnchor="start" className="vts-svg-axis-right">
                      {presVal}
                    </text>
                  </g>
                );
              })}

              {/* 34kt (TS) 与 64kt (TY) 强度阈值参考线 */}
              {[
                { kt: 34, label: '34kt TS' },
                { kt: 64, label: '64kt TY' },
              ]
                .filter((g) => g.kt < typhoonChartGeom.maxWind)
                .map((g) => (
                  <line
                    key={g.kt}
                    x1={tyPadL}
                    x2={svgW - tyPadR}
                    y1={yOfTyWind(g.kt)}
                    y2={yOfTyWind(g.kt)}
                    stroke="rgba(234, 88, 12, 0.35)"
                    strokeWidth="1"
                    strokeDasharray="4 3"
                  />
                ))}

              {/* 中心气压折线（紫色虚线） */}
              {(() => {
                const coords = typhoonChartGeom.valid
                  .filter((x) => x.pt.min_pres_hpa != null)
                  .map((x) => `${xOfTyUtc(x.ms).toFixed(1)},${yOfTyPres(x.pt.min_pres_hpa as number).toFixed(1)}`);
                if (coords.length < 2) return null;
                return (
                  <path
                    d={coords.map((c, idx) => `${idx === 0 ? 'M' : 'L'}${c}`).join(' ')}
                    fill="none"
                    stroke="#7c3aed"
                    strokeWidth="1.8"
                    strokeDasharray="4 2"
                  />
                );
              })()}

              {/* 最大风速折线（橙红色实线） */}
              {(() => {
                const coords = typhoonChartGeom.valid
                  .filter((x) => x.pt.max_wind_kt != null)
                  .map((x) => `${xOfTyUtc(x.ms).toFixed(1)},${yOfTyWind(x.pt.max_wind_kt as number).toFixed(1)}`);
                if (coords.length < 2) return null;
                return (
                  <path
                    d={coords.map((c, idx) => `${idx === 0 ? 'M' : 'L'}${c}`).join(' ')}
                    fill="none"
                    stroke="#ea580c"
                    strokeWidth="2.3"
                  />
                );
              })()}

              {/* 当前全局 UTC 时刻竖线 */}
              {curAtMs >= typhoonChartGeom.startMs && curAtMs <= typhoonChartGeom.endMs && (
                <line
                  x1={xOfTyUtc(curAtMs)}
                  x2={xOfTyUtc(curAtMs)}
                  y1={tyPadT}
                  y2={tyPadT + tyPlotH}
                  stroke="#0f766e"
                  strokeWidth="1.7"
                />
              )}

              {/* X 轴 UTC 刻度 */}
              <text x={tyPadL} y={tySvgH - 4} textAnchor="start" className="vts-svg-axis">
                {formatUtcShort(typhoonChartGeom.startMs)}
              </text>
              <text x={tyPadL + tyPlotW / 2} y={tySvgH - 4} textAnchor="middle" className="vts-svg-axis">
                {formatUtcShort(typhoonChartGeom.startMs + typhoonChartGeom.spanMs / 2)}
              </text>
              <text x={svgW - tyPadR} y={tySvgH - 4} textAnchor="end" className="vts-svg-axis">
                {formatUtcShort(typhoonChartGeom.endMs)}
              </text>

              {/* 悬停垂线与亮点 */}
              {tyHoverPt && (
                <g>
                  <line
                    x1={tyHoverPt.x}
                    x2={tyHoverPt.x}
                    y1={tyPadT}
                    y2={tyPadT + tyPlotH}
                    stroke="#f59e0b"
                    strokeWidth="1.2"
                    strokeDasharray="2 2"
                  />
                  {tyHoverPt.yWind != null && (
                    <circle cx={tyHoverPt.x} cy={tyHoverPt.yWind} r="4.2" fill="#ea580c" stroke="#ffffff" strokeWidth="1.5" />
                  )}
                  {tyHoverPt.yPres != null && (
                    <circle cx={tyHoverPt.x} cy={tyHoverPt.yPres} r="3.8" fill="#7c3aed" stroke="#ffffff" strokeWidth="1.5" />
                  )}
                </g>
              )}
            </svg>

            {tyHoverPt && (
              <div className="vts-profile-hover-readout vts-mono">
                <span>{state.selectedTyphoon.name}</span>
                <span>{tyHoverPt.pt.obs_time.slice(5, 16)} UTC</span>
                <span className="warn-text">
                  {tyHoverPt.pt.max_wind_kt ?? '-'} kt ({typhoonIntensityOf(tyHoverPt.pt.max_wind_kt).code})
                </span>
                <span>{tyHoverPt.pt.min_pres_hpa ?? '-'} hPa</span>
                {tyHoverPt.pt.storm_speed_kt != null && <span>移速 {tyHoverPt.pt.storm_speed_kt} kt</span>}
              </div>
            )}
          </div>
        </div>
      )}

      {/* ===== Tab 1.8: C12 区域交通时间趋势（逐时 / 逐天，明确区分 no_data 与真实零值） ===== */}
      {activeTab === 'trend' && (
        <div className="vts-profile-wrap">
          {state.areaTrendLoading && !state.areaTrendData ? (
            <div className="vts-tray-loading">正在统计研究区域交通时间趋势（UTC 分桶）…</div>
          ) : state.areaTrendError ? (
            <div className="vts-tray-loading">
              <span>{state.areaTrendError}</span>{' '}
              <button type="button" className="vts-chip-btn primary" onClick={() => void vtsStore.fetchAreaTrend()}>
                重试
              </button>
            </div>
          ) : !state.areaTrendData || state.areaTrendData.buckets.length === 0 ? (
            <div className="vts-tray-loading">暂无趋势分桶数据</div>
          ) : (
            (() => {
              const td = state.areaTrendData;
              const buckets = td.buckets;
              const tSvgH = 114;
              const tPadL = 42;
              const tPadR = 16;
              const tPadT = 8;
              const tPadB = 22;
              const tPlotW = svgW - tPadL - tPadR;
              const tPlotH = tSvgH - tPadT - tPadB;
              const valOf = (b: (typeof buckets)[number]) =>
                trendMetric === 'vessels'
                  ? b.vessel_count
                  : trendMetric === 'hours'
                    ? b.activity_hours
                    : b.mean_speed_kn;
              const validVals = buckets
                .filter((b) => b.data_status === 'ok')
                .map((b) => valOf(b))
                .filter((v): v is number => v != null && Number.isFinite(v));
              const maxVal = Math.max(
                trendMetric === 'speed' ? 18 : 1,
                ...(validVals.length ? validVals : [1]),
              );
              const unit = trendMetric === 'vessels' ? '艘' : trendMetric === 'hours' ? 'h' : 'kn';
              const barColor = trendMetric === 'vessels' ? '#0284c7' : trendMetric === 'hours' ? '#0f766e' : '#d97706';
              const colW = tPlotW / Math.max(1, buckets.length);
              const barW = Math.max(2, Math.min(36, colW * 0.72));
              const hovBucket =
                trendHoverIdx != null && trendHoverIdx >= 0 && trendHoverIdx < buckets.length
                  ? buckets[trendHoverIdx]
                  : null;

              return (
                <>
                  <div className="vts-speed-legend-bar">
                    <div className="vts-speed-legend vts-mono">
                      <span>单位：{unit}</span>
                      <span>斜纹灰区 = 无数据 (no_data)</span>
                      <span>底线灰柱 = 真实零值 (0)</span>
                    </div>
                    <span className="vts-muted-line">点击柱体跳转该时刻</span>
                  </div>
                  <div className="vts-profile-chart-area" style={{ height: `${tSvgH}px` }}>
                    <svg
                      className="vts-profile-svg"
                      viewBox={`0 0 ${svgW} ${tSvgH}`}
                      onMouseLeave={() => setTrendHoverIdx(null)}
                    >
                    <defs>
                      <pattern
                        id="vtsNoDataHatch"
                        width="6"
                        height="6"
                        patternTransform="rotate(45 0 0)"
                        patternUnits="userSpaceOnUse"
                      >
                        <rect width="6" height="6" fill="rgba(226, 232, 240, 0.55)" />
                        <line x1="0" y1="0" x2="0" y2="6" stroke="rgba(148, 163, 184, 0.55)" strokeWidth="2" />
                      </pattern>
                    </defs>

                    {[0, 0.5, 1].map((f) => {
                      const y = tPadT + (1 - f) * tPlotH;
                      const lblVal = f * maxVal;
                      const lbl =
                        trendMetric === 'vessels'
                          ? `${Math.round(lblVal)}`
                          : `${lblVal >= 100 ? Math.round(lblVal) : lblVal.toFixed(1)}`;
                      return (
                        <g key={f}>
                          <line x1={tPadL} x2={svgW - tPadR} y1={y} y2={y} stroke="var(--vts-border)" strokeWidth="1" />
                          <text x={tPadL - 5} y={y + 3} textAnchor="end" className="vts-svg-axis">
                            {lbl}
                          </text>
                        </g>
                      );
                    })}

                    {buckets.map((b, i) => {
                      const cx = tPadL + (i + 0.5) * colW;
                      const x0 = tPadL + i * colW;
                      const isHov = trendHoverIdx === i;
                      if (b.data_status === 'no_data') {
                        return (
                          <g
                            key={b.bucket_time}
                            onMouseEnter={() => setTrendHoverIdx(i)}
                            style={{ cursor: 'not-allowed' }}
                          >
                            <rect
                              x={x0}
                              y={tPadT}
                              width={Math.max(1, colW)}
                              height={tPlotH}
                              fill="url(#vtsNoDataHatch)"
                              opacity={isHov ? 1 : 0.8}
                            />
                          </g>
                        );
                      }
                      const rawV = valOf(b) ?? 0;
                      const h = b.data_status === 'ok' ? Math.max(2, (rawV / maxVal) * tPlotH) : 2;
                      const y = tPadT + tPlotH - h;
                      return (
                        <g
                          key={b.bucket_time}
                          onMouseEnter={() => setTrendHoverIdx(i)}
                          onClick={() => {
                            vtsStore.setAisPlaybackPlaying(false);
                            vtsStore.setAisAtTime(b.bucket_time, {
                              refreshSnapshot: true,
                              refreshDetail: true,
                              keepWindow: true,
                            });
                          }}
                          style={{ cursor: 'pointer' }}
                        >
                          <rect x={x0} y={tPadT} width={Math.max(1, colW)} height={tPlotH} fill="transparent" />
                          <rect
                            x={cx - barW / 2}
                            y={y}
                            width={barW}
                            height={h}
                            rx={1.5}
                            fill={b.data_status === 'zero' ? '#94a3b8' : barColor}
                            opacity={isHov ? 1 : b.data_status === 'zero' ? 0.5 : 0.82}
                          />
                        </g>
                      );
                    })}

                    <text x={tPadL} y={tSvgH - 5} textAnchor="start" className="vts-svg-axis">
                      {buckets[0].bucket_time.slice(5, td.bucket === 'day' ? 10 : 16)} UTC
                    </text>
                    <text x={tPadL + tPlotW / 2} y={tSvgH - 5} textAnchor="middle" className="vts-svg-axis">
                      {buckets[Math.floor(buckets.length / 2)].bucket_time.slice(5, td.bucket === 'day' ? 10 : 16)} UTC
                    </text>
                    <text x={svgW - tPadR} y={tSvgH - 5} textAnchor="end" className="vts-svg-axis">
                      {buckets[buckets.length - 1].bucket_time.slice(5, td.bucket === 'day' ? 10 : 16)} UTC
                    </text>
                  </svg>

                  {hovBucket && (
                    <div className="vts-profile-hover-readout vts-mono">
                      <span>{hovBucket.bucket_time.slice(0, td.bucket === 'day' ? 10 : 16)} UTC</span>
                      {hovBucket.data_status === 'no_data' ? (
                        <span className="warn-text">无数据（超出 AIS 数据集覆盖范围，非零值）</span>
                      ) : hovBucket.data_status === 'zero' ? (
                        <span>真实零值：0 艘（在数据集覆盖期内）</span>
                      ) : (
                        <>
                          <span className="ok-text">{hovBucket.vessel_count} 艘</span>
                          <span>船时 {hovBucket.activity_hours?.toFixed(1) ?? '-'} h</span>
                          <span>航程 {hovBucket.distance_nm?.toFixed(1) ?? '-'} nm</span>
                          <span>均速 {fmtFixed(hovBucket.mean_speed_kn, 1, ' kn')}</span>
                        </>
                      )}
                    </div>
                  )}
                </div>
                </>
              );
            })()
          )}
        </div>
      )}

      {/* ===== Tab 2: S-100 沿程水深与 UKC 剖面图 ===== */}
      {activeTab === 'profile' && (
        <div className="vts-profile-wrap">
          {state.routeProfileLoading && !profile ? (
            <div className="vts-tray-loading">正在采样沿程 S-102 5m 精细水深剖面…</div>
          ) : state.routeProfileError ? (
            <div className="vts-tray-loading">
              <span>{state.routeProfileError}</span>{' '}
              <button type="button" className="vts-chip-btn primary" onClick={() => void vtsStore.loadRouteProfile()}>
                重试
              </button>
            </div>
          ) : !profile || !linePath ? (
            <div className="vts-tray-loading">暂无沿程水深剖面数据</div>
          ) : (
            <div className="vts-profile-chart-area" style={{ height: `${svgH}px` }}>
              <svg
                ref={svgRef}
                className="vts-profile-svg"
                viewBox={`0 0 ${svgW} ${svgH}`}
                onMouseMove={handleProfileMove}
                onMouseLeave={handleProfileLeave}
              >
                <defs>
                  <linearGradient id="vtsWaterGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="var(--vts-accent)" stopOpacity="0.16" />
                    <stop offset="100%" stopColor="var(--vts-accent)" stopOpacity="0.42" />
                  </linearGradient>
                </defs>
                {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                  const dVal = Math.round(f * maxDepthScale);
                  const y = padT + f * plotH;
                  return (
                    <g key={f}>
                      <line x1={padL} x2={svgW - padR} y1={y} y2={y} stroke="var(--vts-border)" strokeWidth="1" />
                      <text x={padL - 5} y={y + 3} textAnchor="end" className="vts-svg-axis">
                        {dVal}m
                      </text>
                    </g>
                  );
                })}
                <path d={areaPath} fill="url(#vtsWaterGrad)" />
                <path d={linePath} fill="none" stroke="var(--vts-accent)" strokeWidth="2.2" />
                <line
                  x1={padL}
                  x2={svgW - padR}
                  y1={yOfDepth(profile.required_chart_depth_m)}
                  y2={yOfDepth(profile.required_chart_depth_m)}
                  stroke="#dc2626"
                  strokeWidth="1.5"
                  strokeDasharray="5 3"
                />
                <text
                  x={svgW - padR - 4}
                  y={Math.max(padT + 10, yOfDepth(profile.required_chart_depth_m) - 4)}
                  textAnchor="end"
                  className="vts-svg-req"
                >
                  安全需深 {profile.required_chart_depth_m.toFixed(1)}m
                </text>
                <text x={padL} y={svgH - 4} textAnchor="start" className="vts-svg-axis">
                  0 nm
                </text>
                <text x={padL + plotW / 2} y={svgH - 4} textAnchor="middle" className="vts-svg-axis">
                  {(profile.total_distance_nm / 2).toFixed(1)} nm
                </text>
                <text x={svgW - padR} y={svgH - 4} textAnchor="end" className="vts-svg-axis">
                  {profile.total_distance_nm.toFixed(2)} nm
                </text>
                {hoveredPt && hoveredPt.depth_m != null && (
                  <g>
                    <line
                      x1={xOfDist(hoveredPt.distance_nm)}
                      x2={xOfDist(hoveredPt.distance_nm)}
                      y1={padT}
                      y2={padT + plotH}
                      stroke="#f59e0b"
                      strokeWidth="1.2"
                      strokeDasharray="2 2"
                    />
                    <circle
                      cx={xOfDist(hoveredPt.distance_nm)}
                      cy={yOfDepth(hoveredPt.depth_m)}
                      r="4.2"
                      fill={hoveredPt.safe === false ? '#dc2626' : '#f59e0b'}
                      stroke="#ffffff"
                      strokeWidth="1.5"
                    />
                  </g>
                )}
              </svg>

              {hoveredPt && (
                <div className="vts-profile-hover-readout vts-mono">
                  <span>航程 {hoveredPt.distance_nm.toFixed(2)} nm</span>
                  <span>水深 {hoveredPt.depth_m != null ? `${hoveredPt.depth_m} m` : '无'}</span>
                  <span className={hoveredPt.safe === false ? 'warn-text' : 'ok-text'}>
                    UKC {hoveredPt.ukc_m != null ? `${hoveredPt.ukc_m} m` : '-'}
                  </span>
                  <span>
                    {hoveredPt.source === 's102' ? 'S-102 5m' : hoveredPt.source === 's101_fallback' ? 'S-101 参考' : '未知'}
                  </span>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* ===== Tab 3: 全局 UTC 时间轴 或 S-100 动态会遇推演 ===== */}
      {activeTab === 'timeline' && (
        <div className="vts-timeline-wrap">
          {hasEncounterTimeline && encounterMeta ? (
            <div className="vts-timeline-controls">
              <button
                type="button"
                className="vts-play-btn"
                onClick={toggleEncounterPlay}
                aria-label={state.timelinePlaying ? '暂停播放' : '开始播放'}
              >
                <Icon name={state.timelinePlaying ? 'pause' : 'play'} />
              </button>
              <div className="vts-scrubber-box">
                <div className="vts-scrubber-track">
                  <div className="vts-scrubber-fill" style={{ width: `${(state.timelineProgress * 100).toFixed(2)}%` }} />
                  {encounterMeta.tcpaFrac != null && (
                    <button
                      type="button"
                      className="vts-scrubber-marker danger"
                      style={{ left: `${(encounterMeta.tcpaFrac * 100).toFixed(2)}%` }}
                      title={`最小会遇时刻 TCPA (T+${encounterMeta.tcpaMin.toFixed(1)}m · DCPA ${encounterMeta.minDcpaNm?.toFixed(2)}nm)`}
                      onClick={() => {
                        vtsStore.setTimelinePlaying(false);
                        vtsStore.setTimelineProgress(encounterMeta.tcpaFrac ?? 0);
                      }}
                    />
                  )}
                  <input
                    type="range"
                    min={0}
                    max={1000}
                    value={Math.round(state.timelineProgress * 1000)}
                    aria-label="会遇推演进度滑块"
                    onChange={(e) => {
                      vtsStore.setTimelinePlaying(false);
                      vtsStore.setTimelineProgress(Number(e.target.value) / 1000);
                    }}
                  />
                </div>
                <div className="vts-scrubber-labels vts-mono">
                  <span>T+0 min (起点)</span>
                  {encounterMeta.tcpaFrac != null && (
                    <button
                      type="button"
                      className="vts-mini-link"
                      onClick={() => {
                        vtsStore.setTimelinePlaying(false);
                        vtsStore.setTimelineProgress(encounterMeta.tcpaFrac ?? 0);
                      }}
                    >
                      跳至最近会遇 T+{encounterMeta.tcpaMin.toFixed(1)}m (DCPA {encounterMeta.minDcpaNm?.toFixed(2)} nm)
                    </button>
                  )}
                  <span>
                    T+{encounterMeta.totalMin.toFixed(0)} min ({encounterMeta.totalNm.toFixed(1)} nm)
                  </span>
                </div>
              </div>
              <div className="vts-speed-group" aria-label="播放倍速">
                {SPEED_OPTIONS.map((spd) => (
                  <button
                    key={spd}
                    type="button"
                    className={state.timelineSpeed === spd ? 'vts-speed-btn active' : 'vts-speed-btn'}
                    onClick={() => vtsStore.setTimelineSpeed(spd)}
                  >
                    {spd}×
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="vts-timeline-controls">
              <button
                type="button"
                className="vts-icon-btn sm"
                title="后退 30 分钟"
                onClick={() => {
                  vtsStore.setAisPlaybackPlaying(false);
                  vtsStore.stepAisTimeMinutes(-30, { unclamped: hasTyphoonChart });
                }}
              >
                <Icon name="stepBack" />
              </button>
              <button
                type="button"
                className="vts-play-btn"
                onClick={toggleUtcPlay}
                aria-label={state.aisPlaybackPlaying ? '暂停 UTC 时间轴' : '播放 UTC 时间轴'}
              >
                <Icon name={state.aisPlaybackPlaying ? 'pause' : 'play'} />
              </button>
              <button
                type="button"
                className="vts-icon-btn sm"
                title="前进 30 分钟"
                onClick={() => {
                  vtsStore.setAisPlaybackPlaying(false);
                  vtsStore.stepAisTimeMinutes(30, { unclamped: hasTyphoonChart });
                }}
              >
                <Icon name="stepForward" />
              </button>

              <div className="vts-scrubber-box">
                <div className="vts-scrubber-track">
                  <div className="vts-scrubber-fill" style={{ width: `${(utcProgress * 100).toFixed(2)}%` }} />
                  <input
                    type="range"
                    min={0}
                    max={1000}
                    value={Math.round(utcProgress * 1000)}
                    aria-label="全局 UTC 历史时间滑块"
                    onChange={(e) => {
                      vtsStore.setAisPlaybackPlaying(false);
                      const frac = Number(e.target.value) / 1000;
                      const ms = winStartMs + frac * winSpanMs;
                      vtsStore.setAisAtTime(formatUtcString(Math.round(ms / 1000) * 1000), {
                        refreshSnapshot: true,
                        refreshDetail: true,
                        keepWindow: true,
                        unclamped: true,
                      });
                    }}
                  />
                </div>

                <div className="vts-scrubber-labels vts-mono">
                  <span>{formatUtcShort(winStartMs)}</span>
                  <span>
                    真实时间推进 · 当前视野 {state.aisSnapshot?.total_in_view ?? '-'} 艘
                  </span>
                  <span>{formatUtcShort(winEndMs)}</span>
                </div>
              </div>

              <div className="vts-speed-group" aria-label="回放倍速">
                {SPEED_OPTIONS.map((spd) => (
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
            </div>
          )}
        </div>
      )}
    </section>
  );
}
