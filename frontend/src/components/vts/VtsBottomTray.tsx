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
import { vtsStore, type VtsState } from '../../lib/vtsStore';
import type { AisTrack, AisTrackPoint, TrackWindowPreset, TyphoonTrackPoint } from '../../types/vts';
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

export default function VtsBottomTray({ state }: Props) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [navCurveMode, setNavCurveMode] = useState<NavCurveMode>('both');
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
  const svgRef = useRef<SVGSVGElement>(null);
  const speedSvgRef = useRef<SVGSVGElement>(null);
  const tySvgRef = useRef<SVGSVGElement>(null);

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

  const canShow = state.bottomTrayOpen && (hasProfile || hasGlobalUtcTimeline || hasSpeedChart || hasTyphoonChart);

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

  if (!canShow) return null;

  const activeTab =
    state.bottomTrayTab === 'profile' && hasProfile
      ? 'profile'
      : state.bottomTrayTab === 'typhoon' && hasTyphoonChart
        ? 'typhoon'
        : state.bottomTrayTab === 'speed' && hasSpeedChart
          ? 'speed'
          : 'timeline';

  const drawerOpen = state.activePanel !== null;
  const profile = state.routeProfile;

  // ----- S-100 水深剖面 SVG 几何 -----
  const svgW = 680;
  const svgH = 114;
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
    vtsStore.setAisAtTime(found.pt.updatetime, { refreshSnapshot: true, keepWindow: true });
  }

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
          {activeTab === 'typhoon' && state.selectedTyphoon && (
            <>
              <span className="warn-text">峰值 {state.selectedTyphoon.peak_wind_kt ?? '-'} kt</span>
              <span>最低气压 {state.selectedTyphoon.min_pres_hpa ?? '-'} hPa</span>
              <span>{state.typhoonTrack.length} 观测点</span>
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

          <div className={navCurveMode === 'both' ? 'vts-profile-chart-area tall' : 'vts-profile-chart-area'}>
            <svg
              ref={speedSvgRef}
              className="vts-profile-svg"
              viewBox={`0 0 ${svgW} ${navSvgH}`}
              preserveAspectRatio="none"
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

              {/* 悬停垂线与轨迹同步亮点 */}
              {speedHoverPt && (
                <g>
                  <line
                    x1={speedHoverPt.x}
                    x2={speedHoverPt.x}
                    y1={speedTop}
                    y2={navSvgH - padB}
                    stroke="#f59e0b"
                    strokeWidth="1.2"
                    strokeDasharray="2 2"
                  />
                  {navCurveMode !== 'cog' && (
                    <circle
                      cx={speedHoverPt.x}
                      cy={speedHoverPt.ySpeed}
                      r="4"
                      fill="#f59e0b"
                      stroke="#ffffff"
                      strokeWidth="1.4"
                    />
                  )}
                  {navCurveMode !== 'speed' && speedHoverPt.yCog != null && (
                    <circle
                      cx={speedHoverPt.x}
                      cy={speedHoverPt.yCog}
                      r="3.8"
                      fill="#0284c7"
                      stroke="#ffffff"
                      strokeWidth="1.4"
                    />
                  )}
                </g>
              )}
            </svg>

            {speedHoverPt && (
              <div className="vts-profile-hover-readout vts-mono">
                <span>{speedHoverPt.mmsi}</span>
                <span>{speedHoverPt.pt.updatetime.slice(5, 19)} UTC</span>
                <span className="ok-text">{fmtFixed(speedHoverPt.pt.speed, 1, ' kn')}</span>
                <span>航向 {fmtFixed(speedHoverPt.pt.course, 1, '°')}</span>
              </div>
            )}
          </div>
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

          <div className="vts-profile-chart-area">
            <svg
              ref={tySvgRef}
              className="vts-profile-svg"
              viewBox={`0 0 ${svgW} ${tySvgH}`}
              preserveAspectRatio="none"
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
            <div className="vts-profile-chart-area">
              <svg
                ref={svgRef}
                className="vts-profile-svg"
                viewBox={`0 0 ${svgW} ${svgH}`}
                preserveAspectRatio="none"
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
