import type { Map as MapLibreMap, StyleSpecification } from 'maplibre-gl';
import type {
  AisCluster,
  AisTrack,
  AisTrackPoint,
  DataCoverageItem,
  Era5FieldResponse,
  LayerToggleKey,
  OwnShipState,
  SelectPlanResponse,
  SpatialGridMetric,
  TargetShip,
  TargetShipType,
  TyphoonTrackPoint,
  WindUnit,
} from '../types/vts';

export const LAYER_GROUPS: Record<LayerToggleKey, { label: string; ids: string[] }> = {
  osm: { label: 'OSM 底图', ids: ['osm-basemap-layer'] },
  depth: { label: '水深面', ids: ['s101-depth-fill', 's101-depth-line'] },
  soundings: { label: '水深数字', ids: ['s101-soundings'] },
  corridor: { label: '航道 / TSS', ids: ['s101-corridor-fill', 's101-corridor-line'] },
  arrows: { label: '航道流向', ids: ['s101-lane-arrows'] },
  anchorage: { label: '锚地', ids: ['s101-anchorage-fill', 's101-anchorage-line'] },
  restricted: {
    label: '分隔带 / 禁航',
    ids: [
      's101-restricted-anchor',
      's101-restricted-entry-fill',
      's101-restricted-entry-line',
      's101-caution-fill',
    ],
  },
  hazards: { label: '沉船 / 碍航', ids: ['s101-hazards'] },
  aids: { label: '助航标志', ids: ['s101-aids'] },
  s102frame: { label: 'S-102 格网框', ids: ['s102-frame-line'] },
};

export const STRATEGY_COLORS: Record<string, string> = {
  shortest_safe: '#d97706',
  channel_conservative: '#0f9d58',
  wide_clearance_slow: '#2563eb',
};

export const STRATEGY_SHORT: Record<string, string> = {
  shortest_safe: '方案 A · 最短顺向',
  channel_conservative: '方案 B · 主航道深水',
  wide_clearance_slow: '方案 C · 宽裕度降速',
};

export const SHIP_CLASS_COLORS: Record<string, string> = {
  Container: '#0284c7',
  Tanker: '#dc2626',
  Bulk: '#d97706',
  Gas_Carrier: '#9333ea',
  General_Cargo: '#0f766e',
  Unknown: '#475569',
};

export const SHIP_CLASS_LABELS: Record<string, string> = {
  Container: '集装箱船',
  Tanker: '油轮 / 液货',
  Bulk: '散货船',
  Gas_Carrier: '液化气船',
  General_Cargo: '杂货船',
  Unknown: '其他 / 未知',
};

export function shipClassColor(cls: string | null | undefined): string {
  const key = cls?.trim() || 'Unknown';
  return SHIP_CLASS_COLORS[key] || SHIP_CLASS_COLORS.Unknown;
}

export function shipClassLabel(cls: string | null | undefined): string {
  const key = cls?.trim() || 'Unknown';
  return SHIP_CLASS_LABELS[key] || key;
}

export const PINNED_VESSEL_COLORS: readonly string[] = [
  '#0284c7',
  '#7c3aed',
  '#ea580c',
  '#059669',
  '#db2777',
  '#b45309',
];

export const MAX_PINNED_VESSELS = 6;

export const SPEED_COLOR_BANDS: ReadonlyArray<{ maxKn: number; color: string; label: string }> = [
  { maxKn: 0.5, color: '#64748b', label: '<0.5 kn (停泊)' },
  { maxKn: 6, color: '#0284c7', label: '0.5–6 kn' },
  { maxKn: 12, color: '#059669', label: '6–12 kn' },
  { maxKn: 16, color: '#d97706', label: '12–16 kn' },
  { maxKn: Infinity, color: '#dc2626', label: '>16 kn' },
];

export function speedToColor(speed: number | null | undefined): string {
  if (speed == null || !Number.isFinite(speed)) return '#64748b';
  for (const band of SPEED_COLOR_BANDS) {
    if (speed <= band.maxKn) return band.color;
  }
  return '#dc2626';
}

export const AIS_COVERAGE_FALLBACK_BOUNDS: [number, number, number, number] = [114.16, 12.18, 133.68, 28.10];

export function parseUtcMs(raw: string | null | undefined): number | null {
  if (!raw) return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const normalized = trimmed.includes('T')
    ? (trimmed.endsWith('Z') || /[+-]\d{2}:?\d{2}$/.test(trimmed) ? trimmed : `${trimmed}Z`)
    : `${trimmed.replace(' ', 'T')}Z`;
  const ms = Date.parse(normalized);
  return Number.isFinite(ms) ? ms : null;
}

export function formatUtcString(ms: number): string {
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return '';
  const p = (n: number) => String(n).padStart(2, '0');
  return `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())} ${p(d.getUTCHours())}:${p(d.getUTCMinutes())}:${p(d.getUTCSeconds())}`;
}

export function formatUtcShort(rawOrMs: string | number | null | undefined): string {
  const ms = typeof rawOrMs === 'number' ? rawOrMs : parseUtcMs(rawOrMs);
  if (ms == null) return '-';
  const d = new Date(ms);
  const p = (n: number) => String(n).padStart(2, '0');
  return `${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())} ${p(d.getUTCHours())}:${p(d.getUTCMinutes())} UTC`;
}

export function shiftUtcHours(raw: string, deltaHours: number): string {
  const ms = parseUtcMs(raw);
  if (ms == null) return raw;
  return formatUtcString(ms + deltaHours * 3600 * 1000);
}

export function formatAgeLabel(ageSec: number | null | undefined): string {
  if (ageSec == null || !Number.isFinite(ageSec)) return '-';
  const s = Math.max(0, Math.round(ageSec));
  if (s < 60) return `${s}秒前`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m < 60) return rem > 0 ? `${m}分${rem}秒前` : `${m}分钟前`;
  const h = Math.floor(m / 60);
  return `${h}小时${m % 60}分前`;
}

export function fmtFixed(
  value: number | null | undefined,
  digits = 1,
  unit = '',
  fallback = '-',
): string {
  if (value == null || !Number.isFinite(Number(value))) return fallback;
  return `${Number(value).toFixed(digits)}${unit}`;
}

export type TrackInterpolationResult =
  | { status: 'active'; lon: number; lat: number; speed: number | null; course: number | null; reportTime: string }
  | { status: 'gap'; gapStart: string; gapEnd: string; durationMin: number }
  | { status: 'out_of_range' };

/** 基于真实 UTC 时间戳插值单船位置：绝不跨缺失区间强行连线或外推未来/过去时刻 */
export function interpolateTrackAtUtc(
  track: AisTrack | null | undefined,
  targetMs: number,
  gapMinutes = 30,
): TrackInterpolationResult {
  const pts = track?.points;
  if (!pts || pts.length === 0) return { status: 'out_of_range' };
  const times: number[] = [];
  for (let i = 0; i < pts.length; i++) {
    const ms = parseUtcMs(pts[i].updatetime);
    times.push(ms ?? NaN);
  }
  const firstMs = times[0];
  const lastMs = times[times.length - 1];
  if (!Number.isFinite(firstMs) || !Number.isFinite(lastMs)) return { status: 'out_of_range' };
  if (targetMs < firstMs || targetMs > lastMs) return { status: 'out_of_range' };

  if (pts.length === 1 || targetMs === firstMs) {
    const p = pts[0];
    return { status: 'active', lon: p.lon, lat: p.lat, speed: p.speed ?? null, course: p.course ?? null, reportTime: p.updatetime };
  }
  if (targetMs === lastMs) {
    const p = pts[pts.length - 1];
    return { status: 'active', lon: p.lon, lat: p.lat, speed: p.speed ?? null, course: p.course ?? null, reportTime: p.updatetime };
  }

  // 二分查找区间 [lo, lo + 1]
  let lo = 0;
  let hi = pts.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= targetMs) lo = mid;
    else hi = mid;
  }
  const a: AisTrackPoint = pts[lo];
  const b: AisTrackPoint = pts[lo + 1];
  const tA = times[lo];
  const tB = times[lo + 1];
  const dtMs = tB - tA;
  const effGapMs = (track?.gap_minutes ?? gapMinutes) * 60_000;

  if (
    (a.segment_id != null && b.segment_id != null && a.segment_id !== b.segment_id) ||
    dtMs > effGapMs
  ) {
    return {
      status: 'gap',
      gapStart: a.updatetime,
      gapEnd: b.updatetime,
      durationMin: Math.round(dtMs / 60_000),
    };
  }

  const frac = dtMs > 0 ? Math.max(0, Math.min(1, (targetMs - tA) / dtMs)) : 0;
  const lon = a.lon + (b.lon - a.lon) * frac;
  const lat = a.lat + (b.lat - a.lat) * frac;
  const speed =
    a.speed != null && b.speed != null
      ? Number((a.speed + (b.speed - a.speed) * frac).toFixed(2))
      : (a.speed ?? b.speed ?? null);
  const course = a.course ?? computeBearingDeg([a.lat, a.lon], [b.lat, b.lon]);
  return {
    status: 'active',
    lon,
    lat,
    speed,
    course,
    reportTime: a.updatetime,
  };
}

export function findNearestTyphoonPointAtUtc(
  track: TyphoonTrackPoint[],
  targetMs: number,
): { point: TyphoonTrackPoint; index: number } | null {
  if (!track.length) return null;
  let firstMs = Infinity;
  let lastMs = -Infinity;
  let bestIdx = -1;
  let bestDiff = Infinity;
  for (let i = 0; i < track.length; i++) {
    const ms = parseUtcMs(track[i].obs_time);
    if (ms == null) continue;
    if (ms < firstMs) firstMs = ms;
    if (ms > lastMs) lastMs = ms;
    const diff = Math.abs(ms - targetMs);
    // 严格在差异更小时更新（并列取更早观测帧，与后端一致）
    if (diff < bestDiff - 1) {
      bestDiff = diff;
      bestIdx = i;
    }
  }
  // 严格限定在台风真实观测起止 [firstMs, lastMs] 内（不向外推算 3 小时），且距最近观测帧 ≤ 6 小时
  const maxDeltaMs = 6 * 3600 * 1000;
  if (
    bestIdx < 0 ||
    !Number.isFinite(firstMs) ||
    targetMs < firstMs ||
    targetMs > lastMs ||
    bestDiff > maxDeltaMs
  ) {
    return null;
  }
  return { point: track[bestIdx], index: bestIdx };
}

export const RING_STATUS_META: Record<string, { label: string; color: string }> = {
  inside_r64: { label: 'R64 圈内', color: '#9333ea' },
  inside_r50: { label: 'R50 圈内', color: '#dc2626' },
  inside_r34: { label: 'R34 圈内', color: '#ea580c' },
  outside: { label: '风圈外', color: '#0f766e' },
  insufficient_radii: { label: '风圈缺测', color: '#64748b' },
  outside_lifecycle: { label: '台风期外', color: '#94a3b8' },
};

export const SHIP_TYPE_LABELS: Record<TargetShipType, string> = {
  fishing: '渔船',
  cargo: '干货船',
  tanker: '油化船',
  container: '集装箱船',
  passenger: '客渡船',
};

export const DEFAULT_OWN_SHIP: OwnShipState = {
  name: '沪航01',
  mmsi: '413000001',
  position: [31.41, 121.53],
  destination: [31.35, 121.70],
  draftM: '7.5',
  tideM: '0.5',
  speedKn: '10.0',
  safetyMarginM: '0.8',
};

export const DEFAULT_TARGET: TargetShip = {
  id: 'VIS_042',
  name: '浙渔042',
  ship_type: 'fishing',
  lat: 31.39,
  lon: 121.625,
  cog: 210,
  sog: 6.5,
  avoid_side: 'astern',
};

export const WUSONG_BOUNDS: [number, number, number, number] = [121.48, 31.30, 121.76, 31.45];

export function emptyFC(): GeoJSON.FeatureCollection {
  return { type: 'FeatureCollection', features: [] };
}

/** 安全解析用户输入数值：严格保留 0 与负数，仅在空串或非有限数字时回退默认值 */
export function parseFiniteNumber(raw: string | number | null | undefined, fallback: number): number {
  if (typeof raw === 'number') return Number.isFinite(raw) ? raw : fallback;
  const trimmed = (raw ?? '').trim();
  if (!trimmed) return fallback;
  const num = Number.parseFloat(trimmed);
  return Number.isFinite(num) ? num : fallback;
}

/** 严格区分机器 Safety Shield 校验与人工复核批准状态 */
export function getDecisionBadge(d: SelectPlanResponse): {
  tone: 'ok' | 'warn' | 'danger';
  short: string;
  title: string;
  canApprove: boolean;
  canReject: boolean;
} {
  if (!d.shield_passed) {
    return {
      tone: 'danger',
      short: '已拦截',
      title: '安全护栏已拦截',
      canApprove: false,
      canReject: false,
    };
  }
  const st = d.approval_status || d.status;
  if (st === 'REJECTED') {
    return {
      tone: 'danger',
      short: '已驳回',
      title: '人工复核已驳回',
      canApprove: false,
      canReject: false,
    };
  }
  if (st === 'APPROVED') {
    return {
      tone: 'ok',
      short: '已批准',
      title: '人工复核已批准',
      canApprove: false,
      canReject: false,
    };
  }
  if (d.requires_human_approval || st === 'PENDING_HUMAN_APPROVAL') {
    return {
      tone: 'warn',
      short: '待复核',
      title: '安全护栏通过 · 待人工复核',
      canApprove: true,
      canReject: true,
    };
  }
  return {
    tone: 'ok',
    short: '自动通过',
    title: '安全护栏通过（可直接下发）',
    canApprove: false,
    canReject: true,
  };
}

export function offsetLatLon(lat: number, lon: number, bearingDeg: number, distM: number): [number, number] {
  const rad = (bearingDeg * Math.PI) / 180;
  const dLat = (distM * Math.cos(rad)) / 111320;
  const dLon = (distM * Math.sin(rad)) / (111320 * Math.max(0.15, Math.cos((lat * Math.PI) / 180)));
  return [lon + dLon, lat + dLat];
}

export function computeBearingDeg(from: [number, number], to: [number, number]): number {
  const lat1 = (from[0] * Math.PI) / 180;
  const lat2 = (to[0] * Math.PI) / 180;
  const dLon = ((to[1] - from[1]) * Math.PI) / 180;
  const y = Math.sin(dLon) * Math.cos(lat2);
  const x = Math.cos(lat1) * Math.sin(lat2) - Math.sin(lat1) * Math.cos(lat2) * Math.cos(dLon);
  const deg = (Math.atan2(y, x) * 180) / Math.PI;
  return (deg + 360) % 360;
}

export function haversineNm(from: [number, number], to: [number, number]): number {
  const R = 6371000;
  const lat1 = (from[0] * Math.PI) / 180;
  const lat2 = (to[0] * Math.PI) / 180;
  const dLat = lat2 - lat1;
  const dLon = ((to[1] - from[1]) * Math.PI) / 180;
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(lat1) * Math.cos(lat2) * Math.sin(dLon / 2) ** 2;
  const distM = 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
  return distM / 1852;
}

/** 沿航路点插值在 elapsedMin 分钟时本船的 [lat, lon] 与航向角 */
export function interpolateAlongWaypoints(
  waypoints: [number, number][],
  speedKn: number,
  elapsedMin: number,
): { lat: number; lon: number; heading: number; distanceNm: number; totalNm: number; totalMin: number } {
  if (waypoints.length === 0) {
    return { lat: 31.41, lon: 121.53, heading: 0, distanceNm: 0, totalNm: 0, totalMin: 0 };
  }
  if (waypoints.length === 1) {
    return { lat: waypoints[0][0], lon: waypoints[0][1], heading: 0, distanceNm: 0, totalNm: 0, totalMin: 0 };
  }
  const cumNm = [0];
  for (let i = 0; i < waypoints.length - 1; i++) {
    cumNm.push(cumNm[i] + haversineNm(waypoints[i], waypoints[i + 1]));
  }
  const totalNm = cumNm[cumNm.length - 1];
  const spd = Math.max(0.5, speedKn || 10);
  const totalMin = (totalNm / spd) * 60;
  const targetNm = Math.max(0, Math.min(totalNm, (elapsedMin / 60) * spd));

  let seg = 0;
  while (seg < waypoints.length - 2 && cumNm[seg + 1] < targetNm) {
    seg++;
  }
  const segLen = Math.max(1e-6, cumNm[seg + 1] - cumNm[seg]);
  const frac = Math.max(0, Math.min(1, (targetNm - cumNm[seg]) / segLen));
  const a = waypoints[seg];
  const b = waypoints[seg + 1];
  return {
    lat: a[0] + (b[0] - a[0]) * frac,
    lon: a[1] + (b[1] - a[1]) * frac,
    heading: computeBearingDeg(a, b),
    distanceNm: targetNm,
    totalNm,
    totalMin,
  };
}

export function formatDms(lat: number, lon: number): string {
  const fmt = (val: number, pos: string, neg: string) => {
    const hemi = val >= 0 ? pos : neg;
    const abs = Math.abs(val);
    const deg = Math.floor(abs);
    const min = ((abs - deg) * 60).toFixed(2).padStart(5, '0');
    return `${deg}°${min}′${hemi}`;
  };
  return `${fmt(lat, 'N', 'S')}  ${fmt(lon, 'E', 'W')}`;
}

export function polygonAreaNm2(vertices: [number, number][]): number {
  if (vertices.length < 3) return 0;
  const meanLat = vertices.reduce((acc, [lat]) => acc + lat, 0) / vertices.length;
  const cosLat = Math.max(0.15, Math.cos((meanLat * Math.PI) / 180));
  let area2 = 0;
  for (let i = 0; i < vertices.length; i++) {
    const [lat1, lon1] = vertices[i];
    const [lat2, lon2] = vertices[(i + 1) % vertices.length];
    const x1 = (lon1 * 111320 * cosLat) / 1852;
    const y1 = (lat1 * 111320) / 1852;
    const x2 = (lon2 * 111320 * cosLat) / 1852;
    const y2 = (lat2 * 111320) / 1852;
    area2 += x1 * y2 - x2 * y1;
  }
  return Math.abs(area2) * 0.5;
}

export function buildCirclePolygon(lat: number, lon: number, radiusNm: number, steps = 36): GeoJSON.Polygon {
  const radiusM = radiusNm * 1852;
  const coords: [number, number][] = [];
  for (let i = 0; i <= steps; i++) {
    coords.push(offsetLatLon(lat, lon, (i / steps) * 360, radiusM));
  }
  return { type: 'Polygon', coordinates: [coords] };
}

export function buildCustomPolygon(vertices: [number, number][]): GeoJSON.Polygon {
  const ring: [number, number][] = vertices.map(([lat, lon]) => [lon, lat]);
  if (ring.length > 0 && (ring[0][0] !== ring[ring.length - 1][0] || ring[0][1] !== ring[ring.length - 1][1])) {
    ring.push([ring[0][0], ring[0][1]]);
  }
  return { type: 'Polygon', coordinates: [ring] };
}

export function buildWindQuadrantPolygon(
  pt: TyphoonTrackPoint,
  level: 'r34' | 'r50' | 'r64',
): GeoJSON.Polygon | null {
  const quads: Array<[number, number, number | null | undefined]> = [
    [0, 90, pt[`${level}_ne`]],
    [90, 180, pt[`${level}_se`]],
    [180, 270, pt[`${level}_sw`]],
    [270, 360, pt[`${level}_nw`]],
  ];
  if (!quads.some(([, , r]) => typeof r === 'number' && r > 0)) return null;

  const coords: [number, number][] = [];
  for (const [startDeg, endDeg, rNm] of quads) {
    const distM = typeof rNm === 'number' && rNm > 0 ? rNm * 1852 : 0;
    if (distM <= 0) {
      coords.push([pt.lon, pt.lat]);
      continue;
    }
    const segs = 10;
    for (let s = 0; s <= segs; s++) {
      const brg = startDeg + ((endDeg - startDeg) * s) / segs;
      coords.push(offsetLatLon(pt.lat, pt.lon, brg, distM));
    }
  }
  if (coords.length < 3) return null;
  coords.push(coords[0]);
  return { type: 'Polygon', coordinates: [coords] };
}

export function boundsOfCoords(coords: [number, number][]): [number, number, number, number] | null {
  if (!coords.length) return null;
  let minLon = Infinity;
  let minLat = Infinity;
  let maxLon = -Infinity;
  let maxLat = -Infinity;
  for (const [lon, lat] of coords) {
    if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;
    minLon = Math.min(minLon, lon);
    minLat = Math.min(minLat, lat);
    maxLon = Math.max(maxLon, lon);
    maxLat = Math.max(maxLat, lat);
  }
  if (!Number.isFinite(minLon)) return null;
  if (Math.abs(maxLon - minLon) < 0.01) {
    minLon -= 0.02;
    maxLon += 0.02;
  }
  if (Math.abs(maxLat - minLat) < 0.01) {
    minLat -= 0.02;
    maxLat += 0.02;
  }
  return [minLon, minLat, maxLon, maxLat];
}

function addCanvasIcon(
  map: MapLibreMap,
  name: string,
  size: number,
  draw: (ctx: CanvasRenderingContext2D, size: number) => void,
) {
  if (map.hasImage(name)) return;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  draw(ctx, size);
  const imgData = ctx.getImageData(0, 0, size, size);
  map.addImage(name, { width: size, height: size, data: imgData.data }, { pixelRatio: 2 });
}

export function registerMaritimeIcons(map: MapLibreMap) {
  // 1. 受控本船图标（ECDIS 双环 + 船首向上的绿色船体剪影，0° 朝北）
  addCanvasIcon(map, 'own-ship-icon', 56, (ctx, s) => {
    const cx = s / 2;
    const cy = s / 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 22, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(15, 157, 88, 0.16)';
    ctx.fill();
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = 'rgba(15, 157, 88, 0.72)';
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(cx, 6);
    ctx.lineTo(cx + 11, 22);
    ctx.lineTo(cx + 10, 44);
    ctx.lineTo(cx - 10, 44);
    ctx.lineTo(cx - 11, 22);
    ctx.closePath();
    ctx.fillStyle = '#0f9d58';
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy + 3, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
  });

  // 2. 周边他船 AIS 目标图标（标准锐角等腰三角形，0° 朝北）
  addCanvasIcon(map, 'target-ship-icon', 48, (ctx, s) => {
    const cx = s / 2;
    ctx.beginPath();
    ctx.moveTo(cx, 6);
    ctx.lineTo(cx + 13, 40);
    ctx.lineTo(cx, 34);
    ctx.lineTo(cx - 13, 40);
    ctx.closePath();
    ctx.fillStyle = '#e11d48';
    ctx.fill();
    ctx.lineWidth = 2.8;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  });

  // 3. 周边他船（选中态高亮外框）
  addCanvasIcon(map, 'target-ship-selected-icon', 54, (ctx, s) => {
    const cx = s / 2;
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 2.6;
    ctx.strokeRect(8, 8, s - 16, s - 16);

    ctx.beginPath();
    ctx.moveTo(cx, 8);
    ctx.lineTo(cx + 13, 42);
    ctx.lineTo(cx, 36);
    ctx.lineTo(cx - 13, 42);
    ctx.closePath();
    ctx.fillStyle = '#be123c';
    ctx.fill();
    ctx.lineWidth = 2.8;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  });

  // 4. 本船目的航路点十字靶标
  addCanvasIcon(map, 'goal-pin-icon', 48, (ctx, s) => {
    const c = s / 2;
    ctx.beginPath();
    ctx.arc(c, c, 15, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(185, 28, 28, 0.16)';
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = '#b91c1c';
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(c - 20, c);
    ctx.lineTo(c + 20, c);
    ctx.moveTo(c, c - 20);
    ctx.lineTo(c, c + 20);
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = '#b91c1c';
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(c, c, 5, 0, Math.PI * 2);
    ctx.fillStyle = '#b91c1c';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  });

  // 5. S-101 分道通航单向流向箭头（0° 朝北）
  addCanvasIcon(map, 'lane-arrow-icon', 44, (ctx, s) => {
    const c = s / 2;
    ctx.beginPath();
    ctx.moveTo(c, 5);
    ctx.lineTo(c + 13, 21);
    ctx.lineTo(c + 5, 21);
    ctx.lineTo(c + 5, 38);
    ctx.lineTo(c - 5, 38);
    ctx.lineTo(c - 5, 21);
    ctx.lineTo(c - 13, 21);
    ctx.closePath();
    ctx.fillStyle = 'rgba(11, 102, 122, 0.42)';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = 'rgba(11, 102, 122, 0.85)';
    ctx.stroke();
  });

  // 6. HiFleet 风格按船型分色的真实航向 AIS 船舶图标（0° 朝北，随 COG 旋转）
  for (const [cls, color] of Object.entries(SHIP_CLASS_COLORS)) {
    addCanvasIcon(map, `ais-ship-${cls}`, 44, (ctx, s) => {
      const c = s / 2;
      ctx.beginPath();
      ctx.moveTo(c, 4);
      ctx.lineTo(c + 10, 16);
      ctx.lineTo(c + 8.5, 38);
      ctx.lineTo(c - 8.5, 38);
      ctx.lineTo(c - 10, 16);
      ctx.closePath();
      ctx.fillStyle = color;
      ctx.fill();
      ctx.lineWidth = 2.6;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
    });
  }

  // 7. 选中/固定船舶高亮箭头图标
  addCanvasIcon(map, 'ais-ship-selected', 56, (ctx, s) => {
    const c = s / 2;
    ctx.beginPath();
    ctx.arc(c, c, 23, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(245, 158, 11, 0.22)';
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = '#f59e0b';
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(c, 7);
    ctx.lineTo(c + 11, 20);
    ctx.lineTo(c + 9, 44);
    ctx.lineTo(c - 9, 44);
    ctx.lineTo(c - 11, 20);
    ctx.closePath();
    ctx.fillStyle = '#0369a1';
    ctx.fill();
    ctx.lineWidth = 2.8;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  });

  // 8. 轨迹方向小箭头（GFW 风格沿轨迹朝向，0° 朝北）
  addCanvasIcon(map, 'track-arrow-icon', 32, (ctx, s) => {
    const c = s / 2;
    ctx.beginPath();
    ctx.moveTo(c, 4);
    ctx.lineTo(c + 9, 24);
    ctx.lineTo(c, 19);
    ctx.lineTo(c - 9, 24);
    ctx.closePath();
    ctx.fillStyle = '#0f172a';
    ctx.fill();
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  });

  // 9. 气象风向 / 涌浪方向精细流向箭头（0° 指向正北，Windy 风格）
  addCanvasIcon(map, 'weather-arrow-icon', 36, (ctx, s) => {
    const c = s / 2;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    // 柔和深色描边保障浅/深底色均清晰可读
    ctx.beginPath();
    ctx.moveTo(c, 30);
    ctx.lineTo(c, 7);
    ctx.moveTo(c - 7, 15);
    ctx.lineTo(c, 7);
    ctx.lineTo(c + 7, 15);
    ctx.lineWidth = 5;
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.55)';
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(c, 30);
    ctx.lineTo(c, 7);
    ctx.moveTo(c - 7, 15);
    ctx.lineTo(c, 7);
    ctx.lineTo(c + 7, 15);
    ctx.lineWidth = 2.4;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
  });
}

export function clusterSpriteId(count: number): string {
  const label = count >= 1000 ? `${(count / 1000).toFixed(1)}k` : String(count);
  const tier = count >= 200 ? 'xl' : count >= 50 ? 'lg' : count >= 10 ? 'md' : 'sm';
  return `ais-cluster-${tier}-${label}`;
}

/** 离线生成 WebGL 聚合气泡精灵图（无需外网字体 CDN，精确渲染每个聚合网格的船舶数量） */
export function registerClusterSprites(map: MapLibreMap, clusters: AisCluster[]) {
  for (const c of clusters) {
    if (c.count <= 1) continue;
    const id = clusterSpriteId(c.count);
    if (map.hasImage(id)) continue;
    const label = c.count >= 1000 ? `${(c.count / 1000).toFixed(1)}k` : String(c.count);
    const tier = c.count >= 200 ? 'xl' : c.count >= 50 ? 'lg' : c.count >= 10 ? 'md' : 'sm';
    const size = tier === 'xl' ? 84 : tier === 'lg' ? 72 : tier === 'md' ? 60 : 50;
    const bg =
      tier === 'xl'
        ? '#b91c1c'
        : tier === 'lg'
          ? '#d97706'
          : tier === 'md'
            ? '#0284c7'
            : '#0f766e';
    const halo =
      tier === 'xl'
        ? 'rgba(185, 28, 28, 0.24)'
        : tier === 'lg'
          ? 'rgba(217, 119, 6, 0.24)'
          : tier === 'md'
            ? 'rgba(2, 132, 199, 0.24)'
            : 'rgba(15, 118, 110, 0.24)';

    addCanvasIcon(map, id, size, (ctx, s) => {
      const r = s / 2;
      ctx.beginPath();
      ctx.arc(r, r, r - 2, 0, Math.PI * 2);
      ctx.fillStyle = halo;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(r, r, r - 8, 0, Math.PI * 2);
      ctx.fillStyle = bg;
      ctx.fill();
      ctx.lineWidth = 3;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();

      ctx.fillStyle = '#ffffff';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.font = `700 ${tier === 'xl' ? 22 : tier === 'lg' ? 20 : 18}px "JetBrains Mono", Consolas, sans-serif`;
      ctx.fillText(label, r, r + 1);
    });
  }
}

/** 离线生成数据有效覆盖范围图上标签精灵（M12） */
export function registerCoverageLabelSprites(map: MapLibreMap, items: DataCoverageItem[]) {
  for (const item of items) {
    const id = `cov-lbl-${item.id}`;
    if (map.hasImage(id)) continue;
    const text = item.label;
    const canvas = document.createElement('canvas');
    const tmpCtx = canvas.getContext('2d');
    if (!tmpCtx) continue;
    tmpCtx.font = '700 22px "Microsoft YaHei", "Segoe UI", sans-serif';
    const textW = Math.ceil(tmpCtx.measureText(text).width);
    const w = Math.min(520, textW + 44);
    const h = 42;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) continue;

    // 圆角胶囊底板
    const r = 10;
    ctx.beginPath();
    ctx.moveTo(r, 2);
    ctx.lineTo(w - r, 2);
    ctx.quadraticCurveTo(w - 2, 2, w - 2, r);
    ctx.lineTo(w - 2, h - r);
    ctx.quadraticCurveTo(w - 2, h - 2, w - r, h - 2);
    ctx.lineTo(r, h - 2);
    ctx.quadraticCurveTo(2, h - 2, 2, h - r);
    ctx.lineTo(2, r);
    ctx.quadraticCurveTo(2, 2, r, 2);
    ctx.closePath();
    ctx.fillStyle = 'rgba(255, 255, 255, 0.94)';
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = item.color;
    ctx.stroke();

    // 左侧色点
    ctx.beginPath();
    ctx.arc(18, h / 2, 6, 0, Math.PI * 2);
    ctx.fillStyle = item.color;
    ctx.fill();

    ctx.fillStyle = '#0f2634';
    ctx.font = '700 22px "Microsoft YaHei", "Segoe UI", sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, 31, h / 2 + 1);

    const imgData = ctx.getImageData(0, 0, w, h);
    map.addImage(id, { width: w, height: h, data: imgData.data }, { pixelRatio: 2 });
  }
}

// =========================================================================
// Round 2A: ERA5 气象色谱渲染、单位换算与台风强度等级配色 (B01-B12)
// =========================================================================

const BEAUFORT_KT = [1, 4, 7, 11, 17, 22, 28, 34, 41, 48, 56, 64] as const;

function windKtToBeaufort(kt: number): number {
  for (let i = 0; i < BEAUFORT_KT.length; i++) {
    if (kt < BEAUFORT_KT[i]) return i;
  }
  return 12;
}

export function formatWindByUnit(speedKt: number | null | undefined, unit: WindUnit): string {
  if (speedKt == null || !Number.isFinite(speedKt)) return '-';
  if (unit === 'ms') return `${(speedKt / 1.943844).toFixed(1)} m/s`;
  if (unit === 'bft') return `${windKtToBeaufort(speedKt)} 级`;
  return `${speedKt.toFixed(1)} kt`;
}

type ColorStop = [number, [number, number, number]];

const WIND_STOPS_KT: ColorStop[] = [
  [0, [56, 189, 248]],
  [10, [20, 184, 166]],
  [20, [34, 197, 94]],
  [30, [234, 179, 8]],
  [42, [249, 115, 22]],
  [56, [220, 38, 38]],
  [72, [147, 51, 234]],
];

const WAVE_STOPS_M: ColorStop[] = [
  [0, [186, 230, 253]],
  [1.0, [56, 189, 248]],
  [2.0, [13, 148, 136]],
  [3.5, [245, 158, 11]],
  [5.0, [234, 88, 12]],
  [7.0, [190, 18, 60]],
  [9.5, [126, 34, 206]],
];

function sampleRamp(val: number, stops: ColorStop[]): [number, number, number] {
  if (val <= stops[0][0]) return stops[0][1];
  for (let i = 0; i < stops.length - 1; i++) {
    const [v0, c0] = stops[i];
    const [v1, c1] = stops[i + 1];
    if (val <= v1) {
      const t = (val - v0) / Math.max(1e-6, v1 - v0);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * t),
        Math.round(c0[1] + (c1[1] - c0[1]) * t),
        Math.round(c0[2] + (c1[2] - c0[2]) * t),
      ];
    }
  }
  return stops[stops.length - 1][1];
}

/** 将 ERA5 二维数值网格渲染为平滑双线性插值 RGBA DataURL，供 MapLibre ImageSource WebGL 渲染 */
export function renderEra5GridToDataUrl(field: Era5FieldResponse): string | null {
  const { rows, cols, values } = field;
  if (rows < 2 || cols < 2 || values.length !== rows * cols) return null;

  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = cols;
  srcCanvas.height = rows;
  const srcCtx = srcCanvas.getContext('2d');
  if (!srcCtx) return null;

  const img = srcCtx.createImageData(cols, rows);
  const stops = field.field === 'wind' ? WIND_STOPS_KT : WAVE_STOPS_M;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    const offset = i * 4;
    if (v == null || !Number.isFinite(v)) {
      img.data[offset + 3] = 0;
      continue;
    }
    const [r, g, b] = sampleRamp(v, stops);
    img.data[offset] = r;
    img.data[offset + 1] = g;
    img.data[offset + 2] = b;
    img.data[offset + 3] = 225;
  }
  srcCtx.putImageData(img, 0, 0);

  // 离屏平滑放大，消除低分辨率网格锯齿感
  const outW = Math.min(360, cols * 4);
  const outH = Math.min(360, rows * 4);
  const outCanvas = document.createElement('canvas');
  outCanvas.width = outW;
  outCanvas.height = outH;
  const outCtx = outCanvas.getContext('2d');
  if (!outCtx) return srcCanvas.toDataURL('image/png');
  outCtx.imageSmoothingEnabled = true;
  outCtx.imageSmoothingQuality = 'high';
  outCtx.drawImage(srcCanvas, 0, 0, outW, outH);
  return outCanvas.toDataURL('image/png');
}

export function getWeatherLegendStops(
  mode: 'wind' | 'wave' | 'swell',
  unit: WindUnit,
): Array<{ color: string; label: string }> {
  if (mode === 'wind') {
    const kts = [0, 10, 20, 34, 50, 64];
    return kts.map((kt) => {
      const [r, g, b] = sampleRamp(kt, WIND_STOPS_KT);
      const lbl =
        unit === 'ms'
          ? `${(kt / 1.943844).toFixed(0)}m/s`
          : unit === 'bft'
            ? `${windKtToBeaufort(kt)}级`
            : `${kt}kt`;
      return { color: `rgb(${r},${g},${b})`, label: lbl };
    });
  }
  const ms = [0, 1, 2, 3.5, 5, 7];
  return ms.map((m) => {
    const [r, g, b] = sampleRamp(m, WAVE_STOPS_M);
    return { color: `rgb(${r},${g},${b})`, label: `${m}m` };
  });
}

const SPATIAL_HEAT_STOPS: ColorStop[] = [
  [0.0, [224, 242, 254]],
  [0.2, [56, 189, 248]],
  [0.45, [13, 148, 136]],
  [0.7, [245, 158, 11]],
  [0.88, [234, 88, 12]],
  [1.0, [185, 28, 28]],
];

const SPATIAL_SPEED_STOPS: ColorStop[] = [
  [0.0, [148, 163, 184]],
  [0.25, [56, 189, 248]],
  [0.5, [16, 185, 129]],
  [0.75, [245, 158, 11]],
  [1.0, [220, 38, 38]],
];

export const SPATIAL_METRIC_META: Record<
  SpatialGridMetric,
  { label: string; short: string; unit: string; field: 'vessel_count' | 'activity_hours' | 'distance_nm' | 'mean_speed_kn' }
> = {
  density: { label: '船舶密度（去重船数）', short: '密度', unit: '艘', field: 'vessel_count' },
  activity_hours: { label: '活动时长（船时）', short: '船时', unit: 'h', field: 'activity_hours' },
  distance_nm: { label: '航行距离（海里）', short: '航程', unit: 'nm', field: 'distance_nm' },
  mean_speed: { label: '时间加权平均航速', short: '均速', unit: 'kn', field: 'mean_speed_kn' },
};

export function spatialValueToColor(
  val: number | null | undefined,
  maxRef: number,
  metric: SpatialGridMetric,
): string {
  if (val == null || !Number.isFinite(val) || val <= 0) return 'rgba(203,213,225,0.28)';
  const ref = metric === 'mean_speed' ? Math.max(18, maxRef || 18) : Math.max(1e-6, maxRef || 1);
  // 密度/船时/航程使用平方根柔和拉伸，兼顾繁忙航道与低密度外海细节
  const linear = Math.max(0, Math.min(1, val / ref));
  const norm = metric === 'mean_speed' ? linear : Math.sqrt(linear);
  const [r, g, b] = sampleRamp(norm, metric === 'mean_speed' ? SPATIAL_SPEED_STOPS : SPATIAL_HEAT_STOPS);
  return `rgb(${r},${g},${b})`;
}

export function getSpatialLegendStops(
  metric: SpatialGridMetric,
  maxRef: number,
): Array<{ color: string; label: string }> {
  const meta = SPATIAL_METRIC_META[metric];
  const ref = metric === 'mean_speed' ? Math.max(18, maxRef || 18) : Math.max(1, maxRef || 1);
  const fracs = [0.05, 0.25, 0.5, 0.75, 1.0];
  return fracs.map((f) => {
    const v = metric === 'mean_speed' ? ref * f : ref * f * f;
    const lbl =
      metric === 'density'
        ? `${Math.max(1, Math.round(v))}${meta.unit}`
        : `${v >= 100 ? Math.round(v) : v.toFixed(1)}${meta.unit}`;
    return {
      color: spatialValueToColor(v, ref, metric),
      label: lbl,
    };
  });
}

// ===== Round 3B C16: 密度变化发散色带（蓝=减少 / 浅灰=不变 / 红橙=增加） =====
const DELTA_NEG_STOPS: ColorStop[] = [
  [0.0, [224, 242, 254]],
  [0.4, [56, 189, 248]],
  [0.75, [2, 132, 199]],
  [1.0, [30, 58, 138]],
];

const DELTA_POS_STOPS: ColorStop[] = [
  [0.0, [254, 243, 199]],
  [0.4, [251, 146, 60]],
  [0.75, [220, 38, 38]],
  [1.0, [153, 27, 27]],
];

export function deltaValueToColor(delta: number, maxAbsRef: number): string {
  if (!Number.isFinite(delta) || Math.abs(delta) <= 1e-6) return 'rgba(148, 163, 184, 0.14)';
  const ref = Math.max(1e-6, maxAbsRef || 1);
  const norm = Math.sqrt(Math.max(0, Math.min(1, Math.abs(delta) / ref)));
  const [r, g, b] = sampleRamp(norm, delta > 0 ? DELTA_POS_STOPS : DELTA_NEG_STOPS);
  return `rgb(${r},${g},${b})`;
}

export function getDeltaLegendStops(
  metric: SpatialGridMetric,
  maxAbsRef: number,
): Array<{ color: string; label: string }> {
  const unit = SPATIAL_METRIC_META[metric].unit;
  const ref = Math.max(1, maxAbsRef || 1);
  const fmt = (v: number) => {
    const sign = v > 0 ? '+' : '';
    const num = metric === 'density' ? `${Math.round(v)}` : `${Math.abs(v) >= 100 ? Math.round(v) : v.toFixed(1)}`;
    return `${sign}${num}${unit}`;
  };
  return [
    { color: deltaValueToColor(-ref, ref), label: fmt(-ref) },
    { color: deltaValueToColor(-ref * 0.25, ref), label: fmt(-ref * 0.25) },
    { color: 'rgb(226,232,240)', label: '0' },
    { color: deltaValueToColor(ref * 0.25, ref), label: fmt(ref * 0.25) },
    { color: deltaValueToColor(ref, ref), label: fmt(ref) },
  ];
}

export const TYPHOON_INTENSITY_LEGEND: ReadonlyArray<{
  code: string;
  label: string;
  minKt: number;
  color: string;
}> = [
  { code: 'TD', label: '热带低压', minKt: 0, color: '#06b6d4' },
  { code: 'TS', label: '热带风暴', minKt: 34, color: '#2563eb' },
  { code: 'STS', label: '强热带风暴', minKt: 48, color: '#d97706' },
  { code: 'TY', label: '台风', minKt: 64, color: '#ea580c' },
  { code: 'STY', label: '强台风', minKt: 85, color: '#dc2626' },
  { code: 'SuperTY', label: '超强台风', minKt: 105, color: '#9333ea' },
];

export function typhoonIntensityOf(windKt: number | null | undefined): {
  code: string;
  label: string;
  color: string;
} {
  const w = windKt != null && Number.isFinite(windKt) ? windKt : 0;
  let matched = TYPHOON_INTENSITY_LEGEND[0];
  for (const item of TYPHOON_INTENSITY_LEGEND) {
    if (w >= item.minKt) matched = item;
  }
  return matched;
}

/** 生成离线可用的 ECDIS 风格离散水深数字贴图（整数+下沉小数，如 15₄） */
export function registerSoundingSprites(map: MapLibreMap, labels: string[]) {
  const unique = Array.from(new Set(labels.filter(Boolean)));
  for (const raw of unique) {
    const id = `sndd-${raw}`;
    if (map.hasImage(id)) continue;
    const parts = raw.split('.');
    const whole = parts[0] || raw;
    const dec = parts[1] ?? '';
    const w = 64;
    const h = 34;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) continue;

    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    ctx.lineWidth = 4;
    ctx.strokeStyle = 'rgba(232, 245, 250, 0.88)';
    ctx.fillStyle = '#164e63';

    ctx.font = '700 18px "JetBrains Mono", Consolas, monospace';
    const wholeW = ctx.measureText(whole).width;
    ctx.font = '700 13px "JetBrains Mono", Consolas, monospace';
    const decW = dec ? ctx.measureText(dec).width : 0;
    const startX = Math.max(4, (w - (wholeW + decW + 1)) / 2);

    ctx.font = '700 18px "JetBrains Mono", Consolas, monospace';
    ctx.strokeText(whole, startX, h / 2 - 1);
    ctx.fillText(whole, startX, h / 2 - 1);

    if (dec) {
      ctx.font = '700 13px "JetBrains Mono", Consolas, monospace';
      ctx.strokeText(dec, startX + wholeW + 1, h / 2 + 4);
      ctx.fillText(dec, startX + wholeW + 1, h / 2 + 4);
    }

    const imgData = ctx.getImageData(0, 0, w, h);
    map.addImage(id, { width: w, height: h, data: imgData.data }, { pixelRatio: 2 });
  }
}

export function buildBasemapStyle(osmVisible: boolean): StyleSpecification {
  return {
    version: 8,
    sources: {
      'osm-basemap': {
        type: 'raster',
        tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],
        tileSize: 256,
        maxzoom: 19,
        attribution: '© OpenStreetMap contributors',
      },
    },
    layers: [
      {
        id: 'ocean-bg',
        type: 'background',
        paint: { 'background-color': '#d8ebf4' },
      },
      {
        id: 'osm-basemap-layer',
        type: 'raster',
        source: 'osm-basemap',
        layout: { visibility: osmVisible ? 'visible' : 'none' },
        paint: { 'raster-opacity': 0.82, 'raster-saturation': -0.32, 'raster-contrast': -0.05 },
      },
    ],
  };
}
