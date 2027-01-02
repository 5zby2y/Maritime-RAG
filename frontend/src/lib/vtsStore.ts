import { useSyncExternalStore } from 'react';
import type { Answer } from '../types';
import type {
  AisAreaPeriodResponse,
  AisCoverageMeta,
  AisFilters,
  AisPortPreset,
  AisSnapshotResponse,
  AisTrack,
  AisVesselDetail,
  AnalysisRectState,
  AreaCompareResponse,
  AreaFlowDwellResponse,
  AreaFlowDwellVessel,
  AreaReportResponse,
  AreaTrendResponse,
  AvoidancePlanResponse,
  AvoidanceScenariosResponse,
  BasemapStyle,
  BottomTrayTab,
  CleanTrackResponse,
  ClickMode,
  DataCoverageItem,
  DecisionStatusFilter,
  Era5FieldMode,
  Era5FieldResponse,
  Era5PointResponse,
  FlyToTarget,
  InspectPayload,
  LayerToggleKey,
  MapAction,
  MapCommand,
  MapContextChip,
  NoGoZone,
  OwnShipState,
  PeriodCompareResponse,
  PinnedVessel,
  PointInspectResult,
  RouteCandidate,
  RouteCandidatesResponse,
  RouteEngineMode,
  RouteProfileResponse,
  RouteSubTab,
  SavedAnalysisSnapshot,
  SavedAreaGeometrySpec,
  SavedStudyArea,
  SavedViewport,
  SeakeepingAssessmentResponse,
  SelectPlanResponse,
  SpatialCompareKind,
  SpatialGridCellDetailResponse,
  SpatialGridMetric,
  SpatialGridResponse,
  SpatialGridScope,
  TargetShip,
  TargetShipType,
  TrackWindowPreset,
  TyphoonCompareResponse,
  TyphoonDistanceLink,
  TyphoonFilterMode,
  TyphoonScreenMode,
  TyphoonScreenResponse,
  TyphoonSummary,
  TyphoonTrackPoint,
  VesselCompareResponse,
  VesselExposureResponse,
  VesselGroup,
  VesselReturnContext,
  VtsMode,
  VtsPanelKey,
  WindUnit,
} from '../types/vts';
import { api, apiDelete, apiGet } from './api';
import { exportFlowDwellCsv, type FlowDwellExportScope } from './spatialExport';
import {
  AIS_COVERAGE_FALLBACK_BOUNDS,
  boundsOfCoords,
  DEFAULT_OWN_SHIP,
  DEFAULT_TARGET,
  formatUtcString,
  getDecisionBadge,
  MAX_PINNED_VESSELS,
  parseFiniteNumber,
  parseUtcMs,
  PINNED_VESSEL_COLORS,
  shiftUtcHours,
  STRATEGY_SHORT,
  WUSONG_BOUNDS,
} from './mapLayers';

const AIS_STORAGE_KEY = 'vts_ais_workspace_v1';
const SAVED_AREAS_STORAGE_KEY = 'vts_saved_study_areas_v1';
const SAVED_ANALYSES_STORAGE_KEY = 'vts_saved_analyses_v1';
const AIS_LIST_PAGE_SIZE = 25;

function errMsg(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message : fallback;
}

type RawTrackPayload = AisTrack & { summary?: AisTrack['summary'][] | AisTrack['summary'] };

function normalizeTrackPayload(res: RawTrackPayload): AisTrack {
  const summary = Array.isArray(res.summary) ? res.summary[0] || null : (res.summary ?? null);
  return { ...res, mmsi: String(res.mmsi), summary, points: res.points || [] };
}

function loadSavedAnalyses(): SavedAnalysisSnapshot[] {
  try {
    const raw = localStorage.getItem(SAVED_ANALYSES_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((a): a is SavedAnalysisSnapshot => Boolean(a && typeof a.id === 'string' && typeof a.name === 'string'));
  } catch {
    return [];
  }
}

function saveSavedAnalyses(items: SavedAnalysisSnapshot[]) {
  try {
    localStorage.setItem(SAVED_ANALYSES_STORAGE_KEY, JSON.stringify(items));
  } catch {
    /* ignore quota */
  }
}

function loadSavedStudyAreas(): SavedStudyArea[] {
  try {
    const raw = localStorage.getItem(SAVED_AREAS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (a): a is SavedStudyArea =>
        Boolean(a && typeof a.id === 'string' && typeof a.name === 'string' && Array.isArray(a.bbox) && a.bbox.length === 4),
    );
  } catch {
    return [];
  }
}

function saveSavedStudyAreas(areas: SavedStudyArea[]) {
  try {
    localStorage.setItem(SAVED_AREAS_STORAGE_KEY, JSON.stringify(areas));
  } catch {
    /* ignore quota */
  }
}

interface PersistedAisSession {
  viewport?: SavedViewport;
  atTime?: string;
  maxAgeMin?: number;
  gapMinutes?: number;
  filters?: Partial<AisFilters>;
  pinnedMmsis?: string[];
  vesselGroups?: VesselGroup[];
}

const DEFAULT_VESSEL_GROUP: VesselGroup = { id: 'default', name: '默认关注', mmsis: [], builtin: true };

function normalizeVesselGroups(raw?: VesselGroup[]): VesselGroup[] {
  const list = Array.isArray(raw) ? raw.filter((g) => g && g.id && g.name) : [];
  const hasDefault = list.some((g) => g.id === 'default');
  const normalized = list.map((g) => ({
    id: String(g.id),
    name: String(g.name),
    mmsis: Array.from(new Set((g.mmsis || []).map((m) => String(m).trim()).filter(Boolean))),
    builtin: g.id === 'default',
  }));
  return hasDefault ? normalized : [{ ...DEFAULT_VESSEL_GROUP, mmsis: [] }, ...normalized];
}

export const DEFAULT_AIS_FILTERS: AisFilters = {
  shipTypes: [],
  statuses: [],
  minSpeed: '',
  maxSpeed: '',
  includeMissingSpeed: false,
  minDraught: '',
  maxDraught: '',
  includeMissingDraught: false,
  sortBy: 'speed_desc',
  mmsiQuery: '',
};

export interface VtsState {
  mode: VtsMode;
  clickMode: ClickMode;
  activePanel: VtsPanelKey;
  routeEngineMode: RouteEngineMode;
  routeSubTab: RouteSubTab;
  layersOn: Record<LayerToggleKey, boolean>;
  basemap: BasemapStyle;
  mapCommand: MapCommand | null;

  // ===== AIS 船位 / 轨迹 / 区域分析 / 我的船舶 (Round 1 A01-A07) =====
  aisMeta: AisCoverageMeta | null;
  aisMetaLoading: boolean;
  aisMetaError: string;
  aisLayerVisible: boolean;
  aisTrackSpeedColor: boolean;
  aisAtTime: string;
  aisMaxAgeMin: number;
  aisGapMinutes: number;
  aisWindowPreset: TrackWindowPreset;
  aisWindowStart: string;
  aisWindowEnd: string;
  aisFilters: AisFilters;
  aisSnapshot: AisSnapshotResponse | null;
  aisSnapshotLoading: boolean;
  aisSnapshotError: string;
  aisListPage: number;
  aisPlaybackPlaying: boolean;
  aisPlaybackSpeed: number;
  currentViewport: SavedViewport | null;
  savedVesselViewport: SavedViewport | null;

  selectedVesselMmsi: string | null;
  selectedVesselDetail: AisVesselDetail | null;
  selectedVesselTrack: AisTrack | null;
  selectedVesselLoading: boolean;
  selectedVesselTrackLoading: boolean;
  selectedVesselError: string;
  vesselReturnContext: VesselReturnContext | null;
  cleanedTrackOverlay: CleanTrackResponse | null;
  cleanedTrackLoading: boolean;
  cleanedTrackError: string;
  cleanedTrackVisible: boolean;

  // ===== Phase 4: 单船物理耐波稳性与阻力功评估 =====
  seakeepingData: SeakeepingAssessmentResponse | null;
  seakeepingLoading: boolean;
  seakeepingError: string;
  seakeepingVisible: boolean;

  // ===== Phase 5: 远海台风多策略避台规划 (CVaR-HRL + Rolling DP) =====
  avoidanceOrigin: [number, number];
  avoidanceDest: [number, number];
  avoidanceScenarios: AvoidanceScenariosResponse | null;
  avoidanceScenariosLoading: boolean;
  avoidanceScenariosError: string;
  avoidancePlan: AvoidancePlanResponse | null;
  avoidanceLoading: boolean;
  avoidanceError: string;
  avoidanceVisible: boolean;

  pinnedVessels: PinnedVessel[];
  vesselGroups: VesselGroup[];
  activeVesselGroupId: string;
  followMmsi: string | null;

  analysisRect: AnalysisRectState | null;
  areaSubTab: 'custom' | 'grid' | 'compare' | 'saved';
  analysisCircleRadiusNm: string;
  savedStudyAreas: SavedStudyArea[];
  draftRectCorner: [number, number] | null;
  draftAnalysisPoly: [number, number][];
  aisPorts: AisPortPreset[];

  // ===== Round 3A/3B 固定网格空间统计(C01-C06)、进出停留(C10-C11)、趋势(C12)、报告(C13)、时空对比(C14-C18)、存档(C19) =====
  spatialGridVisible: boolean;
  spatialGridMetric: SpatialGridMetric;
  spatialGridCellDeg: number;
  spatialGridScope: SpatialGridScope;
  spatialGridData: SpatialGridResponse | null;
  spatialGridLoading: boolean;
  spatialGridError: string;
  selectedGridCell: { gx: number; gy: number } | null;
  gridCellDetail: SpatialGridCellDetailResponse | null;
  gridCellLoading: boolean;
  gridCellError: string;
  areaTrendBucket: 'hour' | 'day';
  areaTrendData: AreaTrendResponse | null;
  areaTrendLoading: boolean;
  areaTrendError: string;

  areaFlowDwell: AreaFlowDwellResponse | null;
  areaFlowDwellLoading: boolean;
  areaFlowDwellError: string;
  areaDwellSpeedKn: number;
  areaMinDwellMinutes: number;
  areaFlowSortBy: 'dwell_desc' | 'inside_desc' | 'entries_desc';

  areaReport: AreaReportResponse | null;
  areaReportLoading: boolean;
  areaReportError: string;
  areaReportModalOpen: boolean;

  compareKind: SpatialCompareKind;
  compareMetric: SpatialGridMetric;
  compareCellDeg: number;
  deltaLayerVisible: boolean;
  typhoonCompareDiffView: 'during' | 'after';
  periodCompareData: PeriodCompareResponse | null;
  areaCompareData: AreaCompareResponse | null;
  typhoonCompareData: TyphoonCompareResponse | null;
  compareLoading: boolean;
  compareError: string;
  lastExecutedAnalysisKind: SavedAnalysisSnapshot['kind'] | null;
  lastAreaCompareSpec: NonNullable<SavedAnalysisSnapshot['compareAreas']> | null;

  savedAnalyses: SavedAnalysisSnapshot[];

  // ===== M12 各类数据有效覆盖范围 =====
  dataCoverage: DataCoverageItem[];
  showDataCoverage: boolean;

  // ===== Round 2A B1: ERA5 气象海况图层（风场/波浪/涌浪/点查） =====
  weatherField: Era5FieldMode;
  weatherArrowsVisible: boolean;
  weatherOpacity: number;
  windUnit: WindUnit;
  weatherFieldData: Era5FieldResponse | null;
  weatherFieldLoading: boolean;
  weatherFieldError: string;

  // ===== Round 2A/2B B2-B4: 独立台风专题、分模式风圈筛查与沿途气象暴露 =====
  typhoonVisible: boolean;
  typhoonBasin: string;
  typhoonYear: string;
  typhoonSearch: string;
  typhoons: TyphoonSummary[];
  selectedTyphoon: TyphoonSummary | null;
  typhoonTrack: TyphoonTrackPoint[];
  typhoonIncludeImpact: boolean;
  typhoonLoading: boolean;
  typhoonError: string;
  typhoonScreenMode: TyphoonScreenMode;
  typhoonFilterMode: TyphoonFilterMode;
  typhoonMaxDistanceNm: number;
  typhoonScreenPage: number;
  typhoonScreenData: TyphoonScreenResponse | null;
  typhoonScreenLoading: boolean;
  typhoonScreenError: string;
  typhoonDistanceLink: TyphoonDistanceLink | null;
  vesselExposure: VesselExposureResponse | null;
  vesselExposureLoading: boolean;
  vesselExposureError: string;
  vesselCompare: VesselCompareResponse | null;
  vesselCompareLoading: boolean;
  vesselCompareError: string;
  trackHoverTimeUtc: string | null;

  // ===== S-100 吴淞口航线规划与安全护栏 =====
  ownShip: OwnShipState;
  targetShips: TargetShip[];
  selectedTargetId: string;
  noGoZones: NoGoZone[];
  draftPolygon: [number, number][];
  circleRadiusNm: string;
  measurePoints: [number, number][];
  cursorLatLon: [number, number] | null;
  plans: RouteCandidate[];
  selectedPlanId: string;
  scenarioVersion: number;
  plansScenarioVersion: number | null;
  scenarioDirtyNote: string;
  routeProfile: RouteProfileResponse | null;
  routeProfileLoading: boolean;
  routeProfileError: string;
  profileHoverCoord: [number, number] | null;
  bottomTrayOpen: boolean;
  bottomTrayTab: BottomTrayTab;
  timelinePlaying: boolean;
  timelineProgress: number;
  timelineSpeed: number;
  showEndpoints: boolean;
  planning: boolean;
  planError: string;
  shieldDecision: SelectPlanResponse | null;
  decisionsHistory: SelectPlanResponse[];
  decisionsTotal: number;
  decisionsPage: number;
  decisionsPageSize: number;
  decisionsTotalPages: number;
  decisionsFilter: DecisionStatusFilter;
  validating: boolean;

  // ===== 探针 / AI 上下文 / 相机 / Toast =====
  inspect: InspectPayload;
  inspecting: boolean;
  copilotOpen: boolean;
  mapContext: MapContextChip | null;
  flyTo: FlyToTarget | null;
  toast: string;
}

const initialLayers: Record<LayerToggleKey, boolean> = {
  osm: true,
  depth: true,
  soundings: true,
  corridor: true,
  arrows: true,
  anchorage: true,
  restricted: true,
  hazards: true,
  aids: false,
  s102frame: false,
};

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError';
}

function loadPersistedSession(): PersistedAisSession {
  try {
    const raw = localStorage.getItem(AIS_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as PersistedAisSession;
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

function savePersistedSession(session: PersistedAisSession) {
  try {
    localStorage.setItem(AIS_STORAGE_KEY, JSON.stringify(session));
  } catch {
    /* ignore quota errors */
  }
}

export function getInitialMapView(): { center: [number, number]; zoom: number } {
  const saved = loadPersistedSession().viewport;
  if (
    saved &&
    Array.isArray(saved.center) &&
    Number.isFinite(saved.center[0]) &&
    Number.isFinite(saved.center[1]) &&
    Number.isFinite(saved.zoom)
  ) {
    return { center: saved.center, zoom: saved.zoom };
  }
  return { center: [120.2, 23.6], zoom: 5.8 };
}

function triggerDownload(filename: string, content: string, mime = 'application/json;charset=utf-8') {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = Object.assign(document.createElement('a'), { href: url, download: filename, rel: 'noopener' });
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export function downloadDecisionJson(decision: SelectPlanResponse) {
  triggerDownload(`${decision.decision_id}.json`, JSON.stringify(decision, null, 2));
}

export function downloadPlanGeoJson(plan: RouteCandidate, decision?: SelectPlanResponse | null) {
  const matchedDecision = decision && decision.selected_plan_id === plan.plan_id ? decision : null;
  const fc: GeoJSON.FeatureCollection = {
    type: 'FeatureCollection',
    features: [
      {
        type: 'Feature',
        properties: {
          plan_id: plan.plan_id,
          strategy: plan.strategy,
          decision_id: matchedDecision?.decision_id || null,
          shield_passed: matchedDecision?.shield_passed ?? null,
          approval_status: matchedDecision?.approval_status || matchedDecision?.status || null,
          requires_human_approval: matchedDecision?.requires_human_approval ?? null,
          distance_nm: plan.metrics.distance_nm,
          min_ukc_m: plan.metrics.min_ukc_m,
          corridor_coverage_pct: plan.metrics.corridor_coverage_pct ?? null,
          tss_wrong_way_count: plan.metrics.tss_wrong_way_count ?? 0,
          risk_level: plan.metrics.risk_level,
        },
        geometry: {
          type: 'LineString',
          coordinates: plan.waypoints.map(([lat, lon]) => [lon, lat]),
        },
      },
      ...plan.waypoints.map(([lat, lon], idx) => ({
        type: 'Feature' as const,
        properties: {
          kind: idx === 0 ? 'own_ship_start' : idx === plan.waypoints.length - 1 ? 'destination' : `WP${idx}`,
          lat,
          lon,
        },
        geometry: { type: 'Point' as const, coordinates: [lon, lat] },
      })),
    ],
  };
  triggerDownload(`${plan.plan_id}.geojson`, JSON.stringify(fc, null, 2), 'application/geo+json;charset=utf-8');
}

function serializeNoGoZones(zones: NoGoZone[]) {
  return zones.map((z) =>
    z.kind === 'polygon' && z.polygon
      ? { id: z.id, label: z.label, polygon: z.polygon }
      : { id: z.id, label: z.label, lat: z.lat, lon: z.lon, radius_nm: z.radius_nm ?? 0.25 },
  );
}

function makePlanChip(plan: RouteCandidate, ownShip: OwnShipState): MapContextChip {
  return {
    type: 'plan',
    label: `${ownShip.name} · ${plan.plan_id} (${ownShip.draftM}m)`,
    payload: {
      own_ship: ownShip.name,
      mmsi: ownShip.mmsi,
      plan_id: plan.plan_id,
      strategy: plan.strategy,
      distance_nm: plan.metrics.distance_nm,
      corridor_coverage_pct: plan.metrics.corridor_coverage_pct,
      tss_wrong_way_count: plan.metrics.tss_wrong_way_count,
      min_depth_5m_grid_m: plan.metrics.min_depth_5m_grid_m,
      min_ukc_m: plan.metrics.min_ukc_m,
      risk_level: plan.metrics.risk_level,
      compliant: plan.metrics.compliant,
      draft_m: parseFiniteNumber(ownShip.draftM, 7.5),
      tide_m: parseFiniteNumber(ownShip.tideM, 0.5),
      dynamic_encounters: plan.dynamic_encounters || [],
    },
  };
}

function normalizeIncomingTargets(raw: Partial<TargetShip>[]): TargetShip[] {
  const validTypes = new Set<TargetShipType>(['fishing', 'cargo', 'tanker', 'container', 'passenger']);
  return raw
    .filter((t) => typeof t.lat === 'number' && typeof t.lon === 'number')
    .map((t, idx) => {
      const id = String(t.id || `TGT_${String(idx + 1).padStart(2, '0')}`);
      const st = validTypes.has(t.ship_type as TargetShipType) ? (t.ship_type as TargetShipType) : 'fishing';
      return {
        id,
        name: String(t.name || id),
        ship_type: st,
        lat: Number(t.lat),
        lon: Number(t.lon),
        cog: Number(t.cog ?? 210),
        sog: Number(t.sog ?? 6.0),
        avoid_side: t.avoid_side === 'any' ? 'any' : 'astern',
      };
    });
}

function normalizeIncomingNoGoZones(raw: Partial<NoGoZone>[]): NoGoZone[] {
  const out: NoGoZone[] = [];
  raw.forEach((z, idx) => {
    const id = String(z.id || `NG_${idx + 1}`);
    if (Array.isArray(z.polygon) && z.polygon.length >= 3) {
      out.push({
        id,
        label: String(z.label || `多边形禁航区 ${id}`),
        kind: 'polygon',
        polygon: z.polygon.map((pt) => [Number(pt[0]), Number(pt[1])] as [number, number]),
      });
    } else if (typeof z.lat === 'number' && typeof z.lon === 'number') {
      const rad = Number(z.radius_nm || 0.25);
      out.push({
        id,
        label: String(z.label || `圆形禁航区 ${id}`),
        kind: 'circle',
        lat: z.lat,
        lon: z.lon,
        radius_nm: rad,
      });
    }
  });
  return out;
}

function cloneDefaultOwnShip(): OwnShipState {
  return {
    ...DEFAULT_OWN_SHIP,
    position: [...DEFAULT_OWN_SHIP.position] as [number, number],
    destination: [...DEFAULT_OWN_SHIP.destination] as [number, number],
  };
}

function appendBasicAisFilters(filters: AisFilters, qs: URLSearchParams) {
  if (filters.shipTypes.length > 0) qs.set('ship_types', filters.shipTypes.join(','));
  if (filters.statuses.length > 0) qs.set('statuses', filters.statuses.join(','));
  const minSpd = filters.minSpeed.trim();
  const maxSpd = filters.maxSpeed.trim();
  if (minSpd && Number.isFinite(Number(minSpd))) qs.set('min_speed', minSpd);
  if (maxSpd && Number.isFinite(Number(maxSpd))) qs.set('max_speed', maxSpd);
}

function basicAisFilterBody(filters: AisFilters): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  if (filters.shipTypes.length > 0) out.ship_types = filters.shipTypes;
  if (filters.statuses.length > 0) out.statuses = filters.statuses;
  const minSpd = filters.minSpeed.trim();
  const maxSpd = filters.maxSpeed.trim();
  if (minSpd && Number.isFinite(Number(minSpd))) out.min_speed = Number(minSpd);
  if (maxSpd && Number.isFinite(Number(maxSpd))) out.max_speed = Number(maxSpd);
  return out;
}

function buildFilterSearchParams(filters: AisFilters, qs: URLSearchParams) {
  appendBasicAisFilters(filters, qs);
  if (filters.includeMissingSpeed) qs.set('include_missing_speed', 'true');
  const minDr = filters.minDraught.trim();
  const maxDr = filters.maxDraught.trim();
  if (minDr && Number.isFinite(Number(minDr))) qs.set('min_draught', minDr);
  if (maxDr && Number.isFinite(Number(maxDr))) qs.set('max_draught', maxDr);
  if (filters.includeMissingDraught) qs.set('include_missing_draught', 'true');
  if (filters.mmsiQuery.trim()) qs.set('mmsi', filters.mmsiQuery.trim());
  qs.set('sort_by', filters.sortBy);
}

function countActiveFilters(f: AisFilters): number {
  let n = 0;
  if (f.shipTypes.length) n++;
  if (f.statuses.length) n++;
  if (f.minSpeed.trim() || f.maxSpeed.trim()) n++;
  if (f.minDraught.trim() || f.maxDraught.trim()) n++;
  if (f.mmsiQuery.trim()) n++;
  return n;
}

export { countActiveFilters };

function createVtsStore() {
  const persisted = loadPersistedSession();

  let flyNonce = 0;
  let cmdNonce = 0;
  let typhoonReqSeq = 0;
  let profileReqSeq = 0;
  let snapshotReqSeq = 0;
  let detailReqSeq = 0;
  let trackReqSeq = 0;
  let rectMomentSeq = 0;
  let rectPeriodSeq = 0;
  let weatherFieldSeq = 0;
  let typhoonScreenSeq = 0;
  let exposureReqSeq = 0;
  let compareReqSeq = 0;
  let spatialGridSeq = 0;
  let gridCellSeq = 0;
  let areaTrendSeq = 0;
  let flowDwellSeq = 0;
  let areaReportSeq = 0;
  let compareSeq = 0;
  let lastWeatherHourKey = '';
  let nogoSeq = 1;
  let targetSeq = 2;
  let aisInitStarted = false;

  let snapshotAbort: AbortController | null = null;
  let detailAbort: AbortController | null = null;
  let trackAbort: AbortController | null = null;
  let rectAbort: AbortController | null = null;
  let weatherFieldAbort: AbortController | null = null;
  let typhoonScreenAbort: AbortController | null = null;
  let exposureAbort: AbortController | null = null;
  let spatialGridAbort: AbortController | null = null;
  let gridCellAbort: AbortController | null = null;
  let areaTrendAbort: AbortController | null = null;
  let flowDwellAbort: AbortController | null = null;
  let viewportDebounceTimer: number | null = null;
  let persistDebounceTimer: number | null = null;

  let state: VtsState = {
    mode: 'ais',
    clickMode: 'inspect',
    activePanel: 'vessels',
    routeEngineMode: 's100',
    routeSubTab: 'own',
    layersOn: { ...initialLayers },
    basemap: 'osm',
    mapCommand: null,

    aisMeta: null,
    aisMetaLoading: false,
    aisMetaError: '',
    aisLayerVisible: true,
    aisTrackSpeedColor: true,
    aisAtTime: persisted.atTime || '',
    aisMaxAgeMin: persisted.maxAgeMin && persisted.maxAgeMin >= 5 && persisted.maxAgeMin <= 120 ? persisted.maxAgeMin : 15,
    aisGapMinutes: persisted.gapMinutes && persisted.gapMinutes >= 5 && persisted.gapMinutes <= 360 ? persisted.gapMinutes : 30,
    aisWindowPreset: '24h',
    aisWindowStart: '',
    aisWindowEnd: '',
    aisFilters: { ...DEFAULT_AIS_FILTERS, ...(persisted.filters || {}) },
    aisSnapshot: null,
    aisSnapshotLoading: false,
    aisSnapshotError: '',
    aisListPage: 1,
    aisPlaybackPlaying: false,
    aisPlaybackSpeed: 2,
    currentViewport: persisted.viewport || null,
    savedVesselViewport: persisted.viewport || null,

    selectedVesselMmsi: null,
    selectedVesselDetail: null,
    selectedVesselTrack: null,
    selectedVesselLoading: false,
    selectedVesselTrackLoading: false,
    selectedVesselError: '',
    vesselReturnContext: null,
    cleanedTrackOverlay: null,
    cleanedTrackLoading: false,
    cleanedTrackError: '',
    cleanedTrackVisible: true,

    seakeepingData: null,
    seakeepingLoading: false,
    seakeepingError: '',
    seakeepingVisible: true,

    avoidanceOrigin: [21.3, 117.1],
    avoidanceDest: [26.4, 121.8],
    avoidanceScenarios: null,
    avoidanceScenariosLoading: false,
    avoidanceScenariosError: '',
    avoidancePlan: null,
    avoidanceLoading: false,
    avoidanceError: '',
    avoidanceVisible: true,

    pinnedVessels: [],
    vesselGroups: normalizeVesselGroups(persisted.vesselGroups),
    activeVesselGroupId: 'all',
    followMmsi: null,

    analysisRect: null,
    areaSubTab: 'custom',
    analysisCircleRadiusNm: '30',
    savedStudyAreas: loadSavedStudyAreas(),
    draftRectCorner: null,
    draftAnalysisPoly: [],
    aisPorts: [],

    spatialGridVisible: false,
    spatialGridMetric: 'density',
    spatialGridCellDeg: 0.1,
    spatialGridScope: 'all',
    spatialGridData: null,
    spatialGridLoading: false,
    spatialGridError: '',
    selectedGridCell: null,
    gridCellDetail: null,
    gridCellLoading: false,
    gridCellError: '',
    areaTrendBucket: 'hour',
    areaTrendData: null,
    areaTrendLoading: false,
    areaTrendError: '',

    areaFlowDwell: null,
    areaFlowDwellLoading: false,
    areaFlowDwellError: '',
    areaDwellSpeedKn: 1.0,
    areaMinDwellMinutes: 30,
    areaFlowSortBy: 'dwell_desc',

    areaReport: null,
    areaReportLoading: false,
    areaReportError: '',
    areaReportModalOpen: false,

    compareKind: 'typhoon',
    compareMetric: 'density',
    compareCellDeg: 0.1,
    deltaLayerVisible: false,
    typhoonCompareDiffView: 'during',
    periodCompareData: null,
    areaCompareData: null,
    typhoonCompareData: null,
    compareLoading: false,
    compareError: '',
    lastExecutedAnalysisKind: null,
    lastAreaCompareSpec: null,

    savedAnalyses: loadSavedAnalyses(),

    dataCoverage: [],
    showDataCoverage: false,

    weatherField: 'none',
    weatherArrowsVisible: true,
    weatherOpacity: 0.58,
    windUnit: 'kt',
    weatherFieldData: null,
    weatherFieldLoading: false,
    weatherFieldError: '',

    typhoonVisible: false,
    typhoonBasin: 'WP',
    typhoonYear: '',
    typhoonSearch: '',
    typhoons: [],
    selectedTyphoon: null,
    typhoonTrack: [],
    typhoonIncludeImpact: false,
    typhoonLoading: false,
    typhoonError: '',
    typhoonScreenMode: 'moment',
    typhoonFilterMode: 'r34',
    typhoonMaxDistanceNm: 200,
    typhoonScreenPage: 1,
    typhoonScreenData: null,
    typhoonScreenLoading: false,
    typhoonScreenError: '',
    typhoonDistanceLink: null,
    vesselExposure: null,
    vesselExposureLoading: false,
    vesselExposureError: '',
    vesselCompare: null,
    vesselCompareLoading: false,
    vesselCompareError: '',
    trackHoverTimeUtc: null,

    ownShip: cloneDefaultOwnShip(),
    targetShips: [{ ...DEFAULT_TARGET }],
    selectedTargetId: '',
    noGoZones: [],
    draftPolygon: [],
    circleRadiusNm: '0.25',
    measurePoints: [],
    cursorLatLon: null,
    plans: [],
    selectedPlanId: '',
    scenarioVersion: 1,
    plansScenarioVersion: null,
    scenarioDirtyNote: '',
    routeProfile: null,
    routeProfileLoading: false,
    routeProfileError: '',
    profileHoverCoord: null,
    bottomTrayOpen: false,
    bottomTrayTab: 'timeline',
    timelinePlaying: false,
    timelineProgress: 0,
    timelineSpeed: 2,
    showEndpoints: true,
    planning: false,
    planError: '',
    shieldDecision: null,
    decisionsHistory: [],
    decisionsTotal: 0,
    decisionsPage: 1,
    decisionsPageSize: 5,
    decisionsTotalPages: 1,
    decisionsFilter: 'all',
    validating: false,

    inspect: null,
    inspecting: false,
    copilotOpen: false,
    mapContext: null,
    flyTo: null,
    toast: '',
  };

  const listeners = new Set<() => void>();
  const patch = (data: Partial<VtsState>) => {
    state = { ...state, ...data };
    listeners.forEach((fn) => fn());
  };

  const nextFly = (target: Omit<FlyToTarget, 'nonce'>): FlyToTarget => ({ nonce: ++flyNonce, ...target });

  function schedulePersist() {
    if (persistDebounceTimer != null) window.clearTimeout(persistDebounceTimer);
    persistDebounceTimer = window.setTimeout(() => {
      persistDebounceTimer = null;
      savePersistedSession({
        viewport: state.savedVesselViewport || undefined,
        atTime: state.aisAtTime || undefined,
        maxAgeMin: state.aisMaxAgeMin,
        gapMinutes: state.aisGapMinutes,
        filters: state.aisFilters,
        pinnedMmsis: state.pinnedVessels.map((v) => v.mmsi),
        vesselGroups: state.vesselGroups,
      });
    }, 350);
  }

  function clampUtcToDataset(rawUtc: string): string {
    const meta = state.aisMeta;
    if (!meta?.time_range) return rawUtc;
    const ms = parseUtcMs(rawUtc);
    const minMs = parseUtcMs(meta.time_range.min_time);
    const maxMs = parseUtcMs(meta.time_range.max_time);
    if (ms == null) return meta.time_range.max_time;
    if (minMs != null && ms < minMs) return meta.time_range.min_time;
    if (maxMs != null && ms > maxMs) return meta.time_range.max_time;
    return formatUtcString(ms);
  }

  function computeWindowAround(atUtc: string, preset: TrackWindowPreset): { start: string; end: string } {
    const meta = state.aisMeta;
    const minMs = parseUtcMs(meta?.time_range?.min_time);
    const maxMs = parseUtcMs(meta?.time_range?.max_time);
    if (preset === 'all' && minMs != null && maxMs != null) {
      return { start: formatUtcString(minMs), end: formatUtcString(maxMs) };
    }
    const presetHours: Record<string, number> = {
      '6h': 6,
      '24h': 24,
      '48h': 48,
      '72h': 72,
      '7d': 24 * 7,
      '15d': 24 * 15,
      '30d': 24 * 30,
    };
    const hours = presetHours[preset] ?? 24;
    const endUtc = clampUtcToDataset(atUtc);
    const startRaw = shiftUtcHours(endUtc, -hours);
    const startMs = parseUtcMs(startRaw);
    const clampedStart =
      startMs != null && minMs != null && startMs < minMs ? formatUtcString(minMs) : startRaw;
    const endMs = parseUtcMs(endUtc);
    const clampedEnd =
      endMs != null && maxMs != null && endMs > maxMs ? formatUtcString(maxMs) : endUtc;
    return { start: clampedStart, end: clampedEnd };
  }

  // =========================================================================
  // AIS v2: 元数据初始化 / 视野快照（防抖 + Abort + 序号丢弃）/ 筛选 / 分页
  // =========================================================================

  async function initAisWorkspace() {
    if (aisInitStarted) return;
    aisInitStarted = true;
    patch({ aisMetaLoading: true, aisMetaError: '' });
    try {
      // M12 数据覆盖元信息异步加载，绝不阻塞首屏船位渲染
      void apiGet<{ datasets: DataCoverageItem[] }>('/api/vts/coverage', { timeoutMs: 20000 })
        .then((covRes) => patch({ dataCoverage: covRes.datasets || [] }))
        .catch(() => {});

      const meta = await apiGet<AisCoverageMeta>('/api/vts/ais/meta', { timeoutMs: 25000 });
      const rawAt = state.aisAtTime || meta.time_range?.max_time || '';
      const minMs = parseUtcMs(meta.time_range?.min_time);
      const maxMs = parseUtcMs(meta.time_range?.max_time);
      let effectiveAt = meta.time_range?.max_time || '';
      const savedMs = parseUtcMs(rawAt);
      if (savedMs != null && (minMs == null || savedMs >= minMs) && (maxMs == null || savedMs <= maxMs)) {
        effectiveAt = formatUtcString(savedMs);
      }

      const endMs = parseUtcMs(effectiveAt) ?? maxMs ?? Date.now();
      const winStartMs = minMs != null ? Math.max(minMs, endMs - 24 * 3600 * 1000) : endMs - 24 * 3600 * 1000;
      const winStart = formatUtcString(winStartMs);

      const hasSavedViewport = Boolean(persisted.viewport?.center && Number.isFinite(persisted.viewport?.zoom));
      const flyTarget: FlyToTarget | null = hasSavedViewport && persisted.viewport
        ? nextFly({ center: persisted.viewport.center, zoom: persisted.viewport.zoom })
        : nextFly({ bounds: meta.bbox || AIS_COVERAGE_FALLBACK_BOUNDS });

      patch({
        aisMeta: meta,
        aisMetaLoading: false,
        aisMetaError: '',
        aisPorts: meta.port_presets || [],
        aisAtTime: effectiveAt,
        aisWindowPreset: '24h',
        aisWindowStart: winStart,
        aisWindowEnd: effectiveAt,
        ...(state.mode !== 's100' ? { flyTo: flyTarget } : {}),
      });

      // 首次拉取快照（用当前或覆盖边界）
      const initBbox = state.currentViewport?.bbox || meta.bbox || AIS_COVERAGE_FALLBACK_BOUNDS;
      const initZoom = state.currentViewport?.zoom ?? 5.8;
      void fetchAisSnapshot({ bbox: initBbox, zoom: initZoom, page: 1 });

      // 恢复持久化的固定船舶（静默重载）
      const savedPins = (persisted.pinnedMmsis || []).slice(0, MAX_PINNED_VESSELS);
      if (savedPins.length > 0 && state.pinnedVessels.length === 0) {
        savedPins.forEach((mmsi) => {
          void pinVessel(mmsi, null, { silent: true });
        });
      }
    } catch (error) {
      aisInitStarted = false;
      patch({
        aisMetaLoading: false,
        aisMetaError: errMsg(error, '加载 AIS 数据覆盖信息失败'),
      });
    }
  }

  async function fetchAisSnapshot(opts?: {
    bbox?: [number, number, number, number];
    zoom?: number;
    page?: number;
    silent?: boolean;
  }) {
    if (!state.aisMeta && !state.aisAtTime) return;
    if (snapshotAbort) snapshotAbort.abort();
    const controller = new AbortController();
    snapshotAbort = controller;
    const reqId = ++snapshotReqSeq;

    const bbox = opts?.bbox ?? state.currentViewport?.bbox ?? state.aisMeta?.bbox ?? AIS_COVERAGE_FALLBACK_BOUNDS;
    const zoom = opts?.zoom ?? state.currentViewport?.zoom ?? 6.0;
    const page = opts?.page ?? state.aisListPage;

    if (!opts?.silent) {
      patch({ aisSnapshotLoading: true, aisSnapshotError: '', aisListPage: page });
    } else {
      patch({ aisListPage: page });
    }

    const qs = new URLSearchParams({
      max_age_min: String(state.aisMaxAgeMin),
      zoom: zoom.toFixed(2),
      page: String(page),
      page_size: String(AIS_LIST_PAGE_SIZE),
      min_lon: bbox[0].toFixed(5),
      min_lat: bbox[1].toFixed(5),
      max_lon: bbox[2].toFixed(5),
      max_lat: bbox[3].toFixed(5),
    });
    if (state.aisAtTime) qs.set('at_time', state.aisAtTime);
    buildFilterSearchParams(state.aisFilters, qs);

    try {
      const res = await apiGet<AisSnapshotResponse>(`/api/vts/ais/snapshot?${qs.toString()}`, {
        signal: controller.signal,
      });
      if (reqId !== snapshotReqSeq) return;
      patch({
        aisSnapshot: res,
        aisSnapshotLoading: false,
        aisSnapshotError: '',
        aisListPage: res.page,
      });
    } catch (error) {
      if (isAbortError(error) || reqId !== snapshotReqSeq) return;
      patch({
        aisSnapshot: null,
        aisSnapshotLoading: false,
        aisSnapshotError: errMsg(error, '查询当前视野船舶失败'),
      });
    }
  }

  function onMapViewportChange(bbox: [number, number, number, number], zoom: number, center: [number, number]) {
    const vp: SavedViewport = { center, zoom, bbox };
    patch({
      currentViewport: vp,
      ...(state.mode !== 's100' ? { savedVesselViewport: vp } : {}),
    });
    if (state.mode !== 's100') schedulePersist();

    if (viewportDebounceTimer != null) window.clearTimeout(viewportDebounceTimer);
    viewportDebounceTimer = window.setTimeout(() => {
      viewportDebounceTimer = null;
      if (state.aisLayerVisible && state.aisMeta) {
        void fetchAisSnapshot({ bbox, zoom, page: 1 });
      }
      if (state.weatherField !== 'none') {
        void fetchWeatherField({ bbox, silent: true });
      }
    }, 180);
  }

  function refreshFilterLinkedViews() {
    void fetchAisSnapshot({ page: 1 });
    if (state.analysisRect) {
      void fetchAnalysisRectMoment(1);
      void fetchAnalysisRectPeriod(1);
    }
    if (state.typhoonVisible && state.selectedTyphoon && state.typhoonIncludeImpact) {
      void fetchTyphoonScreening({ page: 1, silent: true });
    }
    if (state.spatialGridVisible) void fetchSpatialGrid({ silent: true });
    if (state.areaTrendData) void fetchAreaTrend({ openTray: false, silent: true });
  }

  function setAisFilters(changes: Partial<AisFilters>) {
    patch({ aisFilters: { ...state.aisFilters, ...changes }, aisListPage: 1 });
    schedulePersist();
    refreshFilterLinkedViews();
  }

  function resetAisFilters() {
    patch({ aisFilters: { ...DEFAULT_AIS_FILTERS }, aisListPage: 1 });
    schedulePersist();
    refreshFilterLinkedViews();
  }

  function setAisListPage(page: number) {
    const clamped = Math.max(1, page);
    void fetchAisSnapshot({ page: clamped });
  }

  function setAisMaxAgeMin(minutes: number) {
    const clamped = Math.max(5, Math.min(120, Math.round(minutes)));
    patch({ aisMaxAgeMin: clamped });
    schedulePersist();
    void fetchAisSnapshot({ page: 1 });
    if (state.selectedVesselMmsi) {
      void selectVessel(state.selectedVesselMmsi, { keepReturnContext: true, openPanel: false });
    }
    if (state.analysisRect) {
      void fetchAnalysisRectMoment(1);
    }
  }

  function flyToAisCoverage() {
    const bounds = state.aisMeta?.bbox || AIS_COVERAGE_FALLBACK_BOUNDS;
    patch({
      mode: 'ais',
      aisLayerVisible: true,
      flyTo: nextFly({ bounds }),
    });
  }

  function flyToPortPreset(code: string) {
    const preset = state.aisPorts.find((p) => p.code === code);
    if (!preset) return;
    patch({
      mode: 'ais',
      aisLayerVisible: true,
      flyTo: nextFly({ bounds: preset.bbox }),
      toast: `已定位至 ${preset.label} 附近海域（不限制其他海域查询）`,
    });
  }

  // =========================================================================
  // AIS v2: 统一单船详情卡片 + 轨迹加载 + 跳转最近有记录时刻 + 返回列表
  // =========================================================================

  async function selectVessel(
    mmsi: string,
    opts?: {
      returnContext?: VesselReturnContext | null;
      keepReturnContext?: boolean;
      flyIfPresent?: boolean;
      openPanel?: boolean;
      loadTrack?: boolean;
    },
  ) {
    const cleaned = String(mmsi).trim();
    if (!cleaned) return;
    if (detailAbort) detailAbort.abort();
    const controller = new AbortController();
    detailAbort = controller;
    const reqId = ++detailReqSeq;

    const nextReturn = opts?.keepReturnContext
      ? state.vesselReturnContext
      : opts?.returnContext !== undefined
        ? opts.returnContext
        : state.activePanel === 'area' && state.analysisRect
          ? {
              panel: 'area' as const,
              page: state.analysisRect.tab === 'moment' ? state.analysisRect.momentPage : state.analysisRect.periodPage,
              areaTab: state.analysisRect.tab,
            }
          : state.activePanel === 'fleet'
            ? { panel: 'fleet' as const, page: 1 }
            : { panel: 'vessels' as const, page: state.aisListPage };

    // 切船前先清空旧船详情及旧船专属叠加层，绝不将上一艘船的坐标/跳点/耐波风险残留到新 MMSI 标题下
    const changingShip = state.selectedVesselMmsi !== cleaned;
    const keepCleanOverlay = state.cleanedTrackOverlay?.mmsi === cleaned;
    const keepSeakeeping = state.seakeepingData?.mmsi === cleaned;
    patch({
      selectedVesselMmsi: cleaned,
      selectedVesselDetail: changingShip ? null : state.selectedVesselDetail,
      selectedVesselTrack: changingShip ? null : state.selectedVesselTrack,
      selectedVesselLoading: true,
      selectedVesselError: '',
      ...(changingShip && !keepCleanOverlay
        ? { cleanedTrackOverlay: null, cleanedTrackError: '', cleanedTrackLoading: false }
        : {}),
      ...(changingShip && !keepSeakeeping
        ? { seakeepingData: null, seakeepingError: '', seakeepingLoading: false }
        : {}),
      vesselReturnContext: nextReturn,
      ...(opts?.openPanel !== false ? { activePanel: 'vessels', mode: 'ais' } : {}),
    });

    const qs = new URLSearchParams({ max_age_min: String(state.aisMaxAgeMin) });
    if (state.aisAtTime) qs.set('at_time', state.aisAtTime);

    try {
      const detail = await apiGet<AisVesselDetail>(
        `/api/vts/ais/vessel/${encodeURIComponent(cleaned)}?${qs.toString()}`,
        { signal: controller.signal },
      );
      if (reqId !== detailReqSeq) return;

      const curPos = detail.at_time_state;
      const chip: MapContextChip | null = detail.found
        ? {
            type: 'ais_vessel',
            label: `船舶 ${detail.mmsi}${detail.summary?.ship_class ? ` · ${detail.summary.ship_class}` : ''}`,
            payload: {
              mmsi: detail.mmsi,
              at_time: detail.at_time,
              present_at_time: detail.present_at_time,
              position: curPos ? { lon: curPos.lon, lat: curPos.lat, speed: curPos.speed, course: curPos.course, report_time: curPos.report_time } : null,
              summary: detail.summary,
            },
          }
        : state.mapContext;

      patch({
        selectedVesselDetail: detail,
        selectedVesselLoading: false,
        selectedVesselError: '',
        mapContext: chip,
        ...(opts?.flyIfPresent && curPos
          ? { flyTo: nextFly({ center: [curPos.lon, curPos.lat], zoom: Math.max(10.5, state.currentViewport?.zoom ?? 10.5) }) }
          : {}),
      });

      if (opts?.loadTrack && detail.found) {
        void loadSelectedVesselTrack(cleaned, { fitBounds: true });
      }
    } catch (error) {
      if (isAbortError(error) || reqId !== detailReqSeq) return;
      patch({
        selectedVesselDetail: null,
        selectedVesselTrack: null,
        selectedVesselLoading: false,
        selectedVesselError: errMsg(error, '查询船舶详情失败'),
      });
    }
  }

  async function loadSelectedVesselTrack(
    mmsiOverride?: string,
    opts?: {
      startTime?: string;
      endTime?: string;
      fitBounds?: boolean;
      openTray?: boolean;
    },
  ) {
    const mmsi = (mmsiOverride || state.selectedVesselMmsi || '').trim();
    if (!mmsi) return;
    if (trackAbort) trackAbort.abort();
    const controller = new AbortController();
    trackAbort = controller;
    const reqId = ++trackReqSeq;

    const startTime = opts?.startTime ?? state.aisWindowStart;
    const endTime = opts?.endTime ?? state.aisWindowEnd;

    patch({ selectedVesselTrackLoading: true, selectedVesselError: '' });

    const qs = new URLSearchParams({ limit: '600', gap_minutes: String(state.aisGapMinutes) });
    if (startTime) qs.set('start_time', startTime);
    if (endTime) qs.set('end_time', endTime);

    try {
      const res = await apiGet<RawTrackPayload>(
        `/api/vts/ais/track/${encodeURIComponent(mmsi)}?${qs.toString()}`,
        { signal: controller.signal },
      );
      if (reqId !== trackReqSeq) return;
      const track = normalizeTrackPayload(res);
      const bounds = track.points.length >= 2 ? boundsOfCoords(track.points.map((p) => [p.lon, p.lat])) : null;
      patch({
        selectedVesselTrack: track,
        selectedVesselTrackLoading: false,
        ...(opts?.openTray !== false && track.points.length >= 2
          ? { bottomTrayOpen: true, bottomTrayTab: 'speed' }
          : {}),
        ...(opts?.fitBounds && bounds ? { flyTo: nextFly({ bounds }) } : {}),
        ...(track.points.length === 0 ? { toast: `船舶 ${mmsi} 在当前所选 UTC 时段内无轨迹记录` } : {}),
      });
    } catch (error) {
      if (isAbortError(error) || reqId !== trackReqSeq) return;
      patch({
        selectedVesselTrack: null,
        selectedVesselTrackLoading: false,
        selectedVesselError: errMsg(error, '加载单船历史轨迹失败'),
      });
    }
  }

  async function jumpToVesselNearestTime(mmsiOverride?: string) {
    const detail = state.selectedVesselDetail;
    const mmsi = (mmsiOverride || detail?.mmsi || state.selectedVesselMmsi || '').trim();
    if (!mmsi) return;
    const targetTime = detail?.nearest_report_time;
    if (!targetTime) {
      patch({ toast: '该船舶在当前数据集中无可用时间戳' });
      return;
    }
    const { start, end } = computeWindowAround(targetTime, state.aisWindowPreset === 'custom' ? '24h' : state.aisWindowPreset);
    patch({
      aisAtTime: targetTime,
      aisWindowStart: start,
      aisWindowEnd: end,
      aisPlaybackPlaying: false,
      toast: `已跳转至 ${mmsi} 最近有记录的时刻：${targetTime} UTC`,
    });
    schedulePersist();
    await selectVessel(mmsi, { keepReturnContext: true, flyIfPresent: true, loadTrack: true });
    void fetchAisSnapshot({ page: 1 });
    if (state.pinnedVessels.length > 0) void refreshPinnedTracks();
  }

  function backFromVesselDetail() {
    const ctx = state.vesselReturnContext;
    patch({
      selectedVesselMmsi: null,
      selectedVesselDetail: null,
      selectedVesselTrack: null,
      selectedVesselError: '',
      vesselReturnContext: null,
      ...(ctx ? { activePanel: ctx.panel } : {}),
    });
    if (ctx?.panel === 'vessels') {
      void fetchAisSnapshot({ page: ctx.page });
    } else if (ctx?.panel === 'area' && state.analysisRect && ctx.areaTab) {
      patch({ analysisRect: { ...state.analysisRect, tab: ctx.areaTab } });
    }
  }

  // =========================================================================
  // AIS v2: 多船固定对比（我的船舶）—— 跨面板/跨区域/叠台风均持久保留
  // =========================================================================

  async function fetchPinnedShipData(mmsi: string) {
    const qsTrack = new URLSearchParams({ limit: '500', gap_minutes: String(state.aisGapMinutes) });
    if (state.aisWindowStart) qsTrack.set('start_time', state.aisWindowStart);
    if (state.aisWindowEnd) qsTrack.set('end_time', state.aisWindowEnd);
    const qsDetail = new URLSearchParams({ max_age_min: String(state.aisMaxAgeMin) });
    if (state.aisAtTime) qsDetail.set('at_time', state.aisAtTime);

    try {
      const [detailRes, trackRes] = await Promise.all([
        apiGet<AisVesselDetail>(`/api/vts/ais/vessel/${encodeURIComponent(mmsi)}?${qsDetail.toString()}`),
        apiGet<RawTrackPayload>(`/api/vts/ais/track/${encodeURIComponent(mmsi)}?${qsTrack.toString()}`),
      ]);
      const track = normalizeTrackPayload(trackRes);
      patch({
        pinnedVessels: state.pinnedVessels.map((v) =>
          v.mmsi === mmsi
            ? {
                ...v,
                ship_class: detailRes.summary?.ship_class || v.ship_class,
                detail: detailRes,
                track,
                loading: false,
                error: '',
              }
            : v,
        ),
      });
    } catch (error) {
      patch({
        pinnedVessels: state.pinnedVessels.map((v) =>
          v.mmsi === mmsi ? { ...v, loading: false, error: errMsg(error, '加载轨迹失败') } : v,
        ),
      });
    }
  }

  async function pinVessel(
    mmsi: string,
    shipClassHint?: string | null,
    opts?: { silent?: boolean; groupId?: string },
  ) {
    const cleaned = String(mmsi).trim();
    if (!cleaned) return;
    // 确保同步加入指定或默认收藏分组（A10）
    const targetGroupId =
      opts?.groupId ||
      (state.activeVesselGroupId !== 'all' ? state.activeVesselGroupId : 'default');
    const nextGroups = state.vesselGroups.map((g) =>
      g.id === targetGroupId && !g.mmsis.includes(cleaned) ? { ...g, mmsis: [...g.mmsis, cleaned] } : g,
    );
    if (state.pinnedVessels.some((v) => v.mmsi === cleaned)) {
      patch({ vesselGroups: nextGroups });
      schedulePersist();
      if (!opts?.silent) patch({ toast: `船舶 ${cleaned} 已在“我的船舶”列表中` });
      return;
    }
    if (state.pinnedVessels.length >= MAX_PINNED_VESSELS) {
      patch({ vesselGroups: nextGroups });
      schedulePersist();
      patch({ toast: `已加入分组收藏；地图同时叠加轨迹上限为 ${MAX_PINNED_VESSELS} 艘，可移除其他船后叠加` });
      return;
    }
    const usedColors = new Set(state.pinnedVessels.map((v) => v.color));
    const color = PINNED_VESSEL_COLORS.find((c) => !usedColors.has(c)) || PINNED_VESSEL_COLORS[0];
    const existingTrack = state.selectedVesselTrack?.mmsi === cleaned ? state.selectedVesselTrack : null;
    const existingDetail = state.selectedVesselDetail?.mmsi === cleaned ? state.selectedVesselDetail : null;

    const entry: PinnedVessel = {
      mmsi: cleaned,
      color,
      visible: true,
      ship_class: shipClassHint || existingDetail?.summary?.ship_class || null,
      detail: existingDetail,
      track: existingTrack,
      loading: !existingTrack,
      error: '',
    };
    const nextPinned = [...state.pinnedVessels, entry];
    patch({
      pinnedVessels: nextPinned,
      vesselGroups: nextGroups,
      mapContext:
        nextPinned.length > 1
          ? {
              type: 'ais_fleet',
              label: `已固定 ${nextPinned.length} 艘对比船舶`,
              payload: {
                mmsis: nextPinned.map((v) => v.mmsi),
                time_window: { start: state.aisWindowStart, end: state.aisWindowEnd },
                at_time: state.aisAtTime,
              },
            }
          : state.mapContext,
      ...(opts?.silent ? {} : { toast: `已收藏并固定船舶 ${cleaned}（共 ${nextPinned.length}/${MAX_PINNED_VESSELS} 艘）` }),
    });
    schedulePersist();
    if (!existingTrack) {
      await fetchPinnedShipData(cleaned);
    }
  }

  function createVesselGroup(name: string) {
    const clean = name.trim().slice(0, 20);
    if (!clean) return;
    if (state.vesselGroups.some((g) => g.name === clean)) {
      patch({ toast: `分组「${clean}」已存在` });
      return;
    }
    const id = `grp_${Date.now().toString(36)}`;
    patch({
      vesselGroups: [...state.vesselGroups, { id, name: clean, mmsis: [] }],
      activeVesselGroupId: id,
      toast: `已新建关注分组「${clean}」`,
    });
    schedulePersist();
  }

  function deleteVesselGroup(groupId: string) {
    if (groupId === 'default') return;
    const nextGroups = state.vesselGroups.filter((g) => g.id !== groupId);
    patch({
      vesselGroups: nextGroups,
      activeVesselGroupId: state.activeVesselGroupId === groupId ? 'all' : state.activeVesselGroupId,
      toast: '已删除自定义分组（船舶仍保留在固定列表中）',
    });
    schedulePersist();
  }

  function setActiveVesselGroup(groupId: string) {
    patch({ activeVesselGroupId: groupId });
  }

  function assignVesselToGroup(mmsi: string, groupId: string) {
    const cleaned = String(mmsi).trim();
    if (!cleaned) return;
    const nextGroups = state.vesselGroups.map((g) => {
      const filtered = g.mmsis.filter((m) => m !== cleaned);
      return g.id === groupId ? { ...g, mmsis: [...filtered, cleaned] } : { ...g, mmsis: filtered };
    });
    const grp = nextGroups.find((g) => g.id === groupId);
    patch({
      vesselGroups: nextGroups,
      toast: grp ? `已将船舶 ${cleaned} 归入「${grp.name}」` : state.toast,
    });
    schedulePersist();
  }

  function unpinVessel(mmsi: string) {
    const cleaned = String(mmsi).trim();
    const nextPinned = state.pinnedVessels.filter((v) => v.mmsi !== cleaned);
    const nextGroups = state.vesselGroups.map((g) => ({
      ...g,
      mmsis: g.mmsis.filter((m) => m !== cleaned),
    }));
    patch({
      pinnedVessels: nextPinned,
      vesselGroups: nextGroups,
      followMmsi: state.followMmsi === cleaned ? null : state.followMmsi,
      toast: `已移出收藏船舶 ${cleaned}`,
    });
    schedulePersist();
  }

  function togglePinnedVisibility(mmsi: string) {
    patch({
      pinnedVessels: state.pinnedVessels.map((v) => (v.mmsi === mmsi ? { ...v, visible: !v.visible } : v)),
    });
  }

  function clearPinnedVessels() {
    patch({ pinnedVessels: [], followMmsi: null, toast: '已清空全部固定船舶' });
    schedulePersist();
  }

  async function refreshPinnedTracks() {
    if (state.pinnedVessels.length === 0) return;
    patch({
      pinnedVessels: state.pinnedVessels.map((v) => ({ ...v, loading: true, error: '' })),
    });
    await Promise.all(state.pinnedVessels.map((v) => fetchPinnedShipData(v.mmsi)));
  }

  function pinBatchVessels(items: Array<{ mmsi: string | number; ship_class?: string | null }>) {
    const available = MAX_PINNED_VESSELS - state.pinnedVessels.length;
    if (available <= 0) {
      patch({ toast: `固定船舶已达上限（${MAX_PINNED_VESSELS} 艘），请先清理后再添加` });
      return;
    }
    const existing = new Set(state.pinnedVessels.map((v) => v.mmsi));
    const toAdd = items
      .map((it) => ({ mmsi: String(it.mmsi), ship_class: it.ship_class ?? null }))
      .filter((it) => !existing.has(it.mmsi))
      .slice(0, Math.min(3, available));
    if (!toAdd.length) {
      patch({ toast: '前序船舶已在固定列表中' });
      return;
    }
    toAdd.forEach((it) => void pinVessel(it.mmsi, it.ship_class, { silent: true }));
    patch({
      bottomTrayOpen: true,
      bottomTrayTab: 'speed',
      toast: `已批量固定 ${toAdd.length} 艘船舶进行轨迹与航速对比`,
    });
  }

  function toggleFollowVessel(mmsi: string) {
    const cleaned = String(mmsi).trim();
    const next = state.followMmsi === cleaned ? null : cleaned;
    patch({
      followMmsi: next,
      toast: next ? `已开启跟随船舶 ${next}（回放时自动居中跟踪）` : '已取消船舶视角跟随',
    });
  }

  // =========================================================================
  // AIS v2 / Round 3A: 矩形 / 圆形 / 多边形选船、研究海域保存(C08)、空间密度网格(C01-C06)与趋势(C12)
  // =========================================================================

  function setAreaSubTab(areaSubTab: 'custom' | 'grid' | 'compare' | 'saved') {
    patch({ areaSubTab });
    if (areaSubTab === 'compare' && state.typhoons.length === 0) {
      void loadTyphoons();
    }
  }

  function startAnalysisRectDraw() {
    patch({
      mode: 'ais',
      activePanel: 'area',
      areaSubTab: 'custom',
      clickMode: 'draw_analysis_rect',
      draftRectCorner: null,
      draftAnalysisPoly: [],
      toast: '矩形选船：请在海图依次点击两个对角点，划定固定分析海域',
    });
  }

  function setAnalysisCircleRadiusNm(analysisCircleRadiusNm: string) {
    patch({ analysisCircleRadiusNm });
  }

  function startAnalysisCircleDraw() {
    const r = Math.max(1, Math.min(500, parseFiniteNumber(state.analysisCircleRadiusNm, 30)));
    patch({
      mode: 'ais',
      activePanel: 'area',
      areaSubTab: 'custom',
      clickMode: 'draw_analysis_circle',
      draftRectCorner: null,
      draftAnalysisPoly: [],
      toast: `圆形选船（半径 ${r} nm）：请在海图点击圆心位置完成圈选`,
    });
  }

  function startAnalysisPolyDraw() {
    patch({
      mode: 'ais',
      activePanel: 'area',
      areaSubTab: 'custom',
      clickMode: 'draw_analysis_poly',
      draftRectCorner: null,
      draftAnalysisPoly: [],
      toast: '多边形选船：请在海图依次点击顶点，双击或点击起点完成闭合',
    });
  }

  function addAnalysisPolyVertex(lat: number, lon: number) {
    const last = state.draftAnalysisPoly[state.draftAnalysisPoly.length - 1];
    if (last && Math.abs(last[0] - lat) < 1e-5 && Math.abs(last[1] - lon) < 1e-5) return;
    patch({ draftAnalysisPoly: [...state.draftAnalysisPoly, [lat, lon]] });
  }

  function undoAnalysisPolyVertex() {
    if (!state.draftAnalysisPoly.length) return;
    patch({ draftAnalysisPoly: state.draftAnalysisPoly.slice(0, -1) });
  }

  function makeEmptyAnalysisRect(
    shape: 'rectangle' | 'circle' | 'polygon',
    bbox: [number, number, number, number],
    extra?: { polygon?: [number, number][]; circle?: { lat: number; lon: number; radius_nm: number } },
  ): AnalysisRectState {
    return {
      shape,
      bbox,
      polygon: extra?.polygon,
      circle: extra?.circle,
      tab: 'moment',
      coverageStatus: 'covered',
      momentVessels: [],
      momentTotal: 0,
      momentPage: 1,
      momentTotalPages: 1,
      momentShipTypeCounts: {},
      momentStatusCounts: {},
      periodVessels: [],
      periodTotal: 0,
      periodPage: 1,
      periodTotalPages: 1,
      periodShipTypeCounts: {},
      periodStatusCounts: {},
      loading: true,
      error: '',
    };
  }

  function refreshAreaSelectionViews() {
    void fetchAnalysisRectMoment(1);
    void fetchAnalysisRectPeriod(1);
    if (state.spatialGridVisible && state.spatialGridScope === 'area') void fetchSpatialGrid({ silent: true });
    if (state.areaTrendData) void fetchAreaTrend({ openTray: false, silent: true });
  }

  function setAnalysisCircle(lat: number, lon: number, radiusOverrideNm?: number) {
    const radiusNm = Math.max(
      1,
      Math.min(500, radiusOverrideNm ?? parseFiniteNumber(state.analysisCircleRadiusNm, 30)),
    );
    const dLat = radiusNm / 60.0;
    const cosLat = Math.max(0.1, Math.cos((lat * Math.PI) / 180));
    const dLon = Math.min(179.9, radiusNm / (60.0 * cosLat));
    const cleanBbox: [number, number, number, number] = [
      Number(Math.max(-180, lon - dLon).toFixed(4)),
      Number(Math.max(-90, lat - dLat).toFixed(4)),
      Number(Math.min(180, lon + dLon).toFixed(4)),
      Number(Math.min(90, lat + dLat).toFixed(4)),
    ];
    const circleObj = { lat: Number(lat.toFixed(5)), lon: Number(lon.toFixed(5)), radius_nm: Number(radiusNm.toFixed(2)) };
    const nextRect = makeEmptyAnalysisRect('circle', cleanBbox, { circle: circleObj });
    patch({
      analysisRect: nextRect,
      clickMode: 'inspect',
      draftRectCorner: null,
      draftAnalysisPoly: [],
      activePanel: 'area',
      areaSubTab: 'custom',
      mapContext: {
        type: 'ais_area',
        label: `圆形研究区 (${circleObj.lat.toFixed(2)}°N, ${circleObj.lon.toFixed(2)}°E · R=${circleObj.radius_nm}nm)`,
        payload: {
          shape: 'circle',
          circle: circleObj,
          bbox: cleanBbox,
          at_time: state.aisAtTime,
          time_window: { start: state.aisWindowStart, end: state.aisWindowEnd },
          filters: state.aisFilters,
        },
      },
      toast: `已划定圆形选船海域（中心 ${circleObj.lat.toFixed(2)}°N, ${circleObj.lon.toFixed(2)}°E，半径 ${circleObj.radius_nm} nm）`,
    });
    refreshAreaSelectionViews();
  }

  function finishAnalysisPolyDraw() {
    if (state.draftAnalysisPoly.length < 3) {
      patch({ toast: '多边形选船至少需要 3 个顶点，请继续在图上点选' });
      return;
    }
    const vertices = state.draftAnalysisPoly.map(([lat, lon]) => [lat, lon] as [number, number]);
    const lons = vertices.map((p) => p[1]);
    const lats = vertices.map((p) => p[0]);
    const loLon = Math.min(...lons);
    const hiLon = Math.max(...lons);
    const loLat = Math.min(...lats);
    const hiLat = Math.max(...lats);
    if (hiLon - loLon < 0.005 || hiLat - loLat < 0.005) {
      patch({ clickMode: 'inspect', draftAnalysisPoly: [], toast: '多边形选区面积过小，请重新绘制' });
      return;
    }
    const cleanBbox: [number, number, number, number] = [
      Number(loLon.toFixed(4)),
      Number(loLat.toFixed(4)),
      Number(hiLon.toFixed(4)),
      Number(hiLat.toFixed(4)),
    ];
    const nextRect = makeEmptyAnalysisRect('polygon', cleanBbox, { polygon: vertices });
    patch({
      analysisRect: nextRect,
      clickMode: 'inspect',
      draftRectCorner: null,
      draftAnalysisPoly: [],
      activePanel: 'area',
      areaSubTab: 'custom',
      mapContext: {
        type: 'ais_area',
        label: `多边形选区 (${vertices.length} 顶点)`,
        payload: {
          shape: 'polygon',
          bbox: cleanBbox,
          polygon: vertices.map(([lat, lon]) => [lon, lat]),
          at_time: state.aisAtTime,
          time_window: { start: state.aisWindowStart, end: state.aisWindowEnd },
          filters: state.aisFilters,
        },
      },
      toast: `已闭合多边形选船区域（${vertices.length} 个顶点，平移地图不改变选区）`,
    });
    refreshAreaSelectionViews();
  }

  function setDraftRectCorner(corner: [number, number] | null) {
    patch({ draftRectCorner: corner });
  }

  function appendAreaGeometryParams(rect: AnalysisRectState, qs: URLSearchParams) {
    const [minLon, minLat, maxLon, maxLat] = rect.bbox;
    qs.set('min_lon', minLon.toFixed(5));
    qs.set('min_lat', minLat.toFixed(5));
    qs.set('max_lon', maxLon.toFixed(5));
    qs.set('max_lat', maxLat.toFixed(5));
    if (rect.shape === 'polygon' && rect.polygon && rect.polygon.length >= 3) {
      qs.set('polygon', rect.polygon.map(([lat, lon]) => `${lon.toFixed(5)},${lat.toFixed(5)}`).join(';'));
    } else if (rect.shape === 'circle' && rect.circle) {
      qs.set('circle_lon', rect.circle.lon.toFixed(5));
      qs.set('circle_lat', rect.circle.lat.toFixed(5));
      qs.set('circle_radius_nm', rect.circle.radius_nm.toFixed(2));
    }
  }

  async function fetchAnalysisRectMoment(page = 1) {
    const rect = state.analysisRect;
    if (!rect) return;
    const seq = ++rectMomentSeq;
    patch({ analysisRect: { ...rect, loading: true, error: '' } });

    const qs = new URLSearchParams({
      max_age_min: String(state.aisMaxAgeMin),
      zoom: '12',
      render_mode: 'vessels',
      page: String(page),
      page_size: '20',
    });
    appendAreaGeometryParams(rect, qs);
    if (state.aisAtTime) qs.set('at_time', state.aisAtTime);
    buildFilterSearchParams(state.aisFilters, qs);

    try {
      const res = await apiGet<AisSnapshotResponse>(`/api/vts/ais/snapshot?${qs.toString()}`);
      if (seq !== rectMomentSeq || !state.analysisRect) return;
      patch({
        analysisRect: {
          ...state.analysisRect,
          coverageStatus: res.coverage_status,
          momentVessels: res.list_items,
          momentTotal: res.total_in_view,
          momentPage: res.page,
          momentTotalPages: res.total_pages,
          momentShipTypeCounts: res.ship_type_counts,
          momentStatusCounts: res.status_counts || {},
          loading: false,
          error: '',
        },
      });
    } catch (error) {
      if (seq !== rectMomentSeq || !state.analysisRect) return;
      patch({
        analysisRect: {
          ...state.analysisRect,
          loading: false,
          error: errMsg(error, '查询框选区域当前时刻船舶失败'),
        },
      });
    }
  }

  async function fetchAnalysisRectPeriod(page = 1) {
    const rect = state.analysisRect;
    if (!rect) return;
    if (rectAbort) rectAbort.abort();
    const controller = new AbortController();
    rectAbort = controller;
    const seq = ++rectPeriodSeq;
    patch({ analysisRect: { ...rect, loading: true, error: '' } });

    const qs = new URLSearchParams({
      page: String(page),
      page_size: '20',
    });
    appendAreaGeometryParams(rect, qs);
    if (state.aisWindowStart) qs.set('start_time', state.aisWindowStart);
    if (state.aisWindowEnd) qs.set('end_time', state.aisWindowEnd);
    buildFilterSearchParams(state.aisFilters, qs);

    try {
      const res = await apiGet<AisAreaPeriodResponse>(`/api/vts/ais/area?${qs.toString()}`, {
        signal: controller.signal,
      });
      if (seq !== rectPeriodSeq || !state.analysisRect) return;
      patch({
        analysisRect: {
          ...state.analysisRect,
          coverageStatus: res.coverage_status,
          periodVessels: res.vessels,
          periodTotal: res.total_vessels,
          periodPage: res.page,
          periodTotalPages: res.total_pages,
          periodShipTypeCounts: res.ship_type_counts,
          periodStatusCounts: res.status_counts || {},
          methodology: res.methodology,
          loading: false,
          error: '',
        },
      });
    } catch (error) {
      if (isAbortError(error) || seq !== rectPeriodSeq || !state.analysisRect) return;
      patch({
        analysisRect: {
          ...state.analysisRect,
          loading: false,
          error: errMsg(error, '查询框选区域时段船舶失败'),
        },
      });
    }
  }

  function setAnalysisRectBbox(bbox: [number, number, number, number]) {
    const loLon = Math.min(bbox[0], bbox[2]);
    const hiLon = Math.max(bbox[0], bbox[2]);
    const loLat = Math.min(bbox[1], bbox[3]);
    const hiLat = Math.max(bbox[1], bbox[3]);
    if (hiLon - loLon < 0.005 || hiLat - loLat < 0.005) {
      patch({ clickMode: 'inspect', draftRectCorner: null, toast: '框选区域过小，请拉大范围重试' });
      return;
    }
    const cleanBbox: [number, number, number, number] = [
      Number(loLon.toFixed(4)),
      Number(loLat.toFixed(4)),
      Number(hiLon.toFixed(4)),
      Number(hiLat.toFixed(4)),
    ];
    const nextRect = makeEmptyAnalysisRect('rectangle', cleanBbox);
    patch({
      analysisRect: nextRect,
      clickMode: 'inspect',
      draftRectCorner: null,
      activePanel: 'area',
      areaSubTab: 'custom',
      mapContext: {
        type: 'ais_area',
        label: `框选海域 (${loLat.toFixed(2)}°N~${hiLat.toFixed(2)}°N, ${loLon.toFixed(2)}°E~${hiLon.toFixed(2)}°E)`,
        payload: {
          shape: 'rectangle',
          bbox: cleanBbox,
          at_time: state.aisAtTime,
          time_window: { start: state.aisWindowStart, end: state.aisWindowEnd },
          filters: state.aisFilters,
        },
      },
      toast: '已固定海域分析矩形框（地图平移不会改变选区）',
    });
    refreshAreaSelectionViews();
  }

  // ===== C08: 保存 / 复载 / 删除常用研究海域 =====
  function saveCurrentStudyArea(rawName: string) {
    const rect = state.analysisRect;
    if (!rect) {
      patch({ toast: '请先在海图划定矩形、圆形或多边形研究海域' });
      return;
    }
    const name = rawName.trim().slice(0, 32) || `研究海域 ${state.savedStudyAreas.length + 1}`;
    const area: SavedStudyArea = {
      id: `area_${Date.now().toString(36)}`,
      name,
      shape: rect.shape,
      bbox: [...rect.bbox] as [number, number, number, number],
      ...(rect.polygon ? { polygon: rect.polygon.map((p) => [p[0], p[1]] as [number, number]) } : {}),
      ...(rect.circle ? { circle: { ...rect.circle } } : {}),
      createdAt: new Date().toISOString().slice(0, 19).replace('T', ' '),
    };
    const next = [area, ...state.savedStudyAreas].slice(0, 30);
    saveSavedStudyAreas(next);
    patch({ savedStudyAreas: next, toast: `已保存研究海域「${name}」` });
  }

  function loadSavedStudyArea(id: string) {
    const found = state.savedStudyAreas.find((a) => a.id === id);
    if (!found) return;
    const nextRect = makeEmptyAnalysisRect(found.shape, [...found.bbox] as [number, number, number, number], {
      polygon: found.polygon?.map((p) => [p[0], p[1]] as [number, number]),
      circle: found.circle ? { ...found.circle } : undefined,
    });
    patch({
      mode: 'ais',
      activePanel: 'area',
      areaSubTab: 'custom',
      analysisRect: nextRect,
      flyTo: nextFly({ bounds: found.bbox }),
      toast: `已载入已保存研究海域「${found.name}」`,
    });
    refreshAreaSelectionViews();
  }

  function deleteSavedStudyArea(id: string) {
    const next = state.savedStudyAreas.filter((a) => a.id !== id);
    saveSavedStudyAreas(next);
    patch({ savedStudyAreas: next, toast: '已删除保存的研究海域' });
  }

  // ===== C01-C06: 固定网格空间统计（密度/活动船时/航行距离/时间加权平均航速/船型）与网格点击下钻 =====
  function buildSpatialQueryParams(opts?: {
    metric?: SpatialGridMetric;
    cellDeg?: number;
    scope?: SpatialGridScope;
  }): URLSearchParams {
    const metric = opts?.metric ?? state.spatialGridMetric;
    const cellDeg = opts?.cellDeg ?? state.spatialGridCellDeg;
    const scope = opts?.scope ?? state.spatialGridScope;

    const qs = new URLSearchParams({
      cell_deg: String(cellDeg),
      metric,
      gap_minutes: String(state.aisGapMinutes),
    });
    if (state.aisWindowStart) qs.set('start_time', state.aisWindowStart);
    if (state.aisWindowEnd) qs.set('end_time', state.aisWindowEnd);

    if (scope === 'area' && state.analysisRect) {
      appendAreaGeometryParams(state.analysisRect, qs);
    } else if (scope === 'viewport' && state.currentViewport?.bbox) {
      const [loLon, loLat, hiLon, hiLat] = state.currentViewport.bbox;
      qs.set('min_lon', loLon.toFixed(4));
      qs.set('min_lat', loLat.toFixed(4));
      qs.set('max_lon', hiLon.toFixed(4));
      qs.set('max_lat', hiLat.toFixed(4));
    }

    appendBasicAisFilters(state.aisFilters, qs);
    return qs;
  }

  async function fetchSpatialGrid(opts?: {
    metric?: SpatialGridMetric;
    cellDeg?: number;
    scope?: SpatialGridScope;
    silent?: boolean;
  }) {
    const metric = opts?.metric ?? state.spatialGridMetric;
    const cellDeg = opts?.cellDeg ?? state.spatialGridCellDeg;
    const scope = opts?.scope ?? state.spatialGridScope;
    if (scope === 'area' && !state.analysisRect) {
      patch({ toast: '请先在“自定义区域”中绘制或载入研究海域，再按当前研究区统计网格' });
      return;
    }

    if (spatialGridAbort) spatialGridAbort.abort();
    const controller = new AbortController();
    spatialGridAbort = controller;
    const seq = ++spatialGridSeq;

    patch({
      spatialGridVisible: true,
      deltaLayerVisible: false,
      spatialGridMetric: metric,
      spatialGridCellDeg: cellDeg,
      spatialGridScope: scope,
      spatialGridLoading: !opts?.silent,
      spatialGridError: '',
      ...(opts?.cellDeg !== undefined || opts?.scope !== undefined
        ? { selectedGridCell: null, gridCellDetail: null, gridCellError: '' }
        : {}),
    });

    const qs = buildSpatialQueryParams({ metric, cellDeg, scope });
    try {
      const res = await apiGet<SpatialGridResponse>(`/api/vts/spatial/grid?${qs.toString()}`, {
        signal: controller.signal,
        timeoutMs: 45000,
      });
      if (seq !== spatialGridSeq) return;
      patch({
        spatialGridData: res,
        spatialGridLoading: false,
        spatialGridError: '',
        lastExecutedAnalysisKind: 'grid',
      });
      // 若此前选中了某个网格且步长未变，同步刷新明细
      if (state.selectedGridCell && opts?.cellDeg === undefined && opts?.scope === undefined) {
        void selectSpatialGridCell(state.selectedGridCell.gx, state.selectedGridCell.gy, 1, { silent: true, openPanel: false });
      }
    } catch (error) {
      if (isAbortError(error) || seq !== spatialGridSeq) return;
      patch({
        spatialGridLoading: false,
        spatialGridError: errMsg(error, '计算空间密度网格失败'),
      });
    }
  }

  function setSpatialGridVisible(visible: boolean) {
    if (!visible) {
      if (spatialGridAbort) spatialGridAbort.abort();
      patch({
        spatialGridVisible: false,
        selectedGridCell: null,
        gridCellDetail: null,
        gridCellError: '',
      });
      return;
    }
    patch({ spatialGridVisible: true });
    void fetchSpatialGrid();
  }

  function setSpatialGridMetric(metric: SpatialGridMetric) {
    patch({ spatialGridMetric: metric });
    if (state.spatialGridVisible) void fetchSpatialGrid({ metric });
  }

  function setSpatialGridCellDeg(cellDeg: number) {
    patch({ spatialGridCellDeg: cellDeg, selectedGridCell: null, gridCellDetail: null });
    if (state.spatialGridVisible) void fetchSpatialGrid({ cellDeg });
  }

  function setSpatialGridScope(scope: SpatialGridScope) {
    if (scope === 'area' && !state.analysisRect) {
      patch({ toast: '请先绘制或载入自定义研究海域，再切换为「仅当前研究区」范围' });
      return;
    }
    patch({ spatialGridScope: scope, selectedGridCell: null, gridCellDetail: null });
    if (state.spatialGridVisible) void fetchSpatialGrid({ scope });
  }

  async function selectSpatialGridCell(
    gx: number,
    gy: number,
    page = 1,
    opts?: { silent?: boolean; openPanel?: boolean; flyToCell?: boolean },
  ) {
    if (gridCellAbort) gridCellAbort.abort();
    const controller = new AbortController();
    gridCellAbort = controller;
    const seq = ++gridCellSeq;

    patch({
      selectedGridCell: { gx, gy },
      gridCellLoading: !opts?.silent,
      gridCellError: '',
      ...(opts?.openPanel !== false ? { activePanel: 'area', areaSubTab: 'grid', mode: 'ais' } : {}),
    });

    const qs = buildSpatialQueryParams();
    qs.delete('metric');
    qs.set('gx', String(gx));
    qs.set('gy', String(gy));
    qs.set('page', String(page));
    qs.set('page_size', '20');

    try {
      const res = await apiGet<SpatialGridCellDetailResponse>(`/api/vts/spatial/grid/cell?${qs.toString()}`, {
        signal: controller.signal,
        timeoutMs: 30000,
      });
      if (seq !== gridCellSeq) return;
      patch({
        gridCellDetail: res,
        gridCellLoading: false,
        gridCellError: '',
        ...(opts?.flyToCell && res.cell?.bbox ? { flyTo: nextFly({ bounds: res.cell.bbox }) } : {}),
      });
    } catch (error) {
      if (isAbortError(error) || seq !== gridCellSeq) return;
      patch({
        gridCellLoading: false,
        gridCellError: errMsg(error, '加载网格船舶明细失败'),
      });
    }
  }

  function clearSelectedGridCell() {
    patch({ selectedGridCell: null, gridCellDetail: null, gridCellError: '' });
  }

  // ===== C12: 区域交通时间趋势（按小时 / 按天，明确区分 no_data 与真实零值） =====
  async function fetchAreaTrend(opts?: {
    bucket?: 'hour' | 'day';
    openTray?: boolean;
    silent?: boolean;
  }) {
    const bucket = opts?.bucket ?? state.areaTrendBucket;
    if (areaTrendAbort) areaTrendAbort.abort();
    const controller = new AbortController();
    areaTrendAbort = controller;
    const seq = ++areaTrendSeq;

    patch({
      areaTrendBucket: bucket,
      areaTrendLoading: !opts?.silent,
      areaTrendError: '',
      ...(opts?.openTray !== false ? { bottomTrayOpen: true, bottomTrayTab: 'trend' } : {}),
    });

    const qs = new URLSearchParams({
      bucket,
      gap_minutes: String(state.aisGapMinutes),
    });
    if (state.aisWindowStart) qs.set('start_time', state.aisWindowStart);
    if (state.aisWindowEnd) qs.set('end_time', state.aisWindowEnd);
    if (state.analysisRect) appendAreaGeometryParams(state.analysisRect, qs);
    appendBasicAisFilters(state.aisFilters, qs);

    try {
      const res = await apiGet<AreaTrendResponse>(`/api/vts/spatial/area/trend?${qs.toString()}`, {
        signal: controller.signal,
        timeoutMs: 65000,
      });
      if (seq !== areaTrendSeq) return;
      patch({
        areaTrendData: res,
        areaTrendLoading: false,
        areaTrendError: '',
        ...(opts?.openTray !== false ? { bottomTrayOpen: true, bottomTrayTab: 'trend' } : {}),
      });
    } catch (error) {
      if (isAbortError(error) || seq !== areaTrendSeq) return;
      patch({
        areaTrendLoading: false,
        areaTrendError: errMsg(error, '加载区域时间趋势失败'),
      });
    }
  }

  function setAreaTrendBucket(bucket: 'hour' | 'day') {
    const sMs = parseUtcMs(state.aisWindowStart);
    const eMs = parseUtcMs(state.aisWindowEnd);
    const spanH = sMs != null && eMs != null ? (eMs - sMs) / 3600_000 : 24;

    if (bucket === 'day' && spanH <= 48) {
      // 当前只有 1~2 天时切换到“按天”，自动扩展至近 7 天，避免仅出现 1~2 根柱子
      const anchor = state.aisAtTime || state.aisMeta?.time_range?.max_time || '';
      if (anchor) {
        const { start, end } = computeWindowAround(anchor, '7d');
        invalidateVesselCompare();
        patch({
          aisWindowPreset: '7d',
          aisWindowStart: start,
          aisWindowEnd: end,
          aisPlaybackPlaying: false,
          areaTrendBucket: 'day',
          toast: '已自动扩展至近 7 天以展示按天趋势',
        });
        refreshPeriodLinkedViews({ start, end, includePeriodTyphoonScreen: true });
        return;
      }
    }
    if (bucket === 'hour' && spanH > 24 * 7) {
      // 超过 7 天时切回“按小时”自动收窄到近 3 天，避免柱体过密且查询缓慢
      const anchor = state.aisAtTime || state.aisMeta?.time_range?.max_time || '';
      if (anchor) {
        const { start, end } = computeWindowAround(anchor, '72h');
        invalidateVesselCompare();
        patch({
          aisWindowPreset: '72h',
          aisWindowStart: start,
          aisWindowEnd: end,
          aisPlaybackPlaying: false,
          areaTrendBucket: 'hour',
          toast: '已切换为近 3 天按小时明细，避免柱体过密',
        });
        refreshPeriodLinkedViews({ start, end, includePeriodTyphoonScreen: true });
        return;
      }
    }
    void fetchAreaTrend({ bucket, openTray: true });
  }

  function setAreaTrendRange(preset: TrackWindowPreset) {
    const anchor = state.aisAtTime || state.aisMeta?.time_range?.max_time || '';
    if (!anchor) return;
    const { start, end } = computeWindowAround(anchor, preset);
    const autoBucket: 'hour' | 'day' =
      preset === '7d' || preset === '15d' || preset === '30d' || preset === 'all' ? 'day' : 'hour';
    invalidateVesselCompare();
    patch({
      aisWindowPreset: preset,
      aisWindowStart: start,
      aisWindowEnd: end,
      aisPlaybackPlaying: false,
      areaTrendBucket: autoBucket,
    });
    refreshPeriodLinkedViews({ start, end, includePeriodTyphoonScreen: true });
  }

  // ===== Round 3B C10-C11: 区域进出统计与停留分析 =====
  async function fetchAreaFlowDwell(opts?: {
    page?: number;
    sortBy?: 'dwell_desc' | 'inside_desc' | 'entries_desc';
    dwellSpeedKn?: number;
    minDwellMinutes?: number;
    silent?: boolean;
  }) {
    const rect = state.analysisRect;
    if (!rect) {
      patch({ toast: '请先绘制或载入一个研究海域，再计算区域进出与停留分析' });
      return;
    }
    if (flowDwellAbort) flowDwellAbort.abort();
    const controller = new AbortController();
    flowDwellAbort = controller;
    const seq = ++flowDwellSeq;

    const sortBy = opts?.sortBy ?? state.areaFlowSortBy;
    const dwellSpeedKn = opts?.dwellSpeedKn ?? state.areaDwellSpeedKn;
    const minDwellMinutes = opts?.minDwellMinutes ?? state.areaMinDwellMinutes;
    const page = Math.max(1, opts?.page ?? 1);

    patch({
      areaFlowSortBy: sortBy,
      areaDwellSpeedKn: dwellSpeedKn,
      areaMinDwellMinutes: minDwellMinutes,
      areaFlowDwellLoading: !opts?.silent,
      areaFlowDwellError: '',
    });

    const qs = new URLSearchParams({
      gap_minutes: String(state.aisGapMinutes),
      dwell_speed_kn: String(dwellSpeedKn),
      min_dwell_minutes: String(minDwellMinutes),
      sort_by: sortBy,
      page: String(page),
      page_size: '15',
    });
    appendAreaGeometryParams(rect, qs);
    if (state.aisWindowStart) qs.set('start_time', state.aisWindowStart);
    if (state.aisWindowEnd) qs.set('end_time', state.aisWindowEnd);
    appendBasicAisFilters(state.aisFilters, qs);

    try {
      const res = await apiGet<AreaFlowDwellResponse>(`/api/vts/spatial/area/flow-dwell?${qs.toString()}`, {
        signal: controller.signal,
        timeoutMs: 45000,
      });
      if (seq !== flowDwellSeq) return;
      patch({
        areaFlowDwell: res,
        areaFlowDwellLoading: false,
        areaFlowDwellError: '',
        lastExecutedAnalysisKind: 'area',
      });
    } catch (error) {
      if (isAbortError(error) || seq !== flowDwellSeq) return;
      patch({
        areaFlowDwellLoading: false,
        areaFlowDwellError: errMsg(error, '计算区域进出与停留分析失败'),
      });
    }
  }

  /** C20: 按同一快照分页取齐全部进出船舶或全部停留船舶后导出完整 CSV，避免单页或 30 条截断漏船 */
  async function exportAreaFlowDwell(scope: FlowDwellExportScope = 'all') {
    const rect = state.analysisRect;
    const current = state.areaFlowDwell;
    if (!rect || !current) {
      patch({ toast: '请先计算区域进出与停留分析后再导出 CSV' });
      return;
    }

    const expectedTotal =
      scope === 'dwelling' ? current.dwell_summary.dwelling_vessel_count : current.flow_summary.total_vessels;
    if (expectedTotal === 0) {
      const count = exportFlowDwellCsv(current, scope, []);
      patch({ toast: `已导出空 CSV（当前范围内共 ${count} 艘）` });
      return;
    }

    const makeQs = (page: number) => {
      const qs = new URLSearchParams({
        gap_minutes: String(state.aisGapMinutes),
        dwell_speed_kn: String(state.areaDwellSpeedKn),
        min_dwell_minutes: String(state.areaMinDwellMinutes),
        sort_by: state.areaFlowSortBy,
        scope,
        page: String(page),
        page_size: '200',
      });
      appendAreaGeometryParams(rect, qs);
      if (state.aisWindowStart) qs.set('start_time', state.aisWindowStart);
      if (state.aisWindowEnd) qs.set('end_time', state.aisWindowEnd);
      appendBasicAisFilters(state.aisFilters, qs);
      return qs;
    };

    try {
      const first = await apiGet<AreaFlowDwellResponse>(
        `/api/vts/spatial/area/flow-dwell?${makeQs(1).toString()}`,
        { timeoutMs: 45000 },
      );
      const collected: AreaFlowDwellVessel[] = [...(first.vessels || [])];
      const totalPages = Math.max(1, first.total_pages || 1);
      for (let p = 2; p <= totalPages; p++) {
        const nextPage = await apiGet<AreaFlowDwellResponse>(
          `/api/vts/spatial/area/flow-dwell?${makeQs(p).toString()}`,
          { timeoutMs: 45000 },
        );
        collected.push(...(nextPage.vessels || []));
      }
      const exported = exportFlowDwellCsv(first, scope, collected);
      patch({
        toast: `已导出${scope === 'dwelling' ? '全部停留船舶' : '全部进出船舶'} CSV（去重共 ${exported} 艘）`,
      });
    } catch (error) {
      patch({ toast: errMsg(error, '导出进出停留 CSV 失败') });
    }
  }

  // ===== Round 3B C13: 一键生成自定义区域分析报告 =====
  async function generateAreaReport(areaNameOverride?: string) {
    const rect = state.analysisRect;
    const seq = ++areaReportSeq;
    const areaName =
      areaNameOverride?.trim() ||
      (rect
        ? rect.shape === 'circle'
          ? `圆形研究区 (R=${rect.circle?.radius_nm}nm)`
          : rect.shape === 'polygon'
            ? `多边形研究区 (${rect.polygon?.length || 0}顶点)`
            : '矩形研究海域'
        : '全 AIS 覆盖海域');

    patch({
      areaReportLoading: true,
      areaReportError: '',
      areaReportModalOpen: true,
    });

    const qs = new URLSearchParams({
      area_name: areaName,
      gap_minutes: String(state.aisGapMinutes),
      dwell_speed_kn: String(state.areaDwellSpeedKn),
      min_dwell_minutes: String(state.areaMinDwellMinutes),
      cell_deg: String(state.spatialGridCellDeg),
    });
    if (rect) appendAreaGeometryParams(rect, qs);
    if (state.aisWindowStart) qs.set('start_time', state.aisWindowStart);
    if (state.aisWindowEnd) qs.set('end_time', state.aisWindowEnd);
    appendBasicAisFilters(state.aisFilters, qs);

    try {
      const res = await apiGet<AreaReportResponse>(`/api/vts/spatial/area/report?${qs.toString()}`, {
        timeoutMs: 60000,
      });
      if (seq !== areaReportSeq) return;
      patch({
        areaReport: res,
        areaReportLoading: false,
        areaReportError: '',
        areaReportModalOpen: true,
      });
    } catch (error) {
      if (seq !== areaReportSeq) return;
      patch({
        areaReportLoading: false,
        areaReportError: errMsg(error, '生成区域分析报告失败'),
      });
    }
  }

  function closeAreaReportModal() {
    patch({ areaReportModalOpen: false });
  }

  // ===== Round 3B C14-C18: 双时段 / 双区域 / 台风前后时空对比与密度变化热力图 =====
  function buildCompareGeoBody(useCurrentArea: boolean): Record<string, unknown> {
    const body: Record<string, unknown> = {
      gap_minutes: state.aisGapMinutes,
      ...basicAisFilterBody(state.aisFilters),
    };
    if (useCurrentArea && state.analysisRect) {
      const r = state.analysisRect;
      body.bbox = r.bbox;
      if (r.shape === 'polygon' && r.polygon && r.polygon.length >= 3) {
        body.polygon = r.polygon.map(([lat, lon]) => [lon, lat]);
      } else if (r.shape === 'circle' && r.circle) {
        body.circle = [r.circle.lon, r.circle.lat, r.circle.radius_nm];
      }
    }
    return body;
  }

  function setCompareKind(compareKind: SpatialCompareKind) {
    patch({ compareKind, compareError: '' });
    if (compareKind === 'typhoon' && state.typhoons.length === 0) {
      void loadTyphoons();
    }
  }

  function setCompareMetric(compareMetric: SpatialGridMetric) {
    patch({ compareMetric });
  }

  function setCompareCellDeg(compareCellDeg: number) {
    patch({ compareCellDeg });
  }

  function setDeltaLayerVisible(visible: boolean) {
    patch({
      deltaLayerVisible: visible,
      ...(visible ? { spatialGridVisible: false } : {}),
    });
  }

  function setTyphoonCompareDiffView(typhoonCompareDiffView: 'during' | 'after') {
    const ty = state.typhoonCompareData;
    const targetDiff = typhoonCompareDiffView === 'after' ? ty?.after_vs_before : ty?.during_vs_before;
    const canShowDelta = Boolean(targetDiff && targetDiff.comparable !== false && targetDiff.delta_cells.length > 0);
    patch({
      typhoonCompareDiffView,
      ...(targetDiff && targetDiff.comparable === false ? { deltaLayerVisible: false } : {}),
      ...(canShowDelta && !state.spatialGridVisible ? { deltaLayerVisible: true } : {}),
    });
  }

  async function runPeriodCompare(params: {
    startA: string;
    endA: string;
    startB: string;
    endB: string;
    labelA?: string;
    labelB?: string;
    useCurrentArea?: boolean;
    metric?: SpatialGridMetric;
    cellDeg?: number;
  }) {
    const seq = ++compareSeq;
    const metric = params.metric ?? state.compareMetric;
    const cellDeg = params.cellDeg ?? state.compareCellDeg;
    patch({
      compareKind: 'periods',
      compareMetric: metric,
      compareCellDeg: cellDeg,
      compareLoading: true,
      compareError: '',
    });
    try {
      const res = await api<PeriodCompareResponse>(
        '/api/vts/spatial/compare/periods',
        {
          start_a: params.startA,
          end_a: params.endA,
          start_b: params.startB,
          end_b: params.endB,
          label_a: params.labelA || '基期 A',
          label_b: params.labelB || '对比期 B',
          cell_deg: cellDeg,
          metric,
          ...buildCompareGeoBody(Boolean(params.useCurrentArea)),
        },
        { timeoutMs: 60000 },
      );
      if (seq !== compareSeq) return;
      const isComparable = res.comparable !== false;
      patch({
        periodCompareData: res,
        compareLoading: false,
        compareError: '',
        lastExecutedAnalysisKind: 'compare_periods',
        deltaLayerVisible: isComparable,
        spatialGridVisible: false,
        toast: isComparable
          ? `已完成双时段对比：${res.delta_stats.increased_cells} 格增加 / ${res.delta_stats.decreased_cells} 格减少`
          : res.incomparable_reason || '所选时段超出覆盖范围，不具备可比性',
      });
    } catch (error) {
      if (seq !== compareSeq) return;
      patch({
        compareLoading: false,
        compareError: errMsg(error, '双时段对比计算失败'),
      });
    }
  }

  async function runAreaCompare(params: {
    areaA: SavedAreaGeometrySpec;
    areaB: SavedAreaGeometrySpec;
    startTime?: string | null;
    endTime?: string | null;
    cellDeg?: number;
    dwellSpeedKn?: number;
    minDwellMinutes?: number;
    gapMinutes?: number;
  }) {
    const seq = ++compareSeq;
    const cellDeg = params.cellDeg ?? state.compareCellDeg;
    const dwellSpeedKn = params.dwellSpeedKn ?? state.areaDwellSpeedKn;
    const minDwellMinutes = params.minDwellMinutes ?? state.areaMinDwellMinutes;
    const gapMinutes = params.gapMinutes ?? state.aisGapMinutes;
    const startTime = params.startTime !== undefined ? params.startTime : state.aisWindowStart || null;
    const endTime = params.endTime !== undefined ? params.endTime : state.aisWindowEnd || null;

    const cloneAreaSpec = (a: SavedAreaGeometrySpec): SavedAreaGeometrySpec => ({
      name: a.name,
      ...(a.bbox ? { bbox: [...a.bbox] as [number, number, number, number] } : {}),
      ...(a.polygon && a.polygon.length >= 3
        ? { polygon: a.polygon.map((p) => [p[0], p[1]] as [number, number]) }
        : {}),
      ...(a.circle ? { circle: { ...a.circle } } : {}),
    });
    const savedSpec = {
      areaA: cloneAreaSpec(params.areaA),
      areaB: cloneAreaSpec(params.areaB),
      cellDeg,
      dwellSpeedKn,
      minDwellMinutes,
    };

    patch({
      compareKind: 'areas',
      compareCellDeg: cellDeg,
      areaDwellSpeedKn: dwellSpeedKn,
      areaMinDwellMinutes: minDwellMinutes,
      compareLoading: true,
      compareError: '',
      deltaLayerVisible: false,
      lastAreaCompareSpec: savedSpec,
    });

    const toSpec = (a: SavedAreaGeometrySpec) => ({
      name: a.name,
      ...(a.bbox ? { bbox: a.bbox } : {}),
      ...(a.polygon && a.polygon.length >= 3 ? { polygon: a.polygon.map(([lat, lon]) => [lon, lat]) } : {}),
      ...(a.circle ? { circle: [a.circle.lon, a.circle.lat, a.circle.radius_nm] } : {}),
    });

    try {
      const res = await api<AreaCompareResponse>(
        '/api/vts/spatial/compare/areas',
        {
          area_a: toSpec(params.areaA),
          area_b: toSpec(params.areaB),
          start_time: startTime,
          end_time: endTime,
          cell_deg: cellDeg,
          gap_minutes: gapMinutes,
          dwell_speed_kn: dwellSpeedKn,
          min_dwell_minutes: minDwellMinutes,
          ...basicAisFilterBody(state.aisFilters),
        },
        { timeoutMs: 60000 },
      );
      if (seq !== compareSeq) return;
      const isComparable = res.comparable !== false;
      patch({
        areaCompareData: res,
        compareLoading: false,
        compareError: '',
        lastExecutedAnalysisKind: 'compare_areas',
        lastAreaCompareSpec: savedSpec,
        toast: isComparable
          ? `已完成「${res.area_a.name}」与「${res.area_b.name}」双区域交通对比`
          : res.incomparable_reason || '所选区域超出覆盖范围，不具备可比性',
      });
    } catch (error) {
      if (seq !== compareSeq) return;
      patch({
        compareLoading: false,
        compareError: errMsg(error, '双区域对比计算失败'),
      });
    }
  }

  async function runTyphoonCompare(params: {
    storm: string;
    stageHours?: number;
    impactMode?: 'r34' | 'radius' | 'custom';
    impactRadiusNm?: number;
    bufferHours?: number;
    beforeStart?: string;
    beforeEnd?: string;
    duringStart?: string;
    duringEnd?: string;
    afterStart?: string;
    afterEnd?: string;
    useCurrentArea?: boolean;
    metric?: SpatialGridMetric;
    cellDeg?: number;
  }) {
    const seq = ++compareSeq;
    const metric = params.metric ?? state.compareMetric;
    const cellDeg = params.cellDeg ?? state.compareCellDeg;
    patch({
      compareKind: 'typhoon',
      compareMetric: metric,
      compareCellDeg: cellDeg,
      compareLoading: true,
      compareError: '',
    });
    try {
      const body: Record<string, unknown> = {
        storm: params.storm,
        stage_hours: params.stageHours ?? 48,
        impact_mode: params.impactMode ?? 'r34',
        impact_radius_nm: params.impactRadiusNm ?? 200,
        buffer_hours: params.bufferHours ?? 0,
        cell_deg: cellDeg,
        metric,
        ...buildCompareGeoBody(Boolean(params.useCurrentArea)),
      };
      if (
        params.beforeStart &&
        params.beforeEnd &&
        params.duringStart &&
        params.duringEnd &&
        params.afterStart &&
        params.afterEnd
      ) {
        body.before_start = params.beforeStart;
        body.before_end = params.beforeEnd;
        body.during_start = params.duringStart;
        body.during_end = params.duringEnd;
        body.after_start = params.afterStart;
        body.after_end = params.afterEnd;
      }
      const res = await api<TyphoonCompareResponse>('/api/vts/spatial/compare/typhoon', body, { timeoutMs: 60000 });
      if (seq !== compareSeq) return;
      const duringComparable = res.status === 'ok' && res.during_vs_before?.comparable !== false;
      patch({
        typhoonCompareData: res,
        compareLoading: false,
        compareError: '',
        typhoonCompareDiffView: 'during',
        lastExecutedAnalysisKind: 'compare_typhoon',
        deltaLayerVisible: duringComparable,
        ...(duringComparable ? { spatialGridVisible: false } : {}),
        toast:
          res.status === 'ok'
            ? duringComparable
              ? `已完成台风 ${res.storm.name} 前/中/后交通对比并叠加密度变化图`
              : res.during_vs_before?.incomparable_reason || `台风 ${res.storm.name} 当前阶段不具备可比性`
            : res.message || '该台风与本地 AIS 无覆盖交集',
      });
    } catch (error) {
      if (seq !== compareSeq) return;
      patch({
        compareLoading: false,
        compareError: errMsg(error, '台风前后交通对比失败'),
      });
    }
  }

  function clearCompareResults() {
    patch({
      deltaLayerVisible: false,
      periodCompareData: null,
      areaCompareData: null,
      typhoonCompareData: null,
      lastAreaCompareSpec: null,
      compareError: '',
    });
  }

  // ===== Round 3B C19: 分析方案与查询条件持久化保存与一键复现 =====
  function saveCurrentAnalysis(rawName: string) {
    let kind: SavedAnalysisSnapshot['kind'] = 'area';
    let summary = '';

    const resolveCompareKind = (): SavedAnalysisSnapshot['kind'] | null => {
      if (state.compareKind === 'areas' && (state.areaCompareData || state.lastAreaCompareSpec)) return 'compare_areas';
      if (state.compareKind === 'typhoon' && state.typhoonCompareData) return 'compare_typhoon';
      if (state.compareKind === 'periods' && state.periodCompareData) return 'compare_periods';
      if (state.areaCompareData || state.lastAreaCompareSpec) return 'compare_areas';
      if (state.typhoonCompareData) return 'compare_typhoon';
      if (state.periodCompareData) return 'compare_periods';
      return null;
    };

    if (state.areaSubTab === 'grid') {
      kind = 'grid';
    } else if (state.areaSubTab === 'compare') {
      kind = resolveCompareKind() || (state.spatialGridVisible ? 'grid' : 'area');
    } else if (state.areaSubTab === 'saved') {
      kind =
        state.lastExecutedAnalysisKind ||
        resolveCompareKind() ||
        (state.spatialGridVisible ? 'grid' : 'area');
    } else if (state.spatialGridVisible) {
      kind = 'grid';
    } else if (state.deltaLayerVisible) {
      kind = resolveCompareKind() || 'area';
    } else {
      kind = 'area';
    }

    if (kind === 'grid') {
      summary = `空间网格 ${state.spatialGridMetric} (${state.spatialGridCellDeg}°) · ${state.aisWindowStart.slice(5, 16)}~${state.aisWindowEnd.slice(5, 16)}`;
    } else if (kind === 'compare_typhoon' && state.typhoonCompareData) {
      summary = `台风 ${state.typhoonCompareData.storm.name} 前/中/后对比 (${state.compareCellDeg}°)`;
    } else if (kind === 'compare_areas') {
      const nameA = state.lastAreaCompareSpec?.areaA.name || state.areaCompareData?.area_a.name || '区域 A';
      const nameB = state.lastAreaCompareSpec?.areaB.name || state.areaCompareData?.area_b.name || '区域 B';
      summary = `双区域对比：${nameA} vs ${nameB}`;
    } else if (kind === 'compare_periods' && state.periodCompareData) {
      summary = `双时段对比：${state.periodCompareData.period_a.time_window.start_time.slice(5, 10)} vs ${state.periodCompareData.period_b.time_window.start_time.slice(5, 10)}`;
    } else {
      summary = `区域分析 · ${state.aisWindowStart.slice(5, 16)}~${state.aisWindowEnd.slice(5, 16)}`;
    }

    const buildSavedAreaSpec = (): SavedAnalysisSnapshot['compareAreas'] => {
      if (state.lastAreaCompareSpec) {
        return {
          areaA: {
            ...state.lastAreaCompareSpec.areaA,
            ...(state.lastAreaCompareSpec.areaA.bbox
              ? { bbox: [...state.lastAreaCompareSpec.areaA.bbox] as [number, number, number, number] }
              : {}),
            ...(state.lastAreaCompareSpec.areaA.polygon
              ? { polygon: state.lastAreaCompareSpec.areaA.polygon.map((p) => [p[0], p[1]] as [number, number]) }
              : {}),
            ...(state.lastAreaCompareSpec.areaA.circle ? { circle: { ...state.lastAreaCompareSpec.areaA.circle } } : {}),
          },
          areaB: {
            ...state.lastAreaCompareSpec.areaB,
            ...(state.lastAreaCompareSpec.areaB.bbox
              ? { bbox: [...state.lastAreaCompareSpec.areaB.bbox] as [number, number, number, number] }
              : {}),
            ...(state.lastAreaCompareSpec.areaB.polygon
              ? { polygon: state.lastAreaCompareSpec.areaB.polygon.map((p) => [p[0], p[1]] as [number, number]) }
              : {}),
            ...(state.lastAreaCompareSpec.areaB.circle ? { circle: { ...state.lastAreaCompareSpec.areaB.circle } } : {}),
          },
          cellDeg: state.lastAreaCompareSpec.cellDeg,
          dwellSpeedKn: state.lastAreaCompareSpec.dwellSpeedKn,
          minDwellMinutes: state.lastAreaCompareSpec.minDwellMinutes,
        };
      }
      if (state.areaCompareData) {
        return {
          areaA: {
            name: state.areaCompareData.area_a.name,
            bbox: [...state.areaCompareData.area_a.bbox] as [number, number, number, number],
          },
          areaB: {
            name: state.areaCompareData.area_b.name,
            bbox: [...state.areaCompareData.area_b.bbox] as [number, number, number, number],
          },
          cellDeg: state.compareCellDeg,
          dwellSpeedKn: state.areaDwellSpeedKn,
          minDwellMinutes: state.areaMinDwellMinutes,
        };
      }
      return undefined;
    };

    const dataVersion = state.aisMeta
      ? `${state.aisMeta.dataset}@${state.aisMeta.time_range?.min_time || ''}~${state.aisMeta.time_range?.max_time || ''}`
      : undefined;

    const name = rawName.trim().slice(0, 36) || `${summary.slice(0, 26)}`;
    const snap: SavedAnalysisSnapshot = {
      id: `ana_${Date.now().toString(36)}`,
      name,
      kind,
      savedAt: new Date().toISOString().slice(0, 19).replace('T', ' '),
      summary,
      windowStart: state.aisWindowStart,
      windowEnd: state.aisWindowEnd,
      gapMinutes: state.aisGapMinutes,
      shipTypes: [...state.aisFilters.shipTypes],
      statuses: [...state.aisFilters.statuses],
      minSpeed: state.aisFilters.minSpeed,
      maxSpeed: state.aisFilters.maxSpeed,
      gridMetric: state.spatialGridMetric,
      gridCellDeg: state.spatialGridCellDeg,
      gridScope: state.spatialGridScope,
      ...(dataVersion ? { dataVersion } : {}),
      area: state.analysisRect
        ? {
            shape: state.analysisRect.shape,
            bbox: [...state.analysisRect.bbox] as [number, number, number, number],
            ...(state.analysisRect.polygon ? { polygon: state.analysisRect.polygon.map((p) => [p[0], p[1]] as [number, number]) } : {}),
            ...(state.analysisRect.circle ? { circle: { ...state.analysisRect.circle } } : {}),
          }
        : null,
      ...(kind === 'compare_periods' && state.periodCompareData
        ? {
            comparePeriods: {
              startA: state.periodCompareData.period_a.time_window.start_time,
              endA: state.periodCompareData.period_a.time_window.end_time,
              startB: state.periodCompareData.period_b.time_window.start_time,
              endB: state.periodCompareData.period_b.time_window.end_time,
              metric: state.periodCompareData.metric,
              cellDeg: state.periodCompareData.cell_deg,
            },
          }
        : {}),
      ...(kind === 'compare_areas'
        ? (() => {
            const ca = buildSavedAreaSpec();
            return ca ? { compareAreas: ca } : {};
          })()
        : {}),
      ...(kind === 'compare_typhoon' && state.typhoonCompareData
        ? {
            compareTyphoon: {
              stormSid: state.typhoonCompareData.storm.sid,
              stormName: state.typhoonCompareData.storm.name,
              stageHours: state.typhoonCompareData.stages?.before.duration_hours || 48,
              impactMode: state.typhoonCompareData.impact_detection?.mode || 'r34',
              ...(state.typhoonCompareData.impact_detection?.impact_radius_nm != null
                ? { impactRadiusNm: state.typhoonCompareData.impact_detection.impact_radius_nm }
                : {}),
              bufferHours: state.typhoonCompareData.impact_detection?.buffer_hours ?? 0,
              ...(state.typhoonCompareData.impact_detection?.mode === 'custom' && state.typhoonCompareData.stages
                ? {
                    beforeStart: state.typhoonCompareData.stages.before.time_window.start_time,
                    beforeEnd: state.typhoonCompareData.stages.before.time_window.end_time,
                    duringStart: state.typhoonCompareData.stages.during.time_window.start_time,
                    duringEnd: state.typhoonCompareData.stages.during.time_window.end_time,
                    afterStart: state.typhoonCompareData.stages.after.time_window.start_time,
                    afterEnd: state.typhoonCompareData.stages.after.time_window.end_time,
                  }
                : {}),
              metric: state.typhoonCompareData.metric || state.compareMetric,
              cellDeg: state.typhoonCompareData.cell_deg || state.compareCellDeg,
            },
          }
        : {}),
    };
    const next = [snap, ...state.savedAnalyses].slice(0, 30);
    saveSavedAnalyses(next);
    patch({ savedAnalyses: next, toast: `已保存分析方案「${name}」` });
  }

  function restoreSavedAnalysis(id: string) {
    const snap = state.savedAnalyses.find((s) => s.id === id);
    if (!snap) return;

    const restoredRect = snap.area
      ? makeEmptyAnalysisRect(snap.area.shape, [...snap.area.bbox] as [number, number, number, number], {
          polygon: snap.area.polygon?.map((p) => [p[0], p[1]] as [number, number]),
          circle: snap.area.circle ? { ...snap.area.circle } : undefined,
        })
      : null;

    patch({
      mode: 'ais',
      activePanel: 'area',
      aisWindowPreset: 'custom',
      aisWindowStart: snap.windowStart || state.aisWindowStart,
      aisWindowEnd: snap.windowEnd || state.aisWindowEnd,
      aisGapMinutes: snap.gapMinutes || 30,
      aisFilters: {
        ...state.aisFilters,
        shipTypes: [...snap.shipTypes],
        statuses: [...snap.statuses],
        minSpeed: snap.minSpeed,
        maxSpeed: snap.maxSpeed,
      },
      analysisRect: restoredRect,
      spatialGridMetric: snap.gridMetric,
      spatialGridCellDeg: snap.gridCellDeg,
      spatialGridScope: snap.gridScope,
      deltaLayerVisible: false,
      periodCompareData: null,
      areaCompareData: null,
      typhoonCompareData: null,
      compareError: '',
      ...(restoredRect ? { flyTo: nextFly({ bounds: restoredRect.bbox }) } : {}),
      toast: `已还原分析方案「${snap.name}」，正在重新计算…`,
    });

    if (restoredRect) {
      void fetchAnalysisRectMoment(1);
      void fetchAnalysisRectPeriod(1);
    }
    if (snap.kind === 'grid') {
      patch({ areaSubTab: 'grid' });
      void fetchSpatialGrid({ metric: snap.gridMetric, cellDeg: snap.gridCellDeg, scope: snap.gridScope });
    } else if (snap.kind === 'compare_periods' && snap.comparePeriods) {
      patch({ areaSubTab: 'compare', compareKind: 'periods' });
      void runPeriodCompare({
        startA: snap.comparePeriods.startA,
        endA: snap.comparePeriods.endA,
        startB: snap.comparePeriods.startB,
        endB: snap.comparePeriods.endB,
        useCurrentArea: Boolean(restoredRect),
        metric: snap.comparePeriods.metric,
        cellDeg: snap.comparePeriods.cellDeg,
      });
    } else if (snap.kind === 'compare_areas') {
      patch({ areaSubTab: 'compare', compareKind: 'areas' });
      if (snap.compareAreas?.areaA && snap.compareAreas?.areaB) {
        void runAreaCompare({
          areaA: snap.compareAreas.areaA,
          areaB: snap.compareAreas.areaB,
          startTime: snap.windowStart || null,
          endTime: snap.windowEnd || null,
          cellDeg: snap.compareAreas.cellDeg,
          dwellSpeedKn: snap.compareAreas.dwellSpeedKn,
          minDwellMinutes: snap.compareAreas.minDwellMinutes,
          gapMinutes: snap.gapMinutes || 30,
        });
      } else {
        const msg = '该旧版双区域存档缺少区域 A/B 几何参数，请重新选择区域 A 与区域 B 后再次对比并保存';
        patch({ compareError: msg, toast: msg });
      }
    } else if (snap.kind === 'compare_typhoon' && snap.compareTyphoon) {
      patch({ areaSubTab: 'compare', compareKind: 'typhoon' });
      void runTyphoonCompare({
        storm: snap.compareTyphoon.stormSid,
        stageHours: Math.max(12, Math.min(168, Math.round(snap.compareTyphoon.stageHours))),
        impactMode: snap.compareTyphoon.impactMode || 'r34',
        impactRadiusNm: snap.compareTyphoon.impactRadiusNm,
        bufferHours: snap.compareTyphoon.bufferHours ?? 0,
        beforeStart: snap.compareTyphoon.beforeStart,
        beforeEnd: snap.compareTyphoon.beforeEnd,
        duringStart: snap.compareTyphoon.duringStart,
        duringEnd: snap.compareTyphoon.duringEnd,
        afterStart: snap.compareTyphoon.afterStart,
        afterEnd: snap.compareTyphoon.afterEnd,
        useCurrentArea: Boolean(restoredRect),
        metric: snap.compareTyphoon.metric,
        cellDeg: snap.compareTyphoon.cellDeg,
      });
    } else {
      patch({ areaSubTab: 'custom' });
      if (restoredRect) void fetchAreaFlowDwell({ page: 1 });
    }
  }

  function deleteSavedAnalysis(id: string) {
    const next = state.savedAnalyses.filter((s) => s.id !== id);
    saveSavedAnalyses(next);
    patch({ savedAnalyses: next, toast: '已删除保存的分析方案' });
  }

  function setAnalysisRectTab(tab: 'moment' | 'period') {
    if (!state.analysisRect) return;
    patch({ analysisRect: { ...state.analysisRect, tab } });
  }

  function setAnalysisRectPage(page: number) {
    if (!state.analysisRect) return;
    if (state.analysisRect.tab === 'moment') void fetchAnalysisRectMoment(page);
    else void fetchAnalysisRectPeriod(page);
  }

  function clearAnalysisRect() {
    patch({
      analysisRect: null,
      draftRectCorner: null,
      draftAnalysisPoly: [],
      clickMode:
        state.clickMode === 'draw_analysis_rect' ||
        state.clickMode === 'draw_analysis_circle' ||
        state.clickMode === 'draw_analysis_poly'
          ? 'inspect'
          : state.clickMode,
      mapContext: state.mapContext?.type === 'ais_area' ? null : state.mapContext,
    });
    if (state.spatialGridVisible && state.spatialGridScope === 'area') {
      patch({ spatialGridScope: 'all' });
      void fetchSpatialGrid({ scope: 'all', silent: true });
    }
  }

  function setShowDataCoverage(showDataCoverage: boolean) {
    patch({ showDataCoverage });
  }

  function focusDataCoverage(item: DataCoverageItem) {
    patch({
      showDataCoverage: true,
      flyTo: nextFly({ bounds: item.bbox }),
      toast: `已定位至「${item.label}」有效覆盖范围`,
    });
  }

  function openAreaPanel() {
    if (state.activePanel === 'area') return;
    setActivePanel('area');
  }

  // =========================================================================
  // 全局统一 UTC 时间轴控制（真实时间戳推进）
  // =========================================================================

  function refreshPeriodLinkedViews(opts?: {
    start?: string;
    end?: string;
    stormSid?: string;
    includeAreaPeriod?: boolean;
    includePeriodTyphoonScreen?: boolean;
    includeSpatial?: boolean;
  }) {
    if (state.selectedVesselMmsi) {
      void loadSelectedVesselTrack(state.selectedVesselMmsi, {
        startTime: opts?.start,
        endTime: opts?.end,
        openTray: false,
      });
    }
    if (state.pinnedVessels.length > 0) void refreshPinnedTracks();
    if (opts?.includeAreaPeriod !== false && state.analysisRect) {
      void fetchAnalysisRectPeriod(1);
    }
    if (opts?.includePeriodTyphoonScreen && state.typhoonVisible && state.selectedTyphoon && state.typhoonIncludeImpact) {
      if (opts.stormSid || state.typhoonScreenMode === 'period') {
        void fetchTyphoonScreening({ stormSid: opts.stormSid, page: 1, silent: true });
      }
    }
    if (state.vesselExposure) {
      void loadVesselExposure(state.vesselExposure.mmsi, {
        openTray: false,
        startTime: opts?.start,
        endTime: opts?.end,
        ...(opts?.stormSid ? { stormSid: opts.stormSid } : {}),
      });
    }
    if (opts?.includeSpatial !== false) {
      if (state.spatialGridVisible) void fetchSpatialGrid({ silent: true });
      if (state.areaTrendData || state.bottomTrayTab === 'trend') {
        void fetchAreaTrend({ openTray: false, silent: true });
      }
    }
  }

  function setAisAtTime(
    utcStr: string,
    opts?: { refreshSnapshot?: boolean; refreshDetail?: boolean; keepWindow?: boolean; silent?: boolean; unclamped?: boolean },
  ) {
    const clamped = opts?.unclamped ? utcStr : clampUtcToDataset(utcStr);
    const curStartMs = parseUtcMs(state.aisWindowStart);
    const curEndMs = parseUtcMs(state.aisWindowEnd);
    const targetMs = parseUtcMs(clamped);

    let nextStart = state.aisWindowStart;
    let nextEnd = state.aisWindowEnd;
    let windowShifted = false;
    if (!opts?.keepWindow && targetMs != null && (curStartMs == null || curEndMs == null || targetMs < curStartMs || targetMs > curEndMs)) {
      const w = computeWindowAround(clamped, state.aisWindowPreset === 'custom' ? '24h' : state.aisWindowPreset);
      nextStart = w.start;
      nextEnd = w.end;
      windowShifted = true;
    }

    patch({
      aisAtTime: clamped,
      aisWindowStart: nextStart,
      aisWindowEnd: nextEnd,
    });
    schedulePersist();

    if (opts?.refreshSnapshot !== false) {
      void fetchAisSnapshot({ page: 1, silent: opts?.silent ?? true });
      if (state.analysisRect) void fetchAnalysisRectMoment(state.analysisRect.momentPage);
      if (state.typhoonVisible && state.selectedTyphoon && state.typhoonIncludeImpact && state.typhoonScreenMode === 'moment') {
        void fetchTyphoonScreening({ page: 1, silent: true });
      }
    }
    // B05: 气象图层与全局 UTC 时间轴按整点自动联动刷新
    if (state.weatherField !== 'none' && targetMs != null) {
      const roundedHour = formatUtcString(Math.round(targetMs / 3600_000) * 3600_000).slice(0, 13);
      if (roundedHour !== lastWeatherHourKey) {
        lastWeatherHourKey = roundedHour;
        void fetchWeatherField({ atTime: clamped, silent: true });
      }
    }
    if (opts?.refreshDetail && state.selectedVesselMmsi) {
      void selectVessel(state.selectedVesselMmsi, { keepReturnContext: true, openPanel: false });
    }
    if (windowShifted) {
      invalidateVesselCompare();
      refreshPeriodLinkedViews();
    }
  }

  function setAisWindowPreset(preset: TrackWindowPreset) {
    if (preset === 'custom') {
      patch({ aisWindowPreset: 'custom' });
      return;
    }
    const anchor = state.aisAtTime || state.aisMeta?.time_range?.max_time || '';
    if (!anchor) return;
    const { start, end } = computeWindowAround(anchor, preset);
    invalidateVesselCompare();
    patch({
      aisWindowPreset: preset,
      aisWindowStart: start,
      aisWindowEnd: end,
      aisPlaybackPlaying: false,
    });
    refreshPeriodLinkedViews({ start, end, includePeriodTyphoonScreen: true });
  }

  function setAisCustomWindow(startUtc: string, endUtc: string) {
    const sMs = parseUtcMs(startUtc);
    const eMs = parseUtcMs(endUtc);
    if (sMs == null || eMs == null || sMs >= eMs) {
      patch({ toast: '自定义 UTC 时间范围无效（开始时间必须早于结束时间）' });
      return;
    }
    const start = clampUtcToDataset(formatUtcString(sMs));
    const end = clampUtcToDataset(formatUtcString(eMs));
    const curMs = parseUtcMs(state.aisAtTime);
    const nextAt = curMs != null && curMs >= sMs && curMs <= eMs ? state.aisAtTime : end;
    const nextAtMs = parseUtcMs(nextAt);
    const spanH = (eMs - sMs) / 3600_000;
    const autoBucket: 'hour' | 'day' = spanH > 72 ? 'day' : 'hour';
    invalidateVesselCompare();
    patch({
      aisWindowPreset: 'custom',
      aisWindowStart: start,
      aisWindowEnd: end,
      aisAtTime: nextAt,
      aisPlaybackPlaying: false,
      areaTrendBucket: autoBucket,
    });
    schedulePersist();
    void fetchAisSnapshot({ page: 1 });
    if (state.weatherField !== 'none' && nextAtMs != null) {
      lastWeatherHourKey = formatUtcString(Math.round(nextAtMs / 3600_000) * 3600_000).slice(0, 13);
      void fetchWeatherField({ atTime: nextAt, silent: false });
    }
    if (state.selectedVesselMmsi) {
      void selectVessel(state.selectedVesselMmsi, { keepReturnContext: true, openPanel: false });
    }
    if (state.analysisRect) void fetchAnalysisRectMoment(1);
    if (state.typhoonVisible && state.selectedTyphoon && state.typhoonIncludeImpact) {
      void fetchTyphoonScreening({ page: 1, silent: true });
    }
    refreshPeriodLinkedViews({ start, end });
  }

  function stepAisTimeMinutes(deltaMin: number, opts?: { unclamped?: boolean }) {
    const curMs = parseUtcMs(state.aisAtTime);
    if (curMs == null) return;
    const rawNext = formatUtcString(curMs + deltaMin * 60_000);
    const next = opts?.unclamped ? rawNext : clampUtcToDataset(rawNext);
    setAisAtTime(next, {
      refreshSnapshot: true,
      refreshDetail: Boolean(state.selectedVesselMmsi),
      keepWindow: false,
      silent: false,
      unclamped: opts?.unclamped,
    });
  }

  // =========================================================================
  // S-100 航线规划、水深剖面、安全护栏与决策留痕（完整保留全部 P0 修复）
  // =========================================================================

  async function loadRouteProfile(planOverride?: RouteCandidate | null) {
    const plan = planOverride ?? state.plans.find((p) => p.plan_id === state.selectedPlanId) ?? null;
    if (!plan || plan.waypoints.length < 2) {
      patch({ routeProfile: null, routeProfileLoading: false, routeProfileError: '', profileHoverCoord: null });
      return;
    }
    const reqId = ++profileReqSeq;
    patch({ routeProfileLoading: true, routeProfileError: '' });
    try {
      const draft = parseFiniteNumber(state.ownShip.draftM, 7.5);
      const tide = parseFiniteNumber(state.ownShip.tideM, 0.5);
      const margin = parseFiniteNumber(state.ownShip.safetyMarginM, 0.8);
      const res = await api<RouteProfileResponse>('/api/chart/route/profile', {
        waypoints: plan.waypoints,
        draft_m: draft,
        tide_m: tide,
        safety_margin_m: margin,
        num_samples: 96,
      });
      if (reqId !== profileReqSeq) return;
      patch({ routeProfile: { ...res, plan_id: plan.plan_id }, routeProfileLoading: false, routeProfileError: '' });
    } catch (error) {
      if (reqId !== profileReqSeq) return;
      const msg = error instanceof Error ? error.message : '加载水深剖面失败';
      patch({
        routeProfile: null,
        routeProfileLoading: false,
        routeProfileError: msg.includes('Not Found') || msg.includes('404') ? '后端接口未更新（404），请重启后端服务后重试' : msg,
      });
    }
  }

  function selectPlan(planId: string) {
    const found = state.plans.find((p) => p.plan_id === planId);
    patch({
      selectedPlanId: planId,
      shieldDecision: null,
      timelinePlaying: false,
      timelineProgress: 0,
      profileHoverCoord: null,
      ...(found ? { mapContext: makePlanChip(found, state.ownShip) } : {}),
    });
    if (found && state.bottomTrayOpen && state.bottomTrayTab === 'profile') {
      void loadRouteProfile(found);
    }
  }

  function applyMapAction(action: MapAction, { silentToast = false }: { silentToast?: boolean } = {}) {
    if (action.action === 'set_routes') {
      const candidates = action.candidates || [];
      if (!candidates.length) return;
      const preferred =
        candidates.find((c) => c.strategy === 'channel_conservative' && c.metrics.compliant) ||
        candidates.find((c) => c.metrics.compliant) ||
        candidates[0];
      const nextOwn: OwnShipState = {
        ...state.ownShip,
        position: action.start || preferred.waypoints[0] || state.ownShip.position,
        destination: action.goal || preferred.waypoints[preferred.waypoints.length - 1] || state.ownShip.destination,
        draftM: action.draft_m != null ? String(action.draft_m) : state.ownShip.draftM,
        tideM: action.tide_m != null ? String(action.tide_m) : state.ownShip.tideM,
      };
      const coords = preferred.waypoints.map(([lat, lon]) => [lon, lat] as [number, number]);
      const bounds = boundsOfCoords(coords);
      patch({
        mode: 's100',
        activePanel: 'route',
        routeSubTab: 'own',
        ownShip: nextOwn,
        plans: candidates,
        selectedPlanId: preferred.plan_id,
        plansScenarioVersion: state.scenarioVersion,
        scenarioDirtyNote: '',
        showEndpoints: true,
        shieldDecision: null,
        planError: '',
        ...(Array.isArray(action.dynamic_targets)
          ? { targetShips: normalizeIncomingTargets(action.dynamic_targets) }
          : {}),
        ...(Array.isArray(action.no_go_zones) ? { noGoZones: normalizeIncomingNoGoZones(action.no_go_zones) } : {}),
        mapContext: makePlanChip(preferred, nextOwn),
        ...(bounds ? { flyTo: nextFly({ bounds }) } : {}),
        ...(silentToast ? {} : { toast: `已同步 AI 规划的 ${candidates.length} 条候选航线` }),
      });
      return;
    }

    if (action.action === 'focus_plan') {
      const p = action.plan;
      const exists = state.plans.some((item) => item.plan_id === p.plan_id);
      const nextPlans = exists
        ? state.plans.map((item) => (item.plan_id === p.plan_id ? { ...item, ...p } : item))
        : [p, ...state.plans].slice(0, 6);
      const bounds = boundsOfCoords(p.waypoints.map(([lat, lon]) => [lon, lat] as [number, number]));
      patch({
        mode: 's100',
        activePanel: 'route',
        routeSubTab: 'own',
        plans: nextPlans,
        selectedPlanId: p.plan_id,
        shieldDecision: state.shieldDecision?.selected_plan_id === p.plan_id ? state.shieldDecision : null,
        showEndpoints: true,
        mapContext: makePlanChip(p, state.ownShip),
        ...(bounds ? { flyTo: nextFly({ bounds }) } : {}),
        ...(silentToast ? {} : { toast: `已定位至方案 ${p.plan_id}` }),
      });
      return;
    }

    if (action.action === 'set_decision') {
      const dec = action.decision;
      const badge = getDecisionBadge(dec);
      const nextHistory = [dec, ...state.decisionsHistory.filter((d) => d.decision_id !== dec.decision_id)].slice(
        0,
        20,
      );
      patch({
        mode: 's100',
        shieldDecision: dec,
        decisionsHistory: nextHistory,
        selectedPlanId: dec.selected_plan_id || state.selectedPlanId,
        ...(silentToast ? {} : { toast: `${badge.title}：${dec.decision_id}` }),
      });
      return;
    }

    if (action.action === 'focus_point') {
      patch({
        mode: 's100',
        inspect: { kind: 'chart', lat: action.lat, lon: action.lon, depth: action.depth, nearby_features: [] },
        mapContext: {
          type: 'point',
          label: `测点 ${action.lat.toFixed(4)}, ${action.lon.toFixed(4)}`,
          payload: { lat: action.lat, lon: action.lon, depth: action.depth },
        },
        flyTo: nextFly({ center: [action.lon, action.lat], zoom: 12.6 }),
      });
      return;
    }

    if (action.action === 'set_ais_vessels') {
      const coords = action.vessels
        .map((v) => [Number(v.lon), Number(v.lat)] as [number, number])
        .filter(([lon, lat]) => Number.isFinite(lon) && Number.isFinite(lat));
      const bounds = boundsOfCoords(coords);
      patch({
        mode: 'ais',
        activePanel: 'vessels',
        aisLayerVisible: true,
        ...(bounds ? { flyTo: nextFly({ bounds }) } : {}),
        ...(silentToast ? {} : { toast: `已定位至 AI 检索的 ${action.vessels.length} 艘历史 AIS 船舶海域` }),
      });
      return;
    }

    if (action.action === 'set_ais_track') {
      const coords = action.points.map((p) => [p.lon, p.lat] as [number, number]);
      const bounds = boundsOfCoords(coords);
      const trackObj: AisTrack = { mmsi: action.mmsi, summary: action.summary, points: action.points };
      patch({
        mode: 'ais',
        activePanel: 'vessels',
        selectedVesselMmsi: action.mmsi,
        selectedVesselTrack: trackObj,
        bottomTrayOpen: action.points.length >= 2,
        bottomTrayTab: 'speed',
        mapContext: {
          type: 'ais_vessel',
          label: `AIS 船舶 ${action.mmsi}`,
          payload: { mmsi: action.mmsi, summary: action.summary },
        },
        ...(bounds ? { flyTo: nextFly({ bounds }) } : {}),
        ...(silentToast ? {} : { toast: `已绘制船舶 ${action.mmsi} 的 AIS 轨迹` }),
      });
      void selectVessel(action.mmsi, { keepReturnContext: true, openPanel: false });
      return;
    }

    if (action.action === 'set_typhoon') {
      const coords = action.track.map((p) => [p.lon, p.lat] as [number, number]);
      const bounds = boundsOfCoords(coords);
      patch({
        typhoonVisible: true,
        activePanel: 'weather',
        selectedTyphoon: action.storm,
        typhoonTrack: action.track,
        typhoonError: '',
        mapContext: {
          type: 'typhoon',
          label: `台风 ${action.storm.name}`,
          payload: {
            sid: action.storm.sid,
            name: action.storm.name,
            peak_wind_kt: action.storm.peak_wind_kt,
            start_time: action.storm.start_time,
            end_time: action.storm.end_time,
          },
        },
        ...(bounds ? { flyTo: nextFly({ bounds }) } : {}),
        ...(silentToast ? {} : { toast: `已叠加台风 ${action.storm.name} 路径与风圈（保留当前船位与固定船舶）` }),
      });
      return;
    }

    if (action.action === 'set_typhoon_impact') {
      const stormKey = action.storm?.sid || action.storm?.name;
      if (stormKey) {
        patch({ typhoonVisible: true, activePanel: 'weather', typhoonIncludeImpact: true });
        void loadTyphoonDetail(stormKey, true, { fitBounds: true });
        if (!silentToast) {
          patch({ toast: `已加载台风 ${action.storm.name} 及受影响船舶筛查` });
        }
      }
      return;
    }

    if (action.action === 'set_cleaned_track') {
      const coords = [
        ...action.cleaned_points.map((p) => [p.lon, p.lat] as [number, number]),
        ...action.removed_points.map((p) => [p.lon, p.lat] as [number, number]),
      ];
      const bounds = boundsOfCoords(coords);
      const overlay: CleanTrackResponse = {
        clean_id: action.clean_id || `cln_${action.mmsi}`,
        algorithm_version: action.algorithm_version || 'universal_ais_jump_cleaner_v1',
        mmsi: action.mmsi,
        timezone: 'UTC',
        raw_preserved: true,
        time_window: action.time_window || { start_time: state.aisWindowStart, end_time: state.aisWindowEnd },
        diagnostics: action.diagnostics,
        cleaned_points: action.cleaned_points,
        removed_points: action.removed_points,
        total_removed_points: action.diagnostics?.removed_count ?? action.removed_points.length,
      };
      patch({
        mode: 'ais',
        activePanel: 'vessels',
        selectedVesselMmsi: action.mmsi,
        cleanedTrackOverlay: overlay,
        cleanedTrackVisible: true,
        cleanedTrackLoading: false,
        cleanedTrackError: '',
        ...(bounds ? { flyTo: nextFly({ bounds }) } : {}),
        ...(silentToast
          ? {}
          : {
              toast: `已叠加船舶 ${action.mmsi} 的非破坏性跳点清洗轨迹（剔除 ${overlay.diagnostics.removed_count} 个跳点，原始轨迹已保留）`,
            }),
      });
      void selectVessel(action.mmsi, { keepReturnContext: true, openPanel: false });
      return;
    }

    if (action.action === 'set_spatial_typhoon_compare') {
      patch({
        mode: 'ais',
        activePanel: 'area',
        areaSubTab: 'compare',
        compareKind: 'typhoon',
        ...(action.bbox ? { flyTo: nextFly({ bounds: action.bbox }) } : {}),
        ...(silentToast
          ? {}
          : { toast: `已定位至台风 ${action.storm?.name || ''} 空间对比海域` }),
      });
      return;
    }

    if (action.action === 'set_seakeeping_risk') {
      const coords = (action.risk_events || []).map((e) => [e.lon, e.lat] as [number, number]);
      const bounds = boundsOfCoords(coords);
      const assessed: SeakeepingAssessmentResponse = {
        algorithm_version: 'seakeeping_physics_v1',
        mmsi: action.mmsi,
        timezone: 'UTC',
        status: 'ok',
        time_window: action.time_window || { start_time: state.aisWindowStart, end_time: state.aisWindowEnd },
        imo_stability: action.imo_stability,
        speed_and_fuel: action.speed_and_fuel,
        resistance_work: action.resistance_work,
        risk_events: action.risk_events || [],
      };
      patch({
        mode: 'ais',
        activePanel: 'vessels',
        selectedVesselMmsi: action.mmsi,
        seakeepingData: assessed,
        seakeepingVisible: true,
        seakeepingLoading: false,
        seakeepingError: '',
        ...(bounds ? { flyTo: nextFly({ bounds }) } : {}),
        ...(silentToast
          ? {}
          : {
              toast: `已加载船舶 ${action.mmsi} 的耐波稳性与阻力评估（高风险事件 ${assessed.risk_events.length} 处）`,
            }),
      });
      void selectVessel(action.mmsi, { keepReturnContext: true, openPanel: false });
      return;
    }

    if (action.action === 'set_typhoon_avoidance') {
      const planRes: AvoidancePlanResponse = {
        algorithm_version: 'cvar_hrl_dp_avoidance_v1',
        timezone: 'UTC',
        status: 'ok',
        bbox: action.bbox || [114, 18, 127, 29],
        scenario: action.scenario,
        comparison_summary: action.comparison_summary,
        plans: action.plans || [],
        typhoon_track: action.typhoon_track || [],
        methodology_note: '在线决策严格因果隔离（仅使用 t <= t_now 的预报），风险基于 ERA5 再分析与最佳路径评估。',
      };
      patch({
        activePanel: 'route',
        routeEngineMode: 'avoidance',
        avoidancePlan: planRes,
        avoidanceVisible: true,
        avoidanceLoading: false,
        avoidanceError: '',
        ...(planRes.bbox ? { flyTo: nextFly({ bounds: planRes.bbox }) } : {}),
        ...(silentToast
          ? {}
          : {
              toast: `已叠加台风 ${action.scenario.storm_label} 远海避台三方案（CVaR-HRL / Rolling DP / 原航线）`,
            }),
      });
    }
  }

  let cleanTrackSeq = 0;

  async function runCleanVesselTrack(mmsiInput?: string) {
    const mmsi = (mmsiInput || state.selectedVesselMmsi || '').trim();
    if (!mmsi) return;
    const seq = ++cleanTrackSeq;
    patch({ cleanedTrackLoading: true, cleanedTrackError: '' });
    const qs = new URLSearchParams({
      mmsi,
      max_points: '1500',
    });
    if (state.aisWindowStart) qs.set('start_time', state.aisWindowStart);
    if (state.aisWindowEnd) qs.set('end_time', state.aisWindowEnd);
    try {
      const res = await apiGet<CleanTrackResponse>(`/api/vts/analytics/clean-track?${qs.toString()}`, {
        timeoutMs: 30000,
      });
      if (seq !== cleanTrackSeq) return;
      patch({
        cleanedTrackOverlay: res,
        cleanedTrackVisible: true,
        cleanedTrackLoading: false,
        cleanedTrackError: '',
        toast:
          res.diagnostics.removed_count > 0
            ? `清洗完成：原始 ${res.diagnostics.raw_point_count} 点 → 清洗后 ${res.diagnostics.cleaned_point_count} 点（剔除 ${res.diagnostics.removed_count} 跳点，原轨已保留）`
            : `清洗完成：当前时段 ${res.diagnostics.raw_point_count} 点未检出异常跳点（${res.diagnostics.screen_reason}）`,
      });
    } catch (error) {
      if (seq !== cleanTrackSeq) return;
      patch({
        cleanedTrackLoading: false,
        cleanedTrackError: errMsg(error, '单船 AIS 跳点清洗失败'),
      });
    }
  }

  function setCleanedTrackVisible(cleanedTrackVisible: boolean) {
    patch({ cleanedTrackVisible });
  }

  function clearCleanedTrack() {
    patch({ cleanedTrackOverlay: null, cleanedTrackError: '', cleanedTrackLoading: false });
  }

  let seakeepingSeq = 0;

  async function runSeakeepingAssessment(
    mmsiInput?: string,
    opts?: { storm?: string; loa_m?: number; beam_m?: number; draught_m?: number; roll_period_s?: number },
  ) {
    const mmsi = (mmsiInput || state.selectedVesselMmsi || '').trim();
    if (!mmsi) return;
    const seq = ++seakeepingSeq;
    patch({ seakeepingLoading: true, seakeepingError: '' });
    const qs = new URLSearchParams({
      mmsi,
      gap_minutes: String(state.aisGapMinutes),
    });
    if (state.aisWindowStart) qs.set('start_time', state.aisWindowStart);
    if (state.aisWindowEnd) qs.set('end_time', state.aisWindowEnd);
    const stormParam = opts?.storm ?? state.selectedTyphoon?.sid ?? state.selectedTyphoon?.name ?? '';
    if (stormParam) qs.set('storm', stormParam);
    if (opts?.loa_m != null) qs.set('loa_m', String(opts.loa_m));
    if (opts?.beam_m != null) qs.set('beam_m', String(opts.beam_m));
    if (opts?.draught_m != null) qs.set('draught_m', String(opts.draught_m));
    if (opts?.roll_period_s != null) qs.set('roll_period_s', String(opts.roll_period_s));
    try {
      const res = await apiGet<SeakeepingAssessmentResponse>(`/api/vts/analytics/seakeeping?${qs.toString()}`, {
        timeoutMs: 45000,
      });
      if (seq !== seakeepingSeq) return;
      patch({
        seakeepingData: res,
        seakeepingVisible: true,
        seakeepingLoading: false,
        seakeepingError: '',
        toast:
          res.status === 'ok'
            ? `耐波与阻力评估完成：IMO 超限 ${res.imo_stability?.total_violation_hours ?? 0}h · 高风险事件 ${res.risk_events.length} 处`
            : res.message || '当前时段暂无可用航迹点',
      });
    } catch (error) {
      if (seq !== seakeepingSeq) return;
      patch({
        seakeepingLoading: false,
        seakeepingError: errMsg(error, '单船耐波稳性与阻力评估失败'),
      });
    }
  }

  function setSeakeepingVisible(seakeepingVisible: boolean) {
    patch({ seakeepingVisible });
  }

  function clearSeakeeping() {
    patch({ seakeepingData: null, seakeepingError: '', seakeepingLoading: false });
  }

  function setRouteEngineMode(routeEngineMode: RouteEngineMode) {
    patch({
      routeEngineMode,
      ...(routeEngineMode === 'avoidance' && !state.avoidancePlan
        ? { flyTo: nextFly({ bounds: [113.5, 17.5, 127.0, 28.0] }) }
        : {}),
    });
    if (routeEngineMode === 'avoidance' && !state.avoidanceScenarios && !state.avoidanceScenariosLoading) {
      void loadAvoidanceScenarios();
    }
  }

  function setAvoidanceOrigin(avoidanceOrigin: [number, number]) {
    patch({
      avoidanceOrigin,
      clickMode: 'inspect',
      toast: `已设置远海避台起航点：${avoidanceOrigin[0].toFixed(3)}°N, ${avoidanceOrigin[1].toFixed(3)}°E`,
    });
  }

  function setAvoidanceDest(avoidanceDest: [number, number]) {
    patch({
      avoidanceDest,
      clickMode: 'inspect',
      toast: `已设置远海避台目的港：${avoidanceDest[0].toFixed(3)}°N, ${avoidanceDest[1].toFixed(3)}°E`,
    });
  }

  function swapAvoidanceDirection() {
    patch({
      avoidanceOrigin: state.avoidanceDest,
      avoidanceDest: state.avoidanceOrigin,
      toast: '已互换远海避台起航点与目的港',
    });
  }

  function flyToOffshoreAvoidance() {
    patch({ flyTo: nextFly({ bounds: [113.0, 16.5, 128.0, 28.5] }) });
  }

  async function loadAvoidanceScenarios() {
    patch({ avoidanceScenariosLoading: true, avoidanceScenariosError: '' });
    try {
      const res = await apiGet<AvoidanceScenariosResponse>('/api/vts/avoidance/scenarios', {
        timeoutMs: 20000,
      });
      patch({
        avoidanceScenarios: res,
        avoidanceScenariosLoading: false,
        avoidanceScenariosError: '',
      });
    } catch (error) {
      patch({
        avoidanceScenariosLoading: false,
        avoidanceScenariosError: errMsg(error, '加载远海避台场景目录失败'),
      });
    }
  }

  let avoidanceSeq = 0;

  async function runTyphoonAvoidancePlan(params: {
    storm_id: string;
    route_id?: number | null;
    origin_lon?: number | null;
    origin_lat?: number | null;
    dest_lon?: number | null;
    dest_lat?: number | null;
    depart_time_utc?: string | null;
    risk_alpha: number;
    forecast_source: 'adeck' | 'ec52';
  }) {
    const seq = ++avoidanceSeq;
    patch({ avoidanceLoading: true, avoidanceError: '' });
    try {
      const res = await api<AvoidancePlanResponse>('/api/vts/avoidance/plan', params, {
        timeoutMs: 90000,
      });
      if (seq !== avoidanceSeq) return;
      patch({
        avoidancePlan: res,
        avoidanceVisible: true,
        avoidanceLoading: false,
        avoidanceError: '',
        ...(res.bbox ? { flyTo: nextFly({ bounds: res.bbox }) } : {}),
        toast: `远海避台推演完成：CVaR-HRL 综合风险降低 ${res.comparison_summary.risk_loss_reduction_vs_normal_pct}%（R34 减少 ${res.comparison_summary.r34_reduction_vs_normal_h}h）`,
      });
    } catch (error) {
      if (seq !== avoidanceSeq) return;
      patch({
        avoidanceLoading: false,
        avoidanceError: errMsg(error, '远海台风多策略避台推演失败'),
      });
    }
  }

  function setAvoidanceVisible(avoidanceVisible: boolean) {
    patch({ avoidanceVisible });
  }

  function clearAvoidancePlan() {
    patch({ avoidancePlan: null, avoidanceError: '', avoidanceLoading: false });
  }

  function replayTurnOverlays(turns: Answer[]) {
    for (let i = turns.length - 1; i >= 0; i--) {
      const overlays = turns[i].map_overlays;
      if (Array.isArray(overlays) && overlays.length > 0) {
        overlays.forEach((act) => applyMapAction(act, { silentToast: true }));
        return;
      }
    }
  }

  async function syncRecentPlans(silent = false) {
    try {
      const data = await api<{ items: RouteCandidate[] }>('/api/chart/plans/recent?limit=9');
      if (data.items && data.items.length > 0) {
        const latestPrefix = data.items[0].plan_id.split('_').slice(0, 2).join('_');
        const batch = data.items
          .filter((item) => item.plan_id.startsWith(latestPrefix + '_'))
          .sort((a, b) => a.plan_id.localeCompare(b.plan_id));
        const shown =
          batch.length > 0 ? batch : data.items.slice(0, 3).sort((a, b) => a.plan_id.localeCompare(b.plan_id));
        const preferred =
          shown.find((c) => c.strategy === 'channel_conservative' && c.metrics.compliant) ||
          shown.find((c) => c.metrics.compliant) ||
          shown[0];
        const rp = preferred?.request_params;
        const nextOwn: OwnShipState = {
          ...state.ownShip,
          position: rp?.start || preferred?.waypoints[0] || state.ownShip.position,
          destination:
            rp?.goal ||
            preferred?.waypoints[preferred.waypoints.length - 1] ||
            state.ownShip.destination,
          draftM: rp?.draft_m != null ? String(rp.draft_m) : state.ownShip.draftM,
          tideM: rp?.tide_m != null ? String(rp.tide_m) : state.ownShip.tideM,
          safetyMarginM:
            rp?.safety_margin_m != null ? String(rp.safety_margin_m) : state.ownShip.safetyMarginM,
        };
        patch({
          ownShip: nextOwn,
          plans: shown,
          plansScenarioVersion: state.scenarioVersion,
          scenarioDirtyNote: '',
          ...(Array.isArray(rp?.dynamic_targets)
            ? { targetShips: normalizeIncomingTargets(rp.dynamic_targets) }
            : {}),
          ...(Array.isArray(rp?.no_go_zones)
            ? { noGoZones: normalizeIncomingNoGoZones(rp.no_go_zones) }
            : {}),
          showEndpoints: true,
          selectedPlanId: preferred?.plan_id || '',
          planError: '',
        });
      } else if (!silent) {
        patch({ planError: '当前暂无已保存的候选航线，请在左侧本船面板点击“规划合规航线”。' });
      }
    } catch (error) {
      if (!silent) patch({ planError: error instanceof Error ? error.message : '同步航线失败' });
    }
  }

  async function loadDecisions(
    sessionId?: string | null,
    opts?: { page?: number; pageSize?: number; status?: DecisionStatusFilter },
  ) {
    try {
      const page = Math.max(1, opts?.page ?? state.decisionsPage);
      const pageSize = opts?.pageSize ?? state.decisionsPageSize;
      const status = opts?.status ?? state.decisionsFilter;
      const params = new URLSearchParams({
        page: String(page),
        page_size: String(pageSize),
        status,
      });
      if (sessionId) params.set('session_id', sessionId);
      const data = await api<{
        items: SelectPlanResponse[];
        total: number;
        page: number;
        page_size: number;
        total_pages: number;
      }>(`/api/chart/decisions?${params.toString()}`);
      patch({
        decisionsHistory: data.items || [],
        decisionsTotal: data.total ?? (data.items?.length || 0),
        decisionsPage: data.page ?? page,
        decisionsPageSize: data.page_size ?? pageSize,
        decisionsTotalPages: data.total_pages ?? 1,
        decisionsFilter: status,
      });
    } catch {
      /* ignore transient fetch */
    }
  }

  async function deleteDecision(decisionId: string, sessionId?: string | null) {
    try {
      await apiDelete<{ deleted: boolean; decision_id: string }>(
        `/api/chart/decisions/${encodeURIComponent(decisionId)}`,
      );
      const remainingOnPage = state.decisionsHistory.filter((d) => d.decision_id !== decisionId).length;
      const nextPage = remainingOnPage === 0 && state.decisionsPage > 1 ? state.decisionsPage - 1 : state.decisionsPage;
      patch({
        shieldDecision: state.shieldDecision?.decision_id === decisionId ? null : state.shieldDecision,
        toast: `已删除审批记录 ${decisionId}`,
      });
      await loadDecisions(sessionId, { page: nextPage });
    } catch (error) {
      patch({ toast: error instanceof Error ? error.message : '删除审批记录失败' });
    }
  }

  async function clearDecisions(sessionId?: string | null, statusOverride?: DecisionStatusFilter) {
    try {
      const targetStatus = statusOverride ?? state.decisionsFilter;
      const params = new URLSearchParams({ status: targetStatus });
      if (sessionId) params.set('session_id', sessionId);
      const res = await apiDelete<{ deleted_count: number }>(`/api/chart/decisions?${params.toString()}`);
      patch({
        shieldDecision:
          targetStatus === 'all' ||
          (state.shieldDecision &&
            ((targetStatus === 'blocked' && !state.shieldDecision.shield_passed) ||
              (targetStatus === 'pending' &&
                state.shieldDecision.requires_human_approval &&
                state.shieldDecision.shield_passed) ||
              (targetStatus === 'approved' &&
                !state.shieldDecision.requires_human_approval &&
                state.shieldDecision.shield_passed)))
            ? null
            : state.shieldDecision,
        toast: `已清空 ${res.deleted_count} 条审批记录`,
      });
      await loadDecisions(sessionId, { page: 1, status: targetStatus });
    } catch (error) {
      patch({ toast: error instanceof Error ? error.message : '清空审批记录失败' });
    }
  }

  async function reviewDecision(
    decisionId: string,
    action: 'approve' | 'reject',
    sessionId?: string | null,
    comment = '',
  ) {
    try {
      const updated = await api<SelectPlanResponse>(
        `/api/chart/decisions/${encodeURIComponent(decisionId)}/review`,
        { action, comment },
      );
      patch({
        shieldDecision: state.shieldDecision?.decision_id === decisionId ? updated : state.shieldDecision,
        decisionsHistory: state.decisionsHistory.map((d) => (d.decision_id === decisionId ? updated : d)),
        toast: action === 'approve' ? `人工复核已批准：${decisionId}` : `人工复核已驳回：${decisionId}`,
      });
      await loadDecisions(sessionId);
    } catch (error) {
      patch({ toast: error instanceof Error ? error.message : '人工复核提交失败' });
    }
  }

  function replayDecisionOnMap(decision: SelectPlanResponse) {
    const waypoints = decision.decision_package?.waypoints || [];
    if (waypoints.length < 2) {
      patch({ toast: '该审批记录缺少航路点，无法在海图回放' });
      return;
    }
    const existing = state.plans.find((p) => p.plan_id === decision.selected_plan_id);
    const constraints = decision.decision_package?.constraints;
    const vm = decision.verified_metrics;
    const replayedPlan: RouteCandidate = existing || {
      plan_id: decision.selected_plan_id,
      strategy: decision.strategy || 'shortest_safe',
      label: STRATEGY_SHORT[decision.strategy] || decision.strategy || decision.selected_plan_id,
      waypoints,
      metrics: {
        distance_nm: vm.distance_nm ?? 0,
        detour_nm: 0,
        recommended_max_speed_kn: constraints?.max_speed_kn ?? 10,
        estimated_time_min:
          constraints?.max_speed_kn && vm.distance_nm
            ? Math.round((vm.distance_nm / constraints.max_speed_kn) * 60)
            : 0,
        waypoint_count: waypoints.length,
        max_turn_angle_deg: vm.max_turn_angle_deg ?? 0,
        min_depth_5m_grid_m: vm.min_depth_5m_m ?? null,
        min_ukc_m: vm.min_ukc_m ?? null,
        ukc_violation_count: decision.shield_passed ? 0 : 1,
        s101_critical_hazards: 0,
        s101_nav_corridors_used: 0,
        corridor_coverage_pct: vm.corridor_coverage_pct,
        tss_wrong_way_count: vm.tss_wrong_way_count,
        separation_crossing_count: vm.separation_crossing_count,
        compliant: decision.shield_passed,
        risk_level: vm.risk_level || (decision.shield_passed ? 'LOW' : 'HIGH'),
        dynamic_min_dcpa_nm: vm.dynamic_min_dcpa_nm ?? null,
      },
    };
    const nextPlans = existing ? state.plans : [replayedPlan, ...state.plans];
    const startWp = waypoints[0];
    const goalWp = waypoints[waypoints.length - 1];
    const nextOwn: OwnShipState = {
      ...state.ownShip,
      position: [startWp[0], startWp[1]],
      destination: [goalWp[0], goalWp[1]],
      ...(constraints?.draft_m != null ? { draftM: String(constraints.draft_m) } : {}),
      ...(constraints?.tide_m != null ? { tideM: String(constraints.tide_m) } : {}),
      ...(constraints?.max_speed_kn != null ? { speedKn: String(constraints.max_speed_kn) } : {}),
      ...(constraints?.safety_margin_m != null ? { safetyMarginM: String(constraints.safety_margin_m) } : {}),
    };
    const bounds = boundsOfCoords(waypoints.map(([lat, lon]) => [lon, lat]));
    patch({
      mode: 's100',
      activePanel: 'route',
      routeSubTab: 'own',
      plans: nextPlans,
      selectedPlanId: replayedPlan.plan_id,
      plansScenarioVersion: state.scenarioVersion,
      scenarioDirtyNote: '',
      shieldDecision: decision,
      ownShip: nextOwn,
      showEndpoints: true,
      mapContext: makePlanChip(replayedPlan, nextOwn),
      ...(bounds ? { flyTo: nextFly({ bounds }) } : {}),
      toast: `已在海图回放审批航线 ${decision.decision_id}`,
    });
  }

  async function planRoutes() {
    const reqVersion = state.scenarioVersion;
    patch({ planning: true, planError: '', shieldDecision: null, clickMode: 'inspect', draftPolygon: [] });
    try {
      const { ownShip } = state;
      const draft = parseFiniteNumber(ownShip.draftM, 7.5);
      const tide = parseFiniteNumber(ownShip.tideM, 0.5);
      const speed = parseFiniteNumber(ownShip.speedKn, 10.0);
      const margin = parseFiniteNumber(ownShip.safetyMarginM, 0.8);
      const serializedZones = serializeNoGoZones(state.noGoZones);

      const res = await api<RouteCandidatesResponse>(
        '/api/chart/route/candidates',
        {
          start_lat: ownShip.position[0],
          start_lon: ownShip.position[1],
          goal_lat: ownShip.destination[0],
          goal_lon: ownShip.destination[1],
          own_ship_name: ownShip.name,
          draft_m: draft,
          tide_m: tide,
          safety_margin_m: margin,
          max_speed_kn: speed,
          min_dcpa_nm: 0.4,
          dynamic_targets: state.targetShips,
          no_go_zones: serializedZones,
        },
        { timeoutMs: 45000 },
      );
      if (!res.ok || !res.candidates?.length) {
        patch({
          planError: res.error || '当前约束下未找到可行航线，请调整本船位置、吃水/潮高或禁航区边界',
          plans: [],
          selectedPlanId: '',
          plansScenarioVersion: null,
        });
        return;
      }
      const preferred =
        res.candidates.find((c) => c.strategy === 'channel_conservative' && c.metrics.compliant) ||
        res.candidates.find((c) => c.metrics.compliant) ||
        res.candidates[0];
      patch({
        plans: res.candidates,
        showEndpoints: true,
        selectedPlanId: preferred.plan_id,
        plansScenarioVersion: reqVersion,
        scenarioDirtyNote: reqVersion === state.scenarioVersion ? '' : state.scenarioDirtyNote,
        bottomTrayOpen: true,
        bottomTrayTab: 'profile',
        timelinePlaying: false,
        timelineProgress: 0,
        mapContext: makePlanChip(preferred, ownShip),
        toast: `已为本船「${ownShip.name}」生成 ${res.candidates.length} 条 S-100 航道合规航线`,
      });
      void loadRouteProfile(preferred);
    } catch (error) {
      patch({ planError: error instanceof Error ? error.message : '路径规划请求失败' });
    } finally {
      patch({ planning: false });
    }
  }

  async function validateShield(sessionId?: string | null) {
    if (!state.selectedPlanId) return;
    patch({ validating: true, planError: '' });
    try {
      const { ownShip } = state;
      const draft = parseFiniteNumber(ownShip.draftM, 7.5);
      const tide = parseFiniteNumber(ownShip.tideM, 0.5);
      const margin = parseFiniteNumber(ownShip.safetyMarginM, 0.8);
      const maxSpeed = parseFiniteNumber(ownShip.speedKn, 10.0);
      const activePlan = state.plans.find((p) => p.plan_id === state.selectedPlanId);
      const cappedSpeed = activePlan ? Math.min(maxSpeed, activePlan.metrics.recommended_max_speed_kn) : maxSpeed;
      const hasTargets = state.targetShips.length > 0;
      const res = await api<SelectPlanResponse>('/api/chart/route/select', {
        plan_id: state.selectedPlanId,
        session_id: sessionId || null,
        colregs_role: hasTargets ? 'give_way' : 'normal',
        override_max_speed_kn: cappedSpeed,
        draft_m: draft,
        tide_m: tide,
        safety_margin_m: margin,
        no_go_zones: serializeNoGoZones(state.noGoZones),
        dynamic_targets: state.targetShips,
        legal_citations: hasTargets
          ? ['COLREGs Rule 9', 'COLREGs Rule 10', 'COLREGs Rule 15']
          : ['COLREGs Rule 9', 'COLREGs Rule 10'],
        rationale: `VTS 岸基工作台对本船「${ownShip.name}」安全护栏校验`,
      });
      const badge = getDecisionBadge(res);
      patch({
        shieldDecision: res,
        decisionsHistory: [res, ...state.decisionsHistory.filter((d) => d.decision_id !== res.decision_id)].slice(
          0,
          20,
        ),
        toast: `${badge.title}：${res.decision_id}`,
      });
    } catch (error) {
      patch({ planError: error instanceof Error ? error.message : '安全护栏校核失败' });
    } finally {
      patch({ validating: false });
    }
  }

  // =========================================================================
  // Round 2A B1: ERA5 气象图层（风场/波浪/涌浪）与气象点查 (B01-B06)
  // =========================================================================

  async function fetchWeatherField(opts?: {
    field?: Era5FieldMode;
    atTime?: string;
    bbox?: [number, number, number, number];
    silent?: boolean;
  }) {
    const mode = opts?.field ?? state.weatherField;
    if (mode === 'none') {
      if (weatherFieldAbort) weatherFieldAbort.abort();
      patch({ weatherFieldData: null, weatherFieldLoading: false, weatherFieldError: '' });
      return;
    }
    const atTime = opts?.atTime ?? state.aisAtTime;
    if (!atTime) return;
    if (weatherFieldAbort) weatherFieldAbort.abort();
    const controller = new AbortController();
    weatherFieldAbort = controller;
    const reqId = ++weatherFieldSeq;
    const bbox = opts?.bbox ?? state.currentViewport?.bbox ?? state.aisMeta?.bbox ?? AIS_COVERAGE_FALLBACK_BOUNDS;

    if (!opts?.silent) patch({ weatherFieldLoading: true, weatherFieldError: '' });

    const qs = new URLSearchParams({
      field: mode,
      at_time: atTime,
      min_lon: bbox[0].toFixed(3),
      min_lat: bbox[1].toFixed(3),
      max_lon: bbox[2].toFixed(3),
      max_lat: bbox[3].toFixed(3),
      max_dim: '84',
      arrow_target: '16',
    });

    try {
      const res = await apiGet<Era5FieldResponse>(`/api/vts/weather/era5/field?${qs.toString()}`, {
        signal: controller.signal,
        timeoutMs: 25000,
      });
      if (reqId !== weatherFieldSeq) return;
      const ms = parseUtcMs(atTime);
      if (ms != null) lastWeatherHourKey = formatUtcString(Math.round(ms / 3600_000) * 3600_000).slice(0, 13);
      patch({
        weatherFieldData: res,
        weatherFieldLoading: false,
        weatherFieldError: '',
      });
    } catch (error) {
      if (isAbortError(error) || reqId !== weatherFieldSeq) return;
      patch({
        weatherFieldData: null,
        weatherFieldLoading: false,
        weatherFieldError: error instanceof Error ? error.message : '加载 ERA5 气象格网失败',
      });
    }
  }

  function setWeatherField(field: Era5FieldMode) {
    patch({ weatherField: field, weatherFieldError: '' });
    if (field === 'none') {
      if (weatherFieldAbort) weatherFieldAbort.abort();
      patch({ weatherFieldData: null, weatherFieldLoading: false });
      return;
    }
    void fetchWeatherField({ field });
  }

  function setWeatherArrowsVisible(weatherArrowsVisible: boolean) {
    patch({ weatherArrowsVisible });
  }

  function setWeatherOpacity(weatherOpacity: number) {
    patch({ weatherOpacity: Math.max(0.2, Math.min(0.92, weatherOpacity)) });
  }

  function setWindUnit(windUnit: WindUnit) {
    patch({ windUnit });
  }

  function toggleWeatherProbeMode() {
    if (state.clickMode === 'weather_probe') {
      patch({ clickMode: 'inspect' });
    } else {
      patch({
        clickMode: 'weather_probe',
        draftPolygon: [],
        draftRectCorner: null,
        draftAnalysisPoly: [],
        toast: '气象点查已开启：点击海图任意位置查看当前 UTC 时刻的风速、风向、气压与浪高',
      });
    }
  }

  async function probeWeatherPoint(lat: number, lon: number) {
    const atTime = state.aisAtTime || state.aisMeta?.time_range?.max_time || '2023-07-27 12:00:00';
    patch({ inspecting: true });
    try {
      const qs = new URLSearchParams({
        lat: lat.toFixed(5),
        lon: lon.toFixed(5),
        at_time: atTime,
      });
      const res = await apiGet<Era5PointResponse>(`/api/vts/weather/era5/point?${qs.toString()}`);
      patch({
        inspect: { kind: 'weather', point: res },
        mapContext: {
          type: 'point',
          label: `气象点查 ${lat.toFixed(2)}°N, ${lon.toFixed(2)}°E (${atTime.slice(5, 16)} UTC)`,
          payload: { ...res },
        },
      });
    } catch (error) {
      patch({ toast: error instanceof Error ? error.message : '气象点查失败' });
    } finally {
      patch({ inspecting: false });
    }
  }

  // =========================================================================
  // Round 2A B2: 独立台风叠加层与强度/同步回放 (B07-B12)
  // =========================================================================

  async function loadTyphoons(opts?: { basin?: string; year?: string; q?: string; force?: boolean }) {
    const nextBasin = opts?.basin !== undefined ? opts.basin : state.typhoonBasin;
    const nextYear = opts?.year !== undefined ? opts.year : state.typhoonYear;
    const nextQ = opts?.q !== undefined ? opts.q : state.typhoonSearch;
    if (!opts?.force && opts === undefined && state.typhoons.length > 0) return;

    patch({
      typhoonBasin: nextBasin,
      typhoonYear: nextYear,
      typhoonSearch: nextQ,
      typhoonLoading: true,
      typhoonError: '',
    });
    try {
      const qs = new URLSearchParams({ basin: nextBasin || 'ALL', limit: '150' });
      if (nextYear.trim()) qs.set('year', nextYear.trim());
      if (nextQ.trim()) qs.set('q', nextQ.trim());
      const res = await apiGet<{ typhoons: TyphoonSummary[] }>(`/api/vts/weather/typhoons?${qs.toString()}`);
      patch({ typhoons: res.typhoons || [], typhoonLoading: false });
    } catch (error) {
      patch({
        typhoonLoading: false,
        typhoonError: error instanceof Error ? error.message : '加载台风目录失败',
      });
    }
  }

  async function fetchTyphoonScreening(opts?: {
    stormSid?: string;
    mode?: TyphoonScreenMode;
    filterMode?: TyphoonFilterMode;
    maxDistanceNm?: number;
    page?: number;
    silent?: boolean;
  }) {
    const sid = opts?.stormSid || state.selectedTyphoon?.sid;
    if (!sid) return;
    const mode = opts?.mode ?? state.typhoonScreenMode;
    const filterMode = opts?.filterMode ?? state.typhoonFilterMode;
    const maxDistanceNm = opts?.maxDistanceNm ?? state.typhoonMaxDistanceNm;
    const page = Math.max(1, opts?.page ?? state.typhoonScreenPage);

    if (typhoonScreenAbort) typhoonScreenAbort.abort();
    const controller = new AbortController();
    typhoonScreenAbort = controller;
    const seq = ++typhoonScreenSeq;

    patch({
      typhoonScreenMode: mode,
      typhoonFilterMode: filterMode,
      typhoonMaxDistanceNm: maxDistanceNm,
      typhoonScreenPage: page,
      typhoonScreenLoading: !opts?.silent,
      typhoonScreenError: '',
    });

    const qs = new URLSearchParams({
      mode,
      filter_mode: filterMode,
      max_distance_nm: String(maxDistanceNm),
      page: String(page),
      page_size: '15',
    });
    if (mode === 'moment') {
      qs.set('at_time', state.aisAtTime || state.aisMeta?.time_range?.max_time || '');
      qs.set('max_age_min', String(state.aisMaxAgeMin));
    } else {
      if (state.aisWindowStart) qs.set('start_time', state.aisWindowStart);
      if (state.aisWindowEnd) qs.set('end_time', state.aisWindowEnd);
      qs.set('gap_minutes', String(state.aisGapMinutes));
    }
    appendBasicAisFilters(state.aisFilters, qs);

    try {
      const res = await apiGet<TyphoonScreenResponse>(
        `/api/vts/weather/typhoons/${encodeURIComponent(sid)}/vessels?${qs.toString()}`,
        { signal: controller.signal },
      );
      if (seq !== typhoonScreenSeq) return;
      patch({
        typhoonScreenData: res,
        typhoonScreenPage: res.page,
        typhoonScreenLoading: false,
        typhoonScreenError: '',
        mapContext: state.selectedTyphoon
          ? {
              type: 'typhoon',
              label: `台风 ${state.selectedTyphoon.name} · ${mode === 'moment' ? '当前帧' : '期间'} ${res.total_matched} 船`,
              payload: {
                sid: state.selectedTyphoon.sid,
                name: state.selectedTyphoon.name,
                screen_mode: mode,
                filter_mode: filterMode,
                total_matched: res.total_matched,
                ring_counts: res.ring_counts,
                at_time: state.aisAtTime,
              },
            }
          : state.mapContext,
      });
    } catch (error) {
      if (isAbortError(error) || seq !== typhoonScreenSeq) return;
      patch({
        typhoonScreenLoading: false,
        typhoonScreenError: errMsg(error, '查询台风影响船舶失败'),
      });
    }
  }

  function setTyphoonIncludeImpact(enabled: boolean) {
    patch({
      typhoonIncludeImpact: enabled,
      ...(!enabled ? { typhoonScreenData: null, typhoonScreenError: '', typhoonDistanceLink: null } : {}),
    });
    if (enabled && state.selectedTyphoon) {
      void fetchTyphoonScreening({ stormSid: state.selectedTyphoon.sid, page: 1 });
    }
  }

  function setTyphoonScreenMode(mode: TyphoonScreenMode) {
    patch({ typhoonScreenMode: mode, typhoonScreenPage: 1, typhoonIncludeImpact: true });
    if (state.selectedTyphoon) void fetchTyphoonScreening({ mode, page: 1 });
  }

  function setTyphoonFilterMode(filterMode: TyphoonFilterMode) {
    patch({ typhoonFilterMode: filterMode, typhoonScreenPage: 1, typhoonIncludeImpact: true });
    if (state.selectedTyphoon) void fetchTyphoonScreening({ filterMode, page: 1 });
  }

  function setTyphoonMaxDistanceNm(nm: number) {
    const clean = Math.max(10, Math.min(600, Math.round(nm)));
    patch({ typhoonMaxDistanceNm: clean, typhoonScreenPage: 1, typhoonIncludeImpact: true });
    if (state.selectedTyphoon) void fetchTyphoonScreening({ maxDistanceNm: clean, page: 1 });
  }

  function setTyphoonScreenPage(page: number) {
    const clean = Math.max(1, page);
    patch({ typhoonScreenPage: clean });
    if (state.selectedTyphoon) void fetchTyphoonScreening({ page: clean });
  }

  async function loadVesselExposure(
    mmsiOverride?: string,
    opts?: { openTray?: boolean; startTime?: string; endTime?: string; stormSid?: string | null },
  ) {
    const mmsi = (mmsiOverride || state.selectedVesselMmsi || '').trim();
    if (!mmsi) return;
    if (exposureAbort) exposureAbort.abort();
    const controller = new AbortController();
    exposureAbort = controller;
    const seq = ++exposureReqSeq;

    const startTime = opts?.startTime ?? state.aisWindowStart;
    const endTime = opts?.endTime ?? state.aisWindowEnd;
    const stormSid =
      opts?.stormSid !== undefined
        ? opts.stormSid
        : state.typhoonVisible && state.selectedTyphoon
          ? state.selectedTyphoon.sid
          : null;

    patch({
      vesselExposureLoading: true,
      vesselExposureError: '',
      ...(opts?.openTray ? { bottomTrayOpen: true, bottomTrayTab: 'exposure' } : {}),
    });

    const qs = new URLSearchParams({ gap_minutes: String(state.aisGapMinutes), max_points: '240' });
    if (startTime) qs.set('start_time', startTime);
    if (endTime) qs.set('end_time', endTime);
    if (stormSid) qs.set('storm', stormSid);

    try {
      const res = await apiGet<VesselExposureResponse>(
        `/api/vts/weather/vessel-exposure/${encodeURIComponent(mmsi)}?${qs.toString()}`,
        { signal: controller.signal },
      );
      if (seq !== exposureReqSeq) return;
      patch({
        vesselExposure: res,
        vesselExposureLoading: false,
        vesselExposureError: '',
        ...(opts?.openTray ? { bottomTrayOpen: true, bottomTrayTab: 'exposure' } : {}),
      });
    } catch (error) {
      if (isAbortError(error) || seq !== exposureReqSeq) return;
      patch({
        vesselExposureLoading: false,
        vesselExposureError: error instanceof Error ? error.message : '计算船舶沿途气象暴露失败',
      });
    }
  }

  function compareContextSignature(
    mmsis: string[],
    stormSid: string | null,
    startTime: string,
    endTime: string,
    gapMinutes: number,
  ): string {
    return `${stormSid || ''}|${startTime}|${endTime}|${gapMinutes}|${mmsis.join(',')}`;
  }

  function invalidateVesselCompare() {
    ++compareReqSeq;
    if (state.vesselCompare || state.vesselCompareLoading || state.vesselCompareError) {
      patch({ vesselCompare: null, vesselCompareLoading: false, vesselCompareError: '' });
    }
  }

  function setAisGapMinutes(gapMin: number) {
    const clean = Math.max(5, Math.min(360, Math.round(gapMin)));
    if (clean === state.aisGapMinutes) return;
    invalidateVesselCompare();
    patch({ aisGapMinutes: clean });
    schedulePersist();
    refreshPeriodLinkedViews({ includeAreaPeriod: false, includePeriodTyphoonScreen: true });
  }

  async function runVesselExposureCompare(mmsisOverride?: string[]) {
    const mmsis = (
      mmsisOverride && mmsisOverride.length > 0
        ? mmsisOverride
        : state.pinnedVessels.length > 0
          ? state.pinnedVessels.map((v) => v.mmsi)
          : (state.typhoonScreenData?.vessels || []).slice(0, 6).map((v) => v.mmsi)
    ).slice(0, 8);
    if (!mmsis.length) {
      patch({ toast: '请先收藏至少 1 艘船舶，或在台风筛查中产生候选船舶' });
      return;
    }
    const seq = ++compareReqSeq;
    const reqStorm = state.typhoonVisible && state.selectedTyphoon ? state.selectedTyphoon.sid : null;
    const reqStart = state.aisWindowStart || '';
    const reqEnd = state.aisWindowEnd || '';
    const reqGap = state.aisGapMinutes;
    const reqSig = compareContextSignature(mmsis, reqStorm, reqStart, reqEnd, reqGap);
    patch({ vesselCompareLoading: true, vesselCompareError: '' });
    try {
      const res = await api<VesselCompareResponse>(
        '/api/vts/weather/vessels-compare',
        {
          mmsis,
          start_time: reqStart || null,
          end_time: reqEnd || null,
          storm: reqStorm,
          gap_minutes: reqGap,
          wind_threshold_kt: 34.0,
          swh_threshold_m: 4.0,
        },
        { timeoutMs: 45000 },
      );
      // 校验上下文签名：若期间用户切换了台风、时间窗或断线阈值，直接丢弃旧响应
      const curStorm = state.typhoonVisible && state.selectedTyphoon ? state.selectedTyphoon.sid : null;
      const curSig = compareContextSignature(mmsis, curStorm, state.aisWindowStart || '', state.aisWindowEnd || '', state.aisGapMinutes);
      if (seq !== compareReqSeq || curSig !== reqSig) return;
      patch({
        vesselCompare: res,
        vesselCompareLoading: false,
        vesselCompareError: '',
      });
    } catch (error) {
      if (seq !== compareReqSeq) return;
      patch({
        vesselCompareLoading: false,
        vesselCompareError: error instanceof Error ? error.message : '多船环境暴露对比失败',
      });
    }
  }

  /** B26: 关键时刻定位还原——暂停回放、跳回精确 UTC 帧、绘制船-台风连线并加载沿途风浪多曲线 */
  function restoreTyphoonKeyMoment(params: {
    mmsi: string;
    aisTime: string;
    vesselLat: number;
    vesselLon: number;
    stormLat: number;
    stormLon: number;
    distanceNm: number;
    r34Ratio?: number | null;
    quadrant?: string | null;
    stormObsTime?: string | null;
    label?: string;
    loadExposure?: boolean;
  }) {
    const targetMs = parseUtcMs(params.aisTime);
    const curStartMs = parseUtcMs(state.aisWindowStart);
    const curEndMs = parseUtcMs(state.aisWindowEnd);
    let nextStart = state.aisWindowStart;
    let nextEnd = state.aisWindowEnd;
    if (targetMs != null && (curStartMs == null || curEndMs == null || targetMs < curStartMs || targetMs > curEndMs)) {
      const w = computeWindowAround(params.aisTime, '48h');
      nextStart = w.start;
      nextEnd = w.end;
    }

    const link: TyphoonDistanceLink = {
      mmsi: params.mmsi,
      vesselLat: params.vesselLat,
      vesselLon: params.vesselLon,
      stormLat: params.stormLat,
      stormLon: params.stormLon,
      distanceNm: params.distanceNm,
      r34Ratio: params.r34Ratio ?? null,
      quadrant: params.quadrant ?? null,
      label: params.label || '关键时刻',
      timeUtc: params.aisTime,
      stormObsTime: params.stormObsTime ?? null,
    };

    const bounds = boundsOfCoords([
      [params.vesselLon, params.vesselLat],
      [params.stormLon, params.stormLat],
    ]);

    patch({
      aisPlaybackPlaying: false,
      typhoonVisible: true,
      aisAtTime: params.aisTime,
      aisWindowStart: nextStart,
      aisWindowEnd: nextEnd,
      typhoonDistanceLink: link,
      selectedVesselMmsi: params.mmsi,
      ...(bounds ? { flyTo: nextFly({ bounds }) } : {}),
      toast: `已还原 ${params.mmsi} 的${link.label}（${params.aisTime.slice(5, 19)} UTC · 距台风中心 ${params.distanceNm.toFixed(1)} nm）`,
    });
    schedulePersist();

    void fetchAisSnapshot({ page: 1, silent: true });
    if (state.weatherField !== 'none' && targetMs != null) {
      lastWeatherHourKey = formatUtcString(Math.round(targetMs / 3600_000) * 3600_000).slice(0, 13);
      void fetchWeatherField({ atTime: params.aisTime, silent: true });
    }
    void selectVessel(params.mmsi, { flyIfPresent: false, openPanel: false, loadTrack: true, keepReturnContext: true });
    if (state.typhoonIncludeImpact && state.typhoonScreenMode === 'moment') {
      void fetchTyphoonScreening({ page: 1, silent: true });
    }
    if (params.loadExposure !== false) {
      void loadVesselExposure(params.mmsi, { openTray: true, startTime: nextStart, endTime: nextEnd });
    }
  }

  async function loadTyphoonDetail(
    storm: string,
    includeImpact = state.typhoonIncludeImpact,
    opts?: { fitBounds?: boolean },
  ) {
    const reqId = ++typhoonReqSeq;
    invalidateVesselCompare();
    const optimistic = state.typhoons.find((t) => t.sid === storm || t.name.toUpperCase() === storm.toUpperCase());
    patch({
      typhoonLoading: true,
      typhoonError: '',
      typhoonIncludeImpact: includeImpact,
      typhoonDistanceLink: null,
      ...(optimistic ? { selectedTyphoon: optimistic } : {}),
    });
    try {
      const res = await apiGet<{
        storm: TyphoonSummary;
        track: TyphoonTrackPoint[];
        ais_linked?: boolean;
        overlap_window?: { start: string; end: string } | null;
      }>(`/api/vts/weather/typhoons/${encodeURIComponent(storm)}`);
      if (reqId !== typhoonReqSeq) return;
      const track = res.track || [];
      const bounds = boundsOfCoords(track.map((p) => [p.lon, p.lat] as [number, number]));
      const mergedStorm: TyphoonSummary = {
        ...res.storm,
        ais_linked: res.ais_linked ?? res.storm.ais_linked,
        overlap_window: res.overlap_window ?? res.storm.overlap_window,
      };
      patch({
        typhoonVisible: true,
        selectedTyphoon: mergedStorm,
        typhoonTrack: track,
        typhoonScreenData: null,
        typhoonScreenPage: 1,
        typhoonScreenError: '',
        typhoonLoading: false,
        typhoonError: '',
        mapContext: {
          type: 'typhoon',
          label: `台风 ${mergedStorm.name}`,
          payload: {
            sid: mergedStorm.sid,
            name: mergedStorm.name,
            peak_wind_kt: mergedStorm.peak_wind_kt,
            min_pres_hpa: mergedStorm.min_pres_hpa,
            start_time: mergedStorm.start_time,
            end_time: mergedStorm.end_time,
            ais_linked: mergedStorm.ais_linked,
          },
        },
        ...(opts?.fitBounds && bounds ? { flyTo: nextFly({ bounds }) } : {}),
      });
      if (includeImpact) {
        void fetchTyphoonScreening({ stormSid: mergedStorm.sid, page: 1 });
      }
      if (state.vesselExposure) {
        void loadVesselExposure(state.vesselExposure.mmsi, { openTray: false, stormSid: mergedStorm.sid });
      }
    } catch (error) {
      if (reqId !== typhoonReqSeq) return;
      patch({
        typhoonTrack: [],
        typhoonScreenData: null,
        typhoonLoading: false,
        typhoonError: error instanceof Error ? error.message : '加载台风详情失败',
      });
    }
  }

  function flyToSelectedTyphoon() {
    if (!state.typhoonTrack.length) return;
    const bounds = boundsOfCoords(state.typhoonTrack.map((p) => [p.lon, p.lat]));
    if (bounds) patch({ typhoonVisible: true, flyTo: nextFly({ bounds }) });
  }

  function setTyphoonVisible(visible: boolean) {
    invalidateVesselCompare();
    patch({
      typhoonVisible: visible,
      ...(!visible ? { typhoonDistanceLink: null } : {}),
    });
  }

  /** B11/B12: 将全局 UTC 时间轴对齐至当前台风，并统一刷新快照、风场、选船详情/轨迹、分析选区与台风筛查 */
  function syncTimelineToTyphoon(opts?: { atPeak?: boolean; play?: boolean }) {
    const track = state.typhoonTrack;
    const storm = state.selectedTyphoon;
    if (!storm || track.length === 0) return;

    const firstMs = parseUtcMs(track[0].obs_time);
    const lastMs = parseUtcMs(track[track.length - 1].obs_time);
    if (firstMs == null || lastMs == null) return;

    let peakPt = track[0];
    let peakWind = -1;
    for (const p of track) {
      if ((p.max_wind_kt ?? -1) > peakWind) {
        peakWind = p.max_wind_kt ?? -1;
        peakPt = p;
      }
    }

    const aisMinMs = parseUtcMs(state.aisMeta?.time_range?.min_time);
    const aisMaxMs = parseUtcMs(state.aisMeta?.time_range?.max_time);
    const overlapsAis =
      Boolean(storm.ais_linked) && aisMinMs != null && aisMaxMs != null && firstMs <= aisMaxMs && lastMs >= aisMinMs;

    let winStart = formatUtcString(firstMs);
    let winEnd = formatUtcString(lastMs);
    let targetAt = opts?.atPeak ? peakPt.obs_time : track[0].obs_time;

    if (overlapsAis && aisMinMs != null && aisMaxMs != null) {
      const ovStart = Math.max(firstMs, aisMinMs);
      const ovEnd = Math.min(lastMs, aisMaxMs);
      winStart = formatUtcString(ovStart);
      winEnd = formatUtcString(ovEnd);
      const peakMs = parseUtcMs(peakPt.obs_time);
      if (opts?.atPeak && peakMs != null && peakMs >= ovStart && peakMs <= ovEnd) {
        targetAt = formatUtcString(peakMs);
      } else if (opts?.play) {
        targetAt = winStart;
      } else {
        targetAt = formatUtcString(Math.round((ovStart + ovEnd) / 2));
      }
    }

    const targetMs = parseUtcMs(targetAt);
    invalidateVesselCompare();
    patch({
      typhoonVisible: true,
      aisWindowPreset: 'custom',
      aisWindowStart: winStart,
      aisWindowEnd: winEnd,
      aisAtTime: targetAt,
      bottomTrayOpen: true,
      bottomTrayTab: opts?.play ? 'timeline' : 'typhoon',
      aisPlaybackPlaying: Boolean(opts?.play),
      toast: overlapsAis
        ? `已将时间轴同步至台风 ${storm.name}（与 AIS/ERA5 同步联动）`
        : `已将时间轴同步至台风 ${storm.name} 完整生命史（${storm.start_time.slice(0, 10)} ~ ${storm.end_time.slice(0, 10)} UTC）`,
    });
    schedulePersist();
    void fetchAisSnapshot({ page: 1, silent: true });
    if (state.weatherField !== 'none' && targetMs != null) {
      lastWeatherHourKey = formatUtcString(Math.round(targetMs / 3600_000) * 3600_000).slice(0, 13);
      void fetchWeatherField({ atTime: targetAt, silent: true });
    }
    if (state.selectedVesselMmsi) {
      void selectVessel(state.selectedVesselMmsi, { keepReturnContext: true, openPanel: false });
    }
    if (state.analysisRect) void fetchAnalysisRectMoment(1);
    refreshPeriodLinkedViews({
      start: winStart,
      end: winEnd,
      stormSid: storm.sid,
      includePeriodTyphoonScreen: true,
      includeSpatial: false,
    });
  }

  // =========================================================================
  // 导航与独立视野切换
  // =========================================================================

  function setActivePanel(panel: VtsPanelKey, sessionId?: string | null) {
    const nextPanel = state.activePanel === panel ? null : panel;
    if (nextPanel === null) {
      patch({ activePanel: null });
      return;
    }

    const wasRouting = state.mode === 's100';
    patch({ activePanel: nextPanel, clickMode: 'inspect', draftPolygon: [], draftRectCorner: null });

    if (nextPanel === 'route') {
      if (!wasRouting && state.currentViewport) {
        patch({ savedVesselViewport: state.currentViewport });
      }
      patch({ mode: 's100', flyTo: nextFly({ bounds: WUSONG_BOUNDS }) });
      void syncRecentPlans(true);
    } else if (nextPanel === 'vessels' || nextPanel === 'area' || nextPanel === 'fleet') {
      if (wasRouting) {
        const restore = state.savedVesselViewport;
        patch({
          mode: 'ais',
          aisLayerVisible: true,
          flyTo: restore
            ? nextFly({ center: restore.center, zoom: restore.zoom })
            : nextFly({ bounds: state.aisMeta?.bbox || AIS_COVERAGE_FALLBACK_BOUNDS }),
        });
      }
      if (!state.aisMeta && !state.aisMetaLoading) {
        void initAisWorkspace();
      }
    } else if (nextPanel === 'weather') {
      // 气象海况作为独立叠加面板，不强行切走船位或清空固定船舶
      void loadTyphoons();
    } else if (nextPanel === 'decisions') {
      void loadDecisions(sessionId, { page: 1 });
    }
  }

  function setRouteSubTab(routeSubTab: RouteSubTab) {
    patch({ routeSubTab, clickMode: 'inspect', draftPolygon: [] });
  }

  function setBasemap(basemap: BasemapStyle) {
    patch({
      basemap,
      layersOn: { ...state.layersOn, osm: basemap === 'osm' },
    });
  }

  async function probePoint(lat: number, lon: number) {
    patch({
      flyTo: nextFly({ center: [lon, lat], zoom: 13.4 }),
      inspecting: true,
    });
    const d = parseFiniteNumber(state.ownShip.draftM, 7.5);
    const t = parseFiniteNumber(state.ownShip.tideM, 0.5);
    const m = parseFiniteNumber(state.ownShip.safetyMarginM, 0.8);
    const qs = new URLSearchParams({
      lat: String(lat),
      lon: String(lon),
      draft_m: String(d),
      tide_m: String(t),
      safety_margin_m: String(m),
    });
    try {
      const res = await api<Omit<PointInspectResult, 'kind' | 'lat' | 'lon' | 'feature'>>(
        `/api/chart/depth?${qs.toString()}`,
      );
      patch({
        inspect: { kind: 'chart', lat, lon, feature: null, ...res },
        mapContext: {
          type: 'point',
          label: `测点 ${lat.toFixed(4)}, ${lon.toFixed(4)}`,
          payload: { lat, lon, depth: res.depth },
        },
      });
    } catch {
      patch({ toast: '查询该坐标水深失败' });
    } finally {
      patch({ inspecting: false });
    }
  }

  function startPolygonDraw() {
    patch({
      mode: 's100',
      clickMode: 'draw_nogo_poly',
      draftPolygon: [],
      toast: '请在海图上依次点击多边形禁航区顶点，双击或点击顶部“完成闭合”结束',
    });
  }

  function addPolygonVertex(lat: number, lon: number) {
    patch({ draftPolygon: [...state.draftPolygon, [lat, lon]] });
  }

  function undoPolygonVertex() {
    if (!state.draftPolygon.length) return;
    patch({ draftPolygon: state.draftPolygon.slice(0, -1) });
  }

  function finishPolygonDraw() {
    if (state.draftPolygon.length < 3) {
      patch({ toast: '多边形禁航区至少需要 3 个顶点，请继续在图上点击选点' });
      return;
    }
    const id = `NG_P${nogoSeq++}`;
    const vertices = state.draftPolygon.map(([lat, lon]) => [lat, lon] as [number, number]);
    patch({
      noGoZones: [
        ...state.noGoZones,
        {
          id,
          label: `多边形禁航区 ${id}`,
          kind: 'polygon',
          polygon: vertices,
        },
      ],
      scenarioVersion: state.scenarioVersion + 1,
      scenarioDirtyNote: '新增多边形禁航区',
      shieldDecision: null,
      draftPolygon: [],
      clickMode: 'inspect',
      toast: `已闭合多边形禁航区 ${id}（${vertices.length} 个顶点）`,
    });
  }

  function cancelInteractionMode() {
    patch({ clickMode: 'inspect', draftPolygon: [], draftRectCorner: null, draftAnalysisPoly: [] });
  }

  function toggleMeasureMode() {
    if (state.clickMode === 'measure') {
      patch({ clickMode: 'inspect' });
    } else {
      patch({
        clickMode: 'measure',
        draftPolygon: [],
        draftRectCorner: null,
        toast: '海图测距已开启：依次点击测量距离与真方位，双击或按 Esc 结束',
      });
    }
  }

  function addMeasurePoint(lat: number, lon: number) {
    const last = state.measurePoints[state.measurePoints.length - 1];
    if (last && Math.abs(last[0] - lat) < 1e-5 && Math.abs(last[1] - lon) < 1e-5) return;
    patch({ measurePoints: [...state.measurePoints, [lat, lon]] });
  }

  function undoMeasurePoint() {
    if (!state.measurePoints.length) return;
    patch({ measurePoints: state.measurePoints.slice(0, -1) });
  }

  function clearMeasure() {
    patch({ measurePoints: [], clickMode: state.clickMode === 'measure' ? 'inspect' : state.clickMode });
  }

  function openBottomTray(tab?: BottomTrayTab) {
    const nextTab = tab ?? state.bottomTrayTab;
    patch({ bottomTrayOpen: true, bottomTrayTab: nextTab });
    if (nextTab === 'profile') {
      const activePlan = state.plans.find((p) => p.plan_id === state.selectedPlanId);
      if (activePlan && state.routeProfile?.plan_id !== activePlan.plan_id) {
        void loadRouteProfile(activePlan);
      }
    }
  }

  function closeBottomTray() {
    patch({ bottomTrayOpen: false, timelinePlaying: false, aisPlaybackPlaying: false, profileHoverCoord: null });
  }

  function setBottomTrayTab(tab: BottomTrayTab) {
    patch({ bottomTrayTab: tab, bottomTrayOpen: true, timelinePlaying: false });
    if (tab === 'profile') {
      const activePlan = state.plans.find((p) => p.plan_id === state.selectedPlanId);
      if (activePlan && state.routeProfile?.plan_id !== activePlan.plan_id) {
        void loadRouteProfile(activePlan);
      }
    }
  }

  return {
    subscribe: (fn: () => void) => {
      listeners.add(fn);
      return () => {
        listeners.delete(fn);
      };
    },
    snapshot: () => state,
    patch,
    setActivePanel,
    setRouteEngineMode,
    setRouteSubTab,
    setBasemap,
    sendMapCommand: (kind: MapCommand['kind']) => patch({ mapCommand: { nonce: ++cmdNonce, kind } }),
    flyToBounds: (bounds: [number, number, number, number]) => patch({ flyTo: nextFly({ bounds }) }),
    flyToPoint: (lon: number, lat: number, zoom = 11.2) => patch({ flyTo: nextFly({ center: [lon, lat], zoom }) }),
    probePoint,
    openCopilot: () => patch({ copilotOpen: true }),
    closeCopilot: () => patch({ copilotOpen: false }),
    toggleCopilot: () => patch({ copilotOpen: !state.copilotOpen }),
    setClickMode: (clickMode: ClickMode) =>
      patch({
        clickMode,
        ...(clickMode === 'draw_nogo_poly' ? { draftPolygon: [] } : {}),
        ...(clickMode === 'draw_analysis_rect' ? { draftRectCorner: null } : {}),
      }),
    toggleMeasureMode,
    addMeasurePoint,
    undoMeasurePoint,
    clearMeasure,
    loadRouteProfile,
    openBottomTray,
    closeBottomTray,
    setBottomTrayTab,
    setProfileHoverCoord: (profileHoverCoord: [number, number] | null) => patch({ profileHoverCoord }),
    setTimelineProgress: (p: number) => patch({ timelineProgress: Math.max(0, Math.min(1, p)) }),
    setTimelinePlaying: (timelinePlaying: boolean) => patch({ timelinePlaying }),
    setTimelineSpeed: (timelineSpeed: number) => patch({ timelineSpeed }),
    setAisPlaybackPlaying: (aisPlaybackPlaying: boolean) => {
      const wasPlaying = state.aisPlaybackPlaying;
      patch({ aisPlaybackPlaying });
      // A07: 暂停回放时强制同步最终帧快照、气象、船卡及当前帧台风筛查，确保画面 100% 一致
      if (wasPlaying && !aisPlaybackPlaying && state.aisAtTime) {
        void fetchAisSnapshot({ page: 1, silent: true });
        if (state.weatherField !== 'none') void fetchWeatherField({ atTime: state.aisAtTime, silent: true });
        if (state.selectedVesselMmsi) {
          void selectVessel(state.selectedVesselMmsi, { keepReturnContext: true, openPanel: false });
        }
        if (state.analysisRect) void fetchAnalysisRectMoment(state.analysisRect.momentPage);
        if (state.typhoonVisible && state.selectedTyphoon && state.typhoonIncludeImpact && state.typhoonScreenMode === 'moment') {
          void fetchTyphoonScreening({ page: 1, silent: true });
        }
      }
    },
    setAisPlaybackSpeed: (aisPlaybackSpeed: number) => patch({ aisPlaybackSpeed }),
    setAisLayerVisible: (aisLayerVisible: boolean) => {
      patch({ aisLayerVisible });
      if (aisLayerVisible && !state.aisSnapshot && state.aisMeta) void fetchAisSnapshot({ page: 1 });
    },
    setAisTrackSpeedColor: (aisTrackSpeedColor: boolean) => patch({ aisTrackSpeedColor }),
    cancelInteractionMode,
    setCursorLatLon: (cursorLatLon: [number, number] | null) => patch({ cursorLatLon }),
    toggleLayer: (key: LayerToggleKey) => patch({ layersOn: { ...state.layersOn, [key]: !state.layersOn[key] } }),

    // AIS v2 actions
    initAisWorkspace,
    fetchAisSnapshot,
    onMapViewportChange,
    setAisFilters,
    resetAisFilters,
    setAisListPage,
    setAisMaxAgeMin,
    setAisGapMinutes,
    flyToAisCoverage,
    flyToPortPreset,
    selectVessel,
    loadSelectedVesselTrack,
    jumpToVesselNearestTime,
    backFromVesselDetail,
    pinVessel,
    createVesselGroup,
    deleteVesselGroup,
    setActiveVesselGroup,
    assignVesselToGroup,
    unpinVessel,
    togglePinnedVisibility,
    clearPinnedVessels,
    pinBatchVessels,
    toggleFollowVessel,
    setAreaSubTab,
    startAnalysisRectDraw,
    setAnalysisCircleRadiusNm,
    startAnalysisCircleDraw,
    setAnalysisCircle,
    startAnalysisPolyDraw,
    addAnalysisPolyVertex,
    undoAnalysisPolyVertex,
    finishAnalysisPolyDraw,
    setDraftRectCorner,
    setAnalysisRectBbox,
    setAnalysisRectTab,
    setAnalysisRectPage,
    clearAnalysisRect,
    saveCurrentStudyArea,
    loadSavedStudyArea,
    deleteSavedStudyArea,
    fetchSpatialGrid,
    setSpatialGridVisible,
    setSpatialGridMetric,
    setSpatialGridCellDeg,
    setSpatialGridScope,
    selectSpatialGridCell,
    clearSelectedGridCell,
    fetchAreaTrend,
    setAreaTrendBucket,
    setAreaTrendRange,
    fetchAreaFlowDwell,
    exportAreaFlowDwell,
    generateAreaReport,
    closeAreaReportModal,
    setCompareKind,
    setCompareMetric,
    setCompareCellDeg,
    setDeltaLayerVisible,
    setTyphoonCompareDiffView,
    runPeriodCompare,
    runAreaCompare,
    runTyphoonCompare,
    clearCompareResults,
    saveCurrentAnalysis,
    restoreSavedAnalysis,
    deleteSavedAnalysis,
    setShowDataCoverage,
    focusDataCoverage,
    openAreaPanel,
    setAisAtTime,
    setAisWindowPreset,
    setAisCustomWindow,
    stepAisTimeMinutes,

    // S-100 routing actions
    updateOwnShip: (changes: Partial<OwnShipState>) => {
      const affectsRouting =
        'draftM' in changes ||
        'tideM' in changes ||
        'speedKn' in changes ||
        'safetyMarginM' in changes ||
        'position' in changes ||
        'destination' in changes;
      patch({
        ownShip: { ...state.ownShip, ...changes },
        ...(affectsRouting
          ? {
              scenarioVersion: state.scenarioVersion + 1,
              scenarioDirtyNote: '本船吃水/潮高/航速参数已更新',
              shieldDecision: null,
            }
          : {}),
      });
    },
    setOwnShipPosition: (position: [number, number]) =>
      patch({
        ownShip: { ...state.ownShip, position },
        scenarioVersion: state.scenarioVersion + 1,
        scenarioDirtyNote: '本船起航船位已调整',
        shieldDecision: null,
        showEndpoints: true,
        clickMode: 'inspect',
        toast: `已更新本船「${state.ownShip.name}」船位：${position[0].toFixed(4)}, ${position[1].toFixed(4)}`,
      }),
    setOwnShipDestination: (destination: [number, number]) =>
      patch({
        ownShip: { ...state.ownShip, destination },
        scenarioVersion: state.scenarioVersion + 1,
        scenarioDirtyNote: '目的航路点已调整',
        shieldDecision: null,
        showEndpoints: true,
        clickMode: 'inspect',
        toast: `已更新本船目的航路点：${destination[0].toFixed(4)}, ${destination[1].toFixed(4)}`,
      }),
    swapOwnShipDirection: () => {
      const prevPos = state.ownShip.position;
      const prevDest = state.ownShip.destination;
      patch({
        ownShip: { ...state.ownShip, position: prevDest, destination: prevPos },
        scenarioVersion: state.scenarioVersion + 1,
        scenarioDirtyNote: '起终点上下水方向已互换',
        shieldDecision: null,
        showEndpoints: true,
        toast: '已互换本船当前船位与目的航路点（切换上下水单向航道方向）',
      });
    },
    flyToWusong: () => patch({ mode: 's100', flyTo: nextFly({ bounds: WUSONG_BOUNDS }) }),
    addTargetShip: (lat: number, lon: number) => {
      const idx = targetSeq++;
      const id = `VIS_${String(idx).padStart(3, '0')}`;
      const newShip: TargetShip = {
        id,
        name: `会遇他船${idx}`,
        ship_type: 'cargo',
        lat,
        lon,
        cog: 295,
        sog: 8.0,
        avoid_side: 'astern',
      };
      patch({
        targetShips: [...state.targetShips, newShip],
        selectedTargetId: id,
        scenarioVersion: state.scenarioVersion + 1,
        scenarioDirtyNote: `新增会遇他船 ${newShip.name}`,
        shieldDecision: null,
        clickMode: 'inspect',
        toast: `已在海图放置周边他船「${newShip.name}」`,
      });
    },
    selectTargetShip: (id: string) => {
      const found = state.targetShips.find((t) => t.id === id);
      patch({
        selectedTargetId: id,
        ...(found ? { flyTo: nextFly({ center: [found.lon, found.lat], zoom: 12.4 }) } : {}),
      });
    },
    updateTargetShip: (id: string, changes: Partial<TargetShip>) => {
      const affectsRouting =
        'lat' in changes || 'lon' in changes || 'cog' in changes || 'sog' in changes || 'avoid_side' in changes;
      patch({
        targetShips: state.targetShips.map((t) => (t.id === id ? { ...t, ...changes } : t)),
        ...(affectsRouting
          ? {
              scenarioVersion: state.scenarioVersion + 1,
              scenarioDirtyNote: '会遇他船航向/航速/避让策略已更新',
              shieldDecision: null,
            }
          : {}),
      });
    },
    removeTargetShip: (id: string) =>
      patch({
        targetShips: state.targetShips.filter((t) => t.id !== id),
        selectedTargetId: state.selectedTargetId === id ? '' : state.selectedTargetId,
        scenarioVersion: state.scenarioVersion + 1,
        scenarioDirtyNote: '已移除会遇他船',
        shieldDecision: null,
      }),
    setCircleRadiusNm: (circleRadiusNm: string) => patch({ circleRadiusNm }),
    startPolygonDraw,
    addPolygonVertex,
    undoPolygonVertex,
    finishPolygonDraw,
    addCircleNoGoZone: (lat: number, lon: number) => {
      const radiusNm = Math.max(0.05, Math.min(5, parseFiniteNumber(state.circleRadiusNm, 0.25)));
      const id = `NG_C${nogoSeq++}`;
      patch({
        noGoZones: [
          ...state.noGoZones,
          { id, label: `圆形禁航区 ${id}`, kind: 'circle', lat, lon, radius_nm: radiusNm },
        ],
        scenarioVersion: state.scenarioVersion + 1,
        scenarioDirtyNote: `新增圆形禁航区 ${id}`,
        shieldDecision: null,
        clickMode: 'inspect',
        toast: `已添加半径 ${radiusNm}nm 的圆形禁航区 ${id}`,
      });
    },
    removeNoGoZone: (id: string) =>
      patch({
        noGoZones: state.noGoZones.filter((z) => z.id !== id),
        scenarioVersion: state.scenarioVersion + 1,
        scenarioDirtyNote: '已移除临时禁航区',
        shieldDecision: null,
      }),
    clearNoGoZones: () =>
      patch({
        noGoZones: [],
        draftPolygon: [],
        clickMode: 'inspect',
        scenarioVersion: state.scenarioVersion + 1,
        scenarioDirtyNote: '已清空临时禁航区',
        shieldDecision: null,
      }),
    resetWusongPreset: () =>
      patch({
        mode: 's100',
        clickMode: 'inspect',
        draftPolygon: [],
        ownShip: cloneDefaultOwnShip(),
        targetShips: [{ ...DEFAULT_TARGET }],
        selectedTargetId: '',
        noGoZones: [],
        scenarioVersion: state.scenarioVersion + 1,
        scenarioDirtyNote: '已恢复吴淞口标准预设',
        shieldDecision: null,
        showEndpoints: true,
        flyTo: nextFly({ bounds: WUSONG_BOUNDS }),
        toast: '已恢复吴淞口标准受控本船与横穿他船预设',
      }),
    clearRoutes: () =>
      patch({
        plans: [],
        selectedPlanId: '',
        routeProfile: null,
        profileHoverCoord: null,
        bottomTrayOpen: false,
        timelinePlaying: false,
        shieldDecision: null,
        planError: '',
        mapContext: state.mapContext?.type === 'plan' ? null : state.mapContext,
      }),
    removePlan: (planId: string) => {
      const next = state.plans.filter((p) => p.plan_id !== planId);
      const nextSelected = state.selectedPlanId === planId ? next[0]?.plan_id || '' : state.selectedPlanId;
      patch({
        plans: next,
        selectedPlanId: nextSelected,
        shieldDecision: state.selectedPlanId === planId ? null : state.shieldDecision,
        mapContext:
          state.mapContext?.type === 'plan' && state.mapContext.payload.plan_id === planId ? null : state.mapContext,
      });
    },
    selectPlan,
    setInspect: (inspect: InspectPayload) => patch({ inspect }),
    setInspecting: (inspecting: boolean) => patch({ inspecting }),
    setMapContext: (mapContext: MapContextChip | null) => patch({ mapContext }),
    clearToast: () => patch({ toast: '' }),
    applyMapAction,
    replayTurnOverlays,
    loadDecisions,
    deleteDecision,
    clearDecisions,
    reviewDecision,
    replayDecisionOnMap,
    planRoutes,
    validateShield,
    loadTyphoons,
    loadTyphoonDetail,
    flyToSelectedTyphoon,
    setTyphoonVisible,
    syncTimelineToTyphoon,
    fetchTyphoonScreening,
    setTyphoonIncludeImpact,
    setTyphoonScreenMode,
    setTyphoonFilterMode,
    setTyphoonMaxDistanceNm,
    setTyphoonScreenPage,
    setTyphoonDistanceLink: (typhoonDistanceLink: TyphoonDistanceLink | null) => patch({ typhoonDistanceLink }),
    restoreTyphoonKeyMoment,
    loadVesselExposure,
    runVesselExposureCompare,
    runCleanVesselTrack,
    setCleanedTrackVisible,
    clearCleanedTrack,
    runSeakeepingAssessment,
    setSeakeepingVisible,
    clearSeakeeping,
    loadAvoidanceScenarios,
    runTyphoonAvoidancePlan,
    setAvoidanceOrigin,
    setAvoidanceDest,
    swapAvoidanceDirection,
    flyToOffshoreAvoidance,
    setAvoidanceVisible,
    clearAvoidancePlan,
    clearVesselCompare: () => patch({ vesselCompare: null, vesselCompareError: '' }),
    setTrackHoverTimeUtc: (trackHoverTimeUtc: string | null) => patch({ trackHoverTimeUtc }),
    setWeatherField,
    setWeatherArrowsVisible,
    setWeatherOpacity,
    setWindUnit,
    toggleWeatherProbeMode,
    probeWeatherPoint,
  };
}

export const vtsStore = createVtsStore();

export function useVtsStore() {
  return useSyncExternalStore(vtsStore.subscribe, vtsStore.snapshot);
}
