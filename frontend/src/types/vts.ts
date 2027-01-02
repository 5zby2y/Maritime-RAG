export type VtsMode = 's100' | 'ais';

export type VtsPanelKey =
  | 'vessels'
  | 'area'
  | 'fleet'
  | 'weather'
  | 'route'
  | 'decisions'
  | 'layers'
  | null;

export type RouteSubTab = 'own' | 'targets' | 'nogo';

export type RouteEngineMode = 's100' | 'avoidance';

export type BasemapStyle = 'chart' | 'osm';

export interface MapCommand {
  nonce: number;
  kind: 'zoom_in' | 'zoom_out' | 'reset_north';
}

export type ClickMode =
  | 'inspect'
  | 'own_pos'
  | 'own_dest'
  | 'avoid_origin'
  | 'avoid_dest'
  | 'add_target'
  | 'draw_nogo_poly'
  | 'add_nogo_circle'
  | 'draw_analysis_rect'
  | 'draw_analysis_circle'
  | 'draw_analysis_poly'
  | 'weather_probe'
  | 'measure';

export type LayerToggleKey =
  | 'osm'
  | 'depth'
  | 'soundings'
  | 'corridor'
  | 'arrows'
  | 'anchorage'
  | 'restricted'
  | 'hazards'
  | 'aids'
  | 's102frame';

export type BottomTrayTab = 'profile' | 'timeline' | 'speed' | 'typhoon' | 'exposure' | 'trend';

export type SpatialGridMetric = 'density' | 'activity_hours' | 'distance_nm' | 'mean_speed';
export type SpatialGridScope = 'all' | 'area' | 'viewport';

export interface SpatialGridCell {
  cell_id: string;
  gx: number;
  gy: number;
  bbox: [number, number, number, number];
  center_lon: number;
  center_lat: number;
  vessel_count: number;
  point_count: number;
  activity_hours: number;
  distance_nm: number;
  mean_speed_kn: number | null;
  speed_sample_count: number;
  speed_valid_hours: number;
  dominant_ship_class: string | null;
  ship_type_counts: Record<string, number>;
}

export interface SpatialGridResponse {
  dataset: string;
  timezone: string;
  coverage_status: 'covered' | 'outside_coverage' | 'outside_time_range';
  shape: 'rectangle' | 'circle' | 'polygon';
  bbox: [number, number, number, number];
  cell_deg: number;
  gap_minutes: number;
  time_window: { start_time: string; end_time: string };
  metric: SpatialGridMetric;
  methodology: Record<string, string>;
  totals: {
    total_vessels: number;
    total_cells: number;
    total_activity_hours: number;
    total_distance_nm: number;
    excluded_gap_hours: number;
    excluded_gap_count: number;
  };
  value_stats: { min: number | null; max: number | null; p95: number | null };
  cells: SpatialGridCell[];
}

export interface SpatialGridCellVessel {
  mmsi: string;
  ship_class: string;
  point_count: number;
  activity_hours: number;
  distance_nm: number;
  mean_speed_kn: number | null;
  first_seen: string | null;
  last_seen: string | null;
}

export interface SpatialGridCellDetailResponse {
  timezone: string;
  time_window: { start_time: string; end_time: string };
  cell_deg: number;
  gap_minutes: number;
  cell: SpatialGridCell;
  total_vessels: number;
  page: number;
  page_size: number;
  total_pages: number;
  vessels: SpatialGridCellVessel[];
}

export interface AreaTrendBucket {
  bucket_time: string;
  data_status: 'ok' | 'zero' | 'no_data';
  vessel_count: number | null;
  point_count: number;
  activity_hours: number | null;
  distance_nm: number | null;
  mean_speed_kn: number | null;
}

export interface AreaTrendResponse {
  dataset: string;
  timezone: string;
  bucket: 'hour' | 'day';
  shape: 'rectangle' | 'circle' | 'polygon';
  bbox: [number, number, number, number];
  time_window: { start_time: string; end_time: string };
  dataset_time_range?: { min_time?: string | null; max_time?: string | null } | null;
  gap_minutes: number;
  summary: {
    total_buckets: number;
    covered_buckets: number;
    zero_buckets: number;
    no_data_buckets: number;
    peak_vessels: number;
    total_activity_hours: number;
  };
  buckets: AreaTrendBucket[];
}

export interface SavedStudyArea {
  id: string;
  name: string;
  shape: 'rectangle' | 'circle' | 'polygon';
  bbox: [number, number, number, number];
  polygon?: [number, number][];
  circle?: { lat: number; lon: number; radius_nm: number };
  createdAt: string;
}

// ===== Round 3B: C10-C11 进出停留、C13 报告、C14-C18 对比与航路偏移、C19 分析存档 =====

export interface AreaFlowSummary {
  total_vessels: number;
  total_entries: number;
  total_exits: number;
  total_transits: number;
  vessels_with_entry: number;
  vessels_with_exit: number;
  vessels_with_transit: number;
  started_inside_vessels: number;
  ended_inside_vessels: number;
  gap_broken_visits: number;
}

export interface AreaDwellSummary {
  dwell_speed_kn: number;
  min_dwell_minutes: number;
  dwelling_vessel_count: number;
  total_inside_hours: number;
  total_dwell_hours: number;
  mean_inside_hours: number;
  mean_dwell_hours: number;
  median_dwell_hours: number;
  max_dwell_hours: number;
}

export interface AreaFlowDwellVessel {
  mmsi: string;
  ship_class: string;
  latest_status: string;
  inside_points: number;
  first_inside: string | null;
  last_inside: string | null;
  entries: number;
  exits: number;
  transits: number;
  started_inside: boolean;
  ended_inside: boolean;
  inside_hours: number;
  dwell_hours: number;
  is_dwelling: boolean;
  inside_dist_nm: number;
  mean_speed_kn: number | null;
}

export interface AreaFlowDwellResponse {
  dataset: string;
  timezone: string;
  coverage_status: 'covered' | 'outside_coverage' | 'outside_time_range';
  shape: 'rectangle' | 'circle' | 'polygon';
  bbox: [number, number, number, number];
  area_nm2: number;
  time_window: { start_time: string; end_time: string };
  gap_minutes: number;
  scope?: 'all' | 'dwelling';
  flow_summary: AreaFlowSummary;
  dwell_summary: AreaDwellSummary;
  methodology: string;
  total_vessels: number;
  all_vessels_count?: number;
  dwelling_vessels_count?: number;
  page: number;
  page_size: number;
  total_pages: number;
  vessels: AreaFlowDwellVessel[];
  dwelling_vessels: AreaFlowDwellVessel[];
}

export interface AreaReportResponse {
  timezone: string;
  generated_at_utc: string;
  area_name: string;
  shape: 'rectangle' | 'circle' | 'polygon';
  bbox: [number, number, number, number];
  area_nm2: number;
  coverage_status: string;
  time_window: { start_time: string; end_time: string };
  gap_minutes: number;
  overview: {
    total_vessels: number;
    total_points: number;
    total_activity_hours: number;
    total_distance_nm: number;
    weighted_mean_speed_kn: number | null;
    excluded_gap_hours: number;
    excluded_gap_count: number;
    ship_type_counts: Record<string, number>;
    status_counts: Record<string, number>;
  };
  flow_summary: AreaFlowSummary;
  dwell_summary: AreaDwellSummary;
  trend: {
    bucket: 'hour' | 'day';
    summary: AreaTrendResponse['summary'];
    buckets: AreaTrendBucket[];
  };
  hotspot_cells: SpatialGridCell[];
  top_vessels: AisAreaPeriodVessel[];
  dwelling_vessels: AreaFlowDwellVessel[];
  methodology: {
    area: string;
    flow_dwell: string;
    grid: Record<string, string>;
  };
  markdown_report: string;
}

export interface DeltaGridCell {
  cell_id: string;
  gx: number;
  gy: number;
  bbox: [number, number, number, number];
  center_lon: number;
  center_lat: number;
  val_a: number;
  val_b: number;
  delta: number;
  pct_change: number | null;
  vessels_a: number;
  vessels_b: number;
  hours_a: number;
  hours_b: number;
  dist_a: number;
  dist_b: number;
  speed_a: number | null;
  speed_b: number | null;
}

export interface CorridorAxisBin {
  band: string;
  center: number;
  val_a: number;
  val_b: number;
  delta: number;
}

export interface CorridorShiftInfo {
  centroid: {
    from_lon: number;
    from_lat: number;
    to_lon: number;
    to_lat: number;
    shift_nm: number;
    bearing_deg: number;
    direction_label: string;
  } | null;
  lon_profile: CorridorAxisBin[];
  lat_profile: CorridorAxisBin[];
  top_increased_cells: DeltaGridCell[];
  top_decreased_cells: DeltaGridCell[];
}

export interface SpatialKpiDeltas {
  vessels_delta: number | null;
  vessels_pct: number | null;
  activity_hours_delta: number | null;
  activity_hours_pct: number | null;
  distance_nm_delta: number | null;
  distance_nm_pct: number | null;
  mean_speed_delta: number | null;
}

export interface SpatialRateComparison {
  activity_hours_per_hour_a: number | null;
  activity_hours_per_hour_b: number | null;
  activity_hours_rate_pct: number | null;
  distance_nm_per_hour_a: number | null;
  distance_nm_per_hour_b: number | null;
  distance_nm_rate_pct: number | null;
}

export interface SavedAreaGeometrySpec {
  name: string;
  bbox?: [number, number, number, number];
  polygon?: [number, number][];
  circle?: { lat: number; lon: number; radius_nm: number };
}

export interface SpatialStageTotals {
  total_vessels: number;
  total_cells: number;
  total_activity_hours: number;
  total_distance_nm: number;
  weighted_mean_speed_kn?: number | null;
  excluded_gap_hours: number;
  excluded_gap_count: number;
}

export interface PeriodCompareResponse {
  timezone: string;
  mode: 'dual_period';
  comparable?: boolean;
  incomparable_reason?: string | null;
  effective_hours_a?: number;
  effective_hours_b?: number;
  duration_truncated?: boolean;
  vessels_comparable?: boolean;
  comparability_note?: string | null;
  rate_comparison?: SpatialRateComparison;
  shape: 'rectangle' | 'circle' | 'polygon';
  bbox: [number, number, number, number];
  cell_deg: number;
  gap_minutes: number;
  metric: SpatialGridMetric;
  period_a: {
    label: string;
    coverage_status: string;
    requested_hours?: number;
    effective_hours?: number;
    time_window: { start_time: string; end_time: string };
    totals: SpatialStageTotals;
    ship_type_counts: Record<string, number>;
  };
  period_b: {
    label: string;
    coverage_status: string;
    requested_hours?: number;
    effective_hours?: number;
    time_window: { start_time: string; end_time: string };
    totals: SpatialStageTotals;
    ship_type_counts: Record<string, number>;
  };
  kpi_deltas: SpatialKpiDeltas;
  delta_stats: {
    max_abs: number;
    p95_abs: number;
    increased_cells: number;
    decreased_cells: number;
    unchanged_cells: number;
  };
  delta_cells: DeltaGridCell[];
  corridor_shift: CorridorShiftInfo;
}

export interface AreaCompareSide {
  name: string;
  shape: 'rectangle' | 'circle' | 'polygon';
  bbox: [number, number, number, number];
  area_nm2: number;
  coverage_status: string;
  time_window: { start_time: string; end_time: string };
  totals: SpatialStageTotals;
  ship_type_counts: Record<string, number>;
  flow_summary: AreaFlowSummary;
  dwell_summary: AreaDwellSummary;
  vessels_per_100nm2: number | null;
  hours_per_100nm2: number | null;
}

export interface AreaCompareResponse {
  timezone: string;
  mode: 'dual_area';
  comparable?: boolean;
  incomparable_reason?: string | null;
  time_window: { start_time: string; end_time: string };
  gap_minutes: number;
  area_a: AreaCompareSide;
  area_b: AreaCompareSide;
  deltas: {
    vessels_delta: number | null;
    vessels_pct: number | null;
    activity_hours_delta: number | null;
    activity_hours_pct: number | null;
    distance_nm_delta: number | null;
    distance_nm_pct: number | null;
    vessels_per_100nm2_delta: number | null;
    dwell_hours_delta: number | null;
    transits_delta: number | null;
  };
}

export interface TyphoonStageCard {
  label: string;
  duration_hours: number;
  effective_hours?: number;
  coverage_status: string;
  time_window: { start_time: string; end_time: string };
  totals: SpatialStageTotals;
  ship_type_counts: Record<string, number>;
}

export type TyphoonImpactMode = 'r34' | 'radius' | 'custom';

export interface TyphoonImpactDetection {
  mode: TyphoonImpactMode;
  matched: boolean;
  criterion_label: string;
  impact_radius_nm?: number | null;
  buffer_hours: number;
  hit_points: number;
  closest_dist_nm?: number | null;
  closest_time_utc?: string | null;
  peak_wind_in_impact_kt?: number | null;
  used_fallback_r34: boolean;
  impact_start_utc: string;
  impact_end_utc: string;
}

export interface TyphoonStageDiff {
  comparable?: boolean;
  incomparable_reason?: string | null;
  effective_hours_a?: number;
  effective_hours_b?: number;
  duration_truncated?: boolean;
  delta_normalized_by_duration?: boolean;
  vessels_comparable?: boolean;
  comparability_note?: string | null;
  rate_comparison?: SpatialRateComparison;
  metric: SpatialGridMetric;
  kpi_deltas: SpatialKpiDeltas;
  delta_stats: {
    max_abs: number;
    p95_abs: number;
    increased_cells: number;
    decreased_cells: number;
    unchanged_cells: number;
  };
  delta_cells: DeltaGridCell[];
  corridor_shift: CorridorShiftInfo;
}

export interface TyphoonCompareResponse {
  timezone: string;
  mode: 'typhoon_stages';
  status: 'ok' | 'outside_coverage';
  message?: string;
  storm: TyphoonSummary;
  shape?: 'rectangle' | 'circle' | 'polygon';
  bbox?: [number, number, number, number];
  cell_deg?: number;
  gap_minutes?: number;
  metric?: SpatialGridMetric;
  impact_detection?: TyphoonImpactDetection | null;
  notes?: string[];
  stages: {
    before: TyphoonStageCard;
    during: TyphoonStageCard;
    after: TyphoonStageCard;
  } | null;
  during_vs_before: TyphoonStageDiff | null;
  after_vs_before: TyphoonStageDiff | null;
}

export type SpatialCompareKind = 'periods' | 'areas' | 'typhoon';

export interface SavedAnalysisSnapshot {
  id: string;
  name: string;
  kind: 'grid' | 'area' | 'compare_periods' | 'compare_areas' | 'compare_typhoon';
  savedAt: string;
  summary: string;
  windowStart: string;
  windowEnd: string;
  gapMinutes: number;
  shipTypes: string[];
  statuses: string[];
  minSpeed: string;
  maxSpeed: string;
  gridMetric: SpatialGridMetric;
  gridCellDeg: number;
  gridScope: SpatialGridScope;
  area?: {
    shape: 'rectangle' | 'circle' | 'polygon';
    bbox: [number, number, number, number];
    polygon?: [number, number][];
    circle?: { lat: number; lon: number; radius_nm: number };
  } | null;
  comparePeriods?: {
    startA: string;
    endA: string;
    startB: string;
    endB: string;
    metric: SpatialGridMetric;
    cellDeg: number;
  };
  compareTyphoon?: {
    stormSid: string;
    stormName: string;
    stageHours: number;
    impactMode?: TyphoonImpactMode;
    impactRadiusNm?: number;
    bufferHours?: number;
    beforeStart?: string;
    beforeEnd?: string;
    duringStart?: string;
    duringEnd?: string;
    afterStart?: string;
    afterEnd?: string;
    metric: SpatialGridMetric;
    cellDeg: number;
  };
  compareAreas?: {
    areaA: SavedAreaGeometrySpec;
    areaB: SavedAreaGeometrySpec;
    cellDeg: number;
    dwellSpeedKn: number;
    minDwellMinutes: number;
  };
  dataVersion?: string;
}

export type Era5FieldMode = 'none' | 'wind' | 'wave' | 'swell';
export type WindUnit = 'kt' | 'ms' | 'bft';

export interface Era5Vector {
  lon: number;
  lat: number;
  flow_deg: number;
  from_deg: number;
  mag: number;
}

export interface Era5FieldResponse {
  field: 'wind' | 'wave' | 'swell';
  unit: string;
  vector_source?: 'wind_10m' | 'total_swell' | null;
  coverage_status: 'covered' | 'outside_coverage' | 'outside_time_range';
  requested_time: string;
  matched_time: string | null;
  era5_time_range?: { min_time?: string | null; max_time?: string | null } | null;
  bbox: [number, number, number, number] | null;
  rows: number;
  cols: number;
  values: (number | null)[];
  vectors: Era5Vector[];
  stats: { min: number | null; max: number | null; mean: number | null };
}

export interface Era5PointResponse {
  coverage_status: 'covered' | 'outside_coverage' | 'outside_time_range';
  lat: number;
  lon: number;
  requested_time: string;
  matched_time: string | null;
  era5_time_range?: { min_time?: string | null; max_time?: string | null } | null;
  wind: {
    speed_ms: number;
    speed_kt: number;
    direction_from_deg: number;
    direction_to_deg: number;
    compass_16: string;
    beaufort: number;
  } | null;
  pressure_hpa: number | null;
  wave: { swh_m: number } | null;
  swell: {
    shts_m: number | null;
    mdts_deg: number | null;
    flow_deg: number | null;
    compass_16: string | null;
  } | null;
  note?: string | null;
}

export interface VesselGroup {
  id: string;
  name: string;
  mmsis: string[];
  builtin?: boolean;
}

export interface RouteProfilePoint {
  distance_nm: number;
  lat: number;
  lon: number;
  depth_m: number | null;
  effective_depth_m: number | null;
  ukc_m: number | null;
  source: 's102' | 's101_fallback' | 'none';
  safe: boolean | null;
}

export interface RouteProfileResponse {
  plan_id?: string;
  total_distance_nm: number;
  draft_m: number;
  tide_m: number;
  squat_m: number;
  safety_margin_m: number;
  required_chart_depth_m: number;
  min_depth_m: number | null;
  max_depth_m: number | null;
  min_ukc_m: number | null;
  violation_count: number;
  points: RouteProfilePoint[];
}

export type TargetShipType = 'fishing' | 'cargo' | 'tanker' | 'container' | 'passenger';

export interface OwnShipState {
  name: string;
  mmsi: string;
  position: [number, number];
  destination: [number, number];
  draftM: string;
  tideM: string;
  speedKn: string;
  safetyMarginM: string;
}

export interface TargetShip {
  id: string;
  name: string;
  ship_type: TargetShipType;
  lat: number;
  lon: number;
  cog: number;
  sog: number;
  avoid_side: 'astern' | 'any';
}

export interface NoGoZone {
  id: string;
  label: string;
  kind: 'polygon' | 'circle';
  polygon?: [number, number][];
  lat?: number;
  lon?: number;
  radius_nm?: number;
}

export interface ChartLayerFeature {
  type: 'Feature';
  id: string;
  properties: {
    id: string;
    cell_id: string;
    feature_code: string;
    layer_group: string;
    name: string;
    depth_min: number | null;
    depth_max: number | null;
    orientation: number | null;
    restriction: string;
    info: string;
  };
  geometry: GeoJSON.Geometry;
}

export interface ChartLayersResponse {
  type: 'FeatureCollection';
  bounds: [number, number, number, number];
  s102_bounds: { min_lon: number; min_lat: number; max_lon: number; max_lat: number }[];
  cells: string[];
  layer_counts: Record<string, number>;
  feature_count: number;
  features: ChartLayerFeature[];
}

export interface PlanMetrics {
  distance_nm: number;
  detour_nm: number;
  recommended_max_speed_kn: number;
  estimated_time_min: number;
  waypoint_count: number;
  max_turn_angle_deg: number;
  min_depth_5m_grid_m: number | null;
  min_ukc_m: number | null;
  ukc_violation_count: number;
  s101_critical_hazards: number;
  s101_nav_corridors_used: number;
  corridor_coverage_pct?: number;
  tss_wrong_way_count?: number;
  separation_crossing_count?: number;
  compliant: boolean;
  risk_level: string;
  dynamic_min_dcpa_nm: number | null;
}

export interface DynamicEncounter {
  target_id: string;
  min_dcpa_nm: number;
  tcpa_min: number;
  passed_astern: boolean | null;
}

export interface RouteCandidate {
  plan_id: string;
  strategy: string;
  label: string;
  waypoints: [number, number][];
  metrics: PlanMetrics;
  dynamic_encounters?: DynamicEncounter[];
  suggested_regulation_topics?: string[];
  request_params?: {
    start?: [number, number];
    goal?: [number, number];
    draft_m?: number;
    tide_m?: number;
    safety_margin_m?: number;
    dynamic_targets?: Partial<TargetShip>[];
    no_go_zones?: Partial<NoGoZone>[];
  };
}

export interface RouteCandidatesResponse {
  ok: boolean;
  error?: string;
  direct_distance_nm?: number;
  required_chart_depth_m?: number;
  candidates?: RouteCandidate[];
}

export type DecisionStatusFilter = 'all' | 'pending' | 'approved' | 'blocked';

export interface HumanReviewRecord {
  action: 'approve' | 'reject';
  reviewer: string;
  comment: string;
  reviewed_at: string;
}

export interface SelectPlanResponse {
  decision_id: string;
  status: string;
  approval_status?: string;
  shield_passed: boolean;
  shield_issues: string[];
  requires_human_approval: boolean;
  human_review?: HumanReviewRecord | null;
  selected_plan_id: string;
  strategy: string;
  session_id?: string | null;
  created_at?: string;
  decision_package?: {
    waypoints: [number, number][];
    constraints: {
      max_speed_kn: number;
      min_dcpa_nm: number;
      colregs_role: string;
      draft_m: number;
      tide_m: number;
      safety_margin_m: number;
    };
    fallback_mode: string;
    legal_citations: string[];
    rationale: string;
  };
  verified_metrics: {
    distance_nm: number;
    min_depth_5m_m: number | null;
    min_ukc_m: number | null;
    risk_level: string;
    max_turn_angle_deg?: number;
    dynamic_min_dcpa_nm?: number | null;
    corridor_coverage_pct?: number;
    tss_wrong_way_count?: number;
    separation_crossing_count?: number;
  };
}

export interface S101FeatureInspect {
  id: string;
  feature_code: string;
  layer_group: string;
  name: string;
  restriction: string;
  info: string;
  depth_min?: number | null;
  depth_max?: number | null;
}

export interface S101DepthFallback {
  source: string;
  cell_id: string;
  feature_code: string;
  depth_band_min_m: number | null;
  depth_band_max_m: number | null;
  nearest_sounding_m: number | null;
  nearest_sounding_dist_m: number | null;
  nearby_sounding_min_m: number | null;
  reference_depth_m: number | null;
}

export interface PointInspectResult {
  kind: 'chart';
  lat: number;
  lon: number;
  feature?: S101FeatureInspect | null;
  depth: {
    depth_source?: 's102' | 's101_fallback' | 'none';
    chart_depth_m?: number | null;
    local_5x5_min_depth_m?: number | null;
    s101_fallback?: S101DepthFallback | null;
    note?: string;
    message?: string;
    ukc_assessment?: {
      effective_depth_m: number;
      ukc_m: number;
      safe: boolean;
      source?: string;
    };
  };
  nearby_features: {
    feature_code: string;
    name: string | null;
    distance_nm?: number;
    attributes?: Record<string, unknown>;
  }[];
}

export interface AisPortPreset {
  code: string;
  label: string;
  bbox: [number, number, number, number];
}

export interface AisCoverageMeta {
  dataset: string;
  engine?: string;
  timezone: string;
  row_count: number;
  vessel_count: number;
  time_range: { min_time: string; max_time: string };
  bbox: [number, number, number, number] | null;
  ship_types: string[];
  statuses: string[];
  port_presets: AisPortPreset[];
}

export interface AisSnapshotVessel {
  mmsi: number | string;
  lon: number;
  lat: number;
  speed: number | null;
  course: number | null;
  status: string | null;
  draught: number | null;
  destination: string | null;
  ship_class: string | null;
  matched_port: string | null;
  port_event: string | null;
  report_time: string;
  age_sec: number | null;
}

export interface AisCluster {
  id: string;
  lon: number;
  lat: number;
  count: number;
  bbox: [number, number, number, number];
  dominant_class: string;
  class_counts: Record<string, number>;
  single_mmsi: string | null;
  single_course: number | null;
}

export type AisSortBy = 'speed_desc' | 'draught_desc' | 'age_asc' | 'mmsi_asc';

export interface AisFilters {
  shipTypes: string[];
  statuses: string[];
  minSpeed: string;
  maxSpeed: string;
  includeMissingSpeed: boolean;
  minDraught: string;
  maxDraught: string;
  includeMissingDraught: boolean;
  sortBy: AisSortBy;
  mmsiQuery: string;
}

export interface AisSnapshotResponse {
  dataset: string;
  timezone: string;
  at_time: string;
  max_age_min: number;
  bbox: [number, number, number, number] | null;
  dataset_bbox: [number, number, number, number] | null;
  coverage_status: 'covered' | 'outside_coverage';
  time_status: 'in_range' | 'outside_time_range';
  render_mode: 'clusters' | 'vessels';
  render_truncated: boolean;
  total_in_view: number;
  in_view_unfiltered: number;
  total_sea_wide: number;
  sea_wide_unfiltered: number;
  missing_draught_in_view: number;
  missing_speed_in_view: number;
  ship_type_counts: Record<string, number>;
  status_counts?: Record<string, number>;
  clusters: AisCluster[];
  vessels: AisSnapshotVessel[];
  page: number;
  page_size: number;
  total_pages: number;
  list_items: AisSnapshotVessel[];
}

export interface AisVesselDetail {
  dataset: string;
  timezone: string;
  mmsi: string;
  found: boolean;
  at_time: string;
  max_age_min?: number;
  present_at_time: boolean;
  at_time_state: AisSnapshotVessel | null;
  summary: {
    total_points?: number;
    first_seen?: string;
    last_seen?: string;
    ship_class?: string;
    avg_draught?: number | null;
    avg_speed?: number | null;
    max_speed?: number | null;
    latest_destination?: string | null;
    latest_port?: string | null;
  } | null;
  available_dates: string[];
  nearest_report_time: string | null;
  nearest_hint: {
    report_time: string;
    direction: 'before' | 'after';
    delta_sec: number;
    lon: number | null;
    lat: number | null;
  } | null;
}

export interface AisTrackGap {
  start_time: string | null;
  end_time: string | null;
  duration_min: number;
  from_lon: number | null;
  from_lat: number | null;
  to_lon: number | null;
  to_lat: number | null;
}

export type TrackWindowPreset = '6h' | '24h' | '48h' | '72h' | '7d' | '15d' | '30d' | 'all' | 'custom';

export interface AisAreaPeriodVessel {
  mmsi: number | string;
  ship_class: string | null;
  first_seen: string;
  last_seen: string;
  lon: number;
  lat: number;
  speed: number | null;
  course: number | null;
  status: string | null;
  draught: number | null;
  destination: string | null;
  avg_speed: number | null;
  point_count: number;
  report_time: string;
}

export interface AisAreaPeriodResponse {
  dataset: string;
  timezone: string;
  mode: 'period';
  bbox: [number, number, number, number];
  circle?: { lon: number; lat: number; radius_nm: number } | null;
  coverage_status: 'covered' | 'outside_coverage';
  time_window: { start_time: string | null; end_time: string | null };
  total_vessels: number;
  total_points: number;
  ship_type_counts: Record<string, number>;
  status_counts?: Record<string, number>;
  methodology?: string;
  page: number;
  page_size: number;
  total_pages: number;
  vessels: AisAreaPeriodVessel[];
}

export interface DataCoverageItem {
  id: string;
  label: string;
  color: string;
  bbox: [number, number, number, number];
  boxes?: [number, number, number, number][];
  time_range: { min_time?: string | null; max_time?: string | null } | null;
  summary: string;
}

export interface AnalysisRectState {
  shape: 'rectangle' | 'circle' | 'polygon';
  bbox: [number, number, number, number];
  polygon?: [number, number][]; // [lat, lon]
  circle?: { lat: number; lon: number; radius_nm: number };
  tab: 'moment' | 'period';
  coverageStatus: 'covered' | 'outside_coverage';
  momentVessels: AisSnapshotVessel[];
  momentTotal: number;
  momentPage: number;
  momentTotalPages: number;
  momentShipTypeCounts: Record<string, number>;
  momentStatusCounts: Record<string, number>;
  periodVessels: AisAreaPeriodVessel[];
  periodTotal: number;
  periodPage: number;
  periodTotalPages: number;
  periodShipTypeCounts: Record<string, number>;
  periodStatusCounts: Record<string, number>;
  methodology?: string;
  loading: boolean;
  error: string;
}

export interface SavedViewport {
  center: [number, number];
  zoom: number;
  bbox?: [number, number, number, number];
}

export interface VesselReturnContext {
  panel: 'vessels' | 'area' | 'fleet';
  page: number;
  areaTab?: 'moment' | 'period';
}

export interface AisVessel {
  mmsi: number | string;
  ship_class?: string;
  lon?: number;
  lat?: number;
  speed?: number | null;
  course?: number | null;
  status?: string | null;
  draught?: number | null;
  avg_speed?: number;
  max_draught?: number;
  point_count?: number;
  first_seen?: string;
  last_seen?: string;
  report_time?: string;
  age_sec?: number | null;
  closest_distance_nm?: number;
  matched_port?: string | null;
  destination?: string | null;
  was_in_port?: number;
}

export interface AisTrackPoint {
  mmsi: number | string;
  updatetime: string;
  lon: number;
  lat: number;
  speed?: number | null;
  course?: number | null;
  status?: string | null;
  draught?: number | null;
  destination?: string | null;
  ship_class?: string | null;
  matched_port?: string | null;
  port_event?: string | null;
  segment_id?: number;
}

export interface AisTrack {
  mmsi: string;
  start_time?: string | null;
  end_time?: string | null;
  total_points?: number;
  sampled_points?: number;
  sampled?: boolean;
  gap_minutes?: number;
  gap_count?: number;
  gaps?: AisTrackGap[];
  segment_count?: number;
  total_distance_nm?: number;
  speed_stats?: { min: number | null; max: number | null; avg: number | null };
  summary?: {
    ship_class?: string;
    avg_draught?: number;
    total_points?: number;
    first_seen?: string;
    last_seen?: string;
    avg_speed?: number;
    max_speed?: number;
  } | null;
  points: AisTrackPoint[];
}

export interface PinnedVessel {
  mmsi: string;
  color: string;
  visible: boolean;
  ship_class: string | null;
  detail: AisVesselDetail | null;
  track: AisTrack | null;
  loading: boolean;
  error: string;
}

export interface TyphoonSummary {
  sid: string;
  name: string;
  basin?: string;
  start_time: string;
  end_time: string;
  peak_wind_kt?: number;
  min_pres_hpa?: number;
  max_r34_nm?: number;
  min_lon?: number;
  max_lon?: number;
  min_lat?: number;
  max_lat?: number;
  ais_linked?: boolean;
  overlap_window?: { start: string; end: string } | null;
}

export type TyphoonScreenMode = 'moment' | 'period';
export type TyphoonFilterMode = 'r34' | 'r50' | 'r64' | 'radius';
export type TyphoonScreenStatus = 'ok' | 'zero_hits' | 'outside_lifecycle' | 'outside_coverage';

export interface TyphoonRingCounts {
  inside_r64: number;
  inside_r50: number;
  inside_r34: number;
  within_radius: number;
  insufficient_radii: number;
}

export interface TyphoonScreenMapVessel {
  mmsi: string;
  lat: number;
  lon: number;
  distance_nm: number;
  ring_status: string;
  r34_ratio?: number | null;
  report_time?: string | null;
  storm_obs_time?: string | null;
  storm_lat?: number;
  storm_lon?: number;
}

export interface TyphoonScreenVessel {
  mmsi: string;
  ship_class?: string | null;
  destination?: string | null;
  lat: number;
  lon: number;
  // 当前帧字段
  speed?: number | null;
  course?: number | null;
  status?: string | null;
  draught?: number | null;
  report_time?: string | null;
  age_sec?: number | null;
  storm_obs_time?: string | null;
  storm_lat?: number;
  storm_lon?: number;
  distance_nm?: number;
  bearing_deg?: number;
  quadrant?: string;
  r34_nm?: number | null;
  r50_nm?: number | null;
  r64_nm?: number | null;
  r34_ratio?: number | null;
  ring_status?: string;
  // 期间去重字段
  point_count?: number;
  first_seen?: string;
  last_seen?: string;
  avg_speed?: number | null;
  closest_distance_nm?: number;
  closest_ais_time?: string;
  closest_lat?: number;
  closest_lon?: number;
  closest_speed?: number | null;
  closest_course?: number | null;
  closest_status?: string | null;
  closest_storm_obs_time?: string;
  closest_storm_lat?: number;
  closest_storm_lon?: number;
  closest_bearing_deg?: number;
  closest_quadrant?: string;
  closest_r34_nm?: number | null;
  closest_r34_ratio?: number | null;
  closest_ring_status?: string;
  min_r34_ratio?: number | null;
  min_r34_ratio_time?: string | null;
  min_r34_ratio_dist_nm?: number | null;
  min_r34_ratio_lat?: number | null;
  min_r34_ratio_lon?: number | null;
  min_r34_ratio_storm_obs_time?: string | null;
  min_r34_ratio_storm_lat?: number | null;
  min_r34_ratio_storm_lon?: number | null;
  min_r34_ratio_quadrant?: string | null;
  observed_hours?: number;
  unknown_gap_hours?: number;
  r34_known_hours?: number;
  r34_unknown_hours?: number;
  r34_exposure_hours?: number;
  r50_known_hours?: number;
  r50_unknown_hours?: number;
  r50_exposure_hours?: number;
  r64_known_hours?: number;
  r64_unknown_hours?: number;
  r64_exposure_hours?: number;
  insufficient_radii_hours?: number;
}

export interface TyphoonScreenResponse {
  timezone: string;
  mode: TyphoonScreenMode;
  status: TyphoonScreenStatus;
  message?: string | null;
  storm: TyphoonSummary;
  at_time?: string;
  storm_frame?: TyphoonTrackPoint | null;
  time_window?: { start_time: string | null; end_time: string | null };
  ais_time_range?: { min_time?: string | null; max_time?: string | null };
  filter_mode: TyphoonFilterMode;
  max_distance_nm: number;
  gap_minutes?: number;
  ring_counts: TyphoonRingCounts;
  total_matched: number;
  returned_count: number;
  page: number;
  page_size: number;
  total_pages: number;
  vessels: TyphoonScreenVessel[];
  map_vessels: TyphoonScreenMapVessel[];
}

export interface TyphoonDistanceLink {
  mmsi: string;
  vesselLat: number;
  vesselLon: number;
  stormLat: number;
  stormLon: number;
  distanceNm: number;
  r34Ratio?: number | null;
  quadrant?: string | null;
  label: string;
  timeUtc: string;
  stormObsTime?: string | null;
}

export interface VesselExposurePoint {
  time_utc: string;
  era5_time: string | null;
  lat: number;
  lon: number;
  speed: number | null;
  course: number | null;
  segment_id: number;
  wind_speed_kt: number | null;
  wind_speed_ms: number | null;
  wind_dir_deg: number | null;
  beaufort: number | null;
  pressure_hpa: number | null;
  swh_m: number | null;
  swell_height_m: number | null;
  swell_dir_deg: number | null;
  weather_quality: string;
  typhoon_dist_nm: number | null;
  typhoon_obs_time: string | null;
  typhoon_lat: number | null;
  typhoon_lon: number | null;
  typhoon_bearing_deg: number | null;
  typhoon_quadrant: string | null;
  typhoon_r34_nm: number | null;
  r34_ratio: number | null;
  ring_status: string | null;
}

export interface VesselExposureSummary {
  point_count: number;
  observed_hours: number;
  unknown_gap_hours: number;
  gap_count: number;
  wind_threshold_kt: number;
  swh_threshold_m: number;
  weather_valid_points: number;
  weather_missing_ratio: number;
  wave_missing_ratio: number;
  max_wind_kt: number | null;
  max_wind_time: string | null;
  mean_wind_kt: number | null;
  wind_exceed_hours: number;
  max_swh_m: number | null;
  max_swh_time: string | null;
  mean_swh_m: number | null;
  swh_exceed_hours: number;
  max_swell_m: number | null;
  min_pressure_hpa: number | null;
  min_typhoon_dist_nm: number | null;
  min_typhoon_dist_time: string | null;
  min_typhoon_dist_lat: number | null;
  min_typhoon_dist_lon: number | null;
  min_typhoon_storm_obs_time: string | null;
  min_typhoon_storm_lat: number | null;
  min_typhoon_storm_lon: number | null;
  min_r34_ratio: number | null;
  min_r34_ratio_time: string | null;
  min_r34_ratio_dist_nm: number | null;
  min_r34_ratio_lat: number | null;
  min_r34_ratio_lon: number | null;
  min_r34_ratio_storm_obs_time: string | null;
  min_r34_ratio_storm_lat: number | null;
  min_r34_ratio_storm_lon: number | null;
  r34_known_hours?: number;
  r34_unknown_hours?: number;
  r34_exposure_hours: number;
  r50_known_hours?: number;
  r50_unknown_hours?: number;
  r50_exposure_hours: number;
  r64_known_hours?: number;
  r64_unknown_hours?: number;
  r64_exposure_hours: number;
  insufficient_radii_hours: number;
}

export interface VesselExposureResponse {
  timezone: string;
  mmsi: string;
  ship_class?: string | null;
  start_time?: string | null;
  end_time?: string | null;
  gap_minutes: number;
  raw_point_count?: number;
  sampled_point_count?: number;
  gaps: AisTrackGap[];
  total_distance_nm?: number | null;
  speed_stats?: { min: number | null; max: number | null; avg: number | null };
  storm?: TyphoonSummary | null;
  exposure: VesselExposureSummary;
  series: VesselExposurePoint[];
}

export interface VesselCompareItem extends VesselExposureSummary {
  mmsi: string;
  ship_class?: string | null;
  total_distance_nm?: number | null;
  avg_speed_kn?: number | null;
  max_speed_kn?: number | null;
}

export interface VesselCompareResponse {
  timezone: string;
  storm?: TyphoonSummary | null;
  time_window: { start_time: string | null; end_time: string | null };
  gap_minutes: number;
  wind_threshold_kt: number;
  swh_threshold_m: number;
  vessels: VesselCompareItem[];
}

export interface TyphoonTrackPoint {
  obs_time: string;
  lat: number;
  lon: number;
  max_wind_kt?: number | null;
  min_pres_hpa?: number | null;
  storm_speed_kt?: number | null;
  storm_dir_deg?: number | null;
  r34_ne?: number | null;
  r34_se?: number | null;
  r34_sw?: number | null;
  r34_nw?: number | null;
  r50_ne?: number | null;
  r50_se?: number | null;
  r50_sw?: number | null;
  r50_nw?: number | null;
  r64_ne?: number | null;
  r64_se?: number | null;
  r64_sw?: number | null;
  r64_nw?: number | null;
}

export interface TyphoonInspectResult {
  kind: 'typhoon';
  storm: TyphoonSummary;
  point: TyphoonTrackPoint;
}

export interface WeatherInspectResult {
  kind: 'weather';
  point: Era5PointResponse;
}

export type InspectPayload = PointInspectResult | TyphoonInspectResult | WeatherInspectResult | null;

export interface CleanTrackPoint {
  updatetime: string;
  lon: number;
  lat: number;
  speed?: number | null;
  course?: number | null;
  source_index?: number;
}

export interface CleanTrackDiagnostics {
  screen_triggered: boolean;
  screen_reason: string;
  raw_point_count: number;
  cleaned_point_count: number;
  removed_count: number;
  removed_ratio_pct: number;
  local_reversal_removed: number;
  rounds_used: number;
  hit_round_limit?: boolean;
  local_reversal_limit_hit?: boolean;
  raw_distance_nm: number;
  cleaned_distance_nm: number;
  distance_reduction_nm: number;
  raw_turn_angle_p95: number;
  cleaned_turn_angle_p95: number;
}

export interface CleanTrackResponse {
  clean_id: string;
  algorithm_version: string;
  mmsi: string;
  dataset?: string;
  timezone: string;
  raw_preserved: boolean;
  time_window: { start_time: string; end_time: string };
  calibration?: {
    speed_threshold_kn: number;
    residual_threshold_kn: number;
    speed_ratio_threshold: number;
    calibration_source: string;
    calibration_quantile: number;
    calibration_edges: number;
  };
  diagnostics: CleanTrackDiagnostics;
  sampled?: boolean;
  cleaned_points: CleanTrackPoint[];
  removed_points: CleanTrackPoint[];
  total_removed_points?: number;
}

export interface SeakeepingRiskEvent {
  time_utc: string;
  lon: number;
  lat: number;
  speed_kn: number;
  course_deg: number;
  wind_kt: number | null;
  swh_m: number | null;
  mwp_s: number | null;
  t_r_over_t_e: number | null;
  c1_surf_riding: boolean;
  c2_resonance_roll: boolean;
}

export interface SeakeepingSeriesPoint {
  time_utc: string;
  lon: number;
  lat: number;
  speed_kn: number;
  wind_kt: number | null;
  swh_m: number | null;
  mwp_s: number | null;
  t_r_over_t_e: number | null;
  c1: boolean;
  c2: boolean;
  power_kw: number | null;
}

export interface SeakeepingAssessmentResponse {
  algorithm_version: string;
  mmsi: string;
  timezone: string;
  status: 'ok' | 'empty';
  message?: string;
  time_window: { start_time: string; end_time: string };
  storm?: TyphoonSummary | null;
  vessel_params?: {
    ship_class: string;
    loa_m: number;
    lpp_m: number;
    beam_m: number;
    draught_m: number;
    roll_period_s: number;
    draught_source: string;
    dims_source: string;
  };
  data_coverage?: {
    evaluated_points: number;
    valid_obs_hours: number;
    mwd_mwp_observed_points: number;
    mwd_mwp_coverage_pct: number;
    mwd_mwp_source: string | null;
    typhoon_core_wind_corrected_points: number;
  };
  imo_stability?: {
    c1_surf_riding_hours: number;
    c2_resonance_roll_hours: number;
    total_violation_hours: number;
    c1_trigger_points: number;
    c2_trigger_points: number;
    max_t_r_over_t_e: number | null;
    in_sync_roll_zone_points: number;
    in_param_roll_zone_points: number;
    available: boolean;
  };
  speed_and_fuel?: {
    mean_speed_loss_pct: number | null;
    max_speed_loss_pct: number | null;
    estimated_fuel_proxy_tons: number;
    max_wind_kt: number | null;
    max_swh_m: number | null;
    fuel_model_note: string;
  };
  resistance_work?: {
    status: 'ok' | 'unavailable' | 'failed';
    scenario_id?: string;
    total_effective_work_kwh?: number;
    water_kwh?: number;
    air_kwh?: number;
    wave_kwh?: number;
    floor_correction_kwh?: number;
    mean_power_kw?: number;
    max_power_kw?: number;
    valid_points?: number;
    domain_warnings: string[];
    assumed_parameters?: Record<string, unknown>;
    assumption_notice?: string;
    message?: string;
  };
  risk_events: SeakeepingRiskEvent[];
  series?: SeakeepingSeriesPoint[];
}

export interface AvoidanceStormItem {
  storm_id: string;
  label: string;
  split: string;
  start_utc: string | null;
  end_utc: string | null;
  hours: number | null;
  max_bdeck_vmax_kt: number | null;
  max_era_swh_m: number | null;
  supports_ec52: boolean;
}

export interface AvoidanceRouteSample {
  route_id: number;
  is_default_od: boolean;
  zone: string;
  corridor_id: string;
  path_nm: number;
  origin: [number, number];
  dest: [number, number];
  label: string;
}

export interface AvoidanceRiskProfile {
  alpha: number;
  alpha_key: string;
  model_id: string;
  label: string;
  available: boolean;
}

export interface AvoidanceScenariosResponse {
  algorithm_version: string;
  timezone: string;
  total_storms: number;
  total_routes: number;
  default_storm_id: string | null;
  default_route_id: number;
  storms: AvoidanceStormItem[];
  sample_routes: AvoidanceRouteSample[];
  risk_profiles: AvoidanceRiskProfile[];
}

export interface AvoidanceActionStep {
  step: number;
  time_utc: string;
  action_id: number;
  action_name: string;
  action_label_zh: string;
  semantic: string;
  lon: number;
  lat: number;
  max_wind_kt: number;
  max_swh_m: number;
  shelter_anch_id: number | null;
}

export interface AvoidanceTrajPoint {
  time_utc: string;
  lon: number;
  lat: number;
  wind_kt: number;
  swh_m: number;
  action_id: number;
  speed_kn: number;
}

export interface AvoidanceShelterPoint {
  anch_id: number;
  lon: number;
  lat: number;
}

export interface AvoidancePlanMetrics {
  arrived: boolean;
  total_hours: number;
  delay_h: number;
  total_dist_nm: number;
  fuel_tons: number;
  max_wind_kt: number;
  max_swh_m: number;
  r34_intrusion_h: number;
  imo_violation_h: number;
  combined_exceed_h: number;
  wait_total_h: number;
  sheltered_wait_h: number;
  episodic_risk_loss: number;
  episode_reward: number;
  decision_ms: number;
}

export interface AvoidancePlanItem {
  strategy_key: 'cvar_hrl' | 'standalone_dp' | 'normal_follow' | string;
  label: string;
  metrics: AvoidancePlanMetrics;
  action_timeline: AvoidanceActionStep[];
  decision_points: AvoidanceActionStep[];
  shelters_used: AvoidanceShelterPoint[];
  trajectory: AvoidanceTrajPoint[];
}

export interface AvoidanceTyphoonTrackPoint {
  time_utc: string;
  lon: number;
  lat: number;
  vmax_kt: number;
  r34_max_nm: number;
}

export interface AvoidancePlanResponse {
  algorithm_version: string;
  timezone: string;
  status: 'ok';
  bbox: [number, number, number, number];
  scenario: {
    storm_id: string;
    storm_label: string;
    route_id: number | null;
    zone: string;
    origin: [number, number];
    dest: [number, number];
    depart_utc: string;
    ref_eta_h: number;
    total_route_nm: number;
    forecast_source: string;
    risk_alpha: number;
    alpha_label: string;
    model_id: string;
    model_version?: string | null;
  };
  comparison_summary: {
    r34_reduction_vs_normal_h: number;
    imo_reduction_vs_normal_h: number;
    max_swh_reduction_vs_normal_m: number;
    risk_loss_reduction_vs_normal_pct: number;
    r34_reduction_vs_dp_h: number;
    extra_hours_vs_normal: number;
    extra_fuel_vs_normal_tons: number;
  };
  plans: AvoidancePlanItem[];
  typhoon_track: AvoidanceTyphoonTrackPoint[];
  methodology_note: string;
}

export interface MapContextChip {
  type: 'plan' | 'point' | 'feature' | 'ais_vessel' | 'typhoon' | 'ais_area' | 'ais_fleet';
  label: string;
  payload: Record<string, unknown>;
}

export interface FlyToTarget {
  nonce: number;
  bounds?: [number, number, number, number];
  center?: [number, number];
  zoom?: number;
}

export type MapAction =
  | {
      action: 'set_routes';
      mode: 's100';
      start?: [number, number] | null;
      goal?: [number, number] | null;
      draft_m?: number;
      tide_m?: number;
      dynamic_targets?: Partial<TargetShip>[];
      no_go_zones?: Partial<NoGoZone>[];
      candidates: RouteCandidate[];
    }
  | {
      action: 'focus_plan';
      mode: 's100';
      plan: RouteCandidate;
    }
  | {
      action: 'set_decision';
      mode: 's100';
      decision: SelectPlanResponse;
    }
  | {
      action: 'focus_point';
      mode: 's100';
      lat: number;
      lon: number;
      depth: PointInspectResult['depth'];
    }
  | {
      action: 'set_ais_track';
      mode: 'ais';
      mmsi: string;
      summary?: AisTrack['summary'];
      points: AisTrackPoint[];
    }
  | {
      action: 'set_ais_vessels';
      mode: 'ais';
      bbox?: Record<string, number> | [number, number, number, number] | null;
      vessels: AisVessel[];
    }
  | {
      action: 'set_typhoon';
      mode: 'weather';
      storm: TyphoonSummary;
      track: TyphoonTrackPoint[];
    }
  | {
      action: 'set_typhoon_impact';
      mode: 'weather';
      storm: TyphoonSummary;
      impact_summary?: Record<string, unknown>[];
      vessels: AisVessel[];
    }
  | {
      action: 'set_cleaned_track';
      mode: 'ais';
      clean_id?: string;
      mmsi: string;
      algorithm_version?: string;
      time_window?: { start_time: string; end_time: string };
      diagnostics: CleanTrackDiagnostics;
      cleaned_points: CleanTrackPoint[];
      removed_points: CleanTrackPoint[];
    }
  | {
      action: 'set_spatial_typhoon_compare';
      mode: 'ais';
      storm: TyphoonSummary;
      bbox: [number, number, number, number];
      impact_detection?: TyphoonImpactDetection | null;
      stages?: TyphoonCompareResponse['stages'];
    }
  | {
      action: 'set_seakeeping_risk';
      mode: 'ais';
      mmsi: string;
      time_window?: { start_time: string; end_time: string };
      imo_stability?: SeakeepingAssessmentResponse['imo_stability'];
      speed_and_fuel?: SeakeepingAssessmentResponse['speed_and_fuel'];
      resistance_work?: SeakeepingAssessmentResponse['resistance_work'];
      risk_events: SeakeepingRiskEvent[];
    }
  | {
      action: 'set_typhoon_avoidance';
      mode: 's100';
      bbox?: [number, number, number, number];
      scenario: AvoidancePlanResponse['scenario'];
      comparison_summary: AvoidancePlanResponse['comparison_summary'];
      plans: AvoidancePlanItem[];
      typhoon_track: AvoidanceTyphoonTrackPoint[];
    };
