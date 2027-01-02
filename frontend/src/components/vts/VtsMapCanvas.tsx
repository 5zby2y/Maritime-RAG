import { useEffect, useRef, useState } from 'react';
import {
  AttributionControl,
  Map as MapLibreMap,
  ScaleControl,
  setWorkerUrl,
  type GeoJSONSource,
  type ImageSource,
  type MapMouseEvent,
} from 'maplibre-gl';
import maplibreWorkerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url';
import 'maplibre-gl/dist/maplibre-gl.css';
import { api } from '../../lib/api';
import {
  buildBasemapStyle,
  buildCirclePolygon,
  buildCustomPolygon,
  buildWindQuadrantPolygon,
  clusterSpriteId,
  computeBearingDeg,
  deltaValueToColor,
  emptyFC,
  findNearestTyphoonPointAtUtc,
  fmtFixed,
  formatAgeLabel,
  formatUtcShort,
  haversineNm,
  interpolateAlongWaypoints,
  interpolateTrackAtUtc,
  LAYER_GROUPS,
  offsetLatLon,
  parseFiniteNumber,
  parseUtcMs,
  registerClusterSprites,
  registerCoverageLabelSprites,
  registerMaritimeIcons,
  registerSoundingSprites,
  renderEra5GridToDataUrl,
  RING_STATUS_META,
  SHIP_CLASS_COLORS,
  shipClassColor,
  shipClassLabel,
  SHIP_TYPE_LABELS,
  SPATIAL_METRIC_META,
  spatialValueToColor,
  speedToColor,
  STRATEGY_COLORS,
  typhoonIntensityOf,
} from '../../lib/mapLayers';
import { getInitialMapView, vtsStore, type VtsState } from '../../lib/vtsStore';
import type {
  AisTrack,
  BasemapStyle,
  ChartLayersResponse,
  InspectPayload,
  LayerToggleKey,
  MapContextChip,
  PointInspectResult,
  S101FeatureInspect,
} from '../../types/vts';
import InspectCard from './InspectCard';

setWorkerUrl(maplibreWorkerUrl);

const INTERACTIVE_S101_LAYERS = [
  's101-hazards',
  's101-restricted-entry-fill',
  's101-restricted-anchor',
  's101-anchorage-fill',
  's101-corridor-fill',
];

interface HoverTooltip {
  x: number;
  y: number;
  kind: 'vessel' | 'cluster' | 'grid' | 'delta';
  mmsi?: string;
  shipClass?: string;
  speed?: number | null;
  course?: number | null;
  status?: string | null;
  draught?: number | null;
  reportTime?: string;
  ageSec?: number | null;
  count?: number;
  dominantClass?: string;
  gridBbox?: string;
  gridVessels?: number;
  gridHours?: number;
  gridDistNm?: number;
  gridMeanSpeed?: number | null;
  deltaValA?: number;
  deltaValB?: number;
  deltaDiff?: number;
  deltaPct?: number | null;
  deltaUnit?: string;
}

function shipIconName(shipClass: string | null | undefined, selected: boolean): string {
  if (selected) return 'ais-ship-selected';
  const key = shipClass && shipClass in SHIP_CLASS_COLORS ? shipClass : 'Unknown';
  return `ais-ship-${key}`;
}

/** MapLibre GeoJSON feature properties 会将 null 序列化为 'null' 或 undefined，统一安全提取数值与字符串（严格保留合法 0 值） */
function propNum(val: unknown): number | null {
  if (val == null || val === '' || val === 'null') return null;
  const n = Number(val);
  return Number.isFinite(n) ? n : null;
}

function propStr(val: unknown): string | undefined {
  if (val == null || val === '' || val === 'null') return undefined;
  return String(val);
}

function buildRectPolygon(c1: [number, number], c2: [number, number]): GeoJSON.Polygon {
  const minLon = Math.min(c1[0], c2[0]);
  const maxLon = Math.max(c1[0], c2[0]);
  const minLat = Math.min(c1[1], c2[1]);
  const maxLat = Math.max(c1[1], c2[1]);
  return {
    type: 'Polygon',
    coordinates: [
      [
        [minLon, minLat],
        [maxLon, minLat],
        [maxLon, maxLat],
        [minLon, maxLat],
        [minLon, minLat],
      ],
    ],
  };
}

function applyChartBasemapTheme(map: MapLibreMap, basemap: BasemapStyle) {
  const isOsm = basemap === 'osm';
  if (map.getLayer('ocean-bg')) {
    map.setPaintProperty('ocean-bg', 'background-color', '#d8ebf4');
  }
  if (map.getLayer('osm-basemap-layer')) {
    map.setLayoutProperty('osm-basemap-layer', 'visibility', isOsm ? 'visible' : 'none');
  }
  if (map.getLayer('s101-depth-fill')) {
    map.setPaintProperty('s101-depth-fill', 'fill-color', [
      'case',
      ['<=', ['coalesce', ['get', 'depth_min'], 0], 2],
      '#96cde3',
      ['<=', ['coalesce', ['get', 'depth_min'], 0], 5],
      '#b4dfef',
      ['<=', ['coalesce', ['get', 'depth_min'], 0], 10],
      '#d1edf7',
      '#e7f6fb',
    ]);
    map.setPaintProperty('s101-depth-fill', 'fill-opacity', isOsm ? 0.56 : 0.92);
  }
  if (map.getLayer('s101-depth-line')) {
    map.setPaintProperty('s101-depth-line', 'line-color', '#7fb5cc');
  }
  if (map.getLayer('s101-land-fill')) {
    map.setPaintProperty('s101-land-fill', 'fill-color', '#ece8dc');
    map.setPaintProperty('s101-land-fill', 'fill-opacity', isOsm ? 0.18 : 0.98);
  }
  if (map.getLayer('s101-land-edge')) {
    map.setPaintProperty('s101-land-edge', 'line-color', '#a3997c');
  }
  if (map.getLayer('s101-corridor-fill')) {
    map.setPaintProperty('s101-corridor-fill', 'fill-color', '#0e7490');
    map.setPaintProperty('s101-corridor-fill', 'fill-opacity', 0.13);
  }
  if (map.getLayer('s101-corridor-line')) {
    map.setPaintProperty('s101-corridor-line', 'line-color', '#0b667a');
  }
  if (map.getLayer('vts-routes-casing')) {
    map.setPaintProperty('vts-routes-casing', 'line-color', '#ffffff');
  }
  if (map.getLayer('s102-frame-line')) {
    map.setPaintProperty('s102-frame-line', 'line-color', '#0f766e');
  }
}

function inspectLatLon(inspect: InspectPayload): [number, number] | null {
  if (!inspect) return null;
  if (inspect.kind === 'chart') return [inspect.lon, inspect.lat];
  if (inspect.kind === 'typhoon') return [inspect.point.lon, inspect.point.lat];
  if (inspect.kind === 'weather') return [inspect.point.lon, inspect.point.lat];
  return null;
}

interface Props {
  state: VtsState;
  onChartMeta: (meta: { cells: string[]; count: number } | null) => void;
  onAskNow: (question: string, context?: MapContextChip | null) => void;
}

export default function VtsMapCanvas({ state, onChartMeta, onAskNow }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const mapReadyRef = useRef(false);
  const stateRef = useRef(state);
  const lastFlyNonceRef = useRef(0);
  const lastCmdNonceRef = useRef(0);
  const rafMoveRef = useRef<number | null>(null);
  const [chartError, setChartError] = useState('');
  const [hoverTip, setHoverTip] = useState<HoverTooltip | null>(null);
  const [probeAnchor, setProbeAnchor] = useState<{ x: number; y: number; vw: number; vh: number } | null>(null);
  const [measureBadgePos, setMeasureBadgePos] = useState<{ x: number; y: number; text: string } | null>(null);
  const [distLinkBadgePos, setDistLinkBadgePos] = useState<{ x: number; y: number; text: string } | null>(null);

  useEffect(() => {
    stateRef.current = state;
    const map = mapRef.current;
    if (!map) return;
    map.getCanvas().style.cursor = state.clickMode === 'inspect' ? '' : 'crosshair';
    if (
      state.clickMode === 'draw_nogo_poly' ||
      state.clickMode === 'draw_analysis_poly' ||
      state.clickMode === 'measure'
    ) {
      map.doubleClickZoom.disable();
    } else {
      map.doubleClickZoom.enable();
    }
  }, [state]);

  // Esc 取消绘图 / 框选 / 点选模式
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && stateRef.current.clickMode !== 'inspect') {
        vtsStore.cancelInteractionMode();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // 画布尺寸自适应
  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => {
      mapRef.current?.resize();
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // =========================================================================
  // 1. 同步 WebGL AIS 船舶快照（服务端网格聚合 + 航向旋转船体符号）
  // =========================================================================
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const clusterSrc = map.getSource('vts-ais-clusters') as GeoJSONSource | undefined;
    const vesselSrc = map.getSource('vts-ais-vessels') as GeoJSONSource | undefined;
    if (!clusterSrc || !vesselSrc) return;

    const snap = state.aisSnapshot;
    if (!state.aisLayerVisible || !snap) {
      clusterSrc.setData(emptyFC());
      vesselSrc.setData(emptyFC());
      return;
    }

    const clusterFeatures: GeoJSON.Feature[] = [];
    const vesselFeatures: GeoJSON.Feature[] = [];
    const selectedMmsi = state.selectedVesselMmsi;

    if (snap.render_mode === 'clusters') {
      registerClusterSprites(map, snap.clusters);
      for (const c of snap.clusters) {
        if (c.count === 1 && c.single_mmsi) {
          vesselFeatures.push({
            type: 'Feature',
            properties: {
              mmsi: c.single_mmsi,
              ship_class: c.dominant_class,
              course: c.single_course ?? 0,
              icon: shipIconName(c.dominant_class, c.single_mmsi === selectedMmsi),
              selected: c.single_mmsi === selectedMmsi ? 1 : 0,
              speed: null,
              status: null,
              draught: null,
              report_time: snap.at_time,
              age_sec: null,
            },
            geometry: { type: 'Point', coordinates: [c.lon, c.lat] },
          });
        } else {
          clusterFeatures.push({
            type: 'Feature',
            properties: {
              id: c.id,
              count: c.count,
              dominant_class: c.dominant_class,
              icon: clusterSpriteId(c.count),
              bbox_json: JSON.stringify(c.bbox),
            },
            geometry: { type: 'Point', coordinates: [c.lon, c.lat] },
          });
        }
      }
    } else {
      for (const v of snap.vessels) {
        if (!Number.isFinite(v.lon) || !Number.isFinite(v.lat)) continue;
        const mmsiStr = String(v.mmsi);
        vesselFeatures.push({
          type: 'Feature',
          properties: {
            mmsi: mmsiStr,
            ship_class: v.ship_class || 'Unknown',
            course: v.course ?? 0,
            speed: v.speed ?? null,
            status: v.status || null,
            draught: v.draught ?? null,
            report_time: v.report_time,
            age_sec: v.age_sec ?? null,
            icon: shipIconName(v.ship_class, mmsiStr === selectedMmsi),
            selected: mmsiStr === selectedMmsi ? 1 : 0,
          },
          geometry: { type: 'Point', coordinates: [v.lon, v.lat] },
        });
      }
    }

    // 若当前选中船在当前时刻存在但不在聚合/视野子集中，补渲染其高亮图标
    const selPos = state.selectedVesselDetail?.at_time_state;
    if (
      selectedMmsi &&
      selPos &&
      Number.isFinite(selPos.lon) &&
      Number.isFinite(selPos.lat) &&
      !vesselFeatures.some((f) => f.properties?.mmsi === selectedMmsi)
    ) {
      vesselFeatures.push({
        type: 'Feature',
        properties: {
          mmsi: selectedMmsi,
          ship_class: selPos.ship_class || 'Unknown',
          course: selPos.course ?? 0,
          speed: selPos.speed ?? null,
          status: selPos.status || null,
          draught: selPos.draught ?? null,
          report_time: selPos.report_time,
          age_sec: selPos.age_sec ?? null,
          icon: 'ais-ship-selected',
          selected: 1,
        },
        geometry: { type: 'Point', coordinates: [selPos.lon, selPos.lat] },
      });
    }

    clusterSrc.setData({ type: 'FeatureCollection', features: clusterFeatures });
    vesselSrc.setData({ type: 'FeatureCollection', features: vesselFeatures });
  }, [state.aisLayerVisible, state.aisSnapshot, state.selectedVesselMmsi, state.selectedVesselDetail]);

  // =========================================================================
  // 2. 同步 GFW 多船轨迹（航速分段/按船分色 + 缺失断线 + 方向箭头 + 真实时间戳回放游标）
  // =========================================================================
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const trackSrc = map.getSource('vts-ais-track') as GeoJSONSource | undefined;
    const gapSrc = map.getSource('vts-ais-gaps') as GeoJSONSource | undefined;
    const arrowSrc = map.getSource('vts-ais-arrows') as GeoJSONSource | undefined;
    const liveSrc = map.getSource('vts-ais-live') as GeoJSONSource | undefined;
    const cleanedTrackSrc = map.getSource('vts-ais-cleaned-track') as GeoJSONSource | undefined;
    const removedJumpsSrc = map.getSource('vts-ais-removed-jumps') as GeoJSONSource | undefined;
    if (!trackSrc || !gapSrc || !arrowSrc || !liveSrc) return;

    interface RenderTrack {
      mmsi: string;
      color: string;
      track: AisTrack;
      isSelected: boolean;
    }

    const renderList: RenderTrack[] = [];
    const seen = new Set<string>();
    for (const p of state.pinnedVessels) {
      if (!p.visible || !p.track || p.track.points.length === 0) continue;
      seen.add(p.mmsi);
      renderList.push({
        mmsi: p.mmsi,
        color: p.color,
        track: p.track,
        isSelected: p.mmsi === state.selectedVesselMmsi,
      });
    }
    if (
      state.selectedVesselTrack &&
      state.selectedVesselTrack.points.length > 0 &&
      !seen.has(state.selectedVesselTrack.mmsi)
    ) {
      renderList.push({
        mmsi: state.selectedVesselTrack.mmsi,
        color: '#0284c7',
        track: state.selectedVesselTrack,
        isSelected: true,
      });
    }

    const lineFeats: GeoJSON.Feature[] = [];
    const gapFeats: GeoJSON.Feature[] = [];
    const arrowFeats: GeoJSON.Feature[] = [];
    const liveFeats: GeoJSON.Feature[] = [];

    const useSpeedColors = state.aisTrackSpeedColor && renderList.length === 1;
    const targetMs = parseUtcMs(state.aisAtTime);
    let followTargetCoord: [number, number] | null = null;

    for (const item of renderList) {
      const pts = item.track.points;
      const gapMin = item.track.gap_minutes ?? 30;
      const gapMs = gapMin * 60_000;

      // 拆分为连续轨迹段（不跨缺失区间连线）
      const segments: typeof pts[] = [];
      let curSeg: typeof pts = [];
      for (let i = 0; i < pts.length; i++) {
        const pt = pts[i];
        if (curSeg.length === 0) {
          curSeg.push(pt);
          continue;
        }
        const prev = curSeg[curSeg.length - 1];
        const prevMs = parseUtcMs(prev.updatetime);
        const curMs = parseUtcMs(pt.updatetime);
        const isNewSeg =
          (prev.segment_id != null && pt.segment_id != null && prev.segment_id !== pt.segment_id) ||
          (prevMs != null && curMs != null && curMs - prevMs > gapMs);
        if (isNewSeg) {
          segments.push(curSeg);
          curSeg = [pt];
          // 缺失区间用虚线连接提示断线
          gapFeats.push({
            type: 'Feature',
            properties: { mmsi: item.mmsi, color: item.color },
            geometry: {
              type: 'LineString',
              coordinates: [
                [prev.lon, prev.lat],
                [pt.lon, pt.lat],
              ],
            },
          });
        } else {
          curSeg.push(pt);
        }
      }
      if (curSeg.length > 0) segments.push(curSeg);

      for (const seg of segments) {
        if (seg.length >= 2) {
          if (useSpeedColors) {
            for (let i = 0; i < seg.length - 1; i++) {
              const a = seg[i];
              const b = seg[i + 1];
              lineFeats.push({
                type: 'Feature',
                properties: {
                  mmsi: item.mmsi,
                  color: speedToColor(a.speed ?? b.speed),
                  width: 3.6,
                },
                geometry: {
                  type: 'LineString',
                  coordinates: [
                    [a.lon, a.lat],
                    [b.lon, b.lat],
                  ],
                },
              });
            }
          } else {
            lineFeats.push({
              type: 'Feature',
              properties: {
                mmsi: item.mmsi,
                color: item.color,
                width: item.isSelected ? 3.8 : 2.8,
              },
              geometry: {
                type: 'LineString',
                coordinates: seg.map((p) => [p.lon, p.lat]),
              },
            });
          }

          // 沿连续轨迹段均匀放置方向箭头
          const step = Math.max(4, Math.floor(seg.length / 8));
          for (let i = step; i < seg.length - 1; i += step) {
            const p0 = seg[i - 1];
            const p1 = seg[i];
            if (Math.abs(p1.lon - p0.lon) < 1e-4 && Math.abs(p1.lat - p0.lat) < 1e-4) continue;
            const brg = p1.course ?? computeBearingDeg([p0.lat, p0.lon], [p1.lat, p1.lon]);
            arrowFeats.push({
              type: 'Feature',
              properties: { mmsi: item.mmsi, bearing: brg },
              geometry: { type: 'Point', coordinates: [p1.lon, p1.lat] },
            });
          }
        }
      }

      // 起终点标记
      if (pts.length >= 1) {
        liveFeats.push({
          type: 'Feature',
          properties: { kind: 'start', mmsi: item.mmsi, color: item.color },
          geometry: { type: 'Point', coordinates: [pts[0].lon, pts[0].lat] },
        });
      }

      // 基于真实 UTC 时间戳插值当前回放位置（绝不跨缺口伪造位置）
      if (targetMs != null) {
        const interp = interpolateTrackAtUtc(item.track, targetMs, gapMin);
        if (interp.status === 'active') {
          liveFeats.push({
            type: 'Feature',
            properties: {
              kind: 'live_ship',
              mmsi: item.mmsi,
              color: item.color,
              course: interp.course ?? 0,
            },
            geometry: { type: 'Point', coordinates: [interp.lon, interp.lat] },
          });
          if (state.followMmsi === item.mmsi) {
            followTargetCoord = [interp.lon, interp.lat];
          }
        }
      }
    }

    trackSrc.setData({ type: 'FeatureCollection', features: lineFeats });
    gapSrc.setData({ type: 'FeatureCollection', features: gapFeats });
    arrowSrc.setData({ type: 'FeatureCollection', features: arrowFeats });
    liveSrc.setData({ type: 'FeatureCollection', features: liveFeats });

    if (cleanedTrackSrc && removedJumpsSrc) {
      const ov = state.cleanedTrackVisible ? state.cleanedTrackOverlay : null;
      const clFeats: GeoJSON.Feature[] = [];
      const rmFeats: GeoJSON.Feature[] = [];
      if (ov && ov.cleaned_points.length >= 2) {
        clFeats.push({
          type: 'Feature',
          properties: { mmsi: ov.mmsi, clean_id: ov.clean_id },
          geometry: {
            type: 'LineString',
            coordinates: ov.cleaned_points.map((p) => [p.lon, p.lat]),
          },
        });
      }
      if (ov && ov.removed_points.length > 0) {
        for (const jp of ov.removed_points) {
          rmFeats.push({
            type: 'Feature',
            properties: {
              mmsi: ov.mmsi,
              updatetime: jp.updatetime,
              speed: jp.speed ?? null,
            },
            geometry: { type: 'Point', coordinates: [jp.lon, jp.lat] },
          });
        }
      }
      cleanedTrackSrc.setData({ type: 'FeatureCollection', features: clFeats });
      removedJumpsSrc.setData({ type: 'FeatureCollection', features: rmFeats });
    }

    if (followTargetCoord && state.aisPlaybackPlaying) {
      map.easeTo({ center: followTargetCoord, duration: 220 });
    }
  }, [
    state.pinnedVessels,
    state.selectedVesselTrack,
    state.selectedVesselMmsi,
    state.aisTrackSpeedColor,
    state.aisAtTime,
    state.followMmsi,
    state.aisPlaybackPlaying,
    state.cleanedTrackOverlay,
    state.cleanedTrackVisible,
  ]);

  // =========================================================================
  // 2B. Phase 4: IMO 耐波稳性风险事件点叠加层（C1 骑浪 / C2 共振横摇）
  // =========================================================================
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const src = map.getSource('vts-seakeeping-risk') as GeoJSONSource | undefined;
    if (!src) return;
    const data = state.seakeepingVisible ? state.seakeepingData : null;
    if (!data || data.status !== 'ok' || !data.risk_events?.length) {
      src.setData(emptyFC());
      return;
    }
    const feats: GeoJSON.Feature[] = data.risk_events.map((ev) => ({
      type: 'Feature',
      properties: {
        mmsi: data.mmsi,
        time_utc: ev.time_utc,
        kind:
          ev.c1_surf_riding && ev.c2_resonance_roll
            ? 'both'
            : ev.c1_surf_riding
              ? 'c1'
              : 'c2',
        color:
          ev.c1_surf_riding && ev.c2_resonance_roll
            ? '#dc2626'
            : ev.c1_surf_riding
              ? '#d97706'
              : '#9333ea',
        swh_m: ev.swh_m ?? null,
        t_r_over_t_e: ev.t_r_over_t_e ?? null,
      },
      geometry: { type: 'Point', coordinates: [ev.lon, ev.lat] },
    }));
    src.setData({ type: 'FeatureCollection', features: feats });
  }, [state.seakeepingData, state.seakeepingVisible]);

  // =========================================================================
  // 2C. Phase 5: 远海台风多策略避台三方案路线 + 策略切换节点 + 避风锚地 + 台风路径
  // =========================================================================
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const tySrc = map.getSource('vts-avoidance-typhoon') as GeoJSONSource | undefined;
    const routeSrc = map.getSource('vts-avoidance-routes') as GeoJSONSource | undefined;
    const ptSrc = map.getSource('vts-avoidance-points') as GeoJSONSource | undefined;
    if (!tySrc || !routeSrc || !ptSrc) return;

    const planRes = state.avoidanceVisible ? state.avoidancePlan : null;
    const showDraftPins = state.activePanel === 'route' && state.routeEngineMode === 'avoidance';
    if (!planRes || !planRes.plans?.length) {
      tySrc.setData(emptyFC());
      if (showDraftPins) {
        const oCoord: [number, number] = [state.avoidanceOrigin[1], state.avoidanceOrigin[0]];
        const dCoord: [number, number] = [state.avoidanceDest[1], state.avoidanceDest[0]];
        routeSrc.setData({
          type: 'FeatureCollection',
          features: [
            {
              type: 'Feature',
              properties: { strategy_key: 'normal_follow', label: '待规划直连参考' },
              geometry: { type: 'LineString', coordinates: [oCoord, dCoord] },
            },
          ],
        });
        ptSrc.setData({
          type: 'FeatureCollection',
          features: [
            { type: 'Feature', properties: { kind: 'origin', label: '起航点' }, geometry: { type: 'Point', coordinates: oCoord } },
            { type: 'Feature', properties: { kind: 'dest', label: '目的港' }, geometry: { type: 'Point', coordinates: dCoord } },
          ],
        });
      } else {
        routeSrc.setData(emptyFC());
        ptSrc.setData(emptyFC());
      }
      return;
    }

    const tyFeats: GeoJSON.Feature[] = [];
    if (planRes.typhoon_track.length >= 2) {
      tyFeats.push({
        type: 'Feature',
        properties: { kind: 'line' },
        geometry: {
          type: 'LineString',
          coordinates: planRes.typhoon_track.map((p) => [p.lon, p.lat]),
        },
      });
    }
    for (const tp of planRes.typhoon_track) {
      tyFeats.push({
        type: 'Feature',
        properties: { kind: 'pt', vmax_kt: tp.vmax_kt, time_utc: tp.time_utc },
        geometry: { type: 'Point', coordinates: [tp.lon, tp.lat] },
      });
    }

    const routeFeats: GeoJSON.Feature[] = [];
    const ptFeats: GeoJSON.Feature[] = [];

    for (const pl of planRes.plans) {
      if (pl.trajectory.length >= 2) {
        routeFeats.push({
          type: 'Feature',
          properties: {
            strategy_key: pl.strategy_key,
            label: pl.label,
          },
          geometry: {
            type: 'LineString',
            coordinates: pl.trajectory.map((p) => [p.lon, p.lat]),
          },
        });
      }
      if (pl.strategy_key === 'cvar_hrl') {
        for (const dp of pl.decision_points) {
          ptFeats.push({
            type: 'Feature',
            properties: {
              kind: 'decision',
              label: dp.action_label_zh,
              time_utc: dp.time_utc,
            },
            geometry: { type: 'Point', coordinates: [dp.lon, dp.lat] },
          });
        }
        for (const sh of pl.shelters_used) {
          ptFeats.push({
            type: 'Feature',
            properties: {
              kind: 'shelter',
              label: `避风锚地 #${sh.anch_id}`,
            },
            geometry: { type: 'Point', coordinates: [sh.lon, sh.lat] },
          });
        }
      }
    }

    // 标出起终点
    ptFeats.push({
      type: 'Feature',
      properties: { kind: 'origin', label: '起航点' },
      geometry: { type: 'Point', coordinates: planRes.scenario.origin },
    });
    ptFeats.push({
      type: 'Feature',
      properties: { kind: 'dest', label: '目的港' },
      geometry: { type: 'Point', coordinates: planRes.scenario.dest },
    });

    tySrc.setData({ type: 'FeatureCollection', features: tyFeats });
    routeSrc.setData({ type: 'FeatureCollection', features: routeFeats });
    ptSrc.setData({ type: 'FeatureCollection', features: ptFeats });
  }, [
    state.avoidancePlan,
    state.avoidanceVisible,
    state.activePanel,
    state.routeEngineMode,
    state.avoidanceOrigin,
    state.avoidanceDest,
  ]);

  // =========================================================================
  // 3. 同步固定区域分析框（矩形 / 圆形 / 多边形）与草稿橡皮筋层（青蓝色，独立于红色禁航区）
  // =========================================================================
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const rectSrc = map.getSource('vts-analysis-rect') as GeoJSONSource | undefined;
    const polyDraftSrc = map.getSource('vts-analysis-poly-draft') as GeoJSONSource | undefined;

    if (rectSrc) {
      const feats: GeoJSON.Feature[] = [];
      if (state.analysisRect) {
        if (state.analysisRect.shape === 'polygon' && state.analysisRect.polygon && state.analysisRect.polygon.length >= 3) {
          feats.push({
            type: 'Feature',
            properties: { kind: 'fixed' },
            geometry: buildCustomPolygon(state.analysisRect.polygon),
          });
        } else if (state.analysisRect.shape === 'circle' && state.analysisRect.circle) {
          feats.push({
            type: 'Feature',
            properties: { kind: 'fixed' },
            geometry: buildCirclePolygon(
              state.analysisRect.circle.lat,
              state.analysisRect.circle.lon,
              state.analysisRect.circle.radius_nm,
              56,
            ),
          });
        } else {
          const [loLon, loLat, hiLon, hiLat] = state.analysisRect.bbox;
          feats.push({
            type: 'Feature',
            properties: { kind: 'fixed' },
            geometry: buildRectPolygon([loLon, loLat], [hiLon, hiLat]),
          });
        }
      }
      if (state.clickMode === 'draw_analysis_rect' && state.draftRectCorner && state.cursorLatLon) {
        feats.push({
          type: 'Feature',
          properties: { kind: 'draft' },
          geometry: buildRectPolygon(
            [state.draftRectCorner[1], state.draftRectCorner[0]],
            [state.cursorLatLon[1], state.cursorLatLon[0]],
          ),
        });
      }
      if (state.clickMode === 'draw_analysis_circle' && state.cursorLatLon) {
        const previewR = Math.max(1, Math.min(500, parseFiniteNumber(state.analysisCircleRadiusNm, 30)));
        feats.push({
          type: 'Feature',
          properties: { kind: 'draft' },
          geometry: buildCirclePolygon(state.cursorLatLon[0], state.cursorLatLon[1], previewR, 48),
        });
      }
      rectSrc.setData({ type: 'FeatureCollection', features: feats });
    }

    if (polyDraftSrc) {
      if (state.clickMode !== 'draw_analysis_poly' || state.draftAnalysisPoly.length === 0) {
        polyDraftSrc.setData(emptyFC());
      } else {
        const dFeats: GeoJSON.Feature[] = [];
        const coords = state.draftAnalysisPoly.map(([lat, lon]) => [lon, lat] as [number, number]);
        const previewPts =
          state.cursorLatLon != null ? [...state.draftAnalysisPoly, state.cursorLatLon] : [...state.draftAnalysisPoly];
        if (previewPts.length >= 3) {
          dFeats.push({
            type: 'Feature',
            properties: { kind: 'draft_fill' },
            geometry: buildCustomPolygon(previewPts),
          });
        }
        if (coords.length >= 2) {
          dFeats.push({
            type: 'Feature',
            properties: { kind: 'draft_solid' },
            geometry: { type: 'LineString', coordinates: coords },
          });
        }
        if (state.cursorLatLon != null) {
          const curCoord: [number, number] = [state.cursorLatLon[1], state.cursorLatLon[0]];
          const rubberCoords: [number, number][] =
            coords.length >= 2 ? [coords[coords.length - 1], curCoord, coords[0]] : [coords[0], curCoord];
          dFeats.push({
            type: 'Feature',
            properties: { kind: 'draft_rubber' },
            geometry: { type: 'LineString', coordinates: rubberCoords },
          });
        }
        coords.forEach((pt, idx) => {
          dFeats.push({
            type: 'Feature',
            properties: { kind: 'draft_vertex', first: idx === 0 ? 1 : 0 },
            geometry: { type: 'Point', coordinates: pt },
          });
        });
        polyDraftSrc.setData({ type: 'FeatureCollection', features: dFeats });
      }
    }
  }, [
    state.analysisRect,
    state.clickMode,
    state.draftRectCorner,
    state.draftAnalysisPoly,
    state.analysisCircleRadiusNm,
    state.cursorLatLon,
  ]);

  // =========================================================================
  // 3a. 同步 Round 3A 固定地理网格空间统计图层（C01-C06 密度/船时/航程/均速 WebGL 热力格网）
  // =========================================================================
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const gridSrc = map.getSource('vts-spatial-grid') as GeoJSONSource | undefined;
    if (!gridSrc) return;

    const data = state.spatialGridData;
    if (!state.spatialGridVisible || !data || !data.cells.length) {
      gridSrc.setData(emptyFC());
      return;
    }

    const metric = state.spatialGridMetric;
    const field = SPATIAL_METRIC_META[metric].field;
    const maxRef = data.value_stats.p95 ?? data.value_stats.max ?? 1;
    const selGx = state.selectedGridCell?.gx;
    const selGy = state.selectedGridCell?.gy;

    const features: GeoJSON.Feature[] = [];
    for (const c of data.cells) {
      const val = c[field];
      const [loLon, loLat, hiLon, hiLat] = c.bbox;
      const isSelected = selGx === c.gx && selGy === c.gy ? 1 : 0;
      features.push({
        type: 'Feature',
        properties: {
          gx: c.gx,
          gy: c.gy,
          selected: isSelected,
          color: spatialValueToColor(val, maxRef, metric),
          vessel_count: c.vessel_count,
          activity_hours: c.activity_hours,
          distance_nm: c.distance_nm,
          mean_speed_kn: c.mean_speed_kn ?? -1,
          bbox_text: `${loLat.toFixed(2)}°N~${hiLat.toFixed(2)}°N, ${loLon.toFixed(2)}°E~${hiLon.toFixed(2)}°E`,
        },
        geometry: buildRectPolygon([loLon, loLat], [hiLon, hiLat]),
      });
    }
    gridSrc.setData({ type: 'FeatureCollection', features });
  }, [state.spatialGridVisible, state.spatialGridData, state.spatialGridMetric, state.selectedGridCell]);

  // =========================================================================
  // 3a-2. 同步 Round 3B C16 密度增减发散热力图 & C18 航路质心偏移矢量层
  // =========================================================================
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const deltaSrc = map.getSource('vts-spatial-delta-grid') as GeoJSONSource | undefined;
    const shiftSrc = map.getSource('vts-corridor-shift') as GeoJSONSource | undefined;
    if (!deltaSrc || !shiftSrc) return;

    const activeDiff =
      state.compareKind === 'typhoon'
        ? state.typhoonCompareDiffView === 'after'
          ? state.typhoonCompareData?.after_vs_before
          : state.typhoonCompareData?.during_vs_before
        : state.compareKind === 'periods'
          ? state.periodCompareData
          : null;

    if (!state.deltaLayerVisible || !activeDiff || activeDiff.comparable === false || !activeDiff.delta_cells.length) {
      deltaSrc.setData(emptyFC());
      shiftSrc.setData(emptyFC());
      return;
    }

    const maxAbsRef = activeDiff.delta_stats.p95_abs || activeDiff.delta_stats.max_abs || 1;
    const unit = SPATIAL_METRIC_META[activeDiff.metric]?.unit || '';
    const dFeats: GeoJSON.Feature[] = [];
    for (const c of activeDiff.delta_cells) {
      if (Math.abs(c.delta) <= 1e-6) continue;
      const [loLon, loLat, hiLon, hiLat] = c.bbox;
      dFeats.push({
        type: 'Feature',
        properties: {
          color: deltaValueToColor(c.delta, maxAbsRef),
          val_a: c.val_a,
          val_b: c.val_b,
          delta: c.delta,
          pct_change: c.pct_change ?? -999999,
          unit,
          bbox_text: `${loLat.toFixed(2)}°N~${hiLat.toFixed(2)}°N, ${loLon.toFixed(2)}°E~${hiLon.toFixed(2)}°E`,
        },
        geometry: buildRectPolygon([loLon, loLat], [hiLon, hiLat]),
      });
    }
    deltaSrc.setData({ type: 'FeatureCollection', features: dFeats });

    const cent = activeDiff.corridor_shift?.centroid;
    if (cent && cent.shift_nm > 0.05) {
      shiftSrc.setData({
        type: 'FeatureCollection',
        features: [
          {
            type: 'Feature',
            properties: { kind: 'shift_line' },
            geometry: {
              type: 'LineString',
              coordinates: [
                [cent.from_lon, cent.from_lat],
                [cent.to_lon, cent.to_lat],
              ],
            },
          },
          {
            type: 'Feature',
            properties: { kind: 'shift_from' },
            geometry: { type: 'Point', coordinates: [cent.from_lon, cent.from_lat] },
          },
          {
            type: 'Feature',
            properties: { kind: 'shift_to' },
            geometry: { type: 'Point', coordinates: [cent.to_lon, cent.to_lat] },
          },
        ],
      });
    } else {
      shiftSrc.setData(emptyFC());
    }
  }, [
    state.deltaLayerVisible,
    state.compareKind,
    state.typhoonCompareDiffView,
    state.typhoonCompareData,
    state.periodCompareData,
  ]);

  // =========================================================================
  // 3b. 同步 M12 各类数据有效覆盖范围外框与图上标签
  // =========================================================================
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const covSrc = map.getSource('vts-data-coverage') as GeoJSONSource | undefined;
    if (!covSrc) return;
    if (!state.showDataCoverage || state.dataCoverage.length === 0) {
      covSrc.setData(emptyFC());
      return;
    }
    registerCoverageLabelSprites(map, state.dataCoverage);
    const feats: GeoJSON.Feature[] = [];
    for (const item of state.dataCoverage) {
      const boxList = item.boxes && item.boxes.length > 0 ? item.boxes : [item.bbox];
      for (const b of boxList) {
        feats.push({
          type: 'Feature',
          properties: { id: item.id, kind: 'box', color: item.color },
          geometry: buildRectPolygon([b[0], b[1]], [b[2], b[3]]),
        });
      }
      // 在覆盖框左上角放置清晰标签胶囊
      feats.push({
        type: 'Feature',
        properties: { id: item.id, kind: 'label', icon: `cov-lbl-${item.id}` },
        geometry: { type: 'Point', coordinates: [item.bbox[0], item.bbox[3]] },
      });
    }
    covSrc.setData({ type: 'FeatureCollection', features: feats });
  }, [state.showDataCoverage, state.dataCoverage]);

  // =========================================================================
  // 3c. 同步 Round 2A B1 ERA5 气象色斑栅格 (ImageSource) 与风向/涌浪箭头 (SymbolLayer)
  // =========================================================================
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const vecSrc = map.getSource('vts-era5-vectors') as GeoJSONSource | undefined;

    const fieldData = state.weatherFieldData;
    const visible =
      state.weatherField !== 'none' &&
      fieldData != null &&
      fieldData.coverage_status === 'covered' &&
      fieldData.bbox != null;

    if (!visible || !fieldData || !fieldData.bbox) {
      if (map.getLayer('vts-era5-raster-layer')) {
        map.setLayoutProperty('vts-era5-raster-layer', 'visibility', 'none');
      }
      if (vecSrc) vecSrc.setData(emptyFC());
      return;
    }

    const dataUrl = renderEra5GridToDataUrl(fieldData);
    if (dataUrl) {
      const [loLon, loLat, hiLon, hiLat] = fieldData.bbox;
      const coords: [[number, number], [number, number], [number, number], [number, number]] = [
        [loLon, hiLat],
        [hiLon, hiLat],
        [hiLon, loLat],
        [loLon, loLat],
      ];
      const existing = map.getSource('vts-era5-raster') as ImageSource | undefined;
      if (existing) {
        existing.updateImage({ url: dataUrl, coordinates: coords });
      } else {
        map.addSource('vts-era5-raster', { type: 'image', url: dataUrl, coordinates: coords });
        const beforeId = map.getLayer('vts-data-coverage-fill') ? 'vts-data-coverage-fill' : undefined;
        map.addLayer(
          {
            id: 'vts-era5-raster-layer',
            type: 'raster',
            source: 'vts-era5-raster',
            paint: { 'raster-opacity': state.weatherOpacity, 'raster-fade-duration': 0 },
          },
          beforeId,
        );
      }
      if (map.getLayer('vts-era5-raster-layer')) {
        map.setLayoutProperty('vts-era5-raster-layer', 'visibility', 'visible');
        map.setPaintProperty('vts-era5-raster-layer', 'raster-opacity', state.weatherOpacity);
      }
    }

    if (vecSrc) {
      if (!state.weatherArrowsVisible) {
        vecSrc.setData(emptyFC());
      } else {
        vecSrc.setData({
          type: 'FeatureCollection',
          features: (fieldData.vectors || []).map((v) => ({
            type: 'Feature' as const,
            properties: { flow_deg: v.flow_deg, mag: v.mag },
            geometry: { type: 'Point' as const, coordinates: [v.lon, v.lat] },
          })),
        });
      }
    }
  }, [state.weatherField, state.weatherFieldData, state.weatherArrowsVisible, state.weatherOpacity]);

  // =========================================================================
  // 4. 同步独立台风叠加层（按强度分色路径 + 四象限风圈 + UTC 时间轴自动同步）
  // =========================================================================
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const typhoonSrc = map.getSource('vts-typhoon') as GeoJSONSource | undefined;
    const windSrc = map.getSource('vts-typhoon-wind') as GeoJSONSource | undefined;
    const impactSrc = map.getSource('vts-typhoon-impact') as GeoJSONSource | undefined;
    if (!typhoonSrc || !windSrc || !impactSrc) return;

    if (!state.typhoonVisible || state.typhoonTrack.length === 0) {
      typhoonSrc.setData(emptyFC());
      windSrc.setData(emptyFC());
      impactSrc.setData(emptyFC());
      return;
    }

    const track = state.typhoonTrack;
    const tFeats: GeoJSON.Feature[] = [];
    const wFeats: GeoJSON.Feature[] = [];

    const curMs = parseUtcMs(state.aisAtTime);
    const synced = curMs != null ? findNearestTyphoonPointAtUtc(track, curMs) : null;
    const activeIdx = synced ? synced.index : track.length - 1;

    // B08: 按风速强度等级逐段着色台风历史路径
    for (let i = 0; i < track.length - 1; i++) {
      const a = track[i];
      const b = track[i + 1];
      const st = typhoonIntensityOf(a.max_wind_kt ?? b.max_wind_kt);
      const isElapsed = !synced || i < activeIdx;
      tFeats.push({
        type: 'Feature',
        properties: {
          kind: isElapsed ? 'typhoon_seg_elapsed' : 'typhoon_seg_future',
          color: st.color,
        },
        geometry: {
          type: 'LineString',
          coordinates: [
            [a.lon, a.lat],
            [b.lon, b.lat],
          ],
        },
      });
    }

    // 严格遵守台风生命周期：超出生命周期时保留历史路径，但绝不回退展示旧风圈
    if (synced) {
      (['r34', 'r50', 'r64'] as const).forEach((lvl) => {
        const poly = buildWindQuadrantPolygon(synced.point, lvl);
        if (poly) wFeats.push({ type: 'Feature', properties: { level: lvl }, geometry: poly });
      });
    }

    track.forEach((p, idx) => {
      const st = typhoonIntensityOf(p.max_wind_kt);
      tFeats.push({
        type: 'Feature',
        properties: {
          kind: synced && idx === activeIdx ? 'typhoon_active' : 'typhoon_pt',
          index: idx,
          obs_time: p.obs_time,
          wind: p.max_wind_kt ?? null,
          color: st.color,
        },
        geometry: { type: 'Point', coordinates: [p.lon, p.lat] },
      });
    });

    // B20/B21: 按当前帧(moment)或期间去重(period)结果精准高亮受影响船，超出生命周期时清除当前帧附近船
    const impactFeats: GeoJSON.Feature[] = [];
    const screen = state.typhoonScreenData;
    const allowScreenMarkers =
      state.typhoonIncludeImpact &&
      screen &&
      screen.status === 'ok' &&
      (screen.mode === 'period' || Boolean(synced));
    if (allowScreenMarkers) {
      for (const v of screen.map_vessels || []) {
        if (!Number.isFinite(v.lon) || !Number.isFinite(v.lat)) continue;
        const meta = RING_STATUS_META[v.ring_status] || { color: '#dc2626' };
        impactFeats.push({
          type: 'Feature',
          properties: {
            mmsi: String(v.mmsi),
            distance_nm: v.distance_nm,
            ring_status: v.ring_status,
            r34_ratio: v.r34_ratio ?? null,
            report_time: v.report_time ?? null,
            storm_obs_time: v.storm_obs_time ?? null,
            storm_lat: v.storm_lat ?? null,
            storm_lon: v.storm_lon ?? null,
            color: meta.color,
          },
          geometry: { type: 'Point', coordinates: [v.lon, v.lat] },
        });
      }
    }

    typhoonSrc.setData({ type: 'FeatureCollection', features: tFeats });
    windSrc.setData({ type: 'FeatureCollection', features: wFeats });
    impactSrc.setData({ type: 'FeatureCollection', features: impactFeats });
  }, [
    state.typhoonVisible,
    state.typhoonTrack,
    state.typhoonIncludeImpact,
    state.typhoonScreenData,
    state.aisAtTime,
  ]);

  // B26: 船舶 ↔ 台风中心关键时刻距离连线与中点读数标牌
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const linkSrc = map.getSource('vts-typhoon-dist-link') as GeoJSONSource | undefined;
    if (!linkSrc) return;
    const link = state.typhoonDistanceLink;
    if (!link || !state.typhoonVisible) {
      linkSrc.setData(emptyFC());
      setDistLinkBadgePos(null);
      return;
    }

    linkSrc.setData({
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { kind: 'dist_line' },
          geometry: {
            type: 'LineString',
            coordinates: [
              [link.vesselLon, link.vesselLat],
              [link.stormLon, link.stormLat],
            ],
          },
        },
        {
          type: 'Feature',
          properties: { kind: 'dist_vessel' },
          geometry: { type: 'Point', coordinates: [link.vesselLon, link.vesselLat] },
        },
        {
          type: 'Feature',
          properties: { kind: 'dist_storm' },
          geometry: { type: 'Point', coordinates: [link.stormLon, link.stormLat] },
        },
      ],
    });

    const updateBadge = () => {
      const m = mapRef.current;
      if (!m) return;
      const midLon = (link.vesselLon + link.stormLon) / 2;
      const midLat = (link.vesselLat + link.stormLat) / 2;
      const px = m.project([midLon, midLat]);
      const ratioText = link.r34Ratio != null ? ` · R34比 ${link.r34Ratio.toFixed(2)}` : '';
      const quadText = link.quadrant ? ` (${link.quadrant})` : '';
      setDistLinkBadgePos({
        x: px.x,
        y: px.y,
        text: `${link.mmsi} ↔ 台风 ${link.distanceNm.toFixed(1)} nm${quadText}${ratioText}`,
      });
    };
    updateBadge();
    map.on('move', updateBadge);
    return () => {
      map.off('move', updateBadge);
    };
  }, [state.typhoonDistanceLink, state.typhoonVisible]);

  // =========================================================================
  // 5. 同步 S-100 候选航线、受控本船、会遇他船与已闭合禁航区（完整保留原逻辑）
  // =========================================================================
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;

    const routesSrc = map.getSource('vts-routes') as GeoJSONSource | undefined;
    if (routesSrc) {
      routesSrc.setData({
        type: 'FeatureCollection',
        features: state.plans.map((p) => ({
          type: 'Feature',
          properties: {
            plan_id: p.plan_id,
            color: STRATEGY_COLORS[p.strategy] || '#127c78',
            selected: p.plan_id === state.selectedPlanId ? 1 : 0,
            compliant: p.metrics.compliant ? 1 : 0,
          },
          geometry: { type: 'LineString', coordinates: p.waypoints.map(([lat, lon]) => [lon, lat]) },
        })),
      });
    }

    const ownSrc = map.getSource('vts-own-ship') as GeoJSONSource | undefined;
    const timelineActive = state.bottomTrayOpen && state.bottomTrayTab === 'timeline';
    const activePlan = state.plans.find((p) => p.plan_id === state.selectedPlanId);
    const ownSpeedKn = parseFiniteNumber(state.ownShip.speedKn, 10.0);
    const simActive = timelineActive && state.mode === 's100' && Boolean(activePlan && activePlan.waypoints.length >= 2);

    let simOwnPos: [number, number] = state.ownShip.position;
    let simHeading = computeBearingDeg(
      state.ownShip.position,
      activePlan && activePlan.waypoints.length >= 2 ? activePlan.waypoints[1] : state.ownShip.destination,
    );
    let simElapsedMin = 0;
    if (simActive && activePlan) {
      const fullStats = interpolateAlongWaypoints(activePlan.waypoints, ownSpeedKn, 1e6);
      simElapsedMin = state.timelineProgress * fullStats.totalMin;
      const curOwn = interpolateAlongWaypoints(activePlan.waypoints, ownSpeedKn, simElapsedMin);
      simOwnPos = [curOwn.lat, curOwn.lon];
      simHeading = curOwn.heading;
    }

    if (ownSrc) {
      const features: GeoJSON.Feature[] = [];
      const bowEnd = offsetLatLon(simOwnPos[0], simOwnPos[1], simHeading, (ownSpeedKn * 1852 * 10) / 60);
      if (state.showEndpoints || state.plans.length > 0) {
        features.push({
          type: 'Feature',
          properties: { kind: 'own_vec' },
          geometry: { type: 'LineString', coordinates: [[simOwnPos[1], simOwnPos[0]], bowEnd] },
        });
        features.push({
          type: 'Feature',
          properties: { kind: 'own_ship', heading: simHeading, label: `${state.ownShip.name} (本船)` },
          geometry: { type: 'Point', coordinates: [simOwnPos[1], simOwnPos[0]] },
        });
        features.push({
          type: 'Feature',
          properties: { kind: 'own_dest', label: `目的点 (${state.ownShip.name})` },
          geometry: { type: 'Point', coordinates: [state.ownShip.destination[1], state.ownShip.destination[0]] },
        });
      }
      if (activePlan && activePlan.waypoints.length > 2) {
        activePlan.waypoints.slice(1, -1).forEach(([lat, lon], idx) => {
          features.push({
            type: 'Feature',
            properties: { kind: 'wp', label: `WP${idx + 1}` },
            geometry: { type: 'Point', coordinates: [lon, lat] },
          });
        });
      }
      ownSrc.setData({ type: 'FeatureCollection', features });
    }

    const targetsSrc = map.getSource('vts-target') as GeoJSONSource | undefined;
    const simLinkFeats: GeoJSON.Feature[] = [];
    if (targetsSrc) {
      const feats: GeoJSON.Feature[] = [];
      let closestTargetCoord: [number, number] | null = null;
      let closestDistNm = Infinity;
      for (const tgt of state.targetShips) {
        let tLat = tgt.lat;
        let tLon = tgt.lon;
        if (simActive && simElapsedMin > 0 && tgt.sog > 0) {
          const moved = offsetLatLon(tgt.lat, tgt.lon, tgt.cog, (tgt.sog * 1852 * simElapsedMin) / 60);
          tLon = moved[0];
          tLat = moved[1];
          feats.push({
            type: 'Feature',
            properties: { kind: 'target_trail', id: tgt.id },
            geometry: { type: 'LineString', coordinates: [[tgt.lon, tgt.lat], [tLon, tLat]] },
          });
        }
        if (simActive) {
          const dNm = haversineNm(simOwnPos, [tLat, tLon]);
          if (dNm < closestDistNm) {
            closestDistNm = dNm;
            closestTargetCoord = [tLon, tLat];
          }
        }
        const endCoord = offsetLatLon(tLat, tLon, tgt.cog, (tgt.sog * 1852 * 15) / 60);
        feats.push({
          type: 'Feature',
          properties: { kind: 'target_vec', id: tgt.id },
          geometry: { type: 'LineString', coordinates: [[tLon, tLat], endCoord] },
        });
        feats.push({
          type: 'Feature',
          properties: {
            kind: 'target_ship',
            id: tgt.id,
            cog: tgt.cog,
            icon: tgt.id === state.selectedTargetId ? 'target-ship-selected-icon' : 'target-ship-icon',
            label: `${tgt.name} (${SHIP_TYPE_LABELS[tgt.ship_type] || '他船'} · ${tgt.sog}kn)`,
          },
          geometry: { type: 'Point', coordinates: [tLon, tLat] },
        });
      }
      if (simActive && closestTargetCoord) {
        simLinkFeats.push({
          type: 'Feature',
          properties: { danger: closestDistNm < 0.5 ? 1 : 0 },
          geometry: { type: 'LineString', coordinates: [[simOwnPos[1], simOwnPos[0]], closestTargetCoord] },
        });
      }
      targetsSrc.setData({ type: 'FeatureCollection', features: feats });
    }
    const simLinkSrc = map.getSource('vts-sim-link') as GeoJSONSource | undefined;
    if (simLinkSrc) simLinkSrc.setData({ type: 'FeatureCollection', features: simLinkFeats });

    const nogoSrc = map.getSource('vts-nogo') as GeoJSONSource | undefined;
    if (nogoSrc) {
      const nogoFeatures: GeoJSON.Feature[] = [];
      for (const z of state.noGoZones) {
        if (z.kind === 'polygon' && z.polygon && z.polygon.length >= 3) {
          nogoFeatures.push({
            type: 'Feature',
            properties: { id: z.id, kind: 'area', label: z.label },
            geometry: buildCustomPolygon(z.polygon),
          });
        } else if (typeof z.lat === 'number' && typeof z.lon === 'number') {
          nogoFeatures.push({
            type: 'Feature',
            properties: { id: z.id, kind: 'area', label: z.label },
            geometry: buildCirclePolygon(z.lat, z.lon, z.radius_nm || 0.25),
          });
        }
      }
      nogoSrc.setData({ type: 'FeatureCollection', features: nogoFeatures });
    }
  }, [
    state.mode,
    state.plans,
    state.selectedPlanId,
    state.showEndpoints,
    state.ownShip,
    state.targetShips,
    state.selectedTargetId,
    state.noGoZones,
    state.bottomTrayOpen,
    state.bottomTrayTab,
    state.timelineProgress,
  ]);

  // 多边形禁航区草稿层
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const draftSrc = map.getSource('vts-nogo-draft') as GeoJSONSource | undefined;
    if (!draftSrc) return;
    if (state.clickMode !== 'draw_nogo_poly' || state.draftPolygon.length === 0) {
      draftSrc.setData(emptyFC());
      return;
    }
    const feats: GeoJSON.Feature[] = [];
    const coords = state.draftPolygon.map(([lat, lon]) => [lon, lat] as [number, number]);
    const previewPts = state.cursorLatLon != null ? [...state.draftPolygon, state.cursorLatLon] : [...state.draftPolygon];
    if (previewPts.length >= 3) {
      feats.push({ type: 'Feature', properties: { kind: 'draft_fill' }, geometry: buildCustomPolygon(previewPts) });
    }
    if (coords.length >= 2) {
      feats.push({ type: 'Feature', properties: { kind: 'draft_solid' }, geometry: { type: 'LineString', coordinates: coords } });
    }
    if (state.cursorLatLon != null) {
      const curCoord: [number, number] = [state.cursorLatLon[1], state.cursorLatLon[0]];
      const rubberCoords: [number, number][] =
        coords.length >= 2 ? [coords[coords.length - 1], curCoord, coords[0]] : [coords[0], curCoord];
      feats.push({ type: 'Feature', properties: { kind: 'draft_rubber' }, geometry: { type: 'LineString', coordinates: rubberCoords } });
    }
    coords.forEach((pt, idx) => {
      feats.push({
        type: 'Feature',
        properties: { kind: 'draft_vertex', first: idx === 0 ? 1 : 0 },
        geometry: { type: 'Point', coordinates: pt },
      });
    });
    draftSrc.setData({ type: 'FeatureCollection', features: feats });
  }, [state.clickMode, state.draftPolygon, state.cursorLatLon]);

  // 测距尺线层
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const mSrc = map.getSource('vts-measure') as GeoJSONSource | undefined;
    if (!mSrc) return;
    const pts = state.measurePoints;
    if (pts.length === 0) {
      mSrc.setData(emptyFC());
      setMeasureBadgePos(null);
      return;
    }
    const feats: GeoJSON.Feature[] = [];
    const coords = pts.map(([lat, lon]) => [lon, lat] as [number, number]);
    if (coords.length >= 2) {
      feats.push({ type: 'Feature', properties: { kind: 'measure_solid' }, geometry: { type: 'LineString', coordinates: coords } });
    }
    const showRubber = state.clickMode === 'measure' && state.cursorLatLon != null;
    if (showRubber && state.cursorLatLon) {
      feats.push({
        type: 'Feature',
        properties: { kind: 'measure_rubber' },
        geometry: { type: 'LineString', coordinates: [coords[coords.length - 1], [state.cursorLatLon[1], state.cursorLatLon[0]]] },
      });
    }
    coords.forEach((c, idx) => {
      feats.push({ type: 'Feature', properties: { kind: 'measure_pt', idx }, geometry: { type: 'Point', coordinates: c } });
    });
    mSrc.setData({ type: 'FeatureCollection', features: feats });

    let totalNm = 0;
    for (let i = 0; i < pts.length - 1; i++) totalNm += haversineNm(pts[i], pts[i + 1]);
    let lastBrg: number | null = pts.length >= 2 ? computeBearingDeg(pts[pts.length - 2], pts[pts.length - 1]) : null;
    let anchorLL: [number, number] = coords[coords.length - 1];
    if (showRubber && state.cursorLatLon) {
      totalNm += haversineNm(pts[pts.length - 1], state.cursorLatLon);
      lastBrg = computeBearingDeg(pts[pts.length - 1], state.cursorLatLon);
      anchorLL = [state.cursorLatLon[1], state.cursorLatLon[0]];
    }
    const px = map.project(anchorLL);
    const label =
      totalNm > 0
        ? `${totalNm.toFixed(2)} nm (${(totalNm * 1.852).toFixed(2)} km)${lastBrg != null ? ` · ${Math.round(lastBrg)}°` : ''}`
        : '点击下一点测距';
    setMeasureBadgePos({ x: px.x, y: px.y, text: label });
  }, [state.measurePoints, state.clickMode, state.cursorLatLon]);

  // 剖面图 / 航速曲线悬停游标点
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReadyRef.current) return;
    const src = map.getSource('vts-profile-cursor') as GeoJSONSource | undefined;
    if (!src) return;
    if (!state.profileHoverCoord) {
      src.setData(emptyFC());
      return;
    }
    src.setData({
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: {},
          geometry: { type: 'Point', coordinates: [state.profileHoverCoord[1], state.profileHoverCoord[0]] },
        },
      ],
    });
  }, [state.profileHoverCoord]);

  // 同步图层开关与底图样式
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    applyChartBasemapTheme(map, state.basemap);
    if (!mapReadyRef.current) return;
    (Object.keys(LAYER_GROUPS) as LayerToggleKey[]).forEach((key) => {
      if (key === 'osm') return;
      const vis = state.layersOn[key] ? 'visible' : 'none';
      LAYER_GROUPS[key].ids.forEach((id) => {
        if (map.getLayer(id)) map.setLayoutProperty(id, 'visibility', vis);
      });
    });
  }, [state.layersOn, state.basemap]);

  // 缩放与指北指令
  useEffect(() => {
    const map = mapRef.current;
    const cmd = state.mapCommand;
    if (!map || !cmd || cmd.nonce === lastCmdNonceRef.current) return;
    lastCmdNonceRef.current = cmd.nonce;
    if (cmd.kind === 'zoom_in') map.zoomIn({ duration: 220 });
    else if (cmd.kind === 'zoom_out') map.zoomOut({ duration: 220 });
    else if (cmd.kind === 'reset_north') map.resetNorthPitch({ duration: 300 });
  }, [state.mapCommand]);

  // 图上探针气泡锚点
  useEffect(() => {
    const map = mapRef.current;
    const coord = inspectLatLon(state.inspect);
    if (map && mapReadyRef.current) {
      const probeSrc = map.getSource('vts-probe-point') as GeoJSONSource | undefined;
      if (probeSrc) {
        probeSrc.setData(
          coord
            ? {
                type: 'FeatureCollection',
                features: [{ type: 'Feature', properties: {}, geometry: { type: 'Point', coordinates: coord } }],
              }
            : emptyFC(),
        );
      }
    }
    if (!map || !coord || !containerRef.current) {
      setProbeAnchor(null);
      return;
    }
    const updateAnchor = () => {
      const el = containerRef.current;
      if (!el) return;
      const pt = map.project(coord);
      const vw = el.clientWidth;
      const vh = el.clientHeight;
      if (pt.x < -20 || pt.y < -20 || pt.x > vw + 20 || pt.y > vh + 20) {
        setProbeAnchor(null);
      } else {
        setProbeAnchor({ x: pt.x, y: pt.y, vw, vh });
      }
    };
    updateAnchor();
    map.on('move', updateAnchor);
    map.on('resize', updateAnchor);
    return () => {
      map.off('move', updateAnchor);
      map.off('resize', updateAnchor);
    };
  }, [state.inspect]);

  // 飞往目标视野指令
  useEffect(() => {
    const map = mapRef.current;
    const ft = state.flyTo;
    if (!map || !ft || ft.nonce === lastFlyNonceRef.current) return;
    lastFlyNonceRef.current = ft.nonce;
    const leftPad = stateRef.current.activePanel ? 428 : 84;
    const rightPad = stateRef.current.copilotOpen ? 460 : 84;
    if (ft.bounds) {
      map.fitBounds(
        [
          [ft.bounds[0], ft.bounds[1]],
          [ft.bounds[2], ft.bounds[3]],
        ],
        { padding: { top: 84, bottom: 96, left: leftPad, right: rightPad }, maxZoom: 13.5, duration: 480 },
      );
    } else if (ft.center) {
      map.flyTo({ center: ft.center, zoom: ft.zoom ?? 11.2, duration: 480 });
    }
  }, [state.flyTo]);

  // =========================================================================
  // 初始化 MapLibre 实例与全部 WebGL 图层（默认定位台湾海峡 AIS 视野）
  // =========================================================================
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const initView = getInitialMapView();
    const map = new MapLibreMap({
      container: el,
      style: buildBasemapStyle(stateRef.current.basemap === 'osm'),
      center: initView.center,
      zoom: initView.zoom,
      attributionControl: false,
    });
    map.addControl(new ScaleControl({ maxWidth: 110, unit: 'nautical' }), 'bottom-right');
    map.addControl(new AttributionControl({ compact: true }), 'bottom-right');
    mapRef.current = map;

    let disposed = false;

    const notifyViewport = () => {
      if (disposed) return;
      const b = map.getBounds();
      const c = map.getCenter();
      vtsStore.onMapViewportChange(
        [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()],
        map.getZoom(),
        [c.lng, c.lat],
      );
    };

    map.on('load', () => {
      if (disposed) return;
      registerMaritimeIcons(map);

      [
        'vts-spatial-grid',
        'vts-spatial-delta-grid',
        'vts-corridor-shift',
        'vts-data-coverage',
        'vts-era5-vectors',
        'vts-nogo',
        'vts-nogo-draft',
        'vts-analysis-rect',
        'vts-analysis-poly-draft',
        'vts-measure',
        'vts-typhoon-wind',
        'vts-typhoon',
        'vts-typhoon-impact',
        'vts-typhoon-dist-link',
        'vts-ais-gaps',
        'vts-ais-track',
        'vts-ais-cleaned-track',
        'vts-ais-removed-jumps',
        'vts-seakeeping-risk',
        'vts-avoidance-typhoon',
        'vts-avoidance-routes',
        'vts-avoidance-points',
        'vts-ais-arrows',
        'vts-ais-vessels',
        'vts-ais-clusters',
        'vts-ais-live',
        'vts-routes',
        'vts-sim-link',
        'vts-target',
        'vts-own-ship',
        'vts-profile-cursor',
        'vts-probe-point',
      ].forEach((id) => {
        if (!map.getSource(id)) map.addSource(id, { type: 'geojson', data: emptyFC() });
      });

      // ERA5 风向 / 涌浪流向箭头 WebGL 符号层（位于色斑上方、船舶下方）
      map.addLayer({
        id: 'vts-era5-vectors-sym',
        type: 'symbol',
        source: 'vts-era5-vectors',
        layout: {
          'icon-image': 'weather-arrow-icon',
          'icon-size': 0.72,
          'icon-rotate': ['coalesce', ['get', 'flow_deg'], 0],
          'icon-rotation-alignment': 'map',
          'icon-allow-overlap': true,
        },
        paint: { 'icon-opacity': 0.85 },
      });

      // Round 3A 固定地理网格空间统计层（位于船舶/轨迹下方，点击空位直接查看网格详情 C06）
      map.addLayer({
        id: 'vts-spatial-grid-fill',
        type: 'fill',
        source: 'vts-spatial-grid',
        paint: {
          'fill-color': ['get', 'color'],
          'fill-opacity': 0.68,
        },
      });
      map.addLayer({
        id: 'vts-spatial-grid-line',
        type: 'line',
        source: 'vts-spatial-grid',
        paint: {
          'line-color': 'rgba(15, 23, 42, 0.16)',
          'line-width': 0.65,
        },
      });
      map.addLayer({
        id: 'vts-spatial-grid-selected',
        type: 'line',
        source: 'vts-spatial-grid',
        filter: ['==', ['get', 'selected'], 1],
        paint: {
          'line-color': '#0f172a',
          'line-width': 2.6,
        },
      });

      // Round 3B C16 密度变化发散热力图层 & C18 航路质心偏移矢量
      map.addLayer({
        id: 'vts-spatial-delta-fill',
        type: 'fill',
        source: 'vts-spatial-delta-grid',
        paint: {
          'fill-color': ['get', 'color'],
          'fill-opacity': 0.72,
        },
      });
      map.addLayer({
        id: 'vts-spatial-delta-line',
        type: 'line',
        source: 'vts-spatial-delta-grid',
        paint: {
          'line-color': 'rgba(15, 23, 42, 0.14)',
          'line-width': 0.6,
        },
      });
      map.addLayer({
        id: 'vts-corridor-shift-line',
        type: 'line',
        source: 'vts-corridor-shift',
        filter: ['==', ['get', 'kind'], 'shift_line'],
        paint: {
          'line-color': '#6d28d9',
          'line-width': 3.2,
          'line-dasharray': [4, 2],
        },
      });
      map.addLayer({
        id: 'vts-corridor-shift-pts',
        type: 'circle',
        source: 'vts-corridor-shift',
        filter: ['!=', ['get', 'kind'], 'shift_line'],
        paint: {
          'circle-radius': 6.5,
          'circle-color': ['case', ['==', ['get', 'kind'], 'shift_from'], '#0284c7', '#dc2626'],
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 2.2,
        },
      });

      // M12 各类数据有效覆盖范围外框与图上标签（位于业务数据之下，不遮挡船舶点击）
      map.addLayer({
        id: 'vts-data-coverage-fill',
        type: 'fill',
        source: 'vts-data-coverage',
        filter: ['==', ['get', 'kind'], 'box'],
        paint: { 'fill-color': ['get', 'color'], 'fill-opacity': 0.05 },
      });
      map.addLayer({
        id: 'vts-data-coverage-line',
        type: 'line',
        source: 'vts-data-coverage',
        filter: ['==', ['get', 'kind'], 'box'],
        paint: {
          'line-color': ['get', 'color'],
          'line-width': 2.2,
          'line-dasharray': [6, 4],
          'line-opacity': 0.88,
        },
      });
      map.addLayer({
        id: 'vts-data-coverage-label',
        type: 'symbol',
        source: 'vts-data-coverage',
        filter: ['==', ['get', 'kind'], 'label'],
        layout: {
          'icon-image': ['get', 'icon'],
          'icon-size': 0.72,
          'icon-anchor': 'top-left',
          'icon-offset': [8, 8],
          'icon-allow-overlap': true,
        },
      });

      // 优先注册 AIS / 台风 / 分析框 / 航线 WebGL 图层，确保首屏船位立即可渲染，无需等待吴淞口 S-101 加载
      map.addLayer({
        id: 'vts-nogo-fill',
        type: 'fill',
        source: 'vts-nogo',
        filter: ['==', ['get', 'kind'], 'area'],
        paint: { 'fill-color': '#e11d48', 'fill-opacity': 0.23 },
      });
      map.addLayer({
        id: 'vts-nogo-line',
        type: 'line',
        source: 'vts-nogo',
        filter: ['==', ['get', 'kind'], 'area'],
        paint: { 'line-color': '#be123c', 'line-width': 2.0, 'line-dasharray': [3, 2] },
      });
      map.addLayer({
        id: 'vts-nogo-draft-fill',
        type: 'fill',
        source: 'vts-nogo-draft',
        filter: ['==', ['get', 'kind'], 'draft_fill'],
        paint: { 'fill-color': '#f43f5e', 'fill-opacity': 0.16 },
      });
      map.addLayer({
        id: 'vts-nogo-draft-solid',
        type: 'line',
        source: 'vts-nogo-draft',
        filter: ['==', ['get', 'kind'], 'draft_solid'],
        paint: { 'line-color': '#be123c', 'line-width': 2.3 },
      });
      map.addLayer({
        id: 'vts-nogo-draft-rubber',
        type: 'line',
        source: 'vts-nogo-draft',
        filter: ['==', ['get', 'kind'], 'draft_rubber'],
        paint: { 'line-color': '#e11d48', 'line-width': 1.7, 'line-dasharray': [3, 3] },
      });
      map.addLayer({
        id: 'vts-nogo-draft-pts',
        type: 'circle',
        source: 'vts-nogo-draft',
        filter: ['==', ['get', 'kind'], 'draft_vertex'],
        paint: {
          'circle-radius': ['case', ['==', ['get', 'first'], 1], 7, 5],
          'circle-color': ['case', ['==', ['get', 'first'], 1], '#fbbf24', '#e11d48'],
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 2,
        },
      });

      // 矩形 / 多边形分析选区与草稿层（青蓝色，与红色禁航区清晰区分）
      map.addLayer({
        id: 'vts-analysis-rect-fill',
        type: 'fill',
        source: 'vts-analysis-rect',
        paint: {
          'fill-color': '#0284c7',
          'fill-opacity': ['case', ['==', ['get', 'kind'], 'draft'], 0.12, 0.09],
        },
      });
      map.addLayer({
        id: 'vts-analysis-rect-line',
        type: 'line',
        source: 'vts-analysis-rect',
        paint: {
          'line-color': '#0284c7',
          'line-width': 2.2,
          'line-dasharray': [5, 3],
        },
      });
      map.addLayer({
        id: 'vts-analysis-poly-draft-fill',
        type: 'fill',
        source: 'vts-analysis-poly-draft',
        filter: ['==', ['get', 'kind'], 'draft_fill'],
        paint: { 'fill-color': '#0284c7', 'fill-opacity': 0.14 },
      });
      map.addLayer({
        id: 'vts-analysis-poly-draft-solid',
        type: 'line',
        source: 'vts-analysis-poly-draft',
        filter: ['==', ['get', 'kind'], 'draft_solid'],
        paint: { 'line-color': '#0369a1', 'line-width': 2.3 },
      });
      map.addLayer({
        id: 'vts-analysis-poly-draft-rubber',
        type: 'line',
        source: 'vts-analysis-poly-draft',
        filter: ['==', ['get', 'kind'], 'draft_rubber'],
        paint: { 'line-color': '#0284c7', 'line-width': 1.8, 'line-dasharray': [3, 3] },
      });
      map.addLayer({
        id: 'vts-analysis-poly-draft-pts',
        type: 'circle',
        source: 'vts-analysis-poly-draft',
        filter: ['==', ['get', 'kind'], 'draft_vertex'],
        paint: {
          'circle-radius': ['case', ['==', ['get', 'first'], 1], 7, 5],
          'circle-color': ['case', ['==', ['get', 'first'], 1], '#fbbf24', '#0284c7'],
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 2,
        },
      });

      // 独立台风叠加层
      map.addLayer({
        id: 'vts-typhoon-wind-fill',
        type: 'fill',
        source: 'vts-typhoon-wind',
        paint: {
          'fill-color': ['match', ['get', 'level'], 'r64', '#b91c1c', 'r50', '#ea580c', '#f59e0b'],
          'fill-opacity': ['match', ['get', 'level'], 'r64', 0.25, 'r50', 0.16, 0.1],
        },
      });
      map.addLayer({
        id: 'vts-typhoon-wind-line',
        type: 'line',
        source: 'vts-typhoon-wind',
        paint: {
          'line-color': ['match', ['get', 'level'], 'r64', '#991b1b', 'r50', '#c2410c', '#d97706'],
          'line-width': 1.2,
          'line-dasharray': [4, 2],
        },
      });
      map.addLayer({
        id: 'vts-typhoon-seg-future',
        type: 'line',
        source: 'vts-typhoon',
        filter: ['==', ['get', 'kind'], 'typhoon_seg_future'],
        paint: {
          'line-color': ['coalesce', ['get', 'color'], '#dc2626'],
          'line-width': 2.2,
          'line-dasharray': [4, 3],
          'line-opacity': 0.52,
        },
      });
      map.addLayer({
        id: 'vts-typhoon-seg-elapsed',
        type: 'line',
        source: 'vts-typhoon',
        filter: ['==', ['get', 'kind'], 'typhoon_seg_elapsed'],
        paint: {
          'line-color': ['coalesce', ['get', 'color'], '#dc2626'],
          'line-width': 3.6,
          'line-opacity': 0.94,
        },
      });
      map.addLayer({
        id: 'vts-typhoon-pts',
        type: 'circle',
        source: 'vts-typhoon',
        filter: ['==', ['get', 'kind'], 'typhoon_pt'],
        paint: {
          'circle-radius': 4.6,
          'circle-color': ['coalesce', ['get', 'color'], '#ef4444'],
          'circle-stroke-color': '#fff',
          'circle-stroke-width': 1.3,
        },
      });
      map.addLayer({
        id: 'vts-typhoon-active',
        type: 'circle',
        source: 'vts-typhoon',
        filter: ['==', ['get', 'kind'], 'typhoon_active'],
        paint: {
          'circle-radius': 9.5,
          'circle-color': ['coalesce', ['get', 'color'], '#dc2626'],
          'circle-stroke-color': '#fef08a',
          'circle-stroke-width': 3,
        },
      });
      map.addLayer({
        id: 'vts-typhoon-impact-pts',
        type: 'circle',
        source: 'vts-typhoon-impact',
        paint: {
          'circle-radius': 6.5,
          'circle-color': ['coalesce', ['get', 'color'], '#dc2626'],
          'circle-opacity': 0.28,
          'circle-stroke-color': ['coalesce', ['get', 'color'], '#dc2626'],
          'circle-stroke-width': 2.2,
        },
      });
      map.addLayer({
        id: 'vts-typhoon-dist-line',
        type: 'line',
        source: 'vts-typhoon-dist-link',
        filter: ['==', ['get', 'kind'], 'dist_line'],
        paint: {
          'line-color': '#7c3aed',
          'line-width': 2.6,
          'line-dasharray': [4, 3],
          'line-opacity': 0.92,
        },
      });
      map.addLayer({
        id: 'vts-typhoon-dist-pts',
        type: 'circle',
        source: 'vts-typhoon-dist-link',
        filter: ['!=', ['get', 'kind'], 'dist_line'],
        paint: {
          'circle-radius': 6.5,
          'circle-color': ['case', ['==', ['get', 'kind'], 'dist_storm'], '#dc2626', '#7c3aed'],
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 2.2,
        },
      });

      // GFW 多船轨迹、断线虚线与方向箭头
      map.addLayer({
        id: 'vts-ais-gaps-line',
        type: 'line',
        source: 'vts-ais-gaps',
        paint: {
          'line-color': ['get', 'color'],
          'line-width': 1.8,
          'line-dasharray': [2, 4],
          'line-opacity': 0.52,
        },
      });
      map.addLayer({
        id: 'vts-ais-track-casing',
        type: 'line',
        source: 'vts-ais-track',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: { 'line-color': '#ffffff', 'line-width': 5.8, 'line-opacity': 0.72 },
      });
      map.addLayer({
        id: 'vts-ais-track-line',
        type: 'line',
        source: 'vts-ais-track',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': ['get', 'color'],
          'line-width': ['coalesce', ['get', 'width'], 3.2],
          'line-opacity': 0.95,
        },
      });
      map.addLayer({
        id: 'vts-ais-cleaned-track-line',
        type: 'line',
        source: 'vts-ais-cleaned-track',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#10b981',
          'line-width': 3.0,
          'line-dasharray': [4, 2],
          'line-opacity': 0.95,
        },
      });
      map.addLayer({
        id: 'vts-ais-removed-jumps-circle',
        type: 'circle',
        source: 'vts-ais-removed-jumps',
        paint: {
          'circle-radius': 5.2,
          'circle-color': '#ef4444',
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 1.8,
          'circle-opacity': 0.95,
        },
      });
      // Phase 4: IMO 耐波稳性 C1/C2 风险事件点
      map.addLayer({
        id: 'vts-seakeeping-risk-circle',
        type: 'circle',
        source: 'vts-seakeeping-risk',
        paint: {
          'circle-radius': 6.4,
          'circle-color': ['coalesce', ['get', 'color'], '#d97706'],
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 2.0,
          'circle-opacity': 0.95,
        },
      });
      // Phase 5: 远海台风多策略避台路径与决策节点
      map.addLayer({
        id: 'vts-avoidance-typhoon-line',
        type: 'line',
        source: 'vts-avoidance-typhoon',
        filter: ['==', ['get', 'kind'], 'line'],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#ea580c',
          'line-width': 2.4,
          'line-dasharray': [4, 2],
          'line-opacity': 0.85,
        },
      });
      map.addLayer({
        id: 'vts-avoidance-typhoon-pt',
        type: 'circle',
        source: 'vts-avoidance-typhoon',
        filter: ['==', ['get', 'kind'], 'pt'],
        paint: {
          'circle-radius': 3.6,
          'circle-color': '#ea580c',
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 1.4,
        },
      });
      map.addLayer({
        id: 'vts-avoidance-routes-normal',
        type: 'line',
        source: 'vts-avoidance-routes',
        filter: ['==', ['get', 'strategy_key'], 'normal_follow'],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#64748b',
          'line-width': 2.6,
          'line-dasharray': [1.5, 2],
          'line-opacity': 0.88,
        },
      });
      map.addLayer({
        id: 'vts-avoidance-routes-dp',
        type: 'line',
        source: 'vts-avoidance-routes',
        filter: ['==', ['get', 'strategy_key'], 'standalone_dp'],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#f59e0b',
          'line-width': 3.2,
          'line-dasharray': [4, 2],
          'line-opacity': 0.92,
        },
      });
      map.addLayer({
        id: 'vts-avoidance-routes-hrl-casing',
        type: 'line',
        source: 'vts-avoidance-routes',
        filter: ['==', ['get', 'strategy_key'], 'cvar_hrl'],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#ffffff',
          'line-width': 6.6,
          'line-opacity': 0.92,
        },
      });
      map.addLayer({
        id: 'vts-avoidance-routes-hrl',
        type: 'line',
        source: 'vts-avoidance-routes',
        filter: ['==', ['get', 'strategy_key'], 'cvar_hrl'],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#059669',
          'line-width': 4.0,
          'line-opacity': 0.98,
        },
      });
      map.addLayer({
        id: 'vts-avoidance-points-circle',
        type: 'circle',
        source: 'vts-avoidance-points',
        paint: {
          'circle-radius': ['match', ['get', 'kind'], 'shelter', 6.8, 'origin', 6.2, 'dest', 6.2, 5.2],
          'circle-color': [
            'match',
            ['get', 'kind'],
            'shelter',
            '#2563eb',
            'origin',
            '#0f766e',
            'dest',
            '#dc2626',
            '#059669',
          ],
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 2.0,
        },
      });
      map.addLayer({
        id: 'vts-ais-arrows-sym',
        type: 'symbol',
        source: 'vts-ais-arrows',
        layout: {
          'icon-image': 'track-arrow-icon',
          'icon-size': 0.56,
          'icon-rotate': ['coalesce', ['get', 'bearing'], 0],
          'icon-rotation-alignment': 'map',
          'icon-allow-overlap': true,
        },
      });

      // HiFleet WebGL 独立船舶方向图标 + 服务端聚合气泡
      map.addLayer({
        id: 'vts-ais-vessels-sym',
        type: 'symbol',
        source: 'vts-ais-vessels',
        layout: {
          'icon-image': ['get', 'icon'],
          'icon-size': ['case', ['==', ['get', 'selected'], 1], 0.88, 0.62],
          'icon-rotate': ['coalesce', ['get', 'course'], 0],
          'icon-rotation-alignment': 'map',
          'icon-allow-overlap': true,
        },
      });
      map.addLayer({
        id: 'vts-ais-clusters-sym',
        type: 'symbol',
        source: 'vts-ais-clusters',
        layout: {
          'icon-image': ['get', 'icon'],
          'icon-size': 0.78,
          'icon-allow-overlap': true,
        },
      });

      // 轨迹起点与实时 UTC 回放船位游标
      map.addLayer({
        id: 'vts-ais-live-start',
        type: 'circle',
        source: 'vts-ais-live',
        filter: ['==', ['get', 'kind'], 'start'],
        paint: {
          'circle-radius': 4.8,
          'circle-color': ['get', 'color'],
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 2,
        },
      });
      map.addLayer({
        id: 'vts-ais-live-ship',
        type: 'symbol',
        source: 'vts-ais-live',
        filter: ['==', ['get', 'kind'], 'live_ship'],
        layout: {
          'icon-image': 'ais-ship-selected',
          'icon-size': 0.82,
          'icon-rotate': ['coalesce', ['get', 'course'], 0],
          'icon-rotation-alignment': 'map',
          'icon-allow-overlap': true,
        },
      });

      // S-100 候选航线、他船与本船图层
      map.addLayer({
        id: 'vts-routes-casing',
        type: 'line',
        source: 'vts-routes',
        filter: ['==', ['get', 'selected'], 1],
        paint: { 'line-color': '#ffffff', 'line-width': 7.5, 'line-opacity': 0.92 },
      });
      map.addLayer({
        id: 'vts-routes-line',
        type: 'line',
        source: 'vts-routes',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': ['get', 'color'],
          'line-width': ['case', ['==', ['get', 'selected'], 1], 4.3, 2.3],
          'line-opacity': ['case', ['==', ['get', 'selected'], 1], 0.97, 0.58],
          'line-dasharray': ['case', ['==', ['get', 'selected'], 1], ['literal', [1, 0]], ['literal', [3, 2]]],
        },
      });
      map.addLayer({
        id: 'vts-sim-link-line',
        type: 'line',
        source: 'vts-sim-link',
        paint: {
          'line-color': ['case', ['==', ['get', 'danger'], 1], '#ef4444', '#f59e0b'],
          'line-width': 2.2,
          'line-dasharray': [2, 2],
        },
      });
      map.addLayer({
        id: 'vts-target-trail',
        type: 'line',
        source: 'vts-target',
        filter: ['==', ['get', 'kind'], 'target_trail'],
        paint: { 'line-color': '#e11d48', 'line-width': 1.8, 'line-opacity': 0.55 },
      });
      map.addLayer({
        id: 'vts-target-vec',
        type: 'line',
        source: 'vts-target',
        filter: ['==', ['get', 'kind'], 'target_vec'],
        paint: { 'line-color': '#e11d48', 'line-width': 2.0, 'line-dasharray': [3, 2] },
      });
      map.addLayer({
        id: 'vts-target-symbol',
        type: 'symbol',
        source: 'vts-target',
        filter: ['==', ['get', 'kind'], 'target_ship'],
        layout: {
          'icon-image': ['get', 'icon'],
          'icon-size': 0.92,
          'icon-rotate': ['coalesce', ['get', 'cog'], 0],
          'icon-rotation-alignment': 'map',
          'icon-allow-overlap': true,
        },
      });
      map.addLayer({
        id: 'vts-own-vec',
        type: 'line',
        source: 'vts-own-ship',
        filter: ['==', ['get', 'kind'], 'own_vec'],
        paint: { 'line-color': '#0f9d58', 'line-width': 2.1, 'line-dasharray': [2, 2] },
      });
      map.addLayer({
        id: 'vts-own-wp',
        type: 'circle',
        source: 'vts-own-ship',
        filter: ['==', ['get', 'kind'], 'wp'],
        paint: { 'circle-radius': 4.6, 'circle-color': '#112e3b', 'circle-stroke-color': '#ffffff', 'circle-stroke-width': 2 },
      });
      map.addLayer({
        id: 'vts-own-dest-symbol',
        type: 'symbol',
        source: 'vts-own-ship',
        filter: ['==', ['get', 'kind'], 'own_dest'],
        layout: { 'icon-image': 'goal-pin-icon', 'icon-size': 0.9, 'icon-allow-overlap': true },
      });
      map.addLayer({
        id: 'vts-own-ship-symbol',
        type: 'symbol',
        source: 'vts-own-ship',
        filter: ['==', ['get', 'kind'], 'own_ship'],
        layout: {
          'icon-image': 'own-ship-icon',
          'icon-size': 0.95,
          'icon-rotate': ['coalesce', ['get', 'heading'], 0],
          'icon-rotation-alignment': 'map',
          'icon-allow-overlap': true,
        },
      });
      map.addLayer({
        id: 'vts-measure-solid',
        type: 'line',
        source: 'vts-measure',
        filter: ['==', ['get', 'kind'], 'measure_solid'],
        paint: { 'line-color': '#f59e0b', 'line-width': 2.6 },
      });
      map.addLayer({
        id: 'vts-measure-rubber',
        type: 'line',
        source: 'vts-measure',
        filter: ['==', ['get', 'kind'], 'measure_rubber'],
        paint: { 'line-color': '#f59e0b', 'line-width': 2.0, 'line-dasharray': [3, 3] },
      });
      map.addLayer({
        id: 'vts-measure-pts',
        type: 'circle',
        source: 'vts-measure',
        filter: ['==', ['get', 'kind'], 'measure_pt'],
        paint: { 'circle-radius': 5, 'circle-color': '#f59e0b', 'circle-stroke-color': '#ffffff', 'circle-stroke-width': 2 },
      });
      map.addLayer({
        id: 'vts-profile-cursor-ring',
        type: 'circle',
        source: 'vts-profile-cursor',
        paint: {
          'circle-radius': 11,
          'circle-color': 'rgba(245, 158, 11, 0.25)',
          'circle-stroke-color': '#f59e0b',
          'circle-stroke-width': 2.4,
        },
      });
      map.addLayer({
        id: 'vts-profile-cursor-dot',
        type: 'circle',
        source: 'vts-profile-cursor',
        paint: { 'circle-radius': 4.5, 'circle-color': '#f59e0b', 'circle-stroke-color': '#ffffff', 'circle-stroke-width': 1.8 },
      });
      map.addLayer({
        id: 'vts-probe-ring',
        type: 'circle',
        source: 'vts-probe-point',
        paint: {
          'circle-radius': 10,
          'circle-color': 'rgba(20, 184, 166, 0.18)',
          'circle-stroke-color': '#14b8a6',
          'circle-stroke-width': 2,
        },
      });
      map.addLayer({
        id: 'vts-probe-dot',
        type: 'circle',
        source: 'vts-probe-point',
        paint: { 'circle-radius': 3.5, 'circle-color': '#0f766e', 'circle-stroke-color': '#ffffff', 'circle-stroke-width': 1.5 },
      });

      mapReadyRef.current = true;
      notifyViewport();
      void vtsStore.initAisWorkspace();

      // 后台静默加载吴淞口 S-101 电子海图（插入到 vts-nogo-fill 之下，不干扰首屏 AIS 视野）
      void (async () => {
        try {
          const geo = await api<ChartLayersResponse>('/api/chart/layers');
          if (disposed || !mapRef.current) return;
          onChartMeta({ cells: geo.cells, count: geo.feature_count });

          const soundingLabels = (geo.features || [])
            .filter((f) => f.properties?.layer_group === 'sounding' && f.properties?.name)
            .map((f) => String(f.properties.name));
          registerSoundingSprites(map, soundingLabels);

          map.addSource('s101-chart', { type: 'geojson', data: geo as unknown as GeoJSON.FeatureCollection });
          map.addSource('s102-frame', {
            type: 'geojson',
            data: {
              type: 'FeatureCollection',
              features: (geo.s102_bounds || []).map((b, i) => ({
                type: 'Feature',
                properties: { idx: i },
                geometry: {
                  type: 'Polygon',
                  coordinates: [
                    [
                      [b.min_lon, b.min_lat],
                      [b.max_lon, b.min_lat],
                      [b.max_lon, b.max_lat],
                      [b.min_lon, b.max_lat],
                      [b.min_lon, b.min_lat],
                    ],
                  ],
                },
              })),
            },
          });

          const on = stateRef.current.layersOn;
          const beforeId = 'vts-nogo-fill';
          map.addLayer(
            {
              id: 's101-depth-fill',
              type: 'fill',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'depth'],
              layout: { visibility: on.depth ? 'visible' : 'none' },
              paint: {
                'fill-color': [
                  'case',
                  ['<=', ['coalesce', ['get', 'depth_min'], 0], 2],
                  '#9ed1e6',
                  ['<=', ['coalesce', ['get', 'depth_min'], 0], 5],
                  '#b9dfef',
                  ['<=', ['coalesce', ['get', 'depth_min'], 0], 10],
                  '#d5edf6',
                  '#ebf6fb',
                ],
                'fill-opacity': on.osm ? 0.55 : 0.85,
              },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-depth-line',
              type: 'line',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'depth_edge'],
              layout: { visibility: on.depth ? 'visible' : 'none' },
              paint: { 'line-color': '#85b9cf', 'line-width': 0.8 },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-soundings',
              type: 'symbol',
              source: 's101-chart',
              minzoom: 12.1,
              filter: ['==', ['get', 'layer_group'], 'sounding'],
              layout: {
                visibility: on.soundings ? 'visible' : 'none',
                'icon-image': ['concat', 'sndd-', ['get', 'name']],
                'icon-size': 0.72,
                'icon-allow-overlap': false,
                'icon-padding': 6,
              },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-land-fill',
              type: 'fill',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'land'],
              paint: { 'fill-color': '#e7dfc3', 'fill-opacity': on.osm ? 0.22 : 0.96 },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-land-edge',
              type: 'line',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'land_edge'],
              paint: { 'line-color': '#9b8d63', 'line-width': 1.1 },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-corridor-fill',
              type: 'fill',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'corridor'],
              layout: { visibility: on.corridor ? 'visible' : 'none' },
              paint: { 'fill-color': '#1e88a8', 'fill-opacity': 0.15 },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-corridor-line',
              type: 'line',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'corridor_edge'],
              layout: { visibility: on.corridor ? 'visible' : 'none' },
              paint: { 'line-color': '#0b667a', 'line-width': 1.4, 'line-dasharray': [4, 3], 'line-opacity': 0.76 },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-lane-arrows',
              type: 'symbol',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'lane_arrow'],
              layout: {
                visibility: on.arrows ? 'visible' : 'none',
                'icon-image': 'lane-arrow-icon',
                'icon-size': 0.78,
                'icon-rotate': ['coalesce', ['get', 'orientation'], 0],
                'icon-rotation-alignment': 'map',
                'icon-allow-overlap': false,
                'icon-padding': 10,
              },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-anchorage-fill',
              type: 'fill',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'anchorage'],
              layout: { visibility: on.anchorage ? 'visible' : 'none' },
              paint: { 'fill-color': '#8b5cf6', 'fill-opacity': 0.11 },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-anchorage-line',
              type: 'line',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'anchorage_edge'],
              layout: { visibility: on.anchorage ? 'visible' : 'none' },
              paint: { 'line-color': '#7c3aed', 'line-width': 1, 'line-dasharray': [3, 2] },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-restricted-anchor',
              type: 'line',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'restricted_anchor_edge'],
              layout: { visibility: on.restricted ? 'visible' : 'none' },
              paint: { 'line-color': '#b91c1c', 'line-width': 0.9, 'line-dasharray': [2, 2], 'line-opacity': 0.55 },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-caution-fill',
              type: 'fill',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'caution'],
              layout: { visibility: on.restricted ? 'visible' : 'none' },
              paint: { 'fill-color': '#f59e0b', 'fill-opacity': 0.12 },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-restricted-entry-fill',
              type: 'fill',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'restricted_entry'],
              layout: { visibility: on.restricted ? 'visible' : 'none' },
              paint: { 'fill-color': '#dc2626', 'fill-opacity': 0.24 },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-restricted-entry-line',
              type: 'line',
              source: 's101-chart',
              filter: ['==', ['get', 'layer_group'], 'restricted_entry'],
              layout: { visibility: on.restricted ? 'visible' : 'none' },
              paint: { 'line-color': '#b91c1c', 'line-width': 1.4 },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's102-frame-line',
              type: 'line',
              source: 's102-frame',
              layout: { visibility: on.s102frame ? 'visible' : 'none' },
              paint: { 'line-color': '#0f766e', 'line-width': 1.4, 'line-dasharray': [5, 3], 'line-opacity': 0.75 },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-hazards',
              type: 'circle',
              source: 's101-chart',
              filter: ['all', ['==', ['get', 'layer_group'], 'hazard'], ['==', ['geometry-type'], 'Point']],
              layout: { visibility: on.hazards ? 'visible' : 'none' },
              paint: { 'circle-radius': 4.2, 'circle-color': '#c2410c', 'circle-stroke-color': '#fff', 'circle-stroke-width': 1.1 },
            },
            beforeId,
          );
          map.addLayer(
            {
              id: 's101-aids',
              type: 'circle',
              source: 's101-chart',
              filter: ['all', ['==', ['get', 'layer_group'], 'aids'], ['==', ['geometry-type'], 'Point']],
              layout: { visibility: on.aids ? 'visible' : 'none' },
              paint: { 'circle-radius': 3.2, 'circle-color': '#0284c7', 'circle-stroke-color': '#fff', 'circle-stroke-width': 0.9 },
            },
            beforeId,
          );
          applyChartBasemapTheme(map, stateRef.current.basemap);
        } catch (error) {
          if (!disposed) setChartError(error instanceof Error ? error.message : '');
        }
      })();
    });

    map.on('moveend', notifyViewport);

    map.on('mousemove', (event: MapMouseEvent) => {
      const lat = Number(event.lngLat.lat.toFixed(5));
      const lon = Number(event.lngLat.lng.toFixed(5));
      if (rafMoveRef.current != null) return;
      rafMoveRef.current = window.requestAnimationFrame(() => {
        rafMoveRef.current = null;
        vtsStore.setCursorLatLon([lat, lon]);

        if (stateRef.current.clickMode !== 'inspect' || !mapReadyRef.current) {
          setHoverTip(null);
          if (stateRef.current.trackHoverTimeUtc) vtsStore.setTrackHoverTimeUtc(null);
          return;
        }
        const hitLayers = ['vts-ais-vessels-sym', 'vts-ais-clusters-sym', 'vts-typhoon-impact-pts'].filter((id) =>
          Boolean(map.getLayer(id)),
        );
        const hits = hitLayers.length ? map.queryRenderedFeatures(event.point, { layers: hitLayers }) : [];

        // A06: 地图轨迹悬停反向定位底部曲线游标
        let hoveredTrackUtc: string | null = null;
        if (map.getLayer('vts-ais-track-line')) {
          const trackHits = map.queryRenderedFeatures(event.point, { layers: ['vts-ais-track-line'] });
          if (trackHits.length > 0) {
            const curS = stateRef.current;
            const candidatePts =
              curS.selectedVesselTrack?.points.length
                ? curS.selectedVesselTrack.points
                : curS.pinnedVessels.find((p) => p.visible && p.track?.points.length)?.track?.points || [];
            if (candidatePts.length > 0) {
              let bestUtc: string | null = null;
              let bestD2 = Infinity;
              for (const pt of candidatePts) {
                const d2 = (pt.lat - lat) ** 2 + (pt.lon - lon) ** 2;
                if (d2 < bestD2) {
                  bestD2 = d2;
                  bestUtc = pt.updatetime;
                }
              }
              hoveredTrackUtc = bestUtc;
            }
          }
        }
        if (hoveredTrackUtc !== stateRef.current.trackHoverTimeUtc) {
          vtsStore.setTrackHoverTimeUtc(hoveredTrackUtc);
        }

        if (!hits.length) {
          if (stateRef.current.deltaLayerVisible && map.getLayer('vts-spatial-delta-fill')) {
            const dHits = map.queryRenderedFeatures(event.point, { layers: ['vts-spatial-delta-fill'] });
            if (dHits.length > 0) {
              const dp = dHits[0].properties || {};
              map.getCanvas().style.cursor = 'pointer';
              const rawPct = Number(dp.pct_change);
              setHoverTip({
                x: event.point.x,
                y: event.point.y,
                kind: 'delta',
                gridBbox: String(dp.bbox_text || ''),
                deltaValA: Number(dp.val_a || 0),
                deltaValB: Number(dp.val_b || 0),
                deltaDiff: Number(dp.delta || 0),
                deltaPct: Number.isFinite(rawPct) && rawPct > -99999 ? rawPct : null,
                deltaUnit: String(dp.unit || ''),
              });
              return;
            }
          }
          if (stateRef.current.spatialGridVisible && map.getLayer('vts-spatial-grid-fill')) {
            const gHits = map.queryRenderedFeatures(event.point, { layers: ['vts-spatial-grid-fill'] });
            if (gHits.length > 0) {
              const gp = gHits[0].properties || {};
              map.getCanvas().style.cursor = 'pointer';
              setHoverTip({
                x: event.point.x,
                y: event.point.y,
                kind: 'grid',
                gridBbox: String(gp.bbox_text || ''),
                gridVessels: Number(gp.vessel_count || 0),
                gridHours: Number(gp.activity_hours || 0),
                gridDistNm: Number(gp.distance_nm || 0),
                gridMeanSpeed: Number(gp.mean_speed_kn) >= 0 ? Number(gp.mean_speed_kn) : null,
              });
              return;
            }
          }
          map.getCanvas().style.cursor = hoveredTrackUtc ? 'pointer' : '';
          setHoverTip(null);
          return;
        }
        map.getCanvas().style.cursor = 'pointer';
        const top = hits[0];
        const props = top.properties || {};
        if (top.layer.id === 'vts-ais-clusters-sym') {
          setHoverTip({
            x: event.point.x,
            y: event.point.y,
            kind: 'cluster',
            count: Number(props.count || 0),
            dominantClass: String(props.dominant_class || 'Unknown'),
          });
        } else if (top.layer.id === 'vts-typhoon-impact-pts') {
          const rsMeta = RING_STATUS_META[String(props.ring_status || '')];
          setHoverTip({
            x: event.point.x,
            y: event.point.y,
            kind: 'vessel',
            mmsi: String(props.mmsi || ''),
            shipClass: 'Unknown',
            speed: null,
            course: null,
            status: `距台风 ${Number(props.distance_nm || 0).toFixed(1)} nm${rsMeta ? ` · ${rsMeta.label}` : ''}`,
            draught: null,
            reportTime: propStr(props.report_time),
            ageSec: null,
          });
        } else {
          setHoverTip({
            x: event.point.x,
            y: event.point.y,
            kind: 'vessel',
            mmsi: String(props.mmsi || ''),
            shipClass: String(props.ship_class || 'Unknown'),
            speed: propNum(props.speed),
            course: propNum(props.course),
            status: propStr(props.status) ?? null,
            draught: propNum(props.draught),
            reportTime: propStr(props.report_time),
            ageSec: propNum(props.age_sec),
          });
        }
      });
    });

    map.on('mouseout', () => {
      setHoverTip(null);
      if (stateRef.current.trackHoverTimeUtc) vtsStore.setTrackHoverTimeUtc(null);
    });

    map.on('dblclick', (event: MapMouseEvent) => {
      if (stateRef.current.clickMode === 'draw_nogo_poly') {
        event.preventDefault();
        vtsStore.finishPolygonDraw();
      } else if (stateRef.current.clickMode === 'draw_analysis_poly') {
        event.preventDefault();
        vtsStore.finishAnalysisPolyDraw();
      } else if (stateRef.current.clickMode === 'measure') {
        event.preventDefault();
        vtsStore.setClickMode('inspect');
      }
    });

    map.on('click', (event: MapMouseEvent) => {
      const lat = Number(event.lngLat.lat.toFixed(5));
      const lon = Number(event.lngLat.lng.toFixed(5));
      const cur = stateRef.current;

      if (cur.clickMode === 'weather_probe') {
        void vtsStore.probeWeatherPoint(lat, lon);
        return;
      }
      if (cur.clickMode === 'measure') {
        vtsStore.addMeasurePoint(lat, lon);
        return;
      }
      if (cur.clickMode === 'draw_analysis_rect') {
        if (!cur.draftRectCorner) {
          vtsStore.setDraftRectCorner([lat, lon]);
          vtsStore.patch({ toast: '已定首个角点，请移动鼠标并点击对角点完成矩形框选' });
        } else {
          vtsStore.setAnalysisRectBbox([cur.draftRectCorner[1], cur.draftRectCorner[0], lon, lat]);
        }
        return;
      }
      if (cur.clickMode === 'draw_analysis_circle') {
        vtsStore.setAnalysisCircle(lat, lon);
        return;
      }
      if (cur.clickMode === 'draw_analysis_poly') {
        if (cur.draftAnalysisPoly.length >= 3 && map.getLayer('vts-analysis-poly-draft-pts')) {
          const hits = map.queryRenderedFeatures(event.point, { layers: ['vts-analysis-poly-draft-pts'] });
          if (hits.some((h) => Number(h.properties?.first) === 1)) {
            vtsStore.finishAnalysisPolyDraw();
            return;
          }
        }
        vtsStore.addAnalysisPolyVertex(lat, lon);
        return;
      }
      if (cur.clickMode === 'own_pos') {
        vtsStore.setOwnShipPosition([lat, lon]);
        return;
      }
      if (cur.clickMode === 'own_dest') {
        vtsStore.setOwnShipDestination([lat, lon]);
        return;
      }
      if (cur.clickMode === 'avoid_origin' || cur.clickMode === 'avoid_dest') {
        if (lat < 11 || lat > 29 || lon < 112 || lon > 136) {
          vtsStore.patch({
            toast: '所点位置超出远海台风预报覆盖范围（11°N–29°N, 112°E–136°E），请在覆盖海域内点选',
          });
          return;
        }
        if (cur.clickMode === 'avoid_origin') {
          vtsStore.setAvoidanceOrigin([Number(lat.toFixed(4)), Number(lon.toFixed(4))]);
        } else {
          vtsStore.setAvoidanceDest([Number(lat.toFixed(4)), Number(lon.toFixed(4))]);
        }
        return;
      }
      if (cur.clickMode === 'add_target') {
        vtsStore.addTargetShip(lat, lon);
        return;
      }
      if (cur.clickMode === 'add_nogo_circle') {
        vtsStore.addCircleNoGoZone(lat, lon);
        return;
      }
      if (cur.clickMode === 'draw_nogo_poly') {
        if (cur.draftPolygon.length >= 3 && map.getLayer('vts-nogo-draft-pts')) {
          const draftHits = map.queryRenderedFeatures(event.point, { layers: ['vts-nogo-draft-pts'] });
          if (draftHits.some((h) => Number(h.properties?.first) === 1)) {
            vtsStore.finishPolygonDraw();
            return;
          }
        }
        const last = cur.draftPolygon[cur.draftPolygon.length - 1];
        if (last && Math.abs(last[0] - lat) < 1e-5 && Math.abs(last[1] - lon) < 1e-5) return;
        vtsStore.addPolygonVertex(lat, lon);
        return;
      }

      // 1. 优先命中 AIS 聚合气泡 -> 缩放进入聚合区域
      if (map.getLayer('vts-ais-clusters-sym')) {
        const clusterHits = map.queryRenderedFeatures(event.point, { layers: ['vts-ais-clusters-sym'] });
        if (clusterHits.length > 0) {
          const rawBbox = clusterHits[0].properties?.bbox_json;
          if (typeof rawBbox === 'string') {
            try {
              const parsed = JSON.parse(rawBbox) as [number, number, number, number];
              if (Array.isArray(parsed) && parsed.length === 4) {
                vtsStore.flyToBounds(parsed);
                return;
              }
            } catch {
              /* fallthrough */
            }
          }
          map.easeTo({ center: [lon, lat], zoom: Math.min(11, map.getZoom() + 2.2), duration: 380 });
          return;
        }
      }

      // 2. 优先命中台风筛查高亮船点 -> 点击直接还原关键时刻与距离连线 (B26)
      if (map.getLayer('vts-typhoon-impact-pts')) {
        const impHits = map.queryRenderedFeatures(event.point, { layers: ['vts-typhoon-impact-pts'] });
        if (impHits.length > 0) {
          const p = impHits[0].properties || {};
          const mmsi = propStr(p.mmsi);
          const coords = impHits[0].geometry.type === 'Point' ? impHits[0].geometry.coordinates : null;
          const reportTime = propStr(p.report_time);
          const stormLat = propNum(p.storm_lat);
          const stormLon = propNum(p.storm_lon);
          if (mmsi && coords && reportTime && stormLat != null && stormLon != null) {
            vtsStore.restoreTyphoonKeyMoment({
              mmsi,
              aisTime: reportTime,
              vesselLat: Number(coords[1]),
              vesselLon: Number(coords[0]),
              stormLat,
              stormLon,
              distanceNm: propNum(p.distance_nm) ?? 0,
              r34Ratio: propNum(p.r34_ratio),
              stormObsTime: propStr(p.storm_obs_time) ?? null,
              label: cur.typhoonScreenMode === 'moment' ? '当前帧位置' : '最近观测时刻',
            });
            return;
          }
          if (mmsi) {
            void vtsStore.selectVessel(mmsi, { flyIfPresent: false, openPanel: true, loadTrack: true });
            return;
          }
        }
      }

      // 3. 命中 AIS 独立船位或回放实时游标 -> 打开统一船舶详情卡片
      const vesselHitLayers = ['vts-ais-live-ship', 'vts-ais-vessels-sym'].filter((id) => Boolean(map.getLayer(id)));
      if (vesselHitLayers.length > 0) {
        const vHits = map.queryRenderedFeatures(event.point, { layers: vesselHitLayers });
        if (vHits.length > 0) {
          const mmsi = propStr(vHits[0].properties?.mmsi);
          if (mmsi) {
            vtsStore.setInspect(null);
            void vtsStore.selectVessel(mmsi, { openPanel: true });
            return;
          }
        }
      }

      // 4. 命中周边他船图标（吴淞口航线会遇他船）
      if (map.getLayer('vts-target-symbol')) {
        const targetHits = map.queryRenderedFeatures(event.point, { layers: ['vts-target-symbol'] });
        if (targetHits.length > 0) {
          const tid = propStr(targetHits[0].properties?.id);
          if (tid) {
            vtsStore.patch({ selectedTargetId: tid, activePanel: 'route', routeSubTab: 'targets' });
            return;
          }
        }
      }

      // 4.5 命中台风路径节点
      if (map.getLayer('vts-typhoon-pts') || map.getLayer('vts-typhoon-active')) {
        const tyLayers = ['vts-typhoon-active', 'vts-typhoon-pts'].filter((id) => Boolean(map.getLayer(id)));
        const typhoonHits = map.queryRenderedFeatures(event.point, { layers: tyLayers });
        if (typhoonHits.length > 0 && cur.selectedTyphoon) {
          const idx = Number(typhoonHits[0].properties?.index ?? 0);
          const pt = cur.typhoonTrack[idx];
          if (pt) {
            vtsStore.setInspect({ kind: 'typhoon', storm: cur.selectedTyphoon, point: pt });
            vtsStore.setMapContext({
              type: 'typhoon',
              label: `台风 ${cur.selectedTyphoon.name} · ${pt.obs_time.slice(5, 16)} UTC`,
              payload: { sid: cur.selectedTyphoon.sid, name: cur.selectedTyphoon.name, point: pt },
            });
            return;
          }
        }
      }

      // 5. 命中 S-100 候选航线
      if (map.getLayer('vts-routes-line')) {
        const routeHits = map.queryRenderedFeatures(event.point, { layers: ['vts-routes-line'] });
        if (routeHits.length > 0) {
          const pid = String(routeHits[0].properties?.plan_id || '');
          if (pid && cur.plans.some((p) => p.plan_id === pid)) {
            vtsStore.selectPlan(pid);
            return;
          }
        }
      }

      // 5.5 命中 Round 3A 固定空间统计网格 -> 展示该网格统计指标与 100% 同口径去重船舶清单 (C06)
      if (cur.spatialGridVisible && map.getLayer('vts-spatial-grid-fill')) {
        const gridHits = map.queryRenderedFeatures(event.point, { layers: ['vts-spatial-grid-fill'] });
        if (gridHits.length > 0) {
          const gp = gridHits[0].properties || {};
          const gx = Number(gp.gx);
          const gy = Number(gp.gy);
          if (Number.isInteger(gx) && Number.isInteger(gy)) {
            void vtsStore.selectSpatialGridCell(gx, gy, 1, { openPanel: true });
            return;
          }
        }
      }

      // 6. 在吴淞口 S-100 区域点击海图时，执行 S-101/S-102 水深与要素探针；开启气象图层时点击开阔海域直接执行气象点查 (B04)
      const nearWusong = lat >= 31.2 && lat <= 31.55 && lon >= 121.35 && lon <= 121.9;
      if (!nearWusong && cur.mode !== 's100') {
        if (cur.weatherField !== 'none') {
          void vtsStore.probeWeatherPoint(lat, lon);
        } else {
          vtsStore.setInspect(null);
        }
        return;
      }

      const s101Hits = map.queryRenderedFeatures(event.point, {
        layers: INTERACTIVE_S101_LAYERS.filter((id) => Boolean(map.getLayer(id))),
      });
      const hitProps = s101Hits[0]?.properties;
      const feature: S101FeatureInspect | null = hitProps
        ? {
            id: String(hitProps.id || ''),
            feature_code: String(hitProps.feature_code || ''),
            layer_group: String(hitProps.layer_group || ''),
            name: String(hitProps.name || ''),
            restriction: String(hitProps.restriction || ''),
            info: String(hitProps.info || ''),
            depth_min: hitProps.depth_min != null ? Number(hitProps.depth_min) : null,
            depth_max: hitProps.depth_max != null ? Number(hitProps.depth_max) : null,
          }
        : null;

      vtsStore.setInspecting(true);
      const d = parseFiniteNumber(cur.ownShip.draftM, 7.5);
      const t = parseFiniteNumber(cur.ownShip.tideM, 0.5);
      const m = parseFiniteNumber(cur.ownShip.safetyMarginM, 0.8);
      const qs = new URLSearchParams({
        lat: String(lat),
        lon: String(lon),
        draft_m: String(d),
        tide_m: String(t),
        safety_margin_m: String(m),
      });
      void api<Omit<PointInspectResult, 'kind' | 'lat' | 'lon' | 'feature'>>(`/api/chart/depth?${qs.toString()}`)
        .then((res) => {
          vtsStore.setInspect({ kind: 'chart', lat, lon, feature, ...res });
          vtsStore.setMapContext({
            type: feature ? 'feature' : 'point',
            label: feature ? `${feature.feature_code}${feature.name ? ` · ${feature.name.slice(0, 14)}` : ''}` : `测点 ${lat.toFixed(4)}, ${lon.toFixed(4)}`,
            payload: { lat, lon, feature, depth: res.depth },
          });
        })
        .catch(() =>
          vtsStore.setInspect(feature ? { kind: 'chart', lat, lon, feature, depth: {}, nearby_features: [] } : null),
        )
        .finally(() => vtsStore.setInspecting(false));
    });

    return () => {
      disposed = true;
      if (rafMoveRef.current != null) window.cancelAnimationFrame(rafMoveRef.current);
      mapReadyRef.current = false;
      map.remove();
      mapRef.current = null;
    };
  }, [onChartMeta]);

  return (
    <>
      <div ref={containerRef} className="vts-map-canvas" />
      <InspectCard state={state} anchor={probeAnchor} onAskNow={onAskNow} />

      {/* HiFleet 风格紧凑鼠标悬停船舶/聚合气泡提示 */}
      {hoverTip && (
        <div
          className="vts-hover-tooltip"
          style={{ left: `${Math.round(hoverTip.x + 14)}px`, top: `${Math.round(hoverTip.y - 12)}px` }}
        >
          {hoverTip.kind === 'cluster' ? (
            <>
              <div className="vts-hover-head">
                <strong>聚合区域 · {hoverTip.count} 艘</strong>
              </div>
              <div className="vts-hover-meta">
                主力船型：{shipClassLabel(hoverTip.dominantClass)} · 点击放大查看单船
              </div>
            </>
          ) : hoverTip.kind === 'delta' ? (
            <>
              <div className="vts-hover-head">
                <strong>
                  变化网格 · {(hoverTip.deltaDiff ?? 0) > 0 ? '+' : ''}
                  {fmtFixed(hoverTip.deltaDiff, 1, ` ${hoverTip.deltaUnit || ''}`)}
                </strong>
                {hoverTip.deltaPct != null && (
                  <span>
                    {hoverTip.deltaPct > 0 ? '+' : ''}
                    {hoverTip.deltaPct.toFixed(1)}%
                  </span>
                )}
              </div>
              <div className="vts-hover-meta vts-mono">
                <span>基期 {fmtFixed(hoverTip.deltaValA, 1, hoverTip.deltaUnit)}</span>
                <span>→ 对比期 {fmtFixed(hoverTip.deltaValB, 1, hoverTip.deltaUnit)}</span>
              </div>
              <div className="vts-hover-foot">
                <span className="vts-mono">{hoverTip.gridBbox}</span>
                <span>{(hoverTip.deltaDiff ?? 0) > 0 ? '活动增加' : '活动减少'}</span>
              </div>
            </>
          ) : hoverTip.kind === 'grid' ? (
            <>
              <div className="vts-hover-head">
                <strong>统计网格 · 去重 {hoverTip.gridVessels ?? 0} 艘</strong>
              </div>
              <div className="vts-hover-meta vts-mono">
                <span>船时 {fmtFixed(hoverTip.gridHours, 1, ' h')}</span>
                <span>航程 {fmtFixed(hoverTip.gridDistNm, 1, ' nm')}</span>
                <span>均速 {fmtFixed(hoverTip.gridMeanSpeed, 1, ' kn')}</span>
              </div>
              <div className="vts-hover-foot">
                <span className="vts-mono">{hoverTip.gridBbox}</span>
                <span>点击查船舶</span>
              </div>
            </>
          ) : (
            <>
              <div className="vts-hover-head">
                <i
                  className="vts-swatch-dot"
                  style={{ background: shipClassColor(hoverTip.shipClass) }}
                />
                <strong className="vts-mono">{hoverTip.mmsi}</strong>
                <span>{shipClassLabel(hoverTip.shipClass)}</span>
              </div>
              <div className="vts-hover-meta vts-mono">
                <span>航速 {fmtFixed(hoverTip.speed, 1, ' kn')}</span>
                <span>航向 {fmtFixed(hoverTip.course, 1, '°')}</span>
                {hoverTip.draught != null && <span>吃水 {fmtFixed(hoverTip.draught, 1, ' m')}</span>}
              </div>
              <div className="vts-hover-foot">
                {hoverTip.status && <span>{hoverTip.status}</span>}
                {hoverTip.reportTime && (
                  <span className="vts-mono">
                    {formatUtcShort(hoverTip.reportTime)}
                    {hoverTip.ageSec != null ? ` (${formatAgeLabel(hoverTip.ageSec)})` : ''}
                  </span>
                )}
              </div>
            </>
          )}
        </div>
      )}

      {distLinkBadgePos && (
        <div
          className="vts-dist-link-badge vts-mono"
          style={{ left: `${Math.round(distLinkBadgePos.x)}px`, top: `${Math.round(distLinkBadgePos.y - 14)}px` }}
        >
          <span>{distLinkBadgePos.text}</span>
          <button
            type="button"
            className="vts-dist-link-close"
            title="清除距离连线"
            onClick={() => vtsStore.setTyphoonDistanceLink(null)}
          >
            ×
          </button>
        </div>
      )}
      {measureBadgePos && (
        <div
          className="vts-measure-badge vts-mono"
          style={{ left: `${Math.round(measureBadgePos.x)}px`, top: `${Math.round(measureBadgePos.y - 16)}px` }}
        >
          {measureBadgePos.text}
        </div>
      )}
      {state.aisMetaLoading && <div className="vts-map-overlay-msg">正在加载历史 AIS 船舶数据覆盖范围…</div>}
      {chartError && state.mode === 's100' && <div className="vts-map-overlay-msg error">{chartError}</div>}
    </>
  );
}
