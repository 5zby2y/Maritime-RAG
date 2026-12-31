/** Round 3B (C20): 空间分析统计结果与空间矢量数据导出工具（CSV UTF-8 BOM / GeoJSON / JSON / Markdown）。 */

import type {
  AreaCompareResponse,
  AreaFlowDwellResponse,
  AreaFlowDwellVessel,
  AreaReportResponse,
  AreaTrendResponse,
  DeltaGridCell,
  PeriodCompareResponse,
  SpatialGridResponse,
  TyphoonCompareResponse,
} from '../types/vts';

function downloadBlob(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement('a'), {
    href: url,
    download: filename,
    rel: 'noopener',
  });
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

function csvCell(val: unknown): string {
  if (val == null) return '';
  const s = String(val);
  if (/[",\r\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

function buildCsv(headers: string[], rows: Array<Array<unknown>>): string {
  const lines = [headers.map(csvCell).join(',')];
  for (const r of rows) lines.push(r.map(csvCell).join(','));
  // 添加 UTF-8 BOM 确保 Windows Excel 打开中文不乱码
  return '\uFEFF' + lines.join('\r\n');
}

function bboxToRing(bbox: [number, number, number, number]): [number, number][] {
  const [loLon, loLat, hiLon, hiLat] = bbox;
  return [
    [loLon, loLat],
    [hiLon, loLat],
    [hiLon, hiLat],
    [loLon, hiLat],
    [loLon, loLat],
  ];
}

export function exportSpatialGridCsv(data: SpatialGridResponse) {
  const headers = [
    'cell_id',
    'gx',
    'gy',
    'min_lon',
    'min_lat',
    'max_lon',
    'max_lat',
    'center_lon',
    'center_lat',
    'vessel_count',
    'point_count',
    'activity_hours',
    'distance_nm',
    'mean_speed_kn',
    'speed_sample_count',
    'dominant_ship_class',
  ];
  const rows = data.cells.map((c) => [
    c.cell_id,
    c.gx,
    c.gy,
    c.bbox[0],
    c.bbox[1],
    c.bbox[2],
    c.bbox[3],
    c.center_lon,
    c.center_lat,
    c.vessel_count,
    c.point_count,
    c.activity_hours,
    c.distance_nm,
    c.mean_speed_kn ?? '',
    c.speed_sample_count,
    c.dominant_ship_class ?? '',
  ]);
  const tag = `${data.metric}_${data.cell_deg}deg_${data.time_window.start_time.slice(0, 10)}`;
  downloadBlob(`spatial_grid_${tag}.csv`, buildCsv(headers, rows), 'text/csv;charset=utf-8');
}

export function exportSpatialGridGeoJson(data: SpatialGridResponse) {
  const fc: GeoJSON.FeatureCollection = {
    type: 'FeatureCollection',
    features: data.cells.map((c) => ({
      type: 'Feature',
      properties: {
        cell_id: c.cell_id,
        gx: c.gx,
        gy: c.gy,
        vessel_count: c.vessel_count,
        point_count: c.point_count,
        activity_hours: c.activity_hours,
        distance_nm: c.distance_nm,
        mean_speed_kn: c.mean_speed_kn,
        speed_sample_count: c.speed_sample_count,
        dominant_ship_class: c.dominant_ship_class,
        ship_type_counts: c.ship_type_counts,
        time_start_utc: data.time_window.start_time,
        time_end_utc: data.time_window.end_time,
      },
      geometry: { type: 'Polygon', coordinates: [bboxToRing(c.bbox)] },
    })),
  };
  const tag = `${data.metric}_${data.cell_deg}deg_${data.time_window.start_time.slice(0, 10)}`;
  downloadBlob(`spatial_grid_${tag}.geojson`, JSON.stringify(fc, null, 2), 'application/geo+json;charset=utf-8');
}

export function exportDeltaGridGeoJson(
  cells: DeltaGridCell[],
  meta: { title: string; metric: string; labelA: string; labelB: string },
) {
  const fc: GeoJSON.FeatureCollection = {
    type: 'FeatureCollection',
    features: cells.map((c) => ({
      type: 'Feature',
      properties: {
        cell_id: c.cell_id,
        metric: meta.metric,
        label_a: meta.labelA,
        label_b: meta.labelB,
        val_a: c.val_a,
        val_b: c.val_b,
        delta: c.delta,
        pct_change: c.pct_change,
        vessels_a: c.vessels_a,
        vessels_b: c.vessels_b,
        hours_a: c.hours_a,
        hours_b: c.hours_b,
        dist_a: c.dist_a,
        dist_b: c.dist_b,
      },
      geometry: { type: 'Polygon', coordinates: [bboxToRing(c.bbox)] },
    })),
  };
  downloadBlob(`${meta.title}.geojson`, JSON.stringify(fc, null, 2), 'application/geo+json;charset=utf-8');
}

export function exportDeltaGridCsv(cells: DeltaGridCell[], filenameStem: string) {
  const headers = [
    'cell_id',
    'center_lon',
    'center_lat',
    'val_a',
    'val_b',
    'delta',
    'pct_change',
    'vessels_a',
    'vessels_b',
    'hours_a',
    'hours_b',
    'dist_a',
    'dist_b',
  ];
  const rows = cells.map((c) => [
    c.cell_id,
    c.center_lon,
    c.center_lat,
    c.val_a,
    c.val_b,
    c.delta,
    c.pct_change ?? '',
    c.vessels_a,
    c.vessels_b,
    c.hours_a,
    c.hours_b,
    c.dist_a,
    c.dist_b,
  ]);
  downloadBlob(`${filenameStem}.csv`, buildCsv(headers, rows), 'text/csv;charset=utf-8');
}

export type FlowDwellExportScope = 'all' | 'dwelling';

export function buildFlowDwellCsvContent(
  data: AreaFlowDwellResponse,
  scope: FlowDwellExportScope = 'all',
  vesselsOverride?: AreaFlowDwellVessel[],
): { csv: string; count: number; filename: string } {
  const headers = [
    'mmsi',
    'ship_class',
    'latest_status',
    'entries',
    'exits',
    'transits',
    'started_inside',
    'ended_inside',
    'inside_hours',
    'dwell_hours',
    'is_dwelling',
    'inside_dist_nm',
    'mean_speed_kn',
    'first_inside_utc',
    'last_inside_utc',
  ];
  const rawList: AreaFlowDwellVessel[] =
    scope === 'dwelling'
      ? (
          vesselsOverride ??
          (data.dwelling_vessels.length >= data.dwell_summary.dwelling_vessel_count
            ? data.dwelling_vessels
            : data.vessels)
        ).filter((v) => v.is_dwelling)
      : (vesselsOverride ?? data.vessels);

  const seen = new Set<string>();
  const deduped: AreaFlowDwellVessel[] = [];
  for (const v of rawList) {
    const key = String(v.mmsi);
    if (seen.has(key)) continue;
    seen.add(key);
    deduped.push(v);
  }

  const rows = deduped.map((v) => [
    v.mmsi,
    v.ship_class,
    v.latest_status,
    v.entries,
    v.exits,
    v.transits,
    v.started_inside ? 1 : 0,
    v.ended_inside ? 1 : 0,
    v.inside_hours,
    v.dwell_hours,
    v.is_dwelling ? 1 : 0,
    v.inside_dist_nm,
    v.mean_speed_kn ?? '',
    v.first_inside ?? '',
    v.last_inside ?? '',
  ]);
  const day = data.time_window.start_time.slice(0, 10);
  return {
    csv: buildCsv(headers, rows),
    count: deduped.length,
    filename: `area_flow_dwell_${scope}_${day}.csv`,
  };
}

export function exportFlowDwellCsv(
  data: AreaFlowDwellResponse,
  scope: FlowDwellExportScope = 'all',
  vesselsOverride?: AreaFlowDwellVessel[],
): number {
  const { csv, count, filename } = buildFlowDwellCsvContent(data, scope, vesselsOverride);
  downloadBlob(filename, csv, 'text/csv;charset=utf-8');
  return count;
}

export function exportTrendCsv(data: AreaTrendResponse) {
  const headers = [
    'bucket_time_utc',
    'data_status',
    'vessel_count',
    'point_count',
    'activity_hours',
    'distance_nm',
    'mean_speed_kn',
  ];
  const rows = data.buckets.map((b) => [
    b.bucket_time,
    b.data_status,
    b.vessel_count ?? '',
    b.point_count,
    b.activity_hours ?? '',
    b.distance_nm ?? '',
    b.mean_speed_kn ?? '',
  ]);
  downloadBlob(
    `area_trend_${data.bucket}_${data.time_window.start_time.slice(0, 10)}.csv`,
    buildCsv(headers, rows),
    'text/csv;charset=utf-8',
  );
}

export function exportAreaReportMarkdown(report: AreaReportResponse) {
  const safeName = report.area_name.replace(/[\\/:*?"<>|\s]+/g, '_');
  downloadBlob(
    `area_report_${safeName}_${report.time_window.start_time.slice(0, 10)}.md`,
    report.markdown_report,
    'text/markdown;charset=utf-8',
  );
}

export function exportJsonReport(
  filename: string,
  payload: AreaReportResponse | PeriodCompareResponse | AreaCompareResponse | TyphoonCompareResponse,
) {
  downloadBlob(filename, JSON.stringify(payload, null, 2), 'application/json;charset=utf-8');
}
