// Heuristic chart planning copied from omp's auto-graph: a metrics table is
// read as measurements, the local planner picks the chart kind, and the chart
// is rendered as standalone SVG. Nothing here calls a model.
import { buildChart, planChart, type ChartPlan } from "@/src/auto-graph/chart-plan.ts";
import { renderChartSvg } from "@/src/auto-graph/chart-svg.ts";
import { analyzeTable } from "@/src/auto-graph/table-data.ts";
import { fmtValue } from "@/src/core/parser/index.ts";
import type { FacetGroup, MetricPoint, ParsedSnapshot, SeriesData } from "@/src/core/types.ts";

export interface ChartBlock {
  id: string;
  title: string;
  kind: string;
  svg: string;
}

const MAX_ROWS = 120;
const MAX_SERIES = 6;
const TIME_SERIES_KINDS: Record<string, true> = {
  line: true,
  multiples: true,
  scatter: true,
};

function samplePoints(points: readonly MetricPoint[], max: number): MetricPoint[] {
  if (points.length <= max) return points.slice();
  const out: MetricPoint[] = [];
  const stride = (points.length - 1) / (max - 1);
  for (let index = 0; index < max; index++) {
    out.push(points[Math.round(index * stride)] as MetricPoint);
  }
  return out;
}

/** Rows keyed by x with one cell per selected series, sampled to a bounded size. */
function metricTable(
  series: readonly SeriesData[],
  xLabel: string,
): { header: string[]; rows: string[][] } | undefined {
  if (series.length === 0) return undefined;
  const sampled = series.map((entry) => ({
    label: entry.label || entry.key,
    points: samplePoints(entry.points, MAX_ROWS * 2),
  }));
  const valuesByX = new Map<number, Map<number, number>>();
  for (let column = 0; column < sampled.length; column++) {
    for (const point of sampled[column]!.points) {
      if (!Number.isFinite(point.x) || !Number.isFinite(point.v)) continue;
      const row = valuesByX.get(point.x) ?? new Map<number, number>();
      row.set(column, point.v);
      valuesByX.set(point.x, row);
    }
  }
  let xs = [...valuesByX.keys()].sort((a, b) => a - b);
  if (xs.length < 2) return undefined;
  if (xs.length > MAX_ROWS) {
    const stride = (xs.length - 1) / (MAX_ROWS - 1);
    xs = Array.from({ length: MAX_ROWS }, (_, index) => xs[Math.round(index * stride)] as number);
  }
  const header = [xLabel, ...sampled.map((entry) => entry.label)];
  const rows = xs.map((x) => {
    const row = valuesByX.get(x);
    return [
      fmtValue(x),
      ...sampled.map((_, column) => {
        const value = row?.get(column);
        return value === undefined ? "" : String(value);
      }),
    ];
  });
  return { header, rows };
}

function lineFallback(columnCount: number): ChartPlan {
  return {
    kind: "line",
    label: 0,
    series: Array.from({ length: Math.max(1, columnCount - 1) }, (_, index) => index + 1),
    transpose: false,
  };
}

function renderTable(
  header: string[],
  rows: string[][],
): { svg: string; kind: string } | undefined {
  if (rows.length < 2) return undefined;
  const table = analyzeTable(header, rows);
  const guessed = planChart(table);
  const plan =
    guessed !== undefined && TIME_SERIES_KINDS[guessed.kind] === true
      ? guessed
      : lineFallback(header.length);
  const spec = buildChart(table, plan);
  if (spec === undefined) return undefined;
  try {
    return { svg: renderChartSvg(spec), kind: spec.kind };
  } catch {
    return undefined;
  }
}

export function buildFacetCharts(snapshot: ParsedSnapshot): ChartBlock[] {
  const blocks: ChartBlock[] = [];
  const xLabel = snapshot.meta.xLabel ?? snapshot.meta.xKey ?? "step";
  for (const facet of snapshot.facets) {
    const keys = facet.seriesKeys.filter((key) => {
      const entry = snapshot.series[key];
      return entry !== undefined && entry.points.length >= 2;
    });
    if (keys.length === 0) continue;
    for (let start = 0; start < keys.length; start += MAX_SERIES) {
      const chunk = keys.slice(start, start + MAX_SERIES);
      const table = metricTable(
        chunk.map((key) => snapshot.series[key] as SeriesData),
        xLabel,
      );
      if (table === undefined) continue;
      const rendered = renderTable(table.header, table.rows);
      if (rendered === undefined) continue;
      blocks.push({
        id: `${facet.id}-${start}`,
        title: facet.title,
        kind: rendered.kind,
        svg: rendered.svg,
      });
    }
  }
  return blocks;
}

export function commonMetricKeys(snapshots: readonly ParsedSnapshot[]): string[] {
  if (snapshots.length < 2) return [];
  const [first, ...rest] = snapshots;
  if (first === undefined) return [];
  return Object.keys(first.series).filter((key) =>
    rest.every((snapshot) => snapshot.series[key] !== undefined),
  );
}

/** One metric from several runs as a line chart, each run a category column. */
export function buildOverlayChart(
  snapshots: ReadonlyArray<{ label: string; snapshot: ParsedSnapshot }>,
  metricKey: string,
): ChartBlock | undefined {
  if (snapshots.length < 2) return undefined;
  const series = snapshots.map((entry) => {
    const metric = entry.snapshot.series[metricKey];
    return {
      ...(metric ?? {
        key: metricKey,
        label: entry.label,
        group: "",
        points: [],
        min: 0,
        max: 0,
      }),
      label: entry.label,
    } as SeriesData;
  });
  const xLabel = snapshots[0]?.snapshot.meta.xLabel ?? "step";
  const table = metricTable(series, xLabel);
  if (table === undefined) return undefined;
  const rendered = renderTable(table.header, table.rows);
  if (rendered === undefined) return undefined;
  return {
    id: `compare-${metricKey}`,
    title: metricKey,
    kind: rendered.kind,
    svg: rendered.svg,
  };
}

