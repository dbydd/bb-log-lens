// Facet clustering, log-scale detection, anomaly detection and snapshot downsampling.
// Browser-safe: no `node:*` imports.
import type { FacetGroup, MetaSpec, MetricPoint, ParsedSnapshot, SeriesData } from "../types.ts";

// ---------------------------------------------------------------------------
// Key classification
// ---------------------------------------------------------------------------

const LOG_KEY_RE = /(?:^|[_./@-])(?:lr|learning_rate|learningrate)(?:$|[_./@-]|\d)/i;
const PERF_KEY_RE =
  /(?:^|[_./-])(?:ms_per_step|s_per_it|it_per_s|tok_per_s|samples_per_s|sec|secs|seconds|elapsed|time|latency|lat|throughput|tps|fps|wall)(?:$|[_./-])/i;
const GRAD_KEY_RE = /grad(?:ient)?[_.-]?norm|(?:^|[_./-])gnorm(?:$|[_./-])/i;
const CORR_RE = /corr|pearson|spearman/i;
const UNIT01_RE = /(?:^|[_./-])(?:acc|accuracy|f1|auc|iou|dice|precision|recall|ssim|map)(?:$|[_./-])/i;
const HIGHER_BETTER_RE =
  /corr|(?:^|[_./-])(?:acc|accuracy|f1|auc|iou|dice|precision|recall|ssim|psnr|r2|reward|map|tok_per_s|it_per_s|samples_per_s|throughput|fps|tps)(?:$|[_./-])/i;

export function isLogScaleKey(key: string): boolean {
  return LOG_KEY_RE.test(key);
}

export function isHigherBetter(key: string): boolean {
  return HIGHER_BETTER_RE.test(key);
}

export function isPerfKey(key: string): boolean {
  return PERF_KEY_RE.test(key);
}

const SPLIT_PREFIX: Record<string, string> = {
  train: "train",
  training: "train",
  tr: "train",
  val: "val",
  valid: "val",
  validation: "val",
  eval: "val",
  test: "test",
};

function firstToken(key: string): string {
  const bare = key.includes("/") ? (key.split("/").pop() as string) : key;
  const m = /^([A-Za-z0-9]+)/.exec(bare);
  return m && m[1] ? m[1].toLowerCase() : "";
}

function prettyTitle(id: string): string {
  switch (id) {
    case "lr":
      return "Learning rate";
    case "perf":
      return "Speed / time";
    case "grad":
      return "Gradient norm";
    case "train":
      return "Train";
    case "val":
      return "Validation";
    case "test":
      return "Test";
    case "other":
      return "Metrics";
    default:
      return id.length <= 3 ? id.toUpperCase() : id.charAt(0).toUpperCase() + id.slice(1);
  }
}

function groupRank(id: string): number {
  switch (id) {
    case "train":
      return 0;
    case "val":
      return 1;
    case "test":
      return 2;
    case "other":
      return 6;
    case "grad":
      return 7;
    case "lr":
      return 8;
    case "perf":
      return 9;
    default:
      return 3;
  }
}

function bareName(key: string): string {
  const i = key.lastIndexOf("/");
  return i >= 0 ? key.slice(i + 1) : key;
}

/** Magnitude (log10 of the median |v| of non-zero finite points); `NaN` when all zero. */
export function seriesMagnitude(s: SeriesData): number {
  const vals: number[] = [];
  for (const p of s.points) {
    const a = Math.abs(p.v);
    if (a > 0 && Number.isFinite(a)) vals.push(a);
  }
  if (!vals.length) return Number.NaN;
  vals.sort((a, b) => a - b);
  const med = vals[Math.floor(vals.length / 2)] as number;
  return Math.log10(med);
}

function fmtMag(lm: number): string {
  return `~1e${Math.round(lm)}`;
}

const SPLIT_GAP = Math.log10(20);

/**
 * Cluster series into facet cards.
 * 1. Explicit grouping (`series.group` set by the protocol, or `meta.groups`) always wins.
 * 2. `lr` / perf / grad classes get their own cards.
 * 3. Otherwise cluster by shared leading token (`train_*`, `natl_*`), unique tokens go to "other".
 * 4. Inside each inferred cluster, series whose magnitude differs by >20x are split apart.
 */
export function buildFacets(series: Record<string, SeriesData>, meta: MetaSpec = {}): FacetGroup[] {
  const keys = Object.keys(series);
  const explicit = new Map<string, string[]>();
  const inferred = new Map<string, string[]>();
  const push = (m: Map<string, string[]>, id: string, k: string): void => {
    const arr = m.get(id);
    if (arr) arr.push(k);
    else m.set(id, [k]);
  };

  // pass 1: explicit / special / split-prefix classes; collect the rest for token clustering
  const classOf = new Map<string, string>();
  const rest: string[] = [];
  for (const k of keys) {
    const s = series[k] as SeriesData;
    const metaGroup = meta.groups?.[k] ?? meta.groups?.[bareName(k)];
    if (metaGroup) {
      push(explicit, metaGroup, k);
      continue;
    }
    if (s.group) {
      push(explicit, s.group, k);
      continue;
    }
    const bare = bareName(k);
    if (isLogScaleKey(bare)) classOf.set(k, "lr");
    else if (GRAD_KEY_RE.test(bare)) classOf.set(k, "grad");
    else if (isPerfKey(bare)) classOf.set(k, "perf");
    else {
      const split = SPLIT_PREFIX[firstToken(k)];
      if (split) classOf.set(k, split);
      else rest.push(k);
    }
  }
  // Remaining keys: cluster by shared trailing token (same unit/kind across regions, e.g.
  // natl_ssh_cm / ag_ssh_cm -> "cm"), else by shared leading token, else "other".
  const lastCount = new Map<string, number>();
  const firstCount = new Map<string, number>();
  const lastOf = (k: string): string => {
    const toks = bareName(k).toLowerCase().split(/[_.\-@]+/).filter(Boolean);
    const t = toks[toks.length - 1] ?? "";
    return toks.length >= 2 && t.length >= 2 && !/^\d+$/.test(t) ? t : "";
  };
  for (const k of rest) {
    const l = lastOf(k);
    if (l) lastCount.set(l, (lastCount.get(l) ?? 0) + 1);
    const f = firstToken(k);
    if (f) firstCount.set(f, (firstCount.get(f) ?? 0) + 1);
  }
  for (const k of rest) {
    const l = lastOf(k);
    const f = firstToken(k);
    if (l && (lastCount.get(l) ?? 0) >= 2) classOf.set(k, l);
    else if (f && (firstCount.get(f) ?? 0) >= 2) classOf.set(k, f);
    else classOf.set(k, "other");
  }
  for (const k of keys) {
    const c = classOf.get(k);
    if (c !== undefined) push(inferred, c, k);
  }

  const facets: Array<FacetGroup & { _rank: number; _order: number }> = [];
  let order = 0;
  const addFacet = (id: string, title: string, ks: string[], rank: number): void => {
    const ss = ks.map((k) => series[k] as SeriesData);
    const logDefault =
      id === "lr" ||
      ss.every((s) => isLogScaleKey(bareName(s.key))) ||
      (ss.length > 0 &&
        ss.every((s) => s.min > 0) &&
        Math.max(...ss.map((s) => s.max)) / Math.min(...ss.map((s) => s.min)) >= 1e3 &&
        ss.every((s) => s.points.length >= 3));
    const f: FacetGroup & { _rank: number; _order: number } = {
      id,
      title,
      logScaleDefault: logDefault,
      seriesKeys: ks,
      _rank: rank,
      _order: order++,
    };
    const yb = yBoundsFor(ss);
    if (yb) f.yBounds = yb;
    facets.push(f);
  };

  for (const [id, ks] of explicit) addFacet(id, prettyTitle(id), ks, groupRank(id));

  for (const [id, ks] of inferred) {
    if (id === "lr" || id === "perf" || id === "grad" || ks.length < 2) {
      addFacet(id, prettyTitle(id), ks, groupRank(id));
      continue;
    }
    // >20x magnitude auto-split (single linkage on log10 magnitude)
    const items = ks.map((k) => ({ k, lm: seriesMagnitude(series[k] as SeriesData) }));
    const finite = items.filter((i) => Number.isFinite(i.lm)).sort((a, b) => a.lm - b.lm);
    const zeros = items.filter((i) => !Number.isFinite(i.lm));
    const clusters: Array<Array<{ k: string; lm: number }>> = [];
    for (const it of finite) {
      const cur = clusters[clusters.length - 1];
      const prev = cur?.[cur.length - 1];
      if (cur && prev && it.lm - prev.lm <= SPLIT_GAP) cur.push(it);
      else clusters.push([it]);
    }
    if (!clusters.length) clusters.push([]);
    (clusters[0] as Array<{ k: string; lm: number }>).push(...zeros.map((z) => ({ k: z.k, lm: Number.NaN })));
    if (clusters.length === 1) {
      const ordered = ks.filter((k) => (clusters[0] as Array<{ k: string }>).some((c) => c.k === k));
      addFacet(id, prettyTitle(id), ordered, groupRank(id));
    } else {
      // largest magnitude first
      clusters.sort((a, b) => median(b.map((c) => c.lm)) - median(a.map((c) => c.lm)));
      clusters.forEach((c, i) => {
        const ordered = ks.filter((k) => c.some((x) => x.k === k));
        const med = median(c.map((x) => x.lm));
        const title = `${prettyTitle(id)} (${Number.isFinite(med) ? fmtMag(med) : "0"})`;
        addFacet(`${id}@${i + 1}`, title, ordered, groupRank(id) + i * 0.01);
      });
    }
  }

  facets.sort((a, b) => a._rank - b._rank || a._order - b._order);
  return facets.map(({ _rank, _order, ...f }) => {
    void _rank;
    void _order;
    return f;
  });
}

function median(a: number[]): number {
  const f = a.filter((x) => Number.isFinite(x)).sort((x, y) => x - y);
  if (!f.length) return Number.NaN;
  return f[Math.floor(f.length / 2)] as number;
}

function yBoundsFor(ss: SeriesData[]): [number, number] | undefined {
  if (!ss.length) return undefined;
  if (ss.every((s) => CORR_RE.test(bareName(s.key)) && s.min >= -1.0001 && s.max <= 1.0001)) return [-1, 1];
  if (ss.every((s) => UNIT01_RE.test(bareName(s.key)) && s.min >= -0.0001 && s.max <= 1.0001)) return [0, 1];
  return undefined;
}

/** Fill derived fields: log hint, best value, units, targets. Mutates the given (copied) series. */
export function annotateSeries(series: Record<string, SeriesData>, meta: MetaSpec): void {
  for (const k of Object.keys(series)) {
    const s = series[k] as SeriesData;
    const bare = bareName(k);
    const unit = meta.units?.[k] ?? meta.units?.[bare];
    if (unit) s.unit = unit;
    const target = meta.targets?.[k] ?? meta.targets?.[bare];
    if (target) s.target = target;
    if (isLogScaleKey(bare) || (s.min > 0 && s.points.length >= 3 && s.max / s.min >= 1e3)) s.logScaleHint = true;
    if (s.points.length && !isLogScaleKey(bare) && !isPerfKey(bare)) {
      let best: number | undefined;
      if (target?.lt !== undefined && target.gt === undefined) best = s.min;
      else if (target?.gt !== undefined && target.lt === undefined) best = s.max;
      else best = isHigherBetter(bare) ? s.max : s.min;
      if (best !== undefined) s.bestVal = best;
    }
  }
}

// ---------------------------------------------------------------------------
// Anomalies
// ---------------------------------------------------------------------------

export interface AnomalyOptions {
  /** Robust-z threshold on first differences (default 8). */
  threshold?: number;
  /** Minimum points before anything is flagged (default 8). */
  minPoints?: number;
  /** Maximum indices returned (default 24, largest jumps first). */
  maxCount?: number;
}

function medianOf(a: number[]): number {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  const mid = s.length >> 1;
  return s.length % 2 ? (s[mid] as number) : ((s[mid - 1] as number) + (s[mid] as number)) / 2;
}

/**
 * Spike detector: a point is anomalous when its jump from the previous point is >`threshold`
 * robust sigmas of all first differences AND (for interior points) the series jumps back
 * (blip) — a persistent level shift such as an LR schedule step is not an anomaly.
 * The last point is flagged on jump size alone. Returns ascending indices into `input`.
 */
export function computeAnomalyIndices(input: ReadonlyArray<number | MetricPoint>, opts: AnomalyOptions = {}): number[] {
  const threshold = opts.threshold ?? 8;
  const minPoints = opts.minPoints ?? 8;
  const maxCount = opts.maxCount ?? 24;
  const v = input.map((p) => (typeof p === "number" ? p : p.v));
  const n = v.length;
  if (n < minPoints) return [];
  const d: number[] = [];
  for (let i = 1; i < n; i++) d.push((v[i] as number) - (v[i - 1] as number));
  const md = medianOf(d);
  const mad = medianOf(d.map((x) => Math.abs(x - md)));
  const range = Math.max(...v) - Math.min(...v);
  const scale = Math.max(1.4826 * mad, 1e-3 * range, 1e-12);
  const hits: Array<{ i: number; j: number }> = [];
  for (let i = 1; i < n; i++) {
    const jump = Math.abs((v[i] as number) - (v[i - 1] as number));
    if (jump < threshold * scale || jump < 0.02 * range) continue;
    if (i < n - 1) {
      const back = Math.abs((v[i + 1] as number) - (v[i - 1] as number));
      if (back > jump / 2) continue; // level shift, not a blip
    }
    hits.push({ i, j: jump / scale });
  }
  hits.sort((a, b) => b.j - a.j);
  return hits
    .slice(0, maxCount)
    .map((h) => h.i)
    .sort((a, b) => a - b);
}

// ---------------------------------------------------------------------------
// Downsampling
// ---------------------------------------------------------------------------

/** Largest-Triangle-Three-Buckets; returns indices (ascending) of kept points. */
export function lttbIndices(points: ReadonlyArray<MetricPoint>, threshold: number): number[] {
  const n = points.length;
  if (threshold >= n || threshold < 3) {
    if (threshold >= n) return points.map((_, i) => i);
    // degenerate: stride
    const out: number[] = [];
    const step = (n - 1) / Math.max(1, threshold - 1);
    for (let i = 0; i < threshold; i++) out.push(Math.round(i * step));
    return Array.from(new Set(out));
  }
  const keep: number[] = [0];
  const every = (n - 2) / (threshold - 2);
  let a = 0;
  for (let i = 0; i < threshold - 2; i++) {
    const avgStart = Math.floor((i + 1) * every) + 1;
    const avgEnd = Math.min(Math.floor((i + 2) * every) + 1, n);
    let avgX = 0;
    let avgY = 0;
    const len = Math.max(1, avgEnd - avgStart);
    for (let j = avgStart; j < avgEnd; j++) {
      avgX += (points[j] as MetricPoint).x;
      avgY += (points[j] as MetricPoint).v;
    }
    avgX /= len;
    avgY /= len;
    const rangeStart = Math.floor(i * every) + 1;
    const rangeEnd = Math.floor((i + 1) * every) + 1;
    const pa = points[a] as MetricPoint;
    let maxArea = -1;
    let next = rangeStart;
    for (let j = rangeStart; j < rangeEnd; j++) {
      const pj = points[j] as MetricPoint;
      const area = Math.abs((pa.x - avgX) * (pj.v - pa.v) - (pa.x - pj.x) * (avgY - pa.v));
      if (area > maxArea) {
        maxArea = area;
        next = j;
      }
    }
    keep.push(next);
    a = next;
  }
  keep.push(n - 1);
  return keep;
}

export function downsamplePoints(points: MetricPoint[], maxPoints: number): MetricPoint[] {
  if (points.length <= maxPoints) return points;
  const idx = new Set<number>(lttbIndices(points, Math.max(3, maxPoints - 8)));
  // always keep extrema, the last point and detected spikes
  let imin = 0;
  let imax = 0;
  points.forEach((p, i) => {
    if (p.v < (points[imin] as MetricPoint).v) imin = i;
    if (p.v > (points[imax] as MetricPoint).v) imax = i;
  });
  idx.add(imin);
  idx.add(imax);
  idx.add(points.length - 1);
  for (const i of computeAnomalyIndices(points, { maxCount: 6 })) idx.add(i);
  return [...idx].sort((a, b) => a - b).map((i) => points[i] as MetricPoint);
}

const TARGET_BYTES = 380 * 1024;

function approxBytes(snap: ParsedSnapshot): number {
  try {
    return JSON.stringify(snap).length;
  } catch {
    return Number.POSITIVE_INFINITY;
  }
}

/**
 * Return a compact copy of `snap` (the input is not mutated): LTTB-downsampled series (extrema, last
 * point and spikes always kept), bounded events/rawTail/tables. If the JSON is still >380 KiB the
 * per-series budget is halved until it fits (floor 24 points).
 */
export function downsampleSnapshot(snap: ParsedSnapshot, maxPointsPerSeries = 600): ParsedSnapshot {
  let budget = Math.max(8, Math.floor(maxPointsPerSeries));
  let tailN = 200;
  let out = shrink(snap, budget, tailN);
  while (approxBytes(out) > TARGET_BYTES && (budget > 24 || tailN > 20)) {
    budget = Math.max(24, Math.floor(budget / 2));
    tailN = Math.max(20, Math.floor(tailN / 2));
    out = shrink(snap, budget, tailN);
    if (budget === 24 && tailN === 20) break;
  }
  return out;
}

function shrink(snap: ParsedSnapshot, maxPoints: number, tailN: number): ParsedSnapshot {
  const series: Record<string, SeriesData> = {};
  for (const [k, s] of Object.entries(snap.series)) {
    series[k] = { ...s, points: downsamplePoints(s.points, maxPoints) };
  }
  return {
    ...snap,
    series,
    facets: snap.facets.map((f) => ({ ...f, seriesKeys: [...f.seriesKeys] })),
    gates: snap.gates.slice(-300),
    tables: snap.tables.slice(0, 24).map((t) => (t.rows.length > 200 ? { ...t, rows: t.rows.slice(0, 200) } : t)),
    artifacts: snap.artifacts.slice(-100),
    events: snap.events.slice(-Math.max(50, tailN * 2)),
    rawTail: snap.rawTail.slice(-tailN).map((l) => (l.length > 400 ? `${l.slice(0, 400)}…` : l)),
  };
}
