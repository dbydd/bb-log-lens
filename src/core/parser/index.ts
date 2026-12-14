// Unified, browser-safe parser entry point.
// MUST NOT import any `node:*` module (bundled into the iframe UI for `.agvlog` / `.exp.jsonl` viewing).
import type { ColabStatus, ParsedSnapshot, SeriesData, SourceKind } from "../types.ts";
import { annotateSeries, buildFacets, computeAnomalyIndices, downsampleSnapshot } from "./facet.ts";
import {
  createState,
  detectSourceKind,
  ingestColabStatus,
  ingestJsonDocument,
  ingestLine,
  isJsonDocKind,
  parseColabStatus,
  pushEvent,
  safeJsonParse,
} from "./heuristic.ts";
import type { ParserState } from "./heuristic.ts";
import { parseProtocolLine } from "./protocol.ts";

export { buildFacets, computeAnomalyIndices, downsampleSnapshot, parseProtocolLine, detectSourceKind, parseColabStatus };
export type { ParserState };
export type { ProtocolEvent } from "./protocol.ts";

export interface ParseDocumentOptions {
  sourcePath?: string;
  sourceName?: string;
  colab?: ColabStatus;
  /** Byte offset in the file at which `text` starts (tail windows). Default 0. */
  initialCursor?: number;
  fileSize?: number;
  truncated?: boolean;
}

const encoder = new TextEncoder();

export function utf8Length(text: string): number {
  return encoder.encode(text).length;
}

export function createParserState(opts: { sourcePath: string; sourceName?: string; kind?: SourceKind }): ParserState {
  return createState(opts);
}

/** Build a ParsedSnapshot from the current state. The result shares nothing mutable with `state`. */
export function snapshotOf(state: ParserState): ParsedSnapshot {
  const series: Record<string, SeriesData> = Object.create(null) as Record<string, SeriesData>;
  for (const [k, s] of Object.entries(state.series)) {
    series[k] = { ...s, points: s.points.slice() };
  }
  const meta = {
    ...state.meta,
    ...(state.meta.targets ? { targets: { ...state.meta.targets } } : {}),
  };
  annotateSeries(series, meta);
  const facets = buildFacets(series, meta);
  for (const f of facets) for (const k of f.seriesKeys) (series[k] as SeriesData).group = f.id;
  const snap: ParsedSnapshot = {
    sourcePath: state.sourcePath,
    sourceName: state.sourceName,
    kind: state.kind,
    cursor: state.cursor,
    fileSize: Math.max(state.fileSize, state.cursor),
    truncated: state.truncated,
    meta,
    facets,
    series,
    gates: state.gates.map((g) => ({ ...g })),
    tables: state.tables.map((t) => ({ ...t, rows: t.rows.slice() })),
    artifacts: state.artifacts.map((a) => ({ ...a })),
    events: state.events.map((e) => ({ ...e })),
    rawTail: state.rawTail.slice(),
    parseStats: {
      totalLines: state.totalLines,
      metricPoints: state.metricPoints,
      protocolLines: state.protocolLines,
      heuristicLines: state.heuristicLines,
    },
  };
  if (state.colab) snap.colab = { ...state.colab };
  return snap;
}

export function feedLines(state: ParserState, lines: string[], colab?: ColabStatus): ParsedSnapshot {
  for (const l of lines) ingestLine(state, l);
  if (colab) state.colab = colab;
  promoteKind(state);
  return snapshotOf(state);
}

function promoteKind(state: ParserState): void {
  if (state.kind === "train_log" && state.protocolLines > 0 && state.protocolLines * 2 >= state.heuristicLines) {
    state.kind = "protocol_jsonl";
  }
}

export function parseDocument(text: string, opts: ParseDocumentOptions = {}): ParsedSnapshot {
  const sourcePath = opts.sourcePath ?? opts.sourceName ?? "";
  const state = createState({ sourcePath, sourceName: opts.sourceName });
  const bytes = utf8Length(text);
  state.cursor = (opts.initialCursor ?? 0) + bytes;
  state.fileSize = opts.fileSize ?? state.cursor;
  state.truncated = opts.truncated ?? false;

  let handledAsJson = false;
  if (isJsonDocKind(state.kind)) {
    const doc = safeJsonParse(text);
    if (doc !== undefined) {
      try {
        ingestJsonDocument(state, doc);
      } catch (e) {
        pushEvent(state, "error", `failed to interpret JSON: ${e instanceof Error ? e.message : String(e)}`);
      }
      handledAsJson = true;
    } else if (/^\s*\{[^\n]*\}\s*(\r?\n\s*\{[^\n]*\}\s*)+$/.test(text)) {
      // JSON-lines saved under a .json name
    } else {
      pushEvent(state, "error", `invalid or partial JSON (${bytes} bytes): ${text.slice(0, 80).replace(/\s+/g, " ")}`);
      handledAsJson = true;
    }
    state.totalLines = Math.max(state.totalLines, 1);
  }
  if (!handledAsJson) {
    const lines = text.split(/\r?\n/);
    if (lines.length && lines[lines.length - 1] === "") lines.pop();
    for (const l of lines) ingestLine(state, l);
    promoteKind(state);
  }
  if (opts.colab) state.colab = opts.colab;
  return snapshotOf(state);
}

/** Same as the colab path of `parseDocument`, exposed for the tailer. */
export function applyColabDocument(state: ParserState, doc: unknown): ColabStatus | undefined {
  return ingestColabStatus(state, doc, false);
}

export { ingestJsonDocument, isJsonDocKind, safeJsonParse };

// ---------------------------------------------------------------------------
// Summary text
// ---------------------------------------------------------------------------

const SPARK = "▁▂▃▄▅▆▇█";

export function sparkline(values: ReadonlyArray<number>, width = 24, log = false): string {
  const v = values.filter((x) => Number.isFinite(x));
  if (!v.length) return "";
  const useLog = log && v.every((x) => x > 0);
  const t = useLog ? v.map((x) => Math.log10(x)) : v;
  let buckets: number[];
  if (t.length <= width) buckets = t.slice();
  else {
    buckets = [];
    for (let i = 0; i < width; i++) {
      const a = Math.floor((i * t.length) / width);
      const b = Math.max(a + 1, Math.floor(((i + 1) * t.length) / width));
      let sum = 0;
      for (let j = a; j < b; j++) sum += t[j] as number;
      buckets.push(sum / (b - a));
    }
  }
  const lo = Math.min(...buckets);
  const hi = Math.max(...buckets);
  if (hi - lo < 1e-300) return SPARK[3]!.repeat(buckets.length);
  return buckets.map((x) => SPARK[Math.min(7, Math.floor(((x - lo) / (hi - lo)) * 8))]).join("");
}

export function fmtValue(v: number): string {
  if (!Number.isFinite(v)) return String(v);
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(2);
  if (Number.isInteger(v)) return String(v);
  return String(Number(v.toPrecision(4)));
}

function targetMark(s: SeriesData): string {
  const t = s.target;
  const v = s.last;
  if (!t || v === undefined) return "";
  let ok = true;
  if (t.lt !== undefined) ok = ok && v < t.lt;
  if (t.gt !== undefined) ok = ok && v > t.gt;
  if (t.range) ok = ok && v >= t.range[0] && v <= t.range[1];
  const desc = t.label ?? (t.lt !== undefined ? `<${fmtValue(t.lt)}` : t.gt !== undefined ? `>${fmtValue(t.gt)}` : "");
  return ` ${ok ? "✓" : "✗"}${desc ? ` ${desc}` : ""}`;
}

const MAX_SUMMARY_CHARS = 6000;

/** Bounded plain-text summary for CLI / LLM consumption. */
export function buildSummaryText(snapshot: ParsedSnapshot): string {
  const L: string[] = [];
  const m = snapshot.meta;
  const head = [`Log Lens · ${snapshot.sourceName} [${snapshot.kind}]`];
  if (m.run) head.push(`run=${m.run}`);
  if (m.stage) head.push(`stage=${m.stage}`);
  L.push(head.join(" "));

  const c = snapshot.colab;
  if (c) {
    const parts = [`Colab: ${c.state ?? "?"}`];
    if (c.session) parts.push(`session=${c.session}`);
    if (c.returncode !== undefined && c.returncode !== null) parts.push(`rc=${c.returncode}`);
    if (c.gpu_util != null) parts.push(`GPU ${c.gpu_util}%`);
    if (c.mem_used_mb != null) parts.push(`VRAM ${Math.round(c.mem_used_mb)} MB`);
    if (c.power_w != null) parts.push(`${Math.round(c.power_w)} W`);
    if (c.epoch_hint) parts.push(`hint: ${c.epoch_hint.slice(0, 80)}`);
    if (c.synced_count !== undefined) parts.push(`synced=${c.synced_count}`);
    if (c.last_sync_ok != null) parts.push(`sync_ok=${c.last_sync_ok}`);
    if (c.rclone_purged !== undefined) parts.push(`purged=${c.rclone_purged}`);
    if (c.updated_at_utc) parts.push(`@${c.updated_at_utc}`);
    L.push(parts.join(" · "));
    if (c.error) L.push(`  error: ${c.error.slice(0, 200)}`);
  }

  const keys = Object.keys(snapshot.series);
  let lastX = 0;
  for (const k of keys) {
    const p = (snapshot.series[k] as SeriesData).points;
    const lp = p[p.length - 1];
    if (lp && lp.x > lastX) lastX = lp.x;
  }
  if (m.totalSteps && lastX > m.totalSteps) lastX = m.totalSteps;
  const prog: string[] = [];
  if (lastX > 0) {
    prog.push(`${m.xKey ?? "step"} ${fmtValue(lastX)}${m.totalSteps ? `/${fmtValue(m.totalSteps)} (${Math.min(100, Math.round((lastX / m.totalSteps) * 100))}%)` : ""}`);
  }
  if (m.bestStep !== undefined) prog.push(`best@${fmtValue(m.bestStep)}`);
  prog.push(`${keys.length} series, ${snapshot.parseStats.metricPoints} points, ${snapshot.parseStats.totalLines} lines`);
  if (snapshot.truncated) prog.push("truncated");
  L.push(`Progress: ${prog.join(" · ")}`);

  if (keys.length) {
    L.push("Metrics (latest · trend · min..max):");
    let shown = 0;
    const order: string[] = [];
    for (const f of snapshot.facets) for (const k of f.seriesKeys) order.push(k);
    for (const k of keys) if (!order.includes(k)) order.push(k);
    for (const k of order) {
      if (shown >= 14) break;
      const s = snapshot.series[k];
      if (!s || s.last === undefined) continue;
      const anomalies = computeAnomalyIndices(s.points).length;
      L.push(
        `  ${s.key} ${fmtValue(s.last)} ${sparkline(s.points.map((p) => p.v), 20, s.logScaleHint === true)} ${fmtValue(s.min)}..${fmtValue(s.max)}${targetMark(s)}${anomalies ? ` ⚠${anomalies} spike${anomalies > 1 ? "s" : ""}` : ""}`,
      );
      shown++;
    }
    if (order.length > shown) L.push(`  … ${order.length - shown} more series`);
  }

  if (snapshot.gates.length) {
    const cnt = { pass: 0, warn: 0, fail: 0 };
    for (const g of snapshot.gates) cnt[g.status]++;
    L.push(`Gates: ${cnt.pass} pass · ${cnt.warn} warn · ${cnt.fail} fail`);
    const bad = snapshot.gates.filter((g) => g.status !== "pass");
    for (const g of bad.slice(0, 8)) {
      L.push(`  ${g.status === "fail" ? "✗" : "!"} ${g.suite ? `${g.suite}/` : ""}${g.name}${g.value !== undefined ? ` = ${String(g.value).slice(0, 80)}` : ""}`);
    }
    if (bad.length > 8) L.push(`  … ${bad.length - 8} more`);
  }

  if (snapshot.tables.length) L.push(`Tables: ${snapshot.tables.map((t) => `${t.title}(${t.rows.length})`).join(", ").slice(0, 200)}`);
  if (snapshot.artifacts.length) L.push(`Artifacts: ${snapshot.artifacts.length} (latest: ${snapshot.artifacts[snapshot.artifacts.length - 1]?.path.slice(-80)})`);

  const notable = snapshot.events.filter((e) => e.level === "error" || e.level === "warn").slice(-5);
  if (notable.length) {
    L.push("Events:");
    for (const e of notable) L.push(`  ${e.level === "error" ? "ERROR" : "WARN"} L${e.line}: ${e.text.slice(0, 140)}`);
  }

  const text = L.join("\n");
  return text.length > MAX_SUMMARY_CHARS ? `${text.slice(0, MAX_SUMMARY_CHARS - 1)}…` : text;
}
