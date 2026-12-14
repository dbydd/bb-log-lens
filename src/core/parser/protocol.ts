// Tier 1: `@@meta / @@metric / @@gate / @@table / @@artifact` JSONL line protocol.
// Browser-safe: no `node:*` imports.
import type { ArtifactRef, GateItem, MetaSpec, TableBlock, TargetSpec } from "../types.ts";

export type ProtocolTag = "meta" | "metric" | "gate" | "table" | "artifact";

export type GateDraft = Omit<GateItem, "id"> & { id?: string };
export type TableDraft = Omit<TableBlock, "id"> & { id?: string };
export type ArtifactDraft = Omit<ArtifactRef, "id"> & { id?: string };

export type ProtocolEvent =
  | { type: "meta"; meta: MetaSpec }
  | { type: "metric"; step?: number; group?: string; values: Record<string, number>; ts?: string }
  | { type: "gate"; gate: GateDraft }
  | { type: "table"; table: TableDraft }
  | { type: "artifact"; artifact: ArtifactDraft };

export interface ProtocolParseOptions {
  /** Preferred x key (from `@@meta.xKey`) when looking for the step of a `@@metric`. */
  xKey?: string;
}

// ---------------------------------------------------------------------------
// Shared helpers (also used by heuristic.ts)
// ---------------------------------------------------------------------------

export function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

export function toFiniteNumber(v: unknown): number | undefined {
  if (typeof v === "number") return Number.isFinite(v) ? v : undefined;
  if (typeof v === "string" && v.trim() !== "") {
    const n = Number(v);
    return Number.isFinite(n) ? n : undefined;
  }
  return undefined;
}

export function slugify(s: string): string {
  const out = s
    .toLowerCase()
    .replace(/[^a-z0-9\u4e00-\u9fff]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return out || "item";
}

export function baseName(p: string): string {
  const norm = p.replace(/\\/g, "/").replace(/\/+$/, "");
  const i = norm.lastIndexOf("/");
  return i >= 0 ? norm.slice(i + 1) : norm;
}

const MIME_BY_EXT: Record<string, string> = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  webp: "image/webp",
  svg: "image/svg+xml",
  gif: "image/gif",
  json: "application/json",
  jsonl: "application/x-ndjson",
  csv: "text/csv",
  txt: "text/plain",
  log: "text/plain",
  md: "text/markdown",
  pt: "application/octet-stream",
  pth: "application/octet-stream",
  npz: "application/octet-stream",
  npy: "application/octet-stream",
  nc: "application/x-netcdf",
};

export function mimeHintFor(path: string): string | undefined {
  const m = /\.([A-Za-z0-9]+)$/.exec(path.split(/[?#]/)[0] ?? path);
  if (!m || !m[1]) return undefined;
  return MIME_BY_EXT[m[1].toLowerCase()];
}

const STEP_KEYS = ["step", "x", "epoch", "iter", "iteration", "global_step", "ep"];

function pickString(o: Record<string, unknown>, ...keys: string[]): string | undefined {
  for (const k of keys) {
    const v = o[k];
    if (typeof v === "string" && v !== "") return v;
  }
  return undefined;
}

function pickNumber(o: Record<string, unknown>, ...keys: string[]): number | undefined {
  for (const k of keys) {
    const n = toFiniteNumber(o[k]);
    if (n !== undefined) return n;
  }
  return undefined;
}

function coerceCell(v: unknown): string | number | boolean | null {
  if (v === null || v === undefined) return null;
  if (typeof v === "number") return Number.isFinite(v) ? v : null;
  if (typeof v === "string" || typeof v === "boolean") return v;
  try {
    return JSON.stringify(v);
  } catch {
    return String(v);
  }
}

export function normalizeStatus(v: unknown): GateItem["status"] | undefined {
  if (typeof v === "boolean") return v ? "pass" : "fail";
  if (typeof v !== "string") return undefined;
  const s = v.trim().toLowerCase();
  if (["pass", "passed", "ok", "success", "succeeded", "true", "green"].includes(s)) return "pass";
  if (["warn", "warning", "yellow", "skip", "skipped"].includes(s)) return "warn";
  if (["fail", "failed", "error", "false", "red", "ko"].includes(s)) return "fail";
  return undefined;
}

// ---------------------------------------------------------------------------
// Normalizers (shared with JSON-document ingestion)
// ---------------------------------------------------------------------------

export function normalizeTarget(v: unknown): TargetSpec | undefined {
  if (!isRecord(v)) return undefined;
  const t: TargetSpec = {};
  const lt = toFiniteNumber(v.lt);
  const gt = toFiniteNumber(v.gt);
  if (lt !== undefined) t.lt = lt;
  if (gt !== undefined) t.gt = gt;
  if (Array.isArray(v.range) && v.range.length === 2) {
    const a = toFiniteNumber(v.range[0]);
    const b = toFiniteNumber(v.range[1]);
    if (a !== undefined && b !== undefined) t.range = [Math.min(a, b), Math.max(a, b)];
  }
  if (typeof v.label === "string") t.label = v.label;
  return t.lt !== undefined || t.gt !== undefined || t.range !== undefined ? t : undefined;
}

function stringMap(v: unknown): Record<string, string> | undefined {
  if (!isRecord(v)) return undefined;
  const out: Record<string, string> = {};
  let n = 0;
  for (const [k, val] of Object.entries(v)) {
    if (typeof val === "string") {
      out[k] = val;
      n++;
    }
  }
  return n ? out : undefined;
}

export function normalizeMeta(o: Record<string, unknown>): MetaSpec {
  const meta: MetaSpec = {};
  const run = pickString(o, "run", "name");
  if (run) meta.run = run;
  const stage = pickString(o, "stage");
  if (stage) meta.stage = stage;
  const xKey = pickString(o, "xKey", "x_key");
  if (xKey) meta.xKey = xKey;
  const xLabel = pickString(o, "xLabel", "x_label");
  if (xLabel) meta.xLabel = xLabel;
  if (isRecord(o.targets)) {
    const targets: Record<string, TargetSpec> = {};
    for (const [k, v] of Object.entries(o.targets)) {
      const t = normalizeTarget(v);
      if (t) targets[k] = t;
    }
    if (Object.keys(targets).length) meta.targets = targets;
  }
  const units = stringMap(o.units);
  if (units) meta.units = units;
  const groups = stringMap(o.groups);
  if (groups) meta.groups = groups;
  const bestStep = pickNumber(o, "bestStep", "best_step");
  if (bestStep !== undefined) meta.bestStep = bestStep;
  const totalSteps = pickNumber(o, "totalSteps", "total_steps");
  if (totalSteps !== undefined) meta.totalSteps = totalSteps;
  return meta;
}

export function normalizeGate(o: Record<string, unknown>): GateDraft | undefined {
  const name = pickString(o, "name", "id", "label", "check");
  if (!name) return undefined;
  const status =
    normalizeStatus(o.status) ??
    normalizeStatus(o.pass) ??
    normalizeStatus(o.passed) ??
    normalizeStatus(o.ok) ??
    "warn";
  const g: GateDraft = { name, status };
  const suite = pickString(o, "suite");
  if (suite) g.suite = suite;
  const value = o.value;
  if (typeof value === "number") g.value = Number.isFinite(value) ? value : String(value);
  else if (typeof value === "string") g.value = value;
  else if (typeof value === "boolean") g.value = String(value);
  const target = o.target;
  if (typeof target === "string") g.target = target;
  else if (typeof target === "number" && Number.isFinite(target)) g.target = String(target);
  const step = pickNumber(o, "step");
  if (step !== undefined) g.step = step;
  return g;
}

export function normalizeTable(o: Record<string, unknown>): TableDraft | undefined {
  const rowsRaw = Array.isArray(o.rows) ? o.rows : undefined;
  if (!rowsRaw) return undefined;
  const title = pickString(o, "title", "name") ?? "table";
  let columns = Array.isArray(o.columns) ? o.columns.filter((c): c is string => typeof c === "string") : [];
  const rows: TableBlock["rows"] = [];
  for (const r of rowsRaw) {
    if (Array.isArray(r)) {
      const row: Record<string, string | number | boolean | null> = {};
      r.forEach((cell, i) => {
        const col = columns[i] ?? `col${i + 1}`;
        row[col] = coerceCell(cell);
      });
      rows.push(row);
    } else if (isRecord(r)) {
      const row: Record<string, string | number | boolean | null> = {};
      for (const [k, v] of Object.entries(r)) row[k] = coerceCell(v);
      rows.push(row);
    }
  }
  if (columns.length === 0) {
    const seen: string[] = [];
    for (const r of rows) for (const k of Object.keys(r)) if (!seen.includes(k)) seen.push(k);
    columns = seen;
  } else if (Array.isArray(rowsRaw) && rowsRaw.some((r) => Array.isArray(r))) {
    // array rows with more cells than declared columns -> extend columns
    for (const r of rows) for (const k of Object.keys(r)) if (!columns.includes(k)) columns.push(k);
  }
  const t: TableDraft = { title, columns, rows };
  const hb = o.highlightBest ?? o.highlight_best;
  if (isRecord(hb)) {
    const out: Record<string, "min" | "max"> = {};
    for (const [k, v] of Object.entries(hb)) if (v === "min" || v === "max") out[k] = v;
    if (Object.keys(out).length) t.highlightBest = out;
  }
  return t;
}

export function normalizeArtifact(o: Record<string, unknown>): ArtifactDraft | undefined {
  const path = pickString(o, "path", "file", "uri");
  if (!path) return undefined;
  const a: ArtifactDraft = { label: pickString(o, "label", "name", "title") ?? baseName(path), path };
  const step = pickNumber(o, "step");
  if (step !== undefined) a.step = step;
  a.mimeHint = pickString(o, "mimeHint", "mime") ?? mimeHintFor(path);
  if (a.mimeHint === undefined) delete a.mimeHint;
  return a;
}

export function normalizeMetric(o: Record<string, unknown>, xKey?: string): Extract<ProtocolEvent, { type: "metric" }> {
  let stepKey: string | undefined;
  let step: number | undefined;
  const order = xKey ? [xKey, ...STEP_KEYS] : STEP_KEYS;
  for (const k of order) {
    const n = toFiniteNumber(o[k]);
    if (n !== undefined && typeof o[k] === "number") {
      stepKey = k;
      step = n;
      break;
    }
  }
  const values: Record<string, number> = {};
  const reserved = new Set(["group", "ts", "timestamp", "time", "values", "type", "event", "run", "stage"]);
  if (stepKey) reserved.add(stepKey);
  if (isRecord(o.values)) {
    for (const [k, v] of Object.entries(o.values)) {
      if (typeof v === "number" && Number.isFinite(v)) values[k] = v;
    }
  }
  for (const [k, v] of Object.entries(o)) {
    if (reserved.has(k)) continue;
    if (typeof v === "number" && Number.isFinite(v)) values[k] = v;
  }
  const ev: Extract<ProtocolEvent, { type: "metric" }> = { type: "metric", values };
  if (step !== undefined) ev.step = step;
  if (typeof o.group === "string" && o.group !== "") ev.group = o.group;
  const ts = pickString(o, "ts", "timestamp");
  if (ts) ev.ts = ts;
  return ev;
}

// ---------------------------------------------------------------------------
// Line parser
// ---------------------------------------------------------------------------

const TAG_RE = /(?:^|[^\w@])@@(meta|metric|gate|table|artifact)\b/;

/** Locate a `@@tag` marker in a line without parsing its payload. */
export function findProtocolTag(line: string): { tag: ProtocolTag; payloadStart: number } | null {
  const m = TAG_RE.exec(line);
  if (!m || !m[1]) return null;
  const tagEnd = m.index + m[0].length;
  return { tag: m[1] as ProtocolTag, payloadStart: tagEnd };
}

export function isProtocolLine(line: string): boolean {
  return findProtocolTag(line) !== null;
}

/**
 * Parse one Tier-1 protocol line. Returns `null` for non-protocol lines and for
 * protocol lines whose JSON payload is malformed or semantically empty. Never throws.
 */
export function parseProtocolLine(line: string, opts: ProtocolParseOptions = {}): ProtocolEvent | null {
  try {
    const hit = findProtocolTag(line);
    if (!hit) return null;
    const rest = line.slice(hit.payloadStart).trim();
    const brace = rest.indexOf("{");
    if (brace < 0) return null;
    const payload: unknown = JSON.parse(rest.slice(brace));
    if (!isRecord(payload)) return null;
    switch (hit.tag) {
      case "meta": {
        const meta = normalizeMeta(payload);
        return { type: "meta", meta };
      }
      case "metric": {
        const ev = normalizeMetric(payload, opts.xKey);
        return Object.keys(ev.values).length ? ev : null;
      }
      case "gate": {
        const gate = normalizeGate(payload);
        return gate ? { type: "gate", gate } : null;
      }
      case "table": {
        const table = normalizeTable(payload);
        return table ? { type: "table", table } : null;
      }
      case "artifact": {
        const artifact = normalizeArtifact(payload);
        return artifact ? { type: "artifact", artifact } : null;
      }
      default:
        return null;
    }
  } catch {
    return null;
  }
}
