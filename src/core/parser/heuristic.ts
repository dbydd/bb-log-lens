// Parser state + Tier 0 zero-intrusion heuristics (Colab logs, `.live.json` histories,
// inline `key=val` telemetry, embedded JSON, PASS/FAIL gates, plain JSONL) and the
// application of Tier 1 protocol events onto the state.
// Browser-safe: no `node:*` imports.
import type {
  ArtifactRef,
  ColabStatus,
  GateItem,
  LogEvent,
  MetaSpec,
  SeriesData,
  SourceKind,
  TableBlock,
} from "../types.ts";
import {
  baseName,
  findProtocolTag,
  isRecord,
  mimeHintFor,
  normalizeGate,
  parseProtocolLine,
  slugify,
  toFiniteNumber,
} from "./protocol.ts";
import type { ProtocolEvent } from "./protocol.ts";

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

export interface ParserState {
  sourcePath: string;
  sourceName: string;
  kind: SourceKind;
  /** Bytes consumed so far (maintained by the caller / tailer). */
  cursor: number;
  fileSize: number;
  truncated: boolean;
  meta: MetaSpec;
  colab?: ColabStatus;
  series: Record<string, SeriesData>;
  gates: GateItem[];
  tables: TableBlock[];
  artifacts: ArtifactRef[];
  events: LogEvent[];
  rawTail: string[];
  totalLines: number;
  metricPoints: number;
  protocolLines: number;
  heuristicLines: number;
  /** x of the most recent stepped record (0 before any). */
  lastX: number;
  maxX: number;
  hasX: boolean;
  recordCounter: number;
  currentStage?: string;
  stageBase: Record<string, number>;
  stageDone: Record<string, boolean>;
  gateIndex: Record<string, number>;
  /** `totalSteps` came from `@@meta`/JSON and must not be overwritten by log heuristics. */
  totalExplicit: boolean;
}

export const MAX_EVENTS = 400;
export const MAX_RAW_TAIL = 200;
export const MAX_GATES = 500;
export const MAX_TABLES = 40;
export const MAX_ARTIFACTS = 200;
const MAX_POINTS_PER_SERIES = 200_000;
const MAX_SERIES = 400;
const MAX_LINE_CHARS = 600;

export function detectSourceKind(nameOrPath: string): SourceKind {
  const n = baseName(nameOrPath).toLowerCase();
  if (n === "colab_job_status.json" || n.endsWith("colab_job_status.json")) return "colab_status";
  if (n.endsWith(".live.json")) return "live_json";
  if (n.endsWith(".json")) return "results_json";
  if (n.endsWith(".agvlog") || n.endsWith(".exp.jsonl") || n.endsWith(".jsonl")) return "protocol_jsonl";
  return "train_log";
}

export function isJsonDocKind(kind: SourceKind): boolean {
  return kind === "colab_status" || kind === "live_json" || kind === "results_json";
}

export function createState(opts: { sourcePath: string; sourceName?: string; kind?: SourceKind }): ParserState {
  const name = opts.sourceName ?? (baseName(opts.sourcePath) || "document");
  return {
    sourcePath: opts.sourcePath,
    sourceName: name,
    kind: opts.kind ?? detectSourceKind(opts.sourcePath || name),
    cursor: 0,
    fileSize: 0,
    truncated: false,
    meta: {},
    series: Object.create(null) as Record<string, SeriesData>,
    gates: [],
    tables: [],
    artifacts: [],
    events: [],
    rawTail: [],
    totalLines: 0,
    metricPoints: 0,
    protocolLines: 0,
    heuristicLines: 0,
    lastX: 0,
    maxX: 0,
    hasX: false,
    recordCounter: 0,
    stageBase: Object.create(null) as Record<string, number>,
    stageDone: Object.create(null) as Record<string, boolean>,
    gateIndex: Object.create(null) as Record<string, number>,
    totalExplicit: false,
  };
}

// ---------------------------------------------------------------------------
// State mutators
// ---------------------------------------------------------------------------

export function pushEvent(state: ParserState, level: LogEvent["level"], text: string, step?: number): void {
  const t = text.length > 300 ? `${text.slice(0, 297)}...` : text;
  const last = state.events[state.events.length - 1];
  if (last && last.text === t && last.level === level) return;
  const ev: LogEvent = { line: state.totalLines, level, text: t };
  if (step !== undefined) ev.step = step;
  state.events.push(ev);
  if (state.events.length > MAX_EVENTS) state.events.splice(0, state.events.length - MAX_EVENTS);
}

export function addPoint(
  state: ParserState,
  key: string,
  x: number,
  v: number,
  o: { label?: string; group?: string; implicit?: boolean; ts?: string } = {},
): void {
  if (!Number.isFinite(v) || !Number.isFinite(x)) return;
  let s = state.series[key];
  if (!s) {
    if (Object.keys(state.series).length >= MAX_SERIES) return;
    s = { key, label: o.label ?? key, group: o.group ?? "", points: [], min: v, max: v };
    state.series[key] = s;
  } else if (o.group && s.group === "") {
    s.group = o.group;
  }
  const pts = s.points;
  const prev = pts[pts.length - 1];
  let px = x;
  if (o.implicit && prev && prev.x >= px) px = prev.x + 1;
  const p: SeriesData["points"][number] = { x: px, v, rawLine: state.totalLines };
  if (o.ts) p.ts = o.ts;
  pts.push(p);
  if (pts.length > MAX_POINTS_PER_SERIES) {
    // decimate in place keeping first/last
    const kept = pts.filter((_, i) => i % 2 === 0 || i === pts.length - 1);
    s.points = kept;
  }
  if (v < s.min) s.min = v;
  if (v > s.max) s.max = v;
  s.last = v;
  state.metricPoints++;
}

function touchX(state: ParserState, x: number): void {
  state.lastX = x;
  state.hasX = true;
  if (x > state.maxX) state.maxX = x;
}

export function upsertGate(state: ParserState, g: Omit<GateItem, "id"> & { id?: string }): void {
  const id = g.id ?? (g.suite ? `${g.suite}/${g.name}` : g.name);
  const item: GateItem = { ...g, id };
  if (item.step === undefined && state.hasX) item.step = state.lastX;
  if (item.step === undefined) delete item.step;
  const idx = state.gateIndex[id];
  if (idx !== undefined && state.gates[idx]) {
    state.gates[idx] = item;
  } else if (state.gates.length < MAX_GATES) {
    state.gateIndex[id] = state.gates.length;
    state.gates.push(item);
  }
}

export function upsertTable(state: ParserState, t: Omit<TableBlock, "id"> & { id?: string }): void {
  const id = t.id ?? slugify(t.title);
  const rows = t.rows.length > 500 ? t.rows.slice(0, 500) : t.rows;
  const item: TableBlock = { ...t, rows, id };
  const idx = state.tables.findIndex((x) => x.id === id);
  if (idx >= 0) state.tables[idx] = item;
  else if (state.tables.length < MAX_TABLES) state.tables.push(item);
}

export function upsertArtifact(state: ParserState, a: Omit<ArtifactRef, "id"> & { id?: string }): void {
  const id = a.id ?? a.path;
  const item: ArtifactRef = { ...a, id };
  const idx = state.artifacts.findIndex((x) => x.id === id);
  if (idx >= 0) state.artifacts[idx] = item;
  else if (state.artifacts.length < MAX_ARTIFACTS) state.artifacts.push(item);
}

function mergeMeta(state: ParserState, m: MetaSpec): void {
  const cur = state.meta;
  if (m.totalSteps !== undefined) state.totalExplicit = true;
  for (const [k, v] of Object.entries(m)) {
    if (v === undefined) continue;
    if ((k === "targets" || k === "units" || k === "groups") && isRecord(v)) {
      const existing = (cur as Record<string, unknown>)[k];
      (cur as Record<string, unknown>)[k] = { ...(isRecord(existing) ? existing : {}), ...v };
    } else {
      (cur as Record<string, unknown>)[k] = v;
    }
  }
}

export function applyProtocolEvent(state: ParserState, ev: ProtocolEvent): void {
  switch (ev.type) {
    case "meta":
      mergeMeta(state, ev.meta);
      break;
    case "metric": {
      let x: number;
      let implicit = false;
      if (ev.step !== undefined) {
        x = ev.step;
        touchX(state, x);
      } else {
        x = ++state.recordCounter;
        touchX(state, x);
        implicit = false;
      }
      for (const [name, v] of Object.entries(ev.values)) {
        const key = ev.group ? `${ev.group}/${name}` : name;
        addPoint(state, key, x, v, { label: name, group: ev.group, implicit, ts: ev.ts });
      }
      break;
    }
    case "gate":
      upsertGate(state, ev.gate);
      pushEvent(
        state,
        ev.gate.status === "pass" ? "pass" : ev.gate.status === "warn" ? "warn" : "error",
        `${ev.gate.status.toUpperCase()} ${ev.gate.suite ? `${ev.gate.suite}/` : ""}${ev.gate.name}${
          ev.gate.value !== undefined ? ` = ${String(ev.gate.value)}` : ""
        }`,
        ev.gate.step,
      );
      break;
    case "table":
      upsertTable(state, ev.table);
      break;
    case "artifact":
      upsertArtifact(state, ev.artifact);
      break;
  }
}

// ---------------------------------------------------------------------------
// Text helpers
// ---------------------------------------------------------------------------

const ANSI_RE = /\u001b\[[0-9;?]*[ -/]*[@-~]/g;

const NUM = String.raw`[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?`;
const PLAIN_NUM = String.raw`[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?`;
const KV_RE = new RegExp(String.raw`(?<![\w@./-])([A-Za-z_][\w@./%-]*?)\s*[=:]\s*(${NUM})(?!\w|\.\d)`, "g");
const RATE_RES: Array<[RegExp, string]> = [
  [new RegExp(String.raw`(${PLAIN_NUM})\s*ms\s*/\s*(?:step|it|iter|batch)\b`, "i"), "ms_per_step"],
  [new RegExp(String.raw`(${PLAIN_NUM})\s*tok(?:en)?s?\s*/\s*s(?:ec)?\b`, "i"), "tok_per_s"],
  [new RegExp(String.raw`(${PLAIN_NUM})\s*(?:it|iters?|steps?)\s*/\s*s(?:ec)?\b`, "i"), "it_per_s"],
  [new RegExp(String.raw`(${PLAIN_NUM})\s*s\s*/\s*(?:it|iter|step)\b`, "i"), "s_per_it"],
  [new RegExp(String.raw`(${PLAIN_NUM})\s*(?:samples|imgs?|images)\s*/\s*s(?:ec)?\b`, "i"), "samples_per_s"],
];
const STEP_KEY_SET = new Set(["step", "global_step", "iter", "iteration", "epoch", "ep", "it", "x", "steps"]);
const STEP_PRIORITY = ["step", "global_step", "iter", "iteration", "it", "epoch", "ep", "x"];
const SKIP_RECORD_KEYS = new Set(["ts", "timestamp", "time_utc", "created_at", "updated_at", "date", "seed", "pid"]);
const TS_RE = /^\[?(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\]?[:\s-]*/;
const TIME_BRACKET_RE = /^\[(\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)\]\s*/;
const PROGRESS_RE = /^\[([A-Za-z][\w\-. ]*?)\s+(\d+)\s*\/\s*(\d+)\]\s*(.*)$/;
const BRACKET_RE = /^\[([^\]]+)\]\s*(.*)$/;
const GATE_BRACKET_RE = /^\[(PASS|FAIL|WARN|OK|SKIP|PASSED|FAILED|WARNING)\b([^\]]*)\]\s*(.*)$/i;
const GATE_PLAIN_RE = /^(?:(✓|✔|✅)|(✗|✘|❌)|(PASS(?:ED)?|FAIL(?:ED)?)\b[:\s-]*)\s*(.*)$/;
const STEP_TEXT_RE = /\b(?:ep|epoch|step|iter|iteration|it)\b\s*[=:]?\s*(\d+)(?:\s*\/\s*(\d+))?/i;
const METRIC_TAG_RE = /val|eval|test|metric|result|score|loss|stat|summary|report|final|post|epoch|train|step|bench/i;
const NON_METRIC_TAG_RE = /^(?:env|pre-?flight|data|dataset|model|fetch|resume|compile|build[\w-]*|verify[\w-]*|setup|config|args)\b/i;
const PROSE_PREFIX_RE = /^(?:built|building|saved|saving|loaded|loading|reading|extracting|downloading|done|parsed|parsing|reusing|compiling|compiled|created|creating|copied|found)\b/i;
const METRIC_KV_KEY_RE =
  /(?:^|[_./-])(?:loss|ce|nll|ppl|perplexity|mse|mae|rmse|psnr|ssim|lpips|fid|acc|accuracy|f1|auc|ap|iou|dice|bleu|rouge|lr|learning_rate|grad|grad_norm|norm|kl|elbo|crps|corr|r2|score|err|error|viol|reward|return|entropy|val|valid|eval|ms_per_step|tok_per_s|it_per_s|s_per_it|samples_per_s)(?:$|[_./@-])/i;
const BEST_AT_RE = /\bbest\s*=\s*[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?@(\d+)\b/i;
const ARTIFACT_ARROW_RE = /(?:->|=>|→)\s*(\S+)/;
const IMAGE_PATH_RE = /(?:^|[\s"'(=:])((?:[\w.~/\\-]*\/)?[\w.-]+\.(?:png|jpe?g|webp|svg))\b/i;

function stripLine(raw: string): string {
  let line = raw;
  if (line.includes("\r")) {
    const parts = line.split("\r").filter((p) => p.trim() !== "");
    line = parts.length ? (parts[parts.length - 1] as string) : "";
  }
  if (line.includes("\u001b")) line = line.replace(ANSI_RE, "");
  return line.trimEnd();
}

export function safeJsonParse(text: string): unknown | undefined {
  try {
    return JSON.parse(text);
  } catch {
    // Python's json.dump emits bare NaN / Infinity.
    try {
      return JSON.parse(text.replace(/(?<![\w"])(?:NaN|-?Infinity)(?![\w"])/g, "null"));
    } catch {
      return undefined;
    }
  }
}

function scanBalanced(text: string, start: number): number {
  let depth = 0;
  let inStr = false;
  let esc = false;
  for (let i = start; i < text.length; i++) {
    const c = text[i];
    if (inStr) {
      if (esc) esc = false;
      else if (c === "\\") esc = true;
      else if (c === '"') inStr = false;
      continue;
    }
    if (c === '"') inStr = true;
    else if (c === "{") depth++;
    else if (c === "}") {
      depth--;
      if (depth === 0) return i + 1;
    }
  }
  return -1;
}

export function extractEmbeddedJson(text: string): { obj: Record<string, unknown>; start: number; end: number } | null {
  let from = 0;
  for (let attempt = 0; attempt < 3; attempt++) {
    const i = text.indexOf("{", from);
    if (i < 0) return null;
    const end = scanBalanced(text, i);
    if (end > 0) {
      const parsed = safeJsonParse(text.slice(i, end));
      if (isRecord(parsed)) return { obj: parsed, start: i, end };
    }
    from = i + 1;
  }
  return null;
}

export function extractKv(text: string): Array<[string, number]> {
  const out: Array<[string, number]> = [];
  KV_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = KV_RE.exec(text)) !== null) {
    const key = m[1];
    const raw = m[2];
    if (!key || !raw) continue;
    const v = Number(raw.replace(/,/g, ""));
    if (Number.isFinite(v)) out.push([key, v]);
  }
  for (const [re, name] of RATE_RES) {
    const m2 = re.exec(text);
    if (m2 && m2[1] !== undefined) {
      const v = Number(m2[1]);
      if (Number.isFinite(v) && !out.some(([k]) => k === name)) out.push([name, v]);
    }
  }
  return out;
}

function detectLevel(text: string): LogEvent["level"] | undefined {
  if (
    /\b(?:ERROR|FATAL|CRITICAL)\b|Traceback \(most recent call last\)|\b\w+(?:Error|Exception):|out of memory|\bOOM\b|\bNaN loss\b/.test(
      text,
    )
  )
    return "error";
  if (/\bWARN(?:ING)?\b|\w*Warning:/.test(text)) return "warn";
  if (/\b(?:ALL_[A-Z_]*DONE|DONE|COMPLETED|FINISHED|SUCCESS)\b/.test(text) && /^\[/.test(text)) return "pass";
  return undefined;
}

function levelOfGate(s: GateItem["status"]): LogEvent["level"] {
  return s === "pass" ? "pass" : s === "warn" ? "warn" : "error";
}

function parseGateBody(rest: string, suite: string | undefined, status: GateItem["status"]): Omit<GateItem, "id"> {
  let name = "";
  let value: string | undefined;
  const colon = rest.indexOf(":");
  const eq = rest.indexOf("=");
  if (colon > 0 && colon <= 80 && (eq < 0 || colon < eq)) {
    name = rest.slice(0, colon).trim();
    value = rest.slice(colon + 1).trim();
  } else {
    const kv = /\S+=/.exec(rest);
    if (kv) {
      name = rest.slice(0, kv.index).trim();
      value = rest.slice(kv.index).trim();
    } else {
      name = rest.trim();
    }
  }
  if (!name) name = suite ?? status;
  const g: Omit<GateItem, "id"> = { name, status, raw: rest.length > 300 ? rest.slice(0, 300) : rest };
  if (suite) g.suite = suite;
  if (value) g.value = value.length > 200 ? `${value.slice(0, 197)}...` : value;
  return g;
}

function gateStatusOf(word: string): GateItem["status"] {
  const w = word.toUpperCase();
  if (w.startsWith("FAIL")) return "fail";
  if (w.startsWith("WARN") || w === "SKIP") return "warn";
  return "pass";
}

function tableFromJson(state: ParserState, title: string, obj: Record<string, unknown>, withScalars: boolean): void {
  const scalarRows: TableBlock["rows"] = [];
  for (const [k, v] of withScalars ? Object.entries(obj) : []) {
    if (typeof v === "number" || typeof v === "string" || typeof v === "boolean") {
      scalarRows.push({ key: k, value: typeof v === "number" && !Number.isFinite(v) ? null : v });
    } else if (v === null) {
      scalarRows.push({ key: k, value: null });
    }
  }
  if (scalarRows.length) {
    upsertTable(state, { title, columns: ["key", "value"], rows: scalarRows });
  }
  for (const [k, v] of Object.entries(obj)) {
    if (!isRecord(v)) continue;
    const inner = Object.entries(v);
    if (inner.length < 1 || !inner.every(([, iv]) => isRecord(iv))) continue;
    const cols: string[] = [];
    const rows: TableBlock["rows"] = [];
    for (const [ik, iv] of inner) {
      const row: Record<string, string | number | boolean | null> = { key: ik };
      for (const [ck, cv] of Object.entries(iv as Record<string, unknown>)) {
        if (typeof cv === "number" || typeof cv === "string" || typeof cv === "boolean") {
          row[ck] = cv;
          if (!cols.includes(ck)) cols.push(ck);
        }
      }
      rows.push(row);
    }
    if (cols.length) upsertTable(state, { title: `${title} · ${k}`, columns: ["key", ...cols], rows });
  }
}

function recordJsonMetrics(
  state: ParserState,
  obj: Record<string, unknown>,
  x: number,
  implicit: boolean,
  skip?: Set<string>,
): void {
  for (const [k, v] of Object.entries(obj)) {
    if (skip?.has(k) || STEP_KEY_SET.has(k.toLowerCase())) continue;
    if (typeof v === "number" && Number.isFinite(v)) addPoint(state, k, x, v, { implicit });
  }
}

// ---------------------------------------------------------------------------
// Record (plain JSONL / history entry) ingestion
// ---------------------------------------------------------------------------

export function ingestRecord(
  state: ParserState,
  obj: Record<string, unknown>,
  o: { fallbackX?: number; prefix?: string } = {},
): boolean {
  let x: number | undefined;
  let usedKey: string | undefined;
  const order = state.meta.xKey ? [state.meta.xKey, ...STEP_PRIORITY] : STEP_PRIORITY;
  for (const k of order) {
    const n = obj[k];
    if (typeof n === "number" && Number.isFinite(n)) {
      x = n;
      usedKey = k;
      break;
    }
  }
  const prefix = o.prefix ?? "";
  const values: Array<[string, number]> = [];
  for (const [k, v] of Object.entries(obj)) {
    if (k === usedKey || SKIP_RECORD_KEYS.has(k)) continue;
    if (typeof v === "number") {
      if (Number.isFinite(v)) values.push([k, v]);
    } else if (isRecord(v)) {
      for (const [k2, v2] of Object.entries(v)) {
        if (typeof v2 === "number" && Number.isFinite(v2)) values.push([`${k}.${k2}`, v2]);
      }
    }
  }
  if (!values.length) {
    const msg = typeof obj.msg === "string" ? obj.msg : typeof obj.message === "string" ? obj.message : undefined;
    if (msg) {
      const lv = typeof obj.level === "string" ? obj.level.toLowerCase() : "";
      pushEvent(state, lv.startsWith("err") ? "error" : lv.startsWith("warn") ? "warn" : "info", msg);
    }
    return false;
  }
  if (x === undefined) x = o.fallbackX ?? ++state.recordCounter;
  else if (usedKey && !state.meta.xKey) state.meta.xKey = usedKey;
  touchX(state, x);
  const ts = typeof obj.ts === "string" ? obj.ts : typeof obj.timestamp === "string" ? obj.timestamp : undefined;
  for (const [k, v] of values) addPoint(state, `${prefix}${k}`, x, v, { ts });
  return true;
}

// ---------------------------------------------------------------------------
// Line ingestion (Tier 1 + Tier 0)
// ---------------------------------------------------------------------------

export function ingestLine(state: ParserState, raw: string): void {
  state.totalLines++;
  const line = stripLine(raw);
  if (!line.trim()) return;
  state.rawTail.push(line.length > MAX_LINE_CHARS ? `${line.slice(0, MAX_LINE_CHARS)}…` : line);
  if (state.rawTail.length > MAX_RAW_TAIL) state.rawTail.splice(0, state.rawTail.length - MAX_RAW_TAIL);
  try {
    ingestLineInner(state, line.trim());
  } catch {
    // A parser must never take the viewer down on a weird line.
  }
}

function ingestLineInner(state: ParserState, trimmed: string): void {
  // ---- Tier 1 -----------------------------------------------------------
  if (findProtocolTag(trimmed)) {
    const ev = parseProtocolLine(trimmed, { xKey: state.meta.xKey });
    if (ev) {
      state.protocolLines++;
      applyProtocolEvent(state, ev);
    } else {
      pushEvent(state, "warn", `malformed protocol line: ${trimmed.slice(0, 120)}`);
    }
    return;
  }

  // ---- plain JSONL ------------------------------------------------------
  if (trimmed.startsWith("{") && trimmed.endsWith("}")) {
    const parsed = safeJsonParse(trimmed);
    if (isRecord(parsed)) {
      state.heuristicLines++;
      ingestRecord(state, parsed);
      return;
    }
  }

  state.heuristicLines++;
  let text = trimmed.length > 8000 ? trimmed.slice(0, 8000) : trimmed;
  let ts: string | undefined;
  const tm = TS_RE.exec(text);
  if (tm && tm[1]) {
    ts = tm[1];
    text = text.slice(tm[0].length).trim();
  } else {
    const tb = TIME_BRACKET_RE.exec(text);
    if (tb && tb[1]) {
      ts = tb[1];
      text = text.slice(tb[0].length).trim();
    }
  }
  if (!text) return;

  const level = detectLevel(text);

  // ---- gates ------------------------------------------------------------
  const gb = GATE_BRACKET_RE.exec(text);
  if (gb && gb[1]) {
    const suite = (gb[2] ?? "").trim() || undefined;
    const g = parseGateBody(gb[3] ?? "", suite, gateStatusOf(gb[1]));
    upsertGate(state, g);
    pushEvent(state, levelOfGate(g.status), text, state.hasX ? state.lastX : undefined);
    return;
  }
  const gp = GATE_PLAIN_RE.exec(text);
  if (gp) {
    const status: GateItem["status"] = gp[1] ? "pass" : gp[2] ? "fail" : gateStatusOf(gp[3] ?? "PASS");
    const g = parseGateBody(gp[4] ?? "", undefined, status);
    upsertGate(state, g);
    pushEvent(state, levelOfGate(g.status), text, state.hasX ? state.lastX : undefined);
    return;
  }

  // ---- bracketed / free text -------------------------------------------
  let tag: string | undefined;
  let rest = text;
  let x: number | undefined;
  let implicit = true;
  let stepped = false;

  const pm = PROGRESS_RE.exec(text);
  if (pm && pm[1] && pm[2] && pm[3]) {
    const stage = pm[1].trim();
    const step = Number(pm[2]);
    const total = Number(pm[3]);
    tag = stage;
    rest = pm[4] ?? "";
    if (state.currentStage !== stage) {
      if (state.stageBase[stage] === undefined) {
        const prevDone = state.currentStage !== undefined && state.stageDone[state.currentStage] === true;
        state.stageBase[stage] = prevDone ? state.maxX : 0;
        pushEvent(state, "info", `stage ${stage} started`, state.stageBase[stage]);
      }
      state.currentStage = stage;
    }
    const base = state.stageBase[stage] ?? 0;
    x = base + step;
    state.stageDone[stage] = step >= total;
    if (!state.totalExplicit && (state.meta.totalSteps === undefined || base + total > state.meta.totalSteps)) {
      state.meta.totalSteps = base + total;
    }
    if (!state.meta.xKey) state.meta.xKey = "step";
    stepped = true;
    implicit = false;
  } else {
    const bm = BRACKET_RE.exec(text);
    if (bm && bm[1]) {
      tag = bm[1].trim();
      rest = bm[2] ?? "";
    }
  }

  const emb = extractEmbeddedJson(rest);
  const kvText = emb ? `${rest.slice(0, emb.start)} ${rest.slice(emb.end)}` : rest;
  const kvs = extractKv(kvText).filter(([k]) => !STEP_KEY_SET.has(k.toLowerCase()));
  const hasPayload = kvs.length > 0 || emb !== null;

  if (!pm) {
    const sm = STEP_TEXT_RE.exec(tag ? rest : text);
    if (sm && sm[1] && (sm[2] !== undefined || hasPayload)) {
      x = Number(sm[1]);
      if (sm[2]) {
        const total = Number(sm[2]);
        if (!state.totalExplicit && (state.meta.totalSteps === undefined || total > state.meta.totalSteps)) {
          state.meta.totalSteps = total;
        }
      }
      if (!state.meta.xKey) {
        const w = /^(\w+)/.exec(sm[0]);
        state.meta.xKey = w && /^ep/i.test(w[1] ?? "") ? "epoch" : "step";
      }
      stepped = true;
      implicit = false;
    }
  }
  if (stepped) {
    const bmBest = BEST_AT_RE.exec(kvText);
    if (bmBest && bmBest[1]) state.meta.bestStep = Number(bmBest[1]);
  }

  const nonMetricTag = tag !== undefined && NON_METRIC_TAG_RE.test(tag);
  const metricTag = tag !== undefined && !nonMetricTag && METRIC_TAG_RE.test(tag);
  const proseLine = PROSE_PREFIX_RE.test(kvText.trim());
  const hasMetricKey = kvs.some(([k]) => METRIC_KV_KEY_RE.test(k));

  let wrote = false;
  const allowKv = stepped || (metricTag && !proseLine) || (!nonMetricTag && !proseLine && kvs.length >= 2 && hasMetricKey);
  if (allowKv && kvs.length) {
    const px = x ?? state.lastX;
    if (stepped) touchX(state, px);
    for (const [k, v] of kvs) addPoint(state, k, px, v, { implicit, ts });
    wrote = true;
  }
  if (emb) {
    if (stepped || (metricTag && !proseLine)) {
      const px = x ?? state.lastX;
      if (stepped) touchX(state, px);
      const before = state.metricPoints;
      recordJsonMetrics(state, emb.obj, px, implicit);
      if (state.metricPoints > before) wrote = true;
      // scalars are charted; only nested dict-of-dict parts become tables
      tableFromJson(state, tag ?? "json", emb.obj, false);
    } else {
      tableFromJson(state, tag ?? "json", emb.obj, true);
    }
    wrote = true;
  }

  // artifacts: "[Saved X Checkpoint] -> /path/file.pt" or any image path
  if (tag && /saved|wrote|written|export|dump|checkpoint|figure|plot/i.test(tag)) {
    const am = ARTIFACT_ARROW_RE.exec(rest);
    if (am && am[1]) {
      const p = am[1].replace(/[,;)\]]+$/, "");
      upsertArtifact(state, {
        label: tag,
        path: p,
        step: state.hasX ? state.lastX : undefined,
        mimeHint: mimeHintFor(p),
      });
    }
  }
  const im = IMAGE_PATH_RE.exec(rest || text);
  if (im && im[1]) {
    upsertArtifact(state, {
      label: baseName(im[1]),
      path: im[1],
      step: state.hasX ? state.lastX : undefined,
      mimeHint: mimeHintFor(im[1]),
    });
  }

  // events
  if (level) {
    pushEvent(state, level, text, state.hasX ? state.lastX : undefined);
  } else if (tag && !wrote && !stepped) {
    pushEvent(state, "info", text, state.hasX ? state.lastX : undefined);
  }
}

// ---------------------------------------------------------------------------
// JSON documents (`.live.json`, `results.json`, verification reports, Colab status)
// ---------------------------------------------------------------------------

export function parseColabStatus(obj: unknown): ColabStatus | undefined {
  if (!isRecord(obj)) return undefined;
  if (typeof obj.state !== "string" && typeof obj.session !== "string") return undefined;
  const c: ColabStatus = {};
  const str = (k: string): string | undefined => (typeof obj[k] === "string" ? (obj[k] as string) : undefined);
  const numOrNull = (k: string): number | null | undefined => {
    const v = obj[k];
    if (v === null) return null;
    const n = toFiniteNumber(v);
    return n;
  };
  const boolOrNull = (k: string): boolean | null | undefined => {
    const v = obj[k];
    if (v === null) return null;
    return typeof v === "boolean" ? v : undefined;
  };
  const session = str("session");
  if (session !== undefined) c.session = session;
  const st = str("state");
  if (st !== undefined) c.state = st;
  for (const k of ["returncode", "gpu_util", "mem_used_mb", "power_w"] as const) {
    const v = numOrNull(k);
    if (v !== undefined) c[k] = v;
  }
  const eh = obj.epoch_hint;
  if (typeof eh === "string" || eh === null) c.epoch_hint = eh;
  const ls = toFiniteNumber(obj.log_size);
  if (ls !== undefined) c.log_size = ls;
  const sc = toFiniteNumber(obj.synced_count);
  if (sc !== undefined) c.synced_count = sc;
  for (const k of ["last_sync_ok", "final_sync_ok"] as const) {
    const v = boolOrNull(k);
    if (v !== undefined) c[k] = v;
  }
  if (typeof obj.rclone_purged === "boolean") c.rclone_purged = obj.rclone_purged;
  const ua = str("updated_at_utc");
  if (ua !== undefined) c.updated_at_utc = ua;
  const err = str("error");
  if (err !== undefined) c.error = err;
  return c;
}

export function ingestColabStatus(state: ParserState, doc: unknown, feedTail = false): ColabStatus | undefined {
  const c = parseColabStatus(doc);
  if (!c) return undefined;
  state.colab = c;
  if (feedTail && isRecord(doc) && Array.isArray(doc.log_tail)) {
    for (const l of doc.log_tail) if (typeof l === "string") ingestLine(state, l);
  }
  if (c.error) pushEvent(state, "error", `colab error: ${c.error}`);
  if (c.state === "FAILED") pushEvent(state, "error", `colab job FAILED (returncode=${String(c.returncode ?? "?")})`);
  else if (c.state === "COMPLETED") pushEvent(state, "pass", "colab job COMPLETED");
  return c;
}

const HISTORY_KEYS = [
  "history",
  "stage1_history",
  "stage2_history",
  "stage3_history",
  "records",
  "log",
  "logs",
  "metrics",
  "curve",
  "curves",
  "steps",
  "epochs",
  "rows",
  "results",
  "train_history",
  "val_history",
  "valid_history",
  "test_history",
  "eval_history",
  "evals",
  "trajectory",
];
const RUN_KEYS = ["arm_name", "run", "run_name", "name", "experiment", "arm", "suite"];
const BEST_KEYS = ["best_epoch", "best_step", "best_iter"];
const TOTAL_KEYS = ["total_epochs", "num_epochs", "n_epochs", "epochs", "total_steps", "max_steps", "max_epochs"];
const PASS_KEYS = ["passed", "pass", "ok", "success"];

function isRecordArray(v: unknown): v is Array<Record<string, unknown>> {
  return Array.isArray(v) && v.length > 0 && v.every((r) => isRecord(r));
}

function findHistories(doc: Record<string, unknown>): Array<{ prefix: string; records: Array<Record<string, unknown>> }> {
  const topMatches: Array<{ key: string; records: Array<Record<string, unknown>> }> = [];
  for (const k of HISTORY_KEYS) {
    const v = doc[k];
    if (isRecordArray(v)) topMatches.push({ key: k, records: v });
  }
  if (topMatches.length === 1) {
    return [{ prefix: "", records: topMatches[0]!.records }];
  }
  if (topMatches.length > 1) {
    return topMatches.map((m, idx) => ({
      prefix: idx === 0 ? "" : `${m.key.replace(/_history$/, "")}/`,
      records: m.records,
    }));
  }
  // any top-level array of records (longest)
  let best: Array<Record<string, unknown>> | undefined;
  for (const v of Object.values(doc)) {
    if (isRecordArray(v) && v.length >= 2 && (!best || v.length > best.length)) {
      if (v.some((r) => Object.values(r).some((x) => typeof x === "number"))) best = v;
    }
  }
  if (best) return [{ prefix: "", records: best }];
  // multi-run: children that carry histories
  const out: Array<{ prefix: string; records: Array<Record<string, unknown>> }> = [];
  for (const [ck, cv] of Object.entries(doc)) {
    if (!isRecord(cv)) continue;
    for (const k of HISTORY_KEYS) {
      const v = cv[k];
      if (isRecordArray(v)) {
        out.push({ prefix: `${ck}/`, records: v });
        break;
      }
    }
  }
  return out;
}

function fmtNum(v: number): string {
  if (Number.isInteger(v) && Math.abs(v) < 1e9) return String(v);
  return Number(v.toPrecision(3)).toString();
}

function summarizeScalars(o: Record<string, unknown>, skip: Set<string>): string | undefined {
  const parts: string[] = [];
  const timing: string[] = [];
  for (const [k, v] of Object.entries(o)) {
    if (skip.has(k) || typeof v !== "number" || !Number.isFinite(v)) continue;
    const item = `${k}=${fmtNum(v)}`;
    if (/elapsed|time|sec/i.test(k)) timing.push(item);
    else if (parts.length < 3) parts.push(item);
  }
  if (!parts.length && timing.length) parts.push(timing[0] as string);
  return parts.length ? parts.join(", ") : undefined;
}

function collectGates(
  state: ParserState,
  node: unknown,
  path: string[],
  suite: string | undefined,
  depth: number,
  rows: TableBlock["rows"],
): void {
  if (depth > 4 || !isRecord(node)) return;
  let passKey: string | undefined;
  for (const k of PASS_KEYS) {
    if (typeof node[k] === "boolean") {
      passKey = k;
      break;
    }
  }
  if (passKey && path.length) {
    const name = path[path.length - 1] as string;
    const status: GateItem["status"] = node[passKey] === true ? "pass" : "fail";
    const value = summarizeScalars(node, new Set(PASS_KEYS));
    const g: Omit<GateItem, "id"> = { name, status };
    if (suite) g.suite = suite;
    if (value) g.value = value;
    upsertGate(state, { ...g, id: path.join("/") });
    const row: Record<string, string | number | boolean | null> = { check: path.join("/"), passed: status === "pass" };
    const el = toFiniteNumber(node.elapsed_sec);
    if (el !== undefined) row.elapsed_sec = el;
    if (value) row.summary = value;
    rows.push(row);
    return; // do not descend into a leaf check
  }
  for (const [k, v] of Object.entries(node)) {
    if (isRecord(v)) collectGates(state, v, [...path, k], suite, depth + 1, rows);
  }
}

export function ingestJsonDocument(state: ParserState, doc: unknown): void {
  state.heuristicLines++;
  if (Array.isArray(doc)) {
    if (isRecordArray(doc)) {
      doc.forEach((r, i) => ingestRecord(state, r, { fallbackX: i + 1 }));
    } else if (doc.every((v) => typeof v === "number")) {
      doc.forEach((v, i) => {
        if (typeof v === "number") addPoint(state, "value", i + 1, v);
      });
    }
    return;
  }
  if (!isRecord(doc)) return;

  // Colab status?
  if (typeof doc.state === "string" && ("session" in doc || "gpu_util" in doc || "log_tail" in doc)) {
    ingestColabStatus(state, doc, state.kind === "colab_status");
    return;
  }

  // run / best / total metadata
  for (const k of RUN_KEYS) {
    const v = doc[k];
    if (typeof v === "string" && v) {
      if (!state.meta.run) state.meta.run = v;
      break;
    }
  }
  for (const k of BEST_KEYS) {
    const n = toFiniteNumber(doc[k]);
    if (n !== undefined && typeof doc[k] === "number") {
      state.meta.bestStep = n;
      break;
    }
  }
  for (const k of TOTAL_KEYS) {
    const v = doc[k];
    if (typeof v === "number" && Number.isFinite(v) && v > 0) {
      state.meta.totalSteps = v;
      break;
    }
  }

  const histories = findHistories(doc);
  let anySeries = false;
  for (const h of histories) {
    h.records.forEach((r, i) => {
      if (ingestRecord(state, r, { fallbackX: i + 1, prefix: h.prefix })) anySeries = true;
    });
  }
  if (!histories.length) {
    // columnar form: {"epoch":[...], "loss":[...]}
    const cols = Object.entries(doc).filter(
      ([, v]) => Array.isArray(v) && v.length >= 2 && v.every((e) => typeof e === "number" || e === null),
    ) as Array<[string, Array<number | null>]>;
    if (cols.length) {
      const stepCol = STEP_PRIORITY.map((k) => cols.find(([ck]) => ck === k)).find((c) => c !== undefined);
      for (const [ck, arr] of cols) {
        if (stepCol && stepCol[0] === ck) continue;
        arr.forEach((v, i) => {
          if (typeof v !== "number") return;
          const sx = stepCol ? stepCol[1][i] : undefined;
          addPoint(state, ck, typeof sx === "number" ? sx : i + 1, v);
          anySeries = true;
        });
      }
      if (stepCol) state.meta.xKey = stepCol[0];
    }
  }
  if (state.series && state.maxX > 0 && !state.meta.xKey) state.meta.xKey = "step";

  // pass/fail checks
  const suite = typeof doc.suite === "string" ? doc.suite : undefined;
  const checkRows: TableBlock["rows"] = [];
  for (const gk of ["gates", "checks"] as const) {
    const arr = doc[gk];
    if (Array.isArray(arr)) {
      for (const g of arr) {
        if (isRecord(g)) {
          const d = normalizeGate(g);
          if (d) upsertGate(state, d);
        }
      }
    }
  }
  for (const [k, v] of Object.entries(doc)) {
    if (isRecord(v) && !HISTORY_KEYS.includes(k)) collectGates(state, v, [k], suite, 0, checkRows);
  }
  if (typeof doc.all_passed === "boolean") {
    upsertGate(state, { id: "all_passed", name: "all_passed", suite, status: doc.all_passed ? "pass" : "fail" });
    if (suite === undefined) {
      const g = state.gates.find((x) => x.id === "all_passed");
      if (g) delete g.suite;
    }
  }
  if (checkRows.length) {
    upsertTable(state, {
      title: "checks",
      columns: ["check", "passed", "elapsed_sec", "summary"].filter((c) => checkRows.some((r) => c in r)),
      rows: checkRows,
    });
  }

  // top-level scalars -> summary table
  const scalarRows: TableBlock["rows"] = [];
  for (const [k, v] of Object.entries(doc)) {
    if (typeof v === "number" || typeof v === "string" || typeof v === "boolean") {
      scalarRows.push({ key: k, value: typeof v === "number" && !Number.isFinite(v) ? null : v });
    }
  }
  if (scalarRows.length && (anySeries || state.gates.length === 0 || scalarRows.length <= 30)) {
    upsertTable(state, { title: "summary", columns: ["key", "value"], rows: scalarRows.slice(0, 200) });
  }
  if (!anySeries && state.gates.length === 0) {
    // generic nested JSON: flatten numeric leaves into one table
    const flat: TableBlock["rows"] = [];
    const walk = (n: unknown, p: string, d: number): void => {
      if (flat.length >= 300 || d > 5) return;
      if (typeof n === "number") flat.push({ path: p, value: Number.isFinite(n) ? n : null });
      else if (isRecord(n)) for (const [k, v] of Object.entries(n)) walk(v, p ? `${p}.${k}` : k, d + 1);
    };
    walk(doc, "", 0);
    if (flat.length) upsertTable(state, { title: "values", columns: ["path", "value"], rows: flat });
  }
  if (typeof doc.error === "string" && doc.error) pushEvent(state, "error", doc.error);
}
