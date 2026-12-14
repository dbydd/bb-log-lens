// Node-side incremental source reader. Browser code must NOT import this file.
import * as fs from "node:fs";
import * as path from "node:path";
import type { ColabStatus, LogEvent, ParsedSnapshot, SourceKind } from "./types.ts";
import { createParserState, detectSourceKind, feedLines, isJsonDocKind, parseColabStatus, parseDocument, safeJsonParse } from "./parser/index.ts";
import type { ParserState } from "./parser/index.ts";

export interface TailerOptions {
  kind?: SourceKind;
  /** Explicit Colab status JSON to pair with a log. `null` disables auto-pairing. */
  statusPath?: string | null;
  /** On the first read of a very large log only the trailing window is parsed. Default 16 MiB. */
  initialMaxBytes?: number;
}

export interface PollOptions {
  /** `0` forces a reset + full re-read; any other value is ignored (snapshots are cumulative). */
  cursor?: number;
  /** Max bytes consumed in this poll (default 4 MiB). */
  maxBytes?: number;
}

const DEFAULT_MAX_BYTES = 4 * 1024 * 1024;
const DEFAULT_INITIAL_WINDOW = 16 * 1024 * 1024;
const MAX_JSON_BYTES = 64 * 1024 * 1024;
const MAX_PARTIAL_CHARS = 256 * 1024;

export class SourceTailer {
  readonly sourcePath: string;
  readonly kind: SourceKind;
  /** Bytes consumed so far (including a buffered incomplete trailing line). */
  cursor = 0;
  /** Whether the last poll consumed new data (or reloaded the JSON document). */
  changed = false;

  private explicitStatus: string | null | undefined;
  private initialWindow: number;
  private state: ParserState;
  private decoder: TextDecoder;
  private partial = "";
  private started = false;
  private ino = -1;
  private jsonMtime = -1;
  private jsonSize = -1;
  private snap: ParsedSnapshot | undefined;
  private colab: ColabStatus | undefined;
  private colabKey = "";
  private colabDirty = false;

  constructor(sourcePath: string, opts: TailerOptions = {}) {
    this.sourcePath = path.resolve(sourcePath);
    this.kind = opts.kind ?? detectSourceKind(this.sourcePath);
    this.explicitStatus = opts.statusPath;
    this.initialWindow = opts.initialMaxBytes ?? DEFAULT_INITIAL_WINDOW;
    this.state = createParserState({ sourcePath: this.sourcePath, kind: this.kind });
    this.decoder = new TextDecoder("utf-8");
  }

  /** The sibling status file this tailer pairs with (if any). */
  get statusPath(): string | undefined {
    return this.resolveStatusPath();
  }

  get lastSnapshot(): ParsedSnapshot | undefined {
    return this.snap;
  }

  reset(truncated = false): void {
    this.state = createParserState({ sourcePath: this.sourcePath, kind: this.kind });
    this.state.truncated = truncated;
    this.decoder = new TextDecoder("utf-8");
    this.partial = "";
    this.cursor = 0;
    this.started = false;
    this.ino = -1;
    this.jsonMtime = -1;
    this.jsonSize = -1;
    this.snap = undefined;
    this.colabKey = "";
  }

  close(): void {
    this.snap = undefined;
  }

  async poll(opts: PollOptions = {}): Promise<ParsedSnapshot> {
    return this.pollSync(opts);
  }

  pollSync(opts: PollOptions = {}): ParsedSnapshot {
    if (opts.cursor === 0 && this.started) this.reset(false);
    this.changed = false;
    let st: fs.Stats;
    try {
      st = fs.statSync(this.sourcePath);
    } catch (e) {
      return this.errorSnapshot(`cannot read source: ${e instanceof Error ? e.message : String(e)}`);
    }
    if (!st.isFile()) return this.errorSnapshot("source is not a regular file");
    try {
      if (isJsonDocKind(this.kind)) return this.pollJson(st);
      return this.pollLines(st, Math.max(1, opts.maxBytes ?? DEFAULT_MAX_BYTES));
    } catch (e) {
      return this.errorSnapshot(`read failed: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  // ---- internals ---------------------------------------------------------

  private errorSnapshot(message: string): ParsedSnapshot {
    const base: ParsedSnapshot =
      this.snap ?? feedLines(createParserState({ sourcePath: this.sourcePath, kind: this.kind }), []);
    const ev: LogEvent = { line: base.parseStats.totalLines, level: "error", text: message };
    const last = base.events[base.events.length - 1];
    const events = last && last.text === message ? base.events : [...base.events, ev];
    return { ...base, events };
  }

  private resolveStatusPath(): string | undefined {
    if (this.kind === "colab_status") return undefined;
    if (this.explicitStatus === null) return undefined;
    if (typeof this.explicitStatus === "string") return path.resolve(this.explicitStatus);
    const base = path.basename(this.sourcePath);
    if (!/^job_.+\.log$/.test(base)) return undefined;
    const cand = path.join(path.dirname(this.sourcePath), "colab_job_status.json");
    return fs.existsSync(cand) ? cand : undefined;
  }

  private refreshColab(): void {
    const sp = this.resolveStatusPath();
    if (!sp) {
      if (this.colab) {
        this.colab = undefined;
        this.colabDirty = true;
      }
      return;
    }
    try {
      const st = fs.statSync(sp);
      const key = `${sp}:${st.mtimeMs}:${st.size}`;
      if (key === this.colabKey) return;
      const doc = safeJsonParse(fs.readFileSync(sp, "utf8"));
      const parsed = parseColabStatus(doc);
      this.colabKey = key;
      if (!parsed) return;
      // Only pair when the status belongs to this job log.
      const m = /^job_(.+)\.log$/.exec(path.basename(this.sourcePath));
      if (m && parsed.session && m[1] && parsed.session !== m[1] && typeof this.explicitStatus !== "string") {
        this.colab = undefined;
        return;
      }
      this.colab = parsed;
      this.colabDirty = true;
    } catch {
      // status file mid-write or vanished: keep the previous reading
    }
  }

  private pollJson(st: fs.Stats): ParsedSnapshot {
    if (this.snap && st.mtimeMs === this.jsonMtime && st.size === this.jsonSize) return this.snap;
    if (st.size > MAX_JSON_BYTES) return this.errorSnapshot(`JSON file too large (${st.size} bytes)`);
    const text = fs.readFileSync(this.sourcePath, "utf8");
    if (this.snap && safeJsonParse(text) === undefined) {
      // Writer is probably mid-flight; keep the last good snapshot.
      return this.errorSnapshot("JSON currently unparsable (partial write?); showing last good state");
    }
    this.snap = parseDocument(text, { sourcePath: this.sourcePath, fileSize: st.size, initialCursor: 0 });
    this.started = true;
    this.jsonMtime = st.mtimeMs;
    this.jsonSize = st.size;
    this.cursor = this.snap.cursor;
    this.changed = true;
    return this.snap;
  }

  private pollLines(st: fs.Stats, maxBytes: number): ParsedSnapshot {
    this.refreshColab();
    let skipFirstPartialLine = false;
    if (this.started && (st.size < this.cursor || (this.ino !== -1 && st.ino !== this.ino))) {
      this.reset(true);
    }
    if (!this.started) {
      this.started = true;
      this.ino = st.ino;
      if (st.size > this.initialWindow) {
        this.cursor = st.size - this.initialWindow;
        this.state.truncated = true;
        skipFirstPartialLine = true;
      }
    }
    const end = Math.min(st.size, this.cursor + maxBytes);
    const want = end - this.cursor;
    let lines: string[] = [];
    if (want > 0) {
      const fd = fs.openSync(this.sourcePath, "r");
      try {
        const chunk = 1024 * 1024;
        const buf = Buffer.allocUnsafe(Math.min(chunk, want));
        let pos = this.cursor;
        let text = "";
        while (pos < end) {
          const n = fs.readSync(fd, buf, 0, Math.min(buf.length, end - pos), pos);
          if (n <= 0) break;
          text += this.decoder.decode(buf.subarray(0, n), { stream: true });
          pos += n;
        }
        const consumed = pos - this.cursor;
        this.cursor = pos;
        if (consumed > 0) this.changed = true;
        let combined = this.partial + text;
        if (skipFirstPartialLine) {
          const nl = combined.indexOf("\n");
          combined = nl >= 0 ? combined.slice(nl + 1) : "";
        }
        const parts = combined.split("\n");
        this.partial = parts.pop() ?? "";
        lines = parts;
        if (this.partial.length > MAX_PARTIAL_CHARS) {
          lines.push(this.partial);
          this.partial = "";
        }
      } finally {
        fs.closeSync(fd);
      }
    }
    if (!this.changed && !this.colabDirty && this.snap) return this.snap;
    this.colabDirty = false;
    this.state.cursor = this.cursor;
    this.state.fileSize = st.size;
    this.snap = feedLines(this.state, lines, this.colab);
    if (this.colab !== undefined || lines.length) this.changed = this.changed || lines.length > 0;
    return this.snap;
  }
}
