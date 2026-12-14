// Fast, bounded-depth discovery of Log Lens sources. Node-only.
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { DiscoveredSource, SourceKind } from "./types.ts";
import { detectSourceKind } from "./parser/index.ts";

export interface DiscoverOptions {
  workspace?: string;
  maxFiles?: number;
  /** External project or Drive roots scanned alongside the workspace. */
  extraRoots?: string[];
  /** Soft wall-clock budget for the whole scan (default 2500 ms). */
  budgetMs?: number;
}

const WORKSPACE_ENVS = ["LOG_LENS_WORKSPACE", "AGY_WORKSPACE", "AGY_WORKSPACE_ROOT", "WORKSPACE_ROOT"];
const SKIP_DIRS = new Set(["node_modules", "__pycache__", "site-packages", "dist", "build", "checkpoints", "ckpt"]);
const SKIP_FILES = new Set([
  "package.json",
  "package-lock.json",
  "tsconfig.json",
  "plugin.json",
  "manifest.json",
  "plugins.json",
  "settings.json",
  "pyproject.json",
  "components.json",
  "composer.json",
]);
const MAX_JSON_BYTES = 64 * 1024 * 1024;
const MAX_DEPTH = 5;

function expandHome(p: string): string {
  if (p === "~") return os.homedir();
  if (p.startsWith("~/")) return path.join(os.homedir(), p.slice(2));
  return p;
}

function isDir(p: string): boolean {
  try {
    return fs.statSync(p).isDirectory();
  } catch {
    return false;
  }
}

export function resolveWorkspaceRoot(explicit?: string): string {
  if (explicit && explicit.trim()) {
    const p = path.resolve(expandHome(explicit.trim()));
    if (isDir(p)) return p;
  }
  for (const k of WORKSPACE_ENVS) {
    const v = process.env[k];
    if (v && v.trim()) {
      const p = path.resolve(expandHome(v.trim()));
      if (isDir(p)) return p;
    }
  }
  const cwd = process.cwd();
  const strong = ["artifacts", path.join("cache", "colab_tasks"), "measured", "runs"];
  const weak = [".agents", ".git", "AGENTS.md", "pyproject.toml", "package.json"];
  let dir = cwd;
  let weakHit: string | undefined;
  for (let i = 0; i < 6; i++) {
    if (strong.some((m) => fs.existsSync(path.join(dir, m)))) return dir;
    if (!weakHit && weak.some((m) => fs.existsSync(path.join(dir, m)))) weakHit = dir;
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  return weakHit ?? cwd;
}

interface ScanRoot {
  dir: string;
  depth: number;
  dataDir: boolean;
}

function subdirs(dir: string): string[] {
  try {
    return fs
      .readdirSync(dir, { withFileTypes: true })
      .filter((e) => (e.isDirectory() || e.isSymbolicLink()) && !e.name.startsWith(".") && isDir(path.join(dir, e.name)))
      .map((e) => path.join(dir, e.name));
  } catch {
    return [];
  }
}

function projectRoots(base: string, out: ScanRoot[]): void {
  out.push({ dir: path.join(base, "cache", "colab_tasks"), depth: MAX_DEPTH, dataDir: true });
  out.push({ dir: path.join(base, "cache"), depth: 2, dataDir: false });
  out.push({ dir: path.join(base, "measured"), depth: MAX_DEPTH, dataDir: true });
  out.push({ dir: path.join(base, "runs"), depth: MAX_DEPTH, dataDir: true });
  const artifacts = path.join(base, "artifacts");
  if (isDir(artifacts)) {
    for (const proj of subdirs(artifacts)) {
      out.push({ dir: path.join(proj, "measured"), depth: MAX_DEPTH, dataDir: true });
      out.push({ dir: path.join(proj, "runs"), depth: MAX_DEPTH, dataDir: true });
      out.push({ dir: path.join(proj, "cache", "colab_tasks"), depth: MAX_DEPTH, dataDir: true });
      out.push({ dir: path.join(proj, "cache"), depth: 2, dataDir: false });
      if (path.basename(proj) === "archived") {
        for (const arch of subdirs(proj)) out.push({ dir: path.join(arch, "measured"), depth: 3, dataDir: true });
      }
    }
  }
}

function extraRoots(): string[] {
  const roots: string[] = [];
  const raw = process.env.LOG_LENS_EXTRA_ROOTS;
  if (!raw || !raw.trim()) return roots;
  for (const entry of raw.split(path.delimiter)) {
    const trimmed = entry.trim();
    if (!trimmed) continue;
    const resolved = path.resolve(expandHome(trimmed));
    if (isDir(resolved)) roots.push(resolved);
  }
  return roots;
}

interface RawEntry {
  file: string;
  real: string;
  name: string;
  kind: SourceKind;
  mtimeMs: number;
  sizeBytes: number;
  root: string;
}

function acceptFile(name: string, dataDir: boolean): boolean {
  const n = name.toLowerCase();
  if (n.startsWith(".") || SKIP_FILES.has(n) || n.startsWith("tsconfig")) return false;
  if (n.endsWith(".log") || n.endsWith(".agvlog") || n.endsWith(".jsonl")) return true;
  if (n.endsWith(".json")) {
    if (n === "colab_job_status.json") return true;
    if (dataDir) return !/(^|[_.-])(sha256|config|cfg|manifest|schema|tokenizer|vocab)([_.-]|$)/.test(n);
    return /live|result|metric|status|report|history|summary|verif|pilot|smoke|ablation|bench|diag/.test(n);
  }
  return false;
}

function hashId(s: string): string {
  let h = 5381;
  for (let i = 0; i < s.length; i++) h = ((h << 5) + h + s.charCodeAt(i)) >>> 0;
  return `src-${h.toString(16).padStart(8, "0")}`;
}

function readStatus(p: string): { session?: string; state?: string } | undefined {
  try {
    const st = fs.statSync(p);
    if (st.size > 4 * 1024 * 1024) return undefined;
    const doc: unknown = JSON.parse(fs.readFileSync(p, "utf8"));
    if (typeof doc !== "object" || doc === null) return undefined;
    const o = doc as Record<string, unknown>;
    return {
      session: typeof o.session === "string" ? o.session : undefined,
      state: typeof o.state === "string" ? o.state : undefined,
    };
  } catch {
    return undefined;
  }
}

export function discoverSources(opts: DiscoverOptions = {}): DiscoveredSource[] {
  const workspace = resolveWorkspaceRoot(opts.workspace);
  const maxFiles = Math.max(1, opts.maxFiles ?? 200);
  const deadline = Date.now() + (opts.budgetMs ?? 2500);
  const hardCap = maxFiles * 4;

  const roots: ScanRoot[] = [];
  projectRoots(workspace, roots);
  roots.push({ dir: workspace, depth: 0, dataDir: false });
  const envCache = process.env.COLAB_TASK_CACHE_DIR;
  if (envCache && envCache.trim()) roots.push({ dir: path.resolve(expandHome(envCache.trim())), depth: MAX_DEPTH, dataDir: true });
  const configuredRoots = opts.extraRoots ?? extraRoots();
  for (const d of configuredRoots) {
    const resolved = path.resolve(expandHome(d));
    if (isDir(resolved)) projectRoots(resolved, roots);
  }

  const visitedDirs = new Set<string>();
  const seenFiles = new Set<string>();
  const found: RawEntry[] = [];

  const walk = (dir: string, depth: number, dataDir: boolean, root: string): void => {
    if (found.length >= hardCap || Date.now() > deadline) return;
    let real: string;
    try {
      real = fs.realpathSync(dir);
    } catch {
      return;
    }
    if (visitedDirs.has(real)) return;
    visitedDirs.add(real);
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    const subs: string[] = [];
    for (const e of entries) {
      if (found.length >= hardCap) return;
      const full = path.join(dir, e.name);
      let isD = e.isDirectory();
      let isF = e.isFile();
      if (e.isSymbolicLink()) {
        try {
          const s = fs.statSync(full);
          isD = s.isDirectory();
          isF = s.isFile();
        } catch {
          continue;
        }
      }
      if (isD) {
        if (depth > 0 && !e.name.startsWith(".") && !SKIP_DIRS.has(e.name)) subs.push(full);
      } else if (isF && acceptFile(e.name, dataDir)) {
        try {
          const st = fs.statSync(full);
          const kind = detectSourceKind(e.name);
          if (kind !== "train_log" && kind !== "protocol_jsonl" && st.size > MAX_JSON_BYTES) continue;
          const fr = fs.realpathSync(full);
          if (seenFiles.has(fr)) continue;
          seenFiles.add(fr);
          found.push({ file: full, real: fr, name: e.name, kind, mtimeMs: st.mtimeMs, sizeBytes: st.size, root });
        } catch {
          // vanished
        }
      }
    }
    for (const s of subs) walk(s, depth - 1, dataDir, root);
  };

  for (const r of roots) {
    if (Date.now() > deadline || found.length >= hardCap) break;
    if (isDir(r.dir)) walk(r.dir, r.depth, r.dataDir, workspace);
  }

  // ---- pair colab_job_status.json with job_<session>.log ------------------
  const byDir = new Map<string, { logs: RawEntry[]; status?: RawEntry }>();
  for (const f of found) {
    const dir = path.dirname(f.file);
    const slot = byDir.get(dir) ?? { logs: [] };
    if (f.name === "colab_job_status.json") slot.status = f;
    else if (/^job_.+\.log$/.test(f.name)) slot.logs.push(f);
    byDir.set(dir, slot);
  }
  const pairedStatus = new Set<string>();
  const pairInfo = new Map<string, { statusPath: string; state?: string; mtimeMs: number }>();
  for (const slot of byDir.values()) {
    if (!slot.status || !slot.logs.length) continue;
    const info = readStatus(slot.status.file);
    for (const log of slot.logs) {
      const m = /^job_(.+)\.log$/.exec(log.name);
      const session = m?.[1];
      const ok = !info?.session || info.session === session || slot.logs.length === 1;
      if (!ok) continue;
      pairInfo.set(log.file, { statusPath: slot.status.file, state: info?.state, mtimeMs: slot.status.mtimeMs });
      pairedStatus.add(slot.status.file);
    }
  }

  const out: DiscoveredSource[] = [];
  const rel = (p: string): string => {
    const r = path.relative(workspace, p);
    if (r && !r.startsWith("..") && !path.isAbsolute(r)) return r;
    return path.join(path.basename(path.dirname(p)), path.basename(p));
  };
  for (const f of found) {
    if (f.name === "colab_job_status.json" && pairedStatus.has(f.file)) continue;
    const src: DiscoveredSource = {
      id: hashId(f.real),
      label: rel(f.file),
      path: f.file,
      kind: f.kind,
      mtimeMs: f.mtimeMs,
      sizeBytes: f.sizeBytes,
      workspace,
    };
    const pair = pairInfo.get(f.file);
    if (pair) {
      src.siblingStatusPath = pair.statusPath;
      src.mtimeMs = Math.max(f.mtimeMs, pair.mtimeMs);
      if (pair.state) src.state = pair.state;
      const m = /^job_(.+)\.log$/.exec(f.name);
      src.label = `${m?.[1] ?? f.name}${pair.state ? ` · ${pair.state}` : ""} (${rel(path.dirname(f.file))})`;
    } else if (f.name === "colab_job_status.json") {
      const info = readStatus(f.file);
      if (info?.state) src.state = info.state;
      if (info?.session) {
        const log = path.join(path.dirname(f.file), `job_${info.session}.log`);
        if (fs.existsSync(log)) src.siblingLogPath = log;
        src.label = `${info.session} · ${info.state ?? "status"} (${rel(path.dirname(f.file))})`;
      }
    }
    out.push(src);
  }
  out.sort((a, b) => b.mtimeMs - a.mtimeMs);
  return out.slice(0, maxFiles);
}
