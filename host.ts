// Log Lens host entry: the only part that touches the filesystem.
//
// Runs on the environment's host daemon, so paths resolve against the machine
// that owns the workspace, not the bb server. Parser state lives here between
// polls, which makes live tailing incremental and 0-token.
import * as fs from "node:fs";
import * as path from "node:path";
import { experimental_defineHostEntry } from "@get-bb/plugin-sdk";
import { hostContract } from "./src/contract.ts";
import { discoverSources } from "./src/core/discovery.ts";
import { SourceTailer } from "./src/core/tailer.ts";
import type { ParsedSnapshot, SourceKind } from "./src/core/types.ts";

const MAX_TAILERS = 32;
const MAX_ARTIFACT_BYTES = 16 * 1024 * 1024;

const MIME_BY_EXT: Record<string, string> = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  gif: "image/gif",
  webp: "image/webp",
  svg: "image/svg+xml",
  bmp: "image/bmp",
  pdf: "application/pdf",
  json: "application/json",
  csv: "text/csv",
  txt: "text/plain",
  log: "text/plain",
};

interface TailerEntry {
  tailer: SourceTailer;
  at: number;
}

const tailers = new Map<string, TailerEntry>();

/** One tailer per source path, LRU-bounded so a long-lived worker stays small. */
function getTailer(input: {
  path: string;
  kind?: SourceKind;
  statusPath?: string | null;
}): SourceTailer {
  const key = input.path;
  const now = Date.now();
  const existing = tailers.get(key);
  if (existing) {
    existing.at = now;
    return existing.tailer;
  }
  const tailer = new SourceTailer(input.path, {
    kind: input.kind,
    statusPath: input.statusPath,
  });
  tailers.delete(key);
  tailers.set(key, { tailer, at: now });
  while (tailers.size > MAX_TAILERS) {
    const oldest = tailers.keys().next().value;
    if (oldest === undefined) break;
    tailers.delete(oldest);
  }
  return tailer;
}

function mimeFor(file: string): string {
  const ext = path.extname(file).slice(1).toLowerCase();
  return MIME_BY_EXT[ext] ?? "application/octet-stream";
}

export default experimental_defineHostEntry({
  contract: hostContract,
  handlers: {
    discover({ workspace, extraRoots, maxFiles }) {
      const sources = discoverSources({
        workspace,
        extraRoots,
        maxFiles,
      });
      return { workspace, sources };
    },

    readSource({ path: sourcePath, kind, statusPath, cursor, maxBytes }) {
      try {
        const tailer = getTailer({ path: sourcePath, kind, statusPath });
        const snapshot: ParsedSnapshot = tailer.pollSync({ cursor, maxBytes });
        // Parser maps use null prototypes; the host transport needs plain JSON.
        const plainSnapshot = JSON.parse(JSON.stringify(snapshot)) as ParsedSnapshot;
        let rev = "";
        try {
          const st = fs.statSync(sourcePath);
          rev = `${st.mtimeMs}:${st.size}`;
        } catch {
          rev = "missing";
        }
        return { snapshot: plainSnapshot, rev };
      } catch (error) {
        const detail =
          error instanceof Error ? `${error.name}: ${error.message}` : Object.prototype.toString.call(error);
        throw new Error(`Log Lens host read failed: ${detail}`);
      }
    },

    readArtifact({ path: artifactPath, maxBytes }) {
      const limit = Math.min(maxBytes ?? MAX_ARTIFACT_BYTES, MAX_ARTIFACT_BYTES);
      try {
        const st = fs.statSync(artifactPath);
        if (!st.isFile()) {
          return { ok: false, error: "not a regular file" };
        }
        if (st.size > limit) {
          return {
            ok: false,
            sizeBytes: st.size,
            error: `artifact is ${st.size} bytes, over the ${limit} byte limit`,
          };
        }
        return {
          ok: true,
          mime: mimeFor(artifactPath),
          base64: fs.readFileSync(artifactPath).toString("base64"),
          sizeBytes: st.size,
        };
      } catch (error) {
        return {
          ok: false,
          error: error instanceof Error ? error.message : String(error),
        };
      }
    },
  },

  dispose() {
    for (const { tailer } of tailers.values()) tailer.close();
    tailers.clear();
  },
});
