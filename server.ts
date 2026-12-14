// Log Lens backend: resolves the thread's environment host, discovers sources
// there through the host entry, and serves compact snapshots to the panel,
// agents, and the `bb log-lens` command.
//
// stdout is never used; diagnostics go through bb.log.
import * as path from "node:path";
import { defineCli, defineRpcContract, PluginCliError, type BbPluginApi } from "@get-bb/plugin-sdk";
import { z } from "zod";
import { hostContract, SOURCE_KINDS } from "./src/contract.ts";
import { buildSummaryText } from "./src/core/parser/index.ts";
import { downsampleSnapshot } from "./src/core/parser/facet.ts";
import type {
  DiscoveredSource,
  ParsedSnapshot,
  SourceKind,
} from "./src/core/types.ts";

const MAX_COMPARE = 6;
const MAX_POINTS = 240;
const SCOPE_TTL_MS = 30_000;

interface Scope {
  hostId: string;
  workspace: string;
  environmentId: string | null;
  at: number;
}

const snapshotSchema = z.custom<ParsedSnapshot>();
const sourceSchema = z.custom<DiscoveredSource>();

export const rpcContract = defineRpcContract({
  log_lens_discover: {
    input: z.object({
      threadId: z.string().min(1),
      workspace: z.string().optional(),
      extraRoots: z.array(z.string()).max(16).optional(),
    }),
    output: z.object({
      hostId: z.string(),
      workspace: z.string(),
      sources: z.array(sourceSchema),
    }),
  },
  log_lens_poll: {
    input: z.object({
      threadId: z.string().min(1),
      path: z.string().min(1),
      kind: z.enum(SOURCE_KINDS).optional(),
      statusPath: z.string().nullable().optional(),
      cursor: z.number().nonnegative().optional(),
    }),
    output: z.object({ snapshot: snapshotSchema, rev: z.string() }),
  },
  log_lens_artifact: {
    input: z.object({
      threadId: z.string().min(1),
      path: z.string().min(1),
    }),
    output: z.object({
      ok: z.boolean(),
      mime: z.string().optional(),
      dataUrl: z.string().optional(),
      sizeBytes: z.number().optional(),
      error: z.string().optional(),
    }),
  },
});


/** Snapshots cross the wire; keep the panel's poll cheap and bounded. */
function compactSnapshot(snapshot: ParsedSnapshot): ParsedSnapshot {
  const trimmed: ParsedSnapshot = {
    ...snapshot,
    events: snapshot.events.slice(-300),
    rawTail: snapshot.rawTail.slice(-300),
    gates: snapshot.gates.slice(-200),
    tables: snapshot.tables.slice(-50),
    artifacts: snapshot.artifacts.slice(-50),
  };
  return downsampleSnapshot(trimmed, MAX_POINTS);
}

export default async function plugin(bb: BbPluginApi) {
  bb.log.info("loaded");

  const settings = bb.settings.define({
    extraRoots: {
      type: "string",
      label: "Extra source roots",
      description:
        "Optional delimiter-separated project or Drive roots scanned beside the thread workspace.",
      default: "",
    },
  });
  const { extraRoots } = await settings.get();

  const host = bb.hosts.experimental_client({ contract: hostContract });
  const scopeCache = new Map<string, Scope>();

  function configuredExtraRoots(): string[] {
    const raw = typeof extraRoots === "string" ? extraRoots.trim() : "";
    if (raw === "") return [];
    return raw
      .split(/[:;]/)
      .map((entry) => entry.trim())
      .filter((entry) => entry !== "")
      .slice(0, 16);
  }

  async function primaryScope(): Promise<Scope> {
    const config = await bb.sdk.system.config();
    const hostId = config.primaryHostId;
    if (hostId === null) {
      throw new Error(
        "bb has no primary host yet. Open Log Lens from a thread with a workspace.",
      );
    }
    return {
      hostId,
      workspace: process.cwd(),
      environmentId: null,
      at: Date.now(),
    };
  }

  /** The thread's environment decides which machine reads the files and where. */
  async function threadScope(threadId: string | undefined): Promise<Scope> {
    if (threadId === undefined || threadId === "") return await primaryScope();
    const cached = scopeCache.get(threadId);
    if (cached && Date.now() - cached.at < SCOPE_TTL_MS) return cached;
    try {
      const thread = await bb.sdk.threads.get({ threadId });
      const environmentIds = [
        ...(thread.environmentId === null ? [] : [thread.environmentId]),
        ...thread.workEnvironmentIds,
      ];
      for (const environmentId of environmentIds) {
        const environment = await bb.sdk.environments.get({ environmentId });
        if (environment.status !== "ready" || environment.path === null) continue;
        const scope: Scope = {
          hostId: environment.hostId,
          workspace: environment.path,
          environmentId,
          at: Date.now(),
        };
        scopeCache.set(threadId, scope);
        return scope;
      }
      throw new Error(
        "This thread has no ready environment yet. Start a turn (or open a thread with a workspace), then retry.",
      );
    } catch (error) {
      scopeCache.delete(threadId);
      throw error;
    }
  }

  function scopeFor(threadId: string | undefined, workspace?: string): Promise<Scope> {
    return threadScope(threadId).then((scope) =>
      workspace === undefined || workspace.trim() === ""
        ? scope
        : { ...scope, workspace, at: Date.now() },
    );
  }

  async function discover(
    scope: Scope,
    extra: string[] = [],
  ): Promise<{ workspace: string; sources: DiscoveredSource[] }> {
    const result = await host.call(
      "discover",
      {
        workspace: scope.workspace,
        extraRoots: [...configuredExtraRoots(), ...extra].slice(0, 16),
      },
      { hostId: scope.hostId, timeoutMs: 20_000 },
    );
    return {
      workspace: result.workspace,
      sources: (result.sources as DiscoveredSource[]).slice(0, 200),
    };
  }

  function resolveInWorkspace(scope: Scope, sourcePath: string): string {
    return path.isAbsolute(sourcePath) ? sourcePath : path.resolve(scope.workspace, sourcePath);
  }

  async function pollSnapshot(
    scope: Scope,
    source: { path: string; kind?: SourceKind; statusPath?: string | null; cursor?: number },
  ): Promise<{ snapshot: ParsedSnapshot; rev: string }> {
    const result = await host.call(
      "readSource",
      {
        path: resolveInWorkspace(scope, source.path),
        kind: source.kind,
        statusPath: source.statusPath ?? undefined,
        cursor: source.cursor,
      },
      { hostId: scope.hostId, timeoutMs: 30_000 },
    );
    return {
      snapshot: compactSnapshot(result.snapshot as ParsedSnapshot),
      rev: result.rev,
    };
  }

  // ---------------------------------------------------------------------
  // Panel RPC
  // ---------------------------------------------------------------------

  bb.rpc.register(rpcContract, {
    async log_lens_discover({ threadId, workspace, extraRoots: extra }) {
      const scope = await scopeFor(threadId, workspace);
      const discovered = await discover(scope, extra);
      return {
        hostId: scope.hostId,
        workspace: discovered.workspace,
        sources: discovered.sources,
      };
    },

    async log_lens_poll({ threadId, path, kind, statusPath, cursor }) {
      const scope = await scopeFor(threadId);
      return await pollSnapshot(scope, { path, kind, statusPath, cursor });
    },

    async log_lens_artifact({ threadId, path }) {
      const scope = await scopeFor(threadId);
      const result = await host.call(
        "readArtifact",
        { path: resolveInWorkspace(scope, path), maxBytes: 8 * 1024 * 1024 },
        { hostId: scope.hostId, timeoutMs: 30_000 },
      );
      if (!result.ok || result.base64 === undefined || result.mime === undefined) {
        return {
          ok: false,
          ...(result.sizeBytes === undefined ? {} : { sizeBytes: result.sizeBytes }),
          error: result.error ?? "could not read artifact",
        };
      }
      return {
        ok: true,
        mime: result.mime,
        ...(result.sizeBytes === undefined ? {} : { sizeBytes: result.sizeBytes }),
        dataUrl: `data:${result.mime};base64,${result.base64}`,
      };
    },
  });

  // ---------------------------------------------------------------------
  // Agent tools
  // ---------------------------------------------------------------------

  function formatSources(sources: DiscoveredSource[], workspace: string): string {
    if (sources.length === 0) {
      return `No Log Lens sources under ${workspace}. Looked for *.log, *.agvlog, *.jsonl, *.live.json, *_results.json, and Colab task sessions.`;
    }
    const lines = [`Log Lens sources under ${workspace}:`];
    for (const source of sources.slice(0, 20)) {
      const age = Math.max(0, Math.round((Date.now() - source.mtimeMs) / 1000));
      lines.push(
        `- ${source.label} [${source.kind}] ${(source.sizeBytes / 1024).toFixed(1)} KiB, ${age}s ago${source.state ? `, ${source.state}` : ""}`,
      );
      lines.push(`  ${source.path}`);
    }
    if (sources.length > 20) lines.push(`… ${sources.length - 20} more`);
    return lines.join("\n");
  }

  bb.agents.registerTool({
    name: "log_lens_sources",
    description:
      "List recent training logs, experiment JSON snapshots, and Colab task logs in the thread's workspace. Use before log_lens_summary when you do not know the path.",
    instructions:
      "Log Lens reads training logs and experiment snapshots without loading them into context. Prefer log_lens_sources + log_lens_summary over reading a large log file.",
    presentation: {
      label: { pending: "Scanning Log Lens sources", completed: "Scanned Log Lens sources" },
      icon: { glyph: "Activity" },
    },
    parameters: z.object({
      workspace: z.string().optional().describe("Override the thread workspace root."),
      limit: z.number().int().min(1).max(50).optional(),
    }),
    async execute({ workspace, limit }, { threadId }) {
      const scope = await scopeFor(threadId, workspace);
      const discovered = await discover(scope);
      const sources = discovered.sources.slice(0, limit ?? 20);
      return formatSources(sources, discovered.workspace);
    },
  });

  bb.agents.registerTool({
    name: "log_lens_summary",
    description:
      "Summarize a training log or experiment snapshot: latest metrics, trends, targets, verification gates, tables, and warnings. Omitting path uses the most recently modified source.",
    instructions:
      "Call log_lens_summary to answer questions about training progress, metric trends, or verification gates. It returns a bounded text summary; use log_lens_sources first if the workspace holds several runs.",
    presentation: {
      label: { pending: "Reading Log Lens snapshot", completed: "Read Log Lens snapshot" },
      icon: { glyph: "Activity" },
    },
    parameters: z.object({
      path: z.string().optional().describe("Absolute path to a source; defaults to the newest."),
      workspace: z.string().optional().describe("Override the thread workspace root."),
    }),
    async execute({ path, workspace }, { threadId }) {
      const scope = await scopeFor(threadId, workspace);
      let source: { path: string; kind?: SourceKind; statusPath?: string | null } | null;
      if (path === undefined || path === "") {
        const discovered = await discover(scope);
        const latest = discovered.sources[0];
        source =
          latest === undefined
            ? null
            : { path: latest.path, kind: latest.kind, statusPath: latest.siblingStatusPath };
        if (source === null) return formatSources(discovered.sources, discovered.workspace);
      } else {
        source = { path };
      }
      const { snapshot } = await pollSnapshot(scope, source);
      return buildSummaryText(snapshot);
    },
  });

  // ---------------------------------------------------------------------
  // CLI
  // ---------------------------------------------------------------------

  bb.cli.register(
    defineCli({
      name: "log-lens",
      summary: "Inspect training logs and experiment dashboards",
      commands: {
        sources: {
          summary: "List recent Log Lens sources in the thread workspace",
          options: {
            workspace: {
              type: "string",
              description: "Override the workspace root",
            },
            json: { type: "boolean", description: "Emit machine-readable JSON" },
          },
          async run(input, ctx) {
            const requested = typeof input.options.workspace === "string" ? input.options.workspace : undefined;
            const workspace = requested ?? (ctx.threadId === undefined ? ctx.cwd : undefined);
            const scope = await scopeFor(ctx.threadId, workspace);
            const discovered = await discover(scope, configuredExtraRoots());
            return {
              exitCode: 0,
              stdout: input.options.json
                ? JSON.stringify(discovered)
                : formatSources(discovered.sources, discovered.workspace),
            };
          },
        },
        summary: {
          summary: "Summarize a source (defaults to the newest)",
          positionals: [
            {
              name: "path",
              description: "Absolute path to a log or snapshot",
              required: false,
            },
          ],
          options: {
            workspace: {
              type: "string",
              description: "Override the workspace root",
            },
            json: { type: "boolean", description: "Emit the full snapshot as JSON" },
          },
          async run(input, ctx) {
            const requested = typeof input.options.workspace === "string" ? input.options.workspace : undefined;
            const workspace = requested ?? (ctx.threadId === undefined ? ctx.cwd : undefined);
            const scope = await scopeFor(ctx.threadId, workspace);
            const rawPath = input.positionals.path;
            const sourcePath = typeof rawPath === "string" ? rawPath : rawPath?.[0];
            let source: { path: string; kind?: SourceKind; statusPath?: string | null } | null;
            if (sourcePath === undefined) {
              const discovered = await discover(scope, configuredExtraRoots());
              const latest = discovered.sources[0];
              source =
                latest === undefined
                  ? null
                  : { path: latest.path, kind: latest.kind, statusPath: latest.siblingStatusPath };
            } else {
              source = { path: sourcePath };
            }
            if (source === null) {
              throw new PluginCliError("No Log Lens sources found", {
                code: "no_sources",
                hint: `Run "bb log-lens sources" to see the scanned roots.`,
              });
            }
            const { snapshot } = await pollSnapshot(scope, source);
            return {
              exitCode: 0,
              stdout: input.options.json
                ? JSON.stringify(snapshot)
                : buildSummaryText(snapshot),
            };
          },
        },
      },
    }),
  );

  bb.onDispose(() => {
    scopeCache.clear();
    bb.log.info("disposed");
  });
}
