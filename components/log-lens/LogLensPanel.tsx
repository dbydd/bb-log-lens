import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useRpc } from "@get-bb/plugin-sdk/app";
import { toast } from "sonner";
import type { rpcContract } from "@/server";
import { buildSummaryText, computeAnomalyIndices, fmtValue, sparkline } from "@/src/core/parser/index.ts";
import type {
  ColabStatus,
  DiscoveredSource,
  GateItem,
  ParsedSnapshot,
  SeriesData,
  TableBlock,
} from "@/src/core/types.ts";
import { Button } from "@/components/ui/button";
import { Icon } from "@/components/ui/icon";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import {
  buildFacetCharts,
  buildOverlayChart,
  commonMetricKeys,
  type ChartBlock,
} from "./charts";

type View = "charts" | "compare" | "gates" | "tables" | "artifacts" | "logs";
const VIEWS: ReadonlyArray<{ id: View; label: string }> = [
  { id: "charts", label: "Charts" },
  { id: "compare", label: "Compare" },
  { id: "gates", label: "Gates" },
  { id: "tables", label: "Tables" },
  { id: "artifacts", label: "Artifacts" },
  { id: "logs", label: "Logs" },
];
const POLL_MS = 2_000;
const SOURCE_REFRESH_MS = 10_000;
const MAX_COMPARE = 6;

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KiB", "MiB", "GiB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit++;
  }
  return `${value >= 10 || unit === 0 ? Math.round(value) : value.toFixed(1)} ${units[unit]}`;
}

function formatAgo(then: number): string {
  const seconds = Math.max(0, Math.round((Date.now() - then) / 1000));
  if (seconds < 60) return `${seconds}s ago`;
  if (seconds < 3600) return `${Math.round(seconds / 60)}m ago`;
  if (seconds < 86_400) return `${Math.round(seconds / 3600)}h ago`;
  return `${Math.round(seconds / 86_400)}d ago`;
}

function targetText(series: SeriesData): string {
  const target = series.target;
  if (!target) return "";
  if (target.label) return target.label;
  if (target.lt !== undefined) return `< ${fmtValue(target.lt)}`;
  if (target.gt !== undefined) return `> ${fmtValue(target.gt)}`;
  if (target.range) return `${fmtValue(target.range[0])}–${fmtValue(target.range[1])}`;
  return "";
}

function targetReached(series: SeriesData): boolean | undefined {
  const target = series.target;
  const value = series.last;
  if (!target || value === undefined) return undefined;
  if (target.lt !== undefined && value >= target.lt) return false;
  if (target.gt !== undefined && value <= target.gt) return false;
  if (target.range && (value < target.range[0] || value > target.range[1])) return false;
  return true;
}

function statusClasses(status: GateItem["status"]): string {
  if (status === "fail") return "bg-destructive/10 text-destructive";
  if (status === "warn") return "bg-amber-500/15 text-amber-700 dark:text-amber-300";
  return "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300";
}

function Highlighted({ text, query }: { text: string; query: string }) {
  if (query === "") return <>{text}</>;
  const lower = text.toLowerCase();
  const needle = query.toLowerCase();
  const parts: ReactNode[] = [];
  let at = 0;
  while (at < text.length) {
    const found = lower.indexOf(needle, at);
    if (found < 0) {
      parts.push(text.slice(at));
      break;
    }
    if (found > at) parts.push(text.slice(at, found));
    parts.push(
      <mark key={`${found}-${parts.length}`} className="rounded-sm bg-amber-300/60 px-0.5 text-foreground">
        {text.slice(found, found + query.length)}
      </mark>,
    );
    at = found + query.length;
  }
  return <>{parts}</>;
}

function ChartCard({ chart }: { chart: ChartBlock }) {
  return (
    <section className="min-w-0 rounded-lg border border-border bg-card p-3">
      <header className="mb-2 flex items-baseline justify-between gap-2">
        <h3 className="truncate text-sm font-medium">{chart.title}</h3>
        <span className="shrink-0 rounded-full bg-state-hover px-2 py-0.5 text-[10px] uppercase tracking-wide text-muted-foreground">
          {chart.kind}
        </span>
      </header>
      <div
        className="loglens-chart"
        // omp's chart renderer returns a self-contained SVG document fragment.
        dangerouslySetInnerHTML={{ __html: chart.svg }}
      />
    </section>
  );
}

function ColabStrip({ colab }: { colab: ColabStatus }) {
  const items: string[] = [];
  if (colab.state) items.push(colab.state);
  if (colab.gpu_util != null) items.push(`GPU ${colab.gpu_util}%`);
  if (colab.mem_used_mb != null) items.push(`VRAM ${Math.round(colab.mem_used_mb)} MB`);
  if (colab.power_w != null) items.push(`${Math.round(colab.power_w)} W`);
  if (colab.epoch_hint) items.push(colab.epoch_hint);
  if (colab.synced_count !== undefined) items.push(`synced ${colab.synced_count}`);
  if (items.length === 0 && !colab.error) return null;
  return (
    <div className="mt-2 flex flex-wrap items-center gap-1.5 text-xs">
      <span className="rounded bg-state-hover px-1.5 py-0.5 font-medium">Colab</span>
      {items.map((item) => (
        <span key={item} className="rounded border border-border px-1.5 py-0.5 text-muted-foreground">
          {item}
        </span>
      ))}
      {colab.error ? (
        <span className="truncate rounded bg-destructive/10 px-1.5 py-0.5 text-destructive">
          {colab.error.slice(0, 160)}
        </span>
      ) : null}
    </div>
  );
}

function SeriesTable({ snapshot }: { snapshot: ParsedSnapshot }) {
  const ordered: string[] = [];
  for (const facet of snapshot.facets) {
    for (const key of facet.seriesKeys) if (!ordered.includes(key)) ordered.push(key);
  }
  for (const key of Object.keys(snapshot.series)) if (!ordered.includes(key)) ordered.push(key);
  if (ordered.length === 0) return null;
  return (
    <div className="overflow-hidden rounded-lg border border-border bg-card">
      <table className="w-full text-xs">
        <thead className="bg-state-hover/60 text-left text-muted-foreground">
          <tr>
            <th className="px-3 py-1.5 font-medium">Series</th>
            <th className="px-3 py-1.5 font-medium">Trend</th>
            <th className="px-3 py-1.5 text-right font-medium">Latest</th>
            <th className="px-3 py-1.5 text-right font-medium">Min</th>
            <th className="px-3 py-1.5 text-right font-medium">Max</th>
            <th className="px-3 py-1.5 font-medium">Target</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {ordered.slice(0, 40).map((key) => {
            const series = snapshot.series[key];
            if (!series) return null;
            const spikes = computeAnomalyIndices(series.points).length;
            const reached = targetReached(series);
            return (
              <tr key={key}>
                <td className="max-w-56 truncate px-3 py-1.5 font-mono">{series.label || series.key}</td>
                <td className="px-3 py-1.5 font-mono text-[11px] text-muted-foreground">
                  {sparkline(series.points.map((point) => point.v), 28, series.logScaleHint === true)}
                </td>
                <td className="px-3 py-1.5 text-right font-mono">
                  {series.last === undefined ? "—" : fmtValue(series.last)}
                </td>
                <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{fmtValue(series.min)}</td>
                <td className="px-3 py-1.5 text-right font-mono text-muted-foreground">{fmtValue(series.max)}</td>
                <td className="px-3 py-1.5">
                  {series.target ? (
                    <span
                      className={cn(
                        "rounded px-1.5 py-0.5 text-[11px]",
                        reached === false
                          ? "bg-destructive/10 text-destructive"
                          : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300",
                      )}
                    >
                      {targetText(series)}
                    </span>
                  ) : spikes > 0 ? (
                    <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[11px] text-amber-700 dark:text-amber-300">
                      {spikes} spike{spikes === 1 ? "" : "s"}
                    </span>
                  ) : null}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function bestFor(table: TableBlock, column: string): { row: number; direction: "min" | "max" } | undefined {
  const direction = table.highlightBest?.[column];
  if (!direction) return undefined;
  let winner = -1;
  let winnerValue = direction === "min" ? Infinity : -Infinity;
  table.rows.forEach((row, index) => {
    const raw = row[column];
    const value = typeof raw === "number" ? raw : Number(raw);
    if (!Number.isFinite(value)) return;
    if (direction === "min" ? value < winnerValue : value > winnerValue) {
      winnerValue = value;
      winner = index;
    }
  });
  return winner < 0 ? undefined : { row: winner, direction };
}

function DataTable({ table }: { table: TableBlock }) {
  const best = useMemo(() => {
    const map = new Map<string, number>();
    for (const column of table.columns) {
      const winner = bestFor(table, column);
      if (winner) map.set(column, winner.row);
    }
    return map;
  }, [table]);
  return (
    <section className="overflow-hidden rounded-lg border border-border">
      <header className="border-b border-border bg-state-hover/60 px-3 py-2 text-sm font-medium">
        {table.title}
      </header>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead className="text-left text-muted-foreground">
            <tr>
              {table.columns.map((column) => (
                <th key={column} className="whitespace-nowrap px-3 py-1.5 font-medium">
                  {column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {table.rows.map((row, index) => (
              <tr key={index}>
                {table.columns.map((column) => (
                  <td
                    key={column}
                    className={cn(
                      "px-3 py-1.5",
                      typeof row[column] === "number" && "text-right font-mono",
                      best.get(column) === index && "bg-primary/10 font-medium text-foreground",
                    )}
                  >
                    {row[column] === null || row[column] === undefined ? "—" : String(row[column])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function LogLensPanel({ threadId }: { threadId: string }) {
  const rpc = useRpc<typeof rpcContract>();
  const [sources, setSources] = useState<DiscoveredSource[] | null>(null);
  const [workspace, setWorkspace] = useState("");
  const [selected, setSelected] = useState("");
  const [compare, setCompare] = useState<string[]>([]);
  const [snapshots, setSnapshots] = useState<Record<string, ParsedSnapshot>>({});
  const [live, setLive] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<View>("charts");
  const [query, setQuery] = useState("");
  const [artifactUrls, setArtifactUrls] = useState<Record<string, string>>({});
  const [artifactErrors, setArtifactErrors] = useState<Record<string, string>>({});
  const [metric, setMetric] = useState("");

  const revs = useRef<Record<string, string>>({});
  const selectedRef = useRef(selected);
  const compareRef = useRef(compare);
  const liveRef = useRef(live);
  selectedRef.current = selected;
  compareRef.current = compare;
  liveRef.current = live;

  const report = useCallback((cause: unknown) => {
    setError(cause instanceof Error ? cause.message : String(cause));
  }, []);

  const refreshSources = useCallback(async () => {
    const result = await rpc.call("log_lens_discover", { threadId });
    setSources(result.sources);
    setWorkspace(result.workspace);
    setSelected((current) =>
      current !== "" && result.sources.some((source) => source.path === current)
        ? current
        : (result.sources[0]?.path ?? ""),
    );
    setCompare((current) => current.filter((path) => result.sources.some((source) => source.path === path)));
    setError(null);
  }, [rpc, threadId]);

  const pollPath = useCallback(
    async (path: string, cursor?: number) => {
      const result = await rpc.call(
        "log_lens_poll",
        cursor === undefined ? { threadId, path } : { threadId, path, cursor },
      );
      if (revs.current[path] === result.rev) return;
      revs.current[path] = result.rev;
      setSnapshots((current) => ({ ...current, [path]: result.snapshot }));
    },
    [rpc, threadId],
  );

  useEffect(() => {
    refreshSources().catch(report);
  }, [refreshSources, report]);

  useEffect(() => {
    if (selected !== "") pollPath(selected).catch(report);
  }, [selected, pollPath, report]);

  useEffect(() => {
    if (compare.length === 0) return;
    for (const path of compare) pollPath(path).catch(report);
  }, [compare, pollPath, report]);

  useEffect(() => {
    if (!live) return;
    const timer = setInterval(() => {
      if (!liveRef.current || document.visibilityState !== "visible") return;
      const paths = [selectedRef.current, ...compareRef.current].filter((path) => path !== "");
      for (const path of paths) pollPath(path).catch(report);
    }, POLL_MS);
    return () => clearInterval(timer);
  }, [live, pollPath, report]);

  useEffect(() => {
    if (!live) return;
    const timer = setInterval(() => {
      if (!liveRef.current || document.visibilityState !== "visible") return;
      refreshSources().catch(report);
    }, SOURCE_REFRESH_MS);
    return () => clearInterval(timer);
  }, [live, refreshSources, report]);

  const active = selected === "" ? undefined : snapshots[selected];
  const charts = useMemo(() => (active ? buildFacetCharts(active) : []), [active]);

  const compareEntries = useMemo(
    () =>
      compare
        .map((path) => {
          const snapshot = snapshots[path];
          const source = sources?.find((candidate) => candidate.path === path);
          return snapshot
            ? { path, label: source?.label ?? path.split("/").pop() ?? path, snapshot }
            : undefined;
        })
        .filter((entry): entry is { path: string; label: string; snapshot: ParsedSnapshot } => entry !== undefined),
    [compare, snapshots, sources],
  );
  const compareSnapshots = useMemo(() => compareEntries.map((entry) => entry.snapshot), [compareEntries]);
  const commonMetrics = useMemo(() => commonMetricKeys(compareSnapshots), [compareSnapshots]);

  useEffect(() => {
    if (commonMetrics.length === 0) {
      setMetric("");
      return;
    }
    setMetric((current) => (commonMetrics.includes(current) ? current : (commonMetrics[0] as string)));
  }, [commonMetrics]);

  const overlay = useMemo(
    () => (metric === "" ? undefined : buildOverlayChart(compareEntries, metric)),
    [compareEntries, metric],
  );

  const reload = useCallback(() => {
    const path = selectedRef.current;
    if (path === "") return;
    revs.current[path] = "";
    pollPath(path, 0).catch(report);
  }, [pollPath, report]);

  const copySummary = useCallback(() => {
    if (!active) return;
    navigator.clipboard.writeText(buildSummaryText(active)).then(
      () => toast.success("Log Lens summary copied"),
      (cause: unknown) => report(cause),
    );
  }, [active, report]);

  const loadArtifact = useCallback(
    (path: string) => {
      rpc.call("log_lens_artifact", { threadId, path }).then(
        (result) => {
          if (!result.ok || result.dataUrl === undefined) {
            setArtifactErrors((current) => ({
              ...current,
              [path]: result.error ?? "could not read artifact",
            }));
            return;
          }
          setArtifactUrls((current) => ({ ...current, [path]: result.dataUrl as string }));
        },
        (cause: unknown) => report(cause),
      );
    },
    [rpc, threadId, report],
  );

  const gateCounts = useMemo(() => {
    const counts = { pass: 0, warn: 0, fail: 0 };
    for (const gate of active?.gates ?? []) counts[gate.status]++;
    return counts;
  }, [active]);

  const toggleCompare = (path: string) => {
    setCompare((current) => {
      if (current.includes(path)) return current.filter((entry) => entry !== path);
      if (current.length >= MAX_COMPARE) return current;
      return [...current, path];
    });
  };

  const counts = {
    charts: charts.length,
    compare: compare.length,
    gates: active?.gates.length ?? 0,
    tables: active?.tables.length ?? 0,
    artifacts: active?.artifacts.length ?? 0,
    logs: active?.events.length ?? 0,
  };

  return (
    <div className="flex h-full min-h-0 flex-1 flex-col bg-background">
      <div className="border-b border-border px-3 py-2">
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={selected}
            onChange={(event) => setSelected(event.target.value)}
            aria-label="Log Lens source"
            className="h-8 min-w-0 flex-1 rounded-md border border-input bg-background px-2 text-sm outline-none focus-visible:border-ring"
          >
            {sources === null ? <option value="">Scanning…</option> : null}
            {sources !== null && sources.length === 0 ? <option value="">No sources found</option> : null}
            {sources?.map((source) => (
              <option key={source.path} value={source.path}>
                {source.label} · {source.kind}
              </option>
            ))}
          </select>
          <Button size="sm" variant="outline" onClick={reload} disabled={selected === ""} aria-label="Re-read source">
            <Icon name="RefreshCw" className="size-4" />
            Reload
          </Button>
          <Button
            size="sm"
            variant={live ? "secondary" : "outline"}
            aria-pressed={live}
            onClick={() => setLive((current) => !current)}
          >
            <Icon name={live ? "Pause" : "Play"} className="size-4" />
            {live ? "Live" : "Paused"}
          </Button>
          <Button size="sm" variant="ghost" onClick={copySummary} disabled={active === undefined} aria-label="Copy summary">
            <Icon name="Copy" className="size-4" />
            Summary
          </Button>
        </div>
        <p className="mt-1 truncate text-xs text-muted-foreground">
          {workspace === "" ? "Resolving thread workspace…" : workspace}
          {sources !== null ? ` · ${sources.length} source${sources.length === 1 ? "" : "s"}` : ""}
        </p>
      </div>

      {error !== null ? (
        <div role="alert" className="border-b border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive">
          {error}
        </div>
      ) : null}

      <div className="min-h-0 flex-1 overflow-y-auto">
        {active === undefined ? (
          <div className="p-6 text-center text-sm text-muted-foreground">
            {sources === null
              ? "Scanning the thread workspace for logs…"
              : sources.length === 0
                ? "No logs or experiment snapshots found. Write a .log, .agvlog, .jsonl, *.live.json, or *_results.json file in this workspace."
                : selected === ""
                  ? "Select a source."
                  : "Reading the selected source…"}
          </div>
        ) : (
          <div className="space-y-3 p-3">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
              <span className="font-medium text-foreground">{active.sourceName}</span>
              <span className="rounded bg-state-hover px-1.5 py-0.5">{active.kind}</span>
              <span>
                {active.meta.xKey ?? "step"}{" "}
                {fmtValue(
                  Object.values(active.series).reduce((max, series) => {
                    const last = series.points[series.points.length - 1];
                    return last && last.x > max ? last.x : max;
                  }, 0),
                )}
                {active.meta.totalSteps ? `/${fmtValue(active.meta.totalSteps)}` : ""}
              </span>
              <span>{active.parseStats.metricPoints} points</span>
              <span>{formatBytes(active.fileSize)}</span>
              {active.truncated ? <span className="text-amber-600 dark:text-amber-400">tail window</span> : null}
              <span className="ml-auto">
                {sources?.find((source) => source.path === selected)
                  ? formatAgo(sources.find((source) => source.path === selected)?.mtimeMs ?? 0)
                  : ""}
              </span>
            </div>
            {active.colab ? <ColabStrip colab={active.colab} /> : null}

            <div className="flex flex-wrap gap-1 border-b border-border pb-1">
              {VIEWS.map((entry) => (
                <button
                  key={entry.id}
                  type="button"
                  onClick={() => setView(entry.id)}
                  className={cn(
                    "rounded-md px-2.5 py-1 text-xs transition-colors",
                    view === entry.id
                      ? "bg-state-active font-medium text-foreground"
                      : "text-muted-foreground hover:bg-state-hover hover:text-foreground",
                  )}
                >
                  {entry.label}
                  {entry.id === "gates" && active.gates.length > 0 ? (
                    <span
                      className={cn(
                        "ml-1.5 rounded px-1 text-[10px]",
                        gateCounts.fail > 0
                          ? "bg-destructive/15 text-destructive"
                          : gateCounts.warn > 0
                            ? "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                            : "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300",
                      )}
                    >
                      {gateCounts.pass}/{active.gates.length}
                    </span>
                  ) : null}
                  {entry.id !== "gates" && counts[entry.id] > 0 ? (
                    <span className="ml-1 text-[10px] text-muted-foreground">{counts[entry.id]}</span>
                  ) : null}
                </button>
              ))}
            </div>

            {view === "charts" ? (
              <div className="space-y-3">
                {charts.length === 0 ? (
                  <p className="rounded-lg border border-dashed border-border px-4 py-6 text-center text-sm text-muted-foreground">
                    {Object.keys(active.series).length > 0
                      ? `${Object.keys(active.series).length} series parsed; a chart needs at least three points.`
                      : "No metric series parsed yet. The heuristic parser looks for ep X/Y, key=value, JSON blocks, and @@metric lines."}
                  </p>
                ) : (
                  <div className="grid gap-3 xl:grid-cols-2">
                    {charts.map((chart) => (
                      <ChartCard key={chart.id} chart={chart} />
                    ))}
                  </div>
                )}
                <SeriesTable snapshot={active} />
              </div>
            ) : null}

            {view === "compare" ? (
              <div className="space-y-3">
                <div className="rounded-lg border border-border p-3">
                  <h3 className="text-sm font-medium">Overlay runs</h3>
                  <p className="mt-0.5 text-xs text-muted-foreground">
                    Pick up to {MAX_COMPARE} other sources, then one metric shared by all of them.
                  </p>
                  <div className="mt-2 flex flex-wrap gap-2">
                    {sources
                      ?.filter((source) => source.path !== selected)
                      .slice(0, 60)
                      .map((source) => (
                        <label
                          key={source.path}
                          className="flex max-w-full items-center gap-1.5 rounded border border-border px-2 py-1 text-xs"
                        >
                          <input
                            type="checkbox"
                            checked={compare.includes(source.path)}
                            onChange={() => toggleCompare(source.path)}
                          />
                          <span className="truncate">{source.label}</span>
                        </label>
                      ))}
                    {sources !== null && sources.length <= 1 ? (
                      <span className="text-xs text-muted-foreground">No other sources in this workspace.</span>
                    ) : null}
                  </div>
                  {compare.length >= 2 && commonMetrics.length > 0 ? (
                    <label className="mt-2 flex items-center gap-2 text-xs">
                      Metric
                      <select
                        value={metric}
                        onChange={(event) => setMetric(event.target.value)}
                        className="h-7 rounded-md border border-input bg-background px-2 text-xs"
                      >
                        {commonMetrics.map((key) => (
                          <option key={key} value={key}>
                            {key}
                          </option>
                        ))}
                      </select>
                    </label>
                  ) : null}
                </div>
                {overlay ? <ChartCard chart={overlay} /> : null}
                {compare.length >= 2 && commonMetrics.length === 0 ? (
                  <p className="rounded-lg border border-dashed border-border px-4 py-4 text-center text-sm text-muted-foreground">
                    These runs share no metric names.
                  </p>
                ) : null}
                <div className="grid gap-3 xl:grid-cols-2">
                  {compareEntries.map((entry) => (
                    <section key={entry.path} className="rounded-lg border border-border bg-card p-3 text-xs">
                      <h3 className="truncate text-sm font-medium">{entry.label}</h3>
                      <p className="mt-1 text-muted-foreground">
                        {Object.keys(entry.snapshot.series).length} series ·{" "}
                        {entry.snapshot.gates.filter((gate) => gate.status === "fail").length} failing gates ·{" "}
                        {formatBytes(entry.snapshot.fileSize)}
                      </p>
                    </section>
                  ))}
                </div>
              </div>
            ) : null}

            {view === "gates" ? (
              <div className="space-y-2">
                {active.gates.length === 0 ? (
                  <p className="rounded-lg border border-dashed border-border px-4 py-6 text-center text-sm text-muted-foreground">
                    No verification gates parsed. Emit <code>@@gate</code> lines, <code>[PASS]</code>/<code>[FAIL]</code>{" "}
                    events, or <code>checks</code>/<code>gates</code> JSON suites.
                  </p>
                ) : (
                  active.gates.map((gate) => (
                    <div
                      key={gate.id}
                      className="flex flex-wrap items-center gap-2 rounded-lg border border-border bg-card px-3 py-2 text-xs"
                    >
                      <span className={cn("rounded px-1.5 py-0.5 font-medium uppercase", statusClasses(gate.status))}>
                        {gate.status}
                      </span>
                      <span className="font-medium">{gate.name}</span>
                      {gate.suite ? <span className="text-muted-foreground">{gate.suite}</span> : null}
                      {gate.value !== undefined ? (
                        <span className="font-mono text-muted-foreground">{String(gate.value)}</span>
                      ) : null}
                      {gate.target ? <span className="text-muted-foreground">target {gate.target}</span> : null}
                      {gate.step !== undefined ? (
                        <span className="ml-auto text-muted-foreground">step {gate.step}</span>
                      ) : null}
                    </div>
                  ))
                )}
              </div>
            ) : null}

            {view === "tables" ? (
              <div className="space-y-3">
                {active.tables.length === 0 ? (
                  <p className="rounded-lg border border-dashed border-border px-4 py-6 text-center text-sm text-muted-foreground">
                    No comparison tables. Emit <code>@@table</code> JSON lines or a <code>tables</code> array.
                  </p>
                ) : (
                  active.tables.map((table) => <DataTable key={table.id} table={table} />)
                )}
              </div>
            ) : null}

            {view === "artifacts" ? (
              <div className="space-y-3">
                {active.artifacts.length === 0 ? (
                  <p className="rounded-lg border border-dashed border-border px-4 py-6 text-center text-sm text-muted-foreground">
                    No artifacts. Emit <code>@@artifact</code> lines or an <code>artifacts</code> array.
                  </p>
                ) : (
                  active.artifacts.map((artifact) => (
                    <section key={artifact.id} className="rounded-lg border border-border bg-card p-3">
                      <div className="flex flex-wrap items-center gap-2 text-xs">
                        <span className="font-medium">{artifact.label}</span>
                        {artifact.step !== undefined ? (
                          <span className="text-muted-foreground">step {artifact.step}</span>
                        ) : null}
                        <code className="min-w-0 flex-1 truncate text-muted-foreground">{artifact.path}</code>
                        <Button size="sm" variant="outline" onClick={() => loadArtifact(artifact.path)}>
                          Preview
                        </Button>
                      </div>
                      {artifactUrls[artifact.path] ? (
                        <img
                          src={artifactUrls[artifact.path]}
                          alt={artifact.label}
                          className="mt-2 max-h-[28rem] w-auto max-w-full rounded border border-border object-contain"
                        />
                      ) : null}
                      {artifactErrors[artifact.path] ? (
                        <p className="mt-2 text-xs text-destructive">{artifactErrors[artifact.path]}</p>
                      ) : null}
                    </section>
                  ))
                )}
              </div>
            ) : null}

            {view === "logs" ? (
              <div className="space-y-2">
                <Input
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="Filter log lines…"
                  aria-label="Filter log lines"
                  className="h-8"
                />
                <div className="max-h-[32rem] overflow-auto rounded-lg border border-border bg-card p-2 font-mono text-[11px] leading-relaxed">
                  {active.events
                    .filter((event) => query === "" || event.text.toLowerCase().includes(query.toLowerCase()))
                    .slice(-300)
                    .map((event) => (
                      <div
                        key={`event-${event.line}-${event.text}`}
                        className={cn(
                          "whitespace-pre-wrap break-words",
                          event.level === "error" && "text-destructive",
                          event.level === "warn" && "text-amber-700 dark:text-amber-300",
                          event.level === "pass" && "text-emerald-700 dark:text-emerald-300",
                        )}
                      >
                        {event.level === "info" ? "" : `[${event.level}] `}
                        <Highlighted text={event.text} query={query} />
                      </div>
                    ))}
                  {active.rawTail
                    .filter((line) => query === "" || line.toLowerCase().includes(query.toLowerCase()))
                    .slice(-300)
                    .map((line, index) => (
                      <div key={`raw-${index}`} className="whitespace-pre-wrap break-words text-muted-foreground">
                        <Highlighted text={line} query={query} />
                      </div>
                    ))}
                  {active.events.length === 0 && active.rawTail.length === 0 ? (
                    <p className="py-4 text-center text-muted-foreground">No log tail yet.</p>
                  ) : null}
                </div>
              </div>
            ) : null}
          </div>
        )}
      </div>
    </div>
  );
}
