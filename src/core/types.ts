export type SourceKind =
  | "colab_status"
  | "live_json"
  | "protocol_jsonl"
  | "train_log"
  | "results_json";

export interface DiscoveredSource {
  id: string;
  label: string;
  path: string;
  kind: SourceKind;
  mtimeMs: number;
  sizeBytes: number;
  siblingStatusPath?: string;
  siblingLogPath?: string;
  state?: string;
  workspace?: string;
}

export interface TargetSpec {
  lt?: number;
  gt?: number;
  range?: [number, number];
  label?: string;
}

export interface MetaSpec {
  run?: string;
  stage?: string;
  xKey?: string;
  xLabel?: string;
  targets?: Record<string, TargetSpec>;
  units?: Record<string, string>;
  groups?: Record<string, string>;
  bestStep?: number;
  totalSteps?: number;
}

export interface MetricPoint {
  x: number;
  v: number;
  rawLine?: number;
  ts?: string;
}

export interface SeriesData {
  key: string;
  label: string;
  group: string;
  unit?: string;
  logScaleHint?: boolean;
  points: MetricPoint[];
  min: number;
  max: number;
  last?: number;
  bestVal?: number;
  target?: TargetSpec;
}

export interface FacetGroup {
  id: string;
  title: string;
  logScaleDefault: boolean;
  yBounds?: [number, number];
  seriesKeys: string[];
}

export interface GateItem {
  id: string;
  suite?: string;
  name: string;
  value?: string | number;
  target?: string;
  status: "pass" | "warn" | "fail";
  step?: number;
  raw?: string;
}

export interface TableBlock {
  id: string;
  title: string;
  columns: string[];
  rows: Array<Record<string, string | number | boolean | null>>;
  highlightBest?: Record<string, "min" | "max">;
}

export interface ArtifactRef {
  id: string;
  label: string;
  path: string;
  step?: number;
  mimeHint?: string;
}

export interface ColabStatus {
  session?: string;
  state?: string;
  returncode?: number | null;
  gpu_util?: number | null;
  mem_used_mb?: number | null;
  power_w?: number | null;
  epoch_hint?: string | null;
  log_size?: number;
  synced_count?: number;
  last_sync_ok?: boolean | null;
  final_sync_ok?: boolean | null;
  rclone_purged?: boolean;
  updated_at_utc?: string;
  error?: string;
}

export interface LogEvent {
  line: number;
  level: "info" | "pass" | "warn" | "error";
  text: string;
  step?: number;
}

export interface ParsedSnapshot {
  sourcePath: string;
  sourceName: string;
  kind: SourceKind;
  cursor: number;
  fileSize: number;
  truncated: boolean;
  meta: MetaSpec;
  colab?: ColabStatus;
  facets: FacetGroup[];
  series: Record<string, SeriesData>;
  gates: GateItem[];
  tables: TableBlock[];
  artifacts: ArtifactRef[];
  events: LogEvent[];
  rawTail: string[];
  parseStats: {
    totalLines: number;
    metricPoints: number;
    protocolLines: number;
    heuristicLines: number;
  };
}

export interface AppPayload {
  viewMode: "inline" | "pane" | "file";
  workspace?: string;
  activeSource?: ParsedSnapshot;
  compareSources?: ParsedSnapshot[];
  sources: DiscoveredSource[];
  fileArg?: { name: string; resourceUri: string };
  generatedAt: string;
}
