# bb-log-lens

A bb plugin that turns training logs and experiment snapshots into a live,
interactive dashboard inside a thread: heuristic charts, verification-gate
matrices, comparison tables, image artifacts, Colab telemetry, and a
searchable log tail.

Ported from [`agy-log-lens`](https://github.com/dbydd/agy-log-lens) (Google
Antigravity MCP App). The chart planner and SVG renderer are copied from
[`oh-my-pi`](https://github.com/can1357/oh-my-pi)'s `auto-graph`
(`table-data` → `chart-plan` → `chart-svg`).

## Surfaces

- **Thread tab**: open the thread's Actions menu and pick **Log Lens**.
  Polls the selected source every 2 seconds while visible; no model turns.
- **Agent tools**: `log_lens_sources` and `log_lens_summary`, plus the
  `log-lens` skill that teaches agents when to use them.
- **CLI**:
  - `bb log-lens sources [--workspace DIR] [--json]`
  - `bb log-lens summary [PATH] [--workspace DIR] [--json]`

## How it works

`server.ts` resolves the thread's environment to a host and workspace, then
talks to `host.ts` through typed host RPC. The host entry owns all filesystem
access, keeps one incremental `SourceTailer` per source, and returns parsed
snapshots. The panel never reads files itself, so remote environments work
the same as local ones.

The parser is zero-intrusion:

- Training logs: `ep X/Y`, `Epoch X/Y`, `[StageN X/Y]`, inline `key=value`
  metrics, throughput telemetry, embedded JSON blocks, `best=<v>@<step>`,
  `[PASS]`/`[FAIL]`/`WARN`/`ERROR` events, and `@@meta`/`@@metric`/`@@gate`/
  `@@table`/`@@artifact` JSONL lines.
- JSON snapshots: single-stage `history`/`metrics`/`records`, multi-stage
  `stage2_history`, and verification suites (`checks`, `gates`, `all_passed`).
- Colab pairs: `job_<session>.log` beside `colab_job_status.json` for GPU
  utilization, VRAM, power, sync state, and credential purge state.

Charts are chosen locally from the parsed metric table by omp's heuristic
planner (`line`, small multiples, scatter), then rendered as standalone SVG
with bb theme tokens. No chart uses a model call.

## Install

```bash
cd bb-log-lens
npm install
bb plugin install .
bb plugin reload log-lens
```

`bb plugin dev` rebuilds the frontend and reloads on save.

## Configuration

`bb plugin config log-lens set extraRoots "/path/to/runs:/path/to/drive"`

Extra roots are scanned beside the thread workspace, colon- or
semicolon-separated.

## Development

```bash
npm run typecheck
npm test          # parser/discovery/tailer fixtures
npm run test:py   # @@ protocol helper
bb plugin build
```

## Layout

```
server.ts                 backend: scope resolution, RPC, tools, CLI
host.ts                   host entry: discovery, tailing, artifact reads
src/contract.ts           typed host RPC contract
src/core/                 parser/discovery/tailer ported from agy-log-lens
src/auto-graph/           heuristic chart planning + SVG renderer from omp
components/log-lens/      panel UI and table→chart adapter
helpers/python/           zero-dependency @@ telemetry emitter
skills/log-lens/          agent-facing usage guidance
```
