Log Lens gives every bb thread a live dashboard for the logs it is producing.

Open **Log Lens** from a thread's Actions menu to watch training runs and
experiment snapshots without spending model tokens. The panel discovers
`*.log`, `*.agvlog`, `*.jsonl`, `*.live.json`, and `*_results.json` files in
the thread workspace, parses progress lines, metric assignments, embedded JSON,
verification suites, and Tier-1 `@@` telemetry, then draws charts chosen by a
local heuristic planner. Charts, gates, comparison tables, artifacts, Colab GPU
telemetry, and a searchable log tail update every two seconds while the run is
active.

Agents get the same data through `log_lens_sources` and `log_lens_summary`, or
`bb log-lens sources` / `bb log-lens summary` from a shell. Files are read by a
host entry on the environment's machine, so remote checkouts work like local
ones.

Ported from the `agy-log-lens` Antigravity MCP App, with the chart planner and
SVG renderer copied from `oh-my-pi`'s auto-graph.
