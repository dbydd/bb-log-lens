---
name: log-lens
description: Inspect training logs, experiment snapshots, verification gates, and Colab task telemetry in the current thread workspace.
---

# Log Lens

Log Lens reads training logs and experiment snapshots in the thread's
environment without loading entire files into context. It parses `ep X/Y`,
`Epoch X/Y`, `key=value` metrics, JSON snapshots (`*.live.json`,
`*_results.json`), verification suites, and Tier-1 `@@` telemetry lines, then
draws heuristic charts in the panel.

## Tool

1. `log_lens_sources` — list recent sources and their absolute paths. Use it
   when you do not know which run to inspect.
2. `log_lens_summary` — summarize one source, or the newest source when no
   path is given. Returns latest values, trends, targets, gates, tables, and
   warnings.

Prefer these tools over `read`/`bash` on a large log: the summary is bounded
and does not spend context on raw lines.

## CLI

```bash
bb log-lens sources
bb log-lens summary
bb log-lens summary /abs/path/to/run.log --json
```

`--json` emits the full parsed snapshot. The CLI resolves the thread's
environment when run from an agent thread; outside one it reads the bb
server's own machine.

## Panel

Open the thread's **Actions** menu and choose **Log Lens**. The tab polls the
selected source every 2 seconds while live and visible, so an active run
updates without another model turn. Compare up to six other runs, inspect
gates/tables/artifacts, and filter the log tail.

The panel is display-only: it never writes to the workspace.

## Structured telemetry

Drop `helpers/python/log_lens_viz.py` on `PYTHONPATH` (or copy the single file;
standard library only) and emit from a training script:

```python
from log_lens_viz import VizLogger

with VizLogger(path="measured/run.exp.jsonl", run="v1", x_key="epoch",
               targets={"val_rmse": {"lt": 0.15}}, total_steps=60) as viz:
    viz.metric(step, train_loss=loss, val_rmse=rmse, lr=lr)
    viz.gate("Energy Conservation", passed=True, suite="Physics", value=-0.03, target="< 0")
```

Or print raw lines from any language:

```text
@@meta {"run":"exp1","xKey":"epoch","targets":{"val_rmse":{"lt":0.15}},"totalSteps":60}
@@metric {"step":1,"train_loss":0.245,"val_rmse":0.184}
@@gate {"name":"Energy Conservation","status":"pass","pass":true,"suite":"G2","value":-0.03,"target":"< 0"}
@@table {"title":"Baseline Comparison","columns":["model","val_rmse"],"rows":[{"model":"Baseline","val_rmse":0.24},{"model":"Ours","val_rmse":0.11}],"highlightBest":{"val_rmse":"min"}}
@@artifact {"label":"Rollout Error Map","path":"measured/rollout.png","step":40}
```
