#!/usr/bin/env python3
"""
log_lens_viz.py — Zero-dependency Tier 1 (`@@`) structured telemetry emitter for Log Lens.

Can be imported directly or copied standalone into any training / evaluation / Colab script.
Compatible with Python 3.10+ standard library only (duck-types PyTorch / NumPy scalars via `.item()`).

Protocol lines emitted:
  @@meta {"run":"...","stage":"...","xKey":"epoch","targets":{...},"units":{...},"groups":{...}}
  @@metric {"step":1,"loss":0.234,"val_rmse":0.112}
  @@gate {"name":"Lyapunov Energy Decay","status":"pass","pass":true,"suite":"G2","value":-0.032,"target":"< 0"}
  @@table {"title":"Ablation Comparison","columns":["model","rmse"],"rows":[{"model":"ours","rmse":0.12}],"highlightBest":{"rmse":"min"}}
  @@artifact {"label":"Rollout Error Map","path":"measured/rollout_ep40.png","step":40}
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, TextIO

__all__ = ["VizLogger", "sanitize_for_json", "format_protocol_line"]

VALID_KINDS = frozenset({"meta", "metric", "gate", "table", "artifact"})


def sanitize_for_json(value: Any) -> Any:
    """Recursively convert values into JSON-safe primitives with non-finite floats mapped to None.

    Safely handles:
      - Standard Python primitives (bool, int, float, str, None)
      - float('nan'), float('inf'), float('-inf') -> None
      - pathlib.Path -> str
      - Duck-typed NumPy / PyTorch / JAX scalars via `.item()` (and multi-element arrays via `.tolist()`)
      - Nested dicts, lists, tuples, sets
    """
    if value is None or isinstance(value, (bool, str)):
        return value

    if isinstance(value, int):
        return int(value)

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {str(k): sanitize_for_json(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [sanitize_for_json(v) for v in value]

    # Duck-typed scalar tensor / numpy number (.item())
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            return sanitize_for_json(item_fn())
        except Exception:
            pass

    # Duck-typed tensor / numpy array (.tolist())
    tolist_fn = getattr(value, "tolist", None)
    if callable(tolist_fn):
        try:
            return sanitize_for_json(tolist_fn())
        except Exception:
            pass

    # Standard float conversion fallback for custom numeric types
    try:
        as_float = float(value)
        return as_float if math.isfinite(as_float) else None
    except Exception:
        return str(value)


def format_protocol_line(kind: str, payload: dict[str, Any]) -> str:
    """Format a single `@@<kind> <json>` line guaranteed to have no NaN/Inf tokens or newlines."""
    if kind not in VALID_KINDS:
        raise ValueError(f"Unsupported protocol kind: {kind!r} (expected one of {sorted(VALID_KINDS)})")
    sanitized = sanitize_for_json(payload)
    encoded = json.dumps(sanitized, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return f"@@{kind} {encoded}"


class VizLogger:
    """Zero-dependency structured logger emitting `@@meta`, `@@metric`, `@@gate`, `@@table`, `@@artifact` lines.

    Can tee output simultaneously to a stdout/StringIO stream (picked up live by `colab_task_manager.py`
    and `log-lens`) and/or a persistent `.exp.jsonl` / `.agvlog` file.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        stream: TextIO | None = sys.stdout,
        run: str | None = None,
        stage: str | None = None,
        x_key: str = "epoch",
        x_label: str | None = None,
        targets: dict[str, Any] | None = None,
        units: dict[str, str] | None = None,
        groups: dict[str, str] | None = None,
        best_step: int | float | None = None,
        total_steps: int | float | None = None,
        auto_meta: bool = True,
        file_mode: str = "a",
    ) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self.stream: TextIO | None = stream
        self._file_handle: TextIO | None = None
        self._closed: bool = False

        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file_handle = open(self.path, file_mode, encoding="utf-8")

        self.run = run
        self.stage = stage
        self.x_key = x_key
        self.x_label = x_label
        self.targets = targets
        self.units = units
        self.groups = groups
        self.best_step = best_step
        self.total_steps = total_steps

        if auto_meta:
            self.meta(
                run=run,
                stage=stage,
                x_key=x_key,
                x_label=x_label,
                targets=targets,
                units=units,
                groups=groups,
                best_step=best_step,
                total_steps=total_steps,
            )

    def _emit(self, kind: str, payload: dict[str, Any]) -> str:
        if self._closed:
            raise RuntimeError("Cannot write to a closed VizLogger")
        line = format_protocol_line(kind, payload)
        if self.stream is not None:
            self.stream.write(line + "\n")
            flush_fn = getattr(self.stream, "flush", None)
            if callable(flush_fn):
                flush_fn()
        if self._file_handle is not None:
            self._file_handle.write(line + "\n")
            self._file_handle.flush()
        return line

    def meta(
        self,
        *,
        run: str | None = None,
        stage: str | None = None,
        x_key: str | None = None,
        x_label: str | None = None,
        targets: dict[str, Any] | None = None,
        units: dict[str, str] | None = None,
        groups: dict[str, str] | None = None,
        best_step: int | float | None = None,
        total_steps: int | float | None = None,
        **extra: Any,
    ) -> str:
        """Emit an `@@meta {...}` line with camelCase keys matching `MetaSpec`."""
        if run is not None:
            self.run = run
        if stage is not None:
            self.stage = stage
        if x_key is not None:
            self.x_key = x_key
        elif "xKey" in extra and extra["xKey"] is not None:
            self.x_key = str(extra.pop("xKey"))
        if x_label is not None:
            self.x_label = x_label
        elif "xLabel" in extra and extra["xLabel"] is not None:
            self.x_label = str(extra.pop("xLabel"))
        if targets is not None:
            self.targets = targets
        if units is not None:
            self.units = units
        if groups is not None:
            self.groups = groups
        if best_step is not None:
            self.best_step = best_step
        elif "bestStep" in extra and extra["bestStep"] is not None:
            self.best_step = extra.pop("bestStep")
        if total_steps is not None:
            self.total_steps = total_steps
        elif "totalSteps" in extra and extra["totalSteps"] is not None:
            self.total_steps = extra.pop("totalSteps")

        payload: dict[str, Any] = {}
        if self.run is not None:
            payload["run"] = self.run
        if self.stage is not None:
            payload["stage"] = self.stage
        if self.x_key is not None:
            payload["xKey"] = self.x_key
        if self.x_label is not None:
            payload["xLabel"] = self.x_label
        if self.targets is not None:
            payload["targets"] = self.targets
        if self.units is not None:
            payload["units"] = self.units
        if self.groups is not None:
            payload["groups"] = self.groups
        if self.best_step is not None:
            payload["bestStep"] = self.best_step
        if self.total_steps is not None:
            payload["totalSteps"] = self.total_steps

        for k, v in extra.items():
            if v is not None:
                payload[k] = v

        return self._emit("meta", payload)

    def metric(
        self,
        step: int | float,
        *,
        group: str | None = None,
        values: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str:
        """Emit an `@@metric {...}` line for a given step/epoch."""
        payload: dict[str, Any] = {"step": step}
        if group is not None:
            payload["group"] = group
        if values:
            for k, v in values.items():
                if k not in ("step", "group"):
                    payload[k] = v
        for k, v in kwargs.items():
            if k not in ("step", "group"):
                payload[k] = v
        return self._emit("metric", payload)

    def gate(
        self,
        name: str,
        passed: bool | str = True,
        *,
        suite: str | None = None,
        value: Any = None,
        target: str | None = None,
        step: int | float | None = None,
        status: str | None = None,
    ) -> str:
        """Emit an `@@gate {...}` line for falsification / invariant checks."""
        if status is not None:
            norm_status = status.lower()
        elif isinstance(passed, str):
            norm_status = passed.lower()
        else:
            norm_status = "pass" if bool(passed) else "fail"

        if norm_status not in ("pass", "fail", "warn"):
            norm_status = "pass" if bool(passed) else "fail"

        pass_bool = norm_status == "pass"

        payload: dict[str, Any] = {
            "name": name,
            "status": norm_status,
            "pass": pass_bool,
        }
        if suite is not None:
            payload["suite"] = suite
        if value is not None:
            payload["value"] = value
        if target is not None:
            payload["target"] = target
        if step is not None:
            payload["step"] = step
        return self._emit("gate", payload)

    def table(
        self,
        title: str,
        columns: list[str],
        rows: list[dict[str, Any]],
        *,
        highlight_best: dict[str, str] | None = None,
    ) -> str:
        """Emit an `@@table {...}` line for baseline / ablation comparisons."""
        payload: dict[str, Any] = {
            "title": title,
            "columns": list(columns),
            "rows": list(rows),
        }
        if highlight_best is not None:
            payload["highlightBest"] = dict(highlight_best)
        return self._emit("table", payload)

    def artifact(
        self,
        label: str,
        path: str | Path,
        *,
        step: int | float | None = None,
        mime_hint: str | None = None,
    ) -> str:
        """Emit an `@@artifact {...}` line referencing a figure or diagnostic plot."""
        payload: dict[str, Any] = {
            "label": label,
            "path": str(path),
        }
        if step is not None:
            payload["step"] = step
        if mime_hint is not None:
            payload["mimeHint"] = mime_hint
        return self._emit("artifact", payload)

    def flush(self) -> None:
        """Flush underlying stream and file handles."""
        if self._closed:
            return
        if self.stream is not None:
            flush_fn = getattr(self.stream, "flush", None)
            if callable(flush_fn):
                flush_fn()
        if self._file_handle is not None:
            self._file_handle.flush()

    def close(self) -> None:
        """Flush and close the file handle if owned by this logger."""
        if self._closed:
            return
        self.flush()
        if self._file_handle is not None:
            self._file_handle.close()
            self._file_handle = None
        self._closed = True

    def __enter__(self) -> VizLogger:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
