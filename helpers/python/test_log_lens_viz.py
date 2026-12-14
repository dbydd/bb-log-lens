#!/usr/bin/env python3
"""Unit tests for helpers/python/log_lens_viz.py."""

from __future__ import annotations

import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from log_lens_viz import VizLogger, format_protocol_line, sanitize_for_json

LINE_REGEX = re.compile(r"^@@(meta|metric|gate|table|artifact)\s+\{.*\}$")


class FakeTensorScalar:
    """Duck-typed PyTorch / NumPy scalar with .item()."""

    def __init__(self, val: float | int) -> None:
        self._val = val

    def item(self) -> float | int:
        return self._val


class FakeTensorArray:
    """Duck-typed multi-element tensor where .item() raises ValueError and .tolist() succeeds."""

    def __init__(self, vals: list[float]) -> None:
        self._vals = vals

    def item(self) -> float:
        raise ValueError("only one element tensors can be converted to Python scalars")

    def tolist(self) -> list[float]:
        return self._vals


class TestAgyViz(unittest.TestCase):
    def _assert_valid_protocol_line(self, line: str, expected_kind: str) -> dict:
        self.assertRegex(line, LINE_REGEX)
        prefix, raw_json = line.split(" ", 1)
        self.assertEqual(prefix, f"@@{expected_kind}")
        parsed = json.loads(raw_json)
        self.assertIsInstance(parsed, dict)
        return parsed

    def test_all_five_primitives_and_regex_compliance(self) -> None:
        buf = io.StringIO()
        viz = VizLogger(
            stream=buf,
            run="phase4d_v31",
            stage="stage1",
            x_key="epoch",
            x_label="Epoch",
            targets={"lyap_viol": {"lt": 0.01, "label": "<1%"}},
            units={"rollout_rmse": "m"},
            groups={"rollout_rmse": "Validation"},
            best_step=40,
            total_steps=60,
            auto_meta=True,
        )

        viz.metric(1, group="Loss", values={"train_loss": 0.245}, val_loss=0.212, lr=3e-4)
        viz.gate(
            "G2 Lyapunov Decay",
            True,
            suite="Phase4D",
            value=-0.032,
            target="< 0",
            step=1,
        )
        viz.gate(
            "Spectral Drift Bound",
            False,
            suite="Phase4D",
            value=0.19,
            target="<= 0.05",
            step=1,
        )
        viz.table(
            "Baseline Comparison",
            columns=["model", "rmse", "stable"],
            rows=[
                {"model": "Baseline U-Net", "rmse": 0.312, "stable": False},
                {"model": "Lyapunov-NCA", "rmse": 0.141, "stable": True},
            ],
            highlight_best={"rmse": "min"},
        )
        viz.artifact("Rollout Field Snapshot", Path("measured/rollout_ep40.png"), step=40)
        viz.close()

        lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 6)

        meta_obj = self._assert_valid_protocol_line(lines[0], "meta")
        self.assertEqual(meta_obj["run"], "phase4d_v31")
        self.assertEqual(meta_obj["stage"], "stage1")
        self.assertEqual(meta_obj["xKey"], "epoch")
        self.assertEqual(meta_obj["xLabel"], "Epoch")
        self.assertEqual(meta_obj["bestStep"], 40)
        self.assertEqual(meta_obj["totalSteps"], 60)
        self.assertEqual(meta_obj["targets"]["lyap_viol"]["lt"], 0.01)

        metric_obj = self._assert_valid_protocol_line(lines[1], "metric")
        self.assertEqual(metric_obj["step"], 1)
        self.assertEqual(metric_obj["group"], "Loss")
        self.assertAlmostEqual(metric_obj["train_loss"], 0.245)
        self.assertAlmostEqual(metric_obj["val_loss"], 0.212)
        self.assertAlmostEqual(metric_obj["lr"], 3e-4)

        gate_pass = self._assert_valid_protocol_line(lines[2], "gate")
        self.assertEqual(gate_pass["name"], "G2 Lyapunov Decay")
        self.assertEqual(gate_pass["status"], "pass")
        self.assertTrue(gate_pass["pass"])
        self.assertEqual(gate_pass["suite"], "Phase4D")

        gate_fail = self._assert_valid_protocol_line(lines[3], "gate")
        self.assertEqual(gate_fail["status"], "fail")
        self.assertFalse(gate_fail["pass"])

        table_obj = self._assert_valid_protocol_line(lines[4], "table")
        self.assertEqual(table_obj["title"], "Baseline Comparison")
        self.assertEqual(table_obj["columns"], ["model", "rmse", "stable"])
        self.assertEqual(len(table_obj["rows"]), 2)
        self.assertEqual(table_obj["highlightBest"], {"rmse": "min"})

        artifact_obj = self._assert_valid_protocol_line(lines[5], "artifact")
        self.assertEqual(artifact_obj["label"], "Rollout Field Snapshot")
        self.assertEqual(artifact_obj["path"], "measured/rollout_ep40.png")
        self.assertEqual(artifact_obj["step"], 40)

    def test_nan_and_inf_safety(self) -> None:
        buf = io.StringIO()
        with VizLogger(stream=buf, auto_meta=False) as viz:
            line = viz.metric(
                5,
                loss=float("nan"),
                grad_norm=float("inf"),
                min_energy=float("-inf"),
                valid_metric=1.25,
            )

        parsed = self._assert_valid_protocol_line(line, "metric")
        self.assertIsNone(parsed["loss"])
        self.assertIsNone(parsed["grad_norm"])
        self.assertIsNone(parsed["min_energy"])
        self.assertEqual(parsed["valid_metric"], 1.25)

    def test_duck_typed_tensor_scalars_and_arrays(self) -> None:
        buf = io.StringIO()
        with VizLogger(stream=buf, auto_meta=False) as viz:
            line = viz.metric(
                FakeTensorScalar(10),
                loss=FakeTensorScalar(0.125),
                nan_tensor=FakeTensorScalar(float("nan")),
                inf_tensor=FakeTensorScalar(float("inf")),
            )

        parsed = self._assert_valid_protocol_line(line, "metric")
        self.assertEqual(parsed["step"], 10)
        self.assertAlmostEqual(parsed["loss"], 0.125)
        self.assertIsNone(parsed["nan_tensor"])
        self.assertIsNone(parsed["inf_tensor"])

        arr_sanitized = sanitize_for_json(FakeTensorArray([1.0, float("nan"), float("-inf"), 2.5]))
        self.assertEqual(arr_sanitized, [1.0, None, None, 2.5])

    def test_dual_file_and_stream_tee_with_context_manager(self) -> None:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmpdir:
            exp_path = Path(tmpdir) / "nested" / "run.exp.jsonl"
            with VizLogger(path=exp_path, stream=buf, run="tee_test", auto_meta=True) as viz:
                viz.metric(1, rmse=0.42)
                viz.gate("Mass Conservation", True, value=1e-6, target="< 1e-4")

            # Verify file handle is closed after context manager exits
            self.assertTrue(viz._closed)
            self.assertIsNone(viz._file_handle)
            with self.assertRaises(RuntimeError):
                viz.metric(2, rmse=0.39)

            file_text = exp_path.read_text(encoding="utf-8")
            stream_text = buf.getvalue()
            self.assertEqual(file_text, stream_text)

            lines = file_text.strip().splitlines()
            self.assertEqual(len(lines), 3)
            for ln in lines:
                self.assertRegex(ln, LINE_REGEX)

    def test_invalid_kind_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_protocol_line("unknown_kind", {"a": 1})


if __name__ == "__main__":
    unittest.main()
