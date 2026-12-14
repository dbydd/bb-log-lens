import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { discoverSources, resolveWorkspaceRoot } from "../src/core/discovery.ts";
import {
  buildFacets,
  buildSummaryText,
  computeAnomalyIndices,
  createParserState,
  downsampleSnapshot,
  feedLines,
  parseDocument,
  parseProtocolLine,
  sparkline,
} from "../src/core/parser/index.ts";
import { SourceTailer } from "../src/core/tailer.ts";
import type { ParsedSnapshot, SeriesData } from "../src/core/types.ts";

function tmpDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), `${prefix}-`));
}

function ser(snap: ParsedSnapshot, key: string): SeriesData {
  const s = snap.series[key];
  assert.ok(s, `series ${key} missing; have ${Object.keys(snap.series).join(",")}`);
  return s;
}

// ---------------------------------------------------------------------------
// Tier 0 realistic fixtures (self-contained)
// ---------------------------------------------------------------------------

test("live.json: history array -> series, meta, facets", () => {
  const history = Array.from({ length: 25 }, (_, idx) => {
    const epoch = idx + 1;
    const progress = idx / 24;
    return {
      epoch,
      train_loss: Number((4.5 * Math.exp(-idx / 6) + 0.85).toFixed(4)),
      train_vort_mse: Number((0.095 * Math.exp(-idx / 10) + 0.03).toFixed(5)),
      train_div_mse: Number((0.015 * Math.exp(-idx / 12) + 0.0045).toFixed(6)),
      valid_score: Number((1.45 * Math.exp(-idx / 6.5) + 0.35).toFixed(4)),
      natl_vort_corr: Number((0.25 + 0.3 * progress).toFixed(4)),
      ag_vort_corr: Number((0.15 + 0.21 * progress).toFixed(4)),
      lr: epoch >= 20 ? 1e-6 * Math.pow(400, (25 - epoch) / 5) : 4e-4,
    };
  });
  const doc = {
    arm_name: "multiscale_full",
    best_epoch: 23,
    history,
  };
  const text = JSON.stringify(doc);
  const snap = parseDocument(text, { sourcePath: "/runs/exp_results.live.json", fileSize: Buffer.byteLength(text) });
  assert.equal(snap.kind, "live_json");
  assert.equal(snap.meta.run, doc.arm_name);
  assert.equal(snap.meta.bestStep, doc.best_epoch);
  assert.equal(snap.meta.xKey, "epoch");
  const loss = ser(snap, "train_loss");
  assert.equal(loss.points.length, doc.history.length);
  assert.equal(loss.points[0]?.x, doc.history[0]?.epoch);
  assert.equal(loss.last, doc.history[doc.history.length - 1]?.train_loss);
  assert.ok(!("epoch" in snap.series), "x key must not become a series");
  // lr is log-scale and isolated in its own facet
  const lr = ser(snap, "lr");
  assert.equal(lr.logScaleHint, true);
  const lrFacet = snap.facets.find((f) => f.seriesKeys.includes("lr"));
  assert.ok(lrFacet);
  assert.equal(lrFacet.logScaleDefault, true);
  // every series lives in exactly one facet and series.group == facet.id
  const seen = new Map<string, string>();
  for (const f of snap.facets)
    for (const k of f.seriesKeys) {
      assert.ok(!seen.has(k), `${k} in two facets`);
      seen.set(k, f.id);
      assert.equal(ser(snap, k).group, f.id);
    }
  assert.equal(seen.size, Object.keys(snap.series).length);
  // >20x magnitude split: train_loss (~1) vs train_*_mse (~0.01..0.1) must not share a facet
  const fl = snap.facets.find((f) => f.seriesKeys.includes("train_loss"));
  const fm = snap.facets.find((f) => f.seriesKeys.includes("train_div_mse"));
  assert.ok(fl && fm && fl.id !== fm.id);
  // correlations are bounded to [-1,1]
  const corr = snap.facets.find((f) => f.seriesKeys.every((k) => /corr/.test(k)));
  assert.ok(corr);
  assert.deepEqual(corr.yBounds, [-1, 1]);
  assert.equal(snap.cursor, Buffer.byteLength(text));
  assert.ok(snap.parseStats.metricPoints > 100);
  assert.ok(buildSummaryText(snap).includes("train_loss"));
});

test("multi-stage train.log: inline kv, sci notation, ms/step, embedded JSON, gates, stages", () => {
  const lines: string[] = [
    "[Env] GPU=NVIDIA A100-SXM4-40GB (39.49 GB VRAM), torch=2.6.0, TF32=True",
    "[PASS cuda] preflight: cache_fp32=5.81e-07, cache_tf32=6.73e-04, bidir=2.51e-03, leak=0.00e+00",
    '[Data] {"train_tokens": 16946176, "val_tokens": 687616, "vocab_capacity": 32000}',
    '[Init Val] {"val_ar_ce": 10.4783, "val_ar_ppl": 35537.12, "val_dt_mean": 0.006}',
  ];
  for (let i = 1; i <= 20; i++) {
    const step = i * 50;
    const ce = i === 1 ? "8.2070" : (8.2 * Math.exp(-i / 10) + 3.2).toFixed(4);
    const lr = (i === 1 ? 3.75e-4 : 6.0e-4 * Math.pow(0.95, i - 1)).toExponential(2);
    const valPart = step % 200 === 0 ? ` val_ar_ce=${step === 200 ? "4.9709" : (4.9 - i * 0.05).toFixed(4)} (ppl=144.15)` : "";
    lines.push(
      `[Stage1 ${String(step).padStart(4)}/1000] lr=${lr} train_ce=${ce}${valPart} dt=0.0400 (432.7 ms/step, 18893 tok/s)`,
    );
  }
  lines.push(
    '[Post-Stage1 Multi-Sigma Val] peak_vram=17.61 GB | {"val_ar_ce": 3.8873, "multi_sigma": {"0.25": {"raw_masked_ce": 6.9191}, "0.50": {"raw_masked_ce": 7.173}}}',
    "[Saved Stage1 Checkpoint] -> /content/tier1_stage1_ckpt.pt",
  );
  for (let i = 1; i <= 8; i++) {
    const step = i * 50;
    lines.push(
      `[Stage2 ${String(step).padStart(4)}/400] raw_mask_ce=${(6.1 - i * 0.12).toFixed(4)} elbo_ce=${(10.2 - i * 0.2).toFixed(4)} (3118.2 ms/step, 2627 tok/s)`,
    );
  }
  lines.push("[PASS cuda] Post-train O(1) cache parity FP32 max_err=1.14e-05");

  const snap = parseDocument(lines.join("\n"), { sourcePath: "/logs/multistage_train.log" });
  assert.equal(snap.kind, "train_log");
  const ce = ser(snap, "train_ce");
  assert.equal(ce.points[0]?.x, 50);
  assert.equal(ce.points[0]?.v, 8.207);
  assert.equal(ce.points.length, 20);
  const lr = ser(snap, "lr");
  assert.equal(lr.points[0]?.v, 3.75e-4);
  assert.equal(lr.logScaleHint, true);
  assert.ok(ser(snap, "ms_per_step").points.length >= 20);
  assert.equal(ser(snap, "ms_per_step").points[0]?.v, 432.7);
  assert.equal(ser(snap, "tok_per_s").points[0]?.v, 18893);
  // [Init Val] embedded JSON sits at x=0 and continues into Stage1 val_ar_ce
  const val = ser(snap, "val_ar_ce");
  assert.equal(val.points[0]?.x, 0);
  assert.equal(val.points[0]?.v, 10.4783);
  assert.ok(val.points.some((p) => p.x === 200 && p.v === 4.9709));
  // Stage2 is offset after Stage1 finished (1000 + 50 ...)
  const rm = ser(snap, "raw_mask_ce");
  assert.equal(rm.points[0]?.x, 1050);
  assert.equal(snap.meta.totalSteps, 1400);
  // gates
  assert.ok(snap.gates.length >= 2);
  assert.ok(snap.gates.every((g) => g.status === "pass"));
  assert.ok(snap.gates.some((g) => g.name.includes("preflight") && g.suite === "cuda"));
  assert.ok(snap.gates.some((g) => /max_err=1\.14e-05/.test(String(g.value))));
  // artifacts and tables
  assert.ok(snap.artifacts.some((a) => a.path.endsWith("tier1_stage1_ckpt.pt")));
  assert.ok(snap.tables.length >= 1);
  assert.ok(snap.tables.some((t) => t.title.includes("multi_sigma")));
  assert.ok(!snap.events.some((e) => e.level === "error"));
  assert.ok(snap.parseStats.heuristicLines > 30);
  assert.equal(snap.parseStats.protocolLines, 0);
  assert.ok(snap.facets.length >= 2);
  const summary = buildSummaryText(snap);
  assert.ok(summary.length < 6000);
  assert.match(summary, /[▁▂▃▄▅▆▇█]{5}/);
});

test("operator verification json -> gates + checks table", () => {
  const doc = {
    suite: "operator_verification_suite",
    checks: {
      c4_equivariance: { passed: true, max_err: 1.97e-15, elapsed_sec: 1.2 },
      subpixel_shift: { passed: true, max_err: 3.47e-18, elapsed_sec: 0.8 },
      nullspace_leakage: { passed: true, max_leak: 2.07e-17, elapsed_sec: 0.5 },
    },
    all_passed: true,
    total_elapsed_sec: 2.5,
  };
  const snap = parseDocument(JSON.stringify(doc), { sourcePath: "/measured/operator_verification.json" });
  assert.equal(snap.kind, "results_json");
  const n = Object.keys(doc.checks).length;
  const checkGates = snap.gates.filter((g) => g.id.startsWith("checks/"));
  assert.equal(checkGates.length, n);
  assert.ok(checkGates.every((g) => g.status === "pass"));
  assert.equal(snap.gates.find((g) => g.id === "all_passed")?.status, "pass");
  assert.equal(snap.meta.run, "operator_verification_suite");
  assert.ok(snap.tables.some((t) => t.id === "checks" && t.rows.length === n));
  assert.equal(Object.keys(snap.series).length, 0);
});

// ---------------------------------------------------------------------------
// Synthetic: colab status, Tier 1 protocol, malformed input
// ---------------------------------------------------------------------------

test("colab_job_status.json parsing + log_tail", () => {
  const status = {
    session: "s1",
    state: "RUNNING",
    returncode: null,
    job_pid: 12,
    gpu_util: 87,
    mem_used_mb: 12345,
    power_w: 250.5,
    log_size: 99,
    log_tail: ["[Stage1  50/100] lr=1.0e-03 train_ce=2.5 (400.0 ms/step, 1000 tok/s)", "WARN: slow dataloader"],
    epoch_hint: "ep 3/50 loss=0.1",
    synced_count: 3,
    last_sync_ok: true,
    final_sync_ok: null,
    rclone_purged: false,
    updated_at_utc: "2026-11-22T00:00:00Z",
    sha256: { a: "x" },
  };
  const snap = parseDocument(JSON.stringify(status), { sourcePath: "/x/colab_job_status.json" });
  assert.equal(snap.kind, "colab_status");
  assert.equal(snap.colab?.state, "RUNNING");
  assert.equal(snap.colab?.gpu_util, 87);
  assert.equal(snap.colab?.returncode, null);
  assert.equal(snap.colab?.final_sync_ok, null);
  assert.equal(snap.colab?.rclone_purged, false);
  assert.equal(ser(snap, "train_ce").last, 2.5);
  assert.ok(snap.events.some((e) => e.level === "warn"));
  const summary = buildSummaryText(snap);
  assert.match(summary, /Colab: RUNNING/);
  assert.match(summary, /GPU 87%/);
  assert.match(summary, /VRAM 12345 MB/);
});

test("Tier 1 @@meta/@@metric/@@gate/@@table/@@artifact", () => {
  const lines = [
    '@@meta {"run":"r1","stage":"s","xKey":"epoch","xLabel":"Epoch","targets":{"val_loss":{"lt":0.5,"label":"<0.5"}},"units":{"val_loss":"nats"},"groups":{"acc":"quality"},"bestStep":3,"totalSteps":10}',
    '@@metric {"step":1,"group":"train","loss":2.0,"lr":0.001}',
    '@@metric {"step":2,"group":"train","loss":1.5,"lr":0.0005}',
    '@@metric {"step":1,"val_loss":0.9,"acc":0.5}',
    '@@metric {"step":2,"val_loss":0.4,"acc":0.7,"bad":null}',
    '@@gate {"name":"finite","pass":true,"suite":"sanity","value":1,"step":2}',
    '@@gate {"name":"parity","status":"fail","value":"2.1e-3","target":"<1e-4"}',
    '@@gate {"name":"parity","status":"warn","value":"5e-4"}',
    '@@table {"title":"Ablation","columns":["arm","ce"],"rows":[{"arm":"a","ce":1.2},["b",1.1]],"highlightBest":{"ce":"min"}}',
    '@@artifact {"label":"curve","path":"figs/curve.png","step":2}',
    "plain stdout line that should not matter",
  ];
  const state = createParserState({ sourcePath: "/x/run.exp.jsonl" });
  const snap = feedLines(state, lines);
  assert.equal(snap.kind, "protocol_jsonl");
  assert.equal(snap.meta.run, "r1");
  assert.equal(snap.meta.xKey, "epoch");
  assert.equal(snap.meta.bestStep, 3);
  assert.equal(snap.meta.totalSteps, 10);
  assert.deepEqual(snap.meta.targets?.val_loss, { lt: 0.5, label: "<0.5" });
  assert.equal(ser(snap, "train/loss").points.length, 2);
  assert.equal(ser(snap, "train/loss").label, "loss");
  assert.equal(ser(snap, "train/loss").group, "train");
  assert.equal(ser(snap, "val_loss").unit, "nats");
  assert.equal(ser(snap, "val_loss").target?.lt, 0.5);
  assert.equal(ser(snap, "val_loss").bestVal, 0.4);
  assert.equal(ser(snap, "acc").group, "quality");
  assert.equal(ser(snap, "acc").bestVal, 0.7);
  assert.ok(!("bad" in snap.series));
  const finite = snap.gates.find((g) => g.name === "finite");
  assert.equal(finite?.status, "pass");
  assert.equal(finite?.suite, "sanity");
  // gates upsert by id
  assert.equal(snap.gates.filter((g) => g.name === "parity").length, 1);
  assert.equal(snap.gates.find((g) => g.name === "parity")?.status, "warn");
  const t = snap.tables[0];
  assert.equal(t?.title, "Ablation");
  assert.deepEqual(t?.rows, [
    { arm: "a", ce: 1.2 },
    { arm: "b", ce: 1.1 },
  ]);
  assert.deepEqual(t?.highlightBest, { ce: "min" });
  assert.equal(snap.artifacts[0]?.path, "figs/curve.png");
  assert.equal(snap.artifacts[0]?.mimeHint, "image/png");
  assert.equal(snap.parseStats.protocolLines, 10);
  assert.equal(snap.parseStats.totalLines, 11);
  // direct line parser
  const ev = parseProtocolLine('@@metric {"epoch":4,"loss":1}', { xKey: "epoch" });
  assert.deepEqual(ev, { type: "metric", step: 4, values: { loss: 1 } });
  assert.equal(parseProtocolLine("@@metric {not json"), null);
  assert.equal(parseProtocolLine("hello world"), null);
  assert.equal(parseProtocolLine("user@@metric {}"), null);
});

test("malformed input never throws", () => {
  const junk = [
    "@@metric {oops",
    "@@gate {}",
    "@@table 12",
    "{broken json",
    '{"a": NaN, "b": Infinity, "step": 1, "c": 3}',
    "\u001b[31mERROR\u001b[0m something exploded",
    "[Stage1 xx/yy] z=",
    "loss=nan lr=inf",
    "\u0000\u0001\u0002",
    "x".repeat(50000),
  ];
  const snap = feedLines(createParserState({ sourcePath: "/x/junk.log" }), junk);
  assert.equal(snap.parseStats.totalLines, junk.length);
  assert.equal(ser(snap, "c").last, 3);
  assert.ok(snap.events.some((e) => e.level === "error" && /exploded/.test(e.text)));
  assert.ok(snap.events.some((e) => /malformed protocol/.test(e.text)));
  for (const l of snap.rawTail) assert.ok(l.length <= 601);
  // malformed json documents
  for (const [name, body] of [
    ["a.json", "{not json"],
    ["a.live.json", ""],
    ["colab_job_status.json", '{"state": '],
    ["b.json", "[1,2,"],
    ["c.json", "null"],
    ["d.json", '"str"'],
  ] as const) {
    const s = parseDocument(body, { sourceName: name });
    assert.equal(typeof s.cursor, "number", name);
    assert.deepEqual(Object.keys(s.series), []);
  }
  assert.ok(parseDocument("{not json", { sourceName: "a.json" }).events.some((e) => e.level === "error"));
  // python NaN literals are tolerated
  const nan = parseDocument('{"history":[{"epoch":1,"loss":NaN,"acc":0.5},{"epoch":2,"loss":1.0,"acc":0.6}]}', { sourceName: "r.json" });
  assert.equal(ser(nan, "acc").points.length, 2);
  assert.equal(ser(nan, "loss").points.length, 1);
});

test("columnar + top-level array json + implicit steps", () => {
  const col = parseDocument('{"epoch":[1,2,3],"loss":[3,2,1],"acc":[0.1,0.2,null]}', { sourceName: "c.json" });
  assert.deepEqual(ser(col, "loss").points.map((p) => p.x), [1, 2, 3]);
  assert.equal(ser(col, "acc").points.length, 2);
  const arr = parseDocument('[{"loss":3},{"loss":2},{"loss":1}]', { sourceName: "a.json" });
  assert.deepEqual(ser(arr, "loss").points.map((p) => p.x), [1, 2, 3]);
  const jl = parseDocument('{"step":10,"loss":1}\n{"step":20,"loss":0.5}\n', { sourceName: "m.jsonl" });
  assert.deepEqual(ser(jl, "loss").points.map((p) => p.x), [10, 20]);
  const keras = parseDocument("Epoch 1/5 - loss: 0.9 - acc: 0.5\nEpoch 2/5 - loss: 0.7 - acc: 0.6\n", { sourceName: "k.log" });
  assert.deepEqual(ser(keras, "loss").points.map((p) => p.x), [1, 2]);
  assert.equal(keras.meta.totalSteps, 5);
  const ep = parseDocument("ep 3/50 loss=0.1 val=1.5e-3\n", { sourceName: "j.log" });
  assert.equal(ser(ep, "val").last, 1.5e-3);
});

// ---------------------------------------------------------------------------
// Facets, anomalies, downsampling, summary
// ---------------------------------------------------------------------------

function makeSeries(key: string, vals: number[]): SeriesData {
  const points = vals.map((v, i) => ({ x: i, v }));
  return { key, label: key, group: "", points, min: Math.min(...vals), max: Math.max(...vals), last: vals[vals.length - 1] };
}

test("buildFacets: lr isolation, >20x split, prefix clustering", () => {
  const s: Record<string, SeriesData> = {
    lr: makeSeries("lr", [1e-3, 5e-4, 1e-4, 1e-5]),
    learning_rate_x: makeSeries("learning_rate_x", [1e-3, 1e-4, 1e-5]),
    train_loss: makeSeries("train_loss", [5, 4, 3]),
    train_mse: makeSeries("train_mse", [0.05, 0.04, 0.03]),
    val_loss: makeSeries("val_loss", [5, 4, 3]),
    a_corr: makeSeries("a_corr", [0.1, 0.2, 0.3]),
    a_corr2: makeSeries("a_corr2", [0.3, 0.4, 0.5]),
    zzz: makeSeries("zzz", [1, 2, 3]),
  };
  const f = buildFacets(s);
  const of = (k: string) => f.find((x) => x.seriesKeys.includes(k));
  assert.equal(of("lr")?.id, "lr");
  assert.equal(of("lr")?.logScaleDefault, true);
  assert.equal(of("lr"), of("learning_rate_x"));
  assert.notEqual(of("train_loss")?.id, of("train_mse")?.id);
  assert.notEqual(of("train_loss"), of("val_loss"));
  assert.equal(of("zzz")?.id, "other");
  assert.deepEqual(of("a_corr")?.yBounds, [-1, 1]);
  assert.equal(f.findIndex((x) => x.id.startsWith("train")) < f.findIndex((x) => x.id === "lr"), true);
});

test("computeAnomalyIndices flags spikes but not level shifts", () => {
  const base = Array.from({ length: 60 }, (_, i) => 5 - i * 0.05 + (i % 2) * 0.01);
  const spiky = base.slice();
  spiky[30] = 40;
  assert.deepEqual(computeAnomalyIndices(spiky), [30]);
  assert.deepEqual(computeAnomalyIndices(base), []);
  const step = [...Array.from({ length: 30 }, () => 1e-3), ...Array.from({ length: 30 }, () => 1e-4)];
  assert.deepEqual(computeAnomalyIndices(step), []);
  assert.deepEqual(computeAnomalyIndices([1, 2, 3]), []);
  assert.deepEqual(computeAnomalyIndices(spiky.map((v, i) => ({ x: i, v }))), [30]);
});

test("downsampleSnapshot: bounded, keeps extrema/last/spike, <400KiB, non-mutating", () => {
  const n = 50_000;
  const lines: string[] = [];
  for (let i = 1; i <= n; i++) {
    const loss = 5 / Math.sqrt(i) + (i === 20_000 ? 30 : 0);
    lines.push(`@@metric {"step":${i},"loss":${loss},"acc":${(i % 100) / 100},"lr":${1e-3 * 0.9999 ** i}}`);
  }
  const full = feedLines(createParserState({ sourcePath: "/x/big.exp.jsonl" }), lines);
  assert.equal(ser(full, "loss").points.length, n);
  const snap = downsampleSnapshot(full, 300);
  assert.equal(ser(full, "loss").points.length, n, "input must not be mutated");
  const lp = ser(snap, "loss").points;
  assert.ok(lp.length <= 330 && lp.length >= 100, `got ${lp.length}`);
  assert.equal(lp[0]?.x, 1);
  assert.equal(lp[lp.length - 1]?.x, n);
  assert.ok(lp.some((p) => p.x === 20_000), "spike kept");
  assert.equal(ser(snap, "loss").max, ser(full, "loss").max);
  assert.ok(lp.every((p, i) => i === 0 || p.x > (lp[i - 1] as { x: number }).x));
  assert.ok(JSON.stringify(snap).length < 400 * 1024);
  // tiny budgets still hold the byte cap even with huge series counts
  const many: string[] = [];
  for (let i = 1; i <= 4000; i++) {
    const kv = Array.from({ length: 60 }, (_, k) => `"m${k}":${Math.sin(i / (k + 3))}`).join(",");
    many.push(`@@metric {"step":${i},${kv}}`);
  }
  const big = downsampleSnapshot(feedLines(createParserState({ sourcePath: "/x/many.exp.jsonl" }), many), 2000);
  assert.ok(JSON.stringify(big).length < 400 * 1024, `size ${JSON.stringify(big).length}`);
});

test("buildSummaryText + sparkline", () => {
  assert.equal(sparkline([1, 2, 3, 4, 5, 6, 7, 8], 8), "▁▂▃▄▅▆▇█");
  assert.equal(sparkline([3, 3, 3]), "▄▄▄");
  assert.equal(sparkline([]), "");
  assert.equal(sparkline(Array.from({ length: 1000 }, (_, i) => i), 10).length, 10);
  const lines = [
    '@@meta {"run":"demo","totalSteps":100,"targets":{"loss":{"lt":0.5}}}',
    ...Array.from({ length: 40 }, (_, i) => `@@metric {"step":${i + 1},"loss":${2 / (i + 1)},"lr":${1e-3 / (i + 1)}}`),
    '@@gate {"name":"stable","pass":false,"suite":"qa","value":"nan"}',
    "WARNING: something odd",
  ];
  const snap = feedLines(createParserState({ sourcePath: "/x/demo.agvlog" }), lines, {
    session: "s",
    state: "RUNNING",
    gpu_util: 50,
    mem_used_mb: 1000,
    power_w: 100,
    synced_count: 2,
    rclone_purged: false,
  });
  const text = buildSummaryText(snap);
  assert.match(text, /run=demo/);
  assert.match(text, /Colab: RUNNING/);
  assert.match(text, /step 40\/100 \(40%\)/);
  assert.match(text, /loss 0\.05 [▁▂▃▄▅▆▇█]+ .*✓ <0\.0*5?/);
  assert.match(text, /Gates: 0 pass · 0 warn · 1 fail/);
  assert.match(text, /✗ qa\/stable/);
  assert.match(text, /WARN L\d+: WARNING: something odd/);
  assert.ok(text.length < 6000);
  // bounded even for huge series counts
  const many = feedLines(
    createParserState({ sourcePath: "/x/many.log" }),
    Array.from({ length: 300 }, (_, i) => `@@metric {"step":1,"m${i}":${i}}`),
  );
  assert.ok(buildSummaryText(many).length < 6000);
  assert.match(buildSummaryText(many), /more series/);
});

// ---------------------------------------------------------------------------
// Tailer
// ---------------------------------------------------------------------------

test("SourceTailer: incremental append, partial lines, truncation", async () => {
  const dir = tmpDir("tail");
  const f = path.join(dir, "train.log");
  fs.writeFileSync(f, "[Stage1  50/100] train_ce=2.0 lr=1e-3\n[Stage1  100/100] train_ce=1.");
  const t = new SourceTailer(f);
  const s1 = await t.poll();
  assert.equal(ser(s1, "train_ce").points.length, 1, "partial trailing line must be buffered");
  assert.equal(s1.cursor, fs.statSync(f).size);
  assert.equal(t.changed, true);
  const s1b = await t.poll();
  assert.equal(t.changed, false);
  assert.equal(s1b, s1, "unchanged poll reuses snapshot");

  fs.appendFileSync(f, "5\n[Gate] done 世界 ok\n");
  const s2 = t.pollSync();
  assert.deepEqual(ser(s2, "train_ce").points.map((p) => p.v), [2.0, 1.5]);
  assert.equal(t.changed, true);

  // multibyte char split across reads
  const buf = Buffer.from("世界\n", "utf8");
  fs.appendFileSync(f, buf.subarray(0, 2));
  t.pollSync();
  fs.appendFileSync(f, buf.subarray(2));
  const s3 = t.pollSync();
  assert.ok(s3.rawTail.includes("世界"), `tail=${JSON.stringify(s3.rawTail)}`);

  // maxBytes backlog
  const s4a = t.pollSync({ maxBytes: 1 });
  assert.equal(s4a.cursor, s4a.fileSize);
  fs.appendFileSync(f, "[Stage1 100/100] train_ce=1.2\n".repeat(3));
  const before = t.cursor;
  const s4 = t.pollSync({ maxBytes: 10 });
  assert.equal(s4.cursor, before + 10);
  assert.ok(s4.fileSize > s4.cursor);
  const s5 = t.pollSync({ maxBytes: 1 << 20 });
  assert.equal(s5.cursor, s5.fileSize);

  // truncation / rotation
  fs.writeFileSync(f, "[Stage1  50/100] train_ce=9.0\n");
  const s6 = t.pollSync();
  assert.equal(s6.truncated, true);
  assert.deepEqual(ser(s6, "train_ce").points.map((p) => p.v), [9.0]);

  // cursor=0 forces re-read
  const s7 = t.pollSync({ cursor: 0 });
  assert.equal(s7.truncated, false);
  assert.deepEqual(ser(s7, "train_ce").points.map((p) => p.v), [9.0]);

  // missing file is reported, not thrown
  fs.rmSync(f);
  const s8 = t.pollSync();
  assert.ok(s8.events.some((e) => e.level === "error" && /cannot read/.test(e.text)));
  fs.rmSync(dir, { recursive: true, force: true });
});

test("SourceTailer: huge-file initial window skips partial head", () => {
  const dir = tmpDir("tailwin");
  const f = path.join(dir, "big.log");
  const lines = Array.from({ length: 2000 }, (_, i) => `[Stage1 ${i + 1}/2000] train_ce=${(2000 - i) / 1000}`);
  fs.writeFileSync(f, `${lines.join("\n")}\n`);
  const t = new SourceTailer(f, { initialMaxBytes: 4096 });
  const s = t.pollSync();
  assert.equal(s.truncated, true);
  const pts = ser(s, "train_ce").points;
  assert.ok(pts.length < 200 && pts.length > 50);
  assert.equal(pts[pts.length - 1]?.x, 2000);
  assert.ok(pts.every((p) => Number.isInteger(p.x)), "no half-parsed first line");
  assert.equal(s.cursor, s.fileSize);
  fs.rmSync(dir, { recursive: true, force: true });
});

test("SourceTailer: json reload + colab sibling pairing", () => {
  const dir = tmpDir("pair");
  const log = path.join(dir, "job_abc.log");
  const status = path.join(dir, "colab_job_status.json");
  fs.writeFileSync(log, "[Stage1  50/100] train_ce=2.0 (400.0 ms/step, 1000 tok/s)\n");
  fs.writeFileSync(status, JSON.stringify({ session: "abc", state: "RUNNING", gpu_util: 70, mem_used_mb: 5000, power_w: 200 }));
  const t = new SourceTailer(log);
  assert.equal(t.statusPath, status);
  const s1 = t.pollSync();
  assert.equal(s1.colab?.state, "RUNNING");
  assert.equal(s1.colab?.gpu_util, 70);
  // status changes with no new log bytes -> fresh snapshot
  fs.writeFileSync(status, JSON.stringify({ session: "abc", state: "COMPLETED", returncode: 0, gpu_util: 0, rclone_purged: true }));
  const future = new Date(Date.now() + 5000);
  fs.utimesSync(status, future, future);
  const s2 = t.pollSync();
  assert.equal(s2.colab?.state, "COMPLETED");
  assert.equal(s2.colab?.rclone_purged, true);
  // mismatched session is not paired
  fs.writeFileSync(status, JSON.stringify({ session: "other", state: "FAILED" }));
  fs.utimesSync(status, new Date(Date.now() + 9000), new Date(Date.now() + 9000));
  const t2 = new SourceTailer(log);
  assert.equal(t2.pollSync().colab, undefined);
  // explicit disable
  assert.equal(new SourceTailer(log, { statusPath: null }).statusPath, undefined);

  // JSON kinds reload whole file and survive a partial write
  const live = path.join(dir, "x.live.json");
  fs.writeFileSync(live, JSON.stringify({ history: [{ epoch: 1, loss: 2 }] }));
  const tj = new SourceTailer(live);
  assert.equal(tj.pollSync().kind, "live_json");
  assert.equal(ser(tj.pollSync(), "loss").points.length, 1);
  assert.equal(tj.changed, false);
  fs.writeFileSync(live, JSON.stringify({ history: [{ epoch: 1, loss: 2 }, { epoch: 2, loss: 1 }] }));
  fs.utimesSync(live, new Date(Date.now() + 3000), new Date(Date.now() + 3000));
  assert.equal(ser(tj.pollSync(), "loss").points.length, 2);
  assert.equal(tj.changed, true);
  fs.writeFileSync(live, '{"history": [{"epoch": 1, "loss"');
  fs.utimesSync(live, new Date(Date.now() + 6000), new Date(Date.now() + 6000));
  const sBad = tj.pollSync();
  assert.equal(ser(sBad, "loss").points.length, 2, "keeps last good snapshot");
  assert.ok(sBad.events.some((e) => e.level === "error"));
  fs.rmSync(dir, { recursive: true, force: true });
});

// ---------------------------------------------------------------------------
// Discovery
// ---------------------------------------------------------------------------

test("discoverSources: bounded scan, sibling pairing, symlink cycles", () => {
  const ws = tmpDir("ws");
  const sess = path.join(ws, "cache", "colab_tasks", "sess1");
  fs.mkdirSync(sess, { recursive: true });
  fs.writeFileSync(path.join(sess, "job_sess1.log"), "[Stage1 1/2] train_ce=1\n");
  fs.writeFileSync(path.join(sess, "colab_job_status.json"), JSON.stringify({ session: "sess1", state: "RUNNING" }));
  const orphan = path.join(ws, "cache", "colab_tasks", "sess2");
  fs.mkdirSync(orphan);
  fs.writeFileSync(path.join(orphan, "colab_job_status.json"), JSON.stringify({ session: "sess2", state: "FAILED" }));
  const measured = path.join(ws, "artifacts", "proj", "measured");
  fs.mkdirSync(measured, { recursive: true });
  fs.writeFileSync(path.join(measured, "a.live.json"), JSON.stringify({ history: [{ epoch: 1, loss: 1 }] }));
  fs.writeFileSync(path.join(measured, "run.exp.jsonl"), '@@metric {"step":1,"loss":1}\n');
  fs.writeFileSync(path.join(measured, "notes.md"), "x");
  fs.symlinkSync(measured, path.join(measured, "loop")); // cycle
  fs.symlinkSync(path.join(ws, "artifacts"), path.join(measured, "up")); // bigger cycle
  fs.writeFileSync(path.join(ws, "package.json"), "{}");
  fs.writeFileSync(path.join(ws, "results.json"), '{"a":1}');
  const old = new Date(Date.now() - 100_000);
  fs.utimesSync(path.join(measured, "a.live.json"), old, old);

  const src = discoverSources({ workspace: ws });
  const byBase = (n: string) => src.filter((s) => path.basename(s.path) === n);
  assert.equal(byBase("a.live.json").length, 1, "cycles must not duplicate files");
  assert.equal(byBase("a.live.json")[0]?.kind, "live_json");
  assert.equal(byBase("run.exp.jsonl")[0]?.kind, "protocol_jsonl");
  assert.equal(byBase("notes.md").length, 0);
  assert.equal(byBase("package.json").length, 0);
  assert.equal(byBase("results.json").length, 1);
  const job = byBase("job_sess1.log")[0];
  assert.ok(job);
  assert.equal(job.kind, "train_log");
  assert.equal(job.siblingStatusPath, path.join(sess, "colab_job_status.json"));
  assert.equal(job.state, "RUNNING");
  assert.equal(job.workspace, fs.realpathSync(ws) === ws ? ws : ws);
  assert.ok(job.label.includes("sess1"));
  const statuses = byBase("colab_job_status.json");
  assert.equal(statuses.length, 1, "paired status is folded into its log");
  assert.equal(statuses[0]?.kind, "colab_status");
  assert.equal(statuses[0]?.state, "FAILED");
  // sorted by mtime desc, ids unique
  for (let i = 1; i < src.length; i++) assert.ok((src[i - 1] as { mtimeMs: number }).mtimeMs >= (src[i] as { mtimeMs: number }).mtimeMs);
  assert.equal(new Set(src.map((s) => s.id)).size, src.length);
  assert.ok(discoverSources({ workspace: ws, maxFiles: 2 }).length <= 2);
  assert.equal(resolveWorkspaceRoot(ws), ws);
  assert.ok(fs.existsSync(resolveWorkspaceRoot("/definitely/not/here")));
  fs.rmSync(ws, { recursive: true, force: true });
});

test("multi-stage JSON histories: stage2-only & dual stage1+stage2", () => {
  const stage2Only = parseDocument(
    JSON.stringify({
      arm_name: "pilot_v32",
      history: [],
      stage2_history: [
        { epoch: 1, train_loss: 0.42, crps: 0.21 },
        { epoch: 2, train_loss: 0.31, crps: 0.16 },
      ],
    }),
    { sourceName: "pilot_v32.json" },
  );
  assert.equal(ser(stage2Only, "train_loss").points.length, 2);
  assert.equal(ser(stage2Only, "crps").last, 0.16);
  assert.equal(stage2Only.meta.run, "pilot_v32");

  const dualStage = parseDocument(
    JSON.stringify({
      arm_name: "dual_v31",
      history: [
        { epoch: 1, train_loss: 1.5, valid_score: 0.9 },
        { epoch: 2, train_loss: 1.1, valid_score: 0.7 },
      ],
      stage2_history: [
        { epoch: 1, crps: 0.3 },
        { epoch: 2, crps: 0.2 },
      ],
    }),
    { sourceName: "dual_results.json" },
  );
  assert.equal(ser(dualStage, "train_loss").points.length, 2);
  assert.equal(ser(dualStage, "valid_score").last, 0.7);
  assert.equal(ser(dualStage, "stage2/crps").points.length, 2);
  assert.equal(ser(dualStage, "stage2/crps").last, 0.2);
});

test("heuristic log parser ignores startup/prose dataset counts & resume lines and tracks best@", () => {
  const lines = [
    "[05:12:10] Step 1: build_multibasin_full_pack.py (HDF5 single-thread safe)...",
    "[05:15:05] Built NATL60 600x600 in 173.1s: SWOT pts=8,383,068, Nadir pts=365,559 (geosat2=50,507)",
    "[05:16:21] Built Agulhas LLC4320 pack in 74.5s: total=415 (train=316, valid=14, buffer=6, test=79)",
    "[resume] Loaded /tmp/ckpt_latest.pt (next_ep=23, best=0.6406@22, in_decay=False)",
    "[v3_multiscale_full] ep 1/55 lr=3.00e-04 loss=5.0105 valid=1.6177 vort_r=0.081 (best=1.6177@1) 889.3s",
    "[v3_multiscale_full] ep 2/55 lr=3.00e-04 loss=3.4933 valid=1.9021 vort_r=0.110 (best=1.6177@1) 630.0s",
  ];
  const snap = parseDocument(lines.join("\n"), { sourceName: "remote.log" });
  for (const noisy of ["pts", "geosat2", "total", "train", "buffer", "test", "next_ep"]) {
    assert.ok(!(noisy in snap.series), `unexpected noisy series: ${noisy}`);
  }
  assert.deepEqual(
    ser(snap, "valid").points.map((p) => p.v),
    [1.6177, 1.9021],
  );
  assert.deepEqual(
    ser(snap, "loss").points.map((p) => p.x),
    [1, 2],
  );
  assert.equal(snap.meta.xKey, "epoch");
  assert.equal(snap.meta.totalSteps, 55);
  assert.equal(snap.meta.bestStep, 1);
});

test("discoverSources discovers pilot/remote files inside artifacts/*/cache", () => {
  const ws = tmpDir("ws-cache");
  const artCache = path.join(ws, "artifacts", "myproj", "cache");
  fs.mkdirSync(artCache, { recursive: true });
  const pilot = path.join(artCache, "pilot_v32.json");
  const rlog = path.join(artCache, "remote.log");
  fs.writeFileSync(pilot, JSON.stringify({ stage2_history: [{ epoch: 1, crps: 0.1 }] }));
  fs.writeFileSync(rlog, "[run] ep 1/10 loss=0.5\n");
  // Non-report JSON in non-dataDir cache should still be filtered out unless named accordingly
  fs.writeFileSync(path.join(artCache, "random_weights_meta.json"), "{}");

  const src = discoverSources({ workspace: ws });
  const paths = new Set(src.map((s) => s.path));
  assert.ok(paths.has(pilot), "pilot JSON inside artifacts/*/cache must be discovered");
  assert.ok(paths.has(rlog), ".log inside artifacts/*/cache must be discovered");
  assert.ok(!paths.has(path.join(artCache, "random_weights_meta.json")));
  fs.rmSync(ws, { recursive: true, force: true });
});

test("discoverSources scans LOG_LENS_EXTRA_ROOTS alongside workspace roots", () => {
  const ws = tmpDir("ws-main");
  const extra = tmpDir("ws-extra");
  const measured = path.join(ws, "artifacts", "proj_a", "measured");
  const extraRuns = path.join(extra, "runs");
  fs.mkdirSync(measured, { recursive: true });
  fs.mkdirSync(extraRuns, { recursive: true });

  const localFile = path.join(measured, "exp_results.live.json");
  const extraFile = path.join(extraRuns, "cloud_train.log");
  fs.writeFileSync(localFile, JSON.stringify({ history: [{ epoch: 1, loss: 0.4 }] }));
  fs.writeFileSync(extraFile, "[Stage1 1/10] loss=0.5\n");

  const prevExtra = process.env.LOG_LENS_EXTRA_ROOTS;
  process.env.LOG_LENS_EXTRA_ROOTS = extra;
  try {
    const src = discoverSources({ workspace: ws });
    const paths = new Set(src.map((s) => s.path));
    assert.ok(paths.has(localFile));
    assert.ok(paths.has(extraFile));
  } finally {
    if (prevExtra === undefined) delete process.env.LOG_LENS_EXTRA_ROOTS;
    else process.env.LOG_LENS_EXTRA_ROOTS = prevExtra;
    fs.rmSync(ws, { recursive: true, force: true });
    fs.rmSync(extra, { recursive: true, force: true });
  }
});

// ---------------------------------------------------------------------------
// Browser safety
// ---------------------------------------------------------------------------

test("parser/* is browser-safe (no node:* imports)", () => {
  const dir = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "src", "core", "parser");
  const files = fs.readdirSync(dir).filter((n) => n.endsWith(".ts"));
  assert.ok(files.length >= 4);
  for (const f of files) {
    const src = fs.readFileSync(path.join(dir, f), "utf8");
    assert.ok(!/from\s+["']node:/.test(src) && !/require\(["']node:/.test(src) && !/import\(["']node:/.test(src), `${f} imports node:*`);
    assert.ok(!/\b(?:enum|namespace)\s+\w+\s*\{/.test(src.replace(/\/\/.*$/gm, "")), `${f} uses enum/namespace`);
  }
});
