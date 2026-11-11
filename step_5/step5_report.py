"""Step 5 report: collects the Raspberry Pi results (results/pi), the Kaggle TFLite export (results/kaggle) and
the on-device TinyML baseline (results/pi/baseline) into results/STEP5_REPORT.md + results/summary.csv.
Standard library only (runs on the PC).    python step5_report.py
"""
from __future__ import annotations

import csv
import glob
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
PI = RES / "pi"
KAG = RES / "kaggle" / "step_5_results" / "tflite"
STEP4 = HERE.parent / "step_4" / "results" / "summary.csv"
BUDGET = json.loads((HERE.parent / "step_0" / "device_budgets.json").read_text())["devices"]
SHORT = {"tinystories-1m": "1M", "tinystories-3m": "3M", "tinystories-8m": "8M"}
ORDER = ["esp32s3", "esp32s3_kd", "rpi3bplus_kv8", "F30", "F30_kd", "F20", "F20_kd", "F15", "F15_kd", "F12", "F12_kd",
         "F20_T25", "F20_T25_kd"]


def load(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def key(r):
    return (list(SHORT).index(r["model"]), ORDER.index(r["config"]) if r["config"] in ORDER else 99)


def kb(b):
    return f"{b / 1024:.1f}"


def f(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def main():
    exp = {(r["model"], r["config"]): r for r in load(PI / "export" / "export.json", [])}
    val = {(r["model"], r["config"]): r for r in load(PI / "validate" / "validate.json", [])}
    ppl = {}
    for r in load(PI / "ppl" / "ppl.json", []):
        ppl[(r["model"], r["config"], r["act"])] = r
    bench = load(PI / "bench" / "bench.json", [])
    bt = {(r["model"], r["config"], r["impl"], r["act"]): r for r in bench if not r.get("long")}
    blong = {(r["model"], r["config"]): r for r in bench if r.get("long")}
    kbn = load(PI / "kbench" / "kbench.json", [])
    var = load(PI / "variants" / "variants.json", [])
    mem = {(r["model"], r["config"]): r for r in load(PI / "mem" / "mem.json", [])}
    base = load(PI / "baseline" / "baseline.json", [])
    s4 = {}
    if STEP4.exists():
        for r in csv.DictReader(open(STEP4)):
            s4[(r["model"], r["config"])] = r
            if r.get("kd_val_ppl_with_kv"):
                s4[(r["model"], r["config"] + "_kd")] = dict(r, tf_val_ppl_with_kv=r["kd_val_ppl_with_kv"])
    tfl = {}
    for p in glob.glob(str(KAG / "*_tflite.json")):
        r = load(p)
        tfl[r["model"]] = r

    md = ["# Step 5 — Edge-aware deployment (N4): results", "",
          "Device: **Raspberry Pi 4 Model B** (4× Cortex-A72 @ 1.8 GHz, 2 GB, NEON without SDOT), Raspberry Pi OS "
          "(2026-10-06, kernel 6.18 aarch64), gcc 14.2 `-O3 -mcpu=cortex-a72`. The paper's device table names a Pi 3 B+ "
          "(Cortex-A53); by the user's decision every measured number here is labelled **Pi 4**. ESP32-S3: no board, "
          "so only exact byte counts (arena / flash) are reported for it — no ESP-NN or CCOUNT measurements.", "",
          "Timing: one core (core 3) pinned, 0.5 s warm-up so the `ondemand` governor is at 1.8 GHz, median of 5 runs "
          "of 256 greedy tokens from BOS; cycles / instructions from the Cortex-A72 PMU (`perf_event_open`, user space). "
          "Work log with every step and decision: `step_5/STEP5_LOG.md`.", ""]

    # ------------------------------------------------------------------ correctness
    md += ["## 1. Correctness: the C runtime reproduces Step 4", "",
           "Logits on the 512-token validation stream (256 for the full-cache Pi scheme) vs Step 4's NumPy "
           "`CompactDecoder` re-run on the Pi, and held-out PPL (512 windows × 256 tokens) vs Step 4's simulated value.", ""]
    rows = []
    for k in sorted(val, key=lambda k: key(dict(model=k[0], config=k[1]))):
        v = val[k]
        p32, p8 = ppl.get(k + ("f32",)), ppl.get(k + ("a8",))
        s4v = s4.get(k, {}).get("tf_val_ppl_with_kv")
        rows.append([SHORT[k[0]], k[1], f(v.get("step4_ppl_decoder"), 4), f(v["ref_ppl"], 4), f(v["neon_f32"]["ppl"], 4),
                     f"{v['neon_f32']['max_abs_dlogit']:.1e}", f(v["neon_f32"]["argmax_agree"], 4),
                     f(float(s4v), 3) if s4v else "–", f(p32["ppl"], 3) if p32 else "–",
                     f(p8["ppl"], 3) if p8 else "–",
                     (f"{100 * (p8['ppl'] / p32['ppl'] - 1):+.2f} %" if p8 and p32 else "–")])
    md += table(["model", "config", "stream PPL Step 4 (Kaggle)", "Step 4 decoder on Pi", "C runtime", "max abs dlogit",
                 "argmax agree", "held-out PPL Step 4", "held-out PPL C (W-only)", "held-out PPL C (W+A8)", "A8 cost"], rows)
    md += ["", "*W-only* = FP32 activations (the arithmetic Steps 2–4 evaluated). *W+A8* = activations quantized to INT8 per "
           "32-group inside the matvec kernels (runq.c style). Max |Δlogit| of 0.1–0.5 with identical PPL comes from INT4 "
           "KV-cache rounding boundaries: a different float summation order flips a key by one level (Step 4 saw the same "
           "vs TensorFlow).", ""]

    # ------------------------------------------------------------------ memory
    md += ["## 2. Static memory plan (17) and KV ring buffer (18)", "",
           "One tensor arena per model = persistent region (residual stream + every layer's KV ring: FP16 sinks + "
           "`window` slots, keys INT4 + INT8 outlier channels, values INT4/INT8 with per-(slot, head) scales) + transient "
           "activations placed by a liveness-based greedy first-fit planner. Two allocations at load time (weights file, "
           "arena); none per token.", ""]
    rows = []
    esp_s, pi_s = BUDGET["esp32s3"]["ram_S_bytes"], BUDGET["rpi3bplus"]["ram_S_bytes"]
    esp_f = BUDGET["esp32s3"]["storage_F_bytes"]
    for k in sorted(exp, key=lambda k: key(dict(model=k[0], config=k[1]))):
        if k[1].endswith("_kd"):
            continue
        e = exp[k]
        dev = "pi" if k[1] == "rpi3bplus_kv8" else "esp32"
        fits = (e["arena_bytes"] <= esp_s and e["file_bytes"] <= esp_f) if dev == "esp32" else e["arena_bytes"] <= pi_s
        m = mem.get(k)
        rows.append([SHORT[k[0]], k[1], "full" if e["full_cache"] else f"{e['sinks']}+{e['window']}", kb(e["file_bytes"]),
                     kb(e["kv_ring_bytes"]), kb(e["transient_naive_bytes"]), kb(e["transient_bytes"]), kb(e["arena_bytes"]),
                     ("ESP32 " if dev == "esp32" else "Pi ") + ("✓" if fits else "✗"),
                     f"{m['peak_rss_kb'] / 1024:.1f}" if m else "–"])
    md += table(["model", "config", "KV sinks+window", "file KB", "KV ring KB", "activations naive KB",
                 "activations planned KB", "arena KB", f"budget (ESP32 {esp_s // 1024} KB SRAM + {esp_f // 1048576} MB flash / Pi {pi_s // 1048576} MB)",
                 "Pi 4 peak RSS MB"], rows)
    md += [""]
    over = [(k, exp[k]) for k in sorted(exp, key=lambda k: key(dict(model=k[0], config=k[1])))
            if not k[1].endswith("_kd") and k[1] != "rpi3bplus_kv8" and exp[k]["file_bytes"] > esp_f]
    for k, e in over:
        meta = e["file_bytes"] - e["weight_bytes"]
        if e["weight_bytes"] <= esp_f:
            md += [f"* {SHORT[k[0]]} {k[1]} ✗: the weights ({e['weight_bytes']:,} B) fit the {esp_f:,} B flash budget, but the "
                   f"`.sajb` runtime metadata (header, layer / buffer / tensor tables, alignment: {meta:,} B) puts the file "
                   f"{e['file_bytes'] - esp_f:,} B over. Step 2's storage model counts weights only; a real ESP32 "
                   f"build must reserve this metadata in the flash budget."]
        else:
            md += [f"* {SHORT[k[0]]} {k[1]} ✗: {k[1]} is a compression-ratio scenario, not an ESP32 target "
                   f"({e['file_bytes'] / 1e6:.2f} MB of weights; only the arena fits the SRAM budget)."]
    if over:
        md += [""]
    if blong:
        md += ["**Ring buffer in use (1024 generated tokens, 4× the trained context; NEON, A8):** ms/token per 64-token "
               "bucket. Latency grows while the window fills, then stays flat — memory and time per token are constant "
               "however long the text gets.", ""]
        rows = []
        for k in sorted(blong, key=lambda k: key(dict(model=k[0], config=k[1]))):
            if k[1] not in ("esp32s3", "F20", "F20_T25"):
                continue
            b = blong[k]["ms_per_64_token_bucket"]
            rows.append([SHORT[k[0]], k[1]] + [f(x, 2) for x in b])
        md += table(["model", "config"] + [f"{64 * i}–{64 * i + 63}" for i in range(16)], rows) + [""]

    # ------------------------------------------------------------------ latency
    md += ["## 3. Latency on the Pi 4 (one core) — kernels (16)", ""]
    rows = []
    for k in sorted({(a, b) for a, b, _, _ in bt}, key=lambda k: key(dict(model=k[0], config=k[1]))):
        sc, nf, na = bt.get(k + ("scalar", "f32")), bt.get(k + ("neon", "f32")), bt.get(k + ("neon", "a8"))
        if not (sc and nf and na):
            continue
        p = na["profile_ms_per_token"]
        tot = sum(p.values()) or 1
        rows.append([SHORT[k[0]], k[1], f(sc["ms_per_token_median_run"]), f(nf["ms_per_token_median_run"]),
                     f(na["ms_per_token_median_run"]), f"{sc['ms_per_token_median_run'] / na['ms_per_token_median_run']:.1f}×",
                     f"{na['pmu']['cycles_per_token'] / 1e6:.2f}", f(na["pmu"]["ipc"], 2),
                     f"{1000 / na['ms_per_token_median_run']:.0f}",
                     " / ".join(f"{100 * p[c] / tot:.0f}" for c in ("attn_matvec", "attention_kv", "mlp_matvec", "classifier", "other"))])
    md += table(["model", "config", "scalar ms/tok", "NEON W-only ms/tok", "NEON W+A8 ms/tok", "speed-up", "Mcycles/tok (A8)",
                 "IPC (A8)", "tok/s (A8)", "time split % attn-mv / attn+KV / MLP-mv / classifier / other"], rows)
    md += ["", f"Pi budget (Step 0): {BUDGET['rpi3bplus']['latency_T_ms_per_token']} ms/token — every configuration is far "
           "below it on the Pi 4.", ""]

    # kernels
    if kbn:
        md += ["### Matvec kernels (K × N, random data; cycles per multiply-accumulate)", ""]
        ms = [r for r in kbn if r.get("sweep") == "model_shapes"]
        shapes = sorted({(r["K"], r["N"]) for r in ms}, key=lambda s: s[0] * s[1])
        rows = []
        for K, N in shapes:
            def g(bits, impl, act):
                for r in ms:
                    if (r["K"], r["N"], r["bits"], r["impl"], r["act"]) == (K, N, bits, impl, act):
                        return r["cycles_per_mac"]
            rows.append([f"{K}×{N}", f(g(32, "scalar", "f32"), 2), f(g(32, "neon", "f32"), 2)]
                        + [f(g(b, i, a), 2) for b in (8, 4, 3) for i, a in (("scalar", "a8"), ("neon", "f32"), ("neon", "a8"))])
        md += table(["K×N", "FP32 scalar", "FP32 NEON"] + [f"INT{b} {i} {a}" for b in (8, 4, 3)
                                                            for i, a in (("scalar", "A8"), ("NEON", "W-only"), ("NEON", "A8"))], rows)
        md += [""]

    # ------------------------------------------------------------------ shapes / depth vs width
    md += ["## 4. SIMD-friendly shapes and depth vs width pruning (15)", ""]
    shp = set()
    for p in glob.glob(str(PI / "export" / "*.plan.json")) + glob.glob(str(HERE / "results" / "pi" / "plans" / "*.json")):
        for s in load(p).get("shapes", []):
            shp.add((s["rows"], s["cols"]))
    md += ["Every matrix the runtime executes has rows and columns that are multiples of 32 (head_dim = group size = 32, "
           "hidden 352 / 512 / 704, SVD rank 128; head removal and block dropping keep that), so no kernel ever takes a "
           "remainder path: 4-row NEON blocking, 16-lane INT8 vectors and the 32-value unpack groups always divide evenly.", ""]
    rs = [r for r in kbn if r.get("sweep") == "rows"]
    if rs:
        rows = []
        for (bits, act) in ((8, "a8"), (4, "a8"), (3, "a8"), (8, "f32")):
            cells = []
            for N in range(248, 257):
                r = next((r for r in rs if r["N"] == N and r["bits"] == bits and r["act"] == act), None)
                cells.append(f(r["cycles_per_mac"], 3) if r else "–")
            rows.append([f"INT{bits} {act}"] + cells)
        md += ["Rows sweep (K = 256, NEON): cycles/MAC for N = 248 … 256 (multiples of 4 marked by the 4-row blocking).", ""]
        md += table(["kernel"] + [str(n) + (" ✓" if n % 4 == 0 else "") for n in range(248, 257)], rows) + [""]
    kf = [r for r in kbn if r.get("sweep") == "k_fp32"]
    if kf:
        md += ["FP32 K sweep (N = 256, NEON; K not a multiple of 8 hits the scalar tail):", ""]
        md += table(["K"] + [str(r["K"]) + (" ✓" if r["K"] % 8 == 0 else "") for r in kf],
                    [["cycles/MAC"] + [f(r["cycles_per_mac"], 3) for r in kf]]) + [""]
    if var:
        md += ["Depth vs width at matched parameter count (8M F30, all INT8, no retraining):", ""]
        b0 = var[0]
        rows = [[r["variant"], f"{r['block_params'] / 1e6:.3f}", f(r["ms_f32"]), f(r["ms_a8"]),
                 f"{100 * (1 - r['ms_a8'] / b0['ms_a8']):.1f} %", f(r["ppl_f32"], 3), kb(r["kv_ring_bytes"])] for r in var]
        md += table(["variant", "block params (M)", "ms/tok W-only", "ms/tok A8", "A8 time saved", "PPL (128 win)", "KV ring KB"], rows)
        md += [""]

    # ------------------------------------------------------------------ TinyML baseline
    md += ["## 5. TinyML baseline: standard TFLite / TensorFlow Lite Micro", "",
           "FP32 Step 0 models exported as a single-token decode step with the KV cache as input/output tensors "
           "(full 256-token FP32 or INT8 cache, static shapes). `dyn` = dynamic-range PTQ (INT8 weights), `int8` = "
           "full-integer PTQ (INT8 weights + activations + KV I/O). PPL on the first 128 held-out windows (Kaggle, "
           "TFLite interpreter); SAJA on the same 128 windows from the C runtime.", ""]
    rows = []
    for m in SHORT:
        t = tfl.get(m)
        if not t:
            continue
        for kind, v in t["variants"].items():
            # timing / error rows only (the TFLM-vs-LiteRT 8-window PPL cross-check rows share model + kind)
            bl = {r["runtime"]: r for r in base if r.get("model") == m and r.get("kind") == kind
                  and ("invoke_ms" in r or "ms_per_token_median_run" in r or "error" in r)}
            lr, tm = bl.get("litert"), bl.get("tflm")
            tm_ok = tm is not None and "ms_per_token_median_run" in tm
            rows.append([SHORT[m], f"TFLite {kind}", kb(v["bytes"]), f(v["ppl"], 3),
                         f(lr["invoke_ms"], 3) if lr else "–",
                         f(tm["ms_per_token_median_run"], 3) if tm_ok else ("not supported" if tm else "–"),
                         kb(tm["arena_used_bytes"]) if tm_ok else "–"])
        sub = {r["config"]: r for r in base if r.get("model") == m and r.get("runtime") == "saja"}
        for cfg in ("esp32s3", "F20", "F15"):
            s = sub.get(cfg)
            e = exp.get((m, cfg))
            b = bt.get((m, cfg, "neon", "a8"))
            if e:
                rows.append([SHORT[m], f"SAJA {cfg} (W-only / A8)", kb(e["file_bytes"]),
                             (f(s["ppl_f32"], 3) + " / " + f(s["ppl_a8"], 3)) if s else "–", "–",
                             f(b["ms_per_token_median_run"], 3) if b else "–", kb(e["arena_bytes"])])
        rows.append(["", "", "", "", "", "", ""])
    md += table(["model", "deployment", "model KB", "PPL (128 win)", "LiteRT/XNNPACK ms/tok", "TFLM or SAJA ms/tok", "arena KB"], rows)
    md += ["", "Keras FP32 vs FP32 `.tflite` PPL (export sanity check): " + ", ".join(
        f"{SHORT[m]} {t['keras_fp32_ppl']:.4f} / {t['variants'].get('fp32', {}).get('ppl', float('nan')):.4f}" for m, t in tfl.items()), ""]

    # ------------------------------------------------------------------ thermal
    th = PI / "thermal_log.csv"
    if th.exists():
        lines = [ln.replace("\0", "") for ln in open(th, errors="replace")]       # NUL bytes from the power cut
        rows = [r for r in csv.DictReader(ln for ln in lines if ln.strip())
                if r.get("throttled_hex", "").startswith("0x") and r.get("temp_c") not in (None, "", "None")]
        temps = [float(r["temp_c"]) for r in rows]
        thr = sorted({r["throttled_hex"] for r in rows})
        md += ["## 6. Thermal state during the runs", "",
               f"{len(rows)} one-second samples: SoC temperature {min(temps):.1f}–{max(temps):.1f} °C "
               f"(median {st.median(temps):.1f} °C); firmware throttle flags seen: {', '.join(thr)} "
               f"({'no throttling or under-voltage' if thr == ['0x0'] else 'see below'}).", ""]
        flagged = [r for r in rows if r["throttled_hex"] != "0x0"]
        if flagged:
            import re
            import time as _t
            first = _t.strftime("%H:%M:%S", _t.localtime(float(flagged[0]["unix_time"])))
            timed = []                                  # timestamps of every timed measurement in the run logs
            for lg in ("bench.log", "phase2.log", "phase3.log"):
                if (PI / lg).exists():
                    timed += re.findall(r"^(\d\d:\d\d:\d\d) .*(?:ms/token|ms, arena \d)", (PI / lg).read_text(errors="replace"), re.M)
            last = max(timed) if timed else "?"
            md += [f"The first non-zero flag (`0x80000`, soft temperature limit occurred) appears at {first}; the last timed "
                   f"measurement (bench, kbench, variants, TFLite / TFLM timing) finished at {last}"
                   + (", so **every latency number above was measured without throttling**." if timed and last < first else ".")
                   + " After that only the untimed held-out PPL run was active: 3–4 parallel workers kept the passively "
                   "cooled Pi at 80–84 °C, a heat guard paused the workers at 82 °C (continued at 72 °C), and the "
                   "firmware's soft limit (bit 3, `0x80008`) capped the clock at times. A clock cap slows that run but "
                   "cannot change its PPL values, so its `seconds` field is not a speed measurement.", ""]

    # ------------------------------------------------------------------ limits
    md += ["## 7. What is and is not shown", "",
           "* Measured on a **Pi 4 (Cortex-A72)**, not the Pi 3 B+ (Cortex-A53) of the device table; the A72 is an "
           "out-of-order core and much faster per clock, so these latencies are not Pi 3 B+ latencies.",
           "* **ESP32-S3:** arena and file sizes are exact (same planner, same packed format), but no ESP-NN kernels, "
           "no CCOUNT cycles and no flash-streaming latency were measured (no board).",
           "* TFLite Micro on a Cortex-A core runs its portable reference kernels (CMSIS-NN is Cortex-M only, ESP-NN "
           "Xtensa only), so its latency is the reference-kernel latency.",
           "* The TFLite baseline uses the FP32 Step 0 models with TFLite's own quantizers; the −30 attention-mask bias "
           "(instead of −1e9) is the one change made so full-integer PTQ has a usable score scale.", ""]

    out = RES / "STEP5_REPORT.md"
    out.write_text("\n".join(md), encoding="utf-8")
    with open(RES / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "config", "file_bytes", "arena_bytes", "kv_ring_bytes", "heldout_ppl_f32", "heldout_ppl_a8",
                    "ms_scalar", "ms_neon_f32", "ms_neon_a8", "cycles_a8", "ipc_a8"])
        for k in sorted(exp, key=lambda k: key(dict(model=k[0], config=k[1]))):
            e = exp[k]
            g = lambda i, a: bt.get(k + (i, a), {})  # noqa: E731
            w.writerow([k[0], k[1], e["file_bytes"], e["arena_bytes"], e["kv_ring_bytes"],
                        ppl.get(k + ("f32",), {}).get("ppl"), ppl.get(k + ("a8",), {}).get("ppl"),
                        g("scalar", "f32").get("ms_per_token_median_run"), g("neon", "f32").get("ms_per_token_median_run"),
                        g("neon", "a8").get("ms_per_token_median_run"), g("neon", "a8").get("pmu", {}).get("cycles_per_token"),
                        g("neon", "a8").get("pmu", {}).get("ipc")])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
