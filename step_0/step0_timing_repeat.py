"""E4 (CLUSTERING_EXPERIMENTS.md): repeat the per-token latency estimate several times and with every
available C compiler, so speed claims are not drawn from one profiling run.

For every compiler found (gcc, clang, zig cc via `pip install ziglang`) the benchmark is built, the clustered
kernels are self-tested, and the kernel set needed for dense per-token latency (all weights in one format:
FP32 / INT8 / INT4 / INT3 / k-means 16 / k-means 8, all heads, FP32 KV cache, context 128) is timed in
--runs separate processes. Per run, per-token latency = sum of kernel medians (as in step0_build_lut.py).

Writes results/latency_lut/timing_repeat_<device>.{csv,json}

    python step0_timing_repeat.py --device local_pc --runs 5
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path

import step0_config as C
from step0_build_lut import HERE, cost, cpu_name, layer_options, model_fixed, variants

FORMATS = ["w32", "w8", "w4", "w3", "wk16", "wk8"]


def compilers():
    found = []
    for cc in ("gcc", "clang"):
        if shutil.which(cc):
            found.append((cc, [cc]))
    try:
        import ziglang  # noqa: F401
        found.append(("zig cc", [sys.executable, "-m", "ziglang", "cc"]))
    except ImportError:
        pass
    return found


def build(name, cc, out_dir: Path):
    exe = out_dir / (f"lut_bench_{name.replace(' ', '_')}" + (".exe" if os.name == "nt" else ""))
    libm = [] if os.name == "nt" else ["-lm"]
    for arch in (["-march=native"], ["-mcpu=native"], []):
        flags = ["-O3", f"-DGS={C.LUT_GROUP_SIZE}", *arch]
        r = subprocess.run(cc + flags + ["-o", str(exe), str(HERE / "lut_bench.c")] + libm, capture_output=True,
                           text=True)
        if r.returncode == 0:
            return exe, flags
    raise RuntimeError(f"{name}: build failed\n{r.stderr}")


def plan():
    """Per model and format: the kernel list of one layer (attn + mlp) and of the head."""
    out, kernels = {}, set()
    for name, cfg in C.MODELS.items():
        opts = {(c, o): kl for c, o, kl in layer_options(cfg)}
        heads = dict(((c, o), k) for c, o, k in model_fixed(cfg))
        for fmt in FORMATS:
            layer = opts[("attn", f"{fmt}_kv32_heads{cfg.n_heads}")] + opts[("mlp", f"{fmt}_full")]
            head = heads[("head", fmt)]
            out[(name, fmt)] = (cfg.n_layers, layer, head)
            for k in layer + head:
                kernels.update(variants(k))
    return out, sorted(kernels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="kaggle_cpu" if C.ON_KAGGLE else platform.node().lower() or "host")
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()
    C.ensure_dirs()
    work = C.LUT_DIR / "_bench_build"
    work.mkdir(exist_ok=True)
    jobs, kernels = plan()
    stdin = "".join(f"{o} {b} {x} {y} {z}\n" for o, b, x, y, z in kernels)
    rows, kernel_rows, meta = [], [], {"device": args.device, "cpu": cpu_name(), "system": platform.platform(),
                                       "runs": args.runs, "kernels_per_run": len(kernels), "compilers": {}}
    for cname, cc in compilers():
        exe, flags = build(cname, cc, work)
        test = subprocess.run([str(exe), "--selftest"], capture_output=True, text=True)
        meta["compilers"][cname] = {"flags": flags, "selftest_ok": test.returncode == 0}
        print(f"[{args.device}] {cname} {' '.join(flags)}: selftest {'ok' if test.returncode == 0 else 'FAILED'}")
        if test.returncode != 0:
            continue
        for run in range(1, args.runs + 1):
            r = subprocess.run([str(exe)], input=stdin, capture_output=True, text=True, check=True)
            lut = {}
            for x in csv.DictReader(r.stdout.splitlines()):
                key = (x["op"], int(x["bits"]), int(x["a"]), int(x["b"]), int(x["c"]))
                lut[key] = float(x["median_us"])
                kernel_rows.append({"device": args.device, "compiler": cname, "run": run, "op": key[0],
                                    "bits": key[1], "a": key[2], "b": key[3], "c": key[4], "median_us": lut[key]})
            for (model, fmt), (n_layers, layer, head) in jobs.items():
                used = {}
                t = n_layers * sum(cost(lut, k, used) for k in layer) + sum(cost(lut, k, used) for k in head)
                rows.append({"device": args.device, "compiler": cname, "run": run, "model": model, "format": fmt,
                             "ms_per_token": round(t / 1000, 4),
                             "clustered_kernels": ";".join(f"{k}:{v}" for k, v in sorted(used.items()))})
            print(f"  run {run}: 8M " + "  ".join(f"{r_['format']} {r_['ms_per_token']:.2f}" for r_ in rows[-18:]
                                                 if r_["model"] == "tinystories-8m"))

    # summary per compiler / model / format, and the paired per-run ratio k16 / INT4
    summ = {}
    for cname in meta["compilers"]:
        for model in C.MODELS:
            for fmt in FORMATS:
                v = [r["ms_per_token"] for r in rows if r["compiler"] == cname and r["model"] == model
                     and r["format"] == fmt]
                if v:
                    summ.setdefault(cname, {}).setdefault(model, {})[fmt] = {
                        "mean": round(st.mean(v), 4), "sd": round(st.stdev(v), 4) if len(v) > 1 else 0.0,
                        "min": min(v), "max": max(v), "n": len(v)}
            rk = [a["ms_per_token"] / b["ms_per_token"] for a, b in zip(
                [r for r in rows if r["compiler"] == cname and r["model"] == model and r["format"] == "wk16"],
                [r for r in rows if r["compiler"] == cname and r["model"] == model and r["format"] == "w4"])]
            if rk:
                summ[cname][model]["ratio_k16_over_int4"] = {"per_run": [round(x, 3) for x in rk],
                                                             "min": round(min(rk), 3), "max": round(max(rk), 3),
                                                             "k16_faster_in_all_runs": max(rk) < 1,
                                                             "k16_slower_in_all_runs": min(rk) > 1}
        # which clustered matvec kernel wins, per shape and run
        wins = {}
        for run in range(1, args.runs + 1):
            lut = {(x["op"], x["bits"], x["a"], x["b"], x["c"]): x["median_us"] for x in kernel_rows
                   if x["compiler"] == cname and x["run"] == run}
            for (op, b, a_, b_, c_) in [k for k in lut if k[0] == "cmatvec"]:
                cand = {v: lut[(v, b, a_, b_, c_)] for v in ("cmatvec", "lmatvec", "lmatvec2") if (v, b, a_, b_, c_) in lut}
                best = min(cand, key=cand.get)
                wins.setdefault(f"{b}-bit", {}).setdefault(best, 0)
                wins[f"{b}-bit"][best] += 1
        if cname in summ:
            summ[cname]["fastest_clustered_kernel_count"] = wins
    meta["summary"] = summ

    out = C.LUT_DIR / f"timing_repeat_{args.device}"
    with open(f"{out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(f"{out}_kernels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kernel_rows[0]))
        w.writeheader()
        w.writerows(kernel_rows)
    Path(f"{out}.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(work, ignore_errors=True)
    print(json.dumps({c: {m: v.get("ratio_k16_over_int4") for m, v in s.items() if m in C.MODELS}
                      for c, s in summ.items()}, indent=1))
    print(f"wrote {out}.csv / .json")


if __name__ == "__main__":
    main()
