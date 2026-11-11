"""Step 0.4 - latency look-up table (LUT), profiled once per device.

  1. Enumerate every distinct decode kernel (operator, bit-width, shape) that any compression
     option of any base model can produce:
       - weight matvecs at 32/8/4/3 bits: wq wk wv wo w1 w2 w3 and the classifier
       - head pruning (1..H heads kept) -> narrower q/k/v/o shapes and fewer attention heads
       - low-rank SVD of the MLP weights (rank r) -> two thin matvecs per weight
       - RMSNorm, RoPE, SwiGLU, embedding row, attention over CTX cached tokens (KV 32/8/4 bits)
  2. Compile lut_bench.c with the local C compiler and time every kernel once.
  3. Write   lut_<device>_kernels.csv    one row per kernel (the measured LUT)
             lut_<device>_per_layer.csv  latency per model, layer and option (sums of kernels)
             lut_<device>_meta.json      machine, compiler, flags, date

Run it on each target device (same script, same models):
    python step0_build_lut.py --device kaggle_cpu      # Kaggle host - pipeline stand-in
    python3 step0_build_lut.py --device rpi3bplus      # on the Raspberry Pi 3 B+
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import step0_config as C

HERE = Path(__file__).resolve().parent
GS = C.LUT_GROUP_SIZE


def svd_ranks(cfg):
    ranks = {max(GS, int(round(f * cfg.dim / GS)) * GS) for f in C.SVD_RANK_FRACTIONS}
    return sorted(r for r in ranks if r < cfg.dim)


def attn_ctx(cfg):
    """Context length used for the per-layer figure: mean over a full SEQ_LEN generation."""
    return min(C.ATTN_CONTEXTS, key=lambda c: abs(c - cfg.max_seq_len // 2))


# ------------------------------------------------------------------ 1. kernel enumeration
def layer_options(cfg):
    """Yield (component, option, [kernels]) for one transformer layer of `cfg`."""
    d, hd, hid, H = cfg.dim, cfg.head_dim, cfg.hidden_dim, cfg.n_heads
    ctx = attn_ctx(cfg)
    for bits in C.LUT_BITS:
        for kv_bits in (32, 8, 4):
            for h in range(H, 0, -1):  # heads kept (MHA: q, k, v and o all shrink)
                w = h * hd
                ks = [("rmsnorm", 32, d, 0, 0), ("matvec", bits, d, w, 0), ("matvec", bits, d, w, 0),
                      ("matvec", bits, d, w, 0), ("rope", 32, w, hd, 0), ("attention", kv_bits, h, hd, ctx),
                      ("matvec", bits, w, d, 0)]
                yield "attn", f"w{bits}_kv{kv_bits}_heads{h}", ks
        mlp_tail = [("rmsnorm", 32, d, 0, 0), ("swiglu", 32, hid, 0, 0)]
        yield "mlp", f"w{bits}_full", mlp_tail + [("matvec", bits, d, hid, 0)] * 2 + [("matvec", bits, hid, d, 0)]
        for r in svd_ranks(cfg):
            yield "mlp", f"w{bits}_svd{r}", mlp_tail + [("matvec", bits, d, r, 0), ("matvec", bits, r, hid, 0)] * 2 \
                + [("matvec", bits, hid, r, 0), ("matvec", bits, r, d, 0)]
    yield "block", "drop", []


def model_fixed(cfg):
    """Per-token work outside the layers: embedding row, final norm, classifier."""
    for bits in C.LUT_BITS:
        yield "head", f"w{bits}", [("embed", bits, cfg.vocab_size, cfg.dim, 0), ("rmsnorm", 32, cfg.dim, 0, 0),
                                   ("matvec", bits, cfg.dim, cfg.vocab_size, 0)]


def all_kernels():
    ks = set()
    for cfg in C.MODELS.values():
        for _, _, kl in list(layer_options(cfg)) + list(model_fixed(cfg)):
            ks.update(kl)
        for h in range(1, cfg.n_heads + 1):  # attention at every profiled context length
            for ctx in C.ATTN_CONTEXTS:
                for kvb in (32, 8, 4):
                    ks.add(("attention", kvb, h, cfg.head_dim, ctx))
    return sorted(ks)


# ------------------------------------------------------------------ 2. build + run benchmark
def find_compiler():
    for cc in (os.environ.get("CC"), "gcc", "cc", "clang"):
        if cc and shutil.which(cc):
            return [cc]
    try:  # pip install ziglang  ->  portable clang (used on Windows)
        import ziglang  # noqa: F401
        return [sys.executable, "-m", "ziglang", "cc"]
    except ImportError:
        sys.exit("no C compiler found: install gcc (Linux / Pi) or `pip install ziglang`")


def build_bench(out_dir: Path):
    exe = out_dir / ("lut_bench.exe" if os.name == "nt" else "lut_bench")
    cc = find_compiler()
    libm = [] if os.name == "nt" else ["-lm"]
    for arch in (["-march=native"], ["-mcpu=native"], []):
        flags = ["-O3", f"-DGS={GS}", *arch]
        r = subprocess.run(cc + flags + ["-o", str(exe), str(HERE / "lut_bench.c")] + libm,
                           capture_output=True, text=True)
        if r.returncode == 0:
            return exe, "zig cc" if "ziglang" in cc else cc[0], flags
    sys.exit("compiling lut_bench.c failed:\n" + r.stderr)


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith(("model name", "hardware", "model\t")):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="kaggle_cpu" if C.ON_KAGGLE else platform.node().lower() or "host")
    ap.add_argument("--limit", type=int, default=None, help="profile only the first N kernels (smoke test)")
    args = ap.parse_args()
    C.ensure_dirs()
    dev = args.device

    kernels = all_kernels()[:args.limit] if args.limit else all_kernels()
    exe, compiler, flags = build_bench(C.LUT_DIR)
    print(f"[{dev}] profiling {len(kernels)} kernels with {exe.name} ({compiler} {' '.join(flags)})")
    t0 = dt.datetime.now()
    stdin = "".join(f"{o} {b} {x} {y} {z}\n" for o, b, x, y, z in kernels)
    r = subprocess.run([str(exe)], input=stdin, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(r.stderr)
    rows = list(csv.DictReader(r.stdout.splitlines()))
    lut = {(x["op"], int(x["bits"]), int(x["a"]), int(x["b"]), int(x["c"])): float(x["median_us"]) for x in rows}
    secs = (dt.datetime.now() - t0).total_seconds()

    kpath = C.LUT_DIR / f"lut_{dev}_kernels.csv"
    with open(kpath, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["device", "op", "bits", "a", "b", "c", "median_us", "min_us", "calls_per_repeat"])
        for x in rows:
            w.writerow([dev, x["op"], x["bits"], x["a"], x["b"], x["c"], x["median_us"], x["min_us"], x["calls_per_repeat"]])

    lpath = C.LUT_DIR / f"lut_{dev}_per_layer.csv"
    missing = 0
    with open(lpath, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["device", "model", "layer", "component", "option", "latency_us", "kernels"])
        for name, cfg in C.MODELS.items():
            opts = list(layer_options(cfg))
            for comp, opt, kl in model_fixed(cfg):
                if all(k in lut for k in kl):
                    w.writerow([dev, name, -1, comp, opt, round(sum(lut[k] for k in kl), 3), len(kl)])
                else:
                    missing += 1
            for layer in range(cfg.n_layers):
                for comp, opt, kl in opts:
                    if all(k in lut for k in kl):
                        w.writerow([dev, name, layer, comp, opt, round(sum(lut[k] for k in kl), 3), len(kl)])
                    else:
                        missing += 1

    # dense FP32 per-token latency of every model, as a sanity number
    dense = {}
    for name, cfg in C.MODELS.items():
        opts = {(c, o): kl for c, o, kl in layer_options(cfg)}
        kl = opts[("attn", f"w32_kv32_heads{cfg.n_heads}")] + opts[("mlp", "w32_full")]
        head = dict(((c, o), k) for c, o, k in model_fixed(cfg))[("head", "w32")]
        if all(k in lut for k in kl + head):
            dense[name] = round((cfg.n_layers * sum(lut[k] for k in kl) + sum(lut[k] for k in head)) / 1000, 3)

    meta = {"device": dev, "cpu": cpu_name(), "machine": platform.machine(), "system": platform.platform(),
            "compiler": compiler, "flags": flags, "group_size": GS, "kernels_profiled": len(rows),
            "per_layer_rows_skipped": missing, "attention_ctx_for_per_layer": {n: attn_ctx(c) for n, c in C.MODELS.items()},
            "dense_fp32_ms_per_token": dense, "profiling_seconds": round(secs, 1),
            "date": dt.datetime.now().isoformat(timespec="seconds"),
            "note": "single-threaded decode kernels (batch 1); median of 7 repeats of >=10 ms each"}
    (C.LUT_DIR / f"lut_{dev}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"wrote {kpath.name}, {lpath.name}")


if __name__ == "__main__":
    main()
