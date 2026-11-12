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
    for k in C.CLUSTER_KS:  # k-means clustered weights, all heads, no SVD (CLUSTERING_PLAN.md)
        b = K_BITS[k]
        for kv_bits in (32, 8, 4):
            w = H * hd
            ks = [("rmsnorm", 32, d, 0, 0), ("kmatvec", b, d, w, 0), ("kmatvec", b, d, w, 0),
                  ("kmatvec", b, d, w, 0), ("rope", 32, w, hd, 0), ("attention", kv_bits, H, hd, ctx),
                  ("kmatvec", b, w, d, 0)]
            yield "attn", f"wk{k}_kv{kv_bits}_heads{H}", ks
        yield "mlp", f"wk{k}_full", [("rmsnorm", 32, d, 0, 0), ("swiglu", 32, hid, 0, 0)]             + [("kmatvec", b, d, hid, 0)] * 2 + [("kmatvec", b, hid, d, 0)]
    yield "block", "drop", []


def model_fixed(cfg):
    """Per-token work outside the layers: embedding row, final norm, classifier."""
    for bits in C.LUT_BITS:
        yield "head", f"w{bits}", [("embed", bits, cfg.vocab_size, cfg.dim, 0), ("rmsnorm", 32, cfg.dim, 0, 0),
                                   ("matvec", bits, cfg.dim, cfg.vocab_size, 0)]
    for k in C.CLUSTER_KS:
        b = K_BITS[k]
        yield "head", f"wk{k}", [("cembed", b, cfg.vocab_size, cfg.dim, 0), ("rmsnorm", 32, cfg.dim, 0, 0),
                                 ("kmatvec", b, cfg.dim, cfg.vocab_size, 0)]


K_BITS = {16: 4, 8: 3}


def variants(kern):
    """A clustered matvec ("kmatvec") is measured with every kernel that can run it; the fastest is used."""
    op, b, x, y, z = kern
    if op != "kmatvec":
        return [kern]
    return [("cmatvec", b, x, y, z), ("lmatvec", b, x, y, z)] + ([("lmatvec2", b, x, y, z)] if b == 4 else [])


def cost(lut, kern, used=None):
    """Latency of one kernel; for "kmatvec" the fastest measured variant (recorded in `used`)."""
    got = [(lut[v], v[0]) for v in variants(kern) if v in lut]
    if not got:
        return None
    t, name = min(got)
    if used is not None and kern[0] == "kmatvec":
        used[name] = used.get(name, 0) + 1
    return t


def all_kernels():
    ks = set()
    for cfg in C.MODELS.values():
        for _, _, kl in list(layer_options(cfg)) + list(model_fixed(cfg)):
            for kern in kl:
                ks.update(variants(kern))
        for h in range(1, cfg.n_heads + 1):  # attention at every profiled context length
            for ctx in C.ATTN_CONTEXTS:
                for kvb in (32, 8, 4):
                    ks.add(("attention", kvb, h, cfg.head_dim, ctx))
    return sorted(ks)


# ------------------------------------------------------------------ 2. build + run benchmark
def find_compiler(prefer="auto"):
    """auto: $CC, gcc, cc, clang, then zig cc (published behaviour). gcc / zig: that compiler or exit."""
    if prefer == "gcc":
        if shutil.which("gcc"):
            return ["gcc"]
        sys.exit("--compiler gcc: gcc not found")
    if prefer != "zig":
        for cc in (os.environ.get("CC"), "gcc", "cc", "clang"):
            if cc and shutil.which(cc):
                return [cc]
    try:  # pip install ziglang  ->  portable clang (used on Windows)
        import ziglang  # noqa: F401
        return [sys.executable, "-m", "ziglang", "cc"]
    except ImportError:
        sys.exit("no C compiler found: install gcc (Linux / Pi) or `pip install ziglang`")


def build_bench(out_dir: Path, prefer="auto"):
    exe = out_dir / ("lut_bench.exe" if os.name == "nt" else "lut_bench")
    cc = find_compiler(prefer)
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
    ap.add_argument("--compiler", choices=("auto", "gcc", "zig"), default="auto",
                    help="auto = $CC / gcc / cc / clang / zig cc (published); gcc or zig = that compiler only")
    ap.add_argument("--out-dir", default=None, help="write the LUT files here instead of <STEP0_OUT>/latency_lut")
    args = ap.parse_args()
    if args.out_dir:
        C.LUT_DIR = Path(args.out_dir)
        C.LUT_DIR.mkdir(parents=True, exist_ok=True)
    else:
        C.ensure_dirs()
    dev = args.device

    kernels = all_kernels()[:args.limit] if args.limit else all_kernels()
    exe, compiler, flags = build_bench(C.LUT_DIR, args.compiler)
    st = subprocess.run([str(exe), "--selftest"], capture_output=True, text=True)  # clustered kernels = plain W x
    print(st.stdout.strip())
    if st.returncode != 0:
        sys.exit("lut_bench --selftest failed: clustered kernels do not match the reference")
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

    def total(kl, used=None):
        parts = [cost(lut, k, used) for k in kl]
        return None if None in parts else sum(parts)

    lpath = C.LUT_DIR / f"lut_{dev}_per_layer.csv"
    missing, used = 0, {}
    with open(lpath, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["device", "model", "layer", "component", "option", "latency_us", "kernels"])
        for name, cfg in C.MODELS.items():
            opts = list(layer_options(cfg))
            for comp, opt, kl in model_fixed(cfg):
                t = total(kl, used)
                if t is None:
                    missing += 1
                else:
                    w.writerow([dev, name, -1, comp, opt, round(t, 3), len(kl)])
            for layer in range(cfg.n_layers):
                for comp, opt, kl in opts:
                    t = total(kl, used if layer == 0 else None)
                    if t is None:
                        missing += 1
                    else:
                        w.writerow([dev, name, layer, comp, opt, round(t, 3), len(kl)])

    # per-token latency of every model with all weights in one format (all heads, FP32 KV cache)
    per_token = {}
    for name, cfg in C.MODELS.items():
        opts = {(c, o): kl for c, o, kl in layer_options(cfg)}
        heads = dict(((c, o), k) for c, o, k in model_fixed(cfg))
        per_token[name] = {}
        for fmt in [f"w{b}" for b in C.LUT_BITS] + [f"wk{k}" for k in C.CLUSTER_KS]:
            t = total(opts[("attn", f"{fmt}_kv32_heads{cfg.n_heads}")] + opts[("mlp", f"{fmt}_full")])
            h = total(heads[("head", fmt)])
            if None not in (t, h):
                per_token[name][fmt] = round((cfg.n_layers * t + h) / 1000, 3)
    dense = {n: v["w32"] for n, v in per_token.items() if "w32" in v}

    meta = {"device": dev, "cpu": cpu_name(), "machine": platform.machine(), "system": platform.platform(),
            "compiler": compiler, "flags": flags, "group_size": GS, "kernels_profiled": len(rows),
            "per_layer_rows_skipped": missing, "attention_ctx_for_per_layer": {n: attn_ctx(c) for n, c in C.MODELS.items()},
            "dense_fp32_ms_per_token": dense, "ms_per_token_by_weight_format": per_token,
            "clustered_matvec_kernel_chosen": used, "profiling_seconds": round(secs, 1),
            "date": dt.datetime.now().isoformat(timespec="seconds"),
            "note": "single-threaded decode kernels (batch 1); median of 7 repeats of >=10 ms each; "
                    "clustered matvec = fastest of cmatvec / lmatvec / lmatvec2 per shape"}
    (C.LUT_DIR / f"lut_{dev}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"wrote {kpath.name}, {lpath.name}")


if __name__ == "__main__":
    main()
