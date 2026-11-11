"""Step 5 driver - runs ON the Raspberry Pi (Python 3 + NumPy) next to the C runtime.

    python3 step5_pi.py prep        token files for validation / PPL
    python3 step5_pi.py export      every Step 4 .saja -> .sajb (+ arena plan JSON)
    python3 step5_pi.py validate    C runtime logits vs the Step 4 NumPy CompactDecoder (512-token val stream)
    python3 step5_pi.py ppl         held-out PPL with the C runtime (512 windows x 256 tokens), 4 processes
    python3 step5_pi.py bench       ms/token + PMU (one core, pinned), scalar vs NEON, f32 vs a8 activations
    python3 step5_pi.py kbench      matvec kernel micro-benchmarks + SIMD-shape sweep
    python3 step5_pi.py variants    depth vs width pruning at matched parameter count (15)
    python3 step5_pi.py sample      a generated story from the ESP32-S3 model, decoded with tokenizer.bin
Results: ~/saja/results/<task>/... (copied back to step_5/results on the PC).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path.home() / "saja"
CODE = ROOT / "code"
# Step 6 re-validation runs on new files only: SAJA_ART / SAJA_SAJB / SAJA_RES point to separate folders and
# SAJA_ONLY (comma-separated substrings of "<model>/<name>") selects artifacts. Unset = the Step 5 behaviour.
ART = Path(os.environ.get("SAJA_ART", ROOT / "artifacts"))
SAJB = Path(os.environ.get("SAJA_SAJB", ROOT / "sajb"))
DATA = ROOT / "data"
RES = Path(os.environ.get("SAJA_RES", ROOT / "results"))
ONLY = [s for s in os.environ.get("SAJA_ONLY", "").split(",") if s]
BIN = ROOT / "step_5" / "runtime" / "saja"
MODELS = ["tinystories-1m", "tinystories-3m", "tinystories-8m"]
VOCAB = 2048
BENCH_CPU = 3

for d in ("step_0", "step_2", "step_3", "step_4"):
    sys.path.insert(0, str(CODE / d))
sys.path.insert(0, str(ROOT / "step_5"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def run(args, timeout=None):
    r = subprocess.run([str(BIN), *map(str, args)], capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"{args}: {r.stderr.strip()}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def artifacts():
    """(model, name, path) for every Step 4 artifact."""
    out = []
    for m in MODELS:
        for p in sorted((ART / m).glob("*.saja")):
            if ONLY and not any(s in f"{m}/{p.stem}" for s in ONLY):
                continue
            out.append((m, p.stem, p))
    return out


# ============================================================================== prep / export
def cmd_prep():
    ev = np.load(DATA / "eval_windows.npz")
    x, y = ev["x"].astype(np.int32), ev["y"].astype(np.int32)
    x.tofile(DATA / "eval_x.i32")
    y.tofile(DATA / "eval_y.i32")
    off = ev["x"].size + 1                                  # step3_kv.load_data: long streams after the windows
    ids = np.fromfile(DATA / "val.bin", dtype=np.uint16)[off:off + 513].astype(np.int32)
    ids.tofile(DATA / "val513.i32")
    log(f"eval windows {x.shape}, val stream 513 tokens (first {ids[:8].tolist()})")


def cmd_export():
    import step5_export as E
    rows = []
    for m, name, p in artifacts():
        out = SAJB / m / f"{name}.sajb"
        out.parent.mkdir(parents=True, exist_ok=True)
        plan = E.build(p, out, plan_json=SAJB / m / f"{name}.plan.json", verbose=False)
        rows.append(dict(model=m, config=name, **{k: plan[k] for k in (
            "file_bytes", "weight_bytes", "arena_bytes", "persist_bytes", "kv_ring_bytes", "transient_bytes",
            "transient_naive_bytes", "sinks", "window", "full_cache", "head_bits")}))
        log(f"{m} {name}: file {plan['file_bytes']} B, arena {plan['arena_bytes']} B "
            f"(KV {plan['kv_ring_bytes']}, transient {plan['transient_bytes']} vs naive {plan['transient_naive_bytes']})")
    jdump(RES / "export" / "export.json", rows)


# ============================================================================== validation vs Step 4 decoder
def reference_logits(path, ntok):
    import step4_assemble as S4
    from llama_config import LlamaConfig
    from step3_config import KV
    H, T = S4.read_artifact(path)
    c = H["config"]
    cfg = LlamaConfig(c["name"], dim=c["dim"], n_layers=c["n_layers"], n_heads=c["n_heads"], vocab_size=c["vocab_size"],
                      max_seq_len=c["max_seq_len"], norm_eps=c["norm_eps"], rope_theta=c["rope_theta"],
                      hidden_dim=c["hidden_dim"])
    kv = KV(**H["kv_scheme"])
    dec = (S4.CompactDecoder(H, T, cfg, kv) if kv.window and kv.k_bits == 4
           else FullCacheDecoder(H, T, cfg, kv, S4))      # INT8 keys (full cache or sinks + window)
    ids = np.fromfile(DATA / "val513.i32", np.int32)
    t0 = time.time()
    lg = np.stack([dec.step(int(ids[t]), t) for t in range(ntok)]).astype(np.float32)
    return lg, ids, (time.time() - t0) / ntok * 1000


class FullCacheDecoder:
    """Step 4's CompactDecoder for the Raspberry Pi scheme (INT8 keys with static per-channel scales, INT8 values,
    full cache: no sinks, no eviction). CompactDecoder asserts a sink+window INT4 scheme, so its __init__ is
    replicated here with every key channel stored as INT8; _store / _load / step are CompactDecoder's own."""

    def __new__(cls, H, T, cfg, kv, S4):
        from llama_config import rope_tables
        import types
        dec = object.__new__(S4.CompactDecoder)
        # full cache (Pi scheme): no sinks, W = 256 slots; Step 6 also uses INT8 keys with FP16 sinks + a ring window
        s = int(kv.sinks) if kv.window else 0
        W = int(kv.window) if kv.window else cfg.max_seq_len
        kvp = types.SimpleNamespace(**{**kv.__dict__, "sinks": s, "window": W})
        dec.c, dec.kv = cfg, kvp
        dec.cos, dec.sin = rope_tables(cfg, s + W)
        dec.emb, dec.norm = T["tok_embeddings"], T["norm"]
        dec.layers = []
        hd = cfg.head_dim
        for l, a in enumerate(H["allocation"]["layers"]):
            if a["drop"]:
                dec.layers.append(None)
                continue
            h = len(a["kept"])
            n = h * hd
            g = lambda k, l=l: T[f"l{l}.{k}"]  # noqa: E731
            o, i4 = np.arange(n), np.array([], dtype=np.int64)
            dec.layers.append(dict(h=h, o=o, i4=i4, scale=g("k_scale"), attention_norm=g("attention_norm"),
                                   ffn_norm=g("ffn_norm"), wq=g("wq"), wk=g("wk"), wv=g("wv"), wo=g("wo"),
                                   mlp={k: (g(k + ".u"), g(k + ".v")) if a["svd"] else (g(k), None) for k in ("w1", "w2", "w3")},
                                   sk=np.zeros((s, n), np.float16), sv=np.zeros((s, n), np.float16),
                                   k4=np.zeros((W, 0), np.uint8), k8=np.zeros((W, n), np.int8),
                                   v=(np.zeros((W, n // 2), np.uint8) if kv.v_bits == 4 else np.zeros((W, n), np.int8)),
                                   vs=np.zeros((W, h), np.float32)))
        return dec


def nll_mean(lg, y):
    lg = lg.astype(np.float64) - lg.max(-1, keepdims=True)
    return float(np.mean(np.log(np.exp(lg).sum(-1)) - lg[np.arange(len(y)), y]))


def cmd_validate(only=None):
    rows = []
    step4 = {m: ({c["config"]: c for c in json.loads((ART / m / "step4.json").read_text())["configs"]}
                 if (ART / m / "step4.json").exists() else {}) for m in MODELS}
    for m, name, p in artifacts():
        if only and only not in f"{m}/{name}":
            continue
        sajb = SAJB / m / f"{name}.sajb"
        # a full cache (Pi scheme) holds only the 256 trained positions; sink+window schemes run 512 (ring wraps)
        N = 256 if json.loads((SAJB / m / f"{name}.plan.json").read_text())["full_cache"] else 512
        ref_path = RES / "validate" / "ref" / f"{m}_{name}_{N}.npy"
        if ref_path.exists():
            ref, ref_ms = np.load(ref_path), None
        else:
            ref, _, ref_ms = reference_logits(p, N)
            ref_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(ref_path, ref)
        ids = np.fromfile(DATA / "val513.i32", np.int32)
        y = ids[1:N + 1]
        r = dict(model=m, config=name, tokens=N, ref_ppl=math.exp(nll_mean(ref, y)), ref_numpy_ms_per_token=ref_ms)
        base = name.replace("_kd", "")
        s4 = step4[m].get(base, {})
        s4rec = (s4.get("kd") or {}).get("assembled") if name.endswith("_kd") else s4.get("training_free")
        if s4rec and s4rec.get("decoder"):
            r["step4_ppl_decoder"] = s4rec["decoder"]["ppl_decoder"]
            r["step4_kv_bytes_measured"] = s4rec["decoder"]["kv_cache_bytes_measured"]
        for impl, act in (("neon", "f32"), ("scalar", "f32"), ("neon", "a8"), ("scalar", "a8")):
            out = RES / "validate" / "tmp.f32"
            info = run(["logits", sajb, DATA / "val513.i32", N, out, "--impl", impl, "--act", act])
            lg = np.fromfile(out, np.float32).reshape(N, VOCAB)
            d = np.abs(lg - ref)
            r[f"{impl}_{act}"] = dict(max_abs_dlogit=float(d.max()), mean_abs_dlogit=float(d.mean()),
                                      argmax_agree=float(np.mean(lg.argmax(-1) == ref.argmax(-1))),
                                      ppl=math.exp(nll_mean(lg, y)))
            r["model_info"] = info["model"]
        rows.append(r)
        log(f"{m} {name}: ref PPL {r['ref_ppl']:.4f} (Step 4 {r.get('step4_ppl_decoder', float('nan')):.4f}) | "
            + " | ".join(f"{k} max|dl| {r[k]['max_abs_dlogit']:.1e} agree {r[k]['argmax_agree']:.4f} PPL {r[k]['ppl']:.4f}"
                         for k in ("neon_f32", "scalar_f32", "neon_a8")))
        jdump(RES / "validate" / "validate.json", rows)
    return rows


# ============================================================================== held-out PPL
def _ppl_job(args):
    m, name, impl, act, nwin = args
    r = run(["ppl", SAJB / m / f"{name}.sajb", DATA / "eval_x.i32", DATA / "eval_y.i32", nwin, 256, "--impl", impl, "--act", act])
    return dict(model=m, config=name, **r)


def cmd_ppl(acts=("f32", "a8"), nwin=512, workers=int(os.environ.get("SAJA_PPL_WORKERS", 3))):
    # 3 of 4 cores reached 82 C with a fan; resumed run uses SAJA_PPL_WORKERS=2
    path = RES / "ppl" / "ppl.json"
    out = json.loads(path.read_text()) if path.exists() else []          # resumable (power cuts)
    done = {(r["model"], r["config"], r["act"]) for r in out}

    def all_fp32(m, n):   # no quantized matrix -> A8 changes nothing (prep() skips FP32 matrices): same numbers
        return all(s["bits"] == 32 for s in json.loads((SAJB / m / f"{n}.plan.json").read_text())["shapes"])
    jobs = [(m, n, "neon", a, nwin) for a in acts for (m, n, _) in artifacts()
            if (m, n, a) not in done and not (a == "a8" and all_fp32(m, n))]
    jobs.sort(key=lambda j: -(SAJB / j[0] / f"{j[1]}.sajb").stat().st_size)    # big ones first
    with cf.ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_ppl_job, jobs):
            out.append(r)
            log(f"{r['model']} {r['config']} {r['act']}: PPL {r['ppl']:.4f} ({r['seconds']:.0f} s)")
            jdump(path, out)
    for r in [r for r in out if r["act"] == "f32" and all_fp32(r["model"], r["config"])]:
        if (r["model"], r["config"], "a8") not in {(x["model"], x["config"], x["act"]) for x in out}:
            out.append(dict(r, act="a8", note="all matrices FP32: A8 path identical to W-only, not re-run"))
    jdump(path, out)


# ============================================================================== benchmarks
def cmd_bench(tokens=256, reps=5, long_tokens=1024):
    out, path = [], RES / "bench" / "bench.json"
    for m, name, _ in artifacts():
        if name.endswith("_kd"):
            continue                       # same shapes / bits as the training-free file
        sajb = SAJB / m / f"{name}.sajb"
        for impl, act in (("scalar", "f32"), ("neon", "f32"), ("neon", "a8")):
            r = run(["bench", sajb, tokens, reps, "--impl", impl, "--act", act, "--cpu", BENCH_CPU])
            prof = run(["bench", sajb, tokens, 1, "--impl", impl, "--act", act, "--cpu", BENCH_CPU, "--profile"])
            r["profile_ms_per_token"] = prof["profile_ms_per_token"]
            r.update(model=m, config=name)
            pp = r.pop("per_position_ms")
            r["ms_first_32"], r["ms_last_32"] = float(np.mean(pp[:32])), float(np.mean(pp[-32:]))
            r["ms_per_token_mean"] = float(np.mean(pp))
            out.append(r)
            log(f"{m} {name} {impl}/{act}: {r['ms_per_token_median_run']:.3f} ms/token, "
                f"{r['pmu']['cycles_per_token']:.0f} cyc, IPC {r['pmu']['ipc']:.2f}, RSS {r['peak_rss_kb']} KB")
            jdump(path, out)
        if not json.loads((SAJB / m / f"{name}.plan.json").read_text())["full_cache"]:
            r = run(["bench", sajb, long_tokens, 3, "--impl", "neon", "--act", "a8", "--cpu", BENCH_CPU])
            pp = r.pop("per_position_ms")
            buckets = [float(np.mean(pp[i:i + 64])) for i in range(0, len(pp), 64)]
            out.append(dict(model=m, config=name, impl="neon", act="a8", long=True, tokens=long_tokens,
                            ms_per_64_token_bucket=buckets, ms_per_token_median_run=r["ms_per_token_median_run"],
                            peak_rss_kb=r["peak_rss_kb"]))
            log(f"{m} {name} long {long_tokens}: buckets " + " ".join(f"{b:.2f}" for b in buckets))
            jdump(path, out)


def cmd_kbench(reps=7):
    out, path = [], RES / "kbench" / "kbench.json"
    shapes = sorted({(128, 128), (128, 352), (352, 128), (192, 192), (192, 512), (512, 192), (256, 256),
                     (256, 704), (704, 256), (128, 2048), (192, 2048), (256, 2048)})
    for K, N in shapes:
        for bits in (32, 8, 4, 3):
            for impl in ("scalar", "neon"):
                for act in (("f32",) if bits == 32 else ("f32", "a8")):
                    r = run(["kbench", K, N, bits, reps, "--impl", impl, "--act", act, "--cpu", BENCH_CPU])
                    r["sweep"] = "model_shapes"
                    out.append(r)
        log(f"kbench K={K} N={N} done")
        jdump(path, out)
    # SIMD-friendly shapes (15): output rows around a multiple of 4 (4-row NEON blocking), FP32 K around a multiple of 8
    for N in range(248, 257):
        for bits, act in ((8, "a8"), (4, "a8"), (3, "a8"), (8, "f32")):
            r = run(["kbench", 256, N, bits, reps, "--impl", "neon", "--act", act, "--cpu", BENCH_CPU])
            r["sweep"] = "rows"
            out.append(r)
    for K in range(248, 257):
        r = run(["kbench", K, 256, 32, reps, "--impl", "neon", "--cpu", BENCH_CPU])
        r["sweep"] = "k_fp32"
        out.append(r)
    jdump(path, out)
    log("kbench sweeps done")


# ============================================================================== (15) depth vs width
def cmd_variants(nwin=128):
    """8M F30 (all INT8): drop 1 block (depth) vs remove 3 heads in 8 layers (width), ~ the same parameters."""
    import step5_export as E
    m, base = "tinystories-8m", "F30"
    src = ART / m / f"{base}.saja"
    var = {"base": ({}, []), "depth_drop_block4": ({}, [4]),
           "width_rm3heads_l1-8": (E.parse_head_spec("1-8:5,6,7"), []),
           "depth_drop_block8": ({}, [8]), "width_rm3heads_l0-7": (E.parse_head_spec("0-7:5,6,7"), [])}
    out, path = [], RES / "variants" / "variants.json"
    for name, (rh, dl) in var.items():
        f = SAJB / "variants" / f"{m}_{base}_{name}.sajb"
        f.parent.mkdir(parents=True, exist_ok=True)
        plan = E.build(src, f, rh, dl, plan_json=f.with_suffix(".plan.json"), verbose=False)
        params = 0
        for s in plan["shapes"]:
            if s["name"].startswith("l") and any(s["name"].endswith(k) for k in ("wq", "wk", "wv", "wo", "w1", "w2", "w3")):
                params += s["rows"] * s["cols"]
        r = dict(variant=name, block_params=params, file_bytes=plan["file_bytes"], arena_bytes=plan["arena_bytes"],
                 kv_ring_bytes=plan["kv_ring_bytes"])
        for act in ("f32", "a8"):
            b = run(["bench", f, 256, 5, "--impl", "neon", "--act", act, "--cpu", BENCH_CPU])
            r[f"ms_{act}"] = b["ms_per_token_median_run"]
            r[f"cycles_{act}"] = b["pmu"]["cycles_per_token"]
        r["ppl_f32"] = run(["ppl", f, DATA / "eval_x.i32", DATA / "eval_y.i32", nwin, 256, "--act", "f32"])["ppl"]
        out.append(r)
        log(f"{name}: params {params}, {r['ms_f32']:.3f} / {r['ms_a8']:.3f} ms, PPL({nwin} win) {r['ppl_f32']:.3f}")
        jdump(path, out)


def cmd_baseline(arena_mb=96):
    """TinyML baseline on the Pi: LiteRT (XNNPACK) and TFLite Micro on the Kaggle .tflite decode-step models, plus
    SAJA's PPL on the same first 128 held-out windows the Kaggle TFLite PPL used."""
    tfl, py = ROOT / "tflite", ROOT / "litert-venv" / "bin" / "python"
    tflm = ROOT / "step_5" / "tflm" / "tflm_run"
    path = RES / "baseline" / "baseline.json"
    # resumable: keep valid LiteRT / SAJA rows; TFLM rows are always redone (runner fixed 2026-11-11 15:40:
    # the KV cache is now kept in host buffers, see tflm_run.cc)
    old = json.loads(path.read_text()) if path.exists() else []
    keep = [r for r in old if r.get("runtime") in ("litert", "saja") and "error" not in r]
    have = {(r["runtime"], r["model"], r.get("kind") or r.get("config")) for r in keep}
    out = list(keep)

    def sub(cmd, timeout=3600):
        r = subprocess.run(list(map(str, cmd)), capture_output=True, text=True, timeout=timeout)
        if r.returncode:
            return dict(error=(r.stderr or r.stdout).strip()[-400:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    for m in MODELS:
        for kind in ("fp32", "dyn", "int8"):
            f = tfl / f"{m}_{kind}.tflite"
            if not f.exists():
                continue
            if ("litert", m, kind) not in have:
                r = sub([py, ROOT / "step_5" / "step5_litert.py", "bench", f, "--reps", "3"])
                out.append(dict(r, runtime="litert", model=m, kind=kind))
                log(f"LiteRT {m} {kind}: {r.get('invoke_ms', r.get('error'))}")
            r = sub([tflm, "bench", f, arena_mb, 256, 3])
            out.append(dict(r, runtime="tflm", model=m, kind=kind))
            log(f"TFLM {m} {kind}: {r.get('ms_per_token_median_run', r.get('error'))} ms, arena {r.get('arena_used_bytes')}")
            if kind in ("fp32", "int8") and "error" not in r:   # cross-check TFLM numerics vs LiteRT on 8 windows
                a = sub([tflm, "ppl", f, arena_mb, DATA / "eval_x.i32", DATA / "eval_y.i32", 8, 256])
                b = sub([py, ROOT / "step_5" / "step5_litert.py", "ppl", f, "--windows", "8"])
                out.append(dict(runtime="crosscheck", model=m, kind=kind, tflm_ppl_8win=a.get("ppl"), litert_ppl_8win=b.get("ppl")))
                log(f"int8 PPL 8 windows: TFLM {a.get('ppl')} vs LiteRT {b.get('ppl')}")
            jdump(path, out)
        for cfg in ("esp32s3", "F20", "F15"):
            if ("saja", m, cfg) in have:
                continue
            s = SAJB / m / f"{cfg}.sajb"
            r = dict(runtime="saja", model=m, config=cfg)
            for act in ("f32", "a8"):
                r[f"ppl_{act}"] = run(["ppl", s, DATA / "eval_x.i32", DATA / "eval_y.i32", 128, 256, "--act", act])["ppl"]
            out.append(r)
            log(f"SAJA {m} {cfg} 128 windows: PPL {r['ppl_f32']:.4f} / A8 {r['ppl_a8']:.4f}")
            jdump(path, out)


def cmd_mem():
    """Peak RSS (VmHWM) of the C runtime per model: weights file + arena + code/libc, 256 generated tokens."""
    out = []
    for m, name, _ in artifacts():
        if name.endswith("_kd"):
            continue
        r = run(["bench", SAJB / m / f"{name}.sajb", 256, 1, "--act", "a8"])
        out.append(dict(model=m, config=name, peak_rss_kb=r["peak_rss_kb"], **r["model"]))
        log(f"{m} {name}: VmHWM {r['peak_rss_kb']} KB (file {r['model']['file_bytes']} B, arena {r['model']['arena_bytes']} B)")
    jdump(RES / "mem" / "mem.json", out)


# ============================================================================== text sample
def decode_tokens(ids):
    p = DATA / "tokenizer.bin"
    raw = p.read_bytes()
    (maxlen,), off, vocab = struct.unpack_from("<i", raw, 0), 4, []
    for _ in range(VOCAB):
        _score, ln = struct.unpack_from("<fi", raw, off)
        off += 8
        vocab.append(raw[off:off + ln])
        off += ln
    out = b""
    for prev, t in zip(ids[:-1], ids[1:]):
        if t == 1:
            out += b"\n\n<BOS>\n"
            continue
        piece = vocab[t]
        if prev == 1 and piece.startswith(b" "):
            piece = piece[1:]
        if piece.startswith(b"<0x") and piece.endswith(b">") and len(piece) == 6:
            piece = bytes([int(piece[3:5], 16)])
        out += piece
    return out.decode("utf-8", "replace")


def cmd_sample():
    out = {}
    for m in MODELS:
        for name in ("esp32s3", "esp32s3_kd"):
            f = SAJB / m / f"{name}.sajb"
            if not f.exists():
                continue
            for act in ("f32", "a8"):
                ids = run(["gen", f, 256, 0, 0.8, "--act", act])["tokens"]
                out[f"{m}/{name}/{act}"] = decode_tokens(ids)
    (RES / "sample").mkdir(parents=True, exist_ok=True)
    md = "\n\n".join(f"## {k}\n\n{v}" for k, v in out.items())
    (RES / "sample" / "samples.md").write_text(md)
    log("samples written")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    {"prep": cmd_prep, "export": cmd_export, "validate": lambda: cmd_validate(arg), "ppl": cmd_ppl,
     "bench": cmd_bench, "kbench": cmd_kbench, "variants": cmd_variants, "sample": cmd_sample, "mem": cmd_mem,
     "baseline": cmd_baseline}[cmd]()
