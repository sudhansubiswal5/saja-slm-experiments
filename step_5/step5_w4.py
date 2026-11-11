"""Step 5 extra (user request): quantize ALL weights to 4 bits and run them on the Pi.

    python3 step5_w4.py build      -> ~/saja/sajb/w4/<model>_W4_E{8,4}.sajb (+ plan) and a NumPy check
    python3 step5_w4.py eval       -> held-out PPL (512 windows, W-only + A8) and latency (NEON, core 3)

Variants per model (FP32 Step 0 weights taken from the Step 4 Pi-scheme file, which stores them unquantized):
    W4_E8   every block matrix INT4 (wq wk wv wo w1 w2 w3), tied embedding / classifier INT8
    W4_E4   everything INT4, embedding included
Quantizer = Step 2's group-wise symmetric round-to-nearest (group 32, one FP32 scale per group), no heads / blocks
removed, no SVD. KV cache = the Pi scheme (INT8 keys with static per-channel scales, INT8 values, full 256 cache),
which Step 3 measured as lossless (dPPL <= 0.001), so the PPL change is the weights' alone. The key scales are
re-calibrated for the 4-bit weights exactly like Step 3 (absmax over the 256 calibration stories, then the
MSE-best clip ratio per channel from CLIP_RATIOS).
Check: a dense NumPy forward with the dequantized INT4 weights and an FP32 cache scores the first 16 held-out
windows; the C runtime (INT8 cache) must give the same PPL to ~1e-3.
"""
from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path.home() / "saja"
for d in ("step_0", "step_2", "step_3", "step_4"):
    sys.path.insert(0, str(ROOT / "code" / d))
sys.path.insert(0, str(ROOT / "step_5"))
import step5_export as E  # noqa: E402
from llama_config import rope_tables, LlamaConfig  # noqa: E402

CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5)     # step3_config.CLIP_RATIOS
MODELS = ["tinystories-1m", "tinystories-3m", "tinystories-8m"]
ART, SAJB, DATA, RES = ROOT / "artifacts", ROOT / "sajb" / "w4", ROOT / "data", ROOT / "results" / "w4"
BIN = ROOT / "step_5" / "runtime" / "saja"
MATS = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rtn(w, bits):
    """Step 2 quantizer: codes + scales."""
    qmax = 2 ** (bits - 1) - 1
    wg = w.reshape(w.shape[0], -1, 32).astype(np.float32)
    s = np.abs(wg).max(-1, keepdims=True) / qmax
    s[s == 0] = 1.0
    q = np.clip(np.round(wg / s), -qmax, qmax)
    return q.astype(np.int8).reshape(w.shape), s.reshape(w.shape[0], -1).astype(np.float32)


def deq(entry):
    kind, v = entry
    if kind == "f32":
        return v
    b, q, s = v
    return (q.reshape(q.shape[0], -1, 32).astype(np.float32) * s[..., None]).reshape(q.shape)


def cfg_of(H):
    c = H["config"]
    return LlamaConfig(c["name"], dim=c["dim"], n_layers=c["n_layers"], n_heads=c["n_heads"], vocab_size=c["vocab_size"],
                       max_seq_len=c["max_seq_len"], norm_eps=c["norm_eps"], rope_theta=c["rope_theta"],
                       hidden_dim=c["hidden_dim"])


# ============================================================================== dense NumPy forward (FP32 cache)
def forward(W, cfg, tokens, collect_k=False):
    """tokens (T,) -> logits (T, V); optionally the pre-RoPE keys of every layer (L, T, D)."""
    T, D, H, hd = len(tokens), cfg.dim, cfg.n_heads, cfg.head_dim
    cos, sin = rope_tables(cfg, T)

    def rms(x, g):
        return (x / np.sqrt(np.mean(x * x, -1, keepdims=True) + cfg.norm_eps) * g).astype(np.float32)

    def rope(x):
        x = x.reshape(T, H, hd // 2, 2)
        x0, x1 = x[..., 0], x[..., 1]
        c, s = cos[:, None, :], sin[:, None, :]
        return np.stack([x0 * c - x1 * s, x0 * s + x1 * c], -1).reshape(T, D)

    x = W["tok_embeddings"][tokens].astype(np.float32)
    ks = []
    mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)
    for l in range(cfg.n_layers):
        hn = rms(x, W[f"l{l}.attention_norm"])
        q, k, v = hn @ W[f"l{l}.wq"].T, hn @ W[f"l{l}.wk"].T, hn @ W[f"l{l}.wv"].T
        if collect_k:
            ks.append(k)
        q, k = rope(q).reshape(T, H, hd), rope(k).reshape(T, H, hd)
        att = np.einsum("thd,shd->hts", q, k) / math.sqrt(hd) + mask
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", att, v.reshape(T, H, hd)).reshape(T, D)
        x = x + o @ W[f"l{l}.wo"].T
        hn = rms(x, W[f"l{l}.ffn_norm"])
        g = hn @ W[f"l{l}.w1"].T
        x = x + ((g / (1 + np.exp(-g))) * (hn @ W[f"l{l}.w3"].T)) @ W[f"l{l}.w2"].T
    lg = rms(x, W["norm"]) @ W["tok_embeddings"].T
    return lg, ks


def calibrate_keys(W, cfg):
    """Step 3 KVSim.calibrate for INT8 channel keys without sinks: absmax, then MSE-best clip ratio per channel."""
    z = np.load(DATA / "calibration.npz")
    tok, lens = z["tokens"], z["lengths"]
    K = [[] for _ in range(cfg.n_layers)]
    for i in range(len(tok)):
        n = int(lens[i]) - 1                       # positions with a next-token target (x = tokens[:-1])
        if n <= 0:
            continue
        _, ks = forward(W, cfg, tok[i][:n].astype(np.int64), collect_k=True)
        for l, k in enumerate(ks):
            K[l].append(k)
    scales = []
    for l in range(cfg.n_layers):
        k = np.concatenate(K[l])                   # (N, D)
        a = np.abs(k).max(0)
        best, err = np.ones_like(a), np.full_like(a, np.inf)
        for r in CLIP_RATIOS:
            s = np.where(a > 0, r * a / 127.0, 1.0).astype(np.float32)
            e = ((np.clip(np.round(k / s), -127, 127) * s - k) ** 2).sum(0)
            upd = e < err
            err, best = np.where(upd, e, err), np.where(upd, r, best)
        scales.append(np.where(a > 0, best * a / 127.0, 1.0).astype(np.float32))
    return scales


def nll(lg, y):
    lg = lg.astype(np.float64)
    lg -= lg.max(-1, keepdims=True)
    return float((np.log(np.exp(lg).sum(-1)) - lg[np.arange(len(y)), y]).sum())


# ============================================================================== build
def cmd_build():
    SAJB.mkdir(parents=True, exist_ok=True)
    X = np.fromfile(DATA / "eval_x.i32", np.int32).reshape(-1, 256)
    Y = np.fromfile(DATA / "eval_y.i32", np.int32).reshape(-1, 256)
    out = []
    for m in MODELS:
        H0, T0 = E.read_saja(ART / m / "rpi3bplus_kv8.saja")      # FP32 weights, INT8 full-cache KV scheme
        cfg = cfg_of(H0)
        for eb in (8, 4):
            H, T = copy.deepcopy(H0), {}
            T["tok_embeddings"] = ("q", (eb, *rtn(T0["tok_embeddings"][1], eb)))
            T["norm"] = T0["norm"]
            for l in range(cfg.n_layers):
                for k in ("attention_norm", "ffn_norm"):
                    T[f"l{l}.{k}"] = T0[f"l{l}.{k}"]
                for k in MATS:
                    T[f"l{l}.{k}"] = ("q", (4, *rtn(T0[f"l{l}.{k}"][1], 4)))
            W = {k: deq(v) for k, v in T.items()}
            t0 = time.time()
            ks = calibrate_keys(W, cfg)
            for l in range(cfg.n_layers):
                T[f"l{l}.k_scale"] = ("f32", ks[l])
            H["allocation"]["head_bits"] = eb
            for a in H["allocation"]["layers"]:
                a.update(attn_bits=4, mlp_bits=4)
            H["scenario"], H["variant"] = f"W4_E{eb}", "training_free"
            name = f"{m}_W4_E{eb}"
            plan = E.build_HT(H, T, f"{ART / m / 'rpi3bplus_kv8.saja'} (requantized)", SAJB / f"{name}.sajb",
                              plan_json=SAJB / f"{name}.plan.json", verbose=False)
            # NumPy check: dense INT4 weights, FP32 cache, first 16 windows
            s = sum(nll(forward(W, cfg, X[i].astype(np.int64))[0], Y[i]) for i in range(16))
            ref16 = math.exp(s / (16 * 256))
            c16 = json.loads(subprocess.run([str(BIN), "ppl", str(SAJB / f"{name}.sajb"), str(DATA / "eval_x.i32"),
                                             str(DATA / "eval_y.i32"), "16", "256"], capture_output=True, text=True,
                                            check=True).stdout)["ppl"]
            rec = dict(model=m, variant=f"W4_E{eb}", file_bytes=plan["file_bytes"], weight_bytes=plan["weight_bytes"],
                       arena_bytes=plan["arena_bytes"], kv_ring_bytes=plan["kv_ring_bytes"],
                       numpy_fp32cache_ppl_16win=ref16, c_runtime_ppl_16win=c16, calib_seconds=time.time() - t0)
            out.append(rec)
            log(f"{name}: {plan['file_bytes'] / 1e6:.2f} MB, 16-window PPL NumPy {ref16:.4f} vs C {c16:.4f}")
            RES.mkdir(parents=True, exist_ok=True)
            (RES / "w4_build.json").write_text(json.dumps(out, indent=1))


def cmd_eval():
    rows = json.loads((RES / "w4_build.json").read_text())
    for r in rows:
        f = SAJB / f"{r['model']}_{r['variant']}.sajb"
        for act in ("f32", "a8"):
            p = json.loads(subprocess.run([str(BIN), "ppl", str(f), str(DATA / "eval_x.i32"), str(DATA / "eval_y.i32"),
                                           "512", "256", "--act", act], capture_output=True, text=True, check=True).stdout)
            r[f"ppl_{act}"] = p["ppl"]
            b = json.loads(subprocess.run([str(BIN), "bench", str(f), "256", "5", "--act", act, "--cpu", "3"],
                                          capture_output=True, text=True, check=True).stdout)
            r[f"ms_{act}"] = b["ms_per_token_median_run"]
            r[f"cycles_{act}"] = b["pmu"]["cycles_per_token"]
            r["peak_rss_kb"] = b["peak_rss_kb"]
        log(f"{r['model']} {r['variant']}: PPL {r['ppl_f32']:.4f} / A8 {r['ppl_a8']:.4f}, "
            f"{r['ms_f32']:.3f} / {r['ms_a8']:.3f} ms/token")
        (RES / "w4.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    {"build": cmd_build, "eval": cmd_eval}[sys.argv[1]]()
