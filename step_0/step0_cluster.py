"""Step 0 addition - k-means weight clustering vs uniform quantization (CLUSTERING_PLAN.md).

For every trained base model (.bin from the "step 0" notebook):
  * fp32 reference, uniform INT8 / INT4 / INT3 (symmetric, group 32, float32 or float16 scales) and
    k-means clustering with one codebook per weight matrix (k = 16, 8; capped at 100 and at 1,000 iterations)
  * every 2-D weight is replaced (embedding/classifier, Wq Wk Wv Wo W1 W2 W3), norms stay fp32
  * held-out loss / perplexity on the exact Step 0 validation windows, top-1 agreement with fp32,
    relative weight error, and the model size in bytes

Writes results/clustering/{summary.json, summary.csv, codebooks_<model>.npz, window_nll_<model>.npz};
summary.json holds bootstrap 95 % CIs (per method and paired differences), see CLUSTERING_EXPERIMENTS.md.

    python step0_cluster.py                          # on Kaggle (inputs found under /kaggle/input)
    python step0_cluster.py --input path/to/step_0_results
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

import step0_config as C  # noqa: E402
from llama2c_format import read_model_bin  # noqa: E402
from llama_tf import LlamaTF  # noqa: E402
from step0_budget_check import clustered_bytes, storage_bytes  # noqa: E402

MATS = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")
Q = {8: 127, 4: 7, 3: 3}  # symmetric levels, as in lut_bench.c / llama2.c runq.c


# ------------------------------------------------------------------ weight transforms
# method names: fp32 | int{8,4,3} (float32 group scales) | int{4,3}h (float16 group scales)
#               k{16,8} (k-means, <= CLUSTER_ITERS iterations) | k{16,8}x (k-means, <= 1,000 iterations)
METHODS = ["fp32", "int8", "int4", "int4h", "int3", "int3h", "k16", "k16x", "k8", "k8x"]
LONG_ITERS = 1000


def parse(method):
    if method.startswith("int"):
        return "uniform", int(method[3:].rstrip("h")), method.endswith("h")
    if method.startswith("k"):
        return "kmeans", int(method[1:].rstrip("x")), method.endswith("x")
    return "fp32", 32, False


def kmeans_1d(w: np.ndarray, k: int, iters: int = C.CLUSTER_ITERS):
    """Lloyd's k-means on scalar weights. Returns (codebook float32, indices, iterations used, last centroid shift)."""
    x = w.astype(np.float64).ravel()
    c = np.quantile(x, (np.arange(k) + 0.5) / k)  # quantile seeding
    moved = 0.0
    for it in range(1, iters + 1):
        c.sort()
        idx = np.searchsorted((c[:-1] + c[1:]) / 2, x)  # exact nearest centroid in 1-D
        sums = np.bincount(idx, weights=x, minlength=k)
        cnt = np.bincount(idx, minlength=k)
        new = np.where(cnt > 0, sums / np.maximum(cnt, 1), c)
        moved = float(np.abs(new - c).max())
        c = new
        if moved < 1e-7:
            break
    c.sort()
    idx = np.searchsorted((c[:-1] + c[1:]) / 2, x)
    return c.astype(np.float32), idx.reshape(w.shape).astype(np.uint8), it, moved


def uniform_g32(w: np.ndarray, bits: int, fp16_scale: bool = False) -> np.ndarray:
    """Symmetric per-group (32 along the input dim) quantize -> dequantize; optionally float16 scales."""
    out_dim, in_dim = w.shape
    g = w.reshape(out_dim, in_dim // C.LUT_GROUP_SIZE, C.LUT_GROUP_SIZE)
    s = np.abs(g).max(-1, keepdims=True) / Q[bits]
    s[s == 0] = 1.0
    if fp16_scale:
        s = s.astype(np.float16).astype(np.float32)
    return (np.clip(np.round(g / s), -Q[bits] - (bits < 8), Q[bits]) * s).reshape(w.shape).astype(np.float32)


def transform(w: dict, method: str, store: dict | None = None):
    """Apply `method` to every 2-D weight. Returns (new weights, relative weight error)."""
    kind, b, flag = parse(method)
    out = {k: v.copy() for k, v in w.items()}
    err = tot = 0.0

    def one(m, name):
        nonlocal err, tot
        if kind == "uniform":
            q = uniform_g32(m, b, fp16_scale=flag)
        else:
            cb, idx, it, moved = kmeans_1d(m, b, LONG_ITERS if flag else C.CLUSTER_ITERS)
            q = cb[idx]
            if store is not None:
                store[f"{method}/{name}"] = cb
                store.setdefault(f"_iters/{method}", []).append(it)
                store.setdefault(f"_shift/{method}", []).append(moved)
        err += float(((q - m) ** 2).sum())
        tot += float((m ** 2).sum())
        return q

    out["tok_embeddings"] = one(w["tok_embeddings"], "tok_embeddings")
    for name in MATS:
        out[name] = np.stack([one(w[name][layer], f"{name}.{layer}") for layer in range(len(w[name]))])
    return out, math.sqrt(err / tot)


def size_bytes(cfg, method):
    kind, b, flag = parse(method)
    if kind == "fp32":
        return storage_bytes(cfg, 32)
    if kind == "kmeans":
        return clustered_bytes(cfg, b)
    full = storage_bytes(cfg, b)  # float32 scales
    if flag:  # float16 scales: 2 bytes less per group of 32 weights
        mats = cfg.vocab_size * cfg.dim + cfg.n_layers * (2 * cfg.dim * cfg.dim + 2 * cfg.dim * cfg.kv_dim
                                                          + 3 * cfg.dim * cfg.hidden_dim)
        full -= mats // C.LUT_GROUP_SIZE * 2
    return full


# ------------------------------------------------------------------ evaluation
def eval_windows(val: np.ndarray, n_win: int):
    T = C.SEQ_LEN
    n_win = min(n_win, (val.size - 1) // T)
    w = val[(np.arange(n_win) * T)[:, None] + np.arange(T + 1)].astype(np.int32)
    return w[:, :-1], w[:, 1:]


def evaluate(cfg, weights, xv, yv, ref_top1=None, batch=128):
    """Returns (per-window mean NLL [n_windows], top-1 ids, top-1 agreement with ref)."""
    model = LlamaTF(cfg).from_numpy(weights)
    fwd = tf.function(lambda x: model(x), jit_compile=bool(tf.config.list_physical_devices("GPU")))
    win_nll, agree, n, top1 = [], 0, 0, []
    for i in range(0, len(xv), batch):
        logits = fwd(tf.constant(xv[i:i + batch]))
        loss = tf.keras.losses.sparse_categorical_crossentropy(yv[i:i + batch], logits, from_logits=True)
        win_nll.append(tf.reduce_mean(loss, axis=-1).numpy().astype(np.float64))
        t1 = tf.argmax(logits, -1, output_type=tf.int32).numpy().astype(np.int16)
        top1.append(t1)
        n += t1.size
        if ref_top1 is not None:
            agree += int((t1 == ref_top1[i:i + batch]).sum())
    return np.concatenate(win_nll), np.concatenate(top1), (agree / n if ref_top1 is not None else 1.0)


# ------------------------------------------------------------------ statistics (E1)
B = 1000
PAIRS = [("int3", "k16"), ("k16", "int4"), ("int4h", "k16"), ("int3", "k8"), ("int3h", "k8"),
         ("k16", "k16x"), ("k8", "k8x"), ("int4h", "int4")]


def bootstrap(nll: dict, n_windows: int, seed=0):
    """95 % percentile CIs of PPL per method and of PPL(a) - PPL(b) for the paired comparisons."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_windows, size=(B, n_windows))
    boot = {m: np.exp(v[idx].mean(axis=1)) for m, v in nll.items()}

    def ci(a):
        return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]

    per = {m: {"ppl": round(float(np.exp(v.mean())), 4), "ci95": ci(boot[m])} for m, v in nll.items()}
    pairs = {}
    for a, b in PAIRS:
        if a in boot and b in boot:
            d = boot[a] - boot[b]
            pairs[f"{a} - {b}"] = {"diff": round(float(np.exp(nll[a].mean()) - np.exp(nll[b].mean())), 4),
                                   "ci95": ci(d), "share_above_0": round(float((d > 0).mean()), 4)}
    return per, pairs


def find_input(arg):
    if arg:
        return Path(arg)
    hits = glob.glob("/kaggle/input/**/step_0_results/models/tinystories-1m.bin", recursive=True)
    if hits:
        return Path(hits[0]).parents[1]
    return C.OUT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="folder of the Step 0 results (models/, data/val.bin)")
    ap.add_argument("--models", nargs="+", default=list(C.MODELS))
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--windows", type=int, default=C.EVAL_BATCHES * 128, help="6,400 = the Step 0 evaluation set")
    args = ap.parse_args()
    src = find_input(args.input)
    out_dir = C.CLUSTER_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"inputs: {src}\noutputs: {out_dir}\nTF {tf.__version__}, GPU: {tf.config.list_physical_devices('GPU')}")

    val = np.fromfile(src / "data" / "val.bin", dtype=np.uint16)
    xv, yv = eval_windows(val, args.windows)
    step0 = json.loads((src / "reports" / "pretraining_summary.json").read_text())
    rows, summary = [], {}
    for name in args.models:
        cfg, w = read_model_bin(src / "models" / f"{name}.bin", name)
        cb_store, nll = {}, {}
        ref_nll, ref_top1, _ = evaluate(cfg, w, xv, yv)
        ref_loss = float(ref_nll.mean())
        print(f"\n=== {name}: fp32 held-out loss {ref_loss:.4f} (Step 0 logged {step0[name]['heldout_loss_after']:.4f})")
        summary[name] = {"step0_logged_loss": step0[name]["heldout_loss_after"], "methods": {}}
        for m in args.methods:
            t0 = time.time()
            if m == "fp32":
                nll[m], agree, rel = ref_nll, 1.0, 0.0
            else:
                wq, rel = transform(w, m, cb_store)
                nll[m], _, agree = evaluate(cfg, wq, xv, yv, ref_top1)
            loss = float(nll[m].mean())
            size = size_bytes(cfg, m)
            r = {"model": name, "method": m, "heldout_loss": round(loss, 4), "ppl": round(math.exp(loss), 3),
                 "delta_ppl": round(math.exp(loss) - math.exp(ref_loss), 3), "top1_agreement": round(agree, 4),
                 "rel_weight_error": round(rel, 4), "bytes": int(size), "MiB": round(size / 2**20, 3),
                 "bits_per_weight": round(8 * size / cfg.to_dict()["n_params"], 3),
                 "seconds": round(time.time() - t0, 1)}
            if f"_iters/{m}" in cb_store:
                its, sh = cb_store.pop(f"_iters/{m}"), cb_store.pop(f"_shift/{m}")
                cap = LONG_ITERS if m.endswith("x") else C.CLUSTER_ITERS
                r.update(kmeans_iters_max=int(max(its)), kmeans_capped=int(sum(i >= cap for i in its)),
                         kmeans_matrices=len(its), kmeans_last_shift_max=float(max(sh)))
            rows.append(r)
            summary[name]["methods"][m] = r
            print(f"  {m:5s} ppl {r['ppl']:7.3f} (+{r['delta_ppl']:6.3f})  top1 {agree:.4f}  rel.err {rel:.4f}  "
                  f"{r['MiB']:.3f} MiB  {r['bits_per_weight']:.2f} b/w")
        per, pairs = bootstrap(nll, len(xv))
        summary[name]["bootstrap"] = {"per_method": per, "pairs": pairs, "resamples": B, "unit": "window of 256 tokens"}
        for k, v in pairs.items():
            print(f"  {k:14s} diff {v['diff']:+.4f}  95% CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
        np.savez_compressed(out_dir / f"window_nll_{name}.npz", **nll)
        np.savez(out_dir / f"codebooks_{name}.npz", **cb_store)

    summary["_setup"] = {"windows": int(len(xv)), "tokens_per_window": C.SEQ_LEN,
                         "kmeans_iters": {"k16/k8": C.CLUSTER_ITERS, "k16x/k8x": LONG_ITERS, "tolerance": 1e-7},
                         "uniform": "symmetric, group 32 along the input dim, one scale per group (float32, or "
                                    "float16 for int4h/int3h)",
                         "clustering": "1-D k-means per weight matrix, quantile seeding, float32 codebook",
                         "bootstrap": f"{B} resamples of the windows, percentile 95 % CI, paired for differences",
                         "note": "post-training, no fine-tuning; quality simulated in TensorFlow (dequantized weights)"}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_dir / "summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nwrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
