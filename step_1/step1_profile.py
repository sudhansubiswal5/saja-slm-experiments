"""Step 1 - Hessian-free sensitivity profiling (N1).

Every (layer l, option o) pair gets sensitivity scores from forward passes alone -> table S(l, o).

  5. Options (applied one at a time to the uncompressed model, see step1_config.py):
       quantization INT8 / INT4 / INT3 group-wise (attention and MLP weights, and the tied head),
       low-rank SVD of the MLP weights (rank r), attention-head pruning, transformer-block drop.
  6. Forward-only metrics, on the 256 calibration stories:
       out_err          S(l, o) = ||Y - Y_o||^2 / ||Y||^2,  Y = model output logits     <- the table S
       out_err_local    same ratio at the output of block l
       saliency         sum |W - W_o| * ||X||_2   (Wanda |W| * ||X||_2; equals Wanda's removed saliency
                        when weights are removed, i.e. for head pruning and block drop)
       block_influence  1 - cos(x_out, x_out_o) at block l; for "drop" x_out_o = x_in, so this is exactly
                        the ShortGPT block influence 1 - cos(x_in, x_out)
  7. Output: <model>/sensitivity_table.csv  (one row per (l, o)).
  8. Validation (needs gradients / many evaluations, which the method itself avoids):
       Hessian    Hutchinson tr(H_W) of every weight matrix, score = sum_W tr(H_W)/n_W * ||W - W_o||^2
                  (HAWQ-V2 style)
       true dPPL  perplexity on held-out TinyStories-valid windows with the option applied
       Spearman rho of every forward metric vs both, target rho > 0.8, plus the wall-clock cost of each.

Clustering options (STEP1_CLUSTER_PLAN.md): k16 / k8 = one k-means codebook per weight matrix (Step 0
step0_cluster.kmeans_1d, converged). `--only cluster` measures just these rows (+ paired w4 / w3 references with
per-window NLL, + the Step 6 KL(logits) proxy) and writes results/clustering/; the published results stay untouched.

Usage:
    python step1_profile.py --prepare                 # held-out windows for dPPL (once)
    python step1_profile.py --models tinystories-1m   # profile + validate one or more models
    python step1_profile.py --report                  # Spearman table and STEP1_REPORT.md
    python step1_profile.py --only cluster --models tinystories-1m   # clustering rows only
    python step1_profile.py --cluster-report          # bootstrap CIs, rho, checks -> STEP1_CLUSTER_REPORT.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

import step1_config as C

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
import tensorflow as tf  # noqa: E402

from llama2c_format import read_model_bin  # noqa: E402
from llama_tf import LlamaTF, _linear, apply_rope, rms_norm  # noqa: E402
from step0_build_lut import svd_ranks  # noqa: E402

ATTN = ("wq", "wk", "wv", "wo")
MLP = ("w1", "w2", "w3")
MATS = ATTN + MLP
X_OF = {"wq": 0, "wk": 0, "wv": 0, "wo": 1, "w1": 2, "w3": 2, "w2": 3}  # which input feeds each matrix
METRICS = ("out_err", "out_err_local", "saliency", "block_influence")
FIELDS = ("model", "layer", "component", "option", "family", "detail", *METRICS, "hessian_score", "ppl", "dppl")
EVAL_FILE = C.OUT / "data" / "eval_windows.npz"
# --only cluster: published Step 1 results (tables, traces, eval windows) and extra columns of the new rows
PUBLISHED = Path(os.environ.get("STEP1_PUBLISHED", C.OUT))
CLUSTER_FIELDS = (*FIELDS, "kl", "hessian_score_recomputed")
BASE_PPL_TOL = 1e-4


def _wkey(layer, component, option):
    """Key of a per-window NLL array in window_nll.npz."""
    return f"{layer}__{component}__{option}"


# ------------------------------------------------------------------------------ data
def prepare_eval():
    """Fixed held-out windows from TinyStories validation (never used in pre-training or calibration).

    Uses Step 0's tokenized validation stream (data/val.bin), i.e. the first windows of the same
    held-out set behind the Step 0 PPL numbers; falls back to TinyStories-valid.txt from the Hub."""
    T, n = C.C0.SEQ_LEN, C.EVAL_WINDOWS
    val = C.STEP0_RESULTS / "data" / "val.bin"
    if val.exists():
        ids, src = np.fromfile(val, dtype=np.uint16)[:n * T + 1].astype(np.int32), str(val)
    else:
        import sentencepiece as spm
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("roneneldan/TinyStories", "TinyStories-valid.txt", repo_type="dataset")
        with open(path, encoding="utf-8") as f:
            stories = [s.strip() for s in f.read().split("<|endoftext|>") if s.strip()]
        sp = spm.SentencePieceProcessor(model_file=str(C.STEP0_RESULTS / "data" / "tok2048.model"))
        ids, src = [], "TinyStories-valid.txt"
        for s in stories:
            ids += [1] + sp.encode(s)
            if len(ids) > n * T:
                break
        ids = np.asarray(ids[:n * T + 1], np.int32)
    w = ids[np.arange(n)[:, None] * T + np.arange(T + 1)]
    EVAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(EVAL_FILE, x=w[:, :-1], y=w[:, 1:])
    print(f"eval windows: {n} x {T} tokens from {src} -> {EVAL_FILE}")


def load_calibration(n=C.N_PROFILE):
    z = np.load(C.STEP0_RESULTS / "data" / "calibration.npz")
    tok = z["tokens"][:n].astype(np.int32)
    mask = (np.arange(tok.shape[1])[None, :] < z["lengths"][:n, None]).astype(np.float32)
    return tok, mask


# ------------------------------------------------------------------------------ options
def quantize(w, bits, g=C.GROUP_SIZE):
    """Group-wise symmetric round-to-nearest along the input dim; returns the de-quantized weights."""
    qmax = 2 ** (bits - 1) - 1
    wg = w.reshape(w.shape[0], -1, g)
    s = np.abs(wg).max(-1, keepdims=True) / qmax
    s[s == 0] = 1.0
    return (np.clip(np.round(wg / s), -qmax, qmax) * s).reshape(w.shape).astype(np.float32)


def low_rank(w, r):
    u, s, vt = np.linalg.svd(w.astype(np.float64), full_matrices=False)
    return ((u[:, :r] * s[:r]) @ vt[:r]).astype(np.float32)


def cluster(w, k):
    """k-means weight clustering (Step 0 kmeans_1d, converged): returns (dequantized cb[idx], codebook, info)."""
    from step0_cluster import kmeans_1d  # Step 0 code (STEP0_CODE on sys.path)

    cb, idx, it, shift = kmeans_1d(w, k, C.CLUSTER_ITERS)
    q = cb[idx]
    w64 = w.astype(np.float64)
    rel = float(np.sqrt(np.sum((q - w64) ** 2) / np.sum(w64 ** 2)))
    return q.astype(np.float32), cb, {"iters": int(it), "last_shift": float(shift),
                                      "converged": bool(shift < 1e-7), "rel_weight_error": rel}


def remove_heads(lw, heads, hd):
    out = {k: lw[k].copy() for k in ATTN}
    for h in heads:
        sl = slice(h * hd, (h + 1) * hd)
        out["wq"][sl] = out["wk"][sl] = out["wv"][sl] = 0.0
        out["wo"][:, sl] = 0.0
    return out


# ------------------------------------------------------------------------------ profiler
@tf.function(reduce_retracing=True)
def _stats(y, yh, m):
    """Masked sums of ||y - yh||^2, ||y||^2 and (1 - cos(y, yh)) over the token positions."""
    num = tf.reduce_sum(tf.reduce_sum(tf.square(y - yh), -1) * m)
    den = tf.reduce_sum(tf.reduce_sum(tf.square(y), -1) * m)
    cos = tf.reduce_sum(y * yh, -1) / (tf.norm(y, axis=-1) * tf.norm(yh, axis=-1) + 1e-12)
    return tf.stack([num, den, tf.reduce_sum((1.0 - cos) * m)])


@tf.function(reduce_retracing=True)
def _kl(l0, l1, m):
    """KL(p_FP32 || p_option) summed over the masked tokens, and the token count (as step_6/step6_tier1.py)."""
    lp0, lp1 = tf.nn.log_softmax(l0, -1), tf.nn.log_softmax(l1, -1)
    kl = tf.reduce_sum(tf.exp(lp0) * (lp0 - lp1), -1)
    return tf.stack([tf.reduce_sum(kl * m), tf.reduce_sum(m)])


class Profiler:
    def __init__(self, name: str, n_profile: int = C.N_PROFILE, scores_only: bool = False, out_dir=None,
                 only: str | None = None):
        self.name, self.n_profile, self.scores_only, self.only = name, n_profile, scores_only, only
        self.with_kl = only == "cluster"           # Step 6 KL proxy for the new rows
        self._cl, self.codebooks, self.kmeans_log = {}, {}, []
        self.dir = (out_dir or C.OUT) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg, self.w = read_model_bin(C.STEP0_RESULTS / "models" / f"{name}.bin", name)
        assert self.cfg.n_kv_heads == self.cfg.n_heads, "head pruning below assumes MHA"
        self.model = LlamaTF(self.cfg).from_numpy(self.w)
        self.orig = [{k: self.w[k][l] for k in MATS} for l in range(self.cfg.n_layers)]
        self._fwd = tf.function(self._forward, reduce_retracing=True)
        self._logits = tf.function(lambda t: self.model(t), reduce_retracing=True)
        self.rows, self.dw2 = [], []  # dw2[i] = {(layer, matrix): ||dW||^2} of row i
        self.timing = {"profile_s": 0.0, "hessian_s": 0.0, "dppl_s": 0.0}
        self.passes = {"profile_forward_batches": 0, "dppl_forward_batches": 0, "hvp_batches": 0}

    # ---- forward passes -----------------------------------------------------------
    def _forward(self, tokens):
        m, c = self.model, self.cfg
        T = tf.shape(tokens)[1]
        cos, sin = m._cos[:T], m._sin[:T]
        x = tf.gather(m.tok_embeddings, tokens)
        hs = []
        for b in m.blocks:
            x = b(x, cos, sin)
            hs.append(x)
        logits = tf.matmul(rms_norm(x, m.norm, c.norm_eps), tf.cast(m.tok_embeddings, tf.float32), transpose_b=True)
        return tf.stack(hs), logits

    def _block_inputs(self, blk, x, cos, sin, msk):
        """TransformerBlock.call, also returning the masked sum of squares of every matrix input."""
        c = self.cfg
        B, T = tf.shape(x)[0], tf.shape(x)[1]
        hn = rms_norm(x, blk.attention_norm, c.norm_eps)
        q = tf.reshape(_linear(hn, blk.wq), (B, T, c.n_heads, c.head_dim))
        k = tf.reshape(_linear(hn, blk.wk), (B, T, c.n_kv_heads, c.head_dim))
        v = tf.reshape(_linear(hn, blk.wv), (B, T, c.n_kv_heads, c.head_dim))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        sc = tf.einsum("bqhd,bkhd->bhqk", q, k) / float(np.sqrt(c.head_dim))
        causal = tf.linalg.band_part(tf.ones((T, T), tf.bool), -1, 0)
        att = tf.nn.softmax(tf.where(causal[None, None], sc, -1e9), axis=-1)
        o = tf.reshape(tf.einsum("bhqk,bkhd->bqhd", att, v), (B, T, c.dim))
        x = x + _linear(o, blk.wo)
        hn2 = rms_norm(x, blk.ffn_norm, c.norm_eps)
        hid = tf.nn.silu(_linear(hn2, blk.w1)) * _linear(hn2, blk.w3)
        x = x + _linear(hid, blk.w2)
        sq = lambda a: tf.reduce_sum(tf.square(a) * msk[..., None], axis=[0, 1])  # noqa: E731
        return x, [sq(hn), sq(o), sq(hn2), sq(hid)]

    def activation_norms(self):
        """||X_j||_2 over all calibration tokens for the input of every weight matrix (Wanda)."""
        m = self.model
        acc = None

        @tf.function(reduce_retracing=True)
        def run(t, msk):
            T = tf.shape(t)[1]
            cos, sin = m._cos[:T], m._sin[:T]
            x = tf.gather(m.tok_embeddings, t)
            out = []
            for b in m.blocks:
                x, s = self._block_inputs(b, x, cos, sin, msk)
                out.append(s)
            xn = rms_norm(x, m.norm, self.cfg.norm_eps)
            logits = tf.matmul(xn, tf.cast(m.tok_embeddings, tf.float32), transpose_b=True)
            return out, tf.reduce_sum(tf.square(xn) * msk[..., None], axis=[0, 1]), logits

        diff = 0.0
        for (t, msk), (_, lg0) in zip(self.batches, self.base):
            per_layer, cls, lg = run(t, msk)
            diff = max(diff, float(tf.reduce_max(tf.abs(lg - lg0))))
            cur = [[a.numpy() for a in s] for s in per_layer] + [[cls.numpy()]]
            acc = cur if acc is None else [[a + b for a, b in zip(x, y)] for x, y in zip(acc, cur)]
        self.xnorm = [[np.sqrt(a) for a in s] for s in acc]  # [layer][input] ; [-1][0] = classifier input
        self.check_maxdiff = diff

    def forward_metrics(self, layer):
        acc = np.zeros(9)
        for (t, msk), (hs0, lg0) in zip(self.batches, self.base):
            hs, lg = self._fwd(t)
            g = _stats(lg0, lg, msk).numpy()
            loc = g if layer < 0 else _stats(hs0[layer], hs[layer], msk).numpy()
            kl = _kl(lg0, lg, msk).numpy() if self.with_kl else (0.0, 1.0)
            acc += [*g, *loc, float(tf.reduce_sum(msk)), *kl]
            self.passes["profile_forward_batches"] += 1
        out = {"out_err": acc[0] / acc[1], "out_err_local": acc[3] / acc[4], "block_influence": acc[5] / acc[6]}
        if self.with_kl:
            out["kl"] = acc[7] / acc[8]
        return out

    def eval_ppl(self):
        """Held-out PPL (formula unchanged); also keeps the per-window mean NLL in self.last_win."""
        tot, cnt, win = 0.0, 0, []
        for x, y in self.eval:
            ce = tf.nn.sparse_softmax_cross_entropy_with_logits(y, self._logits(x))
            tot += float(tf.reduce_sum(ce))
            cnt += int(np.prod(ce.shape))
            win.append(tf.reduce_mean(ce, axis=1).numpy().astype(np.float64))
            self.passes["dppl_forward_batches"] += 1
        self.last_win = np.concatenate(win)
        return float(np.exp(tot / cnt))

    def clustered(self, layer, mat, k):
        """k-means version of one matrix (cached: k16 / k8 are computed once per matrix)."""
        key = (layer, mat, k)
        if key not in self._cl:
            w = self.w["tok_embeddings"] if layer < 0 else self.orig[layer][mat]
            t0 = time.time()
            q, cb, info = cluster(w, k)
            self.timing["kmeans_s"] = self.timing.get("kmeans_s", 0.0) + time.time() - t0
            self._cl[key] = q
            self.codebooks[f"k{k}/{mat}" + ("" if layer < 0 else f".{layer}")] = cb
            self.kmeans_log.append({"layer": layer, "matrix": mat, "k": k, "n_weights": int(w.size), **info,
                                    "seconds": round(time.time() - t0, 3)})
        return self._cl[key]

    # ---- one option -----------------------------------------------------------------
    def _assign(self, layer, mats):
        if layer < 0:
            self.model.tok_embeddings.assign(mats["tok_embeddings"])
        else:
            for k, v in mats.items():
                getattr(self.model.blocks[layer], k).assign(v)

    def measure(self, layer, component, option, family, new, detail="", is_ref=False):
        """Apply `new` (modified matrices of one layer), score it, restore the weights.

        is_ref=True marks a paired reference row of --only cluster (re-measured w4 / w3, not a new option)."""
        ref = {"tok_embeddings": self.w["tok_embeddings"]} if layer < 0 else self.orig[layer]
        t0 = time.time()
        self._assign(layer, new)
        row = self.forward_metrics(layer)
        xin = [self.xnorm[-1][0]] if layer < 0 else self.xnorm[layer]
        row["saliency"] = float(sum(np.sum(np.abs(ref[k] - v) * xin[0 if layer < 0 else X_OF[k]][None, :])
                                    for k, v in new.items()))
        self.timing["profile_s"] += time.time() - t0
        if self.scores_only:
            row["ppl"] = row["dppl"] = float("nan")
        else:
            t0 = time.time()
            row["ppl"] = self.eval_ppl()
            self.timing["dppl_s"] += time.time() - t0
            row["dppl"] = row["ppl"] - self.base_ppl
            row["_win"] = self.last_win
        self._assign(layer, {k: ref[k] for k in new})  # restore
        row.update(model=self.name, layer=layer, component=component, option=option, family=family, detail=detail,
                   _ref=is_ref)
        self.rows.append(row)
        self.dw2.append({(layer, k): float(np.sum((ref[k] - v).astype(np.float64) ** 2)) for k, v in new.items()})
        if not self.scores_only:
            print(f"  L{layer:>2} {component:5s} {option:13s} S={row['out_err']:.3e}  sal={row['saliency']:.3e}  "
                  f"BI={row['block_influence']:.3e}  dPPL={row['dppl']:+.4f}", flush=True)
        return row

    # ---- Hessian reference (validation only) ------------------------------------------
    def hessian_traces(self, fname="hessian_traces.csv"):
        """Hutchinson tr(H_W) = E[v^T H v], v Rademacher, one HVP (double backprop) per probe."""
        m = self.model
        keys = [(-1, "tok_embeddings")] + [(l, k) for l in range(self.cfg.n_layers) for k in MATS]
        tvars = [m.tok_embeddings] + [getattr(m.blocks[l], k) for l in range(self.cfg.n_layers) for k in MATS]

        @tf.function(reduce_retracing=True)
        def vhv(x, y, msk, vs):
            with tf.GradientTape() as t2:
                with tf.GradientTape() as t1:
                    ce = tf.nn.sparse_softmax_cross_entropy_with_logits(y, m(x))
                    loss = tf.reduce_sum(ce * msk) / tf.reduce_sum(msk)
                g = [tf.convert_to_tensor(a) for a in t1.gradient(loss, tvars)]
                gv = tf.add_n([tf.reduce_sum(a * v) for a, v in zip(g, vs)])
            hv = t2.gradient(gv, tvars)
            return tf.stack([tf.reduce_sum(v * tf.convert_to_tensor(h)) for v, h in zip(vs, hv)])

        tok, msk = self.calib
        B = C.HESS_BATCH
        hb = [(tf.constant(tok[i:i + B, :-1]), tf.constant(tok[i:i + B, 1:]), tf.constant(msk[i:i + B, 1:]))
              for i in range(0, len(tok), B)]
        gen = tf.random.Generator.from_seed(C.SEED)
        t0 = time.time()
        samples = []
        for s in range(C.HUTCH_SAMPLES):
            vs = [tf.sign(gen.uniform(v.shape) - 0.5) for v in tvars]
            samples.append(vhv(*hb[s % len(hb)], vs).numpy())
            self.passes["hvp_batches"] += 1
        self.timing["hessian_s"] = time.time() - t0
        S = np.asarray(samples, np.float64)
        n = {key: int(np.prod(v.shape)) for key, v in zip(keys, tvars)}
        self.htrace = {key: S[:, i].mean() for i, key in enumerate(keys)}
        self.htrace_sem = {key: S[:, i].std(ddof=1) / np.sqrt(len(S)) for i, key in enumerate(keys)}
        self.hn = n
        with open(self.dir / fname, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["layer", "matrix", "n_params", "trace", "trace_sem", "trace_per_param"])
            for i, key in enumerate(keys):
                wr.writerow([*key, n[key], S[:, i].mean(), S[:, i].std(ddof=1) / np.sqrt(len(S)),
                             S[:, i].mean() / n[key]])
        for row, d in zip(self.rows, self.dw2):
            row["hessian_score"] = float(sum(self.htrace[k] / n[k] * v for k, v in d.items()))

    # ---- run everything ------------------------------------------------------------
    def run(self):
        c, t_start = self.cfg, time.time()
        print(f"=== {self.name}: dim {c.dim}, layers {c.n_layers}, heads {c.n_heads}, hidden {c.hidden_dim}", flush=True)
        self.calib = load_calibration(self.n_profile)
        tok, msk = self.calib
        P = C.PROFILE_BATCH
        self.batches = [(tf.constant(tok[i:i + P]), tf.constant(msk[i:i + P])) for i in range(0, len(tok), P)]
        # --only cluster evaluates on the exact published windows
        eval_file = PUBLISHED / "data" / "eval_windows.npz" if self.only else EVAL_FILE
        ev = {"x": np.zeros((0, 1), np.int32)} if self.scores_only else np.load(eval_file)
        E = C.EVAL_BATCH
        self.eval = [(tf.constant(ev["x"][i:i + E]), tf.constant(ev["y"][i:i + E])) for i in range(0, len(ev["x"]), E)]

        t0 = time.time()
        self.base = [self._fwd(t) for t, _ in self.batches]
        self.activation_norms()
        self.timing["profile_s"] += time.time() - t0
        if self.scores_only:
            self.base_ppl = float("nan")
        else:
            t0 = time.time()
            self.base_ppl = self.eval_ppl()
            self.base_win = self.last_win
            self.timing["dppl_s"] += time.time() - t0
        print(f"base PPL {self.base_ppl:.4f} on {len(ev['x'])} held-out windows; {int(msk.sum())} calibration tokens; "
              f"instrumented forward max |dlogit| {self.check_maxdiff:.2e}", flush=True)
        if self.only:  # K1: the base model and windows must reproduce the published Step 1 baseline
            pub = json.loads((PUBLISHED / self.name / "summary.json").read_text())["base_ppl"]
            self.base_check = {"published": pub, "measured": self.base_ppl, "abs_diff": abs(self.base_ppl - pub),
                               "tol": BASE_PPL_TOL}
            if abs(self.base_ppl - pub) > BASE_PPL_TOL:
                raise SystemExit(f"STOP {self.name}: base PPL {self.base_ppl:.6f} != published {pub:.6f}")
            print(f"K1 base PPL matches the published value ({pub:.6f}, |diff| {abs(self.base_ppl - pub):.2e})",
                  flush=True)
            return self._run_cluster(t_start)

        hd, H, head_order = c.head_dim, c.n_heads, {}
        for l in range(c.n_layers):
            lw = self.orig[l]
            for bits in C.QUANT_BITS:
                self.measure(l, "attn", f"w{bits}", "quant", {k: quantize(lw[k], bits) for k in ATTN}, f"g{C.GROUP_SIZE}")
                self.measure(l, "mlp", f"w{bits}", "quant", {k: quantize(lw[k], bits) for k in MLP}, f"g{C.GROUP_SIZE}")
            for k in C.CLUSTER_KS:
                self.measure(l, "attn", f"k{k}", C.CLUSTER_FAMILY, {m: self.clustered(l, m, k) for m in ATTN},
                             "per-matrix codebook")
                self.measure(l, "mlp", f"k{k}", C.CLUSTER_FAMILY, {m: self.clustered(l, m, k) for m in MLP},
                             "per-matrix codebook")
            for r in svd_ranks(c):
                self.measure(l, "mlp", f"svd{r}", "svd", {k: low_rank(lw[k], r) for k in MLP}, f"rank {r}")
            single = [self.measure(l, "attn", f"prune_head{j}", "heads", remove_heads(lw, [j], hd), f"remove [{j}]")
                      for j in range(H)]
            order = [int(j) for j in np.argsort([r["out_err"] for r in single])]  # least sensitive first
            head_order[l] = order
            for keep in range(H - 1, 0, -1):
                gone = sorted(order[:H - keep])
                self.measure(l, "attn", f"heads{keep}", "heads", remove_heads(lw, gone, hd), f"remove {gone}")
            self.measure(l, "block", "drop", "drop", {k: np.zeros_like(lw[k]) for k in MATS}, "skip block")
        for bits in C.QUANT_BITS:
            self.measure(-1, "head", f"w{bits}", "quant",
                         {"tok_embeddings": quantize(self.w["tok_embeddings"], bits)}, f"g{C.GROUP_SIZE} tied")
        for k in C.CLUSTER_KS:
            self.measure(-1, "head", f"k{k}", C.CLUSTER_FAMILY,
                         {"tok_embeddings": self.clustered(-1, "tok_embeddings", k)}, "one codebook, tied")

        if self.scores_only:
            for row in self.rows:
                row["hessian_score"] = float("nan")
        else:
            print("Hessian traces (validation reference) ...", flush=True)
            self.hessian_traces()

        with open(self.dir / "sensitivity_table.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=FIELDS)
            wr.writeheader()
            wr.writerows({k: r[k] for k in FIELDS} for r in self.rows)
        summary = {
            "model": self.name, "config": c.to_dict(), "base_ppl": self.base_ppl,
            "eval_windows": len(ev["x"]), "eval_tokens": int(ev["x"].size),
            "calibration_stories": int(len(tok)), "calibration_tokens": int(msk.sum()),
            "n_options": len(self.rows), "head_order_least_sensitive_first": head_order,
            "instrumented_forward_max_abs_diff": self.check_maxdiff,
            "hutchinson_samples": C.HUTCH_SAMPLES, "timing_s": {k: round(v, 2) for k, v in self.timing.items()},
            "passes": self.passes, "total_s": round(time.time() - t_start, 1),
            "gpu": [d.name for d in tf.config.list_physical_devices("GPU")],
        }
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"=== {self.name} done: {len(self.rows)} options, timing {summary['timing_s']}", flush=True)

    # ---- --only cluster ---------------------------------------------------------------
    def _run_cluster(self, t_start):
        """k16 / k8 rows (+ paired w4 / w3 references), Hessian score from the published traces, checks K2-K6."""
        c, G = self.cfg, f"g{C.GROUP_SIZE}"
        for l in range(c.n_layers):
            lw = self.orig[l]
            for comp, mats in (("attn", ATTN), ("mlp", MLP)):
                for bits in C.CLUSTER_REF_BITS:
                    self.measure(l, comp, f"w{bits}", "quant", {k: quantize(lw[k], bits) for k in mats}, G, is_ref=True)
                for k in C.CLUSTER_KS:
                    self.measure(l, comp, f"k{k}", C.CLUSTER_FAMILY, {m: self.clustered(l, m, k) for m in mats},
                                 "per-matrix codebook")
        emb = self.w["tok_embeddings"]
        for bits in C.CLUSTER_REF_BITS:
            self.measure(-1, "head", f"w{bits}", "quant", {"tok_embeddings": quantize(emb, bits)}, f"{G} tied", is_ref=True)
        for k in C.CLUSTER_KS:
            self.measure(-1, "head", f"k{k}", C.CLUSTER_FAMILY, {"tok_embeddings": self.clustered(-1, "tok_embeddings", k)},
                         "one codebook, tied")

        # Hessian score: published traces (same scale as the published rows); re-run Hutchinson as check K3
        print("Hessian traces (re-run as a check) ...", flush=True)
        self.hessian_traces("hessian_traces_recomputed.csv")
        pub_tr = {(int(r["layer"]), r["matrix"]): r for r in csv.DictReader(open(PUBLISHED / self.name / "hessian_traces.csv"))}
        for row, d in zip(self.rows, self.dw2):
            row["hessian_score_recomputed"] = row["hessian_score"]
            row["hessian_score"] = float(sum(float(pub_tr[k]["trace"]) / int(pub_tr[k]["n_params"]) * v for k, v in d.items()))
        rel = {k: abs(self.htrace[k] - float(r["trace"])) / abs(float(r["trace"])) for k, r in pub_tr.items()}
        in_sem = {k: abs(self.htrace[k] - float(r["trace"])) / max(float(r["trace_sem"]), 1e-30) for k, r in pub_tr.items()}
        trace_check = {"n_matrices": len(rel), "max_rel_diff": max(rel.values()),
                       "median_rel_diff": float(np.median(list(rel.values()))),
                       "median_diff_in_published_sem": float(np.median(list(in_sem.values()))),
                       "max_diff_in_published_sem": max(in_sem.values())}

        # K2: re-measured w4 / w3 against the published rows
        pub = {(int(r["layer"]), r["component"], r["option"]): r
               for r in csv.DictReader(open(PUBLISHED / self.name / "sensitivity_table.csv"))}
        new = [r for r in self.rows if not r["_ref"]]
        refs = [r for r in self.rows if r["_ref"]]
        for r in refs:
            p = pub[(r["layer"], r["component"], r["option"])]
            r["published_dppl"], r["published_out_err"] = float(p["dppl"]), float(p["out_err"])
            r["published_hessian_score"] = float(p["hessian_score"])
        ref_check = {
            "n_rows": len(refs),
            "max_abs_dppl_diff": max(abs(r["dppl"] - r["published_dppl"]) for r in refs),
            "max_rel_out_err_diff": max(abs(r["out_err"] - r["published_out_err"]) / r["published_out_err"] for r in refs),
            "max_rel_hessian_score_diff": max(abs(r["hessian_score"] - r["published_hessian_score"])
                                              / abs(r["published_hessian_score"]) for r in refs)}

        # K5: codebooks vs Step 0's converged codebooks (k16x / k8x) of the same matrices
        cb_check = {"compared": 0, "max_abs_diff": None, "source": None}
        cdir = Path(os.environ.get("STEP0_CLUSTER_DIR", C.STEP0_RESULTS / "clustering"))
        if (cdir / f"codebooks_{self.name}.npz").exists():
            z = np.load(cdir / f"codebooks_{self.name}.npz")  # keys "k16x/wq.0", "k8x/tok_embeddings", ...
            s0 = {key: key.replace("/", "x/", 1) for key in self.codebooks}
            diffs = [float(np.max(np.abs(cb - z[s0[key]]))) for key, cb in self.codebooks.items() if s0[key] in z.files]
            cb_check = {"compared": len(diffs), "of": len(self.codebooks),
                        "max_abs_diff": max(diffs) if diffs else None, "source": str(cdir)}

        # outputs (only under results/clustering/<model>/)
        with open(self.dir / "sensitivity_table_cluster.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=CLUSTER_FIELDS)
            wr.writeheader()
            wr.writerows({k: r[k] for k in CLUSTER_FIELDS} for r in new)
        rf = (*CLUSTER_FIELDS, "published_dppl", "published_out_err", "published_hessian_score")
        with open(self.dir / "quant_ref_table.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=rf)
            wr.writeheader()
            wr.writerows({k: r[k] for k in rf} for r in refs)
        np.savez_compressed(self.dir / "window_nll.npz", base=self.base_win,
                            **{_wkey(r["layer"], r["component"], r["option"]): r["_win"] for r in self.rows})
        np.savez(self.dir / "codebooks.npz", **self.codebooks)
        with open(self.dir / "kmeans.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(self.kmeans_log[0]))
            wr.writeheader()
            wr.writerows(self.kmeans_log)
        finite = all(np.isfinite([r[k] for k in (*METRICS, "kl", "hessian_score", "dppl")]).all() for r in new)
        summary = {
            "model": self.name, "config": c.to_dict(), "base_ppl": self.base_ppl,
            "eval_windows": len(self.base_win), "calibration_stories": int(len(self.calib[0])),
            "calibration_tokens": int(self.calib[1].sum()), "n_new_rows": len(new), "n_ref_rows": len(refs),
            "checks": {"K1_base_ppl": self.base_check, "K2_ref_rows": ref_check, "K3_hessian_traces": trace_check,
                       "K4_kmeans": {"matrices": len(self.kmeans_log),
                                     "not_converged": [d for d in self.kmeans_log if not d["converged"]],
                                     "max_iters": max(d["iters"] for d in self.kmeans_log)},
                       "K5_codebooks_vs_step0": cb_check, "K6_all_finite": bool(finite)},
            "instrumented_forward_max_abs_diff": self.check_maxdiff, "hutchinson_samples": C.HUTCH_SAMPLES,
            "kmeans": {"iters_cap": C.CLUSTER_ITERS, "tolerance": 1e-7, "seeding": "quantiles"},
            "timing_s": {k: round(v, 2) for k, v in self.timing.items()}, "passes": self.passes,
            "total_s": round(time.time() - t_start, 1), "gpu": [d.name for d in tf.config.list_physical_devices("GPU")],
        }
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"=== {self.name} cluster done: {len(new)} new rows, {len(refs)} reference rows; checks "
              f"{json.dumps(summary['checks'], default=str)[:600]}", flush=True)


# ------------------------------------------------------------------------------ report
def spearman(a, b):
    from scipy.stats import spearmanr

    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def report():
    rows_out, md = [], ["# Step 1 - Hessian-free sensitivity profiling: results", ""]
    fams = ("all", "quant", "svd", "heads", "drop")
    for name in C.MODELS:
        p = C.OUT / name / "sensitivity_table.csv"
        if not p.exists():
            continue
        rows = list(csv.DictReader(open(p)))
        s = json.loads((C.OUT / name / "summary.json").read_text())
        t = s["timing_s"]
        md += [f"## {name}", "",
               f"base PPL {s['base_ppl']:.3f} ({s['eval_tokens']:,} held-out tokens), {s['n_options']} (layer, option) pairs, "
               f"{s['calibration_tokens']:,} calibration tokens.", "",
               "| Cost | seconds | passes |", "|---|---|---|",
               f"| forward-only scores (all 4 metrics) | {t['profile_s']:.1f} | {s['passes']['profile_forward_batches']} forward batches |",
               f"| Hessian traces ({s['hutchinson_samples']} Hutchinson probes) | {t['hessian_s']:.1f} | {s['passes']['hvp_batches']} HVP batches |",
               f"| true dPPL | {t['dppl_s']:.1f} | {s['passes']['dppl_forward_batches']} forward batches |", "",
               "Spearman rho (all options / per family):", "",
               "| metric | vs | " + " | ".join(fams) + " |", "|---|---|" + "---|" * len(fams)]
        for metric in (*METRICS, "hessian_score"):
            for ref in ("dppl", "hessian_score"):
                if metric == ref:
                    continue
                vals = []
                for fam in fams:
                    sub = [r for r in rows if fam == "all" or r["family"] == fam]
                    rho = spearman([r[metric] for r in sub], [r[ref] for r in sub])
                    vals.append(rho)
                    rows_out.append({"model": name, "metric": metric, "vs": ref, "family": fam, "n": len(sub),
                                     "rho": rho, "pass": bool(rho > C.RHO_TARGET)})
                md.append(f"| {metric} | {ref} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
        top = sorted(rows, key=lambda r: -float(r["out_err"]))
        md += ["", "Most / least sensitive by S = out_err:", "", "| layer | option | S | dPPL |", "|---|---|---|---|"]
        md += [f"| {r['layer']} | {r['component']} {r['option']} | {float(r['out_err']):.3e} | {float(r['dppl']):+.4f} |"
               for r in top[:8] + top[-5:]]
        md.append("")
    with open(C.OUT / "spearman.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["model", "metric", "vs", "family", "n", "rho", "pass"])
        wr.writeheader()
        wr.writerows(rows_out)
    all_rows = [r for n in C.MODELS if (C.OUT / n / "sensitivity_table.csv").exists()
                for r in csv.DictReader(open(C.OUT / n / "sensitivity_table.csv"))]
    with open(C.OUT / "sensitivity_table_all.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(all_rows)
    (C.OUT / "STEP1_REPORT.md").write_text("\n".join(md))
    print("\n".join(md))


# ------------------------------------------------------------------------------ cheaper scoring
CHEAP_DIR = C.OUT / "cheap"


def _ref(name, what):
    """Full-run reference files: STEP1_REF/ref_<model>_{table.csv,summary.json} or OUT/<model>/."""
    ref = Path(os.environ.get("STEP1_REF", C.OUT))
    flat = ref / f"ref_{name}_{'table.csv' if what == 'table' else 'summary.json'}"
    return flat if flat.exists() else C.OUT / name / ("sensitivity_table.csv" if what == "table" else "summary.json")


def compare_cheap(ns):
    """Forward scores from N calibration stories vs the full run's true dPPL and Hessian score."""
    fams = ("all", "quant", "svd", "heads", "drop")
    out, md = [], ["# Step 1 - forward-only scores with fewer calibration stories", "",
                   "References (true dPPL, Hessian score, their cost) come from the full Step 1 run.", ""]
    for name in C.MODELS:
        ref = {(r["layer"], r["component"], r["option"]): r for r in csv.DictReader(open(_ref(name, "table")))}
        rs = json.loads(_ref(name, "summary").read_text())
        md += [f"## {name}", "", f"Reference cost: Hessian {rs['timing_s']['hessian_s']:.1f} s, true dPPL "
               f"{rs['timing_s']['dppl_s']:.1f} s, forward scores with {rs['calibration_stories']} stories "
               f"{rs['timing_s']['profile_s']:.1f} s.", "",
               "| stories | tokens | seconds | vs Hessian time | S vs dPPL (all / quant / svd / heads / drop) | S vs Hessian (all) | "
               "S(N) vs S(256) | BI vs dPPL (all) |", "|---|---|---|---|---|---|---|---|"]
        for n in ns:
            p = CHEAP_DIR / f"n{n}" / name
            if not (p / "sensitivity_table.csv").exists():
                continue
            rows = list(csv.DictReader(open(p / "sensitivity_table.csv")))
            s = json.loads((p / "summary.json").read_text())
            for r in rows:
                f = ref[(r["layer"], r["component"], r["option"])]
                r["dppl"], r["hessian_score"], r["S_full"] = f["dppl"], f["hessian_score"], f["out_err"]
            res = {}
            for metric in (*METRICS, "S_full"):
                for vs in ("dppl", "hessian_score", "S_full"):
                    if metric == vs or (metric == "S_full" and vs != "dppl"):
                        continue
                    for fam in fams:
                        sub = [r for r in rows if fam == "all" or r["family"] == fam]
                        rho = spearman([r[metric] for r in sub], [r[vs] for r in sub])
                        res[metric, vs, fam] = rho
                        out.append({"model": name, "stories": n, "tokens": s["calibration_tokens"], "metric": metric,
                                    "vs": vs, "family": fam, "n": len(sub), "rho": rho, "pass": bool(rho > C.RHO_TARGET)})
            t = s["timing_s"]["profile_s"]
            md.append(f"| {n} | {s['calibration_tokens']:,} | {t:.1f} | {t / rs['timing_s']['hessian_s']:.2f}x | "
                      + " / ".join(f"{res['out_err', 'dppl', f]:.3f}" for f in fams)
                      + f" | {res['out_err', 'hessian_score', 'all']:.3f} | {res['out_err', 'S_full', 'all']:.3f} | "
                      f"{res['block_influence', 'dppl', 'all']:.3f} |")
        md.append("")
    with open(CHEAP_DIR / "cheap_spearman.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["model", "stories", "tokens", "metric", "vs", "family", "n", "rho", "pass"])
        wr.writeheader()
        wr.writerows(out)
    (CHEAP_DIR / "CHEAP_REPORT.md").write_text("\n".join(md))
    print("\n".join(md))


# ------------------------------------------------------------------------------ clustering report
PAIRS = (("k16", "w4"), ("k8", "w3"))
C2_EXPECT = {"tinystories-1m": "below", "tinystories-3m": "below", "tinystories-8m": "above"}  # Step 0 whole-model


def _proxies_file(name):
    """Step 6 part A proxies (KL of every published row): dataset copy or the local step_6 results."""
    flat = Path(os.environ.get("STEP1_REF", C.OUT)) / f"ref_{name}_proxies.csv"
    return flat if flat.exists() else C.HERE.parent / "step_6" / "results" / "proxies" / name / "proxies.csv"


def _ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def _f(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def cluster_report(models=None):
    """Paired bootstrap CIs, layer-rank agreement, rho and checks for the --only cluster rows (claims C1-C6)."""
    from scipy.stats import spearmanr

    out, B = C.CLUSTER_OUT, C.BOOT_RESAMPLES
    pairs_rows, comp_rows, rank_rows, rho_rows, all_new, res = [], [], [], [], [], {}
    md = ["# Step 1 - clustering options: report (generated by `step1_profile.py --cluster-report`)", "",
          f"Paired bootstrap: {B} resamples of the held-out windows, percentile 95 % CI; one index set per model, "
          "shared by every option. dPPL = PPL(option) - PPL(base). Claims and pass rules: `STEP1_CLUSTER_PLAN.md`.", ""]
    for name in models or C.MODELS:
        d = out / name
        if not (d / "sensitivity_table_cluster.csv").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        num = lambda r: {**r, **{k: float(r[k]) for k in r if k not in  # noqa: E731
                                 ("model", "component", "option", "family", "detail")}, "layer": int(r["layer"])}
        new = [num(r) for r in csv.DictReader(open(d / "sensitivity_table_cluster.csv"))]
        refs = [num(r) for r in csv.DictReader(open(d / "quant_ref_table.csv"))]
        all_new += [{k: r[k] for k in CLUSTER_FIELDS} for r in new]
        z = np.load(d / "window_nll.npz")
        W = len(z["base"])
        idx = np.random.default_rng(C.SEED).integers(0, W, size=(B, W))
        bp = {k: np.exp(z[k][idx].mean(axis=1)) for k in z.files}
        pt = {k: float(np.exp(z[k].mean())) for k in z.files}
        dp = lambda l, c, o: pt[_wkey(l, c, o)] - pt["base"]  # noqa: E731
        units = sorted({(r["layer"], r["component"]) for r in new}, key=lambda u: (u[1] == "head", u[0], u[1]))
        R = {"checks": s["checks"], "base_ppl": s["base_ppl"]}

        # C1 / C2 per unit and per component (mean over layers)
        for l, comp in units:
            for a, b in PAIRS:
                dd = bp[_wkey(l, comp, a)] - bp[_wkey(l, comp, b)]
                lo, hi = _ci(dd)
                pairs_rows.append({"model": name, "layer": l, "component": comp, "pair": f"{a} - {b}",
                                   "dppl_a": dp(l, comp, a), "dppl_b": dp(l, comp, b),
                                   "diff": pt[_wkey(l, comp, a)] - pt[_wkey(l, comp, b)], "ci_lo": lo, "ci_hi": hi,
                                   "share_above_0": float((dd > 0).mean())})
        for comp in ("attn", "mlp", "head"):
            ls = [l for l, c in units if c == comp]
            for o in ("k16", "w4", "k8", "w3"):
                b_ = np.mean([bp[_wkey(l, comp, o)] - bp["base"] for l in ls], axis=0)
                comp_rows.append({"model": name, "component": comp, "what": o, "n_layers": len(ls),
                                  "mean_dppl": float(np.mean([dp(l, comp, o) for l in ls])), "ci_lo": _ci(b_)[0],
                                  "ci_hi": _ci(b_)[1], "share_above_0": float((b_ > 0).mean())})
            for a, b in PAIRS:
                b_ = np.mean([bp[_wkey(l, comp, a)] - bp[_wkey(l, comp, b)] for l in ls], axis=0)
                r_ = {"model": name, "component": comp, "what": f"{a} - {b}", "n_layers": len(ls),
                      "mean_dppl": float(np.mean([dp(l, comp, a) - dp(l, comp, b) for l in ls])),
                      "ci_lo": _ci(b_)[0], "ci_hi": _ci(b_)[1], "share_above_0": float((b_ > 0).mean())}
                comp_rows.append(r_)
                R[f"{comp}:{a}-{b}"] = r_

        # C3: same sensitive units? rho over all (layer, component) units, and per component over layers
        for a, b in PAIRS:
            xa, xb = [dp(l, c, a) for l, c in units], [dp(l, c, b) for l, c in units]
            top_a, top_b = units[int(np.argmax(xa))], units[int(np.argmax(xb))]
            rho = spearman(xa, xb)
            rank_rows.append({"model": name, "scope": "all units", "pair": f"{a} vs {b}", "n": len(units), "rho": rho,
                              "top_a": f"L{top_a[0]} {top_a[1]}", "top_b": f"L{top_b[0]} {top_b[1]}",
                              "same_top": top_a == top_b})
            R[f"rank:{a}-{b}"] = rho
            for comp in ("attn", "mlp"):
                ls = [l for l, c in units if c == comp]
                ya, yb = [dp(l, comp, a) for l in ls], [dp(l, comp, b) for l in ls]
                rank_rows.append({"model": name, "scope": comp, "pair": f"{a} vs {b}", "n": len(ls),
                                  "rho": spearman(ya, yb), "top_a": f"L{ls[int(np.argmax(ya))]}",
                                  "top_b": f"L{ls[int(np.argmax(yb))]}",
                                  "same_top": int(np.argmax(ya)) == int(np.argmax(yb))})

        # C4-C6: rho of the scores vs dPPL (new rows; all rows = published + new)
        pub = [num(r) for r in csv.DictReader(open(PUBLISHED / name / "sensitivity_table.csv"))]
        pf = _proxies_file(name)
        kl_pub = ({(int(r["layer"]), r["component"], r["option"]): float(r["kl"]) for r in csv.DictReader(open(pf))}
                  if pf.exists() else {})
        for r in pub:
            r["kl"] = kl_pub.get((r["layer"], r["component"], r["option"]), float("nan"))
        both = pub + new
        for metric in (*METRICS, "kl", "hessian_score"):
            for vs in ("dppl", "hessian_score"):
                if metric == vs:
                    continue
                for scope, rows in (("new rows", new), ("all rows", both)):
                    rows = [r for r in rows if np.isfinite(r[metric])]
                    rho = spearman([r[metric] for r in rows], [r[vs] for r in rows])
                    rho_rows.append({"model": name, "metric": metric, "vs": vs, "scope": scope, "n": len(rows),
                                     "rho": rho, "pass": bool(rho > C.RHO_TARGET)})
                    R[f"rho:{metric}:{vs}:{scope}"] = rho
        rng = np.random.default_rng(C.SEED)
        S_, K_, D_ = (np.array([r[k] for r in new]) for k in ("out_err", "kl", "dppl"))
        diffs = []
        for _ in range(B):
            i = rng.integers(0, len(new), len(new))
            if np.ptp(D_[i]) > 0:
                diffs.append(spearmanr(K_[i], D_[i])[0] - spearmanr(S_[i], D_[i])[0])
        R["C5"] = {"diff": R["rho:kl:dppl:new rows"] - R["rho:out_err:dppl:new rows"], "ci": _ci(np.array(diffs))}
        R["most_least"] = {}
        for comp in ("attn", "mlp"):
            ls = [l for l, c in units if c == comp]
            for o in ("k16", "k8"):
                v = [dp(l, comp, o) for l in ls]
                R["most_least"][f"{comp} {o}"] = (ls[int(np.argmax(v))], max(v), ls[int(np.argmin(v))], min(v))
        res[name] = R

        # ---- markdown per model
        ck = s["checks"]
        md += [f"## {name}", "",
               f"- K1 base PPL {s['base_ppl']:.6f} (published {ck['K1_base_ppl']['published']:.6f}, |diff| "
               f"{ck['K1_base_ppl']['abs_diff']:.1e})",
               f"- K2 re-measured w4 / w3 ({ck['K2_ref_rows']['n_rows']} rows) vs published: max |dPPL diff| "
               f"{ck['K2_ref_rows']['max_abs_dppl_diff']:.1e}, max rel. S diff {ck['K2_ref_rows']['max_rel_out_err_diff']:.1e}, "
               f"max rel. Hessian-score diff {ck['K2_ref_rows']['max_rel_hessian_score_diff']:.1e}",
               f"- K3 re-run Hutchinson traces vs published: median rel. diff "
               f"{ck['K3_hessian_traces']['median_rel_diff']:.1e} (median {ck['K3_hessian_traces']['median_diff_in_published_sem']:.2f} SEM)",
               f"- K4 k-means: {ck['K4_kmeans']['matrices']} codebooks, max {ck['K4_kmeans']['max_iters']} iterations, "
               f"{len(ck['K4_kmeans']['not_converged'])} not converged",
               f"- K5 codebooks vs Step 0 k16x / k8x: {ck['K5_codebooks_vs_step0'].get('compared')} compared, max |diff| "
               f"{ck['K5_codebooks_vs_step0'].get('max_abs_diff')}",
               f"- K6 all new rows finite: {ck['K6_all_finite']}", "",
               "Mean dPPL over layers per component (95 % CI):", "",
               "| component | k16 | w4 | k16 - w4 | k8 | w3 | k8 - w3 |", "|---|---|---|---|---|---|---|"]
        cr = {(r["component"], r["what"]): r for r in comp_rows if r["model"] == name}
        for comp in ("attn", "mlp", "head"):
            md.append(f"| {comp} | " + " | ".join(
                f"{cr[comp, w]['mean_dppl']:+.4f} [{cr[comp, w]['ci_lo']:+.4f}, {cr[comp, w]['ci_hi']:+.4f}]"
                for w in ("k16", "w4", "k16 - w4", "k8", "w3", "k8 - w3")) + " |")
        md += ["", "Per (layer, component): dPPL and the paired difference (95 % CI):", "",
               "| unit | k16 | w4 | k16 - w4 [CI] | k8 | w3 | k8 - w3 [CI] |", "|---|---|---|---|---|---|---|"]
        pr = {(r["layer"], r["component"], r["pair"]): r for r in pairs_rows if r["model"] == name}
        for l, comp in units:
            p1, p2 = pr[l, comp, "k16 - w4"], pr[l, comp, "k8 - w3"]
            md.append(f"| L{l} {comp} | {p1['dppl_a']:+.4f} | {p1['dppl_b']:+.4f} | {p1['diff']:+.4f} "
                      f"[{p1['ci_lo']:+.4f}, {p1['ci_hi']:+.4f}] | {p2['dppl_a']:+.4f} | {p2['dppl_b']:+.4f} | "
                      f"{p2['diff']:+.4f} [{p2['ci_lo']:+.4f}, {p2['ci_hi']:+.4f}] |")
        md += ["", "Layer-rank agreement (Spearman rho of dPPL):", "", "| scope | pair | n | rho | most sensitive (a / b) |",
               "|---|---|---|---|---|"]
        md += [f"| {r['scope']} | {r['pair']} | {r['n']} | {_f(r['rho'])} | {r['top_a']} / {r['top_b']} |"
               for r in rank_rows if r["model"] == name]
        md += ["", "Spearman rho vs dPPL (new rows / all rows):", "", "| metric | new rows | all rows |", "|---|---|---|"]
        md += [f"| {m} | {_f(R[f'rho:{m}:dppl:new rows'])} | {_f(R[f'rho:{m}:dppl:all rows'])} |"
               for m in (*METRICS, "kl", "hessian_score")]
        md += [f"", f"S vs Hessian score, new rows: {_f(R['rho:out_err:hessian_score:new rows'])}. "
               f"rho(KL) - rho(S) on new rows: {R['C5']['diff']:+.3f} [{R['C5']['ci'][0]:+.3f}, {R['C5']['ci'][1]:+.3f}].", ""]

    # ---- rule-based verdicts (pass rules of STEP1_CLUSTER_PLAN.md)
    ms = list(res)
    V = {}
    c1 = {}
    for comp in ("attn", "mlp", "head"):
        r_ = [res[m][f"{comp}:k16-w4"] for m in ms]
        c1[comp] = ("supported" if all(x["ci_lo"] > 0 for x in r_) else
                    "rejected" if all(x["ci_hi"] < 0 for x in r_) else "corrected")
    V["C1"] = ("supported" if all(v == "supported" for v in c1.values()) else
               "rejected" if all(v == "rejected" for v in c1.values()) else "corrected", c1)
    c2 = {}
    for comp in ("attn", "mlp", "head"):
        ok = [(res[m][f"{comp}:k8-w3"]["ci_hi"] < 0) if C2_EXPECT[m] == "below" else (res[m][f"{comp}:k8-w3"]["ci_lo"] > 0)
              for m in ms]
        c2[comp] = "supported" if all(ok) else "corrected"
    V["C2"] = ("supported" if all(v == "supported" for v in c2.values()) else "corrected", c2)
    r3 = [res[m][f"rank:{p}"] for m in ms for p in ("k16-w4", "k8-w3")]
    V["C3"] = ("supported" if min(r3) > 0.8 else "rejected" if max(r3) < 0.5 else "corrected", min(r3))
    rn = [res[m]["rho:out_err:dppl:new rows"] for m in ms]
    ra = [res[m]["rho:out_err:dppl:all rows"] for m in ms]
    V["C4"] = ("supported" if min(rn) > 0.8 and min(ra) > 0.8 else
               "rejected" if max(rn) <= 0.8 and max(ra) <= 0.8 else "corrected", (min(rn), min(ra)))
    c5 = [res[m]["C5"] for m in ms]
    V["C5"] = ("rejected" if any(x["ci"][1] < 0 for x in c5) else
               "supported" if all(x["diff"] >= 0 for x in c5) and any(x["ci"][0] > 0 for x in c5) else "corrected",
               [round(x["diff"], 4) for x in c5])
    r6 = [res[m]["rho:out_err:hessian_score:new rows"] for m in ms]
    V["C6"] = ("supported" if min(r6) > 0.8 else "rejected" if max(r6) < 0.5 else "corrected", min(r6))
    md += ["## Rule-based verdicts", "", "| claim | verdict | detail |", "|---|---|---|"]
    md += [f"| {k} | {v[0]} | {v[1]} |" for k, v in V.items()]

    for fn, rows in (("bootstrap_pairs.csv", pairs_rows), ("component_means.csv", comp_rows),
                     ("layer_rank.csv", rank_rows), ("spearman_cluster.csv", rho_rows),
                     ("sensitivity_table_cluster.csv", all_new)):
        with open(out / fn, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    (out / "verdicts.json").write_text(json.dumps({"verdicts": V, "per_model": res}, indent=2, default=str))
    (out / "STEP1_CLUSTER_REPORT.md").write_text("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.MODELS)
    ap.add_argument("--prepare", action="store_true", help="build the held-out dPPL windows")
    ap.add_argument("--report", action="store_true", help="Spearman table + STEP1_REPORT.md")
    ap.add_argument("--scores-only", type=int, nargs="+", metavar="N",
                    help="forward scores only, from the first N calibration stories (one run per N)")
    ap.add_argument("--compare", type=int, nargs="+", metavar="N", help="compare --scores-only runs to the full run")
    ap.add_argument("--only", choices=["cluster"], help="measure only these options -> results/clustering/")
    ap.add_argument("--cluster-report", action="store_true", help="bootstrap CIs, rho, checks for --only cluster")
    a = ap.parse_args()
    C.OUT.mkdir(parents=True, exist_ok=True)
    if a.prepare:
        return prepare_eval()
    if a.report:
        return report()
    if a.compare:
        return compare_cheap(a.compare)
    if a.cluster_report:
        return cluster_report()
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    if a.only:
        for name in a.models:
            Profiler(name, out_dir=C.CLUSTER_OUT, only=a.only).run()
        return
    if a.scores_only:
        for n in a.scores_only:
            for name in a.models:
                Profiler(name, n_profile=n, scores_only=True, out_dir=CHEAP_DIR / f"n{n}").run()
        return
    if not EVAL_FILE.exists():
        prepare_eval()
    for name in a.models:
        Profiler(name).run()


if __name__ == "__main__":
    main()
