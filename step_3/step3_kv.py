"""Step 3 - KV-cache compression (N3).

The K / V cache is quantized and bounded so RAM stays constant during long generation:

  keys     per-channel INT4 with static scales calibrated offline (per-channel MSE clip search); the largest
           |K| channels of every layer (k_out_frac of them) are kept in INT8
  values   per-token INT4 or INT8 (one dynamic scale per token and head, group = head_dim)
  bound    `sinks` first tokens (FP16) + a sliding window of the last `window` tokens. Keys are cached
           before RoPE and rotated with their cache position when read (StreamingLLM position re-indexing),
           so the cache never holds more than sinks + window tokens and no distance exceeds that either
  memory   KV bytes = 2 * L * h_kv * d_h * ctx * b / 8 (+ scales, sinks); that term replaces the Step 2
           placeholder in the RAM constraint and the Step 2 ILP + refinement is re-solved for the ESP32-S3

Experiments per model (TensorFlow simulation, exact for the cache rules above):
  3a  quantization ablation at the full 256-token context (calibration and held-out PPL)
  3b  sinks x cache capacity ablation (FP32 and the INT4 scheme)
  3c  long generation: 2,048-token streams (8x the trained context), PPL per 256-token bucket
  3d  memory model + Step 2 re-allocation for the ESP32-S3 with the KV error inside every PPL evaluation
  ref NumPy decoder with a real packed ring-buffer cache: logits vs the TF simulation, measured bytes vs
      the formula, and a 1,024-token sampled generation with constant RAM

Usage:
    python step3_kv.py --models tinystories-1m tinystories-3m
    python step3_kv.py --report
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

import step3_config as C
from llama_config import rope_tables

C0, KV = C.C0, C.KV
BLOCK = ("attention_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w1", "w2", "w3")
KB = 1024.0


# ============================================================================== memory model
def n_outliers(kv, n):
    return int(round(kv.k_out_frac * n)) if kv.k_bits < 32 and kv.k_mode == "channel" else 0


def kv_layer_bytes(kv, h, hd, T=C.SEQ_LEN):
    """Exact bytes of one layer's K + V cache with h heads kept, generating T tokens (see step3_config 3d)."""
    if h == 0:
        return 0
    n, c = h * hd, kv.capacity(T)
    s = min(kv.sinks, c)
    q = c - s
    if kv.k_bits == 32:
        k = c * n * 4
    else:
        no = n_outliers(kv, n)
        k = q * (no * 8 + (n - no) * kv.k_bits) // 8 + s * n * C.SINK_BYTES
        k += (n * C.SCALE_BYTES + (math.ceil(n / 8) if no else 0)) if kv.k_mode == "channel" else q * h * C.SCALE_BYTES
    if kv.v_bits == 32:
        v = c * n * 4
    else:
        v = q * n * kv.v_bits // 8 + q * h * C.SCALE_BYTES + s * n * C.SINK_BYTES
    return k + v


def kv_model_bytes(cfg, kv, T=C.SEQ_LEN):
    return cfg.n_layers * kv_layer_bytes(kv, cfg.n_heads, cfg.head_dim, T)


def kv_nominal_bytes(cfg, kv, T=C.SEQ_LEN):
    """KV bytes = 2 * L * h_kv * d_h * ctx * b / 8 with b = mean stored bits of K and V."""
    kb = kv.k_bits if kv.k_bits == 32 else kv.k_out_frac * 8 + (1 - kv.k_out_frac) * kv.k_bits
    b = (kb + kv.v_bits) / 2
    return 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * kv.capacity(T) * b / 8


# ============================================================================== data
def load_data(tf):
    B = C.PPL_BATCH
    z = np.load(C.STEP0_RESULTS / "data" / "calibration.npz")
    tok = z["tokens"].astype(np.int32)
    m = (np.arange(tok.shape[1])[None, :] < z["lengths"][:, None]).astype(np.float32)
    calib = [(tf.constant(tok[i:i + B, :-1]), tf.constant(tok[i:i + B, 1:]), tf.constant(m[i:i + B, 1:]))
             for i in range(0, len(tok), B)]
    ev = np.load(C.STEP1_RESULTS / "data" / "eval_windows.npz")
    evb = [(tf.constant(ev["x"][i:i + B]), tf.constant(ev["y"][i:i + B]), tf.ones(ev["y"][i:i + B].shape, tf.float32))
           for i in range(0, len(ev["x"]), B)]
    data = {"calib": calib, "eval": evb}
    ntok = {k: int(sum(float(tf.reduce_sum(b[2])) for b in v)) for k, v in data.items()}
    long_ = None
    val = C.STEP0_RESULTS / "data" / "val.bin"
    if val.exists():
        off = ev["x"].size + 1  # right after the Step 1 held-out windows
        n, T = C.LONG_STREAMS, C.LONG_LEN
        ids = np.fromfile(val, dtype=np.uint16)[off:off + n * (T + 1)].astype(np.int32).reshape(n, T + 1)
        long_ = [(tf.constant(ids[i:i + C.LONG_BATCH, :-1]), tf.constant(ids[i:i + C.LONG_BATCH, 1:]))
                 for i in range(0, n, C.LONG_BATCH)]
        long_ids = ids
    else:
        print(f"!! {val} not found - long-generation test skipped", flush=True)
        long_ids = None
    return data, ntok, long_, long_ids


# ============================================================================== TensorFlow simulation
class KVSim:
    """Llama forward pass (same math as step_0/llama_tf.py) with the KV cache rules of a KV scheme applied.
    Weights live in tf.Variables (shape-compatible with Step 2's Evaluator.apply), so compressed weights can
    be swapped in without retracing."""

    def __init__(self, cfg, w, max_len):
        import tensorflow as tf
        from llama_tf import apply_rope, rms_norm

        assert cfg.n_kv_heads == cfg.n_heads
        self.tf, self.cfg, self.rope, self.rms = tf, cfg, apply_rope, rms_norm
        var = lambda a: tf.Variable(np.asarray(a, np.float32), trainable=False)  # noqa: E731
        self.tok_embeddings, self.norm = var(w["tok_embeddings"]), var(w["norm"])
        self.blocks = [SimpleNamespace(**{k: var(w[k][l]) for k in BLOCK}) for l in range(cfg.n_layers)]
        cos, sin = rope_tables(cfg, max_len)
        self.cos, self.sin = tf.constant(cos), tf.constant(sin)
        L, n = cfg.n_layers, cfg.kv_dim
        self.k_scale, self.k_qmax = var(np.ones((L, n))), var(np.full((L, n), 7.0))
        self.weights_version, self._calib_key, self.k_info = 0, None, None
        self._fns = {}

    # ---------------------------------------------------------------- pieces
    def _fq_group(self, x, bits):
        tf, qmax = self.tf, 2.0 ** (bits - 1) - 1
        s = tf.reduce_max(tf.abs(x), axis=-1, keepdims=True) / qmax
        s = tf.where(s > 0, s, tf.ones_like(s))
        return tf.clip_by_value(tf.round(x / s), -qmax, qmax) * s

    def _keep_sinks(self, x, xq, kv, T):
        if kv.sinks == 0:
            return xq
        tf = self.tf
        keep = (tf.range(T) < kv.sinks)[None, :, None, None]
        return tf.where(keep, tf.cast(tf.cast(x, tf.float16), tf.float32), xq)

    def _quant_k(self, k, l, kv, T):
        if kv.k_bits == 32:
            return k
        tf, c = self.tf, self.cfg
        if kv.k_mode == "token":
            kq = self._fq_group(k, kv.k_bits)
        else:
            s = tf.reshape(self.k_scale[l], (1, 1, c.n_heads, c.head_dim))
            qm = tf.reshape(self.k_qmax[l], (1, 1, c.n_heads, c.head_dim))
            kq = tf.clip_by_value(tf.round(k / s), -qm, qm) * s
        return self._keep_sinks(k, kq, kv, T)

    def _quant_v(self, v, kv, T):
        return v if kv.v_bits == 32 else self._keep_sinks(v, self._fq_group(v, kv.v_bits), kv, T)

    @staticmethod
    def main_mask(T, s, W):
        i, j = np.arange(T)[:, None], np.arange(T)[None, :]
        m = j <= i
        if W is not None:
            m &= (i < s + W) | (j >= i - W + 1)
        return m

    def _attend(self, q, k, v, kv, T):
        """q, k, v: (B, T, H, hd), k / v already through the cache quantizer, k before RoPE."""
        tf, hd = self.tf, self.cfg.head_dim
        s, W = kv.sinks, kv.window
        cos, sin = self.cos[:T], self.sin[:T]
        kr = self.rope(k, cos, sin)
        sc = tf.einsum("bqhd,bkhd->bhqk", self.rope(q, cos, sin), kr) / math.sqrt(hd)
        sc = tf.where(tf.constant(self.main_mask(T, s, W))[None, None], sc, -1e9)
        if W is None or s == 0 or T <= s + W:
            return tf.einsum("bhqk,bkhd->bqhd", tf.nn.softmax(sc, axis=-1), v)
        # cache full (t >= s + W): the query sits at cache position s + W - 1, sink i at position i;
        # window keys keep their true distance t - j, which the main scores already have.
        p = s + W - 1
        qa = self.rope(q, tf.tile(self.cos[p:p + 1], [T, 1]), tf.tile(self.sin[p:p + 1], [T, 1]))
        ss = tf.einsum("bqhd,bkhd->bhqk", qa, kr[:, :s]) / math.sqrt(hd)
        ss = tf.where(tf.constant(np.arange(T)[:, None] >= s + W)[None, None], ss, -1e9)
        att = tf.nn.softmax(tf.concat([sc, ss], axis=-1), axis=-1)
        return tf.einsum("bhqk,bkhd->bqhd", att[..., :T], v) + tf.einsum("bhqk,bkhd->bqhd", att[..., T:], v[:, :s])

    def forward(self, tokens, kv, collect=False):
        tf, c = self.tf, self.cfg
        T, B = tokens.shape[1], tf.shape(tokens)[0]
        H, hd = c.n_heads, c.head_dim
        lin = lambda x, w: tf.matmul(x, w, transpose_b=True)  # noqa: E731
        x = tf.gather(self.tok_embeddings, tokens)
        ks, vs = [], []
        for l, b in enumerate(self.blocks):
            hn = self.rms(x, b.attention_norm, c.norm_eps)
            q = tf.reshape(lin(hn, b.wq), (B, T, H, hd))
            k = tf.reshape(lin(hn, b.wk), (B, T, H, hd))
            v = tf.reshape(lin(hn, b.wv), (B, T, H, hd))
            if collect:
                ks.append(k)
                vs.append(v)
            o = self._attend(q, self._quant_k(k, l, kv, T), self._quant_v(v, kv, T), kv, T)
            x = x + lin(tf.reshape(o, (B, T, c.dim)), b.wo)
            hn = self.rms(x, b.ffn_norm, c.norm_eps)
            x = x + lin(tf.nn.silu(lin(hn, b.w1)) * lin(hn, b.w3), b.w2)
        if collect:
            return ks, vs
        x = self.rms(x, self.norm, c.norm_eps)
        return tf.matmul(x, self.tok_embeddings, transpose_b=True)

    def __call__(self, tokens):  # for code that expects a Keras model
        return self.forward(tokens, KV("fp32"))

    # ---------------------------------------------------------------- compiled functions (one per KV scheme)
    def _fn(self, key, make):
        if key not in self._fns:
            self._fns[key] = self.tf.function(make())
        return self._fns[key]

    def nll_fn(self, kv):
        tf = self.tf

        def make():
            return lambda x, y, m: tf.reduce_sum(
                tf.nn.sparse_softmax_cross_entropy_with_logits(y, self.forward(x, kv)) * m)
        return self._fn(("nll", kv), make)

    def nll_win_fn(self, kv):
        """Per-sequence NLL sums (opt-in, for per-window paired bootstrap; nll_fn is the published scalar)."""
        tf = self.tf

        def make():
            return lambda x, y, m: tf.reduce_sum(
                tf.nn.sparse_softmax_cross_entropy_with_logits(y, self.forward(x, kv)) * m, axis=1)
        return self._fn(("nllwin", kv), make)

    def nll_pos_fn(self, kv):
        tf = self.tf

        def make():
            return lambda x, y: tf.reduce_sum(tf.nn.sparse_softmax_cross_entropy_with_logits(y, self.forward(x, kv)), 0)
        return self._fn(("nllpos", kv), make)

    def logits_fn(self, kv):
        return self._fn(("logits", kv), lambda: (lambda x: self.forward(x, kv)))

    def _valid(self, m, skip):
        T = m.shape[1]
        return m * self.tf.cast(self.tf.range(T) >= skip, self.tf.float32)[None]

    def absmax_fn(self, skip):
        tf, c = self.tf, self.cfg

        def make():
            def f(x, m):
                ks, vs = self.forward(x, KV("fp32"), collect=True)
                val = self._valid(m, skip)[:, :, None, None]
                am = lambda t: tf.reshape(tf.reduce_max(tf.abs(t) * val, axis=(0, 1)), (-1,))  # noqa: E731
                return tf.stack([am(k) for k in ks]), tf.stack([am(v) for v in vs])
            return f
        return self._fn(("absmax", skip), make)

    def sse_fn(self, skip):
        tf, c = self.tf, self.cfg
        ratios = tf.constant(C.CLIP_RATIOS, tf.float32)
        qm = tf.constant([7.0, 127.0])

        def make():
            def f(x, m, absmax):
                ks, _ = self.forward(x, KV("fp32"), collect=True)
                val = self._valid(m, skip)[None, None, :, :, None]
                out = []
                for l, k in enumerate(ks):
                    kf = tf.reshape(k, (tf.shape(k)[0], k.shape[1], c.kv_dim))[None, None]
                    s = ratios[None, :, None] * absmax[l][None, None, :] / qm[:, None, None]
                    s = tf.where(s > 0, s, tf.ones_like(s))[:, :, None, None, :]
                    q5 = qm[:, None, None, None, None]
                    err = tf.square(tf.clip_by_value(tf.round(kf / s), -q5, q5) * s - kf) * val
                    out.append(tf.reduce_sum(err, axis=(2, 3)))
                return tf.stack(out)  # (L, 2, R, n)
            return f
        return self._fn(("sse", skip), make)

    # ---------------------------------------------------------------- static key scales
    def calibrate(self, kv, batches):
        """Per-channel key scales: absmax over the calibration stories (sink positions excluded when the scheme
        keeps sinks in FP16), the n_out largest channels in INT8, the clip ratio of each channel by MSE."""
        if kv.k_bits == 32 or kv.k_mode != "channel":
            return
        assert kv.k_bits in (4, 8)
        skip = C.CALIB_SKIP if kv.sinks else 0
        key = (kv.k_bits, kv.k_out_frac, skip, self.weights_version)
        if key == self._calib_key:
            return
        c = self.cfg
        am = np.zeros((c.n_layers, c.kv_dim), np.float32)
        for x, _, m in batches:
            am = np.maximum(am, self.absmax_fn(skip)(x, m)[0].numpy())
        sse = sum(self.sse_fn(skip)(x, m, self.tf.constant(am)).numpy() for x, _, m in batches)
        bidx = 0 if kv.k_bits == 4 else 1
        qmax = np.array([7.0, 127.0])
        scale, qm = np.ones_like(am), np.full_like(am, qmax[bidx])
        info = []
        for l in range(c.n_layers):
            a = am[l]
            active = np.flatnonzero(a > 0)
            no = int(round(kv.k_out_frac * len(active)))
            out = active[np.argsort(-a[active])[:no]]
            qm[l, out] = 127.0
            b = np.where(qm[l] == 127.0, 1, bidx)
            r = np.argmin(sse[l][b, :, np.arange(c.kv_dim)], axis=1)  # (n,) best ratio per channel
            ratio = np.asarray(C.CLIP_RATIOS)[r]
            scale[l] = np.where(a > 0, ratio * a / qm[l], 1.0)
            info.append(dict(layer=l, outlier_channels=sorted(int(i) for i in out), mean_clip_ratio=float(ratio[active].mean())
                             if len(active) else 1.0))
        self.k_scale.assign(scale)
        self.k_qmax.assign(qm)
        self.k_info, self._calib_key = info, key

    def ppl(self, kv, batches, ntok):
        f = self.nll_fn(kv)
        return math.exp(sum(float(f(x, y, m)) for x, y, m in batches) / ntok)


# ============================================================================== NumPy reference decoder
class RefDecoder:
    """Token-by-token decoder with a real KV cache: FP16 sinks, a ring buffer of W slots holding packed INT4
    key channels + INT8 outlier channels (static scales) and packed INT4 / INT8 values with per-(token, head)
    scales. Allocated once; its size never changes however many tokens are generated."""

    def __init__(self, cfg, w, kv, k_scale, k_qmax):
        assert kv.window and kv.sinks and kv.k_mode == "channel" and kv.k_bits == 4 and kv.v_bits in (4, 8)
        self.c, self.w, self.kv = cfg, w, kv
        L, H, hd, n = cfg.n_layers, cfg.n_heads, cfg.head_dim, cfg.kv_dim
        s, W = kv.sinks, kv.window
        self.cos, self.sin = rope_tables(cfg, s + W)
        self.layers = []
        for l in range(L):
            o = np.flatnonzero(k_qmax[l] > 7)
            i4 = np.flatnonzero(k_qmax[l] <= 7)
            assert len(i4) % 2 == 0
            self.layers.append(dict(
                o=o, i4=i4, scale=k_scale[l].astype(np.float32),                 # static per-channel scales
                mask=np.packbits(k_qmax[l] > 7),                                  # outlier channel bitmask
                sk=np.zeros((s, n), np.float16), sv=np.zeros((s, n), np.float16),  # FP16 sinks
                k4=np.zeros((W, len(i4) // 2), np.uint8), k8=np.zeros((W, len(o)), np.int8),
                v=np.zeros((W, n // 2), np.uint8) if kv.v_bits == 4 else np.zeros((W, n), np.int8),
                vs=np.zeros((W, H), np.float32)))
        self.store_keys = ("scale", "mask", "sk", "sv", "k4", "k8", "v", "vs")

    def nbytes(self):
        return sum(int(d[k].nbytes) for d in self.layers for k in self.store_keys)

    @staticmethod
    def _pack(q):  # int values in [-7, 7] -> two per byte
        u = (q + 8).astype(np.uint8)
        return u[..., 0::2] | (u[..., 1::2] << 4)

    @staticmethod
    def _unpack(b):
        out = np.empty(b.shape[:-1] + (b.shape[-1] * 2,), np.float32)
        out[..., 0::2], out[..., 1::2] = (b & 15).astype(np.float32) - 8, (b >> 4).astype(np.float32) - 8
        return out

    def _rope(self, x, pos):  # x (m, H, hd), pos (m,)
        cos, sin = self.cos[pos][:, None, :], self.sin[pos][:, None, :]
        x0, x1 = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2], out[..., 1::2] = x0 * cos - x1 * sin, x0 * sin + x1 * cos
        return out

    def _rms(self, x, g):
        return (x / np.sqrt(np.mean(x * x) + self.c.norm_eps) * g).astype(np.float32)

    def _store(self, d, t, k, v):
        s, W, H, hd = self.kv.sinks, self.kv.window, self.c.n_heads, self.c.head_dim
        if t < s:
            d["sk"][t], d["sv"][t] = k, v
            return
        j = (t - s) % W
        q = np.clip(np.round(k / d["scale"]), -127, 127)
        d["k4"][j] = self._pack(np.clip(q[d["i4"]], -7, 7))
        d["k8"][j] = q[d["o"]].astype(np.int8)
        qmax = 2.0 ** (self.kv.v_bits - 1) - 1
        vh = v.reshape(H, hd)
        sc = np.abs(vh).max(-1) / np.float32(qmax)
        sc = np.where(sc > 0, sc, 1).astype(np.float32)
        qv = np.clip(np.round(vh / sc[:, None]), -qmax, qmax).reshape(-1)
        d["v"][j] = self._pack(qv) if self.kv.v_bits == 4 else qv.astype(np.int8)
        d["vs"][j] = sc

    def _load(self, d, t):
        s, W, H, hd, n = self.kv.sinks, self.kv.window, self.c.n_heads, self.c.head_dim, self.c.kv_dim
        ns = min(t + 1, s)
        K, V, pos = [d["sk"][:ns].astype(np.float32)], [d["sv"][:ns].astype(np.float32)], [np.arange(ns)]
        if t >= s:
            js = np.arange(max(s, t - W + 1), t + 1)
            sl = (js - s) % W
            kq = np.empty((len(sl), n), np.float32)
            kq[:, d["i4"]] = self._unpack(d["k4"][sl])
            kq[:, d["o"]] = d["k8"][sl].astype(np.float32)
            K.append(kq * d["scale"])
            vq = self._unpack(d["v"][sl]) if self.kv.v_bits == 4 else d["v"][sl].astype(np.float32)
            V.append((vq.reshape(-1, H, hd) * d["vs"][sl][:, :, None]).reshape(-1, n))
            pos.append(js if t < s + W else s + W - 1 - (t - js))
        return np.concatenate(K), np.concatenate(V), np.concatenate(pos)

    def step(self, token, t):
        c, w = self.c, self.w
        H, hd, s, W = c.n_heads, c.head_dim, self.kv.sinks, self.kv.window
        x = w["tok_embeddings"][token].astype(np.float32)
        for l, d in enumerate(self.layers):
            hn = self._rms(x, w["attention_norm"][l])
            q, k, v = w["wq"][l] @ hn, w["wk"][l] @ hn, w["wv"][l] @ hn
            self._store(d, t, k, v)
            K, V, pos = self._load(d, t)
            qr = self._rope(q.reshape(1, H, hd), np.array([min(t, s + W - 1)]))[0]
            kr = self._rope(K.reshape(-1, H, hd), pos)
            sc = np.einsum("hd,mhd->hm", qr, kr) / math.sqrt(hd)
            p = np.exp(sc - sc.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            o = np.einsum("hm,mhd->hd", p, V.reshape(-1, H, hd)).reshape(-1)
            x = x + w["wo"][l] @ o
            hn = self._rms(x, w["ffn_norm"][l])
            a = w["w1"][l] @ hn
            x = x + w["w2"][l] @ ((a / (1 + np.exp(-a))) * (w["w3"][l] @ hn))
        return w["tok_embeddings"] @ self._rms(x, w["norm"])


def reference_check(name, cfg, w, sim, data, long_ids):
    kv = C.REF_SCHEME
    sim.calibrate(kv, data["calib"])
    ks, kq = sim.k_scale.numpy(), sim.k_qmax.numpy()
    ids = (long_ids[0, :C.REF_LEN + 1] if long_ids is not None
           else np.concatenate([b[0].numpy()[0] for b in data["eval"]])[:C.REF_LEN + 1])
    ref = RefDecoder(cfg, w, kv, ks, kq)
    t0 = time.time()
    lr = np.stack([ref.step(int(ids[t]), t) for t in range(C.REF_LEN)])
    ref_s = time.time() - t0
    ls = sim.logits_fn(kv)(sim.tf.constant(ids[None, :C.REF_LEN]))[0].numpy()
    y = ids[1:C.REF_LEN + 1]

    def nll(lg):
        lg = lg - lg.max(-1, keepdims=True)
        return float(np.mean(np.log(np.exp(lg).sum(-1)) - lg[np.arange(len(y)), y]))
    d = np.abs(lr - ls)
    res = dict(scheme=kv.name, tokens=C.REF_LEN, max_abs_logit_diff=float(d.max()), mean_abs_logit_diff=float(d.mean()),
               argmax_agreement=float(np.mean(lr.argmax(-1) == ls.argmax(-1))),
               ppl_reference=math.exp(nll(lr)), ppl_simulation=math.exp(nll(ls)),
               measured_cache_bytes=ref.nbytes(), formula_cache_bytes=kv_model_bytes(cfg, kv, C.REF_LEN),
               dense_fp32_bytes_at_ref_len=kv_model_bytes(cfg, KV("fp32"), C.REF_LEN),
               ref_ms_per_token=1000 * ref_s / C.REF_LEN)
    print(f"    reference decoder: max|dlogit| {res['max_abs_logit_diff']:.2e}, argmax agree "
          f"{res['argmax_agreement']:.4f}, PPL ref {res['ppl_reference']:.4f} / sim {res['ppl_simulation']:.4f}, "
          f"cache {res['measured_cache_bytes']} B measured vs {res['formula_cache_bytes']} B formula", flush=True)

    # constant-RAM sampled generation, far beyond the trained context
    rng = np.random.default_rng(C.SEED)
    gen = RefDecoder(cfg, w, kv, ks, kq)
    tok, out, sizes = 1, [1], []
    for t in range(C.GEN_TOKENS):
        lg = gen.step(tok, t).astype(np.float64) / C.GEN_TEMPERATURE
        p = np.exp(lg - lg.max())
        tok = int(rng.choice(len(p), p=p / p.sum()))
        out.append(tok)
        if (t + 1) % 128 == 0:
            sizes.append(dict(tokens=t + 1, cache_bytes=gen.nbytes(), dense_fp32_bytes=kv_model_bytes(cfg, KV("fp32"), t + 1)))
    res["generation"] = dict(tokens=C.GEN_TOKENS, temperature=C.GEN_TEMPERATURE, cache_bytes_over_time=sizes)
    try:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(C.STEP0_RESULTS / "data" / "tok2048.model"))
        stories, cur = [], []
        for t in out[1:]:
            if t == 1:
                stories.append(cur)
                cur = []
            else:
                cur.append(t)
        stories.append(cur)
        text = "\n\n<BOS>\n".join(sp.decode(s) for s in stories)
        (C.OUT / name / "generation_sample.txt").write_text(text, encoding="utf-8")
        res["generation"]["n_stories"] = len(stories)
    except Exception as e:  # noqa: BLE001
        print(f"    (sample not decoded: {e})", flush=True)
    return res


# ============================================================================== Step 2 re-allocation with the Step 3 KV term
def step2_rerun(name, data, cluster=None, per_window=False):
    """Step 2 ILP + refinement at the device budget with the Step 3 KV term (published: default arguments).
    cluster=True / False: k-means clustering options on / off in the Step 2 option space (clustering validation,
    claim V4); per_window=True keeps the per-window held-out NLL of every KV-simulated evaluation (paired CIs)."""
    sys.path.insert(0, str(C.STEP2_CODE))
    import step2_allocate as S2

    C2 = S2.C
    cfg = C0.MODELS[name]
    S, order = S2.load_scores(name) if cluster is None else S2.load_scores(name, cluster=cluster)
    wins = {}
    problem = (lambda *a: S2.Problem(*a)) if cluster is None else (lambda *a: S2.Problem(*a, cluster=cluster))  # noqa: E731

    class KVEvaluator(S2.Evaluator):
        """Step 2's evaluator with the model replaced by the KV simulation: every PPL in the ILP refinement
        includes the KV cache error, with the key scales re-calibrated whenever the weights change."""

        def __init__(self):
            super().__init__(name, order)
            self.sim = KVSim(self.cfg, self.w, C.SEQ_LEN)
            self.model, self.kv = self.sim, KV("fp32")
            if per_window:
                self._nll = lambda x, y, m: self.sim.nll_win_fn(self.kv)(x, y, m)
            else:
                self._nll = lambda x, y, m: self.sim.nll_fn(self.kv)(x, y, m)

        def apply(self, opts):
            before = dict(self.current)
            super().apply(opts)
            if self.current != before:
                self.sim.weights_version += 1

        def ppl(self, opts, which="calib"):
            self.apply(opts)
            self.sim.calibrate(self.kv, self.data["calib"])
            return super().ppl(opts, which)

        def measure(self, opts, kv, key=None):
            old, self.kv = self.kv, kv
            r = {w: self.ppl(opts, w) for w in ("calib", "eval")}
            self.kv = old
            if key and per_window:
                wins[key] = self.last_win
            return r

    E = KVEvaluator()
    budgets = json.loads(C2.BUDGETS_FILE.read_text())["devices"]
    orig_kv_bytes, out = S2.kv_bytes, []
    base = {w: E.ppl([], w) for w in ("calib", "eval")}  # nothing applied yet = FP32 model
    if per_window:
        wins["base"] = E.last_win
    for dev in C.STEP2_DEVICES:
        b = budgets[dev]
        lut_dev = S2.lut_device_for(b["lut_device"])
        lut = S2.load_lut(lut_dev, name)
        budget = dict(F=b["storage_F_bytes"], ram=b["ram_S_bytes"], T=b["latency_T_ms_per_token"], wram=b["weights_in_ram"])

        # (1) the Step 2 allocations, re-measured with the cache they assumed actually simulated
        for kvname, kvs in C.STEP2_ASSUMED.items():
            f = C.STEP2_RESULTS / name / f"{dev}_{kvname}.json"
            if not f.exists():
                continue
            rec = json.loads(f.read_text())
            m = rec["methods"].get("ilp_refined")
            if not m:
                continue
            S2.kv_bytes = orig_kv_bytes
            P = problem(cfg, S, lut, kvname, budget["F"], budget["ram"], budget["T"], budget["wram"])
            opts = [next(o for o in P.full[g] if o["name"] == x["name"]) for g, x in enumerate(m["layers"])]
            wo = E.measure(opts, KV("fp32"), f"step2_{kvname}/weights_only")
            kvp = E.measure(opts, kvs, f"step2_{kvname}/with_kv")
            out.append(dict(model=name, device=dev, source="step2", scheme=kvname, kv_sim=kvs.name,
                            storage_bytes=m["storage_bytes"], ram_bytes=m["ram_bytes"], latency_ms=m["latency_ms"],
                            kv_bytes=sum(o["kv"] for o in opts), weights_only=wo, with_kv=kvp,
                            allocation=[o["name"] for o in opts]))
            print(f"    step2 {dev}_{kvname}: weights-only val PPL {wo['eval']:.4f} -> with {kvs.name} simulated "
                  f"{kvp['eval']:.4f}", flush=True)

        # (2) re-solve with the Step 3 KV schemes; the refinement sees the KV error
        for kv in C.STEP2_KV_SCHEMES:
            t0 = time.time()
            C2.KV_SCHEMES[kv.name] = (kv.lut_kv_bits(), kv.capacity())
            S2.kv_bytes = lambda h, hd, bits, ctx, kv=kv: kv_layer_bytes(kv, h, hd)  # noqa: E731
            P = problem(cfg, S, lut, kv.name, budget["F"], budget["ram"], budget["T"], budget["wram"])
            E.kv = kv
            sol = S2.solve_ilp(P, [[o["S"] for o in g] for g in P.groups])[0]
            rec = dict(model=name, device=dev, source="step3", scheme=kv.name, kv_sim=kv.name, act_bytes=P.act,
                       ilp_status=sol["status"])
            if sol["alloc"] is None:
                print(f"    {dev} {kv.name}: ILP {sol['status']}", flush=True)
                out.append(rec)
                continue
            a_ilp = sol["alloc"]
            a, _, log, seen = S2.refine(P, E, a_ilp)
            for tag, alloc in (("ilp", a_ilp), ("ilp_refined", a)):
                opts = P.opts(alloc)
                t = P.totals(opts)
                rec[tag] = dict(storage_bytes=t["storage"], ram_bytes=t["ram"], latency_ms=t["lat"], S_pred=t["S"],
                                kv_bytes=sum(o["kv"] for o in opts), feasible=P.feasible(t),
                                weights_only=E.measure(opts, KV("fp32"), f"{kv.name}/{tag}/weights_only"),
                                with_kv=E.measure(opts, kv, f"{kv.name}/{tag}/with_kv"),
                                allocation=[o["name"] for o in opts],
                                layers=S2.describe(P, opts, order, cfg))
            # the last measure() calibrated the key scales of the refined allocation
            rec["k_scales"] = dict(scale=E.sim.k_scale.numpy().tolist(), qmax=E.sim.k_qmax.numpy().tolist())
            rec["refine_log"], rec["seconds"] = log, time.time() - t0
            r = rec["ilp_refined"]
            print(f"    {dev} {kv.name}: KV {r['kv_bytes'] / KB:.1f} KB, RAM {r['ram_bytes'] / KB:.1f} KB, storage "
                  f"{r['storage_bytes'] / 2**20:.3f} MB; val PPL weights-only {r['weights_only']['eval']:.4f}, with KV "
                  f"{r['with_kv']['eval']:.4f}  [{' '.join(r['allocation'])}]", flush=True)
            out.append(rec)
    S2.kv_bytes = orig_kv_bytes
    res = dict(base=base, records=out)
    if cluster is not None or per_window:
        res.update(cluster=cluster, per_window=per_window, lut_device=lut_dev, lut_file=str(S2._lut_path(lut_dev)),
                   windows=wins)
    return res


def step2_only(name, cluster=None, per_window=False):
    """--step2-only: just the Step 2 re-solve at the device budget (no 3a-3c / reference decoder).
    Writes OUT/<model>/step2_rerun.json (+ window_nll.npz with per_window)."""
    import tensorflow as tf

    out_dir = C.OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = load_data(tf)[0]
    R = step2_rerun(name, data, cluster=cluster, per_window=per_window)
    wins = R.pop("windows", {})
    R.update(model=name, seconds=time.time() - t0)
    (out_dir / "step2_rerun.json").write_text(json.dumps(R, indent=1, default=float))
    if wins:
        np.savez_compressed(out_dir / "window_nll.npz", **{k: v for k, v in wins.items() if v is not None})
    print(f"=== {name} step2-only (cluster={cluster}, per_window={per_window}) done in {R['seconds'] / 60:.1f} min",
          flush=True)


# ============================================================================== one model
def run_model(name, skip_step2=False):
    import tensorflow as tf
    from llama2c_format import read_model_bin

    cfg, w = read_model_bin(C.STEP0_RESULTS / "models" / f"{name}.bin", name)
    out_dir = C.OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    data, ntok, long_, long_ids = load_data(tf)
    sim = KVSim(cfg, w, max(C.LONG_LEN, C.REF_LEN, C.SEQ_LEN))
    R = dict(model=name, config=cfg.to_dict(), tokens=ntok)
    save = lambda: (out_dir / "step3.json").write_text(json.dumps(R, indent=1, default=float))  # noqa: E731

    def row(kv):
        sim.calibrate(kv, data["calib"])
        r = dict(scheme=kv.name, k_bits=kv.k_bits, k_mode=kv.k_mode, k_out_frac=kv.k_out_frac, v_bits=kv.v_bits,
                 sinks=kv.sinks, window=kv.window, capacity=kv.capacity(),
                 kv_bytes=kv_model_bytes(cfg, kv), kv_nominal_bytes=kv_nominal_bytes(cfg, kv),
                 calib_ppl=sim.ppl(kv, data["calib"], ntok["calib"]), val_ppl=sim.ppl(kv, data["eval"], ntok["eval"]))
        if kv.k_bits < 32 and kv.k_mode == "channel":
            r["k_calibration"] = sim.k_info
        return r

    t0 = time.time()
    # ---- key / value channel statistics (why keys are quantized per channel and values per token)
    am = [sim.absmax_fn(0)(x, m) for x, _, m in data["calib"]]
    ka = np.max([a[0].numpy() for a in am], 0)
    va = np.max([a[1].numpy() for a in am], 0)
    R["channel_stats"] = [dict(layer=l, k_max_over_median=float(ka[l].max() / np.median(ka[l])),
                               v_max_over_median=float(va[l].max() / np.median(va[l])))
                          for l in range(cfg.n_layers)]

    # ---- 3a quantization, 3b sinks + window
    for part, schemes in (("quant", C.QUANT_SCHEMES), ("window", C.window_schemes())):
        R[part] = []
        for kv in schemes:
            r = row(kv)
            R[part].append(r)
            print(f"--- {name} {part:6s} {kv.name:22s} cache {r['capacity']:3d} tok  KV {r['kv_bytes'] / KB:8.1f} KB  "
                  f"calib PPL {r['calib_ppl']:.4f}  val PPL {r['val_ppl']:.4f}", flush=True)
        save()

    # ---- 3c long generation
    if long_ is not None:
        R["long"] = []
        for kv in C.LONG_SCHEMES:
            sim.calibrate(kv, data["calib"])
            f = sim.nll_pos_fn(kv)
            nll = sum(f(x, y).numpy().astype(np.float64) for x, y in long_) / C.LONG_STREAMS
            nb = C.LONG_LEN // C.LONG_BUCKET
            buckets = [math.exp(nll[i * C.LONG_BUCKET:(i + 1) * C.LONG_BUCKET].mean()) for i in range(nb)]
            r = dict(scheme=kv.name, capacity=kv.capacity(C.LONG_LEN), kv_bytes_at_end=kv_model_bytes(cfg, kv, C.LONG_LEN),
                     ppl=math.exp(nll.mean()), ppl_buckets=buckets)
            R["long"].append(r)
            print(f"--- {name} long   {kv.name:26s} KV at {C.LONG_LEN} tok {r['kv_bytes_at_end'] / KB:8.1f} KB  PPL "
                  f"{r['ppl']:.4f}  buckets " + " ".join(f"{b:.2f}" for b in buckets), flush=True)
        R["long_setup"] = dict(streams=C.LONG_STREAMS, length=C.LONG_LEN, bucket=C.LONG_BUCKET)
        save()

    # ---- reference decoder + constant-RAM generation
    R["reference"] = reference_check(name, cfg, w, sim, data, long_ids)
    save()

    # ---- 3d memory model and Step 2 re-allocation
    R["memory"] = [dict(scheme=kv.name, capacity=kv.capacity(), kv_bytes=kv_model_bytes(cfg, kv),
                        kv_nominal_bytes=kv_nominal_bytes(cfg, kv))
                   for kv in [KV("fp32"), *C.STEP2_ASSUMED.values(), *C.STEP2_KV_SCHEMES]]
    if not skip_step2:
        R["step2"] = step2_rerun(name, data)
    R["seconds"] = time.time() - t0
    save()
    print(f"=== {name} done in {R['seconds'] / 60:.1f} min", flush=True)


# ============================================================================== report
def report():
    md = ["# Step 3 - KV-cache compression (N3): results", ""]
    rows = []
    res = {n: json.loads((C.OUT / n / "step3.json").read_text()) for n in C.MODELS if (C.OUT / n / "step3.json").exists()}
    if not res:
        print("no results")
        return
    names = list(res)
    short = lambda n: n.replace("tinystories-", "").upper()  # noqa: E731

    md += ["## Key / value channel statistics (pre-RoPE, calibration stories)", "",
           "max channel |x| / median channel |x|, mean over layers (max over layers):", "",
           "| model | keys | values |", "|---|---|---|"]
    for n in names:
        cs = res[n]["channel_stats"]
        k, v = [c["k_max_over_median"] for c in cs], [c["v_max_over_median"] for c in cs]
        md.append(f"| {short(n)} | {np.mean(k):.2f} ({max(k):.2f}) | {np.mean(v):.2f} ({max(v):.2f}) |")

    def table(part, title):
        nonlocal md
        md += ["", f"## {title}", "", "| scheme | cache tok | " + " | ".join(
            f"{short(n)} KV KB | {short(n)} calib PPL | {short(n)} val PPL (dPPL)" for n in names) + " |",
            "|---|---|" + "---|---|---|" * len(names)]
        for i, r0 in enumerate(res[names[0]][part]):
            cells = []
            for n in names:
                r, fp = res[n][part][i], res[n]["quant"][0]
                cells.append(f"{r['kv_bytes'] / KB:.1f} | {r['calib_ppl']:.3f} | {r['val_ppl']:.3f} ({r['val_ppl'] - fp['val_ppl']:+.3f})")
                rows.append(dict(model=n, part=part, **{k: r[k] for k in ("scheme", "capacity", "kv_bytes", "kv_nominal_bytes",
                                                                          "calib_ppl", "val_ppl")},
                                 dppl=r["val_ppl"] - fp["val_ppl"]))
            md.append(f"| {r0['scheme']} | {r0['capacity']} | " + " | ".join(cells) + " |")

    table("quant", "3a. Quantization at the full 256-token context")
    table("window", "3b. Attention sinks + sliding window (cache = sinks + window tokens)")

    if all("long" in res[n] for n in names):
        st = res[names[0]]["long_setup"]
        md += ["", f"## 3c. Long generation: {st['streams']} streams x {st['length']} tokens "
                   f"({st['length'] // C.SEQ_LEN}x the trained context)", "",
               f"PPL per {st['bucket']}-token bucket of the stream; KV KB = cache size at the last token.", ""]
        for n in names:
            nb = len(res[n]["long"][0]["ppl_buckets"])
            md += [f"**{short(n)}**", "", "| scheme | KV KB | PPL | " + " | ".join(
                f"{i * st['bucket']}-{(i + 1) * st['bucket']}" for i in range(nb)) + " |", "|---|---|---|" + "---|" * nb]
            for r in res[n]["long"]:
                md.append(f"| {r['scheme']} | {r['kv_bytes_at_end'] / KB:.1f} | {r['ppl']:.3f} | "
                          + " | ".join(f"{b:.2f}" for b in r["ppl_buckets"]) + " |")
                rows.append(dict(model=n, part="long", scheme=r["scheme"], capacity=r["capacity"],
                                 kv_bytes=r["kv_bytes_at_end"], val_ppl=r["ppl"]))
            md.append("")

    md += ["## Reference decoder (NumPy, real packed ring-buffer cache) vs TF simulation", "",
           "| model | scheme | tokens | max abs dlogit | argmax agree | PPL ref / sim | cache bytes measured / formula | "
           "dense FP32 bytes at same length | gen. cache bytes @128 / @1024 tok | dense FP32 @1024 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = res[n]["reference"]
        g = r["generation"]["cache_bytes_over_time"]
        md.append(f"| {short(n)} | {r['scheme']} | {r['tokens']} | {r['max_abs_logit_diff']:.2e} | {r['argmax_agreement']:.4f} | "
                  f"{r['ppl_reference']:.3f} / {r['ppl_simulation']:.3f} | {r['measured_cache_bytes']} / {r['formula_cache_bytes']} | "
                  f"{r['dense_fp32_bytes_at_ref_len']} | {g[0]['cache_bytes']} / {g[-1]['cache_bytes']} | {g[-1]['dense_fp32_bytes']} |")

    md += ["", "## 3d. Memory model (KV bytes at a 256-token generation, all heads)", "",
           "nominal = 2 * L * h_kv * d_h * ctx * b / 8; exact adds scales, FP16 sinks and the outlier mask.", "",
           "| scheme | ctx | " + " | ".join(f"{short(n)} nominal KB | {short(n)} exact KB" for n in names) + " |",
           "|---|---|" + "---|---|" * len(names)]
    for i, r0 in enumerate(res[names[0]]["memory"]):
        md.append(f"| {r0['scheme']} | {r0['capacity']} | " + " | ".join(
            f"{res[n]['memory'][i]['kv_nominal_bytes'] / KB:.1f} | {res[n]['memory'][i]['kv_bytes'] / KB:.1f}" for n in names) + " |")

    s2 = [n for n in names if "step2" in res[n]]
    if s2:
        md += ["", "## Step 2 re-allocation for the ESP32-S3 with the Step 3 KV term", "",
               "Step 2 rows: its own allocation, re-measured with the cache it assumed (full 256 context, per-token "
               "quantization) actually simulated. Step 3 rows: ILP + refinement re-solved with the Step 3 KV bytes in "
               "the RAM constraint and the KV cache simulated in every PPL evaluation. PPL = held-out.", "",
               "| model | source | KV scheme | KV KB | RAM KB | storage MB | val PPL weights only | val PPL with KV | "
               "dPPL vs FP32 | calib PPL with KV | allocation |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in s2:
            fp = res[n]["step2"]["base"]["eval"]
            best = None
            for r in res[n]["step2"]["records"]:
                v = r if r["source"] == "step2" else r.get("ilp_refined")
                if v is None:
                    md.append(f"| {short(n)} | {r['source']} | {r['scheme']} | - | - | - | - | - | - | - | {r.get('ilp_status')} |")
                    continue
                if r["source"] == "step3" and (best is None or v["with_kv"]["calib"] < best[1]["with_kv"]["calib"]):
                    best = (r, v)
                md.append(f"| {short(n)} | {r['source']} | {r['scheme']} | {v['kv_bytes'] / KB:.1f} | {v['ram_bytes'] / KB:.1f} | "
                          f"{v['storage_bytes'] / 2**20:.3f} | {v['weights_only']['eval']:.3f} | {v['with_kv']['eval']:.3f} | "
                          f"{v['with_kv']['eval'] - fp:+.3f} | {v['with_kv']['calib']:.3f} | `{' '.join(v['allocation'])}` |")
                rows.append(dict(model=n, part="step2_" + r["source"], scheme=r["scheme"], kv_bytes=v["kv_bytes"],
                                 ram_bytes=v["ram_bytes"], storage_bytes=v["storage_bytes"],
                                 weights_only_val_ppl=v["weights_only"]["eval"], val_ppl=v["with_kv"]["eval"],
                                 calib_ppl=v["with_kv"]["calib"], dppl=v["with_kv"]["eval"] - fp,
                                 allocation=" ".join(v["allocation"])))
            if best:
                rec = dict(model=n, device="esp32s3", selected_by="lowest calibration PPL with the KV cache simulated",
                           scheme=next(asdict(k) for k in C.STEP2_KV_SCHEMES if k.name == best[0]["scheme"]),
                           allocation=best[1]["layers"], kv_bytes=best[1]["kv_bytes"], ram_bytes=best[1]["ram_bytes"],
                           storage_bytes=best[1]["storage_bytes"], val_ppl=best[1]["with_kv"]["eval"],
                           k_scales=best[0]["k_scales"])
                (C.OUT / n / "kv_for_step4_esp32s3.json").write_text(json.dumps(rec, indent=1, default=float))
                md.append(f"| {short(n)} | **selected** | **{best[0]['scheme']}** | | | | | **{best[1]['with_kv']['eval']:.3f}** | | | "
                          f"-> `{n}/kv_for_step4_esp32s3.json` |")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "part", "scheme"), k))
    with open(C.OUT / "summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    (C.OUT / "STEP3_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.MODELS)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--skip-step2", action="store_true")
    ap.add_argument("--step2-only", action="store_true", help="only the Step 2 re-solve -> OUT/<model>/step2_rerun.json")
    ap.add_argument("--step2-cluster", choices=("off", "on"), help="clustering options in the Step 2 re-solve")
    ap.add_argument("--per-window", action="store_true", help="keep the per-window held-out NLL (paired CIs)")
    a = ap.parse_args()
    C.OUT.mkdir(parents=True, exist_ok=True)
    if a.report:
        return report()
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    if a.step2_only:
        cl = None if a.step2_cluster is None else a.step2_cluster == "on"
        for name in a.models:
            step2_only(name, cl, a.per_window)
        return
    for name in a.models:
        run_model(name, a.skip_step2)


if __name__ == "__main__":
    main()
