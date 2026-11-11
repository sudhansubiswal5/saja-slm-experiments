"""Step 5 - TinyML baseline: the standard TFLite / TFLite Micro deployment of the FP32 SLMs (runs on Kaggle).

For every base model (Step 0 FP32 weights) a single-token decode step is exported with the KV cache as explicit
input / output tensors (static shapes, full 256-token cache - the usual way an LLM decoder is put into TFLite):

    inputs : token [1] int32, pos [1] int32, k_cache [L, 256, dim], v_cache [L, 256, dim]   (keys stored after RoPE)
    outputs: logits [1, vocab], k_new [L, 1, dim], v_new [L, 1, dim]      (the host writes k_new / v_new at row pos)

Three conversions (what TFLite offers out of the box):
    fp32   no quantization
    dyn    dynamic-range PTQ: INT8 weights, float activations (hybrid kernels)
    int8   full-integer PTQ: INT8 weights + INT8 activations (+ INT8 KV-cache I/O), calibrated on the Step 0
           calibration stories - the format TFLite Micro / ESP-NN run
Attention mask: empty cache rows get a -30 bias (not -1e9) so the per-tensor INT8 scale of the score tensor stays
usable after full-integer quantization; exp(-30) ~ 1e-13, so the FP32 result is unchanged.

Checks / results (tflite_ppl.json):
    * Keras FP32 PPL vs the fp32 .tflite PPL on the same held-out windows (sanity: equal)
    * held-out PPL of dyn / int8 (same windows as the SAJA C runtime), model sizes, tensor-arena estimate inputs

Usage: python step5_tflite.py --models tinystories-1m tinystories-3m tinystories-8m --windows 128
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ON_KAGGLE = Path("/kaggle/working").exists()
HERE = Path(__file__).resolve().parent
STEP0_CODE = Path(os.environ.get("STEP0_CODE", HERE.parent / "step_0"))
STEP0_RESULTS = Path(os.environ.get("STEP0_RESULTS", STEP0_CODE / "results"))
STEP1_RESULTS = Path(os.environ.get("STEP1_RESULTS", HERE.parent / "step_1" / "results"))
OUT = Path(os.environ.get("STEP5_OUT", "/kaggle/working/step_5_results" if ON_KAGGLE else HERE / "results")) / "tflite"
sys.path.insert(0, str(STEP0_CODE))

import tensorflow as tf  # noqa: E402

from llama2c_format import read_model_bin  # noqa: E402
from llama_config import rope_tables  # noqa: E402

CAP = 256
MASK_BIAS = -30.0
N_CALIB_SAMPLES = 256


def jdump(p, o):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(o, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))


# ============================================================================== decode-step graph
class DecodeStep(tf.Module):
    def __init__(self, cfg, w):
        super().__init__()
        self.cfg = cfg
        L, D = cfg.n_layers, cfg.dim
        c = lambda a: tf.constant(np.asarray(a, np.float32))  # noqa: E731
        self.E, self.norm = c(w["tok_embeddings"]), c(w["norm"])
        self.W = {k: [c(w[k][l]) for l in range(L)] for k in
                  ("attention_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w1", "w2", "w3")}
        cos, sin = rope_tables(cfg, CAP)
        self.cos, self.sin = c(cos), c(sin)
        spec = [tf.TensorSpec([1], tf.int32, name="token"), tf.TensorSpec([1], tf.int32, name="pos"),
                tf.TensorSpec([L, CAP, D], tf.float32, name="k_cache"),
                tf.TensorSpec([L, CAP, D], tf.float32, name="v_cache")]
        self.step = tf.function(self._step, input_signature=spec)

    def _rms(self, x, g):
        return x * tf.math.rsqrt(tf.reduce_mean(x * x, axis=-1, keepdims=True) + self.cfg.norm_eps) * g

    def _rope(self, x, cs, sn):                      # x (1, D) -> rotate interleaved pairs of every head
        H, hd = self.cfg.n_heads, self.cfg.head_dim
        xp = tf.reshape(x, (H, hd // 2, 2))
        x0, x1 = xp[..., 0], xp[..., 1]
        return tf.reshape(tf.stack([x0 * cs - x1 * sn, x0 * sn + x1 * cs], axis=-1), (1, H * hd))

    def _step(self, token, pos, k_cache, v_cache):
        c = self.cfg
        H, hd, D = c.n_heads, c.head_dim, c.dim
        fc = lambda x, w: tf.matmul(x, w, transpose_b=True)  # noqa: E731  (FULLY_CONNECTED, weights [out, in])
        x = tf.gather(self.E, token)                                          # (1, D)
        cs, sn = tf.gather(self.cos, pos), tf.gather(self.sin, pos)           # (1, hd/2)
        idx = tf.range(CAP)
        here = tf.cast(tf.equal(idx, pos), tf.float32)[:, None]               # (CAP, 1) one-hot of the new row
        bias = (1.0 - tf.cast(idx <= pos, tf.float32)) * MASK_BIAS            # (CAP,)
        ks, vs = [], []
        for l in range(c.n_layers):
            Wl = {k: v[l] for k, v in self.W.items()}
            hn = self._rms(x, Wl["attention_norm"])
            q = self._rope(fc(hn, Wl["wq"]), cs, sn)
            k = self._rope(fc(hn, Wl["wk"]), cs, sn)
            v = fc(hn, Wl["wv"])
            ks.append(k)
            vs.append(v)
            K = k_cache[l] * (1.0 - here) + here * k                          # (CAP, D)
            V = v_cache[l] * (1.0 - here) + here * v
            Kh = tf.transpose(tf.reshape(K, (CAP, H, hd)), (1, 0, 2))         # (H, CAP, hd)
            Vh = tf.transpose(tf.reshape(V, (CAP, H, hd)), (1, 0, 2))
            qh = tf.reshape(q, (H, 1, hd))
            s = tf.matmul(qh, Kh, transpose_b=True) * (1.0 / math.sqrt(hd)) + bias    # (H, 1, CAP)
            o = tf.reshape(tf.matmul(tf.nn.softmax(s, axis=-1), Vh), (1, D))
            x = x + fc(o, Wl["wo"])
            hn = self._rms(x, Wl["ffn_norm"])
            g = fc(hn, Wl["w1"])
            x = x + fc(g * tf.sigmoid(g) * fc(hn, Wl["w3"]), Wl["w2"])
        logits = fc(self._rms(x, self.norm), self.E)                          # tied classifier
        return {"logits": logits, "k_new": tf.stack(ks), "v_new": tf.stack(vs)}


def run_sequence_tf(mod, tokens):
    """Eager decode of one sequence with the graph (used for calibration samples and the sanity check)."""
    c = mod.cfg
    kc = np.zeros((c.n_layers, CAP, c.dim), np.float32)
    vc = np.zeros_like(kc)
    out = []
    for t, tok in enumerate(tokens):
        r = mod.step(tf.constant([tok], tf.int32), tf.constant([t], tf.int32), tf.constant(kc), tf.constant(vc))
        out.append((t, kc.copy(), vc.copy(), int(tok)))
        kc[:, t] = r["k_new"].numpy()[:, 0]
        vc[:, t] = r["v_new"].numpy()[:, 0]
    return out


def convert(mod, kind, calib_tokens):
    conv = tf.lite.TFLiteConverter.from_concrete_functions([mod.step.get_concrete_function()], mod)
    if kind in ("dyn", "int8"):
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if kind == "int8":
        rng = np.random.default_rng(0)
        samples = []
        for seq in calib_tokens:
            for t, kc, vc, tok in run_sequence_tf(mod, seq):
                samples.append((t, kc, vc, tok))
        pick = rng.choice(len(samples), size=min(N_CALIB_SAMPLES, len(samples)), replace=False)

        def rep():
            for i in pick:
                t, kc, vc, tok = samples[i]
                yield {"token": np.array([tok], np.int32), "pos": np.array([t], np.int32), "k_cache": kc, "v_cache": vc}
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


# ============================================================================== evaluation with the TFLite interpreter
class TFLiteDecoder:
    """Host loop around the decode-step model: keeps the KV cache (FP32, or INT8 with the model's input
    quantization) and writes k_new / v_new at row t. Inputs / outputs addressed by signature name.
    Works with tf.lite.Interpreter (Kaggle) and ai_edge_litert.interpreter.Interpreter (Pi)."""

    def __init__(self, model_bytes, n_layers, dim, interpreter_cls=None, num_threads=1):
        cls = interpreter_cls or tf.lite.Interpreter
        self.it = cls(model_content=model_bytes, num_threads=num_threads)
        self.run = self.it.get_signature_runner()
        self.ind, self.outd = self.run.get_input_details(), self.run.get_output_details()
        self.L, self.D = n_layers, dim
        self.kq = self.ind["k_cache"]["dtype"] == np.int8
        self.reset()

    def reset(self):
        dt = np.int8 if self.kq else np.float32
        zk = self.ind["k_cache"]["quantization"][1] if self.kq else 0
        zv = self.ind["v_cache"]["quantization"][1] if self.kq else 0
        self.kc = np.full((self.L, CAP, self.D), zk, dt)
        self.vc = np.full((self.L, CAP, self.D), zv, dt)

    @staticmethod
    def _deq(d, a):
        s, z = d["quantization"]
        return (a.astype(np.float32) - z) * s if d["dtype"] == np.int8 else a

    def _requant(self, a, d_out, d_in):           # int8 output (k_new) -> int8 input params (k_cache)
        if not self.kq:
            return a
        s, z = d_in["quantization"]
        return np.clip(np.round(self._deq(d_out, a) / s) + z, -128, 127).astype(np.int8)

    def step(self, tok, t):
        r = self.run(token=np.array([tok], np.int32), pos=np.array([t], np.int32), k_cache=self.kc, v_cache=self.vc)
        self.kc[:, t] = self._requant(r["k_new"], self.outd["k_new"], self.ind["k_cache"])[:, 0]
        self.vc[:, t] = self._requant(r["v_new"], self.outd["v_new"], self.ind["v_cache"])[:, 0]
        return self._deq(self.outd["logits"], r["logits"])[0]


def nll(lg, y):
    lg = lg.astype(np.float64)
    m = lg.max()
    return m + math.log(np.exp(lg - m).sum()) - lg[y]


def eval_ppl(dec, X, Y):
    s, n = 0.0, 0
    for x, y in zip(X, Y):
        dec.reset()
        for t in range(len(x)):
            s += nll(dec.step(int(x[t]), t), int(y[t]))
            n += 1
    return math.exp(s / n), n


def keras_ppl(cfg, w, X, Y):
    from llama_tf import LlamaTF
    m = LlamaTF(cfg).from_numpy(w)
    s, n = 0.0, 0
    for i in range(0, len(X), 16):
        lg = m(tf.constant(X[i:i + 16])).numpy().astype(np.float64)
        lg -= lg.max(-1, keepdims=True)
        lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
        s -= np.take_along_axis(lp, Y[i:i + 16][..., None], -1).sum()
        n += Y[i:i + 16].size
    return math.exp(s / n)


# ============================================================================== main
def run_model(name, windows, kinds):
    cfg, w = read_model_bin(STEP0_RESULTS / "models" / f"{name}.bin", name)
    ev = np.load(STEP1_RESULTS / "data" / "eval_windows.npz")
    X, Y = ev["x"][:windows].astype(np.int32), ev["y"][:windows].astype(np.int32)
    cal = np.load(STEP0_RESULTS / "data" / "calibration.npz")
    calib = [cal["tokens"][i][:min(int(cal["lengths"][i]), CAP)] for i in range(8)]
    mod = DecodeStep(cfg, w)
    rec = dict(model=name, windows=windows, tokens=int(Y.size), cap=CAP, mask_bias=MASK_BIAS,
               keras_fp32_ppl=keras_ppl(cfg, w, X, Y), variants={})
    print(f"{name}: Keras FP32 PPL on {windows} windows = {rec['keras_fp32_ppl']:.4f}", flush=True)
    for kind in kinds:
        t0 = time.time()
        b = convert(mod, kind, calib)
        path = OUT / f"{name}_{kind}.tflite"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b)
        dec = TFLiteDecoder(b, cfg.n_layers, cfg.dim)
        t1 = time.time()
        ppl, n = eval_ppl(dec, X, Y)
        io = {k: dict(shape=d["shape"].tolist(), dtype=str(np.dtype(d["dtype"])), quant=d["quantization"])
              for k, d in {**dec.ind, **dec.outd}.items()}
        rec["variants"][kind] = dict(file=path.name, bytes=len(b), ppl=ppl, tokens=n, convert_s=t1 - t0,
                                     eval_s=time.time() - t1, io=io)
        print(f"{name} {kind}: {len(b)} B, PPL {ppl:.4f} ({time.time() - t1:.0f} s)", flush=True)
        jdump(OUT / f"{name}_tflite.json", rec)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["tinystories-1m", "tinystories-3m", "tinystories-8m"])
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--kinds", nargs="+", default=["fp32", "dyn", "int8"])
    a = ap.parse_args()
    print("TensorFlow", tf.__version__, flush=True)
    for m in a.models:
        run_model(m, a.windows, a.kinds)


if __name__ == "__main__":
    main()
