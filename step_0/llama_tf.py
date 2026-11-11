"""Llama-style decoder (llama2.c architecture) implemented in TensorFlow / Keras 3.

The layer math follows karpathy/llama2.c exactly, so a trained model can be exported to the
llama2.c .bin format (see llama2c_format.py) and run by run.c / runq.c:

  * RMSNorm, eps = 1e-5
  * RoPE, theta = 10000, rotating interleaved pairs (x[2j], x[2j+1]) of every head
  * SwiGLU feed-forward:  w2( silu(w1 x) * (w3 x) )
  * no biases, tied input embedding / output classifier

Weights are stored the way llama2.c stores them in memory:  W has shape [out, in]  and  y = x W^T.
"""
from __future__ import annotations

import math
import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from llama_config import LlamaConfig, count_params, rope_tables  # noqa: E402,F401


def apply_rope(x, cos, sin):
    """x: (B, T, H, hd); cos/sin: (T, hd/2). Rotates interleaved pairs like run.c."""
    shape = tf.shape(x)
    xp = tf.reshape(x, tf.concat([shape[:-1], [-1, 2]], axis=0))
    x0, x1 = xp[..., 0], xp[..., 1]
    cos = tf.cast(cos, x.dtype)[None, :, None, :]
    sin = tf.cast(sin, x.dtype)[None, :, None, :]
    out = tf.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], axis=-1)
    return tf.reshape(out, shape)


def rms_norm(x, weight, eps):
    x32 = tf.cast(x, tf.float32)
    x32 = x32 * tf.math.rsqrt(tf.reduce_mean(tf.square(x32), axis=-1, keepdims=True) + eps)
    return tf.cast(x32 * tf.cast(weight, tf.float32), x.dtype)


def _linear(x, w):
    """y = x W^T with W stored [out, in]."""
    return tf.matmul(x, tf.cast(w, x.dtype), transpose_b=True)


class TransformerBlock(keras.layers.Layer):
    def __init__(self, cfg: LlamaConfig, layer_id: int, **kw):
        super().__init__(name=f"layer_{layer_id}", **kw)
        self.cfg = cfg
        std = 0.02
        std_res = 0.02 / math.sqrt(2 * cfg.n_layers)  # llama2.c init for wo and w3
        d, kv, h = cfg.dim, cfg.kv_dim, cfg.hidden_dim
        init = lambda s: keras.initializers.RandomNormal(0.0, s)  # noqa: E731
        self.attention_norm = self.add_weight(shape=(d,), initializer="ones", name="attention_norm")
        self.wq = self.add_weight(shape=(d, d), initializer=init(std), name="wq")
        self.wk = self.add_weight(shape=(kv, d), initializer=init(std), name="wk")
        self.wv = self.add_weight(shape=(kv, d), initializer=init(std), name="wv")
        self.wo = self.add_weight(shape=(d, d), initializer=init(std_res), name="wo")
        self.ffn_norm = self.add_weight(shape=(d,), initializer="ones", name="ffn_norm")
        self.w1 = self.add_weight(shape=(h, d), initializer=init(std), name="w1")
        self.w2 = self.add_weight(shape=(d, h), initializer=init(std), name="w2")
        self.w3 = self.add_weight(shape=(h, d), initializer=init(std_res), name="w3")

    def call(self, x, cos, sin):
        c = self.cfg
        B, T = tf.shape(x)[0], tf.shape(x)[1]
        hn = rms_norm(x, self.attention_norm, c.norm_eps)
        q = tf.reshape(_linear(hn, self.wq), (B, T, c.n_heads, c.head_dim))
        k = tf.reshape(_linear(hn, self.wk), (B, T, c.n_kv_heads, c.head_dim))
        v = tf.reshape(_linear(hn, self.wv), (B, T, c.n_kv_heads, c.head_dim))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if c.n_kv_heads != c.n_heads:
            rep = c.n_heads // c.n_kv_heads
            k, v = tf.repeat(k, rep, axis=2), tf.repeat(v, rep, axis=2)
        scores = tf.einsum("bqhd,bkhd->bhqk", tf.cast(q, tf.float32), tf.cast(k, tf.float32))
        scores = scores / math.sqrt(c.head_dim)
        mask = tf.linalg.band_part(tf.ones((T, T), tf.bool), -1, 0)
        scores = tf.where(mask[None, None], scores, tf.constant(-1e9, tf.float32))
        att = tf.cast(tf.nn.softmax(scores, axis=-1), x.dtype)
        o = tf.reshape(tf.einsum("bhqk,bkhd->bqhd", att, v), (B, T, c.dim))
        x = x + _linear(o, self.wo)
        hn = rms_norm(x, self.ffn_norm, c.norm_eps)
        x = x + _linear(tf.nn.silu(_linear(hn, self.w1)) * _linear(hn, self.w3), self.w2)
        return x


class LlamaTF(keras.Model):
    """Input: int token ids (B, T), T <= max_seq_len. Output: float32 logits (B, T, vocab)."""

    def __init__(self, cfg: LlamaConfig, **kw):
        super().__init__(name=cfg.name.replace("-", "_"), **kw)
        self.cfg = cfg
        self.tok_embeddings = self.add_weight(
            shape=(cfg.vocab_size, cfg.dim),
            initializer=keras.initializers.RandomNormal(0.0, 0.02),
            name="tok_embeddings",
        )
        self.blocks = [TransformerBlock(cfg, i) for i in range(cfg.n_layers)]
        self.norm = self.add_weight(shape=(cfg.dim,), initializer="ones", name="norm")
        cos, sin = rope_tables(cfg)
        self._cos, self._sin = tf.constant(cos), tf.constant(sin)

    def call(self, tokens, training=False):
        tokens = tf.cast(tokens, tf.int32)
        T = tf.shape(tokens)[1]
        cos, sin = self._cos[:T], self._sin[:T]
        x = tf.cast(tf.gather(self.tok_embeddings, tokens), self.compute_dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = rms_norm(x, self.norm, self.cfg.norm_eps)
        # tied classifier, computed in float32 for a stable loss under mixed precision
        return tf.matmul(tf.cast(x, tf.float32), tf.cast(self.tok_embeddings, tf.float32), transpose_b=True)

    def build_now(self):
        self(tf.zeros((1, 2), tf.int32))
        return self

    # ---- weights <-> plain numpy dict (names follow llama2.c / model.py) ----
    def to_numpy(self) -> dict[str, np.ndarray]:
        f = lambda v: np.asarray(keras.ops.convert_to_numpy(v), dtype=np.float32)  # noqa: E731
        out = {"tok_embeddings": f(self.tok_embeddings), "norm": f(self.norm)}
        for name in ("attention_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w1", "w2", "w3"):
            out[name] = np.stack([f(getattr(b, name)) for b in self.blocks])
        return out

    def from_numpy(self, w: dict[str, np.ndarray]):
        self.build_now()
        self.tok_embeddings.assign(w["tok_embeddings"])
        self.norm.assign(w["norm"])
        for i, b in enumerate(self.blocks):
            for name in ("attention_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w1", "w2", "w3"):
                getattr(b, name).assign(w[name][i])
        return self
