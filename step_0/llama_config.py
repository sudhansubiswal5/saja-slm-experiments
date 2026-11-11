"""Model configuration for the llama2.c-style decoder (no TensorFlow import, so the latency
LUT and budget tools also run on a Raspberry Pi without TensorFlow)."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class LlamaConfig:
    name: str
    dim: int
    n_layers: int
    n_heads: int
    vocab_size: int
    max_seq_len: int = 256
    n_kv_heads: int | None = None
    multiple_of: int = 32
    hidden_dim: int | None = None
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    def __post_init__(self):
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.hidden_dim is None:  # llama2.c model.py rule
            h = int(2 * (4 * self.dim) / 3)
            self.hidden_dim = self.multiple_of * ((h + self.multiple_of - 1) // self.multiple_of)
        assert self.dim % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0
        assert self.head_dim % 2 == 0

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def to_dict(self) -> dict:
        d = asdict(self)
        d["head_dim"] = self.head_dim
        d["n_params"] = count_params(self)
        return d


def count_params(c: LlamaConfig) -> int:
    """Parameter count with a tied classifier (what is stored in the .bin, freq tables excluded)."""
    attn = c.dim * c.dim * 2 + c.dim * c.kv_dim * 2
    ffn = 3 * c.dim * c.hidden_dim
    per_layer = attn + ffn + 2 * c.dim
    return c.vocab_size * c.dim + c.n_layers * per_layer + c.dim


def rope_tables(c: LlamaConfig, seq_len: int | None = None):
    """cos/sin tables of shape (seq_len, head_dim // 2), as written by llama2.c export.py."""
    import numpy as np

    seq_len = seq_len or c.max_seq_len
    freqs = 1.0 / (c.rope_theta ** (np.arange(0, c.head_dim, 2, dtype=np.float64) / c.head_dim))
    ang = np.outer(np.arange(seq_len, dtype=np.float64), freqs)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
