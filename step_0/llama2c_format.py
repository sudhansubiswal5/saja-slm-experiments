"""Read / write the llama2.c file formats, plus a NumPy re-implementation of run.c.

model .bin  (legacy "version 0", the format run.c reads):
    header  7 x int32 : dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len
                        (vocab_size < 0 means the classifier is NOT tied and is appended at the end)
    float32 tensors in this order, every matrix as [out, in] row-major:
        token_embedding (V, dim)
        rms_att (L, dim) | wq (L, dim, dim) | wk (L, kv, dim) | wv (L, kv, dim) | wo (L, dim, dim)
        rms_ffn (L, dim) | w1 (L, hid, dim) | w2 (L, dim, hid) | w3 (L, hid, dim)
        rms_final (dim)  | freq_cis_real (seq, hd/2) | freq_cis_imag (seq, hd/2) | [wcls (V, dim)]

tokenizer .bin:
    uint32 max_token_length, then per token: float32 score, int32 len, len bytes (UTF-8)

`reference_forward` mirrors run.c token by token (with a KV cache). It is used to prove that an
exported .bin is executed by llama2.c exactly as the TensorFlow model computes it.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from llama_config import LlamaConfig, rope_tables

_ORDER = ("attention_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w1", "w2", "w3")


# ------------------------------------------------------------------------------ model .bin
def write_model_bin(path: str | Path, cfg: LlamaConfig, w: dict[str, np.ndarray]) -> int:
    cos, sin = rope_tables(cfg)
    with open(path, "wb") as f:
        f.write(struct.pack("7i", cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.n_heads,
                            cfg.n_kv_heads, cfg.vocab_size, cfg.max_seq_len))
        for t in (w["tok_embeddings"], *(w[k] for k in _ORDER), w["norm"], cos, sin):
            f.write(np.ascontiguousarray(t, dtype="<f4").tobytes())
    return Path(path).stat().st_size


def read_model_bin(path: str | Path, name: str = "llama2c") -> tuple[LlamaConfig, dict[str, np.ndarray]]:
    raw = Path(path).read_bytes()
    dim, hid, L, H, KVH, V, S = struct.unpack("7i", raw[:28])
    shared = V > 0
    V = abs(V)
    cfg = LlamaConfig(name=name, dim=dim, n_layers=L, n_heads=H, n_kv_heads=KVH,
                      vocab_size=V, max_seq_len=S, hidden_dim=hid)
    kv, hd = cfg.kv_dim, cfg.head_dim
    data = np.frombuffer(raw, dtype="<f4", offset=28)
    shapes = [("tok_embeddings", (V, dim)), ("attention_norm", (L, dim)), ("wq", (L, dim, dim)),
              ("wk", (L, kv, dim)), ("wv", (L, kv, dim)), ("wo", (L, dim, dim)),
              ("ffn_norm", (L, dim)), ("w1", (L, hid, dim)), ("w2", (L, dim, hid)),
              ("w3", (L, hid, dim)), ("norm", (dim,)), ("_cos", (S, hd // 2)), ("_sin", (S, hd // 2))]
    if not shared:
        shapes.append(("wcls", (V, dim)))
    w, off = {}, 0
    for k, shp in shapes:
        n = int(np.prod(shp))
        w[k] = data[off:off + n].reshape(shp).copy()
        off += n
    if off != data.size:
        raise ValueError(f"{path}: {data.size - off} unread floats - not a llama2.c v0 file?")
    w.pop("_cos"), w.pop("_sin")
    return cfg, w


# ------------------------------------------------------------------------------ tokenizer
def write_tokenizer_bin(path: str | Path, sp_model_path: str | Path) -> int:
    """Same conversion as llama2.c tokenizer.py (SentencePiece -> tokenizer.bin)."""
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))
    tokens, scores = [], []
    for i in range(sp.vocab_size()):
        t = sp.id_to_piece(i)
        if i == sp.bos_id():
            t = "\n<s>\n"
        elif i == sp.eos_id():
            t = "\n</s>\n"
        tokens.append(t.replace("▁", " ").encode("utf-8"))
        scores.append(sp.get_score(i))
    with open(path, "wb") as f:
        f.write(struct.pack("I", max(len(t) for t in tokens)))
        for b, s in zip(tokens, scores):
            f.write(struct.pack("fI", s, len(b)))
            f.write(b)
    return Path(path).stat().st_size


class Llama2cTokenizer:
    """Pure-Python port of the encoder / decoder in run.c (BOS = 1, EOS = 2)."""

    def __init__(self, path: str | Path, vocab_size: int):
        raw = Path(path).read_bytes()
        off = 4
        self.vocab, self.scores = [], []
        for _ in range(vocab_size):
            s, n = struct.unpack_from("fi", raw, off)
            off += 8
            self.vocab.append(raw[off:off + n])
            self.scores.append(s)
            off += n
        self.lookup = {t: i for i, t in enumerate(self.vocab)}

    def encode(self, text: str, bos: bool = True, eos: bool = False) -> list[int]:
        ids = [1] if bos else []
        if text:
            ids.append(self.lookup[b" "])  # dummy prefix, like SentencePiece add_dummy_prefix
        for ch in text:
            b = ch.encode("utf-8")
            if b in self.lookup:
                ids.append(self.lookup[b])
            else:
                ids.extend(x + 3 for x in b)  # byte fallback: <0x00> is id 3
        start = 1 if bos else 0
        while True:  # merge the best-scoring adjacent pair until none is left
            best, best_i, best_id = -1e10, -1, -1
            for i in range(start, len(ids) - 1):
                m = self.lookup.get(self.vocab[ids[i]] + self.vocab[ids[i + 1]])
                if m is not None and self.scores[m] > best:
                    best, best_i, best_id = self.scores[m], i, m
            if best_i < 0:
                break
            ids[best_i:best_i + 2] = [best_id]
        if eos:
            ids.append(2)
        return ids

    def decode(self, ids: list[int]) -> str:
        out = b""
        for prev, i in zip([None] + ids[:-1], ids):
            if i in (1, 2):
                continue
            piece = self.vocab[i]
            if prev == 1 and piece.startswith(b" "):
                piece = piece[1:]
            if piece.startswith(b"<0x") and piece.endswith(b">") and len(piece) == 6:
                piece = bytes([int(piece[3:5], 16)])
            out += piece
        return out.decode("utf-8", errors="replace")


# ------------------------------------------------------------------------------ run.c in NumPy
def _rmsnorm(x, w, eps=1e-5):
    return w * (x / np.sqrt(np.mean(x * x) + eps))


def reference_forward(cfg: LlamaConfig, w: dict[str, np.ndarray], tokens: list[int]) -> np.ndarray:
    """Logits (len(tokens), vocab) computed one position at a time, exactly like run.c."""
    L, dim, hd, kvd = cfg.n_layers, cfg.dim, cfg.head_dim, cfg.kv_dim
    rep = cfg.n_heads // cfg.n_kv_heads
    wcls = w.get("wcls", w["tok_embeddings"])
    kc = np.zeros((L, len(tokens), kvd), np.float32)
    vc = np.zeros((L, len(tokens), kvd), np.float32)
    out = []
    for pos, tok in enumerate(tokens):
        x = w["tok_embeddings"][tok].astype(np.float32).copy()
        for l in range(L):
            xb = _rmsnorm(x, w["attention_norm"][l])
            q, k, v = w["wq"][l] @ xb, w["wk"][l] @ xb, w["wv"][l] @ xb
            for i in range(0, dim, 2):  # RoPE, verbatim from run.c
                freq = 1.0 / (cfg.rope_theta ** ((i % hd) / hd))
                fcr, fci = np.cos(pos * freq), np.sin(pos * freq)
                for vec in ((q, k) if i < kvd else (q,)):
                    v0, v1 = vec[i], vec[i + 1]
                    vec[i], vec[i + 1] = v0 * fcr - v1 * fci, v0 * fci + v1 * fcr
            kc[l, pos], vc[l, pos] = k, v
            att_out = np.zeros(dim, np.float32)
            for h in range(cfg.n_heads):
                kvh = h // rep
                qh = q[h * hd:(h + 1) * hd]
                kh = kc[l, :pos + 1, kvh * hd:(kvh + 1) * hd]
                sc = kh @ qh / np.sqrt(hd)
                sc = np.exp(sc - sc.max())
                sc /= sc.sum()
                att_out[h * hd:(h + 1) * hd] = sc @ vc[l, :pos + 1, kvh * hd:(kvh + 1) * hd]
            x = x + w["wo"][l] @ att_out
            xb = _rmsnorm(x, w["ffn_norm"][l])
            h1, h3 = w["w1"][l] @ xb, w["w3"][l] @ xb
            x = x + w["w2"][l] @ (h1 / (1.0 + np.exp(-h1)) * h3)
        out.append(wcls @ _rmsnorm(x, w["norm"]))
    return np.stack(out)

