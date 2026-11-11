"""Exact size of the SAJA runtime file (.sajb, written by step_5/step5_export.py) from an allocation + KV scheme.

Pure Python (no NumPy), so it can be used inside the ILP storage model and checked locally against the files
measured in Step 5. Layout (step5_export.py): header 256 B | LayerDesc 64 B x L | BufDesc 32 B x 14 |
TensorDesc 64 B x n_tensors | weights region, every blob 64-B aligned (data, then scales as a separate blob).

The size is additive over layers except for the 64-B alignment of the metadata block (0 or 32 B, because every
metadata part is a multiple of 32 B); `per_option_bytes` therefore counts each option's blobs + TensorDescs, and
`fixed_bytes` counts the header, layer/buffer tables, embedding, final norm and RoPE tables + the worst-case
32 B of alignment, so  fixed + sum(per-option)  >= the real file size, with at most 32 B of slack.
"""
from __future__ import annotations

import re

GS = 32
ALIGN = 64
HEADER = 256
LAYER_DESC = 64
BUF_DESC = 32
TENSOR_DESC = 64
N_BUFFERS = 14          # x + 13 transient activations (step5_export.py)


def al(x: int) -> int:
    return (x + ALIGN - 1) // ALIGN * ALIGN


def mat_blob_bytes(rows: int, cols: int, bits: int) -> tuple[int, int]:
    """(weights-region bytes, number of tensors) of one matrix in the runtime layout."""
    if bits == 32:
        return al(rows * cols * 4), 1
    assert cols % GS == 0
    return al(rows * cols * bits // 8) + al(rows * (cols // GS) * 4), 1


def parse_option(name: str):
    """'w8' (head) | 'drop' | 'a{ab}h{h}_m{mb}[r{r}]'."""
    if name == "drop":
        return dict(drop=True)
    m = re.fullmatch(r"w(\d+)", name)
    if m:
        return dict(head_bits=int(m.group(1)))
    m = re.fullmatch(r"a(\d+)h(\d+)_m(\d+)(?:r(\d+))?", name)
    assert m, name
    return dict(drop=False, attn_bits=int(m.group(1)), heads=int(m.group(2)), mlp_bits=int(m.group(3)),
                svd=int(m.group(4) or 0))


def n_key_channels(n: int, k_bits: int, k_out_frac: float) -> tuple[int, int]:
    """(INT8 channels, INT4 channels) of a layer with n = heads * head_dim key channels."""
    if k_bits == 8:
        return n, 0
    no = int(round(k_out_frac * n))
    return no, n - no


def layer_bytes(o: dict, dim: int, hidden: int, hd: int, k_bits: int, k_out_frac: float) -> int:
    """Weights-region bytes + TensorDescs of one transformer layer option (0 for a dropped block)."""
    if o.get("drop"):
        return 0
    n = o["heads"] * hd
    b, t = 0, 0
    for _ in range(2):                                      # attention_norm, ffn_norm
        b, t = b + al(dim * 4), t + 1
    for rows, cols in ((n, dim), (n, dim), (n, dim), (dim, n)):   # wq wk wv wo
        x, k = mat_blob_bytes(rows, cols, o["attn_bits"])
        b, t = b + x, t + k
    r, mb = o["svd"], o["mlp_bits"]
    shapes = ([(hidden, dim), (dim, hidden), (hidden, dim)] if not r else
              [(hidden, r), (r, dim), (dim, r), (r, hidden), (hidden, r), (r, dim)])
    for rows, cols in shapes:
        x, k = mat_blob_bytes(rows, cols, mb)
        b, t = b + x, t + k
    no, ni4 = n_key_channels(n, k_bits, k_out_frac)
    b += al(n * 4) + al(ni4 * 2) + al(no * 2)              # k_scale, k_i4idx, k_oidx
    t += 3
    return b + t * TENSOR_DESC


def head_bytes(head_bits: int, vocab: int, dim: int) -> int:
    x, k = mat_blob_bytes(vocab, dim, head_bits)
    return x + k * TENSOR_DESC


def fixed_bytes(n_layers: int, dim: int, hd: int, cap: int) -> int:
    """Header, layer / buffer tables, final norm and RoPE tables (+ TensorDescs) and the alignment slack."""
    b = al(dim * 4) + 2 * al(cap * (hd // 2) * 4)          # norm, rope_cos, rope_sin
    return HEADER + LAYER_DESC * n_layers + BUF_DESC * N_BUFFERS + 3 * TENSOR_DESC + b + 32


def capacity(kv: dict, seq_len: int) -> int:
    return seq_len if not kv.get("window") else int(kv["sinks"]) + int(kv["window"])


def file_bytes(names: list[str], cfg: dict, kv: dict, exact: bool = True) -> int:
    """Runtime file size of an allocation (names: head option, then one per layer)."""
    dim, hd, hidden, V, L = cfg["dim"], cfg["dim"] // cfg["n_heads"], cfg["hidden_dim"], cfg["vocab_size"], cfg["n_layers"]
    cap = capacity(kv, cfg["max_seq_len"])
    head = parse_option(names[0])
    total = head_bytes(head["head_bits"], V, dim)
    total += sum(layer_bytes(parse_option(nm), dim, hidden, hd, int(kv["k_bits"]), float(kv.get("k_out_frac", 0)))
                 for nm in names[1:])
    total += fixed_bytes(L, dim, hd, cap)
    if not exact:
        return total
    # exact: replace the 32-B worst case by the real alignment of the metadata block
    weights = total - fixed_bytes(L, dim, hd, cap)
    n_t = 3 + 1 + sum(_n_tensors(parse_option(nm)) for nm in names[1:])
    meta = HEADER + LAYER_DESC * L + BUF_DESC * N_BUFFERS + TENSOR_DESC * n_t
    w_region = weights - TENSOR_DESC * (n_t - 3) + (al(dim * 4) + 2 * al(cap * (hd // 2) * 4))
    return al(meta) + w_region


def _n_tensors(o: dict) -> int:
    if o.get("drop"):
        return 0
    return 2 + 4 + (6 if o["svd"] else 3) + 3
