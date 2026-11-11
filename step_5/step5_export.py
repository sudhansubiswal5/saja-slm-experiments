"""Step 5 - export a Step 4 packed model (.saja) to the runtime file (.sajb) of the SAJA C runtime.

    python3 step5_export.py <in.saja> <out.sajb> [--remove-heads "1-8:5,6,7"] [--drop-layers 4] [--json plan.json]

What the export does (the deployment-time work, so the device does none of it):
  * repacks every quantized matrix into the kernel layouts of runtime/kernels.h
      INT8  int8 per byte;  INT4  value i | value i+16 per byte (signed nibbles);  INT3  2-bit + 1-bit planes
    (codes are taken from the .saja bitstream, scales copied unchanged -> same dequantized weights as Step 4)
  * key-cache metadata: per layer the INT4 / INT8 (outlier) key channel index lists from the outlier bitmask
  * RoPE cos / sin tables for the cache positions 0 .. sinks + window - 1 (llama_config.rope_tables)
  * (17) static memory plan: ONE arena = persistent region (residual stream x, KV ring buffers of all layers)
    + transient activations placed by a liveness-based greedy first-fit planner (buffers whose lifetimes in
    the decode step do not overlap share bytes; residual adds / RoPE / SwiGLU / attention output are in place)
  * optional structural variants for the depth-vs-width test (15): drop whole blocks or remove heads
    (rows of wq/wk/wv, the matching 32-column group of wo, key scales and outlier bits; no re-quantization)

File layout (little-endian; must match runtime/saja.h):
  header 256 B | LayerDesc 64 B x n_layers | BufDesc 32 B x n_buffers | TensorDesc 64 B x n_tensors | weights (64-B aligned)
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = Path.home() / "saja" / "code"
for p in (CODE / "step_0", HERE.parent / "step_0"):
    if p.exists():
        sys.path.insert(0, str(p))
from llama_config import rope_tables, LlamaConfig  # noqa: E402

GS = 32
ALIGN = 64
HEADER_FMT = "<4s9I2f7I12I"            # 124 bytes, padded to 256
HEADER_BYTES = 256
LAYER_FMT = "<16I"                     # 64 bytes
BUF_FMT = "<24s2I"                     # 32 bytes
TENSOR_FMT = "<40s6I"                  # 64 bytes
KIND = {"f32": 0, "q": 1, "u16": 2}


# ============================================================================== .saja reader (raw codes)
def read_saja(path):
    raw = Path(path).read_bytes()
    assert raw[:4] == b"SAJA", "not a .saja file"
    _, hl = struct.unpack("<II", raw[4:12])
    H = json.loads(raw[12:12 + hl])
    base, T = 12 + hl, {}
    for e in H["tensors"]:
        buf = raw[base + e["offset"]: base + e["offset"] + e["nbytes"]]
        if e["kind"] == "f32":
            T[e["name"]] = ("f32", np.frombuffer(buf, "<f4").reshape(e["shape"]).copy())
        elif e["kind"] == "u8":
            T[e["name"]] = ("u8", np.frombuffer(buf, np.uint8).copy())
        else:
            rows, K = e["shape"]
            b, cn = e["bits"], e["codes_nbytes"]
            n = rows * K
            if b == 8:
                u = np.frombuffer(buf[:cn], np.uint8, n).astype(np.int32)
            else:  # little-endian bitstream, `b` bits per code (step4_assemble.pack_bits)
                bitsarr = np.unpackbits(np.frombuffer(buf[:cn], np.uint8), count=n * b, bitorder="little")
                u = bitsarr.reshape(n, b).astype(np.int32) @ (1 << np.arange(b))
            q = (u - (2 ** (b - 1) - 1)).reshape(rows, K).astype(np.int8)
            s = np.frombuffer(buf[cn:], "<f4").reshape(rows, K // GS).copy()
            T[e["name"]] = ("q", (b, q, s))
    return H, T


# ============================================================================== kernel layouts
def pack_runtime(q, bits):
    rows, K = q.shape
    assert K % GS == 0, f"K={K} is not a multiple of the group size {GS}"
    g = q.astype(np.int32).reshape(rows, K // GS, GS)
    if bits == 8:
        out = g.astype(np.int8).view(np.uint8)
    elif bits == 4:
        assert np.abs(g).max() <= 7
        out = ((g[..., :16] & 0xF) | ((g[..., 16:] & 0xF) << 4)).astype(np.uint8)
    elif bits == 3:
        assert np.abs(g).max() <= 3
        u = g + 3
        u4 = u.reshape(rows, K // GS, 4, 8)            # u4[..., m, i] = u[8m + i]
        L = sum(((u4[..., m, :] & 3) << (2 * m)) for m in range(4)).astype(np.uint8)       # 8 bytes
        u8 = u.reshape(rows, K // GS, 8, 4)            # u8[..., m, i] = u[4m + i]
        Hb = sum((((u8[..., m, :] >> 2) & 1) << m) for m in range(8)).astype(np.uint8)    # 4 bytes
        out = np.concatenate([L, Hb], -1)
    else:
        raise ValueError(bits)
    return np.ascontiguousarray(out).tobytes()


def unpack_runtime_group(p, bits):
    """Scalar decode of one group in the runtime layout (mirror of kernels_scalar.c) - used as a self-check."""
    p = list(p)
    if bits == 8:
        return [x - 256 if x > 127 else x for x in p]
    if bits == 4:
        lo = [((x & 15) ^ 8) - 8 for x in p]
        hi = [(((x >> 4) & 15) ^ 8) - 8 for x in p]
        return lo + hi
    out = []
    for j in range(GS):
        lo = (p[j & 7] >> (2 * (j >> 3))) & 3
        hi = (p[8 + (j & 3)] >> (j >> 2)) & 1
        out.append((lo | (hi << 2)) - 3)
    return out


# ============================================================================== structural variants (15)
def parse_head_spec(spec):
    """'1-8:5,6,7;0:1' -> {layer: {heads}} (original head ids)."""
    out = {}
    for part in filter(None, (spec or "").split(";")):
        ls, hs = part.split(":")
        a, _, b = ls.partition("-")
        for l in range(int(a), int(b or a) + 1):
            out.setdefault(l, set()).update(int(h) for h in hs.split(","))
    return out


def apply_variant(H, T, remove_heads, drop_layers, hd):
    layers = H["allocation"]["layers"]
    for l in drop_layers:
        layers[l] = dict(drop=True)
        for k in [k for k in T if k.startswith(f"l{l}.")]:
            del T[k]
    for l, rm in remove_heads.items():
        a = layers[l]
        if a.get("drop"):
            continue
        kept = list(a["kept"])
        pos = [i for i, j in enumerate(kept) if j not in rm]       # positions kept in the compact layout
        if len(pos) == len(kept):
            continue
        assert pos, f"layer {l}: all heads removed - drop the block instead"
        ch = np.concatenate([np.arange(i * hd, (i + 1) * hd) for i in pos])
        for k in ("wq", "wk", "wv"):
            kind, v = T[f"l{l}.{k}"]
            if kind == "f32":
                T[f"l{l}.{k}"] = ("f32", v[ch])
            else:
                b, q, s = v
                T[f"l{l}.{k}"] = ("q", (b, q[ch], s[ch]))
        kind, v = T[f"l{l}.wo"]
        if kind == "f32":
            T[f"l{l}.wo"] = ("f32", v[:, ch])
        else:  # head_dim = group size: head i's columns are exactly group i of every row
            assert hd == GS
            b, q, s = v
            T[f"l{l}.wo"] = ("q", (b, q[:, ch], s[:, pos]))
        if f"l{l}.k_scale" in T:
            T[f"l{l}.k_scale"] = ("f32", T[f"l{l}.k_scale"][1][ch])
        if f"l{l}.k_outlier_mask" in T:
            n0 = len(kept) * hd
            m = np.unpackbits(T[f"l{l}.k_outlier_mask"][1], count=n0).astype(bool)[ch]
            T[f"l{l}.k_outlier_mask"] = ("u8", np.packbits(m))
        a["kept"] = [kept[i] for i in pos]
    return H, T


# ============================================================================== (17) static memory planner
def plan_arena(values):
    """values: list of (name, bytes, first_op, last_op). Greedy by size, first-fit offset among buffers whose
    lifetime intersects (the TFLite Micro 'greedy memory planner' idea). Returns {name: offset}, total."""
    placed, off = [], {}
    for name, size, a, b in sorted(values, key=lambda v: (-v[1], v[0])):
        size = (size + 15) // 16 * 16
        busy = sorted((o, o + s) for (n2, o, s, a2, b2) in placed if not (b < a2 or b2 < a))
        cur = 0
        for lo, hi in busy:
            if cur + size <= lo:
                break
            cur = max(cur, hi)
        placed.append((name, cur, size, a, b))
        off[name] = cur
    total = max((o + s for (_, o, s, _, _) in placed), default=0)
    return off, total


def build(path_in, path_out, remove_heads=None, drop_layers=(), plan_json=None, verbose=True):
    H, T = read_saja(path_in)
    return build_HT(H, T, path_in, path_out, remove_heads, drop_layers, plan_json, verbose)


def build_HT(H, T, path_in, path_out, remove_heads=None, drop_layers=(), plan_json=None, verbose=True):
    """Same as build() for an in-memory model (H = .saja header dict, T = tensors as returned by read_saja)."""
    c = H["config"]
    cfg = LlamaConfig(c["name"], dim=c["dim"], n_layers=c["n_layers"], n_heads=c["n_heads"],
                      vocab_size=c["vocab_size"], max_seq_len=c["max_seq_len"], norm_eps=c["norm_eps"],
                      rope_theta=c["rope_theta"], hidden_dim=c["hidden_dim"])
    hd, dim, hidden, V = cfg.head_dim, cfg.dim, cfg.hidden_dim, cfg.vocab_size
    if remove_heads or drop_layers:
        H, T = apply_variant(H, T, remove_heads or {}, list(drop_layers), hd)
    kv = H["kv_scheme"]
    full = not kv.get("window")
    s = 0 if full else int(kv["sinks"])
    W = cfg.max_seq_len if full else int(kv["window"])
    cap = s + W
    kb, vb = int(kv["k_bits"]), int(kv["v_bits"])
    assert kb in (4, 8) and vb in (4, 8) and kv["k_mode"] == "channel", kv

    # ------------------------------------------------------------- tensors (weights region)
    tensors, blobs, woff = [], [], 0

    def put(name, kind, bits, rows, cols, data: bytes, scales: bytes = b""):
        nonlocal woff
        o = woff
        blobs.append((o, data))
        woff = (woff + len(data) + ALIGN - 1) // ALIGN * ALIGN
        so = 0
        if scales:
            so = woff
            blobs.append((so, scales))
            woff = (woff + len(scales) + ALIGN - 1) // ALIGN * ALIGN
        tensors.append((name, KIND[kind], bits, rows, cols, o, so))

    def mat(name, src=None):
        kind, v = T[src or name]
        if kind == "f32":
            put(name, "f32", 32, v.shape[0], v.shape[1] if v.ndim > 1 else 1, np.ascontiguousarray(v, "<f4").tobytes())
            return 32, v.shape
        b, q, sc = v
        put(name, "q", b, q.shape[0], q.shape[1], pack_runtime(q, b), np.ascontiguousarray(sc, "<f4").tobytes())
        return b, q.shape

    head_bits, _ = mat("tok_embeddings")
    put("norm", "f32", 32, dim, 1, T["norm"][1].astype("<f4").tobytes())
    cos, sin = rope_tables(cfg, cap)
    put("rope_cos", "f32", 32, cap, hd // 2, cos.astype("<f4").tobytes())
    put("rope_sin", "f32", 32, cap, hd // 2, sin.astype("<f4").tobytes())

    layers, kvplan, max_n, max_h, max_r, n_live = [], [], 0, 0, 0, 0
    for l, a in enumerate(H["allocation"]["layers"]):
        if a.get("drop"):
            layers.append(dict(live=0))
            continue
        n_live += 1
        h = len(a["kept"])
        n = h * hd
        for k in ("attention_norm", "ffn_norm"):
            put(f"l{l}.{k}", "f32", 32, dim, 1, T[f"l{l}.{k}"][1].astype("<f4").tobytes())
        for k in ("wq", "wk", "wv", "wo"):
            mat(f"l{l}.{k}")
        r = int(a.get("svd") or 0)
        for k in ("w1", "w2", "w3"):
            if r:
                mat(f"l{l}.{k}", f"l{l}.{k}.u")          # (out x r)
                mat(f"l{l}.{k}v", f"l{l}.{k}.v")         # (r x in)
            else:
                mat(f"l{l}.{k}")
        put(f"l{l}.k_scale", "f32", 32, n, 1, T[f"l{l}.k_scale"][1].astype("<f4").tobytes())
        if kb == 8:
            mask = np.ones(n, bool)                      # INT8 keys: every channel is an "INT8 channel"
        elif f"l{l}.k_outlier_mask" in T:
            mask = np.unpackbits(T[f"l{l}.k_outlier_mask"][1], count=n).astype(bool)   # np.packbits = big-endian bits
        else:
            mask = np.zeros(n, bool)
        oidx, i4 = np.flatnonzero(mask).astype("<u2"), np.flatnonzero(~mask).astype("<u2")
        put(f"l{l}.k_i4idx", "u16", 16, len(i4), 1, i4.tobytes())
        put(f"l{l}.k_oidx", "u16", 16, len(oidx), 1, oidx.tobytes())
        k4_row, v_row = (len(i4) + 1) // 2, (n // 2 if vb == 4 else n)
        layers.append(dict(live=1, heads=h, attn_bits=int(a["attn_bits"]), mlp_bits=int(a["mlp_bits"]), svd=r, n=n,
                           n_out=len(oidx), n_i4=len(i4), k4_row=k4_row, v_row=v_row))
        kvplan.append((l, [("sk", s * n * 2), ("sv", s * n * 2), ("k4", W * k4_row), ("k8", W * len(oidx)),
                           ("v", W * v_row), ("vs", W * h * 4)]))
        max_n, max_h, max_r = max(max_n, n), max(max_h, h), max(max_r, r)

    # ------------------------------------------------------------- arena: persistent region
    def al(x):
        return (x + 15) // 16 * 16
    po = 0
    persist = {"x": (0, dim * 4)}
    po = al(dim * 4)
    kv_bytes = 0
    for l, parts in kvplan:
        for nm, sz in parts:
            layers[l]["kv_" + nm] = po
            po += al(sz)
            kv_bytes += sz
    persist_bytes = po

    # ------------------------------------------------------------- arena: transient region (liveness plan)
    # op timeline of one decode step (layers repeat the same pattern, so one block + the head is enough):
    #  1 rmsnorm x->xb  2 act-quant xb  3 q,k,v = W xb  4 KV store  5 scores (q roped in place, keyt)
    #  6 softmax  7 values -> q (in place)  8 act-quant q, xb = wo q  9 x += xb (in place)
    # 10 rmsnorm x->xb  11 act-quant xb  12 tmp/tmp2 = Wv xb (SVD)  13 hb = W1 xb, hb2 = W3 xb
    # 14 hb = silu(hb) * hb2 (in place)  15 act-quant hb, xb = W2 hb (via tmp)  16 x += xb
    # 17 rmsnorm x->xb  18 act-quant xb, logits = E xb
    kmax = max(dim, hidden, max_n, max_r or 0)
    vals = [("xb", dim * 4, 1, 18), ("xq", kmax, 2, 18), ("xs", kmax // GS * 4, 2, 18),
            ("q", max_n * 4, 3, 8), ("k", max_n * 4, 3, 4), ("v", max_n * 4, 3, 4),
            ("att", max_h * cap * 4, 5, 7), ("keyt", max_n * 4, 5, 7),
            ("hb", hidden * 4, 13, 15), ("hb2", hidden * 4, 13, 14),
            ("tmp", max(max_r, 1) * 4, 12, 15), ("tmp2", max(max_r, 1) * 4, 12, 13),
            ("logits", V * 4, 18, 18)]
    offs, trans_bytes = plan_arena(vals)
    naive = sum(al(v[1]) for v in vals)
    buffers = [("x", 0, dim * 4)] + [(n, persist_bytes + offs[n], sz) for n, sz, _, _ in vals]
    arena_bytes = persist_bytes + trans_bytes

    # ------------------------------------------------------------- write
    n_layers = cfg.n_layers
    meta_bytes = HEADER_BYTES + 64 * n_layers + 32 * len(buffers) + 64 * len(tensors)
    weights_off = (meta_bytes + ALIGN - 1) // ALIGN * ALIGN
    file_bytes = weights_off + woff
    hdr = struct.pack(HEADER_FMT, b"SAJB", 1, dim, n_layers, cfg.n_heads, hd, hidden, V, cfg.max_seq_len, GS,
                      float(cfg.norm_eps), float(cfg.rope_theta), head_bits, kb, vb, s, W, cap, int(full),
                      len(tensors), len(buffers), arena_bytes, persist_bytes, kv_bytes, weights_off, woff, file_bytes,
                      n_live, max_n, max_h, max_r)
    out = bytearray(file_bytes)
    out[:len(hdr)] = hdr
    p = HEADER_BYTES
    for L in layers:
        f = [L.get(k, 0) for k in ("live", "heads", "attn_bits", "mlp_bits", "svd", "n", "n_out", "n_i4", "kv_sk", "kv_sv",
                                   "kv_k4", "kv_k8", "kv_v", "kv_vs", "k4_row", "v_row")]
        out[p:p + 64] = struct.pack(LAYER_FMT, *f)
        p += 64
    for name, o, sz in buffers:
        out[p:p + 32] = struct.pack(BUF_FMT, name.encode(), o, sz)
        p += 32
    for t in tensors:
        out[p:p + 64] = struct.pack(TENSOR_FMT, t[0].encode(), *t[1:])
        p += 64
    for o, data in blobs:
        out[weights_off + o: weights_off + o + len(data)] = data
    Path(path_out).write_bytes(bytes(out))

    # ------------------------------------------------------------- self-check of the repacking
    rng = np.random.default_rng(0)
    for name, (kind, v) in T.items():
        if kind != "q":
            continue
        b, q, sc = v
        rows, K = q.shape
        rb = K // GS * {8: 32, 4: 16, 3: 12}[b]
        packed = pack_runtime(q, b)
        for _ in range(3):
            r, g = int(rng.integers(rows)), int(rng.integers(K // GS))
            gb = {8: 32, 4: 16, 3: 12}[b]
            got = unpack_runtime_group(packed[r * rb + g * gb: r * rb + (g + 1) * gb], b)
            assert got == q[r, g * GS:(g + 1) * GS].tolist(), (name, r, g)

    weight_bytes = sum(len(d) for _, d in blobs)
    plan = dict(file=str(path_out), source=str(path_in), model=c["name"], scenario=H.get("scenario"),
                variant=H.get("variant"), allocation=H["allocation"], kv_scheme=kv, sinks=s, window=W, cap=cap,
                full_cache=full, head_bits=head_bits, file_bytes=file_bytes, weight_bytes=weight_bytes,
                arena_bytes=arena_bytes, persist_bytes=persist_bytes, kv_ring_bytes=kv_bytes,
                transient_bytes=trans_bytes, transient_naive_bytes=naive,
                buffers=[dict(name=n, offset=o, bytes=sz) for n, o, sz in buffers],
                layers=layers, n_live=n_live, max_n=max_n, max_h=max_h, max_r=max_r,
                shapes=[dict(name=t[0], bits=t[2], rows=t[3], cols=t[4]) for t in tensors if t[1] != KIND["u16"]])
    if plan_json:
        Path(plan_json).write_text(json.dumps(plan, indent=1, default=str))
    if verbose:
        print(f"{path_out}: {file_bytes} B (weights {weight_bytes} B), arena {arena_bytes} B = persistent "
              f"{persist_bytes} (KV ring {kv_bytes}) + transient {trans_bytes} (naive {naive})", flush=True)
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--remove-heads", default="")
    ap.add_argument("--drop-layers", default="")
    ap.add_argument("--json")
    a = ap.parse_args()
    build(a.inp, a.out, parse_head_spec(a.remove_heads), [int(x) for x in a.drop_layers.split(",") if x], a.json)


if __name__ == "__main__":
    main()
