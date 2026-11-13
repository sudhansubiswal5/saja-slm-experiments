"""Step 5 clustering validation (STEP5_CLUSTER_PLAN.md): export a Step 2 allocation to a runtime file (.sajb).

Runs inside the Kaggle notebook step5cluster.ipynb (needs NumPy and Step 2's step2_allocate: the HK3 asserts compare
with Evaluator.layer_mats). step5_export.py is imported for the unchanged pieces (INT packing, arena planner,
header / descriptor formats) and is not modified.

Per matrix of the allocation (the arithmetic of the Step 2 Evaluator):
    INT b      codes of step2_allocate.quantize (group 32, RTN, s = max|w|/qmax, s == 0 -> 1); fp32 scales (kind q),
               or fp16 scales (kind qh): s16 = float16(s), codes against s16 (the fp16 simulation is quantize16 below)
    k-means k  step2_allocate.assign_nearest with the Step 1 codebook; sorted float32 codebook (kind c)
    FP32       as stored
    heads      the Step 2 `heads_removed` rows of wq/wk/wv and the matching 32-column group of wo are removed
               (Step 2 zeroes them; head_dim = group size, so the other rows / groups quantize identically)
    SVD r      U*S and V^T of Evaluator._svd, each factor quantized on its own (Step 2: quantize(us) @ quantize(vt))
    drop       block not written (live = 0)
KV: kv=None -> FP32 full cache (cap = max_seq_len), the PPL artifacts (Step 2 simulates weights only);
    kv=dict(scheme, k_scales) -> a Step 3 scheme exactly as step4_assemble.write_artifact + step5_export.build_HT.

HK3 asserts (every export): dequantized weights == Evaluator.layer_mats / the head of Evaluator.apply (max |d| = 0);
per-matrix bytes == the Step 2 storage model; payload + 28 == the run JSON's storage_bytes. The rest of the file
(header, descriptors, 64-B alignment, RoPE tables, KV index tables) is reported as metadata_bytes.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

import step2_allocate as A          # quantize, assign_nearest, Evaluator, ATTN, MLP, HEADER_BYTES (Step 2, unchanged)
import step5_export as X            # pack_runtime, unpack_runtime_group, plan_arena, formats (Step 5, unchanged)
from llama_config import rope_tables

GS = 32
KIND = {"f32": 0, "q": 1, "u16": 2, "c": 3, "qh": 4}
IDX_BITS = {16: 4, 8: 3}


# ============================================================================== quantizers (Step 2 arithmetic)
def quantize_codes(w, bits, fp16=False):
    """(codes int8 (rows, K), scales float32 (rows, K/32)) of step2_allocate.quantize; fp16: scale rounded first."""
    qmax = 2 ** (bits - 1) - 1
    wg = w.reshape(w.shape[0], -1, GS)
    s = np.abs(wg).max(-1, keepdims=True) / qmax
    s[s == 0] = 1.0
    if fp16:
        s = s.astype(np.float16).astype(np.float32)
        s[s == 0] = 1.0                                   # fp16 underflow: same rule as a zero group
    q = np.clip(np.round(wg / s), -qmax, qmax)
    return q.astype(np.int8).reshape(w.shape), s.reshape(w.shape[0], -1).astype(np.float32)


def deq(q, s):
    return (q.reshape(q.shape[0], -1, GS).astype(np.float32) * s[..., None]).reshape(q.shape).astype(np.float32)


def quantize16(w, bits, g=GS):
    """sim-fp16: drop-in replacement of step2_allocate.quantize with float16 scales (patched in for P2)."""
    assert g == GS
    return deq(*quantize_codes(w, bits, fp16=True))


# ============================================================================== clustered index layouts
def pack_idx(idx, bits):
    """k16: INT4 nibble layout unsigned (byte i = idx i | idx i+16 << 4); k8: INT3 planes with u = idx."""
    rows, K = idx.shape
    g = idx.astype(np.int32).reshape(rows, K // GS, GS)
    assert g.min() >= 0 and g.max() < (1 << bits)
    if bits == 4:
        out = (g[..., :16] | (g[..., 16:] << 4)).astype(np.uint8)
    else:
        u4 = g.reshape(rows, K // GS, 4, 8)
        L = sum(((u4[..., m, :] & 3) << (2 * m)) for m in range(4)).astype(np.uint8)
        u8 = g.reshape(rows, K // GS, 8, 4)
        Hb = sum((((u8[..., m, :] >> 2) & 1) << m) for m in range(8)).astype(np.uint8)
        out = np.concatenate([L, Hb], -1)
    return np.ascontiguousarray(out).tobytes()


def unpack_idx_group(p, bits):
    """Python mirror of unpack_idx_scalar (runtime/kernels_scalar.c)."""
    p = list(p)
    if bits == 4:
        return [x & 15 for x in p] + [x >> 4 for x in p]
    return [((p[j & 7] >> (2 * (j >> 3))) & 3) | (((p[8 + (j & 3)] >> (j >> 2)) & 1) << 2) for j in range(GS)]


# ============================================================================== allocation -> Evaluator options
def opt_value(v):
    return None if v in ("", None) else int(v)


def opts_from_layers(layers, cfg, order):
    """The Step 2 JSON `layers` (describe()) back to the option dicts Evaluator.apply / layer_mats read."""
    out, H = [], cfg.n_heads
    for a in layers:                              # pre-clustering JSONs (published Step 3) have no *_k keys: 0
        l = int(a["layer"])
        if l < 0:
            out.append(dict(layer=-1, name=a["name"], head_bits=opt_value(a["head_bits"]), head_k=int(a.get("head_k") or 0)))
        elif a.get("drop"):
            out.append(dict(layer=l, name="drop", drop=True, attn_k=0, mlp_k=0, n_cluster=0))
        else:
            h = int(a["heads"])
            if "heads_removed" in a:
                rm = sorted(int(j) for j in a["heads_removed"])
                assert rm == sorted(int(j) for j in order[l][:H - h]), f"layer {l}: heads_removed {rm} != Step 1 order"
            out.append(dict(layer=l, name=a["name"], drop=False, heads=h, attn_bits=opt_value(a["attn_bits"]),
                            attn_k=int(a.get("attn_k") or 0), mlp_bits=opt_value(a["mlp_bits"]), mlp_k=int(a.get("mlp_k") or 0),
                            svd=int(a.get("svd") or 0)))
    return out


def clustered_units(opts):
    u = []
    for o in opts:
        if o["layer"] < 0:
            if o.get("head_k"):
                u.append(f"head k{o['head_k']}")
        elif not o.get("drop"):
            if o.get("attn_k"):
                u.append(f"L{o['layer']} attn k{o['attn_k']}")
            if o.get("mlp_k"):
                u.append(f"L{o['layer']} mlp k{o['mlp_k']}")
    return u


# ============================================================================== export
def build(E, rec, method, path_out, *, fp16_scales=False, kv=None, plan_json=None, check=True):
    """E: step2_allocate.Evaluator of the model (its quantize may be patched to quantize16 for fp16 scales).
    rec: the Step 2 run JSON (one scenario); method: 'ilp_refined' / 'ilp_refined_both' (or a Step 3 allocation
    passed as rec={'methods': {method: {'layers': ..., 'storage_bytes': ...}}})."""
    cfg = E.cfg
    d, hd, hid, V, H = cfg.dim, cfg.head_dim, cfg.hidden_dim, cfg.vocab_size, cfg.n_heads
    m = rec["methods"][method]
    opts = opts_from_layers(m["layers"], cfg, E.order)
    sb = 2 if fp16_scales else 4
    if kv is None:
        full, s, W, kb, vb = True, 0, cfg.max_seq_len, 32, 32
    else:
        sc = kv["scheme"]
        full = not sc.get("window")
        s = 0 if full else int(sc["sinks"])
        W = cfg.max_seq_len if full else int(sc["window"])
        kb, vb = int(sc["k_bits"]), int(sc["v_bits"])
        assert kb in (4, 8) and vb in (4, 8) and sc["k_mode"] == "channel", sc
    cap = s + W

    tensors, blobs, woff = [], [], 0
    nbytes = {"payload": 0}
    hk3 = {"max_abs_diff": 0.0, "matrices": 0, "bytes_ok": True, "per_matrix": []}

    def put(name, kind, bits, rows, cols, data: bytes, scales: bytes = b""):
        nonlocal woff
        o = woff
        blobs.append((o, data))
        woff = (woff + len(data) + X.ALIGN - 1) // X.ALIGN * X.ALIGN
        so = 0
        if scales:
            so = woff
            blobs.append((so, scales))
            woff = (woff + len(scales) + X.ALIGN - 1) // X.ALIGN * X.ALIGN
        tensors.append((name, KIND[kind], bits, rows, cols, o, so))

    def emit(name, w, fmt, ckey=None):
        """Write one matrix; returns its dequantized value. fmt = ('f32',) | ('q', bits) | ('c', k)."""
        rows, K = w.shape
        n = rows * K
        if fmt[0] == "f32":
            data = np.ascontiguousarray(w, "<f4").tobytes()
            put(name, "f32", 32, rows, K, data)
            want, got, dq = n * 4, len(data), w.astype(np.float32)
        elif fmt[0] == "q":
            b = fmt[1]
            q, sc_ = quantize_codes(w, b, fp16=fp16_scales)
            codes = X.pack_runtime(q, b)
            scb = (sc_.astype("<f2") if fp16_scales else sc_.astype("<f4")).tobytes()
            put(name, "qh" if fp16_scales else "q", b, rows, K, codes, scb)
            want, got, dq = n * b // 8 + n // GS * sb, len(codes) + len(scb), deq(q, sc_)
            gbytes = {8: 32, 4: 16, 3: 12}[b]                 # packing self-check on a few groups
            rng = np.random.default_rng(len(tensors))
            for _ in range(3):
                r_, g_ = int(rng.integers(rows)), int(rng.integers(K // GS))
                rb = K // GS * gbytes
                assert X.unpack_runtime_group(codes[r_ * rb + g_ * gbytes: r_ * rb + (g_ + 1) * gbytes], b) == \
                    q[r_, g_ * GS:(g_ + 1) * GS].tolist(), (name, r_, g_)
        else:
            k = fmt[1]
            b = IDX_BITS[k]
            idx, cb = A.assign_nearest(w, ckey)
            codes = pack_idx(idx, b)
            cbb = np.ascontiguousarray(cb, "<f4").tobytes()
            assert len(cb) == k and np.all(np.diff(cb) >= 0)
            put(name, "c", b, rows, K, codes, cbb)
            want, got, dq = n * b // 8 + 4 * k, len(codes) + len(cbb), cb[idx].astype(np.float32)
            gbytes = {4: 16, 3: 12}[b]
            rng = np.random.default_rng(len(tensors))
            for _ in range(3):
                r_, g_ = int(rng.integers(rows)), int(rng.integers(K // GS))
                rb = K // GS * gbytes
                assert unpack_idx_group(codes[r_ * rb + g_ * gbytes: r_ * rb + (g_ + 1) * gbytes], b) == \
                    idx[r_, g_ * GS:(g_ + 1) * GS].tolist(), (name, r_, g_)
        nbytes["payload"] += got
        ok = got == want
        hk3["bytes_ok"] &= ok
        hk3["per_matrix"].append(dict(name=name, fmt="/".join(map(str, fmt)), rows=rows, cols=K, bytes=got,
                                      step2_model_bytes=want, ok=ok))
        assert ok, f"{name}: {got} B != Step 2 storage model {want} B"
        return dq

    def same(a, b, what):
        diff = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.size else 0.0
        hk3["max_abs_diff"] = max(hk3["max_abs_diff"], diff)
        hk3["matrices"] += 1
        if check:
            assert a.shape == b.shape and np.array_equal(a, b), f"HK3 {what}: max |d| = {diff}"

    def cbkey(l, mat, k):
        E.clustered(l, mat, k)                         # loads E._cb (Step 1 codebooks.npz) and caches cb[idx]
        return E._cb[f"k{k}/{mat}" + ("" if l < 0 else f".{l}")]

    # ------------------------------------------------------------- tied embedding / classifier
    ho = opts[0]
    assert ho["layer"] == -1
    e = E.w["tok_embeddings"]
    if ho["head_k"]:
        dq = emit("tok_embeddings", e, ("c", ho["head_k"]), cbkey(-1, "tok_embeddings", ho["head_k"]))
        same(dq, E.clustered(-1, "tok_embeddings", ho["head_k"]), "head")
        head_bits = IDX_BITS[ho["head_k"]]
    elif ho["head_bits"] == 32:
        dq = emit("tok_embeddings", e, ("f32",))
        head_bits = 32
    else:
        dq = emit("tok_embeddings", e, ("q", ho["head_bits"]))
        same(dq, A.quantize(e, ho["head_bits"]), "head")
        head_bits = ho["head_bits"]
    put("norm", "f32", 32, d, 1, E.w["norm"].astype("<f4").tobytes())
    nbytes["payload"] += 4 * d
    cos, sin = rope_tables(cfg, cap)
    put("rope_cos", "f32", 32, cap, hd // 2, cos.astype("<f4").tobytes())
    put("rope_sin", "f32", 32, cap, hd // 2, sin.astype("<f4").tobytes())

    # ------------------------------------------------------------- blocks
    layers, kvplan, max_n, max_h, max_r, n_live = [], [], 0, 0, 0, 0
    for o in opts[1:]:
        l = o["layer"]
        if o.get("drop"):
            layers.append(dict(live=0))
            ref = E.layer_mats(o)
            assert all(not v.any() for v in ref.values())
            continue
        n_live += 1
        ref = E.layer_mats(o)
        kept = [j for j in range(H) if j not in E.order[l][:H - o["heads"]]]
        h, n = len(kept), len(kept) * hd
        ch = np.concatenate([np.arange(j * hd, (j + 1) * hd) for j in kept])
        for k in ("attention_norm", "ffn_norm"):
            put(f"l{l}.{k}", "f32", 32, d, 1, E.w[k][l].astype("<f4").tobytes())
            nbytes["payload"] += 4 * d
        for k in A.ATTN:
            w = E.w[k][l]
            wc = w[ch] if k != "wo" else w[:, ch]
            if o.get("attn_k"):
                assert h == H
                fmt, key = ("c", o["attn_k"]), cbkey(l, k, o["attn_k"])
            else:
                fmt, key = (("f32",) if o["attn_bits"] == 32 else ("q", o["attn_bits"])), None
            dq = emit(f"l{l}.{k}", wc, fmt, key)
            full_ = np.zeros_like(w)
            if k == "wo":
                full_[:, ch] = dq
            else:
                full_[ch] = dq
            same(full_, ref[k], f"l{l}.{k}")
        r = int(o.get("svd") or 0)
        for k in A.MLP:
            w = E.w[k][l]
            if o.get("mlp_k"):
                dq = emit(f"l{l}.{k}", w, ("c", o["mlp_k"]), cbkey(l, k, o["mlp_k"]))
                same(dq, ref[k], f"l{l}.{k}")
            elif r:
                us, vt = E._svd(l, k, r)
                b = o["mlp_bits"]
                fmt = ("f32",) if b == 32 else ("q", b)
                du = emit(f"l{l}.{k}", us, fmt)          # (out x r)
                dv = emit(f"l{l}.{k}v", vt, fmt)         # (r x in)
                same(du @ dv, ref[k], f"l{l}.{k} (svd)")
            else:
                b = o["mlp_bits"]
                dq = emit(f"l{l}.{k}", w, ("f32",) if b == 32 else ("q", b))
                same(dq, ref[k], f"l{l}.{k}")
        attn_bits = IDX_BITS[o["attn_k"]] if o.get("attn_k") else int(o["attn_bits"])
        mlp_bits = IDX_BITS[o["mlp_k"]] if o.get("mlp_k") else int(o["mlp_bits"])
        if kb == 32:                                   # FP32 full cache: keys + values, no scale / index tables
            layers.append(dict(live=1, heads=h, attn_bits=attn_bits, mlp_bits=mlp_bits, svd=r, n=n,
                               n_out=0, n_i4=0, k4_row=n * 4, v_row=n * 4))
            kvplan.append((l, [("k4", W * n * 4), ("v", W * n * 4)]))
        else:                                          # Step 3 scheme (step4_assemble.write_artifact layout)
            ks = np.asarray(kv["k_scales"]["scale"][l], np.float32)[ch]
            km = np.asarray(kv["k_scales"]["qmax"][l], np.float32)[ch] > 7
            put(f"l{l}.k_scale", "f32", 32, n, 1, ks.astype("<f4").tobytes())
            mask = np.ones(n, bool) if kb == 8 else km
            oidx, i4 = np.flatnonzero(mask).astype("<u2"), np.flatnonzero(~mask).astype("<u2")
            put(f"l{l}.k_i4idx", "u16", 16, len(i4), 1, i4.tobytes())
            put(f"l{l}.k_oidx", "u16", 16, len(oidx), 1, oidx.tobytes())
            k4_row, v_row = (len(i4) + 1) // 2, (n // 2 if vb == 4 else n)
            layers.append(dict(live=1, heads=h, attn_bits=attn_bits, mlp_bits=mlp_bits, svd=r, n=n,
                               n_out=len(oidx), n_i4=len(i4), k4_row=k4_row, v_row=v_row))
            kvplan.append((l, [("sk", s * n * 2), ("sv", s * n * 2), ("k4", W * k4_row), ("k8", W * len(oidx)),
                               ("v", W * v_row), ("vs", W * h * 4)]))
        max_n, max_h, max_r = max(max_n, n), max(max_h, h), max(max_r, r)

    # ------------------------------------------------------------- HK3 total (Step 2 storage model)
    st2 = int(m["storage_bytes"])
    hk3["payload_bytes"] = nbytes["payload"]
    hk3["step2_storage_bytes"] = st2
    hk3["payload_plus_header_equals_step2"] = nbytes["payload"] + A.HEADER_BYTES == st2
    assert hk3["payload_plus_header_equals_step2"], f"payload {nbytes['payload']} + 28 != Step 2 storage {st2}"

    # ------------------------------------------------------------- arena (same planner and timeline as step5_export)
    def al(x):
        return (x + 15) // 16 * 16
    po = al(d * 4)
    kv_bytes = 0
    for l, parts in kvplan:
        for nm, sz in parts:
            layers[l]["kv_" + nm] = po
            po += al(sz)
            kv_bytes += sz
    persist_bytes = po
    kmax = max(d, hid, max_n, max_r or 0)
    vals = [("xb", d * 4, 1, 18), ("xq", kmax, 2, 18), ("xs", kmax // GS * 4, 2, 18),
            ("q", max_n * 4, 3, 8), ("k", max_n * 4, 3, 4), ("v", max_n * 4, 3, 4),
            ("att", max_h * cap * 4, 5, 7), ("keyt", max_n * 4, 5, 7),
            ("hb", hid * 4, 13, 15), ("hb2", hid * 4, 13, 14),
            ("tmp", max(max_r, 1) * 4, 12, 15), ("tmp2", max(max_r, 1) * 4, 12, 13),
            ("logits", V * 4, 18, 18)]
    offs, trans_bytes = X.plan_arena(vals)
    naive = sum(al(v[1]) for v in vals)
    buffers = [("x", 0, d * 4)] + [(nm, persist_bytes + offs[nm], sz) for nm, sz, _, _ in vals]
    arena_bytes = persist_bytes + trans_bytes

    # ------------------------------------------------------------- write (version 2 only when an addition is used)
    v2 = kb == 32 or any(t[1] in (KIND["c"], KIND["qh"]) for t in tensors)
    n_layers = cfg.n_layers
    meta = X.HEADER_BYTES + 64 * n_layers + 32 * len(buffers) + 64 * len(tensors)
    weights_off = (meta + X.ALIGN - 1) // X.ALIGN * X.ALIGN
    file_bytes = weights_off + woff
    hdr = struct.pack(X.HEADER_FMT, b"SAJB", 2 if v2 else 1, d, n_layers, H, hd, hid, V, cfg.max_seq_len, GS,
                      float(cfg.norm_eps), float(cfg.rope_theta), head_bits, kb, vb, s, W, cap, int(full),
                      len(tensors), len(buffers), arena_bytes, persist_bytes, kv_bytes, weights_off, woff, file_bytes,
                      n_live, max_n, max_h, max_r)
    out = bytearray(file_bytes)
    out[:len(hdr)] = hdr
    p = X.HEADER_BYTES
    for L in layers:
        f = [L.get(k, 0) for k in ("live", "heads", "attn_bits", "mlp_bits", "svd", "n", "n_out", "n_i4", "kv_sk",
                                   "kv_sv", "kv_k4", "kv_k8", "kv_v", "kv_vs", "k4_row", "v_row")]
        out[p:p + 64] = struct.pack(X.LAYER_FMT, *f)
        p += 64
    for nm, o_, sz in buffers:
        out[p:p + 32] = struct.pack(X.BUF_FMT, nm.encode(), o_, sz)
        p += 32
    for t in tensors:
        out[p:p + 64] = struct.pack(X.TENSOR_FMT, t[0].encode(), *t[1:])
        p += 64
    for o_, data in blobs:
        out[weights_off + o_: weights_off + o_ + len(data)] = data
    Path(path_out).write_bytes(bytes(out))

    plan = dict(file=str(path_out), model=cfg.name, method=method, version=2 if v2 else 1, scale_bytes=sb,
                kv="fp32_full" if kb == 32 else kv["scheme"]["name"], sinks=s, window=W, cap=cap, full_cache=full,
                head_bits=head_bits, file_bytes=file_bytes, weight_region_bytes=woff,
                payload_bytes=nbytes["payload"], step2_storage_bytes=st2,
                metadata_bytes=file_bytes - nbytes["payload"], arena_bytes=arena_bytes, persist_bytes=persist_bytes,
                kv_bytes=kv_bytes, transient_bytes=trans_bytes, transient_naive_bytes=naive,
                clustered_units=clustered_units(opts), n_live=n_live, max_n=max_n, max_h=max_h, max_r=max_r,
                layers=layers, hk3={k: v for k, v in hk3.items() if k != "per_matrix"}, matrices=hk3["per_matrix"],
                tensors=[dict(name=t[0], kind=[k for k, v in KIND.items() if v == t[1]][0], bits=t[2], rows=t[3], cols=t[4])
                         for t in tensors])
    if plan_json:
        Path(plan_json).write_text(json.dumps(plan, indent=1, default=str))
    return plan
