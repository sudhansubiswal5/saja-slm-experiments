"""Step 4 - compressed model assembly (13) and optional knowledge-distillation recovery (14).

13. Assembly. For every chosen allocation (the ESP32-S3 allocation + KV scheme selected in Step 3, and the
    Step 2 sweep / Raspberry Pi allocations) the compressions are applied for real and written to one packed
    file per model (.saja):
      quantize      group-wise symmetric INT8 / INT4 / INT3 codes, bit-packed, one FP32 scale per 32 weights
                    (the Step 2 quantizer, so the file reproduces exactly what Steps 2-3 evaluated)
      SVD           the MLP matrices of a layer with rank r are stored as two factors U*S (out x r), V^T (r x in)
      heads         removed heads are cut out of wq / wk / wv (rows) and wo (columns): smaller matrices
      blocks        dropped blocks are not stored at all
      KV scheme     the KV-cache scheme + its static per-channel key scales and INT8-outlier bitmask (calibrated
                    on the assembled weights) are stored with the model
    Checks per file:
      a. bytes in the file vs the Step 2 storage model (weights + scales + norms)
      b. file -> weights round trip is exact; held-out PPL from the file = the simulated PPL of Steps 2-3
      c. a NumPy decoder runs the file directly (compact matrices, SVD factors, skipped blocks) with a real packed
         ring-buffer KV cache: logits vs the TensorFlow simulation, measured cache bytes vs the Step 3 formula

14. KD recovery (reported separately from the training-free results). Student = the assembled model, trained
    through fake quantization (straight-through) with its removed heads / dropped blocks / SVD ranks and KV rules
    kept fixed; teacher = the FP32 SLM; loss = KL(teacher || student) on TinyStories train windows. Checkpoints
    are re-quantized, key scales re-calibrated, and the lowest calibration-PPL checkpoint is kept (step 0 =
    training-free included). Held-out PPL is reported, never used for selection.

Usage:
    python step4_assemble.py --models tinystories-1m tinystories-3m
    python step4_assemble.py --report
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

import step4_config as C
import step3_kv as S3
from llama_config import rope_tables
from step2_allocate import quantize as step2_quantize

C0, KV = C.C0, C.KV
FP32 = KV("fp32")
ATTN = ("wq", "wk", "wv", "wo")
MLP = ("w1", "w2", "w3")
BLOCK = ("attention_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w1", "w2", "w3")
KB = 1024.0
STEP2_HEADER_BYTES = 28


def jdump(obj):
    return json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ============================================================================== allocations to assemble
def load_configs(name):
    s3 = json.loads((C.STEP3_RESULTS / name / "kv_for_step4_esp32s3.json").read_text())
    kv_esp = KV(**s3["scheme"])
    out = [dict(config="esp32s3", source="Step 3 kv_for_step4_esp32s3.json", kv=kv_esp, layers=s3["allocation"],
                ref=dict(val_ppl_with_kv=s3["val_ppl"], storage_bytes=s3["storage_bytes"], kv_bytes=s3["kv_bytes"],
                         ram_bytes=s3["ram_bytes"]),
                ref_k_scales=s3.get("k_scales"))]
    for sc, kvsel in C.STEP2_CONFIGS:
        rec = json.loads((C.STEP2_RESULTS / name / f"{sc}.json").read_text())
        m = rec["methods"].get("ilp_refined")
        if not m:
            print(f"!! {name} {sc}: no refined allocation in Step 2, skipped", flush=True)
            continue
        out.append(dict(config=sc, source=f"Step 2 {sc}.json (ilp_refined)", kv=C.RPI_KV if kvsel == "rpi" else kv_esp,
                        layers=m["layers"], ref=dict(val_ppl_weights_only=m["val_ppl"], storage_bytes=m["storage_bytes"],
                                                     latency_ms=m["latency_ms"])))
    return out


def parse_alloc(layers, cfg):
    by = {int(x["layer"]): x for x in layers}
    A = dict(head_bits=int(by[-1]["head_bits"]), layers=[], names=[by[l]["name"] for l in range(-1, cfg.n_layers)])
    for l in range(cfg.n_layers):
        x = by[l]
        if x["drop"]:
            A["layers"].append(dict(drop=True))
            continue
        removed = set(int(j) for j in x.get("heads_removed", []))
        kept = [j for j in range(cfg.n_heads) if j not in removed]
        assert len(kept) == int(x["heads"]), (l, x)
        A["layers"].append(dict(drop=False, attn_bits=int(x["attn_bits"]), mlp_bits=int(x["mlp_bits"]),
                                svd=int(x["svd"] or 0), kept=kept))
    return A


def channels(kept, hd):
    return np.concatenate([np.arange(j * hd, (j + 1) * hd) for j in kept])


# ============================================================================== weights (full layout, Step 2 math)
def master_params(w, A, cfg):
    """FP32 parameters of the assembled model before quantization: removed heads zeroed, SVD factors computed."""
    hd = cfg.head_dim
    P = dict(tok_embeddings=w["tok_embeddings"].copy(), norm=w["norm"].copy(), layers=[])
    for l, a in enumerate(A["layers"]):
        if a["drop"]:
            P["layers"].append(None)
            continue
        p = {k: w[k][l].copy() for k in ("attention_norm", "ffn_norm", *ATTN)}
        for j in range(cfg.n_heads):
            if j not in a["kept"]:
                sl = slice(j * hd, (j + 1) * hd)
                p["wq"][sl] = p["wk"][sl] = p["wv"][sl] = 0.0
                p["wo"][:, sl] = 0.0
        for k in MLP:
            if a["svd"]:
                r = a["svd"]
                u, s, vt = np.linalg.svd(w[k][l].astype(np.float64), full_matrices=False)  # as Step 2
                p[k + "_u"], p[k + "_v"] = (u[:, :r] * s[:r]).astype(np.float32), vt[:r].astype(np.float32)
            else:
                p[k] = w[k][l].copy()
        P["layers"].append(p)
    return P


def qz(x, bits):
    return x if bits == 32 else step2_quantize(x, bits)


def dense_weights(P, A, cfg, w0):
    """Full-layout dequantized weights (what Steps 2-3 simulated); a dropped block = zero matrices."""
    d = {"tok_embeddings": qz(P["tok_embeddings"], A["head_bits"]), "norm": P["norm"]}
    for k in BLOCK:
        d[k] = np.zeros_like(w0[k])
    for l, (a, p) in enumerate(zip(A["layers"], P["layers"])):
        if a["drop"]:
            d["attention_norm"][l] = d["ffn_norm"][l] = 1.0
            continue
        d["attention_norm"][l], d["ffn_norm"][l] = p["attention_norm"], p["ffn_norm"]
        for k in ATTN:
            d[k][l] = qz(p[k], a["attn_bits"])
        for k in MLP:
            b = a["mlp_bits"]
            d[k][l] = (qz(p[k + "_u"], b) @ qz(p[k + "_v"], b)) if a["svd"] else qz(p[k], b)
    return d


# ============================================================================== packed file (.saja)
def quant_codes(w, bits):
    """Integer codes + FP32 group scales; dequantization reproduces step2_allocate.quantize bit for bit."""
    qmax = 2 ** (bits - 1) - 1
    wg = w.reshape(w.shape[0], -1, C.GS)
    s = np.abs(wg).max(-1, keepdims=True) / qmax
    s[s == 0] = 1.0
    q = np.clip(np.round(wg / s), -qmax, qmax)
    return q.astype(np.int32).reshape(w.shape), s.reshape(w.shape[0], -1).astype(np.float32)


def dequant(q, s):
    return (q.reshape(q.shape[0], -1, C.GS).astype(np.float32) * s[..., None]).reshape(q.shape).astype(np.float32)


def pack_bits(u, bits):
    """Unsigned codes (< 2^bits) -> bitstream, `bits` bits per code, little-endian bit order."""
    if bits == 8:
        return u.astype(np.uint8).tobytes()
    b = ((u.reshape(-1, 1) >> np.arange(bits)) & 1).astype(np.uint8)
    return np.packbits(b.reshape(-1), bitorder="little").tobytes()


def unpack_bits(buf, n, bits):
    if bits == 8:
        return np.frombuffer(buf, np.uint8, n).astype(np.int32)
    b = np.unpackbits(np.frombuffer(buf, np.uint8), count=n * bits, bitorder="little").reshape(n, bits)
    return b.astype(np.int32) @ (1 << np.arange(bits))


def f32(a):
    return np.ascontiguousarray(a, "<f4").tobytes()


def write_artifact(path, cfg, A, P, kv, k_scale, k_qmax, meta):
    blobs, tensors, cats, off = [], [], {}, 0
    hd = cfg.head_dim

    def put(name, buf, cat, **e):
        nonlocal off
        tensors.append(dict(name=name, offset=off, nbytes=len(buf), **e))
        blobs.append(buf)
        off += len(buf)
        cats[cat] = cats.get(cat, 0) + len(buf)

    def mat(name, w, bits):
        if bits == 32:
            return put(name, f32(w), "weights", kind="f32", shape=list(w.shape))
        q, s = quant_codes(w, bits)
        codes = pack_bits((q + 2 ** (bits - 1) - 1).reshape(-1), bits)
        put(name, codes + f32(s), "weights", kind="q", bits=bits, shape=list(w.shape), codes_nbytes=len(codes))

    mat("tok_embeddings", P["tok_embeddings"], A["head_bits"])
    put("norm", f32(P["norm"]), "norms", kind="f32", shape=[cfg.dim])
    has_k = k_scale is not None
    for l, (a, p) in enumerate(zip(A["layers"], P["layers"])):
        if a["drop"]:
            continue
        ch = channels(a["kept"], hd)
        for k in ("attention_norm", "ffn_norm"):
            put(f"l{l}.{k}", f32(p[k]), "norms", kind="f32", shape=[cfg.dim])
        for k in ("wq", "wk", "wv"):
            mat(f"l{l}.{k}", p[k][ch], a["attn_bits"])
        mat(f"l{l}.wo", p["wo"][:, ch], a["attn_bits"])
        for k in MLP:
            if a["svd"]:
                mat(f"l{l}.{k}.u", p[k + "_u"], a["mlp_bits"])
                mat(f"l{l}.{k}.v", p[k + "_v"], a["mlp_bits"])
            else:
                mat(f"l{l}.{k}", p[k], a["mlp_bits"])
        if has_k:
            put(f"l{l}.k_scale", f32(k_scale[l][ch]), "kv_params", kind="f32", shape=[len(ch)])
            if kv.k_out_frac > 0:
                put(f"l{l}.k_outlier_mask", np.packbits(k_qmax[l][ch] > 7).tobytes(), "kv_params", kind="u8",
                    shape=[math.ceil(len(ch) / 8)])
    alloc = dict(head_bits=A["head_bits"], layers=A["layers"], names=A["names"])
    header = dict(format="SAJA packed decoder SLM", version=C.ARTIFACT_VERSION, config=cfg.to_dict(),
                  group_size=C.GS, allocation=alloc, kv_scheme=asdict(kv), bytes=cats, tensors=tensors, **meta)
    hb = json.dumps(header, default=lambda o: o.item() if hasattr(o, "item") else str(o)).encode()
    with open(path, "wb") as f:
        f.write(C.ARTIFACT_MAGIC + struct.pack("<II", C.ARTIFACT_VERSION, len(hb)) + hb)
        for b in blobs:
            f.write(b)
    return dict(file_bytes=Path(path).stat().st_size, header_bytes=12 + len(hb), payload_bytes=off, **cats)


def read_artifact(path):
    raw = Path(path).read_bytes()
    assert raw[:4] == C.ARTIFACT_MAGIC, "not a .saja file"
    _, hl = struct.unpack("<II", raw[4:12])
    H = json.loads(raw[12:12 + hl])
    base, T = 12 + hl, {}
    for e in H["tensors"]:
        buf = raw[base + e["offset"]: base + e["offset"] + e["nbytes"]]
        if e["kind"] == "f32":
            T[e["name"]] = np.frombuffer(buf, "<f4").reshape(e["shape"]).copy()
        elif e["kind"] == "u8":
            T[e["name"]] = np.frombuffer(buf, np.uint8).copy()
        else:
            shape, b = e["shape"], e["bits"]
            q = unpack_bits(buf[:e["codes_nbytes"]], int(np.prod(shape)), b) - (2 ** (b - 1) - 1)
            s = np.frombuffer(buf[e["codes_nbytes"]:], "<f4").reshape(shape[0], -1)
            T[e["name"]] = dequant(q.reshape(shape), s)
    return H, T


def file_to_dense(H, T, cfg, w0):
    """Expand a file back to the full layout (zeros for removed heads / dropped blocks) + full key scales."""
    hd, L, n = cfg.head_dim, cfg.n_layers, cfg.kv_dim
    d = {"tok_embeddings": T["tok_embeddings"], "norm": T["norm"]}
    for k in BLOCK:
        d[k] = np.zeros_like(w0[k])
    ks, kq = np.ones((L, n), np.float32), np.full((L, n), 7.0, np.float32)
    kv = KV(**H["kv_scheme"])
    if kv.k_bits < 32:
        kq[:] = 2.0 ** (kv.k_bits - 1) - 1
    for l, a in enumerate(H["allocation"]["layers"]):
        if a["drop"]:
            d["attention_norm"][l] = d["ffn_norm"][l] = 1.0
            continue
        ch = channels(a["kept"], hd)
        d["attention_norm"][l], d["ffn_norm"][l] = T[f"l{l}.attention_norm"], T[f"l{l}.ffn_norm"]
        for k in ("wq", "wk", "wv"):
            d[k][l][ch] = T[f"l{l}.{k}"]
        d["wo"][l][:, ch] = T[f"l{l}.wo"]
        for k in MLP:
            d[k][l] = (T[f"l{l}.{k}.u"] @ T[f"l{l}.{k}.v"]) if a["svd"] else T[f"l{l}.{k}"]
        if f"l{l}.k_scale" in T:
            ks[l][ch] = T[f"l{l}.k_scale"]
        if f"l{l}.k_outlier_mask" in T:
            m = np.unpackbits(T[f"l{l}.k_outlier_mask"], count=len(ch)).astype(bool)
            kq[l][ch[m]] = 127.0
    return d, ks, kq


# ============================================================================== NumPy decoder on the packed file
class CompactDecoder(S3.RefDecoder):
    """Runs a .saja file token by token: per-layer head counts, SVD factors as two matmuls, dropped blocks
    skipped, and Step 3's real packed cache (FP16 sinks, INT4 key nibbles + INT8 outlier channels with static
    scales, INT4 / INT8 values with per-(token, head) scales, ring buffer of W slots), sized per layer."""

    def __init__(self, H, T, cfg, kv):  # noqa: D107 (RefDecoder.__init__ is replaced)
        assert kv.window and kv.sinks and kv.k_mode == "channel" and kv.k_bits == 4 and kv.v_bits in (4, 8)
        self.c, self.kv = cfg, kv
        hd, s, W = cfg.head_dim, kv.sinks, kv.window
        self.cos, self.sin = rope_tables(cfg, s + W)
        self.emb, self.norm = T["tok_embeddings"], T["norm"]
        self.layers = []
        for l, a in enumerate(H["allocation"]["layers"]):
            if a["drop"]:
                self.layers.append(None)
                continue
            h = len(a["kept"])
            n = h * hd
            g = lambda k, l=l: T[f"l{l}.{k}"]  # noqa: E731
            mbits = T.get(f"l{l}.k_outlier_mask")
            mask = np.unpackbits(mbits, count=n).astype(bool) if mbits is not None else np.zeros(n, bool)
            o, i4 = np.flatnonzero(mask), np.flatnonzero(~mask)
            d = dict(h=h, o=o, i4=i4, scale=g("k_scale"), attention_norm=g("attention_norm"), ffn_norm=g("ffn_norm"),
                     wq=g("wq"), wk=g("wk"), wv=g("wv"), wo=g("wo"),
                     mlp={k: (g(k + ".u"), g(k + ".v")) if a["svd"] else (g(k), None) for k in MLP},
                     sk=np.zeros((s, n), np.float16), sv=np.zeros((s, n), np.float16),
                     k4=np.zeros((W, (len(i4) + 1) // 2), np.uint8), k8=np.zeros((W, len(o)), np.int8),
                     v=np.zeros((W, n // 2), np.uint8) if kv.v_bits == 4 else np.zeros((W, n), np.int8),
                     vs=np.zeros((W, h), np.float32))
            if mbits is not None:
                d["mask"] = mbits
            self.layers.append(d)

    def nbytes(self):
        keys = ("scale", "mask", "sk", "sv", "k4", "k8", "v", "vs")
        return sum(int(d[k].nbytes) for d in self.layers if d is not None for k in keys if k in d)

    @staticmethod
    def _pack(q):
        if q.shape[-1] % 2:
            q = np.concatenate([q, np.zeros(q.shape[:-1] + (1,), q.dtype)], -1)
        return S3.RefDecoder._pack(q)

    def _store(self, d, t, k, v):
        s, W, hd, h = self.kv.sinks, self.kv.window, self.c.head_dim, d["h"]
        if t < s:
            d["sk"][t], d["sv"][t] = k, v
            return
        j = (t - s) % W
        q = np.clip(np.round(k / d["scale"]), -127, 127)
        d["k4"][j] = self._pack(np.clip(q[d["i4"]], -7, 7))
        d["k8"][j] = q[d["o"]].astype(np.int8)
        qmax = 2.0 ** (self.kv.v_bits - 1) - 1
        vh = v.reshape(h, hd)
        sc = np.abs(vh).max(-1) / np.float32(qmax)
        sc = np.where(sc > 0, sc, 1).astype(np.float32)
        qv = np.clip(np.round(vh / sc[:, None]), -qmax, qmax).reshape(-1)
        d["v"][j] = self._pack(qv) if self.kv.v_bits == 4 else qv.astype(np.int8)
        d["vs"][j] = sc

    def _load(self, d, t):
        s, W, hd, h = self.kv.sinks, self.kv.window, self.c.head_dim, d["h"]
        n = h * hd
        ns = min(t + 1, s)
        K, V, pos = [d["sk"][:ns].astype(np.float32)], [d["sv"][:ns].astype(np.float32)], [np.arange(ns)]
        if t >= s:
            js = np.arange(max(s, t - W + 1), t + 1)
            sl = (js - s) % W
            kq = np.empty((len(sl), n), np.float32)
            kq[:, d["i4"]] = self._unpack(d["k4"][sl])[:, :len(d["i4"])]
            kq[:, d["o"]] = d["k8"][sl].astype(np.float32)
            K.append(kq * d["scale"])
            vq = self._unpack(d["v"][sl]) if self.kv.v_bits == 4 else d["v"][sl].astype(np.float32)
            V.append((vq.reshape(-1, h, hd) * d["vs"][sl][:, :, None]).reshape(-1, n))
            pos.append(js if t < s + W else s + W - 1 - (t - js))
        return np.concatenate(K), np.concatenate(V), np.concatenate(pos)

    def step(self, token, t):
        hd, s, W = self.c.head_dim, self.kv.sinks, self.kv.window
        x = self.emb[token].astype(np.float32)
        for d in self.layers:
            if d is None:
                continue
            h = d["h"]
            hn = self._rms(x, d["attention_norm"])
            q, k, v = d["wq"] @ hn, d["wk"] @ hn, d["wv"] @ hn
            self._store(d, t, k, v)
            K, V, pos = self._load(d, t)
            qr = self._rope(q.reshape(1, h, hd), np.array([min(t, s + W - 1)]))[0]
            kr = self._rope(K.reshape(-1, h, hd), pos)
            sc = np.einsum("hd,mhd->hm", qr, kr) / math.sqrt(hd)
            p = np.exp(sc - sc.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            x = x + d["wo"] @ np.einsum("hm,mhd->hd", p, V.reshape(-1, h, hd)).reshape(-1)
            hn = self._rms(x, d["ffn_norm"])

            def f(k, z):
                a, b = d["mlp"][k]
                return a @ (b @ z) if b is not None else a @ z
            g = f("w1", hn)
            x = x + f("w2", (g / (1 + np.exp(-g))) * f("w3", hn))
        return self.emb @ self._rms(x, self.norm)


def kv_bytes_model(A, kv, cfg, T):
    return sum(S3.kv_layer_bytes(kv, len(a["kept"]), cfg.head_dim, T) for a in A["layers"] if not a["drop"])


# ============================================================================== TF simulation helpers
def load_dense(sim, d):
    sim.tok_embeddings.assign(d["tok_embeddings"])
    sim.norm.assign(d["norm"])
    for l, b in enumerate(sim.blocks):
        for k in BLOCK:
            getattr(b, k).assign(d[k][l])
    sim.weights_version += 1


def measure(sim, data, ntok, kv, which=("calib", "eval"), weights_only=True):
    r = {}
    if weights_only:
        r["weights_only"] = {w: sim.ppl(FP32, data[w], ntok[w]) for w in which}
    sim.calibrate(kv, data["calib"])
    r["with_kv"] = {w: sim.ppl(kv, data[w], ntok[w]) for w in which}
    return r


def nll_mean(lg, y):
    lg = lg.astype(np.float64) - lg.max(-1, keepdims=True)
    return float(np.mean(np.log(np.exp(lg).sum(-1)) - lg[np.arange(len(y)), y]))


def decoder_check(H, T, cfg, kv, A, sim, ids):
    import tensorflow as tf

    N = C.DECODER_TOKENS
    dec = CompactDecoder(H, T, cfg, kv)
    t0 = time.time()
    lr = np.stack([dec.step(int(ids[t]), t) for t in range(N)])
    ms = 1000 * (time.time() - t0) / N
    ls = sim.logits_fn(kv)(tf.constant(ids[None, :N]))[0].numpy()
    y, dl = ids[1:N + 1], np.abs(lr - ls)
    return dict(tokens=N, max_abs_logit_diff=float(dl.max()), mean_abs_logit_diff=float(dl.mean()),
                argmax_agreement=float(np.mean(lr.argmax(-1) == ls.argmax(-1))),
                ppl_decoder=math.exp(nll_mean(lr, y)), ppl_simulation=math.exp(nll_mean(ls, y)),
                kv_cache_bytes_measured=dec.nbytes(), kv_cache_bytes_formula=kv_bytes_model(A, kv, cfg, N),
                ms_per_token_numpy=ms)


def sample_story(H, T, cfg, kv, seed=C.SEED):
    dec = CompactDecoder(H, T, cfg, kv)
    rng, tok, out = np.random.default_rng(seed), 1, [1]
    for t in range(C.SAMPLE_TOKENS):
        lg = dec.step(tok, t).astype(np.float64) / C.SAMPLE_TEMPERATURE
        p = np.exp(lg - lg.max())
        tok = int(rng.choice(len(p), p=p / p.sum()))
        out.append(tok)
    try:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(C.STEP0_RESULTS / "data" / "tok2048.model"))
        parts, cur = [], []
        for t in out[1:]:
            if t == 1:
                parts.append(cur)
                cur = []
            else:
                cur.append(t)
        parts.append(cur)
        return "\n\n<BOS>\n".join(sp.decode(p) for p in parts)
    except Exception as e:  # noqa: BLE001
        return f"(not decoded: {e}) " + " ".join(map(str, out))


# ============================================================================== 13. assemble one allocation
def assemble(tag, name, cfg, w0, conf, A, P, sim, data, ntok, ids, out_dir, sample=False):
    kv = conf["kv"]
    t0 = time.time()
    dense = dense_weights(P, A, cfg, w0)
    load_dense(sim, dense)
    ppl = measure(sim, data, ntok, kv)
    has_k = kv.k_bits < 32 and kv.k_mode == "channel"
    ks, kq = (sim.k_scale.numpy(), sim.k_qmax.numpy()) if has_k else (None, None)
    path = out_dir / "artifacts" / f"{conf['config']}{'' if tag == 'training_free' else '_kd'}.saja"
    path.parent.mkdir(parents=True, exist_ok=True)
    nb = write_artifact(path, cfg, A, P, kv, ks, kq,
                        dict(model=name, scenario=conf["config"], variant=tag, allocation_source=conf["source"]))
    H, T = read_artifact(path)
    fd, fks, fkq = file_to_dense(H, T, cfg, w0)
    rt = dict(max_abs_weight_diff=float(max(np.abs(fd[k] - dense[k]).max() for k in dense)))
    if has_k:
        rt["max_abs_k_scale_diff"] = float(np.abs(fks - ks).max())
        rt["k_outliers_equal"] = bool(np.array_equal(fkq == 127.0, kq == 127.0))
    # held-out PPL straight from the file (its weights and its stored key scales, no re-calibration)
    load_dense(sim, fd)
    if has_k:
        sim.k_scale.assign(fks)
        sim.k_qmax.assign(fkq)
    rt["val_ppl_with_kv_from_file"] = sim.ppl(kv, data["eval"], ntok["eval"])
    rec = dict(file=str(path.relative_to(C.OUT)), bytes=nb,
               storage_model_bytes=nb["weights"] + nb["norms"] + STEP2_HEADER_BYTES,
               kv_bytes_formula=kv_bytes_model(A, kv, cfg, C.SEQ_LEN), ppl=ppl, roundtrip=rt)
    if "ref_k_scales" in conf and conf["ref_k_scales"] and tag == "training_free" and has_k:
        rk = np.asarray(conf["ref_k_scales"]["scale"], np.float32)
        rec["max_abs_k_scale_diff_vs_step3"] = float(np.abs(rk - ks).max())
    if kv.window and kv.sinks and kv.k_bits == 4:
        rec["decoder"] = decoder_check(H, T, cfg, kv, A, sim, ids)
        if sample:
            (out_dir / f"sample_{conf['config']}_{tag}.txt").write_text(sample_story(H, T, cfg, kv), encoding="utf-8")
    rec["seconds"] = time.time() - t0
    d = rec.get("decoder", {})
    print(f"    [{tag}] file {nb['file_bytes'] / KB:.1f} KB (weights+norms {(nb['weights'] + nb['norms']) / KB:.1f} KB, "
          f"KV params {nb.get('kv_params', 0)} B, header {nb['header_bytes']} B)  val PPL weights-only "
          f"{ppl['weights_only']['eval']:.4f}, with KV {ppl['with_kv']['eval']:.4f} (from file "
          f"{rt['val_ppl_with_kv_from_file']:.4f}), round trip max|dw| {rt['max_abs_weight_diff']:.1e}"
          + (f"; decoder max|dlogit| {d['max_abs_logit_diff']:.2e} argmax {d['argmax_agreement']:.4f} KV "
             f"{d['kv_cache_bytes_measured']} B (formula {d['kv_cache_bytes_formula']})" if d else ""), flush=True)
    return rec


# ============================================================================== 14. KD recovery
class Student:
    """The assembled model as trainable FP32 master weights with fake quantization (straight-through)."""

    def __init__(self, P, A, cfg, kv, ksim):
        import tensorflow as tf

        from llama_tf import rms_norm

        self.tf, self.A, self.cfg, self.kv, self.ksim, self.rms = tf, A, cfg, kv, ksim, rms_norm
        var = lambda a: tf.Variable(np.asarray(a, np.float32))  # noqa: E731
        self.emb, self.norm = var(P["tok_embeddings"]), var(P["norm"])
        self.layers, self.masks = [], []
        hd = cfg.head_dim
        for a, p in zip(A["layers"], P["layers"]):
            if a["drop"]:
                self.layers.append(None)
                self.masks.append(None)
                continue
            m = np.zeros(cfg.dim, np.float32)
            m[channels(a["kept"], hd)] = 1.0
            self.layers.append({k: var(v) for k, v in p.items()})
            self.masks.append(m)
        self.vars = [self.emb, self.norm] + [v for lv in self.layers if lv for v in lv.values()]

    def fq(self, w, bits):
        if bits == 32:
            return w
        tf, qmax = self.tf, 2.0 ** (bits - 1) - 1
        wg = tf.reshape(w, (w.shape[0], -1, C.GS))
        s = tf.reduce_max(tf.abs(wg), axis=-1, keepdims=True) / qmax
        s = tf.where(s > 0, s, tf.ones_like(s))
        q = tf.reshape(tf.clip_by_value(tf.round(wg / s), -qmax, qmax) * s, w.shape)
        return w + tf.stop_gradient(q - w)

    def forward(self, tokens):
        tf, c, kv, sim = self.tf, self.cfg, self.kv, self.ksim
        T, B, H, hd = tokens.shape[1], tf.shape(tokens)[0], c.n_heads, c.head_dim
        lin = lambda x, w: tf.matmul(x, w, transpose_b=True)  # noqa: E731
        emb = self.fq(self.emb, self.A["head_bits"])
        x = tf.gather(emb, tokens)
        for l, (a, v, m) in enumerate(zip(self.A["layers"], self.layers, self.masks)):
            if v is None:
                continue
            ab, mb = a["attn_bits"], a["mlp_bits"]
            rm, cm = tf.constant(m[:, None]), tf.constant(m[None, :])
            hn = self.rms(x, v["attention_norm"], c.norm_eps)
            q = tf.reshape(lin(hn, self.fq(v["wq"] * rm, ab)), (B, T, H, hd))
            k = tf.reshape(lin(hn, self.fq(v["wk"] * rm, ab)), (B, T, H, hd))
            vv = tf.reshape(lin(hn, self.fq(v["wv"] * rm, ab)), (B, T, H, hd))
            k = k + tf.stop_gradient(sim._quant_k(k, l, kv, T) - k)
            vv = vv + tf.stop_gradient(sim._quant_v(vv, kv, T) - vv)
            o = sim._attend(q, k, vv, kv, T)
            x = x + lin(tf.reshape(o, (B, T, c.dim)), self.fq(v["wo"] * cm, ab))
            hn = self.rms(x, v["ffn_norm"], c.norm_eps)

            def mlp(name, z):
                if a["svd"]:
                    return lin(lin(z, self.fq(v[name + "_v"], mb)), self.fq(v[name + "_u"], mb))
                return lin(z, self.fq(v[name], mb))
            x = x + mlp("w2", tf.nn.silu(mlp("w1", hn)) * mlp("w3", hn))
        x = self.rms(x, self.norm, c.norm_eps)
        return tf.matmul(x, emb, transpose_b=True)

    def export(self):
        P = dict(tok_embeddings=self.emb.numpy(), norm=self.norm.numpy(), layers=[])
        for v, m in zip(self.layers, self.masks):
            if v is None:
                P["layers"].append(None)
                continue
            p = {k: x.numpy() for k, x in v.items()}
            for k in ("wq", "wk", "wv"):
                p[k] = p[k] * m[:, None]
            p["wo"] = p["wo"] * m[None, :]
            P["layers"].append(p)
        return P


def kd_tokens():
    f = C.STEP0_RESULTS / "data" / "train.bin"
    if f.exists():
        return np.memmap(f, dtype=np.uint16, mode="r"), "train.bin (TinyStories train split)"
    ev = np.load(C.STEP1_RESULTS / "data" / "eval_windows.npz")
    off = ev["x"].size + 1 + C.C3.LONG_STREAMS * (C.C3.LONG_LEN + 1)
    print("!! train.bin not found: KD uses val.bin after the held-out windows and the Step 3 long streams", flush=True)
    return np.fromfile(C.STEP0_RESULTS / "data" / "val.bin", dtype=np.uint16)[off:], "val.bin (disjoint from all evaluation tokens)"


def lr_at(step):
    if step < C.KD_WARMUP:
        return C.KD_LR * (step + 1) / C.KD_WARMUP
    prog = (step - C.KD_WARMUP) / max(1, C.KD_STEPS - C.KD_WARMUP)
    return C.KD_LR * 0.5 * (1 + math.cos(math.pi * prog))


def distill(name, cfg, w0, conf, A, P, sim, teacher, data, ntok, tf_calib_ppl, toks):
    import tensorflow as tf

    kv = conf["kv"]
    t0 = time.time()
    # static key scales of the training-free model, kept fixed during training (re-calibrated at export)
    ksim = S3.KVSim(cfg, w0, C.SEQ_LEN)
    load_dense(ksim, dense_weights(P, A, cfg, w0))
    ksim.calibrate(kv, data["calib"])
    st = Student(P, A, cfg, kv, ksim)
    ms = [tf.Variable(tf.zeros_like(v)) for v in st.vars]
    vs = [tf.Variable(tf.zeros_like(v)) for v in st.vars]
    it = tf.Variable(0.0)
    b1, b2, tau = C.KD_BETAS[0], C.KD_BETAS[1], C.KD_TEMPERATURE

    @tf.function
    def train_step(x, lr):
        lt = tf.nn.log_softmax(teacher.forward(x, FP32) / tau)
        with tf.GradientTape() as tape:
            ls = tf.nn.log_softmax(st.forward(x) / tau)
            loss = tf.reduce_mean(tf.reduce_sum(tf.exp(lt) * (lt - ls), axis=-1)) * tau * tau
        g = [tf.convert_to_tensor(gg) for gg in tape.gradient(loss, st.vars)]
        g, gn = tf.clip_by_global_norm(g, C.KD_GRAD_CLIP)
        it.assign_add(1.0)
        for v, m, s, gi in zip(st.vars, ms, vs, g):
            m.assign(b1 * m + (1 - b1) * gi)
            s.assign(b2 * s + (1 - b2) * gi * gi)
            v.assign_sub(lr * (m / (1 - b1 ** it)) / (tf.sqrt(s / (1 - b2 ** it)) + 1e-8))
        return loss, gn

    rng = np.random.default_rng(C.SEED)
    offs, n = np.arange(C.SEQ_LEN), toks.size
    ckpts = [dict(step=0, calib_ppl_with_kv=tf_calib_ppl)]
    best = (tf_calib_ppl, 0, None)
    log = []
    for step in range(C.KD_STEPS):
        idx = rng.integers(0, n - C.SEQ_LEN - 1, size=C.KD_BATCH)
        x = tf.constant(np.asarray(toks[idx[:, None] + offs], np.int32))
        loss, gn = train_step(x, tf.constant(lr_at(step), tf.float32))
        if step % 10 == 0 or step == C.KD_STEPS - 1:
            log.append(dict(step=step + 1, kl=float(loss), grad_norm=float(gn), lr=lr_at(step)))
        if (step + 1) % C.KD_EVAL_EVERY == 0 or step + 1 == C.KD_STEPS:
            Pk = st.export()
            load_dense(sim, dense_weights(Pk, A, cfg, w0))
            r = measure(sim, data, ntok, kv, weights_only=False)["with_kv"]
            ckpts.append(dict(step=step + 1, calib_ppl_with_kv=r["calib"], val_ppl_with_kv=r["eval"], kl=float(loss)))
            print(f"    [kd] step {step + 1:4d}  KL {float(loss):.4f}  calib PPL {r['calib']:.4f}  val PPL {r['eval']:.4f}",
                  flush=True)
            if r["calib"] < best[0]:
                best = (r["calib"], step + 1, Pk)
    return dict(steps=C.KD_STEPS, batch=C.KD_BATCH, lr=C.KD_LR, warmup=C.KD_WARMUP, temperature=tau,
                data=None, checkpoints=ckpts, best_step=best[1], log=log, train_seconds=time.time() - t0), best[2]


# ============================================================================== one model
def run_model(name):
    import tensorflow as tf
    from llama2c_format import read_model_bin

    cfg, w0 = read_model_bin(C.STEP0_RESULTS / "models" / f"{name}.bin", name)
    out_dir = C.OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    data, ntok, _, long_ids = S3.load_data(tf)
    ids = (long_ids[0] if long_ids is not None
           else np.concatenate([b[0].numpy()[0] for b in data["eval"]]))[:C.DECODER_TOKENS + 1]
    sim = S3.KVSim(cfg, w0, max(C.SEQ_LEN, C.DECODER_TOKENS))
    teacher = S3.KVSim(cfg, w0, C.SEQ_LEN)
    toks, tok_src = kd_tokens()
    R = dict(model=name, config=cfg.to_dict(), tokens=ntok, kd_data=tok_src,
             fp32={w: sim.ppl(FP32, data[w], ntok[w]) for w in ("calib", "eval")}, configs=[])
    fp32_file = C.STEP0_RESULTS / "models" / f"{name}.bin"
    R["fp32_file_bytes"] = fp32_file.stat().st_size
    print(f"=== {name}: FP32 val PPL {R['fp32']['eval']:.4f} ({fp32_file.stat().st_size / KB:.1f} KB llama2.c .bin); "
          f"KD data: {tok_src}", flush=True)
    save = lambda: (out_dir / "step4.json").write_text(jdump(R))  # noqa: E731
    t_all = time.time()
    for conf in load_configs(name):
        kv = conf["kv"]
        A = parse_alloc(conf["layers"], cfg)
        P = master_params(w0, A, cfg)
        print(f"--- {name} {conf['config']}: KV {kv.name}  [{' '.join(A['names'])}]", flush=True)
        rec = dict(config=conf["config"], source=conf["source"], kv=asdict(kv), allocation=A["names"],
                   heads_kept=[len(a["kept"]) if not a["drop"] else 0 for a in A["layers"]],
                   dropped_blocks=[l for l, a in enumerate(A["layers"]) if a["drop"]],
                   svd_layers={l: a["svd"] for l, a in enumerate(A["layers"]) if not a["drop"] and a["svd"]},
                   ref=conf["ref"])
        sample = conf["config"] == "esp32s3"
        rec["training_free"] = assemble("training_free", name, cfg, w0, conf, A, P, sim, data, ntok, ids, out_dir, sample)
        R["configs"].append(rec)
        save()
        if conf["config"] in C.KD_SKIP:
            rec["kd"] = dict(skipped="FP32 weights with an INT8 cache: no compression error to recover")
            continue
        kd, Pk = distill(name, cfg, w0, conf, A, P, sim, teacher, data, ntok,
                         rec["training_free"]["ppl"]["with_kv"]["calib"], toks)
        kd["data"] = tok_src
        if Pk is not None:
            kd["assembled"] = assemble("kd", name, cfg, w0, conf, A, Pk, sim, data, ntok, ids, out_dir, sample)
        else:
            print("    [kd] no checkpoint beats the training-free calibration PPL; the training-free model is kept",
                  flush=True)
        rec["kd"] = kd
        save()
    R["seconds"] = time.time() - t_all
    save()
    print(f"=== {name} done in {R['seconds'] / 60:.1f} min", flush=True)


# ============================================================================== report
def report():
    res = {n: json.loads((C.OUT / n / "step4.json").read_text()) for n in C.MODELS if (C.OUT / n / "step4.json").exists()}
    if not res:
        print("no results")
        return
    short = lambda n: n.replace("tinystories-", "").upper()  # noqa: E731
    md = ["# Step 4 - compressed model assembly (13) and KD recovery (14): results", "",
          "PPL = held-out (Step 1's 512 windows). Training-free and KD results are reported separately.", ""]
    rows = []
    md += ["## 13. Assembled models (training-free)", "",
           "File = packed `.saja` (bit-packed codes + FP32 group scales + FP32 norms + KV key scales + JSON header). "
           "Storage model = Step 2's byte count; ours = weights + scales + norms in the file + its 28-byte header.", "",
           "| model | config | KV scheme | file KB | weights+norms KB | Step 2 model KB | match | KV KB @256 | "
           "val PPL weights only (Steps 2-3) | val PPL with KV (Step 3) | from file | round trip max dW | "
           "decoder max dlogit / argmax | KV bytes decoder / formula @512 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, R in res.items():
        for c in R["configs"]:
            t, ref = c["training_free"], c["ref"]
            nb, p, rt, d = t["bytes"], t["ppl"], t["roundtrip"], t.get("decoder")
            wn = nb["weights"] + nb["norms"]
            match = "exact" if t["storage_model_bytes"] == ref["storage_bytes"] else f"{t['storage_model_bytes'] - ref['storage_bytes']:+d} B"
            wo_ref = f" ({ref['val_ppl_weights_only']:.3f})" if "val_ppl_weights_only" in ref else ""
            kv_ref = f" ({ref['val_ppl_with_kv']:.3f})" if "val_ppl_with_kv" in ref else ""
            md.append(f"| {short(n)} | {c['config']} | {c['kv']['name']} | {nb['file_bytes'] / KB:.1f} | {wn / KB:.1f} | "
                      f"{(ref['storage_bytes'] - STEP2_HEADER_BYTES) / KB:.1f} | {match} | {t['kv_bytes_formula'] / KB:.1f} | "
                      f"{p['weights_only']['eval']:.3f}{wo_ref} | {p['with_kv']['eval']:.3f}{kv_ref} | "
                      f"{rt['val_ppl_with_kv_from_file']:.3f} | {rt['max_abs_weight_diff']:.0e} | "
                      + (f"{d['max_abs_logit_diff']:.1e} / {d['argmax_agreement']:.3f} | {d['kv_cache_bytes_measured']} / "
                         f"{d['kv_cache_bytes_formula']} |" if d else "- | - |"))
            row = dict(model=n, config=c["config"], kv_scheme=c["kv"]["name"], allocation=" ".join(c["allocation"]),
                       file_bytes=nb["file_bytes"], weights_norms_bytes=wn, header_bytes=nb["header_bytes"],
                       kv_param_bytes=nb.get("kv_params", 0), step2_storage_bytes=ref["storage_bytes"],
                       kv_bytes_256=t["kv_bytes_formula"], fp32_val_ppl=R["fp32"]["eval"],
                       tf_val_ppl_weights_only=p["weights_only"]["eval"], tf_val_ppl_with_kv=p["with_kv"]["eval"],
                       tf_calib_ppl_with_kv=p["with_kv"]["calib"], tf_dppl=p["with_kv"]["eval"] - R["fp32"]["eval"])
            kd = c.get("kd", {})
            if "assembled" in kd:
                kp = kd["assembled"]["ppl"]["with_kv"]
                row.update(kd_best_step=kd["best_step"], kd_val_ppl_with_kv=kp["eval"], kd_calib_ppl_with_kv=kp["calib"],
                           kd_dppl=kp["eval"] - R["fp32"]["eval"])
            elif "checkpoints" in kd:
                row.update(kd_best_step=0, kd_val_ppl_with_kv=p["with_kv"]["eval"], kd_calib_ppl_with_kv=p["with_kv"]["calib"],
                           kd_dppl=p["with_kv"]["eval"] - R["fp32"]["eval"])
            rows.append(row)
    md += ["", "Allocation per config (layer -1 = tied embedding / classifier, then layers 0..L-1; aXhY_mZ[rR] = "
           "attention X bits with Y heads, MLP Z bits [SVD rank R]):", ""]
    for n, R in res.items():
        for c in R["configs"]:
            md.append(f"- **{short(n)} {c['config']}**: `{' | '.join(c['allocation'])}`")

    md += ["", "## 14. Optional KD recovery (separate from the training-free results)", "",
           "Teacher = FP32 SLM, full FP32 cache. Student = the assembled model (same bits / heads / SVD / dropped blocks / "
           "KV scheme), fake-quantized with a straight-through estimator. KL(teacher || student) on TinyStories train "
           "windows; checkpoint chosen by calibration PPL (step 0 = training-free included).", "",
           "| model | config | FP32 | training-free val PPL (dPPL) | KD val PPL (dPPL) | gap closed | best step | "
           "val PPL at steps 100 / 200 / 300 | KD min |",
           "|---|---|---|---|---|---|---|---|---|"]
    for n, R in res.items():
        fp = R["fp32"]["eval"]
        for c in R["configs"]:
            kd = c.get("kd", {})
            tfp = c["training_free"]["ppl"]["with_kv"]["eval"]
            if "checkpoints" not in kd:
                md.append(f"| {short(n)} | {c['config']} | {fp:.3f} | {tfp:.3f} ({tfp - fp:+.3f}) | skipped | | | | |")
                continue
            kdp = kd["assembled"]["ppl"]["with_kv"]["eval"] if "assembled" in kd else tfp
            gap = (tfp - kdp) / (tfp - fp) if tfp - fp > 1e-9 else float("nan")
            cks = " / ".join(f"{x['val_ppl_with_kv']:.3f}" for x in kd["checkpoints"][1:])
            md.append(f"| {short(n)} | {c['config']} | {fp:.3f} | {tfp:.3f} ({tfp - fp:+.3f}) | {kdp:.3f} ({kdp - fp:+.3f}) | "
                      f"{100 * gap:.0f} % | {kd['best_step']} | {cks} | {kd['train_seconds'] / 60:.1f} |")
    md += ["", "## Packed-file decoder (NumPy, compact layout, real packed KV ring buffer) vs TF simulation", "",
           "| model | config | variant | tokens | max abs dlogit | argmax agree | PPL decoder / sim | ms/token (NumPy, Kaggle CPU) |",
           "|---|---|---|---|---|---|---|---|"]
    for n, R in res.items():
        for c in R["configs"]:
            for tag, a in (("training-free", c["training_free"]), ("KD", c.get("kd", {}).get("assembled"))):
                if a and a.get("decoder"):
                    d = a["decoder"]
                    md.append(f"| {short(n)} | {c['config']} | {tag} | {d['tokens']} | {d['max_abs_logit_diff']:.2e} | "
                              f"{d['argmax_agreement']:.4f} | {d['ppl_decoder']:.3f} / {d['ppl_simulation']:.3f} | "
                              f"{d['ms_per_token_numpy']:.1f} |")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "config", "kv_scheme"), k))
    with open(C.OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (C.OUT / "STEP4_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.MODELS)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    C.OUT.mkdir(parents=True, exist_ok=True)
    if a.report:
        return report()
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    for name in a.models:
        run_model(name)


if __name__ == "__main__":
    main()
