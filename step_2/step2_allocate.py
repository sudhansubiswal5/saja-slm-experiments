"""Step 2 - budget-driven joint allocation (N2).

One option o_l per layer l (and one for the tied embedding / classifier) is chosen by solving a
multiple-choice knapsack as an exact integer linear program with OR-Tools:

    min  sum_l S(l, o_l)
    s.t. sum_l Storage(l, o_l)                  <= F
         activations + sum_l KV(l, o_l) [+ weights if the device keeps them in RAM]  <= S
         sum_l Lat(l, o_l)                      <= T          (Lat from the per-device latency LUT)
         exactly one option per layer           (x_{l,o} binary, sum_o x_{l,o} = 1)

  S(l, o)  Step 1 table (out_err); a combined option costs the sum of its single-option scores.
  Option   (attention bits, heads kept) x (MLP bits, full or SVD rank r), or block drop.

Greedy refinement (end-to-end PPL on the calibration stories): the additive cost is wrong when layer
errors interact. Each round
  1. measures the in-context damage of every compressed layer (calibration PPL with that layer
     restored to FP32, everything else kept),
  2. rescales that layer's costs by alpha_l = measured damage / predicted damage (normalised),
  3. proposes candidates: the K best untried ILP solutions under the corrected costs, plus the best
     single-layer swap per layer that still meets every budget,
  4. moves to the candidate with the lowest calibration PPL if it beats the current one, else stops.
The reported PPL is on the 512 held-out windows of Step 1, never used for selection.

Usage:
    python step2_allocate.py --models tinystories-1m tinystories-3m
    python step2_allocate.py --report
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np

import step2_config as C
from step0_build_lut import svd_ranks

C0 = C.C0
ATTN = ("wq", "wk", "wv", "wo")
MLP = ("w1", "w2", "w3")
MATS = ATTN + MLP
INF = float("inf")
KB = 1024.0
HEADER_BYTES = 28  # llama2.c .bin header


# ------------------------------------------------------------------------------ inputs
def _key(r):
    return int(r["layer"]), r["component"], r["option"]


def required_score_keys(cfg, cluster):
    """Every (layer, component, option) score the option space reads."""
    keys = [(-1, "head", f"w{b}") for b in C.WEIGHT_BITS if b < 32]
    for l in range(cfg.n_layers):
        keys += [(l, c, f"w{b}") for c in ("attn", "mlp") for b in C.WEIGHT_BITS if b < 32]
        keys += [(l, "attn", f"heads{h}") for h in range(1, cfg.n_heads)]
        keys += [(l, "mlp", f"svd{r}") for r in svd_ranks(cfg)] + [(l, "block", "drop")]
        if cluster:
            keys += [(l, c, f"k{k}") for c in ("attn", "mlp") for k in C.CLUSTER_KS]
    if cluster:
        keys += [(-1, "head", f"k{k}") for k in C.CLUSTER_KS]
    return keys


def load_scores(name, cluster=None, score=None):
    """S(l, o) and the head order. Defaults reproduce the published run (S = out_err, no cluster rows).

    cluster=True merges the Step 1 cluster rows (k16 / k8); score="kl" takes KL(logits) for every row:
    the Step 6 part A proxies for the published rows and the `kl` column of the cluster rows."""
    cluster = C.USE_CLUSTER if cluster is None else cluster
    score = score or C.SCORE
    rows = list(csv.DictReader(open(C.STEP1_RESULTS / name / "sensitivity_table.csv")))
    if score == "out_err":
        S = {_key(r): float(r["out_err"]) for r in rows}
    else:
        prox = {_key(r): float(r[score]) for r in csv.DictReader(open(C.STEP6_PROXIES / name / "proxies.csv"))}
        missing = [_key(r) for r in rows if _key(r) not in prox]
        assert not missing, f"{name}: {len(missing)} published rows have no {score} in the Step 6 proxies: {missing[:3]}"
        S = {_key(r): prox[_key(r)] for r in rows}
    if cluster:
        crow = [r for r in csv.DictReader(open(C.STEP1_CLUSTER / name / "sensitivity_table_cluster.csv"))
                if r["model"] == name]
        S.update({_key(r): float(r[score]) for r in crow})
    need = required_score_keys(C0.MODELS[name], cluster)
    missing = [k for k in need if k not in S]
    assert not missing, f"{name}: option space needs scores that are missing: {missing[:5]}"
    summ = json.loads((C.STEP1_RESULTS / name / "summary.json").read_text())
    order = {int(k): v for k, v in summ["head_order_least_sensitive_first"].items()}
    return S, order


def _lut_path(dev):
    dirs = ([C.EXTRA_LUT_DIR] if C.EXTRA_LUT_DIR else []) + [C.STEP0_RESULTS / "latency_lut"]
    for d in dirs:
        if (d / f"lut_{dev}_per_layer.csv").exists():
            return d / f"lut_{dev}_per_layer.csv"
    return None


def lut_device_for(dev):
    return dev if _lut_path(dev) else C.FALLBACK_LUT_DEVICE


def load_lut(dev, name):
    return {(int(r["layer"]), r["component"], r["option"]): float(r["latency_us"])
            for r in csv.DictReader(open(_lut_path(dev))) if r["model"] == name}


# ------------------------------------------------------------------------------ option space
def mat_bytes(rows, cols, bits):
    n = rows * cols
    return n * bits // 8 + (0 if bits == 32 else n // C.GS * C.SCALE_BYTES)


def kv_bytes(h, hd, kv_bits, ctx):
    """K and V cache of one layer with h heads (keys per-channel, values per-token scales; Step 0 format)."""
    return 2 * ctx * h * hd * kv_bits // 8 + (0 if kv_bits == 32 else (h * hd + ctx) * 4)


def act_bytes(cfg, ctx):  # run.c RunState buffers (Step 0)
    return 4 * (4 * cfg.dim + 2 * cfg.hidden_dim + cfg.n_heads * ctx + cfg.vocab_size)


def cmat_bytes(rows, cols, k):
    """k-means clustered matrix: log2(k)-bit index per weight + one float32 codebook of k values."""
    return rows * cols * C.CLUSTER_INDEX_BITS[k] // 8 + 4 * k


def build_groups(cfg, S, lut, kv, cluster=None):
    """groups[0] = tied embedding / classifier (layer -1), groups[1 + l] = transformer layer l.
    Every option: S (additive Step 1 cost), storage (bytes), lat (ms/token), kv (bytes).
    cluster=True (default C.USE_CLUSTER) adds attention ak16 / ak8 (all heads only), MLP mk16 / mk8 (full rank
    only) and head k16 / k8; `n_cluster` counts the clustered components of an option."""
    cluster = C.USE_CLUSTER if cluster is None else cluster
    d, hd, hid, H, V = cfg.dim, cfg.head_dim, cfg.hidden_dim, cfg.n_heads, cfg.vocab_size
    kv_bits, ctx = C.KV_SCHEMES[kv]
    ranks = svd_ranks(cfg)
    ks = C.CLUSTER_KS if cluster else ()
    assert all(r % C.GS == 0 for r in ranks) and hid % C.GS == 0 and d % C.GS == 0 and hd % C.GS == 0
    head = [dict(name=f"w{b}", layer=-1, head_bits=b, head_k=0, n_cluster=0,
                 S=0.0 if b == 32 else S[(-1, "head", f"w{b}")],
                 storage=mat_bytes(V, d, b) + 4 * d, lat=lut[(-1, "head", f"w{b}")] / 1000, kv=0)
            for b in C.WEIGHT_BITS]
    head += [dict(name=f"k{k}", layer=-1, head_bits=None, head_k=k, n_cluster=1, S=S[(-1, "head", f"k{k}")],
                  storage=cmat_bytes(V, d, k) + 4 * d, lat=lut[(-1, "head", f"wk{k}")] / 1000, kv=0) for k in ks]
    groups = [head]
    for l in range(cfg.n_layers):
        attn = []
        for b in C.WEIGHT_BITS:
            for h in range(H, 0, -1):
                w = h * hd
                attn.append(dict(tag=f"a{b}h{h}", attn_bits=b, attn_k=0, heads=h,
                                 S=(0.0 if b == 32 else S[(l, "attn", f"w{b}")]) + (0.0 if h == H else S[(l, "attn", f"heads{h}")]),
                                 storage=3 * mat_bytes(w, d, b) + mat_bytes(d, w, b),
                                 lat=lut[(l, "attn", f"w{b}_kv{kv_bits}_heads{h}")] / 1000,
                                 kv=kv_bytes(h, hd, kv_bits, ctx)))
        for k in ks:  # all heads only: the LUT has no clustered rows with fewer heads
            attn.append(dict(tag=f"ak{k}h{H}", attn_bits=None, attn_k=k, heads=H, S=S[(l, "attn", f"k{k}")],
                             storage=3 * cmat_bytes(H * hd, d, k) + cmat_bytes(d, H * hd, k),
                             lat=lut[(l, "attn", f"wk{k}_kv{kv_bits}_heads{H}")] / 1000,
                             kv=kv_bytes(H, hd, kv_bits, ctx)))
        mlp = []
        for b in C.WEIGHT_BITS:
            for r in [0, *ranks]:
                st = (2 * mat_bytes(hid, d, b) + mat_bytes(d, hid, b) if r == 0 else
                      2 * (mat_bytes(hid, r, b) + mat_bytes(r, d, b)) + mat_bytes(d, r, b) + mat_bytes(r, hid, b))
                mlp.append(dict(tag=f"m{b}" + (f"r{r}" if r else ""), mlp_bits=b, mlp_k=0, svd=r,
                                S=(0.0 if b == 32 else S[(l, "mlp", f"w{b}")]) + (0.0 if r == 0 else S[(l, "mlp", f"svd{r}")]),
                                storage=st, lat=lut[(l, "mlp", f"w{b}_full" if r == 0 else f"w{b}_svd{r}")] / 1000))
        for k in ks:  # full rank only: the LUT has no clustered SVD rows
            mlp.append(dict(tag=f"mk{k}", mlp_bits=None, mlp_k=k, svd=0, S=S[(l, "mlp", f"k{k}")],
                            storage=2 * cmat_bytes(hid, d, k) + cmat_bytes(d, hid, k),
                            lat=lut[(l, "mlp", f"wk{k}_full")] / 1000))
        opts = [dict(name=f"{a['tag']}_{m['tag']}", layer=l, drop=False, attn_bits=a["attn_bits"], heads=a["heads"],
                     mlp_bits=m["mlp_bits"], svd=m["svd"], attn_k=a["attn_k"], mlp_k=m["mlp_k"],
                     n_cluster=int(a["attn_k"] > 0) + int(m["mlp_k"] > 0),
                     S=a["S"] + m["S"], storage=a["storage"] + m["storage"] + 2 * d * 4,
                     lat=a["lat"] + m["lat"], kv=a["kv"]) for a in attn for m in mlp]
        opts.append(dict(name="drop", layer=l, drop=True, attn_k=0, mlp_k=0, n_cluster=0,
                         S=S[(l, "block", "drop")], storage=0, lat=0.0, kv=0))
        groups.append(opts)
    return groups


def storage_checks(cfg, S, lut):
    """K2 asserts: the per-option storage model against Step 0's whole-model formulas (no NumPy needed)."""
    from step0_budget_check import clustered_bytes, storage_bytes

    full = build_groups(cfg, S, lut, "kv8", cluster=True)
    by = [{o["name"]: o for o in g} for g in full]
    H, L = cfg.n_heads, cfg.n_layers
    total = lambda names: HEADER_BYTES + sum(by[g][n]["storage"] for g, n in enumerate(names))  # noqa: E731
    mats = cfg.vocab_size * cfg.dim + L * (2 * cfg.dim * cfg.dim + 2 * cfg.dim * cfg.kv_dim + 3 * cfg.dim * cfg.hidden_dim)
    out = {"scale_bytes": C.SCALE_BYTES}
    for k in C.CLUSTER_KS:
        got, want = total([f"k{k}"] + [f"ak{k}h{H}_mk{k}"] * L), clustered_bytes(cfg, k)
        assert got == want, f"all-k{k} storage {got} != Step 0 clustered_bytes {want}"
        out[f"all_k{k}"] = got
    for b in C.WEIGHT_BITS:
        got = total([f"w{b}"] + [f"a{b}h{H}_m{b}"] * L)
        want = storage_bytes(cfg, b) - (0 if b == 32 else mats // C.GS * (4 - C.SCALE_BYTES))
        assert got == want, f"uniform w{b} storage {got} != Step 0 storage_bytes rule {want} (scale bytes {C.SCALE_BYTES})"
        out[f"uniform_w{b}"] = got
    return out


def prune_dominated(opts):
    """Drop options that are no better on S and no cheaper on every resource than another option.
    Exact for the ILP: all constraint coefficients are non-negative and the cost is per-layer."""
    A = np.array([[o["S"], o["storage"], o["lat"], o["kv"]] for o in opts], float)
    keep = []
    for i in range(len(A)):
        le = np.all(A <= A[i], axis=1)
        dom = le & np.any(A < A[i], axis=1)
        dup = le & np.all(A == A[i], axis=1)
        dup[i:] = False
        if not (dom.any() or dup.any()):
            keep.append(opts[i])
    return keep


class Problem:
    def __init__(self, cfg, S, lut, kv, F, ram, T, weights_in_ram, cluster=None):
        # build_groups is called with 4 arguments unless `cluster` is given (Step 6 replaces it with a 4-argument wrapper)
        self.full = full = build_groups(cfg, S, lut, kv) if cluster is None else build_groups(cfg, S, lut, kv, cluster=cluster)
        self.identity = [g[0] for g in full]  # w32 / a32h{H}_m32: the uncompressed layer
        assert self.identity[0]["name"] == "w32" and self.identity[1]["name"] == f"a32h{cfg.n_heads}_m32"
        self.n_options_full = sum(len(g) for g in full)
        self.groups = [prune_dominated(g) for g in full]
        self.F, self.ram, self.T, self.wram = F, ram, T, weights_in_ram
        self.act = act_bytes(cfg, C.KV_SCHEMES[kv][1])
        self.kv = kv

    def opts(self, a):
        return [self.groups[g][i] for g, i in enumerate(a)]

    def totals(self, opts):
        st = HEADER_BYTES + sum(o["storage"] for o in opts)
        ram = self.act + sum(o["kv"] for o in opts) + (st if self.wram else 0)
        return dict(storage=st, ram=ram, lat=sum(o["lat"] for o in opts), S=sum(o["S"] for o in opts))

    def feasible(self, t):
        return t["storage"] <= self.F + 1e-6 and t["ram"] <= self.ram + 1e-6 and t["lat"] <= self.T + 1e-9


# ------------------------------------------------------------------------------ exact ILP (OR-Tools)
def solve_ilp(P, cost, exclude=(), k=1):
    """Up to k best allocations (index tuples) under `cost`, each differing from all in `exclude`."""
    from ortools.linear_solver import pywraplp

    s = pywraplp.Solver.CreateSolver(C.SOLVER) or pywraplp.Solver.CreateSolver("CBC")
    s.SetTimeLimit(int(C.SOLVER_TIME_LIMIT_S * 1000))
    x = [[s.BoolVar(f"x_{g}_{i}") for i in range(len(opts))] for g, opts in enumerate(P.groups)]
    for xs in x:
        s.Add(s.Sum(xs) == 1)

    def lin(key, scale=1.0):
        return s.Sum([o[key] * scale * v for opts, xs in zip(P.groups, x) for o, v in zip(opts, xs) if o[key]])

    storage = HEADER_BYTES / KB + lin("storage", 1 / KB)
    if P.F < INF:
        s.Add(storage <= P.F / KB)
    if P.ram < INF:
        s.Add(P.act / KB + lin("kv", 1 / KB) + (storage if P.wram else 0) <= P.ram / KB)
    if P.T < INF:
        s.Add(lin("lat") <= P.T)
    G = len(P.groups)
    for a in exclude:
        s.Add(s.Sum([x[g][i] for g, i in enumerate(a)]) <= G - 1)
    s.Minimize(s.Sum([c * 1e4 * v for cs, xs in zip(cost, x) for c, v in zip(cs, xs) if c]))
    params = pywraplp.MPSolverParameters()
    params.SetDoubleParam(pywraplp.MPSolverParameters.RELATIVE_MIP_GAP, 1e-9)
    names = {pywraplp.Solver.OPTIMAL: "optimal", pywraplp.Solver.FEASIBLE: "feasible (time limit)",
             pywraplp.Solver.INFEASIBLE: "infeasible"}
    sols = []
    for _ in range(k):
        t0 = time.time()
        st = s.Solve(params)
        status = names.get(st, f"status {st}")
        if st not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            if not sols:
                sols.append(dict(alloc=None, status=status, solve_s=time.time() - t0))
            break
        a = tuple(int(np.argmax([v.solution_value() for v in xs])) for xs in x)
        sols.append(dict(alloc=a, status=status, objective=s.Objective().Value() / 1e4, solve_s=time.time() - t0,
                         solver=s.SolverVersion()))
        s.Add(s.Sum([x[g][i] for g, i in enumerate(a)]) <= G - 1)  # no-good cut -> next best
    return sols


# ------------------------------------------------------------------------------ apply + PPL (TensorFlow)
def quantize(w, bits, g=C.GS):
    """Group-wise symmetric round-to-nearest along the input dim (Step 1 / Step 0 LUT format)."""
    qmax = 2 ** (bits - 1) - 1
    wg = w.reshape(w.shape[0], -1, g)
    s = np.abs(wg).max(-1, keepdims=True) / qmax
    s[s == 0] = 1.0
    return (np.clip(np.round(wg / s), -qmax, qmax) * s).reshape(w.shape).astype(np.float32)


def assign_nearest(w, cb):
    """Index of the nearest codebook value for every weight (1-D: midpoints of the sorted codebook, as the last
    assignment step of Step 0 kmeans_1d)."""
    c = np.sort(cb.astype(np.float64))
    return np.searchsorted((c[:-1] + c[1:]) / 2, w.astype(np.float64).ravel()).reshape(w.shape), c.astype(np.float32)


def load_eval_set(which="step1_512"):
    """Held-out windows ({"x", "y"}, info). "step1_512" = Step 1's eval_windows.npz (published, default).
    "step0_rest" = Step 0 validation windows STEP0_REST[0] .. STEP0_REST[1] - 1 of val.bin (window i = tokens
    256 i .. 256 i + 256, Step 0's rule), asserted disjoint from the 512 windows first (check V-K2)."""
    ev = np.load(C.STEP1_RESULTS / "data" / "eval_windows.npz")
    if which == "step1_512":
        return {"x": ev["x"], "y": ev["y"]}, {"set": which, "windows": int(len(ev["x"])), "tokens": int(ev["y"].size)}
    assert which == "step0_rest", which
    T, (a, b) = C0.SEQ_LEN, C.STEP0_REST
    val = np.fromfile(C.STEP0_RESULTS / "data" / "val.bin", dtype=np.uint16)
    assert (val.size - 1) // T >= b, f"val.bin has {(val.size - 1) // T} windows < {b}"
    w = val[(np.arange(b) * T)[:, None] + np.arange(T + 1)].astype(np.int32)
    n1 = len(ev["x"])
    # 1. the 512 windows are exactly Step 0 windows 0 .. n1-1, so window indices map to token positions
    assert n1 == a and np.array_equal(w[:n1, :-1], ev["x"]) and np.array_equal(w[:n1, 1:], ev["y"]), \
        "eval_windows.npz is not Step 0 windows 0..511"
    # 2. predicted-token positions do not overlap: set 1 predicts tokens 1 .. a*T, set 2 tokens a*T+1 .. b*T
    t1, t2 = (1, a * T), (a * T + 1, b * T)
    assert t1[1] < t2[0]
    # 3. no window of the new set has the same T+1 tokens as one of the 512 windows
    seen = {r.tobytes() for r in w[:n1]}
    dup = sum(r.tobytes() in seen for r in w[a:b])
    assert dup == 0, f"{dup} windows of step0_rest repeat a window of the 512"
    rest = w[a:b]
    info = {"set": which, "windows": int(len(rest)), "tokens": int(rest[:, 1:].size), "step0_windows": [a, b - 1],
            "target_tokens_set1": list(t1), "target_tokens_set2": list(t2), "identical_windows": int(dup),
            "first512_equal_step0_windows": True,
            "shared_boundary_token": f"token {a * T} = last target of window {a - 1} and first input of window {a}"}
    print(f"    eval set {which}: {info}", flush=True)
    return {"x": rest[:, :-1], "y": rest[:, 1:]}, info


class Evaluator:
    def __init__(self, name, head_order):
        import tensorflow as tf
        from llama2c_format import read_model_bin
        from llama_tf import LlamaTF

        self.tf, self.order, self.name = tf, head_order, name
        self.cfg, self.w = read_model_bin(C.STEP0_RESULTS / "models" / f"{name}.bin", name)
        self.model = LlamaTF(self.cfg).from_numpy(self.w)
        self.current = {}       # layer -> option name currently assigned
        self.factors = {}       # (layer, matrix, r) -> SVD factors
        self._cb, self._clustered = None, {}   # Step 1 codebooks; (layer, matrix, k) -> cb[idx]
        self.last_win = None    # per-window mean NLL of the last held-out evaluation
        self.n_evals = {"calib": 0, "eval": 0}
        B = C.PPL_BATCH
        z = np.load(C.STEP0_RESULTS / "data" / "calibration.npz")
        tok = z["tokens"].astype(np.int32)
        m = (np.arange(tok.shape[1])[None, :] < z["lengths"][:, None]).astype(np.float32)
        self.data = {"calib": [(tf.constant(tok[i:i + B, :-1]), tf.constant(tok[i:i + B, 1:]), tf.constant(m[i:i + B, 1:]))
                               for i in range(0, len(tok), B)]}
        ev, self.eval_info = load_eval_set(C.EVAL_SET)
        self.data["eval"] = [(tf.constant(ev["x"][i:i + B]), tf.constant(ev["y"][i:i + B]),
                              tf.ones(ev["y"][i:i + B].shape, tf.float32)) for i in range(0, len(ev["x"]), B)]
        self.tokens = {k: int(sum(float(tf.reduce_sum(b[2])) for b in v)) for k, v in self.data.items()}

        @tf.function(reduce_retracing=True)
        def nll(x, y, msk):  # per-sequence sums; PPL = exp(sum / tokens) as before
            ce = tf.nn.sparse_softmax_cross_entropy_with_logits(y, self.model(x))
            return tf.reduce_sum(ce * msk, axis=1)
        self._nll = nll

    def clustered(self, l, mat, k):
        """cb[idx] of one matrix (l = -1: tied embedding) with the exact Step 1 codebook, nearest-centroid indices."""
        if (l, mat, k) not in self._clustered:
            if self._cb is None:
                self._cb = np.load(C.STEP1_CLUSTER / self.name / "codebooks.npz")
            w = self.w["tok_embeddings"] if l < 0 else self.w[mat][l]
            idx, cb = assign_nearest(w, self._cb[f"k{k}/{mat}" + ("" if l < 0 else f".{l}")])
            self._clustered[l, mat, k] = cb[idx].astype(np.float32)
        return self._clustered[l, mat, k]

    def _svd(self, l, k, r):
        if (l, k, r) not in self.factors:
            u, s, vt = np.linalg.svd(self.w[k][l].astype(np.float64), full_matrices=False)
            self.factors[l, k, r] = ((u[:, :r] * s[:r]).astype(np.float32), vt[:r].astype(np.float32))
        return self.factors[l, k, r]

    def layer_mats(self, o):
        l, cfg = o["layer"], self.cfg
        if o["drop"]:
            return {k: np.zeros_like(self.w[k][l]) for k in MATS}
        out, hd = {}, cfg.head_dim
        a = {k: self.w[k][l].copy() for k in ATTN}
        for j in self.order[l][:cfg.n_heads - o["heads"]]:  # least sensitive heads first (Step 1)
            sl = slice(j * hd, (j + 1) * hd)
            a["wq"][sl] = a["wk"][sl] = a["wv"][sl] = 0.0
            a["wo"][:, sl] = 0.0
        for k in ATTN:
            if o.get("attn_k"):  # clustered attention keeps all heads (asserted by the option space)
                assert o["heads"] == cfg.n_heads
                out[k] = self.clustered(l, k, o["attn_k"])
            else:
                out[k] = a[k] if o["attn_bits"] == 32 else quantize(a[k], o["attn_bits"])
        for k in MLP:
            b, r = o["mlp_bits"], o["svd"]
            if o.get("mlp_k"):
                out[k] = self.clustered(l, k, o["mlp_k"])
            elif r:
                us, vt = self._svd(l, k, r)
                out[k] = (us @ vt) if b == 32 else (quantize(us, b) @ quantize(vt, b))
            else:
                out[k] = self.w[k][l] if b == 32 else quantize(self.w[k][l], b)
        return out

    def apply(self, opts):
        for o in opts:
            if self.current.get(o["layer"]) == o["name"]:
                continue
            if o["layer"] < 0:
                e = self.w["tok_embeddings"]
                if o.get("head_k"):
                    self.model.tok_embeddings.assign(self.clustered(-1, "tok_embeddings", o["head_k"]))
                else:
                    self.model.tok_embeddings.assign(e if o["head_bits"] == 32 else quantize(e, o["head_bits"]))
            else:
                blk = self.model.blocks[o["layer"]]
                for k, v in self.layer_mats(o).items():
                    getattr(blk, k).assign(v)
            self.current[o["layer"]] = o["name"]

    def ppl(self, opts, which="calib"):
        """PPL = exp(total NLL / tokens). For the held-out windows (equal length) the per-window mean NLL is kept
        in self.last_win (paired bootstrap). Works with a scalar-returning _nll too (Step 6 subclasses)."""
        self.apply(opts)
        tot, win = 0.0, []
        for x, y, m in self.data[which]:
            v = np.atleast_1d(np.asarray(self._nll(x, y, m), np.float64))
            tot += float(v.sum())
            if v.size == int(x.shape[0]):
                win.append(v / float(m.shape[1]))
        self.n_evals[which] += 1
        if which == "eval":
            self.last_win = np.concatenate(win) if win else None
        return math.exp(tot / self.tokens[which])


# ------------------------------------------------------------------------------ greedy refinement
def refine(P, E, a0):
    cur = tuple(a0)
    p_cur = E.ppl(P.opts(cur))
    tried, seen = {cur}, [(P.totals(P.opts(cur))["S"], p_cur)]
    log = [dict(round=0, move="ilp", calib_ppl=p_cur, alloc=[o["name"] for o in P.opts(cur)])]
    G, alpha = len(P.groups), np.ones(len(P.groups))
    for rnd in range(1, C.REFINE_ROUNDS + 1):
        # 1. in-context damage of each compressed layer: restore it to FP32, keep the rest
        pred = np.array([o["S"] for o in P.opts(cur)])
        dmg = np.zeros(G)
        for g in np.flatnonzero(pred > 0):
            o = P.opts(cur)
            o[g] = P.identity[g]
            dmg[g] = p_cur - E.ppl(o)
        m = pred > 0
        if m.any():
            k = max(dmg[m].clip(min=0).sum(), 1e-12) / pred[m].sum()
            alpha[m] = np.clip(dmg[m].clip(min=0) / (k * pred[m]), *C.ALPHA_CLIP)
        cost = [[alpha[g] * o["S"] for o in grp] for g, grp in enumerate(P.groups)]

        # 2. candidates: K best untried ILP solutions under the corrected cost + best feasible single swaps
        cands = [("ilp_corrected", s["alloc"]) for s in solve_ilp(P, cost, exclude=sorted(tried), k=C.K_BEST)
                 if s["alloc"] is not None]
        for g in range(G):
            best = None
            for i, c in sorted(enumerate(cost[g]), key=lambda t: t[1]):
                if c >= cost[g][cur[g]]:
                    break
                a = cur[:g] + (i,) + cur[g + 1:]
                if a not in tried and P.feasible(P.totals(P.opts(a))):
                    best = a
                    break
            if best is not None:
                cands.append((f"swap layer {P.groups[g][0]['layer']}", best))

        # 3. greedy step on end-to-end calibration PPL
        res, uniq = [], {}
        for mv, a in cands:
            uniq.setdefault(a, mv)
        for a, mv in uniq.items():
            p = E.ppl(P.opts(a))
            tried.add(a)
            seen.append((P.totals(P.opts(a))["S"], p))
            res.append((p, mv, a))
        entry = dict(round=rnd, alpha=[round(float(v), 3) for v in alpha],
                     layer_damage={str(P.groups[g][0]["layer"]): round(float(dmg[g]), 5) for g in range(G)},
                     candidates=len(res))
        if res and min(res)[0] < p_cur * (1 - C.REFINE_TOL):
            p_cur, mv, cur = min(res)
            entry.update(move=mv, calib_ppl=p_cur, alloc=[o["name"] for o in P.opts(cur)])
            log.append(entry)
        else:
            entry.update(move="none (no candidate improves calibration PPL)", calib_ppl=p_cur)
            log.append(entry)
            break
    return cur, p_cur, log, seen


def refine_both(P, E, S, cfg, sc, rec, record):
    """--refine-both (STEP2_CLUSTER_VALIDATION_PLAN.md, change 2). P is the clustering-on problem, whose published
    refinement (path A) is already recorded as `ilp_refined`.
    Path B starts from the clustering-off ILP solution: refined in the clustering-off space exactly as the
    clustering-off run does (`refine_off_space`), then refined further in the clustering-on space (`refine_off_start`).
    `ilp_refined_both` = the path with the lower calibration PPL (tie -> path A)."""
    t0, n0 = time.time(), E.n_evals["calib"]
    lut = load_lut(sc["lut_device"], E.name)
    args = (cfg, S, lut, sc["kv"], sc["F"], sc["ram"], sc["T"], sc["weights_in_ram"])
    P0 = Problem(*args, cluster=False)
    sol0 = solve_ilp(P0, [[o["S"] for o in g] for g in P0.groups])[0]
    info = dict(off_ilp_status=sol0["status"])
    pA = rec["methods"]["ilp_refined"]["calib_ppl"]
    if sol0["alloc"] is None:
        info.update(winner="A", reason="clustering-off ILP has no solution")
        record("ilp_refined_both", [o for o in P.opts(rec_alloc(P, rec, "ilp_refined"))], {"winner": "A"})
        rec["refine_both"] = info
        return
    a0, p0, log0, _ = refine(P0, E, sol0["alloc"])
    names0 = [o["name"] for o in P0.opts(a0)]
    record("refine_off_space", P0.opts(a0), {"calib_ppl_refine": p0})
    # path B continues in the clustering-on space; re-insert start options removed as dominated there
    PB = Problem(*args, cluster=True)
    inserted = []
    for g, nm in enumerate(names0):
        if not any(o["name"] == nm for o in PB.groups[g]):
            PB.groups[g].append(next(o for o in PB.full[g] if o["name"] == nm))
            inserted.append(nm)
    start = tuple(next(i for i, o in enumerate(PB.groups[g]) if o["name"] == nm) for g, nm in enumerate(names0))
    aB, pB, logB, _ = refine(PB, E, start)
    record("refine_off_start", PB.opts(aB), {"calib_ppl_refine": pB})
    winner = "B" if pB < pA else "A"
    best = PB.opts(aB) if winner == "B" else P.opts(rec_alloc(P, rec, "ilp_refined"))
    record("ilp_refined_both", best, {"winner": winner})
    info.update(winner=winner, calib_ppl_A=pA, calib_ppl_off_space=p0, calib_ppl_B=pB,
                val_ppl_A=rec["methods"]["ilp_refined"]["val_ppl"],
                val_ppl_off_space=rec["methods"]["refine_off_space"]["val_ppl"],
                val_ppl_B=rec["methods"]["refine_off_start"]["val_ppl"],
                off_ilp_alloc=[o["name"] for o in P0.opts(sol0["alloc"])], reinserted_options=inserted,
                log_off_space=log0, log_B=logB, seconds=time.time() - t0, calib_evals=E.n_evals["calib"] - n0)
    rec["refine_both"] = info
    print(f"    refine-both: A calib {pA:.4f} | off-space {p0:.4f} -> B {pB:.4f}; winner {winner}"
          f"{f'; re-inserted {inserted}' if inserted else ''}", flush=True)


def rec_alloc(P, rec, method):
    """Index tuple in P of a recorded method's allocation."""
    return tuple(next(i for i, o in enumerate(P.groups[g]) if o["name"] == x["name"])
                 for g, x in enumerate(rec["methods"][method]["layers"]))


# ------------------------------------------------------------------------------ one model
def describe(P, opts, order, cfg):
    rows = []
    for o in opts:
        r = {k: o.get(k, "") for k in ("layer", "name", "attn_bits", "heads", "mlp_bits", "svd", "head_bits")}
        if "n_cluster" in o:  # clustering fields only when the option space has them
            r.update({k: o.get(k, 0) for k in ("attn_k", "mlp_k", "head_k", "n_cluster")})
        r["drop"] = o.get("drop", False)
        if o["layer"] >= 0 and not o["drop"]:
            r["heads_removed"] = sorted(order[o["layer"]][:cfg.n_heads - o["heads"]])
        r.update(S=o["S"], storage_bytes=o["storage"], latency_ms=o["lat"], kv_bytes=o["kv"])
        rows.append(r)
    return rows


def scenarios(name, cfg, S):
    budgets = json.loads(C.BUDGETS_FILE.read_text())["devices"]
    out = []
    for dev, kv in C.DEVICE_SCENARIOS:
        b = budgets[dev]
        out.append(dict(scenario=f"{dev}_{kv}", kind="device", kv=kv, lut_device=lut_device_for(b["lut_device"]),
                        F=b["storage_F_bytes"], ram=b["ram_S_bytes"], T=b["latency_T_ms_per_token"],
                        weights_in_ram=b["weights_in_ram"]))
    for nm, ff, tfrac, kv in C.SWEEP_SCENARIOS:
        dev = C.FALLBACK_LUT_DEVICE
        ref = Problem(cfg, S, load_lut(dev, name), kv, INF, INF, INF, False)
        t = ref.totals(ref.identity)
        out.append(dict(scenario=nm, kind="sweep", kv=kv, lut_device=dev, F=ff * t["storage"], ram=INF,
                        T=INF if tfrac is None else tfrac * t["lat"], weights_in_ram=False,
                        F_frac=ff, T_frac=tfrac, fp32_storage=t["storage"], fp32_lat_ms=t["lat"]))
    return out


def uniform_names(cfg, fmt):
    """Names of the uniform allocation `fmt` (w32 / w8 / w4 / w3 / k16 / k8): same format everywhere, all heads."""
    H = cfg.n_heads
    if fmt.startswith("k"):
        return [fmt] + [f"a{fmt}h{H}_m{fmt}"] * cfg.n_layers
    b = fmt[1:]
    return [fmt] + [f"a{b}h{H}_m{b}"] * cfg.n_layers


def uniform_baseline(P, cfg, formats=None):
    """Best uniform setting (same bits everywhere, all heads, full MLP, no drop) that meets the budget.
    Default = the published rule (FP32 / INT8 / INT4 / INT3); formats=("k16", "k8") for the clustered uniform."""
    best = None
    for fmt in formats or [f"w{b}" for b in C.WEIGHT_BITS]:
        by = [{o["name"]: o for o in g} for g in P.full]
        opts = [b_[n] for b_, n in zip(by, uniform_names(cfg, fmt))]
        t = P.totals(opts)
        if P.feasible(t) and (best is None or t["S"] < best[1]["S"]):
            best = (opts, t, int(fmt[1:]) if fmt.startswith("w") else fmt)
    return best


def set_run(run):
    """Apply one run configuration (STEP2_CLUSTER_PLAN.md) to the module settings."""
    C.USE_CLUSTER, C.SCALE_BYTES = run["cluster"], run["scale_bytes"]
    C.FALLBACK_LUT_DEVICE, C.SCORE = run["lut_device"], run["score"]


def kmeans_check(E, cfg):
    """K3: nearest-centroid indices with the Step 1 codebook = Step 0 kmeans_1d(w, k, 1000) (one matrix per k)."""
    from step0_cluster import kmeans_1d

    out = {}
    for k in C.CLUSTER_KS:
        w = E.w["w1"][0]
        cb0, idx0, it, shift = kmeans_1d(w, k, 1000)
        idx, cb = assign_nearest(w, np.load(C.STEP1_CLUSTER / E.name / "codebooks.npz")[f"k{k}/w1.0"])
        out[f"k{k}/w1.0"] = {"weights": int(w.size), "index_mismatches": int((idx != idx0).sum()),
                             "max_abs_codebook_diff": float(np.abs(cb - cb0).max()), "kmeans_iters": int(it),
                             "dequantized_max_abs_diff": float(np.abs(cb[idx] - cb0[idx0]).max())}
    return out


def run_model(name, run=None, uniform_all=False):
    """One model under one run configuration. run=None reproduces the published Step 2 into C.OUT."""
    cfg = C0.MODELS[name]
    if run:
        set_run(run)
    S, order = load_scores(name)
    E = Evaluator(name, order)
    out_dir = (C.CLUSTER_OUT / run["name"] / name) if run else (C.OUT / name)
    out_dir.mkdir(parents=True, exist_ok=True)
    ident_lut = load_lut(C.FALLBACK_LUT_DEVICE, name)
    checks = {"K2_storage": storage_checks(cfg, load_scores(name, cluster=True, score="out_err")[0], ident_lut)} if run else {}
    ident = Problem(cfg, S, ident_lut, "kv32", INF, INF, INF, False).identity
    base = {"calib": E.ppl(ident, "calib"), "eval": E.ppl(ident, "eval")}
    wins = {"base": E.last_win}
    print(f"=== {name} {run['name'] if run else 'published'}: base PPL calib {base['calib']:.4f}, held-out "
          f"{base['eval']:.4f} ({E.tokens['eval']:,} tokens); {json.dumps(run or {})}", flush=True)
    if run and C.USE_CLUSTER:
        checks["K3_codebooks"] = kmeans_check(E, cfg)
        print(f"    K3 {checks['K3_codebooks']}", flush=True)
    if uniform_all:  # K4: every uniform format once, on the 512 held-out windows
        Pu = Problem(cfg, load_scores(name, cluster=True)[0], ident_lut, "kv8", INF, INF, INF, False, cluster=True)
        by = [{o["name"]: o for o in g} for g in Pu.full]
        uni = {}
        for fmt in [f"w{b}" for b in C.WEIGHT_BITS] + [f"k{k}" for k in C.CLUSTER_KS]:
            opts = [b_[n] for b_, n in zip(by, uniform_names(cfg, fmt))]
            pv = E.ppl(opts, "eval")
            wins[f"uniform/{fmt}"] = E.last_win
            uni[fmt] = {"val_ppl": pv, "storage_bytes": Pu.totals(opts)["storage"]}
            print(f"    uniform {fmt}: val PPL {pv:.4f}  storage {uni[fmt]['storage_bytes']:,} B", flush=True)
        (out_dir / "uniform_formats.json").write_text(json.dumps(uni, indent=2))
    records = []
    for sc in scenarios(name, cfg, S):
        if run and run.get("scenarios") and sc["scenario"] not in run["scenarios"]:
            continue
        t0 = time.time()
        P = Problem(cfg, S, load_lut(sc["lut_device"], name), sc["kv"], sc["F"], sc["ram"], sc["T"], sc["weights_in_ram"])
        rec = dict(model=name, **sc, n_options=P.n_options_full, n_options_after_pruning=sum(len(g) for g in P.groups),
                   act_bytes=P.act, base_calib_ppl=base["calib"], base_val_ppl=base["eval"], methods={})
        if run:
            rec["run"] = run
        ram_s = "inf" if sc["ram"] == INF else f"{sc['ram'] / 1024:.0f} KB"
        print(f"--- {name} {sc['scenario']}: F {sc['F'] / 2**20:.3f} MB, RAM {ram_s}, T {sc['T']:.3f} ms "
              f"({sc['lut_device']} LUT), {sc['kv']}; options {rec['n_options']} -> "
              f"{rec['n_options_after_pruning']} after removing dominated ones", flush=True)

        def record(method, a, extra=None):
            opts = list(a) if isinstance(a[0], dict) else P.opts(a)
            t = P.totals(opts)
            pc, pv = E.ppl(opts, "calib"), E.ppl(opts, "eval")
            wins[f"{sc['scenario']}/{method}"] = E.last_win
            rec["methods"][method] = dict(storage_bytes=t["storage"], ram_bytes=t["ram"], latency_ms=t["lat"],
                                          S_pred=t["S"], calib_ppl=pc, val_ppl=pv, dppl=pv - base["eval"],
                                          feasible=P.feasible(t), layers=describe(P, opts, order, cfg), **(extra or {}))
            print(f"    {method:12s} S={t['S']:.4e}  storage {t['storage'] / 2**20:.3f} MB  RAM {t['ram'] / 1024:.1f} KB  "
                  f"lat {t['lat']:.3f} ms  calib PPL {pc:.4f}  val PPL {pv:.4f} (dPPL {pv - base['eval']:+.4f})  "
                  f"[{' '.join(o['name'] for o in opts)}]", flush=True)

        u = uniform_baseline(P, cfg)
        if u:
            record("uniform", u[0], {"bits": u[2]})
        else:
            rec["methods"]["uniform"] = None
            print("    uniform      no uniform setting meets the budget", flush=True)
        if C.USE_CLUSTER:
            uc = uniform_baseline(P, cfg, [f"k{k}" for k in C.CLUSTER_KS])
            if uc:
                record("uniform_cluster", uc[0], {"bits": uc[2]})
            else:
                rec["methods"]["uniform_cluster"] = None
                print("    uniform_cluster  no uniform k16 / k8 setting meets the budget", flush=True)
        sol = solve_ilp(P, [[o["S"] for o in g] for g in P.groups])[0]
        rec["ilp"] = {k: v for k, v in sol.items() if k != "alloc"}
        if sol["alloc"] is None:
            print(f"    ILP {sol['status']}", flush=True)
        else:
            record("ilp", sol["alloc"], {"status": sol["status"], "solve_s": sol["solve_s"]})
            t1, n0 = time.time(), E.n_evals["calib"]
            a, _, log, seen = refine(P, E, sol["alloc"])
            refine_s, evals = time.time() - t1, E.n_evals["calib"] - n0
            rho = float("nan")
            if len(seen) >= 3 and np.ptp([s for s, _ in seen]) > 0 and np.ptp([p for _, p in seen]) > 0:
                from scipy.stats import spearmanr
                rho = float(spearmanr([s for s, _ in seen], [p for _, p in seen])[0])
            record("ilp_refined", a, {"refine_s": refine_s, "refine_calib_evals": evals,
                                      "spearman_Spred_vs_calib_ppl": rho, "n_allocations_evaluated": len(seen)})
            rec["refine_log"] = log
            if C.REFINE_BOTH and C.USE_CLUSTER:
                refine_both(P, E, S, cfg, sc, rec, record)
        rec["scenario_s"] = time.time() - t0
        (out_dir / f"{sc['scenario']}.json").write_text(json.dumps(rec, indent=2, default=float))
        records.append(rec)
    summ = dict(model=name, config=cfg.to_dict(), base_ppl=base, evals=E.n_evals, tokens=E.tokens)
    if run:
        summ.update(run=run, checks=checks)
        np.savez_compressed(out_dir / "window_nll.npz", **{k: v for k, v in wins.items() if v is not None})
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2))
    print(f"=== {name} done", flush=True)


# ------------------------------------------------------------------------------ re-evaluation of stored allocations
def reeval(run_dirs, name):
    """--reeval: held-out PPL on C.EVAL_SET of every stored allocation (methods C.REEVAL_METHODS, all scenarios) of
    the given run folders, looked up by option name, without re-solving. Identical allocations are evaluated once.
    Writes CLUSTER_OUT/reeval_<set>/<run>/<model>/{reeval.json, window_nll.npz}."""
    cfg = C0.MODELS[name]
    S, order = load_scores(name, cluster=True)
    E = Evaluator(name, order)
    lut = load_lut(C.FALLBACK_LUT_DEVICE, name)
    space = build_groups(cfg, S, lut, "kv8", cluster=True)  # superset: every published and clustered option name
    by = [{o["name"]: o for o in g} for g in space]
    ident = [g[0] for g in space]
    base = E.ppl(ident, "eval")
    base_win = E.last_win
    cache, t0 = {}, time.time()
    print(f"=== reeval {name} on {C.EVAL_SET}: base PPL {base:.4f} ({E.tokens['eval']:,} tokens)", flush=True)
    for d in map(Path, run_dirs):
        src = d / name
        if not src.exists():
            print(f"    (no {src})", flush=True)
            continue
        out, wins = {}, {"base": base_win}
        for p in sorted(src.glob("*.json")):
            if p.stem in ("summary", "uniform_formats"):
                continue
            rec = json.loads(p.read_text())
            for m in C.REEVAL_METHODS:
                v = rec["methods"].get(m)
                if not v:
                    continue
                names = tuple(x["name"] for x in v["layers"])
                hit = names in cache
                if not hit:
                    pv = E.ppl([by[g][n] for g, n in enumerate(names)], "eval")
                    cache[names] = (pv, E.last_win)
                pv, w = cache[names]
                wins[f"{p.stem}/{m}"] = w
                out[f"{p.stem}/{m}"] = dict(val_ppl=pv, val_ppl_step1_512=v["val_ppl"], calib_ppl=v["calib_ppl"],
                                            storage_bytes=v["storage_bytes"], feasible=v["feasible"],
                                            allocation=list(names), cached=hit)
                print(f"    {d.name:10s} {p.stem:14s} {m:16s} val PPL {C.EVAL_SET} {pv:.4f} (512 windows "
                      f"{v['val_ppl']:.4f}){' [cached]' if hit else ''}", flush=True)
        od = C.CLUSTER_OUT / f"reeval_{C.EVAL_SET}" / d.name / name
        od.mkdir(parents=True, exist_ok=True)
        (od / "reeval.json").write_text(json.dumps(dict(model=name, run=d.name, source=str(d), eval_set=E.eval_info,
                                                        base_val_ppl=base, records=out), indent=1, default=float))
        np.savez_compressed(od / "window_nll.npz", **wins)
    print(f"=== reeval {name} done: {len(cache)} distinct allocations, {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------ C3: additivity with clustering
def additivity(name):
    """Spearman rho(sum S, calibration PPL) over ILP K-best + random allocations, without and with clustering
    (STEP2_CLUSTER_PLAN.md, C3). Writes CLUSTER_OUT/additivity/<model>.json."""
    set_run(dict(cluster=True, scale_bytes=4, lut_device=C.FALLBACK_LUT_DEVICE, score="out_err"))
    cfg = C0.MODELS[name]
    S, order = load_scores(name, cluster=True)
    E = Evaluator(name, order)
    lut = load_lut(C.FALLBACK_LUT_DEVICE, name)
    rng = np.random.default_rng(C.SEED)
    out = {"model": name, "pools": {}}
    t0 = time.time()
    for setting, cl in (("off", False), ("on", True)):
        ref = Problem(cfg, S, lut, "kv8", INF, INF, INF, False, cluster=cl)
        fp32 = ref.totals(ref.identity)["storage"]
        allocs, seen = [], set()
        for frac in C.ADD_ILP_BUDGETS:
            P = Problem(cfg, S, lut, "kv8", frac * fp32, INF, INF, False, cluster=cl)
            for s in solve_ilp(P, [[o["S"] for o in g] for g in P.groups], k=C.ADD_ILP_K):
                if s["alloc"] is not None:
                    nm = tuple(o["name"] for o in P.opts(s["alloc"]))
                    if nm not in seen:
                        seen.add(nm)
                        allocs.append(dict(pool=f"ilp_F{round(frac * 100)}", names=list(nm)))
        Pf = Problem(cfg, S, lut, "kv8", C.ADD_RANDOM_F * fp32, INF, INF, False, cluster=cl)
        n, tries = 0, 0
        while n < C.ADD_RANDOM and tries < 500_000:
            tries += 1
            opts = []
            for g in Pf.full:
                pool = g
                if cl and rng.random() < 0.5:
                    pool = [o for o in g if o.get("n_cluster", 0) > 0] or g
                opts.append(pool[int(rng.integers(len(pool)))])
            nm = tuple(o["name"] for o in opts)
            if nm in seen or not Pf.feasible(Pf.totals(opts)):
                continue
            seen.add(nm)
            allocs.append(dict(pool="random_F30", names=list(nm)))
            n += 1
        by = [{o["name"]: o for o in g} for g in ref.full]
        for a in allocs:
            opts = [by[g][nm] for g, nm in enumerate(a["names"])]
            t = ref.totals(opts)
            a.update(sum_S=t["S"], storage_bytes=t["storage"], n_cluster=sum(o.get("n_cluster", 0) for o in opts),
                     calib_ppl=E.ppl(opts, "calib"))
        out["pools"][setting] = dict(allocations=allocs, random_tries=tries)
        print(f"[C3] {name} {setting}: {len(allocs)} allocations ({n} random after {tries} draws), "
              f"{time.time() - t0:.0f} s", flush=True)
    d = C.CLUSTER_OUT / "additivity"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(out, indent=2))


# ------------------------------------------------------------------------------ clustering report
RUNS = {  # STEP2_CLUSTER_PLAN.md, "Runs"
    "R0": dict(cluster=False, scale_bytes=4, lut_device="kaggle_cpu", score="out_err"),
    "R1": dict(cluster=True, scale_bytes=4, lut_device="kaggle_cpu", score="out_err"),
    "R2off": dict(cluster=False, scale_bytes=2, lut_device="kaggle_cpu", score="out_err"),
    "R2on": dict(cluster=True, scale_bytes=2, lut_device="kaggle_cpu", score="out_err"),
    "R3off": dict(cluster=False, scale_bytes=4, lut_device="kaggle_cpu_zig", score="out_err",
                  scenarios=list(C.LATENCY_SCENARIOS)),
    "R3on": dict(cluster=True, scale_bytes=4, lut_device="kaggle_cpu_zig", score="out_err",
                 scenarios=list(C.LATENCY_SCENARIOS)),
    "R4off": dict(cluster=False, scale_bytes=4, lut_device="kaggle_cpu", score="kl"),
    "R4on": dict(cluster=True, scale_bytes=4, lut_device="kaggle_cpu", score="kl"),
}
COMPARISONS = [  # (claim, label, run a, run b): PPL(a) - PPL(b), paired over the same windows
    ("C1", "R1 - R0", "R1", "R0"), ("C4", "R2on - R2off", "R2on", "R2off"), ("C6", "R4on - R4off", "R4on", "R4off"),
    ("C5", "R3on - R1", "R3on", "R1"), ("C5", "R3off - R0", "R3off", "R0"), ("C5", "R3on - R3off", "R3on", "R3off")]
SCEN_ORDER = ["rpi3bplus_kv8", "esp32s3_kv8", "esp32s3_kv4", "F30", "F20", "F15", "F12", "F20_T25"]
TIGHT = ("F15", "F12")


def clustered_units(layers):
    """['L0 mlp k8', 'head k16', ...] of one allocation (describe() rows)."""
    out = []
    for r in layers:
        if r.get("head_k"):
            out.append(f"head k{r['head_k']}")
        if r.get("attn_k"):
            out.append(f"L{r['layer']} attn k{r['attn_k']}")
        if r.get("mlp_k"):
            out.append(f"L{r['layer']} mlp k{r['mlp_k']}")
    return out


def _lut_meta(dev):
    p = _lut_path(dev)
    if p is None:
        return {}
    m = p.with_name(p.name.replace("_per_layer.csv", "_meta.json"))
    return json.loads(m.read_text()) if m.exists() else {}


def cluster_report():
    from scipy.stats import spearmanr

    root, B = C.CLUSTER_OUT, C.BOOT_RESAMPLES
    pub_dir = Path(os.environ.get("STEP2_PUBLISHED", C.OUT))
    ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))  # noqa: E731
    f3 = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    cmp_rows, run_rows, choice_rows, k_rows, add_rows, V, checks = [], [], [], [], [], {}, {}
    data = {}
    for name in C.MODELS:
        D = {}
        for run in RUNS:
            d = root / run / name
            if not (d / "summary.json").exists():
                continue
            recs = {p.stem: json.loads(p.read_text()) for p in d.glob("*.json")
                    if p.stem not in ("summary", "uniform_formats")}
            D[run] = dict(summary=json.loads((d / "summary.json").read_text()), recs=recs,
                          win=dict(np.load(d / "window_nll.npz")),
                          uniform=json.loads((d / "uniform_formats.json").read_text())
                          if (d / "uniform_formats.json").exists() else None)
        if D:
            data[name] = D
    lut_meta = {dev: _lut_meta(dev) for dev in ("kaggle_cpu", "kaggle_cpu_zig", "kaggle_cpu_gcc_rerun")}
    comp = {dev: f"{m.get('compiler', '?')} {' '.join(m.get('flags', []))}".strip() for dev, m in lut_meta.items()}

    for name, D in data.items():
        W = len(next(iter(D.values()))["win"]["base"])
        idx = np.random.default_rng(C.SEED).integers(0, W, size=(B, W))
        boot = lambda v: np.exp(v[idx].mean(axis=1))  # noqa: E731
        ppl = lambda v: float(np.exp(v.mean()))  # noqa: E731
        bases = [r["win"]["base"] for r in D.values()]
        checks.setdefault("base_windows_identical_across_runs", {})[name] = bool(
            all(np.array_equal(bases[0], b) for b in bases))

        # per-run rows (every scenario / method)
        for run, R in D.items():
            for sc, rec in R["recs"].items():
                for m, v in rec["methods"].items():
                    if not v:
                        run_rows.append(dict(model=name, run=run, scenario=sc, method=m, status="none fits"))
                        continue
                    w = R["win"].get(f"{sc}/{m}")
                    lo, hi = ci(boot(w)) if w is not None else (None, None)
                    units = clustered_units(v["layers"])
                    run_rows.append(dict(model=name, run=run, scenario=sc, method=m, status="ok",
                                         lut=rec["lut_device"], compiler=comp.get(rec["lut_device"], "?"),
                                         F_bytes=rec["F"], ram_bytes=rec["ram"], T_ms=rec["T"],
                                         storage_bytes=v["storage_bytes"], ram_used=v["ram_bytes"],
                                         latency_ms=v["latency_ms"], S_pred=v["S_pred"], calib_ppl=v["calib_ppl"],
                                         val_ppl=v["val_ppl"], ci_lo=lo, ci_hi=hi, feasible=v["feasible"],
                                         n_clustered=len(units), clustered=" ".join(units),
                                         allocation=" ".join(x["name"] for x in v["layers"])))
                    if m == "ilp_refined":
                        for u in units:
                            parts = u.split()
                            choice_rows.append(dict(model=name, run=run, scenario=sc,
                                                    component=parts[-2], k=parts[-1],
                                                    layer=-1 if parts[0] == "head" else int(parts[0][1:])))

        # paired comparisons
        for claim, label, a, b in COMPARISONS:
            if a not in D or b not in D:
                continue
            for sc in SCEN_ORDER:
                if sc not in D[a]["recs"] or sc not in D[b]["recs"]:
                    continue
                for m in ("ilp", "ilp_refined"):
                    va, vb = D[a]["recs"][sc]["methods"].get(m), D[b]["recs"][sc]["methods"].get(m)
                    if not va or not vb:
                        continue
                    wa, wb = D[a]["win"][f"{sc}/{m}"], D[b]["win"][f"{sc}/{m}"]
                    dd = boot(wa) - boot(wb)
                    lo, hi = ci(dd)
                    ua, ub = clustered_units(va["layers"]), clustered_units(vb["layers"])
                    cmp_rows.append(dict(claim=claim, comparison=label, model=name, scenario=sc, method=m,
                                         ppl_a=ppl(wa), ppl_b=ppl(wb), diff=ppl(wa) - ppl(wb), ci_lo=lo, ci_hi=hi,
                                         share_below_0=float((dd < 0).mean()),
                                         same_allocation=[x["name"] for x in va["layers"]] == [x["name"] for x in vb["layers"]],
                                         same_clustered_units=sorted(ua) == sorted(ub),
                                         clustered_a=" ".join(ua), clustered_b=" ".join(ub),
                                         storage_a=va["storage_bytes"], storage_b=vb["storage_bytes"],
                                         latency_a=va["latency_ms"], latency_b=vb["latency_ms"],
                                         T_a=D[a]["recs"][sc]["T"], T_b=D[b]["recs"][sc]["T"]))

        # K1: R0 vs the published Step 2
        if "R0" in D:
            k1 = []
            for sc, rec in D["R0"]["recs"].items():
                p = pub_dir / name / f"{sc}.json"
                if not p.exists():
                    continue
                pub = json.loads(p.read_text())
                for m in ("uniform", "ilp", "ilp_refined"):
                    v, pv = rec["methods"].get(m), pub["methods"].get(m)
                    if not v or not pv:
                        k1.append(dict(scenario=sc, method=m, both_none=(not v and not pv)))
                        continue
                    k1.append(dict(scenario=sc, method=m,
                                   same_allocation=[x["name"] for x in v["layers"]] == [x["name"] for x in pv["layers"]],
                                   dppl_vs_published=v["val_ppl"] - pv["val_ppl"],
                                   storage_equal=v["storage_bytes"] == pv["storage_bytes"],
                                   published=" ".join(x["name"] for x in pv["layers"]),
                                   r0=" ".join(x["name"] for x in v["layers"])))
            sweeps = [r for r in k1 if r["scenario"] in ("F30", "F20", "F15", "F12") and r["method"] == "ilp_refined"]
            checks.setdefault("K1", {})[name] = dict(
                rows=k1, pass_storage_sweeps=bool(sweeps) and all(
                    r.get("same_allocation") and abs(r["dppl_vs_published"]) <= 1e-4 for r in sweeps))
            uni = [r for r in k1 if r["method"] == "uniform" and "storage_equal" in r]
            checks.setdefault("K2_uniform_vs_published", {})[name] = bool(uni) and all(r["storage_equal"] for r in uni)
        checks.setdefault("K2_storage_asserts", {})[name] = {run: R["summary"]["checks"].get("K2_storage")
                                                            for run, R in D.items()}
        if "R1" in D:
            checks.setdefault("K3_codebooks", {})[name] = D["R1"]["summary"]["checks"].get("K3_codebooks")
        # K4: uniform formats on the 512 windows
        UR = next((R for R in D.values() if R["uniform"]), None)  # the run that evaluated every uniform format
        if UR:
            u, w = UR["uniform"], UR["win"]
            expect = {"k16 - w4": {n: "above" for n in C.MODELS},
                      "k8 - w3": {"tinystories-1m": "below", "tinystories-3m": "below", "tinystories-8m": "above"}}
            for a, b in (("k16", "w4"), ("k8", "w3")):
                dd = boot(w[f"uniform/{a}"]) - boot(w[f"uniform/{b}"])
                lo, hi = ci(dd)
                diff = u[a]["val_ppl"] - u[b]["val_ppl"]
                exp_ = expect[f"{a} - {b}"][name]
                k_rows.append(dict(model=name, pair=f"{a} - {b}", ppl_a=u[a]["val_ppl"], ppl_b=u[b]["val_ppl"],
                                   bytes_a=u[a]["storage_bytes"], bytes_b=u[b]["storage_bytes"], diff=diff, ci_lo=lo,
                                   ci_hi=hi, step0_sign=exp_,
                                   sign_agrees=(diff > 0) == (exp_ == "above"),
                                   ci_excludes_0=(lo > 0 or hi < 0)))
            for fmt, v in u.items():
                lo, hi = ci(boot(w[f"uniform/{fmt}"]))
                k_rows.append(dict(model=name, pair=f"uniform {fmt}", ppl_a=v["val_ppl"], bytes_a=v["storage_bytes"],
                                   ci_lo=lo, ci_hi=hi))
        # K5
        bad = [(run, sc, m) for run, R in D.items() for sc, rec in R["recs"].items()
               for m, v in rec["methods"].items() if v and not v["feasible"]]
        checks.setdefault("K5_infeasible", {})[name] = bad

        # C3: additivity
        af = root / "additivity" / f"{name}.json"
        if af.exists():
            A = json.loads(af.read_text())["pools"]
            res = {}
            for st in ("off", "on"):
                al = A[st]["allocations"]
                res[st] = (np.array([x["sum_S"] for x in al]), np.array([x["calib_ppl"] for x in al]),
                           np.array([x["n_cluster"] for x in al]), [x["pool"] for x in al])
            rho = lambda s, p: float(spearmanr(s, p)[0]) if len(s) >= 3 else float("nan")  # noqa: E731
            rng = np.random.default_rng(C.SEED)
            diffs = []
            for _ in range(B):
                i0 = rng.integers(0, len(res["off"][0]), len(res["off"][0]))
                i1 = rng.integers(0, len(res["on"][0]), len(res["on"][0]))
                diffs.append(rho(res["on"][0][i1], res["on"][1][i1]) - rho(res["off"][0][i0], res["off"][1][i0]))
            multi = res["on"][2] >= 2
            row = dict(model=name, n_off=len(res["off"][0]), n_on=len(res["on"][0]),
                       rho_off=rho(*res["off"][:2]), rho_on=rho(*res["on"][:2]),
                       n_on_multi=int(multi.sum()), rho_on_multi=rho(res["on"][0][multi], res["on"][1][multi]),
                       on_mean_clustered_units=float(res["on"][2].mean()))
            row["diff"] = row["rho_on"] - row["rho_off"]
            row["ci_lo"], row["ci_hi"] = ci(np.array(diffs))
            for st in ("off", "on"):
                for pool in sorted(set(res[st][3])):
                    sel = np.array([p == pool for p in res[st][3]])
                    row[f"rho_{st}_{pool}"] = rho(res[st][0][sel], res[st][1][sel])
            # refinement alpha on clustered vs other compressed units (R1 logs)
            if "R1" in D:
                ac, an = [], []
                H = C0.MODELS[name].n_heads
                for rec in D["R1"]["recs"].values():
                    log = rec.get("refine_log") or []
                    if not log:
                        continue
                    cur = log[0]["alloc"]
                    for e in log[1:]:
                        for nm, al in zip(cur, e["alpha"]):
                            if nm in ("w32", f"a32h{H}_m32"):  # uncompressed: alpha not measured
                                continue
                            (ac if (nm.startswith("k") or "ak" in nm or "mk" in nm) else an).append(al)
                        if "alloc" in e:
                            cur = e["alloc"]
                row.update(alpha_clustered_mean=float(np.mean(ac)) if ac else None, alpha_clustered_n=len(ac),
                           alpha_other_mean=float(np.mean(an)) if an else None, alpha_other_n=len(an))
            add_rows.append(row)

    # ---------------- verdicts
    def gain_verdict(label):
        rows = [r for r in cmp_rows if r["comparison"] == label and r["method"] == "ilp_refined"]
        if not rows:
            return None
        tight = [r for r in rows if r["scenario"] in TIGHT]
        sig = [r for r in rows if r["ci_hi"] < 0]
        worse = [r for r in rows if r["ci_lo"] > 0]
        if tight and len(tight) == 3 * len(TIGHT) and all(r["ci_hi"] < 0 for r in tight):
            v = "supported"
        elif sig:
            v = "corrected"
        else:
            v = "rejected"
        return dict(verdict=v, significant_gains=[f"{r['model']} {r['scenario']} {r['diff']:+.3f} "
                                                  f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]" for r in sig],
                    significant_losses=[f"{r['model']} {r['scenario']} {r['diff']:+.3f} "
                                        f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]" for r in worse],
                    tight=[f"{r['model']} {r['scenario']} {r['diff']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]"
                           for r in tight])

    V["C1"] = gain_verdict("R1 - R0")
    for cl, label in (("C4", "R2on - R2off"), ("C6", "R4on - R4off")):
        g = gain_verdict(label)
        if g and V["C1"]:
            g["same_verdict_as_C1"] = g["verdict"] == V["C1"]["verdict"]
            g["verdict"] = "supported" if g["same_verdict_as_C1"] else "corrected"
        V[cl] = g
    r1 = [r for r in choice_rows if r["run"] == "R1"]
    counts = {}
    for r in r1:
        counts[f"{r['component']} {r['k']}"] = counts.get(f"{r['component']} {r['k']}", 0) + 1
    mh = sum(v for k, v in counts.items() if not k.startswith("attn"))
    V["C2"] = dict(counts_R1_ilp_refined=counts, total=len(r1), mlp_or_head=mh,
                   verdict="supported" if r1 and mh > len(r1) / 2 else "corrected")
    if add_rows:
        ok = all(r["rho_on"] >= 0.8 and r["ci_hi"] >= 0 for r in add_rows)
        V["C3"] = dict(verdict="supported" if ok else ("rejected" if all(r["rho_on"] < 0.8 for r in add_rows)
                                                       else "corrected"),
                       rows=[{k: r[k] for k in ("model", "rho_off", "rho_on", "diff", "ci_lo", "ci_hi", "rho_on_multi")}
                             for r in add_rows])
    c5 = [r for r in cmp_rows if r["comparison"] == "R3on - R1" and r["method"] == "ilp_refined"]
    if c5:
        ok = all(r["same_clustered_units"] and r["ci_lo"] <= 0 <= r["ci_hi"] for r in c5)
        V["C5"] = dict(verdict="supported" if ok else "corrected",
                       failing=[f"{r['model']} {r['scenario']}: same units {r['same_clustered_units']}, "
                                f"diff {r['diff']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]"
                                for r in c5 if not (r["same_clustered_units"] and r["ci_lo"] <= 0 <= r["ci_hi"])])
    V["checks"] = {"K1_pass": {n: c["pass_storage_sweeps"] for n, c in checks.get("K1", {}).items()},
                   "K2_uniform_vs_published": checks.get("K2_uniform_vs_published"),
                   "K3_index_mismatches": {n: {k: v["index_mismatches"] for k, v in (c or {}).items()}
                                           for n, c in checks.get("K3_codebooks", {}).items()},
                   "K4": [{k: r[k] for k in ("model", "pair", "diff", "ci_lo", "ci_hi", "sign_agrees")}
                          for r in k_rows if "sign_agrees" in r],
                   "K5_infeasible": checks.get("K5_infeasible"),
                   "base_windows_identical": checks.get("base_windows_identical_across_runs")}

    # ---------------- files
    root.mkdir(parents=True, exist_ok=True)
    for fn, rows in (("comparisons.csv", cmp_rows), ("runs.csv", run_rows), ("choices.csv", choice_rows),
                     ("uniform_k4.csv", k_rows), ("additivity.csv", add_rows)):
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(root / fn, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    (root / "verdicts.json").write_text(json.dumps(V, indent=2, default=str))
    (root / "checks.json").write_text(json.dumps(checks, indent=2, default=str))
    (root / "lut_meta.json").write_text(json.dumps(lut_meta, indent=2))

    # ---------------- markdown
    md = ["# Step 2 + clustering: report (generated by `step2_allocate.py --cluster-report`)", "",
          f"Paired bootstrap: {B} resamples of the 512 held-out windows (seed {C.SEED}), percentile 95 % CI. "
          "Method `ilp_refined` = ILP + refinement exactly as published. Plan: `STEP2_CLUSTER_PLAN.md`.", "",
          "LUTs: " + "; ".join(f"`{d}` = {c} (CPU {lut_meta[d].get('cpu', '?')}, {lut_meta[d].get('date', '?')})"
                               for d, c in comp.items() if lut_meta[d]), "",
          "## Checks", "",
          f"- K1 (R0 = published on F30/F20/F15/F12, `ilp_refined`): {V['checks']['K1_pass']}",
          f"- K2 uniform storage = published: {V['checks']['K2_uniform_vs_published']}; storage asserts passed in every "
          "run (a failing assert stops the run).",
          f"- K3 index mismatches vs `kmeans_1d`: {V['checks']['K3_index_mismatches']}",
          f"- K5 allocations over budget: {V['checks']['K5_infeasible']}",
          f"- Base windows identical across runs: {V['checks']['base_windows_identical']}", ""]
    md += ["### K1 rows that differ from the published run", "", "| model | scenario | method | same alloc | dPPL | published | R0 |",
           "|---|---|---|---|---|---|---|"]
    for n, c in checks.get("K1", {}).items():
        for r in c["rows"]:
            if not r.get("both_none") and not (r.get("same_allocation") and abs(r.get("dppl_vs_published", 0)) <= 1e-4):
                md.append(f"| {n} | {r['scenario']} | {r['method']} | {r.get('same_allocation')} | "
                          f"{r.get('dppl_vs_published', float('nan')):+.5f} | `{r.get('published', '')}` | `{r.get('r0', '')}` |")
    md += ["", "## K4: uniform formats (512 windows)", "", "| model | pair | PPL a | PPL b | diff [95 % CI] | Step 0 sign | agrees |",
           "|---|---|---|---|---|---|---|"]
    for r in k_rows:
        if "sign_agrees" in r:
            md.append(f"| {r['model']} | {r['pair']} | {r['ppl_a']:.3f} | {r['ppl_b']:.3f} | {r['diff']:+.3f} "
                      f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {r['step0_sign']} | {r['sign_agrees']} |")
    md += ["", "| model | uniform | PPL [95 % CI] | bytes |", "|---|---|---|---|"]
    for r in k_rows:
        if "sign_agrees" not in r:
            md.append(f"| {r['model']} | {r['pair'][8:]} | {r['ppl_a']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] | "
                      f"{r['bytes_a']:,} |")
    md += ["", "## Per scenario: R0 (no clustering) vs R1 (clustering), `ilp_refined`", "",
           "| model | scenario | run | storage MiB | RAM KiB | LUT ms (compiler) | val PPL [95 % CI] | clustered units |",
           "|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in run_rows if r["status"] == "ok" and r["method"] == "ilp_refined" and r["run"] in ("R0", "R1")),
                    key=lambda r: (C.MODELS.index(r["model"]), SCEN_ORDER.index(r["scenario"]), r["run"])):
        md.append(f"| {r['model']} | {r['scenario']} | {r['run']} | {r['storage_bytes'] / 2**20:.3f} | "
                  f"{r['ram_used'] / 1024:.0f} | {r['latency_ms']:.3f} ({r['compiler']}) | {r['val_ppl']:.3f} "
                  f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] | {r['clustered'] or '-'} |")
    md += ["", "## Paired differences (`ilp_refined`; `ilp` in comparisons.csv)", "",
           "| claim | comparison | model | scenario | diff [95 % CI] | same alloc | same clustered units |",
           "|---|---|---|---|---|---|---|"]
    for r in cmp_rows:
        if r["method"] == "ilp_refined":
            md.append(f"| {r['claim']} | {r['comparison']} | {r['model']} | {r['scenario']} | {r['diff']:+.4f} "
                      f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['same_allocation']} | {r['same_clustered_units']} |")
    md += ["", "## C2: clustered units chosen (`ilp_refined`, all scenarios)", "",
           "| run | model | attn k16 | attn k8 | mlp k16 | mlp k8 | head k16 | head k8 |", "|---|---|---|---|---|---|---|---|"]
    for run in ("R1", "R2on", "R3on", "R4on"):
        for n in C.MODELS:
            sel = [r for r in choice_rows if r["run"] == run and r["model"] == n]
            if any(r["run"] == run for r in choice_rows) or run in data.get(n, {}):
                cnt = lambda c, k: sum(1 for r in sel if r["component"] == c and r["k"] == k)  # noqa: E731
                md.append(f"| {run} | {n} | " + " | ".join(str(cnt(c, k)) for c in ("attn", "mlp", "head")
                                                             for k in ("k16", "k8")) + " |")
    if add_rows:
        md += ["", "## C3: additivity (calibration PPL vs summed S)", "",
               "| model | n off / on | rho off | rho on | rho on (>= 2 clustered units) | rho on - off [95 % CI] | "
               "alpha clustered (n) | alpha other (n) |", "|---|---|---|---|---|---|---|---|"]
        for r in add_rows:
            md.append(f"| {r['model']} | {r['n_off']} / {r['n_on']} | {r['rho_off']:.3f} | {r['rho_on']:.3f} | "
                      f"{r['rho_on_multi']:.3f} (n={r['n_on_multi']}) | {r['diff']:+.3f} [{r['ci_lo']:+.3f}, "
                      f"{r['ci_hi']:+.3f}] | {f3(r.get('alpha_clustered_mean'))} ({r.get('alpha_clustered_n')}) | "
                      f"{f3(r.get('alpha_other_mean'))} ({r.get('alpha_other_n')}) |")
    md += ["", "## Verdicts", ""]
    for k in ("C1", "C2", "C3", "C4", "C5", "C6"):
        if V.get(k):
            md.append(f"- **{k}: {V[k]['verdict']}** - " + json.dumps({a: b for a, b in V[k].items()
                                                                        if a not in ("verdict", "rows")}, default=str))
    (root / "STEP2_CLUSTER_REPORT.md").write_text("\n".join(md))
    print("\n".join(md))


# ------------------------------------------------------------------------------ report
def fmt_inf(v, f):
    return "-" if v in (None, "") or (isinstance(v, float) and math.isinf(v)) else f(v)


def report():
    rows, md = [], ["# Step 2 - budget-driven joint allocation (N2): results", ""]
    for name in C.MODELS:
        d = C.OUT / name
        if not (d / "summary.json").exists():
            continue
        summ = json.loads((d / "summary.json").read_text())
        recs = [json.loads((d / f"{s}.json").read_text()) for s in
                [f"{dv}_{kv}" for dv, kv in C.DEVICE_SCENARIOS] + [s[0] for s in C.SWEEP_SCENARIOS]
                if (d / f"{s}.json").exists()]
        md += [f"## {name}", "",
               f"FP32 PPL: calibration {summ['base_ppl']['calib']:.3f}, held-out {summ['base_ppl']['eval']:.3f} "
               f"({summ['tokens']['eval']:,} tokens). PPL evaluations: {summ['evals']['calib']} calibration, "
               f"{summ['evals']['eval']} held-out.", "",
               "| scenario | F MB | RAM KB | T ms | method | storage MB | RAM KB | ms/token | sum S | val PPL | dPPL | ILP / refine |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in recs:
            for m in ("uniform", "ilp", "ilp_refined"):
                v = r["methods"].get(m)
                head = (f"| {r['scenario']} | {r['F'] / 2**20:.2f} | {fmt_inf(r['ram'], lambda x: f'{x / 1024:.0f}')} | "
                        f"{fmt_inf(r['T'], lambda x: f'{x:.2f}')} | {m} |")
                row = dict(model=name, scenario=r["scenario"], kind=r["kind"], kv=r["kv"], lut_device=r["lut_device"],
                           F_bytes=r["F"], ram_bytes=r["ram"], T_ms=r["T"], method=m)
                if v is None:
                    status = r.get("ilp", {}).get("status", "") if m != "uniform" else "none fits"
                    md.append(head + f" - | - | - | - | - | - | {status} |")
                    rows.append(dict(row, status=status))
                    continue
                note = (f"{v.get('status', '')} {v.get('solve_s', 0):.2f}s" if m == "ilp" else
                        f"{v['refine_calib_evals']} evals {v['refine_s']:.0f}s, rho(S,PPL) {v['spearman_Spred_vs_calib_ppl']:.2f}"
                        if m == "ilp_refined" else f"INT{v['bits']}" if v["bits"] < 32 else "FP32")
                md.append(head + f" {v['storage_bytes'] / 2**20:.3f} | {v['ram_bytes'] / 1024:.0f} | {v['latency_ms']:.3f} | "
                          f"{v['S_pred']:.3e} | {v['val_ppl']:.3f} | {v['dppl']:+.3f} | {note} |")
                rows.append(dict(row, status="ok", storage_bytes=v["storage_bytes"], ram_bytes_used=v["ram_bytes"],
                                 latency_ms=v["latency_ms"], S_pred=v["S_pred"], calib_ppl=v["calib_ppl"],
                                 val_ppl=v["val_ppl"], dppl=v["dppl"],
                                 allocation=" ".join(x["name"] for x in v["layers"])))
        md += ["", "Refined allocation per scenario (layer -1 = tied embedding / classifier, then layers 0..L-1;"
               " aXhY_mZ[rR] = attention X bits with Y heads, MLP Z bits [SVD rank R]):", ""]
        for r in recs:
            v = r["methods"].get("ilp_refined")
            if v:
                md.append(f"- **{r['scenario']}**: `{' | '.join(x['name'] for x in v['layers'])}`")
        md.append("")
    keys = ["model", "scenario", "kind", "kv", "lut_device", "F_bytes", "ram_bytes", "T_ms", "method", "status",
            "storage_bytes", "ram_bytes_used", "latency_ms", "S_pred", "calib_ppl", "val_ppl", "dppl", "allocation"]
    with open(C.OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (C.OUT / "STEP2_REPORT.md").write_text("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.MODELS)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--runs", nargs="+", choices=list(RUNS), help="clustering runs (STEP2_CLUSTER_PLAN.md) -> CLUSTER_OUT")
    ap.add_argument("--scale-bytes", type=int, choices=(2, 4), help="override the run's scale bytes")
    ap.add_argument("--lut-device", help="override the run's LUT device (lut_<device>_per_layer.csv)")
    ap.add_argument("--score", choices=("out_err", "kl"), help="override the run's score")
    ap.add_argument("--uniform-all", action="store_true", help="K4: evaluate every uniform format (with the first run)")
    ap.add_argument("--additivity", action="store_true", help="C3: summed S vs calibration PPL, with / without clustering")
    ap.add_argument("--cluster-report", action="store_true", help="checks, paired CIs and verdicts of the runs")
    ap.add_argument("--refine-both", action="store_true",
                    help="clustering on: also refine from the clustering-off ILP solution (STEP2_CLUSTER_VALIDATION_PLAN.md)")
    ap.add_argument("--eval-set", choices=("step1_512", "step0_rest"), help="held-out set (default: Step 1's 512 windows)")
    ap.add_argument("--reeval", nargs="+", metavar="RUN_DIR", help="evaluate stored allocations on --eval-set, no re-solve")
    a = ap.parse_args()
    C.OUT.mkdir(parents=True, exist_ok=True)
    if a.refine_both:
        C.REFINE_BOTH = True
    if a.eval_set:
        C.EVAL_SET = a.eval_set
    if a.report:
        return report()
    if a.cluster_report:
        return cluster_report()
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    if a.additivity:
        for name in a.models:
            additivity(name)
        return
    if a.reeval:
        for name in a.models:
            reeval(a.reeval, name)
        return
    if a.runs:
        for name in a.models:
            for i, rn in enumerate(a.runs):
                run = dict(name=rn, **RUNS[rn])
                if C.REFINE_BOTH:
                    assert run["cluster"], f"--refine-both needs a clustering-on run, not {rn}"
                    run.update(name=f"{rn}_both", refine_both=True)
                for k, v in (("scale_bytes", a.scale_bytes), ("lut_device", a.lut_device), ("score", a.score)):
                    if v is not None:
                        run[k] = v
                run_model(name, run, uniform_all=a.uniform_all and i == 0)
        return
    for name in a.models:
        run_model(name)


if __name__ == "__main__":
    main()
