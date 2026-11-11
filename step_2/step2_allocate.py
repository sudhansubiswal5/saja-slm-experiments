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
import time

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
def load_scores(name):
    S = {(int(r["layer"]), r["component"], r["option"]): float(r["out_err"])
         for r in csv.DictReader(open(C.STEP1_RESULTS / name / "sensitivity_table.csv"))}
    summ = json.loads((C.STEP1_RESULTS / name / "summary.json").read_text())
    order = {int(k): v for k, v in summ["head_order_least_sensitive_first"].items()}
    return S, order


def lut_device_for(dev):
    return dev if (C.STEP0_RESULTS / "latency_lut" / f"lut_{dev}_per_layer.csv").exists() else C.FALLBACK_LUT_DEVICE


def load_lut(dev, name):
    return {(int(r["layer"]), r["component"], r["option"]): float(r["latency_us"])
            for r in csv.DictReader(open(C.STEP0_RESULTS / "latency_lut" / f"lut_{dev}_per_layer.csv"))
            if r["model"] == name}


# ------------------------------------------------------------------------------ option space
def mat_bytes(rows, cols, bits):
    n = rows * cols
    return n * bits // 8 + (0 if bits == 32 else n // C.GS * C.SCALE_BYTES)


def kv_bytes(h, hd, kv_bits, ctx):
    """K and V cache of one layer with h heads (keys per-channel, values per-token scales; Step 0 format)."""
    return 2 * ctx * h * hd * kv_bits // 8 + (0 if kv_bits == 32 else (h * hd + ctx) * 4)


def act_bytes(cfg, ctx):  # run.c RunState buffers (Step 0)
    return 4 * (4 * cfg.dim + 2 * cfg.hidden_dim + cfg.n_heads * ctx + cfg.vocab_size)


def build_groups(cfg, S, lut, kv):
    """groups[0] = tied embedding / classifier (layer -1), groups[1 + l] = transformer layer l.
    Every option: S (additive Step 1 cost), storage (bytes), lat (ms/token), kv (bytes)."""
    d, hd, hid, H, V = cfg.dim, cfg.head_dim, cfg.hidden_dim, cfg.n_heads, cfg.vocab_size
    kv_bits, ctx = C.KV_SCHEMES[kv]
    ranks = svd_ranks(cfg)
    assert all(r % C.GS == 0 for r in ranks) and hid % C.GS == 0 and d % C.GS == 0 and hd % C.GS == 0
    head = [dict(name=f"w{b}", layer=-1, head_bits=b, S=0.0 if b == 32 else S[(-1, "head", f"w{b}")],
                 storage=mat_bytes(V, d, b) + 4 * d, lat=lut[(-1, "head", f"w{b}")] / 1000, kv=0)
            for b in C.WEIGHT_BITS]
    groups = [head]
    for l in range(cfg.n_layers):
        attn = []
        for b in C.WEIGHT_BITS:
            for h in range(H, 0, -1):
                w = h * hd
                attn.append(dict(attn_bits=b, heads=h,
                                 S=(0.0 if b == 32 else S[(l, "attn", f"w{b}")]) + (0.0 if h == H else S[(l, "attn", f"heads{h}")]),
                                 storage=3 * mat_bytes(w, d, b) + mat_bytes(d, w, b),
                                 lat=lut[(l, "attn", f"w{b}_kv{kv_bits}_heads{h}")] / 1000,
                                 kv=kv_bytes(h, hd, kv_bits, ctx)))
        mlp = []
        for b in C.WEIGHT_BITS:
            for r in [0, *ranks]:
                st = (2 * mat_bytes(hid, d, b) + mat_bytes(d, hid, b) if r == 0 else
                      2 * (mat_bytes(hid, r, b) + mat_bytes(r, d, b)) + mat_bytes(d, r, b) + mat_bytes(r, hid, b))
                mlp.append(dict(mlp_bits=b, svd=r,
                                S=(0.0 if b == 32 else S[(l, "mlp", f"w{b}")]) + (0.0 if r == 0 else S[(l, "mlp", f"svd{r}")]),
                                storage=st, lat=lut[(l, "mlp", f"w{b}_full" if r == 0 else f"w{b}_svd{r}")] / 1000))
        opts = [dict(name=f"a{a['attn_bits']}h{a['heads']}_m{m['mlp_bits']}" + (f"r{m['svd']}" if m["svd"] else ""),
                     layer=l, drop=False, attn_bits=a["attn_bits"], heads=a["heads"], mlp_bits=m["mlp_bits"], svd=m["svd"],
                     S=a["S"] + m["S"], storage=a["storage"] + m["storage"] + 2 * d * 4,
                     lat=a["lat"] + m["lat"], kv=a["kv"]) for a in attn for m in mlp]
        opts.append(dict(name="drop", layer=l, drop=True, S=S[(l, "block", "drop")], storage=0, lat=0.0, kv=0))
        groups.append(opts)
    return groups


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
    def __init__(self, cfg, S, lut, kv, F, ram, T, weights_in_ram):
        self.full = full = build_groups(cfg, S, lut, kv)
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


class Evaluator:
    def __init__(self, name, head_order):
        import tensorflow as tf
        from llama2c_format import read_model_bin
        from llama_tf import LlamaTF

        self.tf, self.order = tf, head_order
        self.cfg, self.w = read_model_bin(C.STEP0_RESULTS / "models" / f"{name}.bin", name)
        self.model = LlamaTF(self.cfg).from_numpy(self.w)
        self.current = {}       # layer -> option name currently assigned
        self.factors = {}       # (layer, matrix, r) -> SVD factors
        self.n_evals = {"calib": 0, "eval": 0}
        B = C.PPL_BATCH
        z = np.load(C.STEP0_RESULTS / "data" / "calibration.npz")
        tok = z["tokens"].astype(np.int32)
        m = (np.arange(tok.shape[1])[None, :] < z["lengths"][:, None]).astype(np.float32)
        self.data = {"calib": [(tf.constant(tok[i:i + B, :-1]), tf.constant(tok[i:i + B, 1:]), tf.constant(m[i:i + B, 1:]))
                               for i in range(0, len(tok), B)]}
        ev = np.load(C.STEP1_RESULTS / "data" / "eval_windows.npz")
        self.data["eval"] = [(tf.constant(ev["x"][i:i + B]), tf.constant(ev["y"][i:i + B]),
                              tf.ones(ev["y"][i:i + B].shape, tf.float32)) for i in range(0, len(ev["x"]), B)]
        self.tokens = {k: int(sum(float(tf.reduce_sum(b[2])) for b in v)) for k, v in self.data.items()}

        @tf.function(reduce_retracing=True)
        def nll(x, y, msk):
            ce = tf.nn.sparse_softmax_cross_entropy_with_logits(y, self.model(x))
            return tf.reduce_sum(ce * msk)
        self._nll = nll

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
            out[k] = a[k] if o["attn_bits"] == 32 else quantize(a[k], o["attn_bits"])
        for k in MLP:
            b, r = o["mlp_bits"], o["svd"]
            if r:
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
                self.model.tok_embeddings.assign(e if o["head_bits"] == 32 else quantize(e, o["head_bits"]))
            else:
                blk = self.model.blocks[o["layer"]]
                for k, v in self.layer_mats(o).items():
                    getattr(blk, k).assign(v)
            self.current[o["layer"]] = o["name"]

    def ppl(self, opts, which="calib"):
        self.apply(opts)
        tot = sum(float(self._nll(x, y, m)) for x, y, m in self.data[which])
        self.n_evals[which] += 1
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


# ------------------------------------------------------------------------------ one model
def describe(P, opts, order, cfg):
    rows = []
    for o in opts:
        r = {k: o.get(k, "") for k in ("layer", "name", "attn_bits", "heads", "mlp_bits", "svd", "head_bits")}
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


def uniform_baseline(P, cfg):
    """Best uniform setting (same bits everywhere, all heads, full MLP, no drop) that meets the budget."""
    best = None
    for b in C.WEIGHT_BITS:
        nm = [f"w{b}"] + [f"a{b}h{cfg.n_heads}_m{b}"] * cfg.n_layers
        opts = [next(o for o in grp if o["name"] == n) for grp, n in zip(P.full, nm)]
        t = P.totals(opts)
        if P.feasible(t) and (best is None or t["S"] < best[1]["S"]):
            best = (opts, t, b)
    return best


def run_model(name):
    cfg = C0.MODELS[name]
    S, order = load_scores(name)
    E = Evaluator(name, order)
    out_dir = C.OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    ident_lut = load_lut(C.FALLBACK_LUT_DEVICE, name)
    ident = Problem(cfg, S, ident_lut, "kv32", INF, INF, INF, False).identity
    base = {"calib": E.ppl(ident, "calib"), "eval": E.ppl(ident, "eval")}
    print(f"=== {name}: base PPL calib {base['calib']:.4f}, held-out {base['eval']:.4f} "
          f"({E.tokens['eval']:,} tokens)", flush=True)
    records = []
    for sc in scenarios(name, cfg, S):
        t0 = time.time()
        P = Problem(cfg, S, load_lut(sc["lut_device"], name), sc["kv"], sc["F"], sc["ram"], sc["T"], sc["weights_in_ram"])
        rec = dict(model=name, **sc, n_options=P.n_options_full, n_options_after_pruning=sum(len(g) for g in P.groups),
                   act_bytes=P.act, base_calib_ppl=base["calib"], base_val_ppl=base["eval"], methods={})
        ram_s = "inf" if sc["ram"] == INF else f"{sc['ram'] / 1024:.0f} KB"
        print(f"--- {name} {sc['scenario']}: F {sc['F'] / 2**20:.3f} MB, RAM {ram_s}, T {sc['T']:.3f} ms "
              f"({sc['lut_device']} LUT), {sc['kv']}; options {rec['n_options']} -> "
              f"{rec['n_options_after_pruning']} after removing dominated ones", flush=True)

        def record(method, a, extra=None):
            opts = list(a) if isinstance(a[0], dict) else P.opts(a)
            t = P.totals(opts)
            pc, pv = E.ppl(opts, "calib"), E.ppl(opts, "eval")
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
        rec["scenario_s"] = time.time() - t0
        (out_dir / f"{sc['scenario']}.json").write_text(json.dumps(rec, indent=2, default=float))
        records.append(rec)
    (out_dir / "summary.json").write_text(json.dumps(dict(model=name, config=cfg.to_dict(), base_ppl=base,
                                                          evals=E.n_evals, tokens=E.tokens), indent=2))
    print(f"=== {name} done", flush=True)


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
