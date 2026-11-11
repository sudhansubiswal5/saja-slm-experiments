"""Step 6 - Tier 1 revision experiments for the SAJA paper (reviewer risk sheet), on the Step 0-4 models and code.

Parts per model (all on the same held-out windows / calibration stories as Steps 1-4):
  A  proxies   KL(logits), diagonal empirical Fisher, weight MSE for every Step 1 option (+ random in the report),
               next to the Step 1 scores (S, block-local error, block influence, saliency, Hessian) and true dPPL (R8)
  B  fidelity  multi-layer fidelity: budgeted (noisy-cost ILP) and random full allocations; Spearman rho between
               each summed proxy and the measured held-out PPL (R5)
  D  mcu       MCU budget re-solved with the exact runtime-file storage model and the extended KV candidate set;
               selection by calibration PPL; the selected allocation is assembled to a new .saja file (R6)
  C  hessian   Hessian-trace ILP (HAWQ-v3 style, same option space) at the storage sweeps and the MCU budget,
               plain and with our refinement, against the S ILP and SAJA (R2, R3)
  E  seq       joint vs sequential at the MCU budget: weights-then-cache, cache-then-weights (R3)
  F  perwin    per-window NLL, top-1 agreement and KL to FP32 of every configuration reported in the paper and of
               the new ones -> bootstrap CIs in the report (M1, R9)

Usage:
    python step6_tier1.py --models tinystories-1m --parts A B D C E F
    python step6_tier1.py --report
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict

import numpy as np

import step6_config as C  # noqa: I001  (sets the environment for the earlier steps first)
import runtime_size as RS
import step2_allocate as S2
import step3_kv as S3
import step4_assemble as S4

KV = C.KV
FP32 = KV("fp32")
KB = 1024.0
INF = float("inf")
ORIG_KV_BYTES = S2.kv_bytes
STEP1_PROXIES = ("out_err", "out_err_local", "block_influence", "saliency", "hessian_score")
NEW_PROXIES = ("kl", "fisher", "wmse")
PROXIES = STEP1_PROXIES + NEW_PROXIES


def jdump(obj):
    return json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def cfg_of(name):
    return C.C0.MODELS[name]


def mdir(name):
    d = C.OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def budgets():
    return json.loads(S2.C.BUDGETS_FILE.read_text())["devices"]


# ============================================================================== proxy score tables
def proxy_scores(name):
    """{proxy: {(layer, component, option): value}} for every proxy (Step 1 columns + the Step 6 part A table)."""
    rows = list(csv.DictReader(open(C.STEP1_RESULTS / name / "sensitivity_table.csv")))
    out = {p: {(int(r["layer"]), r["component"], r["option"]): float(r[p]) for r in rows} for p in STEP1_PROXIES}
    f = C.OUT / "proxies" / name / "proxies.csv"
    if f.exists():
        prow = list(csv.DictReader(open(f)))
        for p in NEW_PROXIES:
            out[p] = {(int(r["layer"]), r["component"], r["option"]): float(r[p]) for r in prow}
    return out


# ============================================================================== KV term + runtime storage model
def set_kv(kv):
    """Step 2's KV term = the exact Step 3 byte model of `kv` (as step3_kv.step2_rerun does)."""
    S2.C.KV_SCHEMES[kv.name] = (kv.lut_kv_bits(), kv.capacity())
    S2.kv_bytes = lambda h, hd, bits, ctx, kv=kv: S3.kv_layer_bytes(kv, h, hd)  # noqa: E731


def restore_kv():
    S2.kv_bytes = ORIG_KV_BYTES


class RTProblem(S2.Problem):
    """Step 2's Problem with storage = exact bytes of the SAJA runtime file (.sajb) instead of weights + norms.

    Per-option bytes come from runtime_size.py (blobs + tensor descriptors); the fixed part (header, layer and
    buffer tables, final norm, RoPE tables of the cache capacity, 32 B alignment bound) is moved into the budget."""

    def __init__(self, cfg, S, lut, kv, F, ram, T, weights_in_ram):
        set_kv(kv)
        d, hd, hid, V = cfg.dim, cfg.head_dim, cfg.hidden_dim, cfg.vocab_size
        orig = S2.build_groups

        def bg(cfg_, S_, lut_, kvname):
            groups = orig(cfg_, S_, lut_, kvname)
            for o in groups[0]:
                o["storage"] = RS.head_bytes(o["head_bits"], V, d)
            for g in groups[1:]:
                for o in g:
                    o["storage"] = RS.layer_bytes(o, d, hid, hd, kv.k_bits, kv.k_out_frac)
            return groups

        S2.build_groups = bg
        try:
            super().__init__(cfg, S, lut, kv.name, F, ram, T, weights_in_ram)
        finally:
            S2.build_groups = orig
        self.kvs = kv
        self.fixed = RS.fixed_bytes(cfg.n_layers, d, hd, RS.capacity(asdict(kv), C.SEQ_LEN))
        self.F_device = F
        if F < INF:
            self.F = F - self.fixed + S2.HEADER_BYTES   # totals() adds HEADER_BYTES; fixed replaces it


def runtime_bytes(cfg, names, kv):
    return RS.file_bytes(list(names), cfg.to_dict(), asdict(kv))


# ============================================================================== evaluator (Step 2 + KV simulation)
class KVEval(S2.Evaluator):
    """Step 2's Evaluator with the model replaced by Step 3's KV simulation (as step3_kv.step2_rerun):
    every PPL includes the KV-cache error of self.kv; key scales are re-calibrated when the weights change."""

    def __init__(self, name, order):
        super().__init__(name, order)
        tf = self.tf
        self.sim = S3.KVSim(self.cfg, self.w, C.SEQ_LEN)
        self.model, self.kv = self.sim, FP32
        self._nll = lambda x, y, m: self.sim.nll_fn(self.kv)(x, y, m)
        nb = C.FID_WINDOWS // S2.C.PPL_BATCH
        self.data["eval128"] = self.data["eval"][:nb]
        self.tokens["eval128"] = int(sum(float(tf.reduce_sum(b[2])) for b in self.data["eval128"]))
        self.n_evals["eval128"] = 0

    def apply(self, opts):
        before = dict(self.current)
        super().apply(opts)
        if self.current != before:
            self.sim.weights_version += 1

    def ppl(self, opts, which="calib"):
        self.apply(opts)
        self.sim.calibrate(self.kv, self.data["calib"])
        return super().ppl(opts, which)

    def measure(self, opts, kv, which=("calib", "eval")):
        old, self.kv = self.kv, kv
        r = {w: self.ppl(opts, w) for w in which}
        self.kv = old
        return r

    def reset(self):
        """Back to the FP32 weights in every variable (after a file was loaded with load_dense)."""
        S4.load_dense(self.sim, {"tok_embeddings": self.w["tok_embeddings"], "norm": self.w["norm"],
                                 **{k: self.w[k] for k in S4.BLOCK}})
        self.current = {}


def opts_by_name(P, names):
    by = [{o["name"]: o for o in g} for g in P.full]
    return [by[g][n] for g, n in enumerate(names)]


def names_of(opts):
    return [o["name"] for o in opts]


# ============================================================================== A. proxies
def part_proxies(name):
    import tensorflow as tf
    import step1_profile as S1

    out = C.OUT / "proxies"

    @tf.function(reduce_retracing=True)
    def _kl(l0, l1, m):
        lp0, lp1 = tf.nn.log_softmax(l0, -1), tf.nn.log_softmax(l1, -1)
        kl = tf.reduce_sum(tf.exp(lp0) * (lp0 - lp1), -1)
        return tf.stack([tf.reduce_sum(kl * m), tf.reduce_sum(m)])

    class ProxyProfiler(S1.Profiler):
        def run(self):
            t0 = time.time()
            self.fisher = self.fisher_diag()
            self.timing["fisher_s"] = time.time() - t0
            super().run()

        def fisher_diag(self):
            m = self.model
            keys = [(-1, "tok_embeddings")] + [(l, k) for l in range(self.cfg.n_layers) for k in S1.MATS]
            tvars = [m.tok_embeddings] + [getattr(m.blocks[l], k) for l, k in keys[1:]]
            acc = [tf.Variable(tf.zeros(v.shape, tf.float32), trainable=False) for v in tvars]

            @tf.function(reduce_retracing=True)
            def step(x, y, msk):
                with tf.GradientTape() as t:
                    ce = tf.nn.sparse_softmax_cross_entropy_with_logits(y, m(x))
                    loss = tf.reduce_sum(ce * msk) / tf.maximum(tf.reduce_sum(msk), 1.0)
                for a, g in zip(acc, t.gradient(loss, tvars)):
                    a.assign_add(tf.square(tf.convert_to_tensor(g)))

            tok, msk = S1.load_calibration(self.n_profile)
            for i in range(len(tok)):  # per-sequence gradients -> empirical Fisher diagonal
                step(tf.constant(tok[i:i + 1, :-1]), tf.constant(tok[i:i + 1, 1:]), tf.constant(msk[i:i + 1, 1:]))
            return {k: a.numpy().astype(np.float64) / len(tok) for k, a in zip(keys, acc)}

        def forward_metrics(self, layer):
            acc = np.zeros(9)
            for (t, msk), (hs0, lg0) in zip(self.batches, self.base):
                hs, lg = self._fwd(t)
                g = S1._stats(lg0, lg, msk).numpy()
                loc = g if layer < 0 else S1._stats(hs0[layer], hs[layer], msk).numpy()
                acc += [*g, *loc, float(tf.reduce_sum(msk)), *_kl(lg0, lg, msk).numpy()]
                self.passes["profile_forward_batches"] += 1
            return {"out_err": acc[0] / acc[1], "out_err_local": acc[3] / acc[4], "block_influence": acc[5] / acc[6],
                    "kl": acc[7] / acc[8]}

        def measure(self, layer, component, option, family, new, detail=""):
            ref = {"tok_embeddings": self.w["tok_embeddings"]} if layer < 0 else self.orig[layer]
            fis = wm = 0.0
            for k, v in new.items():
                d2 = (ref[k].astype(np.float64) - v) ** 2
                fis += float(np.sum(self.fisher[(layer, k)] * d2))
                wm += float(np.sum(d2))
            row = super().measure(layer, component, option, family, new, detail)
            row["fisher"], row["wmse"] = fis, wm
            return row

    t0 = time.time()
    pr = ProxyProfiler(name, n_profile=S1.C.N_PROFILE, scores_only=True, out_dir=out)
    pr.run()
    fields = ["model", "layer", "component", "option", "family", "out_err", "out_err_local", "block_influence",
              "saliency", "kl", "fisher", "wmse"]
    with open(out / name / "proxies.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: r[k] for k in fields} for r in pr.rows)
    # reproducibility of S against Step 1
    s1 = {(int(r["layer"]), r["component"], r["option"]): float(r["out_err"])
          for r in csv.DictReader(open(C.STEP1_RESULTS / name / "sensitivity_table.csv"))}
    rel = max(abs(r["out_err"] - s1[(r["layer"], r["component"], r["option"])]) / max(s1[(r["layer"], r["component"],
              r["option"])], 1e-30) for r in pr.rows)
    res = dict(n_options=len(pr.rows), timing_s={k: round(v, 2) for k, v in pr.timing.items()},
               max_rel_diff_S_vs_step1=rel, seconds=time.time() - t0)
    print(f"[A] {name}: {len(pr.rows)} options, timing {res['timing_s']}, S vs Step 1 max rel diff {rel:.2e}", flush=True)
    return res


# ============================================================================== B. multi-layer fidelity
def part_fidelity(name, E):
    cfg = cfg_of(name)
    restore_kv()
    E.kv = FP32
    PS = proxy_scores(name)
    lut = S2.load_lut(S2.C.FALLBACK_LUT_DEVICE, name)
    P = S2.Problem(cfg, PS["out_err"], lut, "kv8", INF, INF, INF, False)
    val = {p: [{o["name"]: o["S"] for o in g} for g in S2.build_groups(cfg, Sp, lut, "kv8")] for p, Sp in PS.items()}
    full_storage = P.totals(P.identity)["storage"]
    rng = np.random.default_rng(C.SEED)
    samples, seen = [], set()
    for frac in C.FID_BUDGETS:
        Pb = S2.Problem(cfg, PS["out_err"], lut, "kv8", frac * full_storage, INF, INF, False)
        n, tries = 0, 0
        while n < C.FID_PER_BUDGET and tries < 6 * C.FID_PER_BUDGET:
            tries += 1
            cost = [[o["S"] * float(np.exp(rng.normal(0.0, C.FID_NOISE_SIGMA))) for o in g] for g in Pb.groups]
            sol = S2.solve_ilp(Pb, cost)[0]
            if sol["alloc"] is None:
                continue
            nm = tuple(names_of(Pb.opts(sol["alloc"])))
            if nm in seen:
                continue
            seen.add(nm)
            samples.append(dict(pool=f"F{round(frac * 100)}", names=list(nm)))
            n += 1
    for _ in range(C.FID_RANDOM):
        nm = tuple(g[int(rng.integers(len(g)))]["name"] for g in P.full)
        if nm not in seen:
            seen.add(nm)
            samples.append(dict(pool="random", names=list(nm)))
    t0 = time.time()
    for s in samples:
        opts = opts_by_name(P, s["names"])
        s["storage_frac"] = P.totals(opts)["storage"] / full_storage
        s["ppl"] = E.ppl(opts, "eval128")
        for p in PS:
            s["sum_" + p] = float(sum(val[p][g][n] for g, n in enumerate(s["names"])))
    base = E.ppl(P.identity, "eval128")
    print(f"[B] {name}: {len(samples)} allocations measured in {time.time() - t0:.0f} s (FP32 PPL on "
          f"{C.FID_WINDOWS} windows {base:.4f})", flush=True)
    return dict(windows=C.FID_WINDOWS, fp32_ppl=base, samples=samples)


# ============================================================================== D. MCU budget re-solve
def part_mcu(name, E, order):
    import tensorflow as tf

    cfg = cfg_of(name)
    S, _ = S2.load_scores(name)
    b = budgets()[C.MCU]
    lut = S2.load_lut(S2.lut_device_for(b["lut_device"]), name)
    F, M, T = b["storage_F_bytes"], b["ram_S_bytes"], b["latency_T_ms_per_token"]
    recs = []
    for kv in C.ALL_SCHEMES:
        t0 = time.time()
        P = RTProblem(cfg, S, lut, kv, F, M, T, b["weights_in_ram"])
        E.kv = kv
        sol = S2.solve_ilp(P, [[o["S"] for o in g] for g in P.groups])[0]
        rec = dict(scheme=asdict(kv), ilp_status=sol["status"], act_bytes=P.act, fixed_bytes=P.fixed)
        if sol["alloc"] is None:
            print(f"[D] {name} {kv.name}: ILP {sol['status']}", flush=True)
            recs.append(rec)
            continue
        a, _, log, seen = S2.refine(P, E, sol["alloc"])
        for tag, alloc in (("ilp", sol["alloc"]), ("ilp_refined", a)):
            opts = P.opts(alloc)
            t = P.totals(opts)
            nm = names_of(opts)
            rec[tag] = dict(names=nm, file_bytes=runtime_bytes(cfg, nm, kv), ram_bytes=t["ram"],
                            kv_bytes=sum(o["kv"] for o in opts), latency_ms=t["lat"], S_pred=t["S"],
                            feasible=P.feasible(t), weights_only=E.measure(opts, FP32), with_kv=E.measure(opts, kv),
                            layers=S2.describe(P, opts, order, cfg))
            rec[tag]["file_within_budget"] = rec[tag]["file_bytes"] <= F
        rec["k_scales"] = dict(scale=E.sim.k_scale.numpy().tolist(), qmax=E.sim.k_qmax.numpy().tolist())
        rec["refine_log"], rec["seconds"] = log, time.time() - t0
        r = rec["ilp_refined"]
        print(f"[D] {name} {kv.name}: file {r['file_bytes']:,} B (<= {F:,}: {r['file_within_budget']}), RAM "
              f"{r['ram_bytes'] / KB:.1f} KB, calib {r['with_kv']['calib']:.4f}, val {r['with_kv']['eval']:.4f}  "
              f"[{' '.join(nm)}]  {rec['seconds']:.0f} s", flush=True)
        recs.append(rec)
    restore_kv()
    ok = [r for r in recs if "ilp_refined" in r and r["ilp_refined"]["feasible"] and r["ilp_refined"]["file_within_budget"]]
    sel = min(ok, key=lambda r: r["ilp_refined"]["with_kv"]["calib"])
    bounded = [r for r in ok if r["scheme"]["window"]]
    sel_b = min(bounded, key=lambda r: r["ilp_refined"]["with_kv"]["calib"]) if bounded else None
    out = dict(budget=dict(F=F, ram=M, T=T), records=recs, selected=sel["scheme"]["name"],
               selected_bounded=sel_b["scheme"]["name"] if sel_b else None)
    # Step 4 hand-off (same format as Step 3's kv_for_step4_esp32s3.json) + assembled training-free file(s)
    data, ntok, _, long_ids = S3.load_data(tf)
    w0 = E.w
    for tag, r in (("selected", sel), ("selected_bounded", sel_b)):
        if r is None or (tag == "selected_bounded" and r is sel):
            continue
        m = r["ilp_refined"]
        hand = dict(model=name, device=C.MCU, selected_by=f"{tag}: lowest calibration PPL with the KV cache simulated "
                    "(runtime-file storage model, extended candidate set)", scheme=r["scheme"], allocation=m["layers"],
                    kv_bytes=m["kv_bytes"], ram_bytes=m["ram_bytes"], storage_bytes=m["file_bytes"],
                    val_ppl=m["with_kv"]["eval"], k_scales=r["k_scales"])
        (mdir(name) / f"kv_for_step4_{C.MCU}_{tag}.json").write_text(jdump(hand))
        kv = KV(**r["scheme"])
        conf = dict(config=f"{C.MCU}_v6" + ("" if tag == "selected" else "_bounded"), source=f"Step 6 part D ({tag})",
                    kv=kv, layers=m["layers"], ref=dict(val_ppl_with_kv=m["with_kv"]["eval"]),
                    ref_k_scales=r["k_scales"])
        A = S4.parse_alloc(m["layers"], cfg)
        sim4 = S3.KVSim(cfg, w0, max(C.SEQ_LEN, S4.C.DECODER_TOKENS))
        ids = (long_ids[0] if long_ids is not None
               else np.concatenate([bb[0].numpy()[0] for bb in data["eval"]]))[:S4.C.DECODER_TOKENS + 1]
        out[f"assembled_{tag}"] = S4.assemble("training_free", name, cfg, w0, conf, A, S4.master_params(w0, A, cfg),
                                              sim4, data, ntok, ids, mdir(name), sample=False)
        out[f"assembled_{tag}"]["runtime_file_bytes"] = runtime_bytes(cfg, A["names"], kv)
        del sim4
    print(f"[D] {name}: selected {out['selected']} (bounded: {out['selected_bounded']})", flush=True)
    return out


def mcu_record(mcu, scheme):
    return next(r for r in mcu["records"] if r["scheme"]["name"] == scheme)


# ============================================================================== C. Hessian-trace ILP
def part_hessian(name, E, order, mcu):
    cfg = cfg_of(name)
    PS = proxy_scores(name)
    S, Sh = PS["out_err"], PS["hessian_score"]
    out = []
    restore_kv()
    lut = S2.load_lut(S2.C.FALLBACK_LUT_DEVICE, name)
    for sc in S2.scenarios(name, cfg, S):
        if sc["kind"] != "sweep":
            continue
        E.kv = FP32
        P = S2.Problem(cfg, Sh, lut, sc["kv"], sc["F"], sc["ram"], sc["T"], False)
        sol = S2.solve_ilp(P, [[o["S"] for o in g] for g in P.groups])[0]
        rec = dict(scenario=sc["scenario"], F=sc["F"], T=sc["T"], status=sol["status"])
        if sol["alloc"] is not None:
            a, _, log, _ = S2.refine(P, E, sol["alloc"])
            for tag, alloc in (("hessian_ilp", sol["alloc"]), ("hessian_ilp_refined", a)):
                opts = P.opts(alloc)
                t = P.totals(opts)
                rec[tag] = dict(names=names_of(opts), storage_bytes=t["storage"], latency_ms=t["lat"],
                                feasible=P.feasible(t), ppl=E.measure(opts, FP32), layers=S2.describe(P, opts, order, cfg))
            print(f"[C] {name} {sc['scenario']}: Hessian ILP val {rec['hessian_ilp']['ppl']['eval']:.4f}, + refine "
                  f"{rec['hessian_ilp_refined']['ppl']['eval']:.4f}", flush=True)
        out.append(rec)
    # MCU budget, same setting as part D's selection (runtime storage model, selected scheme)
    b = budgets()[C.MCU]
    kv = KV(**mcu_record(mcu, mcu["selected"])["scheme"])
    P = RTProblem(cfg, Sh, S2.load_lut(S2.lut_device_for(b["lut_device"]), name), kv, b["storage_F_bytes"],
                  b["ram_S_bytes"], b["latency_T_ms_per_token"], b["weights_in_ram"])
    E.kv = kv
    sol = S2.solve_ilp(P, [[o["S"] for o in g] for g in P.groups])[0]
    rec = dict(scenario=C.MCU, scheme=asdict(kv), status=sol["status"])
    if sol["alloc"] is not None:
        a, _, _, _ = S2.refine(P, E, sol["alloc"])
        for tag, alloc in (("hessian_ilp", sol["alloc"]), ("hessian_ilp_refined", a)):
            opts = P.opts(alloc)
            t = P.totals(opts)
            nm = names_of(opts)
            rec[tag] = dict(names=nm, file_bytes=runtime_bytes(cfg, nm, kv), ram_bytes=t["ram"], feasible=P.feasible(t),
                            weights_only=E.measure(opts, FP32), with_kv=E.measure(opts, kv),
                            layers=S2.describe(P, opts, order, cfg))
        print(f"[C] {name} MCU: Hessian ILP val {rec['hessian_ilp']['with_kv']['eval']:.4f}, + refine "
              f"{rec['hessian_ilp_refined']['with_kv']['eval']:.4f}", flush=True)
    out.append(rec)
    restore_kv()
    E.kv = FP32
    return out


# ============================================================================== E. joint vs sequential
def part_seq(name, E, order, mcu):
    cfg = cfg_of(name)
    S, _ = S2.load_scores(name)
    b = budgets()[C.MCU]
    lut = S2.load_lut(S2.lut_device_for(b["lut_device"]), name)
    F, M, T = b["storage_F_bytes"], b["ram_S_bytes"], b["latency_T_ms_per_token"]
    out = {}
    # (a) weights first: storage + latency only, cache ignored (FP32 cache in every evaluation, RAM unconstrained),
    #     worst-case fixed bytes (full-context RoPE tables); then the best cache scheme that fits RAM and storage
    E.kv = FP32
    P = RTProblem(cfg, S, lut, FP32, F, INF, T, b["weights_in_ram"])
    sol = S2.solve_ilp(P, [[o["S"] for o in g] for g in P.groups])[0]
    a, _, _, _ = S2.refine(P, E, sol["alloc"])
    opts = P.opts(a)
    nm = names_of(opts)
    heads = [o.get("heads", 0) if not o.get("drop") else 0 for o in opts[1:]]
    cands = []
    for kv in C.ALL_SCHEMES:
        kvb = sum(S3.kv_layer_bytes(kv, h, cfg.head_dim) for h in heads)
        ram = S2.act_bytes(cfg, kv.capacity()) + kvb
        fb = runtime_bytes(cfg, nm, kv)
        c = dict(scheme=kv.name, kv_bytes=kvb, ram_bytes=ram, file_bytes=fb, fits=bool(ram <= M and fb <= F))
        if c["fits"]:
            c["with_kv"] = E.measure(opts, kv)
        cands.append(c)
    fit = [c for c in cands if c["fits"]]
    best = min(fit, key=lambda c: c["with_kv"]["calib"]) if fit else None
    out["weights_then_cache"] = dict(names=nm, weights_only=E.measure(opts, FP32), candidates=cands,
                                     selected=best["scheme"] if best else None,
                                     with_kv=best["with_kv"] if best else None,
                                     min_ram_bytes=min(c["ram_bytes"] for c in cands))
    print(f"[E] {name} weights->cache: [{' '.join(nm)}] -> "
          + (f"{best['scheme']} val {best['with_kv']['eval']:.4f}" if best else
             f"no scheme fits (min RAM {out['weights_then_cache']['min_ram_bytes'] / KB:.1f} KB)"), flush=True)
    # (b) cache first: best scheme on the FP32 model among those whose cache with all heads fits the RAM budget,
    #     then the weights for that scheme (= part D's allocation for that scheme)
    restore_kv()
    P0 = S2.Problem(cfg, S, lut, "kv32", INF, INF, INF, False)
    sc = []
    for kv in C.ALL_SCHEMES:
        ram = S2.act_bytes(cfg, kv.capacity()) + S3.kv_layer_bytes(kv, cfg.n_heads, cfg.head_dim) * cfg.n_layers
        sc.append(dict(scheme=kv.name, ram_all_heads=ram, fits=bool(ram <= M),
                       fp32_with_kv=E.measure(P0.identity, kv, which=("calib",))["calib"]))
    fit = [s for s in sc if s["fits"]] or sc
    pick = min(fit, key=lambda s: s["fp32_with_kv"])
    r = mcu_record(mcu, pick["scheme"])
    out["cache_then_weights"] = dict(schemes=sc, selected=pick["scheme"],
                                     with_kv=r["ilp_refined"]["with_kv"] if "ilp_refined" in r else None,
                                     names=r["ilp_refined"]["names"] if "ilp_refined" in r else None)
    j = mcu_record(mcu, mcu["selected"])["ilp_refined"]
    out["joint"] = dict(selected=mcu["selected"], with_kv=j["with_kv"], names=j["names"])
    print(f"[E] {name} cache->weights: {pick['scheme']}; joint: {mcu['selected']} val {j['with_kv']['eval']:.4f}", flush=True)
    E.kv = FP32
    return out


# ============================================================================== F. per-window statistics
def perwin_fn(E, ref, kv):
    tf = E.tf

    def make():
        def f(x, y):
            lg = E.sim.forward(x, kv)
            lg0 = ref.forward(x, FP32)
            ce = tf.nn.sparse_softmax_cross_entropy_with_logits(y, lg)
            lp, lp0 = tf.nn.log_softmax(lg, -1), tf.nn.log_softmax(lg0, -1)
            kl = tf.reduce_sum(tf.exp(lp0) * (lp0 - lp), -1)
            agree = tf.cast(tf.equal(tf.argmax(lg, -1), tf.argmax(lg0, -1)), tf.float32)
            return tf.reduce_sum(ce, 1), tf.reduce_sum(agree, 1), tf.reduce_sum(kl, 1)
        return f
    return E.sim._fn(("perwin", kv), make)


def configs_for(name, R):
    """Every configuration reported in the paper (+ the new Step 6 ones): names- or file-based."""
    out = [dict(tag="fp32", group="reference", names="identity", kv=asdict(FP32)),
           dict(tag="pi_fp32_k8full", group="device", names="identity", kv=asdict(S4.C.RPI_KV),
                ref=None)]
    for sc in C.SWEEPS:
        rec = json.loads((C.STEP2_RESULTS / name / f"{sc}.json").read_text())
        for m in ("uniform", "ilp", "ilp_refined"):
            v = rec["methods"].get(m)
            if v:
                out.append(dict(tag=f"{sc}_{m}", group=sc, names=[x["name"] for x in v["layers"]], kv=asdict(FP32),
                                ref=v["val_ppl"]))
    s4 = json.loads((C.STEP4_RESULTS / name / "step4.json").read_text())
    for c in s4["configs"]:
        tf_ = c["training_free"]
        out.append(dict(tag=f"file_{c['config']}", group="file", file=tf_["file"],
                        ref=tf_["roundtrip"]["val_ppl_with_kv_from_file"]))
        kd = c.get("kd", {})
        if isinstance(kd, dict) and kd.get("assembled"):
            out.append(dict(tag=f"file_{c['config']}_kd", group="kd", file=kd["assembled"]["file"],
                            ref=kd["assembled"]["roundtrip"]["val_ppl_with_kv_from_file"]))
    for kvname, kvs in C3_ASSUMED().items():
        f = C.STEP2_RESULTS / name / f"{C.MCU}_{kvname}.json"
        if f.exists():
            v = json.loads(f.read_text())["methods"].get("ilp_refined")
            if v:
                out.append(dict(tag=f"mcu_first_round_{kvname}", group="device", names=[x["name"] for x in v["layers"]],
                                kv=asdict(kvs), ref=None))
    if "mcu" in R:
        for r in R["mcu"]["records"]:
            if "ilp_refined" in r:
                for tag in ("ilp", "ilp_refined"):
                    out.append(dict(tag=f"v6_{r['scheme']['name']}_{tag}", group="mcu_v6", names=r[tag]["names"],
                                    kv=r["scheme"], ref=r[tag]["with_kv"]["eval"]))
    for r in R.get("hessian", []):
        for tag in ("hessian_ilp", "hessian_ilp_refined"):
            if tag in r:
                kv = r.get("scheme", asdict(FP32))
                ref = r[tag]["ppl"]["eval"] if "ppl" in r[tag] else r[tag]["with_kv"]["eval"]
                out.append(dict(tag=f"{r['scenario']}_{tag}", group="hessian", names=r[tag]["names"], kv=kv, ref=ref))
    sq = R.get("seq", {}).get("weights_then_cache")
    if sq and sq.get("selected"):
        kv = asdict(next(k for k in C.ALL_SCHEMES if k.name == sq["selected"]))
        out.append(dict(tag="seq_weights_then_cache", group="seq", names=sq["names"], kv=kv, ref=sq["with_kv"]["eval"]))
    return out


def C3_ASSUMED():
    return C.C3.STEP2_ASSUMED


def part_perwin(name, E, R):
    cfg = cfg_of(name)
    restore_kv()
    S, _ = S2.load_scores(name)
    P = S2.Problem(cfg, S, S2.load_lut(S2.C.FALLBACK_LUT_DEVICE, name), "kv32", INF, INF, INF, False)
    ref = S3.KVSim(cfg, E.w, C.SEQ_LEN)
    data = E.data["eval"]
    arrays, rows = {}, []
    for c in configs_for(name, R):
        t0 = time.time()
        if "file" in c:
            H, T = S4.read_artifact(C.STEP4_RESULTS / c["file"] if not (C.OUT / c["file"]).exists() else C.OUT / c["file"])
            d, ks, kq = S4.file_to_dense(H, T, cfg, E.w)
            S4.load_dense(E.sim, d)
            E.sim.k_scale.assign(ks)
            E.sim.k_qmax.assign(kq)
            E.current = {}
            kv = KV(**H["kv_scheme"])
        else:
            kv = KV(**c["kv"])
            opts = P.identity if c["names"] == "identity" else opts_by_name(P, c["names"])
            E.apply(opts)
            E.sim.calibrate(kv, E.data["calib"])
        f = perwin_fn(E, ref, kv)
        nll, agr, kl = [], [], []
        for x, y, _ in data:
            a, b_, k = f(x, y)
            nll.append(a.numpy())
            agr.append(b_.numpy())
            kl.append(k.numpy())
        nll, agr, kl = (np.concatenate(v).astype(np.float64) for v in (nll, agr, kl))
        ntok = float(np.prod(data[0][1].shape[1:]))
        arrays[c["tag"] + "__nll"], arrays[c["tag"] + "__agree"], arrays[c["tag"] + "__kl"] = nll, agr, kl
        ppl = math.exp(nll.sum() / (len(nll) * ntok))
        row = dict(tag=c["tag"], group=c["group"], kv=kv.name, ppl=ppl, ref=c.get("ref"),
                   top1_agreement=float(agr.sum() / (len(agr) * ntok)), kl_to_fp32=float(kl.sum() / (len(kl) * ntok)),
                   seconds=time.time() - t0)
        rows.append(row)
        print(f"[F] {name} {c['tag']:34s} PPL {ppl:.4f} (ref {c.get('ref')})  top-1 {row['top1_agreement']:.4f}  "
              f"KL {row['kl_to_fp32']:.4f}", flush=True)
        if "file" in c:
            E.reset()
    np.savez_compressed(mdir(name) / "perwin.npz", **arrays)
    return dict(tokens_per_window=C.SEQ_LEN, windows=len(nll), rows=rows)


# ============================================================================== one model
def run_model(name, parts):
    import tensorflow as tf

    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass
    f = mdir(name) / "step6.json"
    R = json.loads(f.read_text()) if f.exists() else dict(model=name)
    save = lambda: f.write_text(jdump(R))  # noqa: E731
    t_all = time.time()
    if "A" in parts:
        R["proxies"] = part_proxies(name)
        save()
    S, order = S2.load_scores(name)
    E = KVEval(name, order)
    for p, fn in (("B", lambda: part_fidelity(name, E)), ("D", lambda: part_mcu(name, E, order)),
                  ("C", lambda: part_hessian(name, E, order, R["mcu"])), ("E", lambda: part_seq(name, E, order, R["mcu"])),
                  ("F", lambda: part_perwin(name, E, R))):
        if p in parts:
            t0 = time.time()
            key = dict(B="fidelity", D="mcu", C="hessian", E="seq", F="perwin")[p]
            R[key] = fn()
            R.setdefault("seconds", {})[key] = time.time() - t0
            save()
    R["total_s_last_run"] = time.time() - t_all
    save()
    print(f"=== {name} done in {(time.time() - t_all) / 60:.1f} min", flush=True)


# ============================================================================== report (NumPy only)
def rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def boot_ppl(nll, ntok, idx):
    return np.exp(nll[idx].sum(1) / (idx.shape[1] * ntok))


def report():
    md = ["# Step 6 - Tier 1 revision experiments: results", ""]
    ci_rows, pair_rows, prox_rows = [], [], []
    rng = np.random.default_rng(C.SEED)
    for name in C.MODELS:
        f = C.OUT / name / "step6.json"
        if not f.exists():
            continue
        R = json.loads(f.read_text())
        md += [f"## {name}", ""]
        # ---- A. proxies vs true dPPL
        pf = C.OUT / "proxies" / name / "proxies.csv"
        if pf.exists():
            s1 = {(r["layer"], r["component"], r["option"]): r
                  for r in csv.DictReader(open(C.STEP1_RESULTS / name / "sensitivity_table.csv"))}
            pr = {(r["layer"], r["component"], r["option"]): r for r in csv.DictReader(open(pf))}
            keys = sorted(s1)
            fams = ("all", "quant", "svd", "heads", "drop")
            dppl = {k: float(s1[k]["dppl"]) for k in keys}
            md += ["### A. Single-option proxies vs measured dPPL (Spearman rho)", "",
                   "| proxy | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
            for p in PROXIES:
                src = pr if p in NEW_PROXIES else s1
                vals = []
                for fam in fams:
                    ks = [k for k in keys if fam == "all" or s1[k]["family"] == fam]
                    rho = spearman([float(src[k][p]) for k in ks], [dppl[k] for k in ks])
                    vals.append(rho)
                    prox_rows.append(dict(model=name, proxy=p, family=fam, n=len(ks), rho=rho))
                md.append(f"| {p} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
            rr = []
            for _ in range(C.N_RANDOM_PROXY):
                rs = rng.random(len(keys))
                rr.append(spearman(rs, [dppl[k] for k in keys]))
            md.append(f"| random ({C.N_RANDOM_PROXY} draws) | {np.mean(rr):.3f} +- {np.std(rr):.3f} | | | | |")
            prox_rows.append(dict(model=name, proxy="random_mean", family="all", n=len(keys), rho=float(np.mean(rr))))
            t = R.get("proxies", {}).get("timing_s", {})
            md += ["", f"Cost: forward metrics incl. KL {t.get('profile_s', float('nan')):.1f} s, Fisher "
                   f"{t.get('fisher_s', float('nan')):.1f} s; S vs Step 1 max rel. diff "
                   f"{R.get('proxies', {}).get('max_rel_diff_S_vs_step1', float('nan')):.1e}.", ""]
        # ---- B. multi-layer fidelity
        if "fidelity" in R:
            sm = R["fidelity"]["samples"]
            pools = sorted({s["pool"] for s in sm}) + ["budgeted", "all"]
            md += ["### B. Multi-layer fidelity: Spearman rho(summed proxy, held-out PPL on "
                   f"{R['fidelity']['windows']} windows)", "", "| proxy | " + " | ".join(pools) + " |",
                   "|---|" + "---|" * len(pools)]
            for p in PROXIES:
                vals = []
                for pool in pools:
                    sub = [s for s in sm if pool == "all" or s["pool"] == pool or (pool == "budgeted" and s["pool"] != "random")]
                    vals.append(spearman([s["sum_" + p] for s in sub], [s["ppl"] for s in sub]))
                md.append(f"| {p} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
            md += ["", "Samples per pool: " + ", ".join(f"{pl} {sum(1 for s in sm if s['pool'] == pl)}"
                                                        for pl in sorted({s['pool'] for s in sm})), ""]
        # ---- D. MCU re-solve
        if "mcu" in R:
            M = R["mcu"]
            md += [f"### D. MCU budget re-solved (runtime-file storage <= {M['budget']['F']:,} B, RAM <= "
                   f"{M['budget']['ram'] / KB:.0f} KB)", "",
                   "| scheme | file B | fits | RAM KB | KV KB | calib PPL | val PPL (KV) | val PPL (weights) | allocation |",
                   "|---|---|---|---|---|---|---|---|---|"]
            for r in M["records"]:
                v = r.get("ilp_refined")
                if not v:
                    md.append(f"| {r['scheme']['name']} | - | - | - | - | - | - | - | ILP {r['ilp_status']} |")
                    continue
                md.append(f"| {r['scheme']['name']} | {v['file_bytes']:,} | {v['file_within_budget'] and v['feasible']} | "
                          f"{v['ram_bytes'] / KB:.1f} | {v['kv_bytes'] / KB:.1f} | {v['with_kv']['calib']:.4f} | "
                          f"{v['with_kv']['eval']:.4f} | {v['weights_only']['eval']:.4f} | `{' '.join(v['names'])}` |")
            md += ["", f"Selected: **{M['selected']}**; best bounded: {M['selected_bounded']}.", ""]
        # ---- C. Hessian ILP
        if "hessian" in R:
            md += ["### C. Hessian-trace ILP vs S", "", "| scenario | Hessian ILP | Hessian ILP + refine | file / storage B |",
                   "|---|---|---|---|"]
            for r in R["hessian"]:
                if "hessian_ilp" not in r:
                    md.append(f"| {r['scenario']} | {r['status']} | | |")
                    continue
                g = lambda t: r[t]["ppl"]["eval"] if "ppl" in r[t] else r[t]["with_kv"]["eval"]  # noqa: E731
                sb = r["hessian_ilp"].get("file_bytes", r["hessian_ilp"].get("storage_bytes"))
                md.append(f"| {r['scenario']} | {g('hessian_ilp'):.4f} | {g('hessian_ilp_refined'):.4f} | {sb:,} |")
            md.append("")
        # ---- E. sequential
        if "seq" in R:
            q = R["seq"]
            wc, cw, j = q["weights_then_cache"], q["cache_then_weights"], q["joint"]
            md += ["### E. Joint vs sequential (MCU budget)", "", "| method | scheme | val PPL with KV |", "|---|---|---|",
                   f"| weights -> cache | {wc['selected']} | "
                   + (f"{wc['with_kv']['eval']:.4f}" if wc["with_kv"] else
                      f"infeasible (min RAM {wc['min_ram_bytes'] / KB:.1f} KB)") + " |",
                   f"| cache -> weights | {cw['selected']} | " + (f"{cw['with_kv']['eval']:.4f}" if cw["with_kv"] else "-") + " |",
                   f"| joint (SAJA) | {j['selected']} | {j['with_kv']['eval']:.4f} |", ""]
        # ---- F. bootstrap CIs
        pw = C.OUT / name / "perwin.npz"
        if "perwin" in R and pw.exists():
            Z = np.load(pw)
            rows = R["perwin"]["rows"]
            ntok = R["perwin"]["tokens_per_window"]
            n = R["perwin"]["windows"]
            idx = rng.integers(0, n, size=(C.BOOTSTRAP, n))
            md += ["### F. Held-out PPL with 95 % bootstrap CI, top-1 agreement and KL to FP32", "",
                   "| configuration | PPL | 95 % CI | reference | top-1 agree | KL |", "|---|---|---|---|---|---|"]
            for r in rows:
                nll = Z[r["tag"] + "__nll"]
                bs = boot_ppl(nll, ntok, idx)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                ci_rows.append(dict(model=name, tag=r["tag"], group=r["group"], kv=r["kv"], ppl=r["ppl"], ci_lo=lo,
                                    ci_hi=hi, ref=r["ref"], top1_agreement=r["top1_agreement"], kl_to_fp32=r["kl_to_fp32"]))
                refs = "-" if r["ref"] in (None, "") else f"{float(r['ref']):.4f}"
                md.append(f"| {r['tag']} | {r['ppl']:.4f} | {lo:.4f}-{hi:.4f} | {refs} | {r['top1_agreement']:.4f} | "
                          f"{r['kl_to_fp32']:.4f} |")
            tags = {r["tag"] for r in rows}
            pairs = []
            for sc in C.SWEEPS:
                for other in ("uniform", "ilp"):
                    pairs.append((f"{sc}_ilp_refined", f"{sc}_{other}"))
                pairs.append((f"{sc}_ilp_refined", f"{sc}_hessian_ilp"))
                pairs.append((f"{sc}_ilp", f"{sc}_hessian_ilp"))
                pairs.append((f"file_{sc}_kd", f"file_{sc}"))
            if "mcu" in R:
                sel = f"v6_{R['mcu']['selected']}_ilp_refined"
                pairs += [(sel, "file_esp32s3"), (sel, "mcu_first_round_kv4"), (sel, "mcu_first_round_kv8"),
                          (sel, f"{C.MCU}_hessian_ilp"), (sel, f"{C.MCU}_hessian_ilp_refined"),
                          (sel, "seq_weights_then_cache"), ("file_esp32s3_kd", "file_esp32s3")]
                cw = R.get("seq", {}).get("cache_then_weights", {}).get("selected")
                if cw:
                    pairs.append((sel, f"v6_{cw}_ilp_refined"))
            md += ["", "Paired bootstrap of the PPL difference (a - b; negative = a better):", "",
                   "| a | b | dPPL | 95 % CI | P(a better) |", "|---|---|---|---|---|"]
            for a, b in pairs:
                if a not in tags or b not in tags or a == b:
                    continue
                da = boot_ppl(Z[a + "__nll"], ntok, idx) - boot_ppl(Z[b + "__nll"], ntok, idx)
                pa = next(r["ppl"] for r in rows if r["tag"] == a) - next(r["ppl"] for r in rows if r["tag"] == b)
                lo, hi = np.percentile(da, [2.5, 97.5])
                pb = float(np.mean(da < 0))
                pair_rows.append(dict(model=name, a=a, b=b, dppl=pa, ci_lo=lo, ci_hi=hi, p_a_better=pb))
                md.append(f"| {a} | {b} | {pa:+.4f} | {lo:+.4f} to {hi:+.4f} | {pb:.3f} |")
            md.append("")
    C.OUT.mkdir(parents=True, exist_ok=True)
    for fn, rows in (("ci.csv", ci_rows), ("paired.csv", pair_rows), ("proxies_spearman.csv", prox_rows)):
        if rows:
            with open(C.OUT / fn, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    (C.OUT / "STEP6_REPORT.md").write_text("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=C.MODELS)
    ap.add_argument("--parts", nargs="+", default=["A", "B", "D", "C", "E", "F"])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    C.OUT.mkdir(parents=True, exist_ok=True)
    if a.report:
        return report()
    for name in a.models:
        run_model(name, [p.upper() for p in a.parts])


if __name__ == "__main__":
    main()
