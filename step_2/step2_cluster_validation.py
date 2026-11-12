"""Clustering validation report (STEP2_CLUSTER_VALIDATION_PLAN.md): checks V-K1, V-K2, V-K4 and claims V1, V2, V3, V5.

Reads (nothing is re-run here):
    STEP2_PUBLISHED      published Step 2               <model>/<scenario>.json
    STEP2_CLUSTER_V1     step2cluster v1 runs           R0, R1, R2off, R2on/<model>/{<scenario>.json, window_nll.npz}
    STEP2_CLUSTER_OUT    this validation                R0, R1_both, R2on_both/<model>/...,
                                                        reeval_step0_rest/<run>/<model>/{reeval.json, window_nll.npz}
Writes STEP2_CLUSTER_OUT/{STEP2_CLUSTER_VALIDATION_REPORT.md, comparisons_validation.csv, refine_paths.csv,
checks_validation.json, verdicts_validation.json}.

Usage:  python step2_cluster_validation.py
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

import step2_config as C
from step2_allocate import clustered_units

PUB = Path(os.environ.get("STEP2_PUBLISHED", C.OUT))
V1DIR = Path(os.environ.get("STEP2_CLUSTER_V1", C.OUT / "clustering"))
VAL = Path(os.environ.get("STEP2_CLUSTER_OUT", C.OUT / "clustering_validation"))
SCEN = ["rpi3bplus_kv8", "esp32s3_kv8", "esp32s3_kv4", "F30", "F20", "F15", "F12", "F20_T25"]
SWEEP = ("F20", "F15", "F12")
TOL = 1e-4          # |dPPL| treated as 0 between identical allocations (GPU reduction noise, step2cluster <= 4.8e-7 NLL)
B = C.BOOT_RESAMPLES
SHORT = {"tinystories-1m": "1M", "tinystories-3m": "3M", "tinystories-8m": "8M"}


def load_run(d, name):
    d = d / name
    if not (d / "summary.json").exists():
        return None
    recs = {p.stem: json.loads(p.read_text()) for p in d.glob("*.json") if p.stem not in ("summary", "uniform_formats")}
    return dict(recs=recs, win=dict(np.load(d / "window_nll.npz")))


def load_reeval(run, name):
    d = VAL / "reeval_step0_rest" / run / name
    if not (d / "reeval.json").exists():
        return None
    return dict(rec=json.loads((d / "reeval.json").read_text()), win=dict(np.load(d / "window_nll.npz")))


def names(v):
    return [x["name"] for x in v["layers"]]


def ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def sgn(d):
    return 0 if abs(d) < TOL else (1 if d > 0 else -1)


def main():
    rows, paths, checks, V = [], [], {}, {}
    idx_cache = {}

    def boot(v, key):
        W = len(v)
        if (key, W) not in idx_cache:
            idx_cache[key, W] = np.random.default_rng(C.SEED).integers(0, W, size=(B, W))
        return np.exp(v[idx_cache[key, W]].mean(axis=1))

    def pair(model, label, sc, wa, wb, setname, ua, ub, same):
        da, db = boot(wa, (model, setname)), boot(wb, (model, setname))
        dd = da - db
        lo, hi = ci(dd)
        d = float(np.exp(wa.mean()) - np.exp(wb.mean()))
        r = dict(comparison=label, model=model, scenario=sc, eval_set=setname, ppl_a=float(np.exp(wa.mean())),
                 ppl_b=float(np.exp(wb.mean())), diff=d, ci_lo=lo, ci_hi=hi, windows=len(wa),
                 sig=("below 0" if hi < 0 else "above 0" if lo > 0 else "includes 0"),
                 same_allocation=same, clustered_a=" ".join(ua), clustered_b=" ".join(ub), _dd=dd)
        rows.append(r)
        return r

    D = {}
    for name in C.MODELS:
        D[name] = {
            "v1": {r: load_run(V1DIR / r, name) for r in ("R0", "R1", "R2off", "R2on")},
            "val": {r: load_run(VAL / r, name) for r in ("R0", "R1_both", "R2on_both")},
            "re": {r: load_reeval(r, name) for r in ("R0", "R1", "R2off", "R2on", "R1_both", "R2on_both")},
        }

    # ------------------------------------------------------------------ V-K1
    k1 = []
    for name, d in D.items():
        r0n, r0o = d["val"]["R0"], d["v1"]["R0"]
        for sc in SCEN:
            pubf = PUB / name / f"{sc}.json"
            pub = json.loads(pubf.read_text()) if pubf.exists() else None
            for m in ("uniform", "ilp", "ilp_refined"):
                v = r0n and r0n["recs"].get(sc, {}).get("methods", {}).get(m)
                for ref_label, ref in (("step2cluster R0", r0o and r0o["recs"].get(sc, {}).get("methods", {}).get(m)),
                                       ("published Step 2", pub and pub["methods"].get(m))):
                    if ref_label == "published Step 2" and sc == "F20_T25":
                        continue  # gcc LUT re-timed after the published run (step2cluster K1)
                    if not v and not ref:
                        k1.append(dict(check="R0 default", ref=ref_label, model=name, scenario=sc, method=m, ok=True,
                                       note="both none"))
                        continue
                    ok = bool(v and ref and names(v) == names(ref) and abs(v["val_ppl"] - ref["val_ppl"]) <= TOL)
                    k1.append(dict(check="R0 default", ref=ref_label, model=name, scenario=sc, method=m, ok=ok,
                                   dppl=(v["val_ppl"] - ref["val_ppl"]) if v and ref else None))
        for run, ref in (("R1_both", "R1"), ("R2on_both", "R2on")):
            rn, ro = d["val"][run], d["v1"][ref]
            if not rn or not ro:
                k1.append(dict(check="path A", ref=f"step2cluster {ref}", model=name, ok=False, note="missing run"))
                continue
            for sc in SCEN:
                for m in ("ilp", "ilp_refined"):
                    v, w = rn["recs"][sc]["methods"].get(m), ro["recs"][sc]["methods"].get(m)
                    ok = (not v and not w) or bool(v and w and names(v) == names(w) and abs(v["val_ppl"] - w["val_ppl"]) <= TOL)
                    k1.append(dict(check="path A", ref=f"step2cluster {ref}", model=name, scenario=sc, method=m, ok=ok,
                                   dppl=(v["val_ppl"] - w["val_ppl"]) if v and w else None))
            # info: path B's first stage = the clustering-off run's refinement
            off = d["v1"]["R0" if ref == "R1" else "R2off"]
            for sc in SCEN:
                v = rn["recs"][sc]["methods"].get("refine_off_space")
                w = off and off["recs"][sc]["methods"].get("ilp_refined")
                if v and w:
                    k1.append(dict(check="path B off-space stage (info)", ref=f"step2cluster {'R0' if ref == 'R1' else 'R2off'}",
                                   model=name, scenario=sc, method="refine_off_space", info_only=True,
                                   ok=names(v) == names(w) and abs(v["val_ppl"] - w["val_ppl"]) <= TOL,
                                   dppl=v["val_ppl"] - w["val_ppl"]))
    checks["V-K1"] = dict(passed=all(r["ok"] for r in k1 if not r.get("info_only")), rows=k1,
                          failing=[r for r in k1 if not r["ok"]])

    # ------------------------------------------------------------------ V-K2 (asserted when the set was loaded)
    infos = [d["re"][r]["rec"]["eval_set"] for d in D.values() for r in d["re"] if d["re"][r]]
    checks["V-K2"] = dict(passed=bool(infos) and all(i["identical_windows"] == 0 and i["first512_equal_step0_windows"]
                                                       for i in infos), info=infos[0] if infos else None)

    # ------------------------------------------------------------------ V-K4
    bad, n = [], 0
    for name, d in D.items():
        for run, R in d["val"].items():
            for sc, rec in (R or {"recs": {}})["recs"].items():
                for m, v in rec["methods"].items():
                    if v:
                        n += 1
                        if not v["feasible"]:
                            bad.append(f"{run} {name} {sc} {m}")
    checks["V-K4"] = dict(passed=not bad and n > 0, records=n, infeasible=bad)

    # ------------------------------------------------------------------ paired comparisons
    def w512(run_src, name, sc, m):
        R = run_src
        return None if not R or f"{sc}/{m}" not in R["win"] else R["win"][f"{sc}/{m}"]

    for name, d in D.items():
        v1, val, re_ = d["v1"], d["val"], d["re"]
        specs = [  # label, (src a, run a, method a), (src b, run b, method b)
            ("V1 fp32: R1_both - R0", ("val", "R1_both", "ilp_refined_both"), ("v1", "R0", "ilp_refined")),
            ("V1 fp16: R2on_both - R2off", ("val", "R2on_both", "ilp_refined_both"), ("v1", "R2off", "ilp_refined")),
            ("published fp32: R1 - R0", ("v1", "R1", "ilp_refined"), ("v1", "R0", "ilp_refined")),
            ("published fp16: R2on - R2off", ("v1", "R2on", "ilp_refined"), ("v1", "R2off", "ilp_refined")),
            ("V5: R1_both both - path A", ("val", "R1_both", "ilp_refined_both"), ("val", "R1_both", "ilp_refined")),
            ("V5 fp16: R2on_both both - path A", ("val", "R2on_both", "ilp_refined_both"), ("val", "R2on_both", "ilp_refined")),
        ]
        reev_run = {("val", "R1_both"): "R1_both", ("val", "R2on_both"): "R2on_both", ("v1", "R0"): "R0",
                    ("v1", "R1"): "R1", ("v1", "R2off"): "R2off", ("v1", "R2on"): "R2on"}
        for label, a, b in specs:
            Ra, Rb = d[a[0]][a[1]], d[b[0]][b[1]]
            if not Ra or not Rb:
                continue
            for sc in SCEN:
                va, vb = Ra["recs"][sc]["methods"].get(a[2]), Rb["recs"][sc]["methods"].get(b[2])
                if not va or not vb:
                    continue
                ua, ub, same = clustered_units(va["layers"]), clustered_units(vb["layers"]), names(va) == names(vb)
                pair(name, label, sc, w512(Ra, name, sc, a[2]), w512(Rb, name, sc, b[2]), "step1_512", ua, ub, same)
                ea, eb = re_.get(reev_run[a[:2]]), re_.get(reev_run[b[:2]])
                if ea and eb and f"{sc}/{a[2]}" in ea["win"] and f"{sc}/{b[2]}" in eb["win"]:
                    pair(name, label, sc, ea["win"][f"{sc}/{a[2]}"], eb["win"][f"{sc}/{b[2]}"], "step0_rest", ua, ub, same)
        # refinement paths
        for run in ("R1_both", "R2on_both"):
            R = val[run]
            for sc in SCEN:
                rec = R and R["recs"].get(sc)
                if not rec or "refine_both" not in rec:
                    continue
                rb, M = rec["refine_both"], rec["methods"]
                ra = re_.get(run)
                g = lambda m: ra["rec"]["records"].get(f"{sc}/{m}", {}).get("val_ppl") if ra else None  # noqa: E731
                paths.append(dict(run=run, model=name, scenario=sc, winner=rb.get("winner"),
                                  calib_A=rb.get("calib_ppl_A"), calib_off_space=rb.get("calib_ppl_off_space"),
                                  calib_B=rb.get("calib_ppl_B"), val512_A=M["ilp_refined"]["val_ppl"],
                                  val512_off_space=(M.get("refine_off_space") or {}).get("val_ppl"),
                                  val512_B=(M.get("refine_off_start") or {}).get("val_ppl"),
                                  val512_both=M["ilp_refined_both"]["val_ppl"],
                                  rest_A=g("ilp_refined"), rest_both=g("ilp_refined_both"),
                                  reinserted=len(rb.get("reinserted_options", [])),
                                  rounds_B=len(rb.get("log_B", [])) - 1, rounds_off=len(rb.get("log_off_space", [])) - 1,
                                  clustered_A=" ".join(clustered_units(M["ilp_refined"]["layers"])),
                                  clustered_both=" ".join(clustered_units(M["ilp_refined_both"]["layers"]))))

    def sel(label, sset, scen=None, models=None):
        return [r for r in rows if r["comparison"] == label and r["eval_set"] == sset
                and (scen is None or r["scenario"] in scen) and (models is None or r["model"] in models)]

    fmt = lambda r: f"{SHORT[r['model']]} {r['scenario']} {r['diff']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"  # noqa: E731

    # ------------------------------------------------------------------ V1
    v1rows = sel("V1 fp32: R1_both - R0", "step1_512") + sel("V1 fp16: R2on_both - R2off", "step1_512")
    worse = [r for r in v1rows if r["ci_lo"] > 0]
    worse_rest = [r for r in sel("V1 fp32: R1_both - R0", "step0_rest") + sel("V1 fp16: R2on_both - R2off", "step0_rest")
                  if r["ci_lo"] > 0]
    V["V1"] = dict(verdict="supported" if v1rows and not worse else "corrected", n=len(v1rows),
                   ci_above_0_512=[fmt(r) for r in worse], ci_above_0_step0_rest=[fmt(r) for r in worse_rest])

    # ------------------------------------------------------------------ V2
    flips, lost, f12 = [], [], []
    for lab in ("V1 fp32: R1_both - R0", "V1 fp16: R2on_both - R2off"):
        for r in sel(lab, "step0_rest", SWEEP):
            r5 = next(x for x in sel(lab, "step1_512", [r["scenario"]], [r["model"]]))
            if sgn(r["diff"]) != sgn(r5["diff"]):
                flips.append(f"{lab}: {fmt(r)} vs 512 {r5['diff']:+.4f}")
            if (r5["ci_hi"] < 0) and not (r["ci_hi"] < 0):
                lost.append(f"{lab}: {fmt(r)} (512: {r5['ci_lo']:+.4f}, {r5['ci_hi']:+.4f})")
    f12 = sel("V1 fp16: R2on_both - R2off", "step0_rest", ["F12"])
    ok2 = len(f12) == 3 and all(r["ci_hi"] < 0 for r in f12) and not flips
    V["V2"] = dict(verdict="supported" if ok2 else "corrected", fp16_F12_step0_rest=[fmt(r) for r in f12],
                   sign_flips=flips, lost_significance=lost)

    # ------------------------------------------------------------------ V3
    shares = {}
    for sset in ("step0_rest", "step1_512"):
        for name in C.MODELS:
            a = sel("V1 fp16: R2on_both - R2off", sset, ["F12"], [name])
            b = sel("V1 fp32: R1_both - R0", sset, ["F12"], [name])
            if a and b:
                ratio = a[0]["_dd"] / b[0]["_dd"]
                lo, hi = ci(ratio)
                shares.setdefault(sset, {})[name] = dict(share=a[0]["diff"] / b[0]["diff"], ci_lo=lo, ci_hi=hi,
                                                         fp16_diff=a[0]["diff"], fp32_diff=b[0]["diff"])
    n_ok = sum(1 for s in shares.get("step0_rest", {}).values() if s["share"] >= 0.25)
    V["V3"] = dict(verdict="supported" if n_ok >= 2 else "corrected", models_with_share_ge_25pct=n_ok, shares=shares)

    # ------------------------------------------------------------------ V5
    v5 = [r for r in sel("V5: R1_both both - path A", "step1_512")
          if not (r["model"] == "tinystories-8m" and r["scenario"] == "esp32s3_kv4")]
    changed = [r for r in v5 if not r["same_allocation"] and not (r["ci_lo"] <= 0 <= r["ci_hi"])]
    V["V5"] = dict(verdict="supported" if v5 and not changed else "corrected", n=len(v5),
                   changed_allocations=[f"{SHORT[r['model']]} {r['scenario']}" for r in v5 if not r["same_allocation"]],
                   changed_with_ci_excluding_0=[fmt(r) for r in changed])
    kv4 = sel("V5: R1_both both - path A", "step1_512", ["esp32s3_kv4"], ["tinystories-8m"])
    V["8M_esp32s3_kv4"] = dict(both_minus_A=[fmt(r) for r in kv4],
                               both_minus_R0=[fmt(r) for r in sel("V1 fp32: R1_both - R0", "step1_512", ["esp32s3_kv4"],
                                                                  ["tinystories-8m"])],
                               published_R1_minus_R0=[fmt(r) for r in sel("published fp32: R1 - R0", "step1_512",
                                                                          ["esp32s3_kv4"], ["tinystories-8m"])])
    V["checks"] = {k: v["passed"] for k, v in checks.items()}

    # ------------------------------------------------------------------ files
    VAL.mkdir(parents=True, exist_ok=True)
    out_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    for fn, rr in (("comparisons_validation.csv", out_rows), ("refine_paths.csv", paths)):
        if rr:
            keys = list(dict.fromkeys(k for r in rr for k in r))
            with open(VAL / fn, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rr)
    (VAL / "checks_validation.json").write_text(json.dumps(checks, indent=1, default=str))
    (VAL / "verdicts_validation.json").write_text(json.dumps(V, indent=1, default=str))

    # ------------------------------------------------------------------ markdown
    md = ["# Step 2 clustering validation: report (generated by `step2_cluster_validation.py`)", "",
          f"Paired bootstrap, {B} resamples over windows, seed {C.SEED}, percentile 95 % CI; one index set per model and "
          f"evaluation set. `step1_512` = Step 1's 512 windows; `step0_rest` = Step 0 windows 512-6,399. Plan: "
          f"`STEP2_CLUSTER_VALIDATION_PLAN.md`.", "", "## Checks", ""]
    for k, v in checks.items():
        md.append(f"- **{k}: {'pass' if v['passed'] else 'FAIL'}**"
                  + (f" - failing: {len(v['failing'])}" if k == "V-K1" and v["failing"] else "")
                  + (f" - {json.dumps(v['info'])}" if k == "V-K2" else "")
                  + (f" - {v['records']} records, infeasible {v['infeasible']}" if k == "V-K4" else ""))
    for r in checks["V-K1"]["failing"]:
        md.append(f"  - {r}")
    info = [r for r in checks["V-K1"]["rows"] if r.get("info_only")]
    if info:
        md.append(f"- path B off-space stage = step2cluster off run: {sum(r['ok'] for r in info)} / {len(info)} scenarios")
    md += ["", "## Paired differences (a - b)", "",
           "| comparison | model | scenario | set | PPL a | PPL b | diff [95 % CI] | same alloc | clustered a |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['comparison']} | {SHORT[r['model']]} | {r['scenario']} | {r['eval_set']} | {r['ppl_a']:.4f} | "
                  f"{r['ppl_b']:.4f} | {r['diff']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['same_allocation']} | "
                  f"{r['clustered_a'] or '-'} |")
    md += ["", "## Refinement paths (`--refine-both`)", "",
           "| run | model | scenario | winner | calib A / off-space / B | val 512 A / B / both | val step0_rest A / both | "
           "re-inserted | rounds off / B |", "|---|---|---|---|---|---|---|---|---|"]
    f4 = lambda x: "-" if x is None else f"{x:.4f}"  # noqa: E731
    for p in paths:
        md.append(f"| {p['run']} | {SHORT[p['model']]} | {p['scenario']} | {p['winner']} | {f4(p['calib_A'])} / "
                  f"{f4(p['calib_off_space'])} / {f4(p['calib_B'])} | {f4(p['val512_A'])} / {f4(p['val512_B'])} / "
                  f"{f4(p['val512_both'])} | {f4(p['rest_A'])} / {f4(p['rest_both'])} | {p['reinserted']} | "
                  f"{p['rounds_off']} / {p['rounds_B']} |")
    md += ["", "## Verdicts", ""]
    for k in ("V1", "V2", "V3", "V5", "8M_esp32s3_kv4"):
        md.append(f"- **{k}: {V[k].get('verdict', '')}** - " + json.dumps({a: b for a, b in V[k].items() if a != "verdict"},
                                                                           default=str))
    (VAL / "STEP2_CLUSTER_VALIDATION_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
