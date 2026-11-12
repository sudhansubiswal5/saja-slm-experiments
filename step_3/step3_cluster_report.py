"""Step 3 with clustering: check V-K3 and claim V4 (../step_2/STEP2_CLUSTER_VALIDATION_PLAN.md).

Reads
    STEP3_PUBLISHED        published Step 3         <model>/step3.json ("step2"), <model>/kv_for_step4_esp32s3.json
    STEP3_CLUSTER_OUT      this run                 {pub, off, on}/<model>/step2_rerun.json (+ window_nll.npz for off / on)
      pub = default code path + the published LUT (V-K3); off / on = re-timed gcc LUT, clustering off / on (V4)
Writes STEP3_CLUSTER_OUT/{STEP3_CLUSTER_REPORT.md, step3_cluster_summary.csv, verdicts_step3_cluster.json} and
on/<model>/kv_for_step4_esp32s3_cluster_on.json (the clustering-on selection, same format as the published file).

Selection rule (published): the Step 3 KV scheme whose refined allocation has the lowest calibration PPL with the KV
cache simulated.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

import step3_config as C

PUB = Path(os.environ.get("STEP3_PUBLISHED", C.HERE / "results"))
CL = Path(os.environ.get("STEP3_CLUSTER_OUT", C.HERE / "results" / "clustering"))
TOL, B = 1e-4, 1000
SHORT = {"tinystories-1m": "1M", "tinystories-3m": "3M", "tinystories-8m": "8M"}


def units(layers):
    out = []
    for r in layers:
        if r.get("head_k"):
            out.append(f"head k{r['head_k']}")
        if r.get("attn_k"):
            out.append(f"L{r['layer']} attn k{r['attn_k']}")
        if r.get("mlp_k"):
            out.append(f"L{r['layer']} mlp k{r['mlp_k']}")
    return out


def select(recs):
    best = None
    for r in recs:
        v = r.get("ilp_refined") if r["source"] == "step3" else None
        if v and (best is None or v["with_kv"]["calib"] < best[1]["with_kv"]["calib"]):
            best = (r, v)
    return best


def main():
    checks, V, rows, md = {}, {}, [], []
    k3 = []
    sel = {}
    for name in C.MODELS:
        R = {}
        for cfg in ("pub", "off", "on"):
            f = CL / cfg / name / "step2_rerun.json"
            if f.exists():
                R[cfg] = json.loads(f.read_text())
                wf = CL / cfg / name / "window_nll.npz"
                R[cfg]["_win"] = dict(np.load(wf)) if wf.exists() else {}
        pubf = PUB / name / "step3.json"
        pub = json.loads(pubf.read_text())["step2"] if pubf.exists() else None
        handoff = json.loads((PUB / name / "kv_for_step4_esp32s3.json").read_text())
        # ---------------- V-K3
        if "pub" in R and pub:
            for rp in pub["records"]:
                rn = next((x for x in R["pub"]["records"] if x["source"] == rp["source"] and x["scheme"] == rp["scheme"]), None)
                vp = rp if rp["source"] == "step2" else rp.get("ilp_refined")
                vn = None if rn is None else (rn if rn["source"] == "step2" else rn.get("ilp_refined"))
                ok = bool(vp and vn and vp["allocation"] == vn["allocation"]
                          and abs(vp["with_kv"]["eval"] - vn["with_kv"]["eval"]) <= TOL)
                k3.append(dict(model=name, source=rp["source"], scheme=rp["scheme"], ok=ok,
                               dppl=(vn["with_kv"]["eval"] - vp["with_kv"]["eval"]) if vp and vn else None))
            s = select(R["pub"]["records"])
            ok = bool(s and s[0]["scheme"] == handoff["scheme"]["name"]
                      and [x["name"] for x in s[1]["layers"]] == [x["name"] for x in handoff["allocation"]]
                      and abs(s[1]["with_kv"]["eval"] - handoff["val_ppl"]) <= TOL)
            k3.append(dict(model=name, source="selected", scheme=s[0]["scheme"] if s else None, ok=ok,
                           dppl=(s[1]["with_kv"]["eval"] - handoff["val_ppl"]) if s else None,
                           published_scheme=handoff["scheme"]["name"]))
        else:
            k3.append(dict(model=name, source="missing", ok=False))
        # ---------------- V4
        for cfg in ("pub", "off", "on"):
            if cfg in R:
                s = select(R[cfg]["records"])
                sel[name, cfg] = s
                for r in R[cfg]["records"]:
                    v = r if r["source"] == "step2" else r.get("ilp_refined")
                    if not v:
                        continue
                    rows.append(dict(model=name, config=cfg, source=r["source"], scheme=r["scheme"],
                                     selected=bool(s and r is s[0]), kv_bytes=v["kv_bytes"], ram_bytes=v["ram_bytes"],
                                     storage_bytes=v["storage_bytes"], calib_ppl_kv=v["with_kv"]["calib"],
                                     val_ppl_kv=v["with_kv"]["eval"], val_ppl_weights_only=v["weights_only"]["eval"],
                                     feasible=v.get("feasible"), n_clustered=len(units(v.get("layers", []))),
                                     clustered=" ".join(units(v.get("layers", []))), allocation=" ".join(v["allocation"]),
                                     lut=R[cfg].get("lut_device", "published"), lut_file=R[cfg].get("lut_file", "")))
    checks["V-K3"] = dict(passed=all(r["ok"] for r in k3), rows=k3)
    bad = [r for r in rows if r["source"] == "step3" and r["feasible"] is False]
    checks["V-K4 (Step 3)"] = dict(passed=not bad, infeasible=bad)

    # ---------------- V4: on vs off, selected scheme, paired over the 512 windows
    v4, per_scheme = [], []
    for name in C.MODELS:
        so, sn = sel.get((name, "off")), sel.get((name, "on"))
        if not so or not sn:
            continue
        Wo, Wn = CL / "off" / name / "window_nll.npz", CL / "on" / name / "window_nll.npz"
        wo, wn = dict(np.load(Wo)), dict(np.load(Wn))
        W = len(wo["base"])
        idx = np.random.default_rng(C.SEED).integers(0, W, size=(B, W))
        boot = lambda v: np.exp(v[idx].mean(axis=1))  # noqa: E731
        ka, kb = f"{sn[0]['scheme']}/ilp_refined/with_kv", f"{so[0]['scheme']}/ilp_refined/with_kv"
        dd = boot(wn[ka]) - boot(wo[kb])
        d = float(np.exp(wn[ka].mean()) - np.exp(wo[kb].mean()))
        u = units(sn[1]["layers"])
        lo, hi = float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))
        ok = (abs(d) <= 0.02 and lo <= 0 <= hi) or not u
        v4.append(dict(model=name, scheme_off=so[0]["scheme"], scheme_on=sn[0]["scheme"], ppl_off=so[1]["with_kv"]["eval"],
                       ppl_on=sn[1]["with_kv"]["eval"], diff=d, ci_lo=lo, ci_hi=hi, clustered_on=" ".join(u),
                       same_allocation=so[1]["allocation"] == sn[1]["allocation"], ok=ok,
                       storage_off=so[1]["storage_bytes"], storage_on=sn[1]["storage_bytes"],
                       ram_off=so[1]["ram_bytes"], ram_on=sn[1]["ram_bytes"]))
        for kv in C.STEP2_KV_SCHEMES:
            k = f"{kv.name}/ilp_refined/with_kv"
            if k in wo and k in wn:
                ddk = boot(wn[k]) - boot(wo[k])
                ro = next(r for r in sel_records(CL, "off", name) if r["scheme"] == kv.name)
                rn = next(r for r in sel_records(CL, "on", name) if r["scheme"] == kv.name)
                per_scheme.append(dict(model=name, scheme=kv.name, ppl_off=float(np.exp(wo[k].mean())),
                                       ppl_on=float(np.exp(wn[k].mean())),
                                       diff=float(np.exp(wn[k].mean()) - np.exp(wo[k].mean())),
                                       ci_lo=float(np.percentile(ddk, 2.5)), ci_hi=float(np.percentile(ddk, 97.5)),
                                       calib_off=ro["ilp_refined"]["with_kv"]["calib"],
                                       calib_on=rn["ilp_refined"]["with_kv"]["calib"],
                                       clustered_on=" ".join(units(rn["ilp_refined"]["layers"])),
                                       same_allocation=ro["ilp_refined"]["allocation"] == rn["ilp_refined"]["allocation"]))
        # the clustering-on selection, in the published hand-off format (for traceability; see the verdict)
        rec = dict(model=name, device="esp32s3", selected_by="lowest calibration PPL with the KV cache simulated",
                   config="clustering on, re-timed gcc LUT",
                   scheme=next(asdict(k) for k in C.STEP2_KV_SCHEMES if k.name == sn[0]["scheme"]),
                   allocation=sn[1]["layers"], kv_bytes=sn[1]["kv_bytes"], ram_bytes=sn[1]["ram_bytes"],
                   storage_bytes=sn[1]["storage_bytes"], val_ppl=sn[1]["with_kv"]["eval"], k_scales=sn[0]["k_scales"])
        (CL / "on" / name / "kv_for_step4_esp32s3_cluster_on.json").write_text(json.dumps(rec, indent=1, default=float))
    V["V4"] = dict(verdict="supported" if v4 and all(r["ok"] for r in v4) else "corrected",
                   adopt_clustering=[r["model"] for r in v4 if r["ci_hi"] < 0], rows=v4)
    V["checks"] = {k: v["passed"] for k, v in checks.items()}

    CL.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(CL / "step3_cluster_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if per_scheme:
        with open(CL / "step3_cluster_per_scheme.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_scheme[0]))
            w.writeheader()
            w.writerows(per_scheme)
    (CL / "verdicts_step3_cluster.json").write_text(json.dumps(dict(V, checks_detail=checks), indent=1, default=str))

    md = ["# Step 3 with clustering: report (generated by `step3_cluster_report.py`)", "",
          "ESP32-S3 budget, 5 published KV schemes, KV cache simulated in every PPL, selection = lowest calibration PPL "
          "with KV. Held-out PPL on Step 1's 512 windows; paired bootstrap 1,000 resamples, seed 0.", "",
          f"- **V-K3 (pub reproduces the published Step 3): {'pass' if checks['V-K3']['passed'] else 'FAIL'}**"]
    for r in k3:
        md.append(f"  - {SHORT[r['model']]} {r['source']} {r.get('scheme')}: ok={r['ok']} dPPL={r.get('dppl')}")
    md += [f"- **V-K4 (Step 3 allocations feasible): {'pass' if checks['V-K4 (Step 3)']['passed'] else 'FAIL'}**", "",
           "## All records", "", "| model | config | source | scheme | sel | KV KB | RAM KB | storage MB | calib PPL KV | "
           "val PPL KV | clustered |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {SHORT[r['model']]} | {r['config']} | {r['source']} | {r['scheme']} | {'**yes**' if r['selected'] else ''} | "
                  f"{r['kv_bytes'] / 1024:.1f} | {r['ram_bytes'] / 1024:.1f} | {r['storage_bytes'] / 2**20:.3f} | "
                  f"{r['calib_ppl_kv']:.4f} | {r['val_ppl_kv']:.4f} | {r['clustered'] or '-'} |")
    md += ["", "## V4: clustering on - off (selected scheme)", "", "| model | scheme off / on | PPL off | PPL on | diff [95 % CI] | "
           "same alloc | clustered (on) | storage off / on | RAM off / on | ok |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in v4:
        md.append(f"| {SHORT[r['model']]} | {r['scheme_off']} / {r['scheme_on']} | {r['ppl_off']:.4f} | {r['ppl_on']:.4f} | "
                  f"{r['diff']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['same_allocation']} | {r['clustered_on'] or '-'} | "
                  f"{r['storage_off']:,} / {r['storage_on']:,} | {r['ram_off']:,} / {r['ram_on']:,} | {r['ok']} |")
    md += ["", "Per scheme (on - off):", "", "| model | scheme | PPL off | PPL on | diff [95 % CI] | calib off / on | same alloc | "
           "clustered (on) |", "|---|---|---|---|---|---|---|---|"]
    for r in per_scheme:
        md.append(f"| {SHORT[r['model']]} | {r['scheme']} | {r['ppl_off']:.4f} | {r['ppl_on']:.4f} | {r['diff']:+.4f} "
                  f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {r['calib_off']:.4f} / {r['calib_on']:.4f} | "
                  f"{r['same_allocation']} | {r['clustered_on'] or '-'} |")
    md += ["", f"**V4: {V['V4']['verdict']}**; adopt clustering for: {V['V4']['adopt_clustering'] or 'none'}"]
    (CL / "STEP3_CLUSTER_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def sel_records(root, cfg, name):
    return json.loads((root / cfg / name / "step2_rerun.json").read_text())["records"]


if __name__ == "__main__":
    main()
