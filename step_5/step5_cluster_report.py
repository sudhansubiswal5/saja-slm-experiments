"""Step 5 clustering validation - checks HK1-HK6, claims H1-H5, generated report (STEP5_CLUSTER_PLAN.md).
Pure Python 3 (this PC has no NumPy).

    python step5_cluster_report.py           -> results/clustering/STEP5_CLUSTER_REPORT.md, *.csv, checks.json, verdicts.json
    python step5_cluster_report.py --audit   -> also results/clustering/audit/ (HK6: recomputation + quoted numbers)

Inputs: results/kaggle/clustering/ (Kaggle step5cluster), results/pi/clustering/ (Pi), the published Step 5 Pi results
(HK1 timing control, P3 cross-check) and the Step 2 x86 LUTs (H2).
"""
from __future__ import annotations

import array
import csv
import json
import math
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KAG = HERE / "results" / "kaggle" / "clustering"
PI = HERE / "results" / "pi" / "clustering"
PUB = HERE / "results" / "pi"
OUT = HERE / "results" / "clustering"
LUT2 = HERE.parent / "step_2" / "results" / "clustering" / "lut"
MODELS = ["tinystories-1m", "tinystories-3m", "tinystories-8m"]
SHORT = {"tinystories-1m": "1M", "tinystories-3m": "3M", "tinystories-8m": "8M"}
HEADS = {"tinystories-1m": 4, "tinystories-3m": 6, "tinystories-8m": 8}
BOOT, SEED = 1000, 0
ESP_F, ESP_S = 6 * 1048576, 320 * 1024


def jl(p, default=None):
    return json.loads(Path(p).read_text()) if Path(p).exists() else default


def f64(p):
    a = array.array("d")
    a.frombytes(Path(p).read_bytes())
    return list(a)


def u16(p):
    a = array.array("H")
    a.frombytes(Path(p).read_bytes())
    return a


def pct(v, q):
    v = sorted(v)
    k = (len(v) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def boot_diff(on, off, B=BOOT, seed=SEED):
    """Paired bootstrap over windows of exp(mean NLL_on) - exp(mean NLL_off): (point, lo, hi)."""
    n = len(on)
    assert n == len(off)
    rng = random.Random(seed)
    d = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        d.append(math.exp(sum(on[i] for i in idx) / n) - math.exp(sum(off[i] for i in idx) / n))
    return math.exp(sum(on) / n) - math.exp(sum(off) / n), pct(d, 0.025), pct(d, 0.975)


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def wcsv(p, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


# ============================================================================== HK5: thermal windows
def load_thermal():
    p = PI / "thermal.csv"
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text(errors="replace").replace("\0", "").splitlines()[1:]:
        parts = ln.split(",")
        try:
            rows.append((float(parts[0]), float(parts[1]), int(parts[2], 16)))
        except (ValueError, IndexError):
            pass
    return rows


def thermal_ok(th, w):
    """Timed window w (_thermal): every 1 Hz sample inside has live bits 0-3 = 0 and the sticky bits did not change."""
    if not w:
        return False, "no window"
    s = [r for r in th if w["t0"] - 1.0 <= r[0] <= w["t1"] + 1.0]
    sb, sa = int(w["throttled_before"], 16), int(w["throttled_after"], 16)
    live = any(r[2] & 0xF for r in s) or (sb & 0xF) or (sa & 0xF)
    sticky_change = (sb >> 16) != (sa >> 16) or any((r[2] >> 16) != (sb >> 16) for r in s)
    tmax = max([r[1] for r in s] + [w["temp_before"], w["temp_after"]])
    ok = not live and not sticky_change and (len(s) > 0 or w["t1"] - w["t0"] < 2.0)
    return ok, f"{len(s)} samples, max {tmax:.1f} C, {w['throttled_before']}->{w['throttled_after']}"


# ============================================================================== load
def load():
    D = dict(summary=jl(KAG / "summary.json", []), refs={}, plans={}, dev={}, nll={}, am_ok={})
    for r in D["summary"]:
        a = f"{r['pair']}_{r['budget']}_{r['side']}"
        D["plans"][r["model"], a] = jl(KAG / r["model"] / f"{a}.plan.json")
        if r["pair"] in ("P1", "P2"):
            D["refs"][r["model"], a] = jl(KAG / r["model"] / f"{a}.ref.json")
    for r in jl(PI / "ppl" / "ppl.json", []):
        D["dev"][r["model"], r["artifact"]] = r
        p = PI / "ppl" / r["model"] / f"{r['artifact']}.nll.f64"
        if p.exists():
            D["nll"][r["model"], r["artifact"]] = f64(p)
    for k in ("hk1", "hk2", "kbench", "bench", "mem"):
        D[k] = jl(PI / k / {"hk2": "ktest.json"}.get(k, f"{k}.json"))
    D["thermal"] = load_thermal()
    return D


def argmax_agreement(m, a):
    pk, pd = KAG / m / f"{a}.argmax.u16", PI / "ppl" / m / f"{a}.argmax.u16"
    if not (pk.exists() and pd.exists()):
        return None
    x, y = u16(pk), u16(pd)
    return sum(1 for i, j in zip(x, y) if i == j) / len(x) if len(x) == len(y) else None


# ============================================================================== checks
def checks(D):
    C = {}
    th = D["thermal"]
    # HK1
    h = D["hk1"] or {}
    lg = h.get("logits", [])
    pubb = {(r["model"], r["config"], r["impl"], r["act"]): r for r in (jl(PUB / "bench" / "bench.json", []) or []) if not r.get("long")}
    brow = []
    for r in h.get("bench", []):
        p = pubb.get((r["model"], r["config"], "neon", r["act"]))
        ok_t, note = thermal_ok(th, r.get("_thermal"))
        rel = r["ms_per_token_median_run"] / p["ms_per_token_median_run"] - 1 if p else None
        brow.append(dict(model=SHORT[r["model"]], config=r["config"], act=r["act"], ms_new=r["ms_per_token_median_run"],
                         ms_published=p["ms_per_token_median_run"] if p else None, rel=rel,
                         within_5pct=rel is not None and abs(rel) <= 0.05, thermal_ok=ok_t, thermal=note))
    C["HK1"] = dict(logits_identical=sum(r["identical"] for r in lg), logits_total=len(lg),
                    bench=brow, pass_=bool(lg) and all(r["identical"] for r in lg) and len(lg) == 70 and bool(brow)
                    and all(b["within_5pct"] and b["thermal_ok"] for b in brow))
    # HK2
    k = D["hk2"] or {}
    C["HK2"] = dict(tests=len(k.get("tests", [])), worst=k.get("worst_rel_err"), fails=k.get("fails"),
                    pass_=bool(k) and bool(k.get("pass")))
    # HK3
    rows3, ok3 = [], True
    for r in D["summary"]:
        h3 = r["hk3"]
        ok = h3["max_abs_diff"] == 0 and h3["bytes_ok"] and h3["payload_plus_header_equals_step2"]
        ok3 &= ok
        rows3.append((SHORT[r["model"]], r["pair"], r["budget"], r["side"], h3["matrices"], h3["max_abs_diff"],
                      h3["payload_bytes"] + 28, r["step2_storage_bytes"], r["metadata_bytes"], "pass" if ok else "FAIL"))
    pubexp = jl(PUB / "export" / "export.json") or []
    pub8 = next((e for e in pubexp if e.get("model") == "tinystories-8m" and e.get("config") == "esp32s3"), None)
    p3off = next((r for r in D["summary"] if r["pair"] == "P3" and r["side"] == "off"), None)
    p3x = None
    if pub8 and p3off:
        p3x = dict(published_file=pub8["file_bytes"], exporter_file=p3off["file_bytes"],
                   published_arena=pub8["arena_bytes"], exporter_arena=p3off["arena_bytes"],
                   equal=pub8["file_bytes"] == p3off["file_bytes"] and pub8["arena_bytes"] == p3off["arena_bytes"])
    C["HK3"] = dict(rows=rows3, p3_off_vs_published=p3x, pass_=bool(rows3) and ok3)
    # HK4
    rows4, ok4 = [], True
    for (m, a), ref in sorted(D["refs"].items(), key=lambda kv: (MODELS.index(kv[0][0]), kv[0][1])):
        dv = D["dev"].get((m, a))
        if not dv:
            ok4 = False
            rows4.append(dict(model=SHORT[m], artifact=a, sim=ref["sim"], sim_ppl=ref["ppl"], device_ppl=None, ok=False))
            continue
        agr = argmax_agreement(m, a)
        d = dv["ppl"] - ref["ppl"]
        ok = abs(d) <= 0.005 and agr is not None and agr >= 0.995
        ok4 &= ok
        rows4.append(dict(model=SHORT[m], artifact=a, sim=ref["sim"], sim_ppl=ref["ppl"], device_ppl=dv["ppl"], diff=d,
                          argmax_agreement=agr, ok=ok))
    C["HK4"] = dict(rows=rows4, pass_=bool(rows4) and ok4)
    # HK5
    rows5 = []
    for src, rs in (("hk1 bench", h.get("bench", [])), ("kbench", D["kbench"] or []), ("bench", D["bench"] or [])):
        for r in rs:
            ok, note = thermal_ok(th, r.get("_thermal"))
            rows5.append(dict(source=src, ok=ok, note=note))
    lut = jl(PI / "lut" / "lut_run.json")
    if lut:
        ok, note = thermal_ok(th, lut)
        rows5.append(dict(source="lut", ok=ok, note=note))
    C["HK5"] = dict(timed=len(rows5), ok=sum(r["ok"] for r in rows5), bad=[r for r in rows5 if not r["ok"]],
                    pass_=bool(rows5) and all(r["ok"] for r in rows5))
    return C


# ============================================================================== claims
def kbench_rows(D):
    by = {}
    for r in D["kbench"] or []:
        by[(r["K"], r["N"], r["kind"], r["bits"], r["impl"])] = r
    return by


def claims(D, C):
    V = {}
    kb = kbench_rows(D)
    shapes = sorted({(r["K"], r["N"]) for r in D["kbench"] or []}, key=lambda s: (s[0] * s[1], s))
    # H1
    h1 = []
    for K, N in shapes:
        def cpm(kind, bits, impl):
            r = kb.get((K, N, kind, bits, impl))
            return r["cycles_per_mac_median"] if r else None
        i4, i3 = cpm("q", 4, "neon"), cpm("q", 3, "neon")
        k16 = {v: cpm("c", 4, v) for v in ("tbl", "gather", "bucket")}
        k8 = {v: cpm("c", 3, v) for v in ("tbl", "gather", "bucket")}
        b16 = min((v, k) for k, v in k16.items() if v is not None)
        b8 = min((v, k) for k, v in k8.items() if v is not None)
        h1.append(dict(K=K, N=N, int4=i4, int3=i3, int8=cpm("q", 8, "neon"), fp32=cpm("q", 32, "neon"),
                       k16_tbl=k16["tbl"], k16_gather=k16["gather"], k16_bucket=k16["bucket"],
                       k8_tbl=k8["tbl"], k8_gather=k8["gather"], k8_bucket=k8["bucket"],
                       best_k16=b16[1], ratio_k16_int4=b16[0] / i4, best_k8=b8[1], ratio_k8_int3=b8[0] / i3,
                       int4_scalar=cpm("q", 4, "scalar"), qh4=cpm("qh", 4, "neon"), qh3=cpm("qh", 3, "neon")))
    n_ok = sum(r["ratio_k16_int4"] <= 1.0 for r in h1)
    V["H1"] = dict(shapes=len(h1), k16_not_slower=n_ok, k8_not_slower=sum(r["ratio_k8_int3"] <= 1.0 for r in h1),
                   verdict=("supported" if h1 and n_ok >= 0.75 * len(h1) else "corrected") if h1 else "not run", rows=h1)
    # H2
    def lut_ratio(path, model):
        if not Path(path).exists():
            return None
        L = {(int(r["layer"]), r["component"], r["option"]): float(r["latency_us"])
             for r in csv.DictReader(open(path)) if r["model"] == model}
        nl = max(k[0] for k in L) + 1
        H = HEADS[model]
        def tot(fmt):
            return L[(-1, "head", fmt)] + sum(L[(l, "attn", f"{fmt}_kv8_heads{H}")] + L[(l, "mlp", f"{fmt}_full")] for l in range(nl))
        return tot("wk16") / tot("w4")
    h2 = []
    for m in MODELS:
        h2.append(dict(model=SHORT[m], pi=lut_ratio(PI / "lut" / "lut_rpi4_gcc_per_layer.csv", m),
                       kaggle_gcc=lut_ratio(LUT2 / "lut_kaggle_cpu_per_layer.csv", m),
                       kaggle_gcc_rerun=lut_ratio(LUT2 / "lut_kaggle_cpu_gcc_rerun_per_layer.csv", m),
                       kaggle_zig=lut_ratio(LUT2 / "lut_kaggle_cpu_zig_per_layer.csv", m)))
    if all(r["pi"] is not None for r in h2):
        side = lambda v: v > 1  # noqa: E731
        agree_zig = all(side(r["pi"]) == side(r["kaggle_zig"]) for r in h2)
        agree_gcc = all(side(r["pi"]) == side(r["kaggle_gcc"]) for r in h2)
        V["H2"] = dict(rows=h2, agrees_zig=agree_zig, agrees_gcc=agree_gcc,
                       verdict="supported" if agree_zig and not agree_gcc else "corrected")
    else:
        V["H2"] = dict(rows=h2, verdict="not run")
    # H3 / H3b
    pairs = []
    for m in MODELS:
        for pair in ("P1", "P2"):
            for b in ("F15", "F12"):
                a0, a1 = f"{pair}_{b}_off", f"{pair}_{b}_on"
                r0, r1 = D["refs"].get((m, a0)), D["refs"].get((m, a1))
                n0, n1 = D["nll"].get((m, a0)), D["nll"].get((m, a1))
                row = dict(model=SHORT[m], pair=pair, budget=b)
                if r0 and r1:
                    row.update(sim_off=r0["ppl"], sim_on=r1["ppl"], sim_diff=boot_diff(r1["per_window_nll"], r0["per_window_nll"]))
                    if pair == "P2":
                        s0, s1 = r0.get("sim_fp32"), r1.get("sim_fp32")
                        if s0 and s1:
                            row["sim32_off"], row["sim32_on"] = s0["ppl"], s1["ppl"]
                if n0 and n1:
                    row.update(dev_off=math.exp(sum(n0) / len(n0)), dev_on=math.exp(sum(n1) / len(n1)), dev_diff=boot_diff(n1, n0))
                    if "sim_diff" in row:
                        row["dev_minus_sim"] = row["dev_diff"][0] - row["sim_diff"][0]
                s = [x for x in D["summary"] if x["model"] == m and x["pair"] == pair and x["budget"] == b]
                row["units_on"] = next((x["clustered_units"] for x in s if x["side"] == "on"), None)
                row["same_allocation"] = next((x.get("same_allocation") for x in s), None)
                pairs.append(row)
    p1 = [r for r in pairs if r["pair"] == "P1" and "dev_diff" in r]
    if len(p1) == 6:
        ok = all(r["dev_diff"][2] < 0 and abs(r["dev_minus_sim"]) <= 0.005 for r in p1)
        V["H3"] = dict(cases=len(p1), ci_below_0=sum(r["dev_diff"][2] < 0 for r in p1),
                       within_0_005=sum(abs(r["dev_minus_sim"]) <= 0.005 for r in p1), verdict="supported" if ok else "corrected")
    else:
        V["H3"] = dict(verdict="not run", cases=len(p1))
    p2 = [r for r in pairs if r["pair"] == "P2" and r["budget"] == "F12" and "dev_diff" in r]
    if len(p2) == 3:
        V["H3b"] = dict(cases=3, ci_below_0=sum(r["dev_diff"][2] < 0 for r in p2),
                        verdict="supported" if all(r["dev_diff"][2] < 0 for r in p2) else "corrected")
    else:
        V["H3b"] = dict(verdict="not run", cases=len(p2))
    # H4 (NEON W-only ms/token, 5 runs, core 3)
    bb = {(r["model"], r["artifact"]): r for r in D["bench"] or [] if not r.get("profile")}
    bp = {(r["model"], r["artifact"]): r for r in D["bench"] or [] if r.get("profile")}
    h4 = []
    for r in pairs:
        m = next(k for k, v in SHORT.items() if v == r["model"])
        a0, a1 = f"{r['pair']}_{r['budget']}_off", f"{r['pair']}_{r['budget']}_on"
        x0, x1 = bb.get((m, a0)), bb.get((m, a1))
        if x0 and x1:
            cost = x1["ms_per_token_median_run"] / x0["ms_per_token_median_run"] - 1
            mv = lambda x: (x["profile_ms_per_token"]["attn_matvec"] + x["profile_ms_per_token"]["mlp_matvec"]  # noqa: E731
                            + x["profile_ms_per_token"]["classifier"]) if x else None
            h4.append(dict(model=r["model"], pair=r["pair"], budget=r["budget"], off_ms=x0["ms_per_token_median_run"],
                           off_min=x0["ms_per_token_min_run"], off_max=x0["ms_per_token_max_run"],
                           on_ms=x1["ms_per_token_median_run"], on_min=x1["ms_per_token_min_run"], on_max=x1["ms_per_token_max_run"],
                           cost=cost, matvec_off=mv(bp.get((m, a0))), matvec_on=mv(bp.get((m, a1))),
                           rss_off=x0["peak_rss_kb"], rss_on=x1["peak_rss_kb"]))
    V["H4"] = dict(rows=h4, pairs=len(h4), max_cost=max((r["cost"] for r in h4), default=None),
                   verdict=("supported" if all(r["cost"] <= 0.10 for r in h4) else "corrected") if len(h4) == 12 else "not run")
    # H5
    mem = {(r["model"], r["artifact"]): r for r in D["mem"] or []}
    h5, ok5 = [], True
    for r in D["summary"]:
        a = f"{r['pair']}_{r['budget']}_{r['side']}"
        mm = mem.get((r["model"], a))
        eq = r["payload_bytes"] + 28 == r["step2_storage_bytes"] and r["payload_bytes"] + r["metadata_bytes"] == r["file_bytes"]
        arena_ok = mm is None or mm["info"]["arena_bytes"] == r["arena_bytes"]
        fit = None
        if r["pair"] == "P3":
            fit = r["file_bytes"] <= ESP_F and r["arena_bytes"] <= ESP_S
        ok5 &= eq and arena_ok and (fit is not False)
        h5.append(dict(model=SHORT[r["model"]], artifact=a, file_bytes=r["file_bytes"], step2_bytes=r["step2_storage_bytes"],
                       metadata_bytes=r["metadata_bytes"], arena_bytes=r["arena_bytes"],
                       device_arena=mm["info"]["arena_bytes"] if mm else None, vmhwm_kb=mm.get("load_vmhwm_kb") if mm else None,
                       bytes_equal=eq, arena_equal=arena_ok, esp32_fit=fit,
                       overshoot=(r["file_bytes"] - ESP_F) if r["pair"] == "P3" else None))
    V["H5"] = dict(rows=h5, verdict=("supported" if ok5 else "corrected") if h5 else "not run")
    return V, pairs


# ============================================================================== report
def f_(v, d=4):
    return "–" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def ci(t, d=4):
    return "–" if not t else f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


def report(D, C, V, pairs):
    md = ["# Step 5 clustering hardware validation — generated report", "",
          "Generated by `step5_cluster_report.py` from `results/kaggle/clustering/` (Kaggle `step5cluster`) and "
          "`results/pi/clustering/` (Raspberry Pi 4). Plan: `../../STEP5_CLUSTER_PLAN.md`. Every number below is "
          "**Pi 4 (Cortex-A72)** unless marked Kaggle / simulated.", ""]
    b = jl(PI / "build.json") or {}
    lm = jl(PI / "lut" / "lut_rpi4_gcc_meta.json") or {}
    lr = jl(PI / "lut" / "lut_run.json") or {}
    if b:
        md += ["## Setup", "",
               f"Board {b.get('board')}; {b.get('os')}, {b.get('uname')}; {b.get('gcc')}. Runtime `{b.get('cflags')}` "
               f"(`CPU` = cortex-a72), scalar kernels additionally {b.get('scalar_extra_flags')}. Binary `saja2` SHA-1 "
               f"{b.get('saja2_sha1')}; published `saja` {b.get('published_saja_sha1')} (unchanged)."
               + (f" Portable LUT: `{' '.join(lm.get('flags', []))}`, {lm.get('kernels_profiled')} kernels, "
                  f"{lr['t1'] - lr['t0']:.0f} s, throttle {lr['throttled_before']} -> {lr['throttled_after']}." if lm and lr else ""), ""]
    md += ["## Checks", ""]
    md += table(["#", "Result", "Detail"], [
        ["HK1", "pass" if C["HK1"]["pass_"] else "FAIL",
         f"logits identical {C['HK1']['logits_identical']}/{C['HK1']['logits_total']} (35 files × f32/a8); "
         f"control bench within ±5 %: {sum(b['within_5pct'] for b in C['HK1']['bench'])}/{len(C['HK1']['bench'])}"],
        ["HK2", "pass" if C["HK2"]["pass_"] else "FAIL", f"{C['HK2']['tests']} kernel×shape tests, worst rel. error {f_(C['HK2']['worst'], 2) if C['HK2']['worst'] is None else format(C['HK2']['worst'], '.2e')}"],
        ["HK3", "pass" if C["HK3"]["pass_"] else "FAIL", f"{len(C['HK3']['rows'])} exports: max |Δw| = 0 and bytes = Step 2 model"
         + (f"; P3 off vs published 8M esp32s3: {'equal' if C['HK3']['p3_off_vs_published']['equal'] else 'DIFFERENT'}"
            if C["HK3"]["p3_off_vs_published"] else "")],
        ["HK4", "pass" if C["HK4"]["pass_"] else "FAIL", f"{sum(r['ok'] for r in C['HK4']['rows'])}/{len(C['HK4']['rows'])} files: |ΔPPL| ≤ 0.005 and greedy agreement ≥ 99.5 %"],
        ["HK5", "pass" if C["HK5"]["pass_"] else "FAIL", f"{C['HK5']['ok']}/{C['HK5']['timed']} timed numbers unthrottled"],
    ])
    md += ["", "### HK1 control bench (published `.sajb`, new binary vs `STEP5_REPORT.md` §3)", ""]
    md += table(["model", "config", "act", "ms/tok new", "ms/tok published", "Δ", "thermal"],
                [[b["model"], b["config"], b["act"], f_(b["ms_new"], 3), f_(b["ms_published"], 3),
                  "–" if b["rel"] is None else f"{100 * b['rel']:+.1f} %", b["thermal"]] for b in C["HK1"]["bench"]])
    md += ["", "### HK4 device vs simulation (512 windows)", ""]
    md += table(["model", "file", "reference", "sim PPL", "device PPL", "Δ", "greedy agreement"],
                [[r["model"], r["artifact"], r["sim"], f_(r["sim_ppl"], 5), f_(r.get("device_ppl"), 5), f_(r.get("diff"), 5),
                  "–" if r.get("argmax_agreement") is None else f"{100 * r['argmax_agreement']:.2f} %"] for r in C["HK4"]["rows"]])
    # kernels
    h1 = V["H1"]
    md += ["", "## Kernels (H1): cycles per multiply-accumulate, median of 7 (core 3, PMU)", "",
           "k16 / k8 variants: (a) `gather` scalar, (b) `tbl` NEON, (c) `bucket` scalar. INT rows: published kernels, "
           "same session. Ratio = best k16 ÷ INT4 NEON W-only (k8 ÷ INT3).", ""]
    md += table(["K×N", "FP32", "INT8", "INT4", "INT3", "INT4 fp16-s", "k16 tbl", "k16 gather", "k16 bucket", "k16/INT4",
                 "k8 tbl", "k8 gather", "k8 bucket", "k8/INT3"],
                [[f"{r['K']}×{r['N']}", f_(r["fp32"], 3), f_(r["int8"], 3), f_(r["int4"], 3), f_(r["int3"], 3), f_(r["qh4"], 3),
                  f_(r["k16_tbl"], 3), f_(r["k16_gather"], 3), f_(r["k16_bucket"], 3), f"{r['ratio_k16_int4']:.2f} ({r['best_k16']})",
                  f_(r["k8_tbl"], 3), f_(r["k8_gather"], 3), f_(r["k8_bucket"], 3), f"{r['ratio_k8_int3']:.2f} ({r['best_k8']})"]
                 for r in h1.get("rows", [])])
    md += ["", "### Whole-model LUT ratio k16 / INT4 (H2)", ""]
    md += table(["model", "Pi 4 gcc", "Kaggle gcc (published)", "Kaggle gcc rerun", "Kaggle zig cc"],
                [[r["model"], f_(r["pi"], 3), f_(r["kaggle_gcc"], 3), f_(r["kaggle_gcc_rerun"], 3), f_(r["kaggle_zig"], 3)]
                 for r in V["H2"]["rows"]])
    # pairs
    md += ["", "## Clustered vs unclustered allocations on the device (H3, H3b, H4)", "",
           "Diff = on − off, paired bootstrap 95 % CI over the 512 windows (1,000 resamples, seed 0, Python `random`).", ""]
    md += table(["model", "pair", "budget", "sim off", "sim on", "sim diff", "device off", "device on", "device diff [95 % CI]",
                 "device − sim", "clustered units (on)"],
                [[r["model"], r["pair"], r["budget"], f_(r.get("sim_off")), f_(r.get("sim_on")), ci(r.get("sim_diff")),
                  f_(r.get("dev_off")), f_(r.get("dev_on")), ci(r.get("dev_diff")), f_(r.get("dev_minus_sim"), 4),
                  ", ".join(r["units_on"] or []) or "–"] for r in pairs])
    p2 = [r for r in pairs if r["pair"] == "P2" and "sim32_off" in r]
    if p2:
        md += ["", "fp16 scales vs fp32 scale arithmetic (open issue 3, Kaggle simulation, same allocations):", ""]
        md += table(["model", "budget", "off sim-fp32", "off sim-fp16", "on sim-fp32", "on sim-fp16"],
                    [[r["model"], r["budget"], f_(r["sim32_off"]), f_(r["sim_off"]), f_(r["sim32_on"]), f_(r["sim_on"])] for r in p2])
    md += ["", "### ms/token on vs off (H4; NEON W-only, FP32 KV cache, 256 tokens, median of 5 [min, max])", ""]
    md += table(["model", "pair", "budget", "off ms/tok", "on ms/tok", "cost", "matvec ms off / on", "peak RSS KB off / on"],
                [[r["model"], r["pair"], r["budget"], f"{r['off_ms']:.3f} [{r['off_min']:.3f}, {r['off_max']:.3f}]",
                  f"{r['on_ms']:.3f} [{r['on_min']:.3f}, {r['on_max']:.3f}]", f"{100 * r['cost']:+.1f} %",
                  f"{f_(r['matvec_off'], 3)} / {f_(r['matvec_on'], 3)}", f"{r['rss_off']} / {r['rss_on']}"] for r in V["H4"]["rows"]])
    p3 = {r["side"]: r for r in D["summary"] if r["pair"] == "P3"}
    n0, n1 = D["nll"].get(("tinystories-8m", "P3_esp32s3_off")), D["nll"].get(("tinystories-8m", "P3_esp32s3_on"))
    if p3 and n0 and n1:
        md += ["", "### P3 (extra): 8M ESP32-S3 deployment files with the Step 3 KV scheme (n3_k4v8_s4w60), device PPL", "",
               "Reference = the Step 3 simulation (KV cache simulated) from the selection JSON (`val_ppl`).", ""]
        d = boot_diff(n1, n0)
        md += table(["file", "Step 3 sim PPL", "device PPL", "device − sim"],
                    [[f"P3_esp32s3_{s}", f"{p3[s]['json_val_ppl']:.5f}", f"{math.exp(sum(n) / len(n)):.5f}",
                      f"{math.exp(sum(n) / len(n)) - p3[s]['json_val_ppl']:+.5f}"] for s, n in (("off", n0), ("on", n1))])
        md += ["", f"Device on − off: {ci(d)} (Step 3 simulation: {p3['on']['json_val_ppl'] - p3['off']['json_val_ppl']:+.4f})."]
    md += ["", "## Files and memory (H5)", ""]
    md += table(["model", "file", "file B", "Step 2 model B", "metadata B", "arena B", "device arena B", "VmHWM KB", "ESP32 fit"],
                [[r["model"], r["artifact"], f"{r['file_bytes']:,}", f"{r['step2_bytes']:,}", f"{r['metadata_bytes']:,}",
                  f"{r['arena_bytes']:,}", f_(r["device_arena"]), f_(r["vmhwm_kb"]),
                  "–" if r["esp32_fit"] is None else ("yes" if r["esp32_fit"] else f"no (+{r['overshoot']:,} B)")] for r in V["H5"]["rows"]])
    md += ["", "## Claims", ""]
    mc = V["H4"]["max_cost"]
    max_cost = "–" if mc is None else f"{100 * mc:+.1f} %"
    md += table(["#", "Verdict", "Basis"], [
        ["H1", V["H1"]["verdict"], f"k16 ≤ INT4 on {V['H1'].get('k16_not_slower')}/{V['H1'].get('shapes')} shapes; "
         f"k8 ≤ INT3 on {V['H1'].get('k8_not_slower')}/{V['H1'].get('shapes')}"],
        ["H2", V["H2"]["verdict"], f"Pi side of 1 agrees with zig: {V['H2'].get('agrees_zig')}, with gcc: {V['H2'].get('agrees_gcc')}"],
        ["H3", V["H3"]["verdict"], f"CI < 0 in {V['H3'].get('ci_below_0')}/{V['H3'].get('cases')}; within 0.005 of sim in {V['H3'].get('within_0_005')}"],
        ["H3b", V["H3b"]["verdict"], f"F12 CI < 0 in {V['H3b'].get('ci_below_0')}/{V['H3b'].get('cases')}"],
        ["H4", V["H4"]["verdict"], f"max cost {max_cost} over {V['H4']['pairs']} pairs"],
        ["H5", V["H5"]["verdict"], "file = Step 2 model + metadata, arena = planner, ESP32 fit (P3)"],
    ])
    return md


# ============================================================================== HK6 audit
def audit(D, C, V, pairs):
    A = {"problems": []}
    P = A["problems"]
    for (m, a), r in D["dev"].items():                          # device PPL from per-window NLL
        n = D["nll"].get((m, a))
        if n is None:
            P.append(f"{m} {a}: no per-window NLL file")
            continue
        p = math.exp(sum(n) / len(n))
        if abs(p - r["ppl"]) > 1e-5 * r["ppl"]:
            P.append(f"{m} {a}: device PPL {r['ppl']} != exp(mean window NLL) {p}")
        if len(n) != 512:
            P.append(f"{m} {a}: {len(n)} windows")
    for (m, a), r in D["refs"].items():                         # reference PPL from per-window NLL
        p = math.exp(sum(r["per_window_nll"]) / len(r["per_window_nll"]))
        if abs(p - r["ppl"]) > 1e-6 * r["ppl"]:
            P.append(f"{m} {a}: reference PPL {r['ppl']} != exp(mean window NLL) {p}")
        if abs(r["k0"]) > 1e-4:
            P.append(f"{m} {a}: K0 sim-fp32 vs Step 2 JSON val_ppl differs by {r['k0']}")
    for r in pairs:                                             # CIs reproducible (same seed)
        if "dev_diff" in r:
            m = next(k for k, v in SHORT.items() if v == r["model"])
            again = boot_diff(D["nll"][(m, f"{r['pair']}_{r['budget']}_on")], D["nll"][(m, f"{r['pair']}_{r['budget']}_off")])
            if again != r["dev_diff"]:
                P.append(f"{r['model']} {r['pair']} {r['budget']}: CI not reproducible")
    for r in D["summary"]:                                      # bytes
        if r["payload_bytes"] + r["metadata_bytes"] != r["file_bytes"]:
            P.append(f"{r['model']} {r['pair']} {r['budget']} {r['side']}: payload + metadata != file bytes")
    res = OUT / "STEP5_CLUSTER_RESULTS.md"                      # quoted numbers traceable to the generated report / CSVs
    if res.exists():
        gen = (OUT / "STEP5_CLUSTER_REPORT.md").read_text(encoding="utf-8") + "".join(
            p.read_text() for p in OUT.glob("*.csv")) + json.dumps(C) + json.dumps(V)
        gen_nums = set(re.findall(r"[-+]?\d[\d,]*\.\d+|\d[\d,]{3,}", gen))
        miss = [x for x in set(re.findall(r"[-+]?\d[\d,]*\.\d+|\d[\d,]{3,}", res.read_text(encoding="utf-8")))
                if x not in gen_nums and x.lstrip("+-") not in gen_nums and x.replace(",", "") not in gen.replace(",", "")]
        A["results_numbers_not_in_generated_outputs"] = sorted(miss)
        if miss:
            P.append(f"STEP5_CLUSTER_RESULTS.md quotes {len(miss)} numbers not found in the generated outputs")
    A["ok"] = not P
    return A


def main():
    D = load()
    OUT.mkdir(parents=True, exist_ok=True)
    C = checks(D)
    V, pairs = claims(D, C)
    (OUT / "STEP5_CLUSTER_REPORT.md").write_text("\n".join(report(D, C, V, pairs)) + "\n", encoding="utf-8")
    (OUT / "checks.json").write_text(json.dumps(C, indent=1, default=str))
    (OUT / "verdicts.json").write_text(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in V.items()},
                                                  indent=1, default=str))
    wcsv(OUT / "kernels.csv", V["H1"].get("rows", []))
    wcsv(OUT / "pairs.csv", [{k: (json.dumps(v) if isinstance(v, (list, tuple)) else v) for k, v in r.items()} for r in pairs])
    wcsv(OUT / "speed.csv", V["H4"]["rows"])
    wcsv(OUT / "files.csv", V["H5"]["rows"])
    wcsv(OUT / "lut_ratios.csv", V["H2"]["rows"])
    print("wrote", OUT / "STEP5_CLUSTER_REPORT.md")
    for k in ("HK1", "HK2", "HK3", "HK4", "HK5"):
        print(k, "pass" if C[k]["pass_"] else "FAIL/not run")
    for k, v in V.items():
        print(k, v["verdict"])
    if "--audit" in sys.argv:
        A = audit(D, C, V, pairs)
        (OUT / "audit").mkdir(exist_ok=True)
        (OUT / "audit" / "audit.json").write_text(json.dumps(A, indent=1))
        print("HK6 audit:", "ALL OK" if A["ok"] else A["problems"])


if __name__ == "__main__":
    main()
