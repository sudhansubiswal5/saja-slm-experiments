"""Numbers quoted in STEP2_CLUSTER_VALIDATION.md and STEP3_CLUSTER_RESULTS.md, regenerated from the result files and
searched for verbatim in the text (pure Python)."""
import csv, json
from pathlib import Path

ROOT = Path(r"C:\Users\sudha\Desktop\Llm_evaluation")
V = ROOT / "step_2" / "results" / "clustering_validation"
C3 = ROOT / "step_3" / "results" / "clustering"
md2 = (V / "STEP2_CLUSTER_VALIDATION.md").read_text(encoding="utf-8").replace("**", "")
md3 = (C3 / "STEP3_CLUSTER_RESULTS.md").read_text(encoding="utf-8").replace("**", "")
S = {"tinystories-1m": "1M", "tinystories-3m": "3M", "tinystories-8m": "8M"}
rows = list(csv.DictReader(open(V / "comparisons_validation.csv")))
want = []


def g(lab, m, sc, st, d=3):
    r = next(r for r in rows if r["comparison"] == lab and r["model"] == m and r["scenario"] == sc and r["eval_set"] == st)
    if r["same_allocation"] == "True" and abs(float(r["diff"])) < 1e-4:
        return "0 (same"
    return f"{float(r['diff']):+.{d}f} [{float(r['ci_lo']):+.{d}f}, {float(r['ci_hi']):+.{d}f}]"


# V1 table, fp32 / fp16 on both sets
for m in S:
    for sc in ("F20", "F15", "F12", "F20_T25"):
        cells = [g(l, m, sc, st) for l in ("V1 fp32: R1_both - R0", "V1 fp16: R2on_both - R2off")
                 for st in ("step1_512", "step0_rest")]
        line = f"| {S[m]} | {sc} | " + " | ".join(c if c != "0 (same" else "0 (same)" for c in cells) + " |"
        want.append(("md2", f"V1 {m} {sc}", line))
# kv4
want += [("md2", "kv4 published 512", g("published fp32: R1 - R0", "tinystories-8m", "esp32s3_kv4", "step1_512")),
         ("md2", "kv4 published rest", g("published fp32: R1 - R0", "tinystories-8m", "esp32s3_kv4", "step0_rest"))]
# V5 rows
for lab, run in (("V5: R1_both both - path A", "R1_both"), ("V5 fp16: R2on_both both - path A", "R2on_both")):
    for r in rows:
        if r["comparison"] == lab and r["eval_set"] == "step1_512" and r["same_allocation"] == "False":
            want.append(("md2", f"V5 {run} {r['model']} {r['scenario']}",
                         f"| {run} | {S[r['model']]} | {r['scenario']} | {g(lab, r['model'], r['scenario'], 'step1_512')} | "
                         f"{g(lab, r['model'], r['scenario'], 'step0_rest')} |"))
# PPL table on the second set
re = {(run, m): json.loads((V / "reeval_step0_rest" / run / m / "reeval.json").read_text())
      for run in ("R0", "R1_both", "R2off", "R2on_both") for m in S}
for m in S:
    c = []
    for sc in ("F15", "F12"):
        c.append(f"{re['R0', m]['records'][f'{sc}/ilp_refined']['val_ppl']:.3f} -> "
                 f"{re['R1_both', m]['records'][f'{sc}/ilp_refined_both']['val_ppl']:.3f}")
        c.append(f"{re['R2off', m]['records'][f'{sc}/ilp_refined']['val_ppl']:.3f} -> "
                 f"{re['R2on_both', m]['records'][f'{sc}/ilp_refined_both']['val_ppl']:.3f}")
    want.append(("md2", f"PPL rest {m}", f"| {S[m]} | {re['R0', m]['base_val_ppl']:.3f} | " + " | ".join(c) + " |"))
# V3 shares
v3 = json.loads((V / "verdicts_validation.json").read_text())["V3"]["shares"]
for st in ("step1_512", "step0_rest"):
    for m in S:
        s = v3[st][m]
        pct = f"{100 * s['share']:.2f}" if (st, m) == ("step1_512", "tinystories-8m") else f"{100 * s['share']:.1f}"
        want.append(("md2", f"V3 {st} {m}", f"{s['fp16_diff']:+.3f} / {s['fp32_diff']:+.3f} = {pct} % "
                                            f"[{100 * s['ci_lo']:.1f}, {100 * s['ci_hi']:.1f}]".replace("+", "")))
# checks
ck = json.loads((V / "checks_validation.json").read_text())
info = ck["V-K2"]["info"]
want += [("md2", "windows", f"{info['windows']:,} windows"), ("md2", "tokens", f"{info['tokens']:,} predicted tokens"),
         ("md2", "V-K4 records", f"{ck['V-K4']['records']} Step 2 records")]
paths = list(csv.DictReader(open(V / "refine_paths.csv")))
kv4 = next(p for p in paths if p["run"] == "R1_both" and p["model"] == "tinystories-8m" and p["scenario"] == "esp32s3_kv4")
want += [("md2", "kv4 calib A", f"{float(kv4['calib_A']):.4f}"), ("md2", "kv4 calib B", f"{float(kv4['calib_B']):.4f}")]
f12 = next(p for p in paths if p["run"] == "R1_both" and p["model"] == "tinystories-8m" and p["scenario"] == "F12")
want.append(("md2", "reinserted 8M F12", f"up to {f12['reinserted']} for 8M F12"))
audit = (V / "audit" / "audit_output.txt").read_text()
for n in ("708 held-out PPLs", "127 comparisons", "462 allocations", "446 clustered options"):
    want.append(("audit", n, n.split()[0]))

# Step 3
ps = list(csv.DictReader(open(C3 / "step3_cluster_per_scheme.csv")))
for r in ps:
    if r["model"] == "tinystories-8m":
        want.append(("md3", f"8M {r['scheme']}",
                     f"| {r['scheme']} | {float(r['ppl_off']):.4f} | {float(r['ppl_on']):.4f} | {float(r['diff']):+.4f} "
                     f"[{float(r['ci_lo']):+.4f}, {float(r['ci_hi']):+.4f}] | {float(r['calib_off']):.4f} / {float(r['calib_on']):.4f} |"))
v4 = json.loads((C3 / "verdicts_step3_cluster.json").read_text())["V4"]["rows"]
for r in v4:
    want.append(("md3", f"V4 {r['model']}", f"{r['ppl_off']:.4f} | {r['ppl_on']:.4f}"))
    want.append(("md3", f"V4 bytes {r['model']}", f"{r['storage_off']:,} / {r['storage_on']:,} | {r['ram_off']:,} / {r['ram_on']:,}"))
k3 = json.loads((C3 / "verdicts_step3_cluster.json").read_text())["checks_detail"]["V-K3"]["rows"]
want.append(("md3", "V-K3 max", f"{max(abs(r['dppl']) for r in k3 if r.get('dppl') is not None):.1e}".replace("e-0", "e-")))
want.append(("md3", "8M headroom", f"{6291456 - v4[2]['storage_on']:,} B"))

miss = []
for where, what, s in want:
    text = {"md2": md2, "md3": md3, "audit": audit}[where]
    if where == "md2" and what.startswith("V-K4") is False and what in ("windows", "tokens"):
        pass
    if s not in text:
        miss.append((where, what, s))
print(f"{len(want)} quoted values checked, {len(miss)} not found verbatim:")
for m in miss:
    print("  ", m)
