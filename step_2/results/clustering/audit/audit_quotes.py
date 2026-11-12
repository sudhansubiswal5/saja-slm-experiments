"""Every number quoted in STEP2_CLUSTER_RESULTS.md, regenerated from the result files and searched for in the text."""
import csv, json
from pathlib import Path

R = Path(r"C:\Users\sudha\Desktop\Llm_evaluation\step_2\results\clustering")
md = (R / "STEP2_CLUSTER_RESULTS.md").read_text(encoding="utf-8").replace("−", "-").replace("**", "")
M = {"1M": "tinystories-1m", "3M": "tinystories-3m", "8M": "tinystories-8m"}
want, miss = [], []


def f(x, d=3, sign=True):
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


cmp = {(r["comparison"], r["model"], r["scenario"], r["method"]): r for r in csv.DictReader(open(R / "comparisons.csv"))}
for lab in ("R1 - R0", "R2on - R2off", "R4on - R4off"):
    for mm in M.values():
        for sc in ("F15", "F12") + (("F20", "F20_T25") if lab == "R1 - R0" else ()):
            r = cmp[(lab, mm, sc, "ilp_refined")]
            want.append((f"{lab} {mm} {sc}", f"{f(float(r['diff']))} [{f(float(r['ci_lo']))}, {f(float(r['ci_hi']))}]"))
r = cmp[("R1 - R0", M["8M"], "esp32s3_kv4", "ilp_refined")]
want.append(("8M kv4 loss", f"{f(float(r['diff']), 3)} [{f(float(r['ci_lo']))}, {f(float(r['ci_hi']))}]"))
r = cmp[("R1 - R0", M["8M"], "esp32s3_kv4", "ilp")]
want.append(("8M kv4 ILP", f"{f(float(r['diff']), 4)} [{f(float(r['ci_lo']), 4)}, {f(float(r['ci_hi']), 4)}]"))
for mm in M.values():
    r = cmp[("R3on - R3off", mm, "F20_T25", "ilp_refined")]
    want.append((f"R3on-R3off {mm}", f(float(r["diff"]))))
    r = cmp[("R3off - R0", mm, "F20_T25", "ilp_refined")]
    want.append((f"R3off-R0 {mm}", f(float(r["diff"]), 1)))

runs = {(r["run"], r["model"], r["scenario"], r["method"]): r for r in csv.DictReader(open(R / "runs.csv"))}
for mm in M.values():
    for sc in ("F15", "F12"):
        for rn in ("R0", "R1"):
            want.append((f"PPL {rn} {mm} {sc}", f(float(runs[(rn, mm, sc, "ilp_refined")]["val_ppl"]), 3, False)))
    for rn in ("R2off", "R2on"):
        want.append((f"PPL {rn} {mm} F12", f(float(runs[(rn, mm, "F12", "ilp_refined")]["val_ppl"]), 3, False)))
    for rn in ("R0", "R1", "R3on"):
        want.append((f"PPL {rn} {mm} F20_T25", f(float(runs[(rn, mm, "F20_T25", "ilp_refined")]["val_ppl"]), 3, False)))
want.append(("1M F12 R2off", "9.754"))

for r in csv.DictReader(open(R / "uniform_k4.csv")):
    if r.get("diff"):
        want.append((f"K4 {r['model']} {r['pair']}", f"{f(float(r['diff']))} [{f(float(r['ci_lo']))}, {f(float(r['ci_hi']))}]"))
for r in csv.DictReader(open(R / "additivity.csv")):
    for k in ("rho_off", "rho_on", "rho_on_multi"):
        want.append((f"C3 {r['model']} {k}", f(float(r[k]), 3, False)))
    want.append((f"C3 {r['model']} diff", f"{f(float(r['diff']))} [{f(float(r['ci_lo']))}, {f(float(r['ci_hi']))}]"))
    for k in ("alpha_clustered_mean", "alpha_other_mean"):
        want.append((f"C3 {r['model']} {k}", f(float(r[k]), 2, False)))

ch = [r for r in csv.DictReader(open(R / "choices.csv")) if r["run"] == "R1"]
for mm in M.values():
    row = " | ".join(str(sum(1 for r in ch if r["model"] == mm and r["component"] == c and r["k"] == k))
                     for c in ("attn", "mlp", "head") for k in ("k16", "k8"))
    want.append((f"C2 row {mm}", f"| {[k for k, v in M.items() if v == mm][0]} | {row} |"))
want.append(("C2 total", f"{len(ch)} clustered units"))

lm = json.loads((R / "lut_meta.json").read_text())
z, g = lm["kaggle_cpu_zig"]["ms_per_token_by_weight_format"]["tinystories-8m"], lm["kaggle_cpu"]["ms_per_token_by_weight_format"]["tinystories-8m"]
want.append(("ms/token", f"INT8 {z['w8']:.2f} vs {g['w8']:.2f}, INT4 {z['w4']:.2f} vs {g['w4']:.2f}, k16 {z['wk16']:.2f} vs {g['wk16']:.2f}"))
lut = {}
for dev in ("kaggle_cpu", "kaggle_cpu_zig"):
    for r in csv.DictReader(open(R / "lut" / f"lut_{dev}_per_layer.csv")):
        if r["model"] == "tinystories-8m" and r["layer"] == "0" and r["component"] == "mlp":
            lut[dev, r["option"]] = float(r["latency_us"])
want.append(("zig w4 MLP", f"zig {lut['kaggle_cpu_zig', 'w4_full']:.0f} µs vs gcc {lut['kaggle_cpu', 'w4_full']:.0f} µs"))
want.append(("k16 MLP", f"stays at {lut['kaggle_cpu_zig', 'wk16_full']:.0f} µs (gcc {lut['kaggle_cpu', 'wk16_full']:.0f} µs)"))

for what, s in want:
    if s not in md:
        miss.append((what, s))
print(f"{len(want)} quoted values checked, {len(miss)} not found verbatim:")
for m in miss:
    print("  ", m)
