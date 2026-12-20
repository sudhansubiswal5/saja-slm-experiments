"""Independent audit of STEP4_V3_RESULTS.md against the Step 4 v3 result files.

Checks W1-W8 of CLOSEOUT_PLAN.md. Reads only result files (CSV / JSON) and the write-up; shares no code with step4_v3.py.
Every number is recomputed from the files, formatted as the write-up prints it, and must appear in the write-up.

Usage: python -I audit_step4_writeup.py <step4 results folder> <STEP4_V3_RESULTS.md>
"""
import csv
import json
import os
import sys
from collections import defaultdict

RES, DOC = sys.argv[1], sys.argv[2]
doc = open(DOC, encoding="utf-8").read()
fails, done = [], []


def rows(name):
    with open(os.path.join(RES, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def js(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def check(tag, ok, what):
    (done if ok else fails).append(f"{tag}: {what}")


def in_doc(tag, s):
    check(tag, s in doc, f"write-up contains '{s}'")


# W1 C runtime
rt = rows("runtime.csv")
check("W1", len(rt) == 52, f"52 runtime rows (found {len(rt)})")
check("W1", all(r["plan_ok"] == "True" for r in rt), "every plan_ok")
check("W1", all(int(r["sajb_bytes"]) == int(r["runtime_file_model"]) for r in rt), "sajb = runtime-file model")
dmax = max(abs(float(r["c_ppl"]) - float(r["sim_ppl"])) for r in rt)
check("W1", dmax <= 0.001, f"max |c - sim| recomputed {dmax:.6f} <= 0.001")
in_doc("W1", f"max \\|ΔPPL\\| {dmax:.4f}".rstrip("0"))
gmin = min(float(r["c_greedy"]) for r in rt)
in_doc("W1", f"≥ {gmin:.4f}")
by = {(r["variant"], r["model"], r["config"]): r for r in rt}
for key, label in [(("kd", "tinystories-8m", "F15"), "+2.6e-5"), (("training_free", "tinystories-3m", "F20_T25_orig"), "+6.6e-4")]:
    v = float(by[key]["c_ppl"]) - float(by[key]["sim_ppl"])
    mant, exp = f"{v:+.1e}".split("e")
    check("W1", f"{mant}e{int(exp)}" == label, f"{key} C - sim {v:+.2e} printed as {label}")
    in_doc("W1", label)

# W2 MCU files
for r in rt:
    if r["config"] in ("esp32s3", "on_esp32s3"):
        b, a = int(r["sajb_bytes"]), int(r["arena_bytes"])
        check("W2", b <= 6 * 2**20 and a <= 320 * 1024, f"{r['variant']} {r['model']} {r['config']} {b} B, arena {a} B fit")
        in_doc("W2", f"{b:,}")
        in_doc("W2", f"{a:,}")

# W3 K7 numbers
k7 = js("checks.json")["K7_numpy_decoder"]
check("W3", k7["passed"] is False, "K7 recorded as failed")
in_doc("W3", f"argmax {k7['min_argmax']:.4f}")
in_doc("W3", f"\\|ΔPPL\\| {k7['max_dppl']:.4f}")
fr = {(r["variant"], r["model"], r["config"]): r for r in rows("files.csv")}
r3 = fr[("training_free", "tinystories-3m", "F20_T25_orig")]
d3 = abs(float(r3["decoder_ppl"]) - float(r3["decoder_sim_ppl"]))
in_doc("W3", f"\\|ΔPPL\\| {d3:.4f}")
in_doc("W3", f"argmax {float(r3['decoder_argmax']):.4f}")
bad = [k for k, r in fr.items() if r["decoder_argmax"] and (float(r["decoder_argmax"]) < 0.99 or abs(float(r["decoder_ppl"]) - float(r["decoder_sim_ppl"])) > 0.01)]
check("W3", len(bad) == 2, f"2 files fail the K7 rule in files.csv: {bad}")

# W4 K7 diagnostic
dg = js("diag/diag_k7.json")
g = defaultdict(list)
for r in dg["rows"]:
    g[(r["model"], r["file"])].append(r)
for key, rs in g.items():
    cells = []
    for m in ("decoder", "noise", "k8"):
        cells.append(f"{min(x[m]['argmax_agreement'] for x in rs):.4f} / {max(abs(x[m]['d_ppl']) for x in rs):.4f}")
    line = " | ".join(cells)
    in_doc("W4", line)
    s0 = [x for x in rs if x["stream"] == 0][0]
    if key == ("tinystories-8m", "F15_kd"):
        in_doc("W4", f"{s0['decoder']['ppl_a']:.6f}")
        in_doc("W4", f"5.5745 → {s0['decoder']['ppl_b']:.4f}")
        in_doc("W4", f"{s0['decoder']['d_ppl']:.4f} from the simulation")
    if key == ("tinystories-3m", "F20_T25_orig"):
        in_doc("W4", f"{s0['decoder']['ppl_a']:.6f}")
        in_doc("W4", f"21.0031 → {s0['decoder']['ppl_b']:.4f}")
        in_doc("W4", f"by {s0['decoder']['d_ppl']:.4f} on stream 0")
for s in dg["summary"]:
    if s["file"] == "F20_T25_orig":
        in_doc("W4", f"{s['decoder']['d_ppl_all_streams']:+.4f} (PPL {s['decoder']['ppl_b_all']:.2f})")
# the GPU-run simulation values quoted in the write-up
in_doc("W4", f"{float(fr[('kd', 'tinystories-8m', 'F15')]['decoder_sim_ppl']):.4f} →")
in_doc("W4", f"{float(r3['decoder_sim_ppl']):.4f} →")

# W5 K6
k6 = js("diag/diag_k6.json")
hits = sum(v["kd_windows_hitting_eval"] for v in k6.values())
check("W5", hits == 1, f"1 KD window hits the 512 (found {hits})")
check("W5", k6["1"]["eval_windows"] == [83, 84] and k6["1"]["longest_run_tokens"]["eval"] == 166, "seed 1: windows 83-84, 166 tokens")
in_doc("W5", "**83-84**")
in_doc("W5", "**166 tokens**")
rest = " / ".join(str(k6[s]["kd_windows_hitting_rest"]) for s in "012")
in_doc("W5", f"{rest} distillation windows")
runs = " / ".join(str(k6[s]["longest_run_tokens"]["rest"]) for s in "012")
in_doc("W5", f"{runs} tokens")
kd_all = js("checks.json")["K6_data"]["kddata"]["kd_windows_sharing_a_run"]
check("W5", kd_all == {"calibration": 0, "step1_512": 1, "step0_rest": sum(k6[s]["kd_windows_hitting_rest"] for s in "012")}, f"K6 totals agree with diag {kd_all}")

# W6 A6
kd = rows("kd.csv")
a6 = [r for r in kd if r["seed"] == "0" and (r["config"] == "F12" or (r["config"] == "F20_T25" and r["model"] == "tinystories-1m") or (r["config"] == "F20" and r["model"] != "tinystories-1m"))]
check("W6", len(a6) == 12, f"12 A6 rows (found {len(a6)})")
gaps = [float(r["gap_closed_percent"]) for r in a6]
check("W6", all(float(r["ci_hi"]) < 0 for r in a6), "every A6 CI below 0")
in_doc("W6", f"**{min(gaps):.1f} to {max(gaps):.1f} %**")
f12 = [float(r["gap_closed_percent"]) for r in a6 if r["config"] == "F12"]
in_doc("W6", f"F12: {min(f12):.1f}-{max(f12):.1f} %")
for m, lab in (("tinystories-3m", None), ("tinystories-8m", None), ("tinystories-1m", None)):
    v = sorted(float(r["gap_closed_percent"]) for r in a6 if r["model"] == m and r["config"] != "F12")
    in_doc("W6", f"{v[0]:.1f}-{v[1]:.1f} %")
orig = [float(r["gap_closed_percent"]) for r in kd if r["seed"] == "0" and r["config"] == "F20_T25_orig"]
in_doc("W6", f"({min(orig):.1f}-{max(orig):.1f} %)")
tf = {(r["model"], r["config"]): r for r in rows("files.csv") if r["variant"] == "training_free"}
o = " / ".join(f"{float(tf[(m, 'F20_T25_orig')]['file_eval']):.1f}" for m in ("tinystories-1m", "tinystories-3m", "tinystories-8m"))
in_doc("W6", f"PPL is {o}")
spread = []
for m in ("tinystories-1m", "tinystories-3m", "tinystories-8m"):
    for s in ("step1_512", "step0_rest"):
        v = [float(r["gap_closed_percent"]) for r in kd if r["model"] == m and r["config"] == "F12" and r["eval_set"] == s]
        spread.append(max(v) - min(v))
check("W6", max(spread) <= 0.6, f"three seeds agree within 0.6 points at F12 (max spread {max(spread):.2f})")
lo20 = min(float(r["gap_closed_percent"]) for r in a6 if r["config"] != "F12")
hi20 = max(float(r["gap_closed_percent"]) for r in kd if r["seed"] == "0" and r["config"] in ("F20", "F20_T25"))
check("W6", round(lo20) == 31 and round(hi20) == 77, f"F20 / F20_T25 range {lo20:.1f}-{hi20:.1f} printed as 31-77")

# W7 A2
sz = rows("sizes.csv")
saja = [r for r in sz if r["saja_bytes"]]
eq_any = sum(int(r["saja_bytes"]) in (int(r["weights_only_model"]), int(r["runtime_file_model"]), int(r["model_bytes"])) for r in saja)
check("W7", eq_any == 0, f".saja equal to a model: {eq_any}")
eq_b = sum(int(r["sajb_bytes"]) == int(r["runtime_file_model"]) for r in sz)
eq_w = sum(int(r["weights_norms_plus_28"]) == int(r["weights_only_model"]) for r in sz)
check("W7", eq_b == 42 and eq_w == 42 and len(saja) == 42, f"sajb = runtime {eq_b}, blobs+28 = weights-only {eq_w}, of {len(saja)}")
d = [int(r["saja_bytes"]) - int(r["weights_only_model"]) for r in saja]
in_doc("W7", f"{min(d):,} to {max(d):,} B")
in_doc("W7", "**0 of 42**")

# W8 seed 0 clean for the 512
check("W8", k6["0"]["kd_windows_hitting_eval"] == 0 and k6["0"]["eval_windows"] == [], "seed 0 has no window hitting the 512")
check("W8", all(r["seed"] == "0" for r in a6), "A6 rows are seed 0 only")

print(f"checks passed: {len(done)}")
for f in fails:
    print("FAIL", f)
print("AUDIT", "OK" if not fails else f"FAILED ({len(fails)})")
sys.exit(1 if fails else 0)
