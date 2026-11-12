"""V-K5: independent audit of the clustering validation outputs (pure Python, no NumPy).

Checks:
  1. every held-out PPL (512 windows and step0_rest) recomputes from its per-window NLL file
  2. an independent paired bootstrap (different random draws) gives the same CI-sign verdicts as the reports
  3. storage / RAM / latency / sum S re-add from the per-layer rows and fit F, S, T (Step 2 runs and Step 3 off / on)
  4. clustered storage per option from first principles (n * log2(k) / 8 + 4k)
  5. every number quoted in the hand-written results files is found in a results file (see audit_quotes_validation.py)
Usage:  python audit_validation.py
"""
import array, ast, csv, json, math, random, zipfile
from pathlib import Path

ROOT = Path(r"C:\Users\sudha\Desktop\Llm_evaluation")
VAL = ROOT / "step_2" / "results" / "clustering_validation"
CL3 = ROOT / "step_3" / "results" / "clustering"
MODELS = ["tinystories-1m", "tinystories-3m", "tinystories-8m"]
problems = []


def load_npz(p):
    z, out = zipfile.ZipFile(p), {}
    for n in z.namelist():
        b = z.read(n)
        hl = int.from_bytes(b[8:10], "little")
        assert ast.literal_eval(b[10:10 + hl].decode())["descr"] == "<f8", (p, n)
        a = array.array("d")
        a.frombytes(b[10 + hl:])
        out[n[:-4]] = list(a)
    return out


ppl = lambda v: math.exp(sum(v) / len(v))  # noqa: E731
close = lambda a, b: abs(a - b) <= 1e-6 * max(abs(b), 1.0)  # noqa: E731

# ---- 1. PPL from window NLL
n1 = 0
for run in ("R0", "R1_both", "R2on_both"):
    for m in MODELS:
        d = VAL / run / m
        W = load_npz(d / "window_nll.npz")
        for p in d.glob("*.json"):
            if p.stem in ("summary", "uniform_formats"):
                continue
            for meth, v in json.loads(p.read_text())["methods"].items():
                if v:
                    if not close(ppl(W[f"{p.stem}/{meth}"]), v["val_ppl"]):
                        problems.append(f"PPL {run} {m} {p.stem} {meth}")
                    n1 += 1
for d in sorted((VAL / "reeval_step0_rest").glob("*/*")):
    rec, W = json.loads((d / "reeval.json").read_text()), load_npz(d / "window_nll.npz")
    if len(W["base"]) != rec["eval_set"]["windows"] or rec["eval_set"]["windows"] != 5888:
        problems.append(f"reeval window count {d}")
    if not close(ppl(W["base"]), rec["base_val_ppl"]):
        problems.append(f"reeval base {d}")
    for k, v in rec["records"].items():
        if not close(ppl(W[k]), v["val_ppl"]):
            problems.append(f"reeval PPL {d} {k}")
        n1 += 1
for cfg in ("off", "on"):
    for m in MODELS:
        R = json.loads((CL3 / cfg / m / "step2_rerun.json").read_text())
        W = load_npz(CL3 / cfg / m / "window_nll.npz")
        if not close(ppl(W["base"]), R["base"]["eval"]):
            problems.append(f"step3 base {cfg} {m}")
        for r in R["records"]:
            for tag in ("ilp", "ilp_refined") if r["source"] == "step3" else (None,):
                v = r.get(tag) if tag else r
                if not v:
                    continue
                for kind in ("weights_only", "with_kv"):
                    key = f"{r['scheme']}/{tag}/{kind}" if tag else f"step2_{r['scheme']}/{kind}"
                    if not close(ppl(W[key]), v[kind]["eval"]):
                        problems.append(f"step3 PPL {cfg} {m} {key}")
                    n1 += 1
print(f"[1] {n1} held-out PPLs recomputed from per-window NLL")

# ---- 2. independent bootstrap: CI-sign verdicts
rng = random.Random(1)


def boot_ci(wa, wb, B):
    n, ds = len(wa), []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        ds.append(math.exp(sum(wa[i] for i in idx) / n) - math.exp(sum(wb[i] for i in idx) / n))
    ds.sort()
    return ds[int(0.025 * B)], ds[int(0.975 * B) - 1]


def windows_for(row):
    """Per-window NLL of both sides of a comparisons_validation.csv row."""
    lab, sset, m, sc = row["comparison"], row["eval_set"], row["model"], row["scenario"]
    spec = {"V1 fp32: R1_both - R0": (("val", "R1_both", "ilp_refined_both"), ("v1", "R0", "ilp_refined")),
            "V1 fp16: R2on_both - R2off": (("val", "R2on_both", "ilp_refined_both"), ("v1", "R2off", "ilp_refined")),
            "published fp32: R1 - R0": (("v1", "R1", "ilp_refined"), ("v1", "R0", "ilp_refined")),
            "published fp16: R2on - R2off": (("v1", "R2on", "ilp_refined"), ("v1", "R2off", "ilp_refined")),
            "V5: R1_both both - path A": (("val", "R1_both", "ilp_refined_both"), ("val", "R1_both", "ilp_refined")),
            "V5 fp16: R2on_both both - path A": (("val", "R2on_both", "ilp_refined_both"), ("val", "R2on_both", "ilp_refined"))}[lab]
    out = []
    for src, run, meth in spec:
        if sset == "step1_512":
            base = (VAL if src == "val" else ROOT / "step_2" / "results" / "clustering") / run / m
            out.append(load_npz(base / "window_nll.npz")[f"{sc}/{meth}"])
        else:
            out.append(load_npz(VAL / "reeval_step0_rest" / run / m / "window_nll.npz")[f"{sc}/{meth}"])
    return out


n2, borderline = 0, []
for row in csv.DictReader(open(VAL / "comparisons_validation.csv")):
    d, lo0, hi0 = float(row["diff"]), float(row["ci_lo"]), float(row["ci_hi"])
    if abs(d) < 1e-3 and row["same_allocation"] == "True":
        continue
    wa, wb = windows_for(row)
    if not close(ppl(wa) - ppl(wb) + 10, d + 10):
        problems.append(f"diff {row['comparison']} {row['model']} {row['scenario']} {row['eval_set']}")
    lo, hi = boot_ci(wa, wb, 1000 if row["eval_set"] == "step1_512" else 200)
    v_new = "below" if hi < 0 else "above" if lo > 0 else "includes"
    v_old = "below" if hi0 < 0 else "above" if lo0 > 0 else "includes"
    if v_new != v_old:
        width = hi0 - lo0
        near = min(abs(lo0), abs(hi0)) <= 0.1 * width
        (borderline if near else problems).append(
            f"CI verdict {row['comparison']} {row['model']} {row['scenario']} {row['eval_set']}: "
            f"[{lo:+.4f}, {hi:+.4f}] vs [{lo0:+.4f}, {hi0:+.4f}]")
    n2 += 1
p3 = CL3 / "step3_cluster_per_scheme.csv"
for row in csv.DictReader(open(p3)) if p3.exists() else []:
    k = f"{row['scheme']}/ilp_refined/with_kv"
    wa, wb = load_npz(CL3 / "on" / row["model"] / "window_nll.npz")[k], load_npz(CL3 / "off" / row["model"] / "window_nll.npz")[k]
    lo, hi = boot_ci(wa, wb, 1000)
    lo0, hi0 = float(row["ci_lo"]), float(row["ci_hi"])
    if ((hi < 0) != (hi0 < 0) or (lo > 0) != (lo0 > 0)) and float(row["diff"]) != 0:
        (borderline if min(abs(lo0), abs(hi0)) <= 0.1 * (hi0 - lo0) else problems).append(
            f"step3 CI verdict {row['model']} {row['scheme']}: [{lo:+.4f}, {hi:+.4f}] vs [{lo0:+.4f}, {hi0:+.4f}]")
    n2 += 1
print(f"[2] independent bootstrap on {n2} comparisons (B=1000 on 512 windows, 200 on step0_rest); "
      f"borderline (bound within 10 % of CI width of 0): {len(borderline)}")
for b in borderline:
    print("    borderline:", b)

# ---- 3 + 4. budgets re-added; clustered storage from first principles
cfgs = {"tinystories-1m": (128, 4, 352, 2048), "tinystories-3m": (192, 6, 512, 2048), "tinystories-8m": (256, 8, 704, 2048)}
bits = {16: 4, 8: 3}


def storage_check(m, x, tag):
    d, H, hid, V = cfgs[m]
    if x.get("attn_k") and x.get("mlp_k"):
        k1, k2 = x["attn_k"], x["mlp_k"]
        want = 4 * (d * d * bits[k1] // 8 + 4 * k1) + 3 * (d * hid * bits[k2] // 8 + 4 * k2) + 2 * d * 4
        if want != x["storage_bytes"]:
            problems.append(f"clustered storage {tag} {x['name']}: {x['storage_bytes']} vs {want}")
        return 1
    if x["layer"] == -1 and x.get("head_k"):
        if V * d * bits[x["head_k"]] // 8 + 4 * x["head_k"] + 4 * d != x["storage_bytes"]:
            problems.append(f"head storage {tag}")
        return 1
    return 0


n3 = n4 = 0
for run in ("R0", "R1_both", "R2on_both"):
    for m in MODELS:
        for p in (VAL / run / m).glob("*.json"):
            if p.stem in ("summary", "uniform_formats"):
                continue
            rec = json.loads(p.read_text())
            for meth, v in rec["methods"].items():
                if not v:
                    continue
                L = v["layers"]
                st = 28 + sum(x["storage_bytes"] for x in L)
                ram = rec["act_bytes"] + sum(x["kv_bytes"] for x in L) + (st if rec["weights_in_ram"] else 0)
                lat, S = sum(x["latency_ms"] for x in L), sum(x["S"] for x in L)
                if not (st == v["storage_bytes"] and abs(ram - v["ram_bytes"]) < 1e-6 and abs(lat - v["latency_ms"]) < 1e-9
                        and abs(S - v["S_pred"]) < 1e-12):
                    problems.append(f"totals {run} {m} {p.stem} {meth}")
                if not (st <= rec["F"] + 1e-6 and ram <= rec["ram"] + 1e-6 and lat <= rec["T"] + 1e-9):
                    problems.append(f"over budget {run} {m} {p.stem} {meth}")
                cl = any(x.get("attn_k") or x.get("mlp_k") or x.get("head_k") for x in L)
                if cl and not rec["run"]["cluster"]:
                    problems.append(f"clustered option in an off run {run} {m} {p.stem} {meth}")
                if meth == "refine_off_space" and cl:
                    problems.append(f"refine_off_space has a clustered option {run} {m} {p.stem}")
                n4 += sum(storage_check(m, x, f"{run} {m} {p.stem}") for x in L)
                n3 += 1
budget = json.loads((ROOT / "step_0" / "device_budgets.json").read_text())["devices"]["esp32s3"]
for cfg in ("pub", "off", "on"):
    for m in MODELS:
        R = json.loads((CL3 / cfg / m / "step2_rerun.json").read_text())
        for r in R["records"]:
            if r["source"] != "step3":
                continue
            for tag in ("ilp", "ilp_refined"):
                v = r.get(tag)
                if not v:
                    continue
                L = v["layers"]
                st = 28 + sum(x["storage_bytes"] for x in L)
                ram = r["act_bytes"] + sum(x["kv_bytes"] for x in L)
                lat = sum(x["latency_ms"] for x in L)
                if st != v["storage_bytes"] or abs(ram - v["ram_bytes"]) > 1e-6 or abs(lat - v["latency_ms"]) > 1e-9:
                    problems.append(f"step3 totals {cfg} {m} {r['scheme']} {tag}")
                if not (st <= budget["storage_F_bytes"] and ram <= budget["ram_S_bytes"] and lat <= budget["latency_T_ms_per_token"]):
                    problems.append(f"step3 over budget {cfg} {m} {r['scheme']} {tag}")
                if cfg != "on" and any(x.get("attn_k") or x.get("mlp_k") or x.get("head_k") for x in L):
                    problems.append(f"step3 clustered option with clustering off {cfg} {m} {r['scheme']}")
                n4 += sum(storage_check(m, x, f"step3 {cfg} {m} {r['scheme']}") for x in L)
                n3 += 1
print(f"[3] totals and budgets re-added for {n3} allocations (Step 2 runs + Step 3 pub / off / on)")
print(f"[4] clustered storage recomputed from first principles for {n4} options")
print("\nPROBLEMS:" if problems else "\nno problems found", *problems[:60], sep="\n")
