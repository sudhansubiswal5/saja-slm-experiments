"""Independent audit of step_2/results/clustering (pure Python, no NumPy)."""
import array, ast, csv, json, math, random, zipfile
from pathlib import Path

R = Path(r"C:\Users\sudha\Desktop\Llm_evaluation\step_2\results\clustering")
MODELS = ["tinystories-1m", "tinystories-3m", "tinystories-8m"]
RUNS = ["R0", "R1", "R2off", "R2on", "R3off", "R3on", "R4off", "R4on"]


def load_npz(p):
    z, out = zipfile.ZipFile(p), {}
    for n in z.namelist():
        b = z.read(n)
        hl = int.from_bytes(b[8:10], "little")
        assert ast.literal_eval(b[10:10 + hl].decode())["descr"] == "<f8"
        a = array.array("d")
        a.frombytes(b[10 + hl:])
        out[n[:-4]] = list(a)
    return out


ppl = lambda v: math.exp(sum(v) / len(v))  # noqa: E731
problems = []

# ---- 1. PPL from per-window NLL = JSON val_ppl; independent paired bootstrap vs comparisons.csv
W = {(r, m): load_npz(R / r / m / "window_nll.npz") for r in RUNS for m in MODELS}
n_ppl = 0
for r in RUNS:
    for m in MODELS:
        for p in (R / r / m).glob("*.json"):
            if p.stem in ("summary", "uniform_formats"):
                continue
            rec = json.loads(p.read_text())
            for meth, v in rec["methods"].items():
                if not v:
                    continue
                w = W[r, m][f"{p.stem}/{meth}"]
                if abs(ppl(w) - v["val_ppl"]) > 1e-6 * v["val_ppl"]:
                    problems.append(f"PPL mismatch {r} {m} {p.stem} {meth}: {ppl(w)} vs {v['val_ppl']}")
                n_ppl += 1
print(f"[1] held-out PPL recomputed from window NLL for {n_ppl} records")

rng = random.Random(1)
B, n_ci, worst = 1000, 0, 0.0
cmp_rows = list(csv.DictReader(open(R / "comparisons.csv")))
for row in cmp_rows:
    if row["method"] != "ilp_refined" or abs(float(row["diff"])) < 1e-3:
        continue
    a, b = row["comparison"].split(" - ")
    wa, wb = W[a, row["model"]][f"{row['scenario']}/ilp_refined"], W[b, row["model"]][f"{row['scenario']}/ilp_refined"]
    n = len(wa)
    ds = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        ds.append(math.exp(sum(wa[i] for i in idx) / n) - math.exp(sum(wb[i] for i in idx) / n))
    ds.sort()
    lo, hi = ds[int(0.025 * B)], ds[int(0.975 * B) - 1]
    d = ppl(wa) - ppl(wb)
    if abs(d - float(row["diff"])) > 1e-6:
        problems.append(f"diff mismatch {row}")
    # independent resamples: bounds should agree to within the bootstrap noise; the sign verdict must agree
    width = float(row["ci_hi"]) - float(row["ci_lo"])
    worst = max(worst, abs(lo - float(row["ci_lo"])) / width, abs(hi - float(row["ci_hi"])) / width)
    if (hi < 0) != (float(row["ci_hi"]) < 0) or (lo > 0) != (float(row["ci_lo"]) > 0):
        problems.append(f"CI sign verdict differs {row['comparison']} {row['model']} {row['scenario']}: "
                        f"[{lo:+.4f}, {hi:+.4f}] vs [{row['ci_lo']}, {row['ci_hi']}]")
    n_ci += 1
print(f"[1] independent bootstrap on {n_ci} non-zero comparisons; max bound shift {worst:.2f} x CI width")

# ---- 2. budgets: re-add per-layer storage / latency / KV from the layer rows
n_b = 0
for r in RUNS:
    for m in MODELS:
        for p in (R / r / m).glob("*.json"):
            if p.stem in ("summary", "uniform_formats"):
                continue
            rec = json.loads(p.read_text())
            for meth, v in rec["methods"].items():
                if not v:
                    continue
                L = v["layers"]
                st = 28 + sum(x["storage_bytes"] for x in L)
                ram = rec["act_bytes"] + sum(x["kv_bytes"] for x in L) + (st if rec["weights_in_ram"] else 0)
                lat = sum(x["latency_ms"] for x in L)
                S = sum(x["S"] for x in L)
                ok = st == v["storage_bytes"] and abs(ram - v["ram_bytes"]) < 1e-6 and abs(lat - v["latency_ms"]) < 1e-9 \
                    and abs(S - v["S_pred"]) < 1e-12
                fits = st <= rec["F"] + 1e-6 and ram <= rec["ram"] + 1e-6 and lat <= rec["T"] + 1e-9
                if not ok:
                    problems.append(f"totals mismatch {r} {m} {p.stem} {meth}")
                if not fits:
                    problems.append(f"over budget {r} {m} {p.stem} {meth}: {st} {ram} {lat}")
                # run settings respected
                cl = any(x.get("attn_k") or x.get("mlp_k") or x.get("head_k") for x in L)
                if cl and not rec["run"]["cluster"]:
                    problems.append(f"clustered option in a clustering-off run {r} {m} {p.stem} {meth}")
                if rec["lut_device"] != rec["run"]["lut_device"]:
                    problems.append(f"LUT {rec['lut_device']} != run {rec['run']['lut_device']} {r} {m} {p.stem}")
                n_b += 1
print(f"[2] totals and budgets re-added for {n_b} records")

# ---- 2b. per-layer latency of every chosen option = the LUT row of its run
lut = {}
for dev in ("kaggle_cpu", "kaggle_cpu_zig"):
    for row in csv.DictReader(open(R / "lut" / f"lut_{dev}_per_layer.csv")):
        lut[dev, row["model"], int(row["layer"]), row["component"], row["option"]] = float(row["latency_us"])
n_l = 0
for r in RUNS:
    for m in MODELS:
        for p in (R / r / m).glob("*.json"):
            if p.stem in ("summary", "uniform_formats"):
                continue
            rec = json.loads(p.read_text())
            dev, kvb = rec["lut_device"], {"kv8": 8, "kv4": 4, "kv32": 32}[rec["kv"]]
            v = rec["methods"].get("ilp_refined")
            if not v:
                continue
            for x in v["layers"]:
                if x["layer"] == -1:
                    key = f"wk{x['head_k']}" if x.get("head_k") else f"w{x['head_bits']}"
                    want = lut[dev, m, -1, "head", key]
                elif x["drop"]:
                    want = 0.0
                else:
                    a = f"wk{x['attn_k']}" if x.get("attn_k") else f"w{x['attn_bits']}"
                    mm = f"wk{x['mlp_k']}_full" if x.get("mlp_k") else (f"w{x['mlp_bits']}_svd{x['svd']}" if x["svd"] else f"w{x['mlp_bits']}_full")
                    want = lut[dev, m, x["layer"], "attn", f"{a}_kv{kvb}_heads{x['heads']}"] + lut[dev, m, x["layer"], "mlp", mm]
                if abs(want / 1000 - x["latency_ms"]) > 1e-9:
                    problems.append(f"layer latency {r} {m} {p.stem} L{x['layer']} {x['name']}: {x['latency_ms']} vs {want / 1000}")
                n_l += 1
print(f"[2b] per-layer LUT latency checked for {n_l} chosen layers")

# ---- 2c. clustered storage per option from first principles (n*log2(k)/8 + 4k, fp32 MLP/attn sizes)
from collections import namedtuple  # noqa: E402
cfgs = {"tinystories-1m": (128, 4, 352, 2048), "tinystories-3m": (192, 6, 512, 2048), "tinystories-8m": (256, 8, 704, 2048)}
n_s = 0
for m, (d, H, hid, V) in cfgs.items():
    s1 = json.loads((R / "R0" / m / "summary.json").read_text())["config"]
    assert (s1["dim"], s1["n_heads"], s1["hidden_dim"], s1["vocab_size"]) == (d, H, hid, V), (m, s1)
    bits = {16: 4, 8: 3}
    for r in ("R1", "R2on", "R4on"):
        for p in (R / r / m).glob("*.json"):
            if p.stem in ("summary", "uniform_formats"):
                continue
            v = json.loads(p.read_text())["methods"].get("ilp_refined")
            for x in (v or {}).get("layers", []):
                if x.get("attn_k") and x.get("mlp_k"):
                    k1, k2 = x["attn_k"], x["mlp_k"]
                    want = 4 * (d * d * bits[k1] // 8 + 4 * k1) + 3 * (d * hid * bits[k2] // 8 + 4 * k2) + 2 * d * 4
                    if want != x["storage_bytes"]:
                        problems.append(f"clustered storage {r} {m} {x['name']}: {x['storage_bytes']} vs {want}")
                    n_s += 1
                if x["layer"] == -1 and x.get("head_k"):
                    k = x["head_k"]
                    if V * d * bits[k] // 8 + 4 * k + 4 * d != x["storage_bytes"]:
                        problems.append(f"head storage {r} {m}")
                    n_s += 1
print(f"[2c] clustered storage recomputed from first principles for {n_s} options")

print("\nPROBLEMS:" if problems else "\nno problems found", *problems[:40], sep="\n")
