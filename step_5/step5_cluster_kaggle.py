"""Step 5 clustering validation - Kaggle part (run by step5cluster.ipynb; STEP5_CLUSTER_PLAN.md section 3).

For every artifact of P1 / P2 (3 models x F15 / F12 x off / on) and P3 (8M ESP32-S3 off / on):
  * export the .sajb with step5_cluster_export.build (HK3 asserts inside: weights == Evaluator, bytes == Step 2 model)
  * the reference of the Step 2 simulation on Step 1's 512 held-out windows: PPL and per-window mean NLL from
    Evaluator.ppl (the published code path), greedy token of every position from the same weights
    P1: sim-fp32 (published arithmetic). P2: sim-fp16 (quantize patched to quantize16) = the device reference, and
    sim-fp32 again (open issue 3: what fp16 rounding of the scales costs). P3: no reference here (memory files).
  * K0: the sim-fp32 PPL must reproduce the run JSON's val_ppl (same code, same weights).
Outputs (STEP5_CLUSTER_OUT): <model>/<artifact>.{sajb,plan.json,ref.json,argmax.u16}, eval_x.i32 / eval_y.i32 (to check
on the Pi that the device scores the same windows), summary.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

import step2_allocate as A
import step5_cluster_export as CX

OUT = Path(os.environ.get("STEP5_CLUSTER_OUT", "/kaggle/working/step5cluster"))
INPUTS = Path(os.environ["STEP5_CLUSTER_INPUTS"])        # the step-5-code dataset (flat: ci__<run>__<model>__<b>.json)
MODELS = [m for m in os.environ.get("STEP5_CLUSTER_MODELS", "tinystories-1m,tinystories-3m,tinystories-8m").split(",") if m]
PAIRS = {"P1": dict(off=("R0", "ilp_refined"), on=("R1_both", "ilp_refined_both"), fp16=False),
         "P2": dict(off=("R2off", "ilp_refined"), on=("R2on_both", "ilp_refined_both"), fp16=True)}
BUDGETS = ("F15", "F12")
P3 = {"off": "kv_for_step4_esp32s3.json", "on": "kv_for_step4_esp32s3_cluster_on.json"}   # 8M only (V4)
QUANT32 = A.quantize


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def set_scales(E, fp16):
    A.quantize = CX.quantize16 if fp16 else QUANT32
    E.current = {}                                        # weights must be re-applied with the new quantizer


def greedy(E):
    tf = E.tf
    out = [tf.argmax(E.model(x), -1, output_type=tf.int32).numpy().astype("<u2") for x, _, _ in E.data["eval"]]
    return np.concatenate(out)


def reference(E, opts, fp16):
    set_scales(E, fp16)
    t0 = time.time()
    ppl = E.ppl(opts, "eval")
    win = np.asarray(E.last_win, np.float64)
    am = greedy(E)
    return dict(ppl=ppl, ppl_from_windows=math.exp(float(win.mean())), per_window_nll=[float(v) for v in win],
                windows=int(win.size), tokens=int(E.tokens["eval"]), seconds=time.time() - t0,
                sim="sim-fp16" if fp16 else "sim-fp32"), am


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for name in MODELS:
        S, order = A.load_scores(name)
        E = A.Evaluator(name, order)
        d = OUT / name
        d.mkdir(exist_ok=True)
        if name == MODELS[0]:                            # the 512 windows the device must score (checked on the Pi)
            xs = np.concatenate([x.numpy() for x, _, _ in E.data["eval"]]).astype("<i4")
            ys = np.concatenate([y.numpy() for _, y, _ in E.data["eval"]]).astype("<i4")
            xs.tofile(OUT / "eval_x.i32")
            ys.tofile(OUT / "eval_y.i32")
            log(f"eval windows {xs.shape}, {E.eval_info}")
        for pair, P in PAIRS.items():
            for b in BUDGETS:
                layers = {}
                for side in ("off", "on"):
                    run, method = P[side]
                    src = INPUTS / f"ci__{run}__{name}__{b}.json"
                    rec = json.loads(src.read_text())
                    assert rec["run"]["scale_bytes"] == (2 if P["fp16"] else 4), (src, rec["run"])
                    m = rec["methods"][method]
                    layers[side] = [a["name"] for a in m["layers"]]
                    art = f"{pair}_{b}_{side}"
                    t0 = time.time()
                    set_scales(E, P["fp16"])
                    plan = CX.build(E, rec, method, d / f"{art}.sajb", fp16_scales=P["fp16"], plan_json=d / f"{art}.plan.json")
                    t_exp = time.time() - t0
                    opts = CX.opts_from_layers(m["layers"], E.cfg, E.order)
                    ref, am = reference(E, opts, P["fp16"])
                    am.tofile(d / f"{art}.argmax.u16")
                    row = dict(model=name, pair=pair, budget=b, side=side, run=run, method=method, source=src.name,
                               scale_bytes=plan["scale_bytes"], file_bytes=plan["file_bytes"], payload_bytes=plan["payload_bytes"],
                               step2_storage_bytes=plan["step2_storage_bytes"], metadata_bytes=plan["metadata_bytes"],
                               arena_bytes=plan["arena_bytes"], kv_bytes=plan["kv_bytes"], version=plan["version"],
                               clustered_units=plan["clustered_units"], hk3=plan["hk3"], json_val_ppl=m["val_ppl"],
                               ref_ppl=ref["ppl"], ref_sim=ref["sim"], export_seconds=t_exp)
                    if P["fp16"]:                         # open issue 3: the same allocation with fp32 scale arithmetic
                        r32, _ = reference(E, opts, False)
                        ref["sim_fp32"] = dict(ppl=r32["ppl"], per_window_nll=r32["per_window_nll"])
                        row["sim_fp32_ppl"] = r32["ppl"]
                        row["k0_sim_fp32_minus_json"] = r32["ppl"] - m["val_ppl"]
                    else:
                        row["k0_sim_fp32_minus_json"] = ref["ppl"] - m["val_ppl"]
                    ref.update(json_val_ppl=m["val_ppl"], k0=row["k0_sim_fp32_minus_json"])
                    (d / f"{art}.ref.json").write_text(json.dumps(ref))
                    summary.append(row)
                    log(f"{name} {art}: {plan['file_bytes']:,} B (payload {plan['payload_bytes']:,} + meta "
                        f"{plan['metadata_bytes']:,}), arena {plan['arena_bytes']:,}, units {plan['clustered_units']}, "
                        f"HK3 max|d| {plan['hk3']['max_abs_diff']}, {ref['sim']} PPL {ref['ppl']:.5f} "
                        f"(JSON {m['val_ppl']:.5f}, K0 {row['k0_sim_fp32_minus_json']:+.2e})")
                for r in summary[-2:]:
                    r["same_allocation"] = layers["off"] == layers["on"]
        if name == "tinystories-8m":                     # P3: deployment KV (Step 3 schemes), memory files
            for side, f in P3.items():
                j = json.loads((INPUTS / f"ci__p3__{f}").read_text())
                rec = {"methods": {"step3": {"layers": j["allocation"], "storage_bytes": j["storage_bytes"]}}}
                set_scales(E, False)
                art = f"P3_esp32s3_{side}"
                plan = CX.build(E, rec, "step3", d / f"{art}.sajb", kv={"scheme": j["scheme"], "k_scales": j["k_scales"]},
                                plan_json=d / f"{art}.plan.json")
                summary.append(dict(model=name, pair="P3", budget="esp32s3", side=side, source=f"ci__p3__{f}", scheme=j["scheme"]["name"],
                                    scale_bytes=4, file_bytes=plan["file_bytes"], payload_bytes=plan["payload_bytes"],
                                    step2_storage_bytes=plan["step2_storage_bytes"], metadata_bytes=plan["metadata_bytes"],
                                    arena_bytes=plan["arena_bytes"], kv_bytes=plan["kv_bytes"], version=plan["version"],
                                    clustered_units=plan["clustered_units"], hk3=plan["hk3"], json_val_ppl=j["val_ppl"],
                                    step3_ram_bytes=j["ram_bytes"]))
                log(f"{name} {art}: {plan['file_bytes']:,} B, arena {plan['arena_bytes']:,}, units {plan['clustered_units']}")
        set_scales(E, False)
        del E
        E = None
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    log(f"done: {len(summary)} artifacts")


if __name__ == "__main__":
    sys.exit(main())
