# Step 2 - Budget-driven joint allocation (N2): results

Kaggle notebook **"step2"** (sudhansubiswal5/step2, version 2), run interactively on GPU T4 x2 on 2026-11-10 in about
8 minutes, with one process per GPU. Inputs were the "step 0" output (models, calibration set, latency LUT,
`device_budgets.json`), the "step1" output (S(l, o) tables, head order, held-out windows) and the dataset `step-2-code`.
The code is `step_2/step2_allocate.py` and `step2_config.py`. Full tables are in `STEP2_REPORT.md` and `summary.csv`,
and every scenario has its own JSON file (`<model>/<scenario>.json`: per-layer choices, budgets, refinement log).

## Method

- **One option per layer:** (attention INT32/8/4/3 x heads kept 1..H) x (MLP INT32/8/4/3 x full or SVD rank r), or
  block drop. The tied embedding / classifier picks from w32/8/4/3. That gives 193 / 385 / 513 options per layer for
  1M / 3M / 8M. Dominated options (no better on S, storage, latency and KV at once) are removed before solving, which
  is exact.
- **Exact ILP (OR-Tools + SCIP 10):** minimise sum S(l, o_l). Constraints: storage <= F, activations + KV (+ weights
  when they live in RAM) <= S, sum of LUT latencies <= T, and exactly one option per layer. Every solve was proven
  optimal in 0.01-4.7 s.
- **Cost of a combined option:** the sum of its Step 1 single-option scores. For example,
  S(a4h6_m4r96) = S(attn w4) + S(heads 6) + S(mlp w4) + S(svd 96).
- **Greedy refinement on end-to-end PPL** (calibration stories only). Each round:
  1. measure each layer's in-context damage by restoring it to FP32 with everything else unchanged;
  2. rescale that layer's costs by measured / predicted damage;
  3. propose candidates: the 4 best untried ILP solutions under the corrected costs, plus the best feasible
     single-layer swap per layer;
  4. move to the best candidate if it lowers the calibration PPL; otherwise stop.
- **Reported PPL** uses the 512 held-out windows from Step 1 (131k tokens). No selection step ever sees them.
- **KV cache:** fixed per scenario for now (INT8 or INT4, full 256-token context). It enters only the RAM constraint
  and the attention LUT row. Its quality cost is not simulated yet; that is Step 3.

## Results (held-out PPL; FP32 = 5.575 / 4.197 / 3.564)

Same budget, three methods: best uniform setting that fits, exact ILP, and ILP + refinement.

| model | budget | uniform | ILP | ILP + refine |
|---|---|---|---|---|
| 1M | F = 20 % of FP32 | 6.299 (INT4) | 5.998 | **5.990** |
| 1M | F = 15 % | 12.885 (INT3) | 7.693 | **7.332** |
| 1M | F = 12 % | none fits | 16.619 | **16.242** |
| 3M | F = 20 % | 4.512 (INT4) | **4.359** | 4.359 |
| 3M | F = 15 % | 7.078 (INT3) | **4.773** | 4.773 |
| 3M | F = 12 % | none fits | 8.048 | **8.019** |
| 3M | F = 20 %, T = 25 % | none fits | 19.855 | **18.713** |
| 8M | F = 20 % | 3.724 (INT4) | **3.639** | 3.639 |
| 8M | F = 15 % | 4.837 (INT3) | **3.801** | 3.801 |
| 8M | F = 12 % | none fits | 5.507 | **5.185** |
| 8M | F = 20 %, T = 25 % | none fits | 8.572 | **7.748** |
| 8M | ESP32-S3, KV INT8 | none fits | 14.338 | **13.774** |
| 8M | ESP32-S3, KV INT4 | none fits | 6.679 | **6.207** |
| 3M | ESP32-S3, KV INT8 | none fits | 9.617 | **9.352** |

- **The joint ILP beats uniform quantization at every budget.** At 15 % storage, the 8M model goes from
  dPPL +1.27 (uniform INT3) to +0.24, and the 3M model from +2.88 to +0.58. The ILP spends bits where S says they
  matter. For the 8M model at 15 %: the tied head and layers 2-8 get INT4, while layers 0-1 stay at INT3 and layer 0
  loses one head.
- **Refinement never made held-out PPL worse, and it helped in 11 of 24 scenarios,** most when the budget is tight:
  8M F12 5.51 -> 5.19, 8M F20_T25 8.57 -> 7.75, 1M F15 7.69 -> 7.33. Under light budgets it finds nothing better and
  stops after one round.
- **Why refinement is needed:** across the allocations it evaluated, the Spearman correlation between summed S and the
  true calibration PPL falls to between -0.85 and 0.41 in the tight scenarios. Single-layer scores rank options well
  (Step 1: rho 0.98), but they don't add up linearly once many layers are compressed together.
- **Device budgets:**
  - **Raspberry Pi 3 B+:** every model fits in FP32, so the ILP returns the uncompressed model.
  - **ESP32-S3:** the 320 KB RAM limit binds, through the KV cache, for 3M and 8M. With INT8 KV over the full context,
    the 8M model needs heavy head pruning (dPPL +10.2). INT4 KV brings that down to +2.6. That is the gap Step 3's
    KV scheme (sinks + sliding window) has to close. The 1M model fits in FP32 even there.
- **Latency proxy:** no Pi or ESP32 LUT has been measured yet, so latency comes from the Kaggle CPU LUT. On that LUT,
  INT4/INT3 kernels are slower than INT8 (unpacking cost). The T-constrained scenarios therefore prefer INT8, head
  pruning and block drop over 4-bit weights. Rerun with the device LUT once `step0_build_lut.py` has been run on the Pi.

## Output for Step 4 (assembly)

`<model>/<scenario>.json -> methods.ilp_refined.layers` lists, for every layer:
- attention bits, heads kept and which heads were removed (the Step 1 order);
- MLP bits and SVD rank, or drop;
- storage, latency and KV bytes.
