# Step 2 + clustering, validation: results

**Run:** Kaggle notebook **step2clusterval** (version 1, T4 ×2), 2026-11-12, 20:46–21:47 IST (about 60 min). All 13
tasks exited 0.
- **Spec:** `../../../clusturing_changes_prompt_3.md`.
- **Plan and pass rules:** `../../STEP2_CLUSTER_VALIDATION_PLAN.md`.
- **Log:** `../../STEP2_LOG.md`.
- **Step 3 part:** `../../../step_3/results/clustering/STEP3_CLUSTER_RESULTS.md`.

**Sources** (every number below comes from a file in this folder):
- `STEP2_CLUSTER_VALIDATION_REPORT.md` (generated), `comparisons_validation.csv`, `refine_paths.csv`,
  `checks_validation.json`, `verdicts_validation.json`;
- `<run>/<model>/<scenario>.json`, `reeval_step0_rest/<run>/<model>/reeval.json`, `audit/audit_output.txt`.

**Not touched:** the published Step 2 (`../`), step2cluster v1 (`../clustering/`) and the published Step 3. `git
status` shows no change to any tracked result file.

## Setup

- **Runs (gcc LUT `kaggle_cpu`, score S, the published scenarios and data):**
  - `R0`: default settings, used for V-K1.
  - `R1_both`: R1 with `--refine-both`.
  - `R2on_both`: R2on (fp16 scales) with `--refine-both`.
- **`--refine-both`:**
  - Path A is the published refinement from the clustering-on ILP solution.
  - Path B starts from the clustering-off ILP solution. It is first refined in the clustering-off space (the exact
    R0 / R2off path), then refined further in the clustering-on space.
  - The path with the lower **calibration** PPL is kept (`ilp_refined_both`).
- **Second held-out set `step0_rest`:** Step 0 validation windows 512–6,399 of `val.bin`, never used for any
  selection. All stored allocations of step2cluster R0 / R1 / R2off / R2on and of R1_both / R2on_both were
  re-evaluated on it without re-solving.
- **Statistics:**
  - Paired bootstrap, 1,000 resamples over windows, seed 0, one index set per model and set.
  - Differences below 1e-4 PPL between **identical** allocations are GPU reduction noise and count as 0 (plan rule).
- **Baseline difficulty:** the second set is harder text. FP32 PPL is 6.417 / 4.868 / 4.161 on it vs 5.575 / 4.197
  / 3.564 on the 512 windows. So the absolute differences are not comparable between the two sets; signs and CIs
  are.

## Checks: all pass

| Check | Result |
|---|---|
| V-K1 reproduction | **Pass.** The default-settings R0 equals step2cluster R0 on all 8 scenarios (uniform, ILP, ILP + refine, 3 models), and the published Step 2 on all scenarios except F20_T25 (the LUT was re-timed, known from K1). Path A of R1_both / R2on_both equals step2cluster R1 / R2on (ILP and ILP + refine). Largest \|ΔPPL\|: 1.1e-6. Path B's off-space stage reproduced the step2cluster R0 / R2off refinement in 48 / 48 scenarios. |
| V-K2 second set | **Pass.** 5,888 windows, 1,507,328 predicted tokens (positions 131,073–1,638,400; the 512 windows predict 1–131,072). The 512 windows are exactly Step 0 windows 0–511. 0 windows repeat one of the 512. One boundary token (131,072) is context of window 512 and target of window 511. |
| V-K3 Step 3 reproduction | **Pass** (see the Step 3 file). |
| V-K4 budgets | **Pass.** 372 Step 2 records (all methods, both paths), none over F, S or T. |
| V-K5 audit | **Pass.** `audit/audit_validation.py`, pure Python, no problems: 708 held-out PPLs recomputed from the per-window NLL; 127 comparisons re-bootstrapped with different draws, none crossing 0 and none borderline; 462 allocations re-added (storage / RAM / latency / sum S) and within budget; 446 clustered options match `n·log2(k)/8 + 4k`. |

## Issue 1: the 8M `esp32s3_kv4` loss is gone

| 8M `esp32s3_kv4`, held-out PPL difference | 512 windows | step0_rest |
|---|---|---|
| published refinement: R1 − R0 | +0.472 [+0.406, +0.547] | +0.448 [+0.425, +0.470] |
| `--refine-both`: R1_both − R0 | 0 (same allocation) | 0 (same allocation) |

- **Path A** (published) again stopped at calibration PPL 6.4732.
- **Path B** reached R0's refined allocation (6.0035) and found nothing better in the clustering-on space. Calibration
  PPL picked path B.
- **Cause confirmed:** the loss was a refinement search failure. It is reproducible on unseen data (+0.448 on
  step0_rest), and refining from both starts removes it.

## V1: with `--refine-both`, clustering is never worse

Clustering on − off, `ilp_refined_both` vs `ilp_refined`:

| Model | Scenario | fp32 scales, 512 | fp32, step0_rest | fp16 scales, 512 | fp16, step0_rest |
|---|---|---|---|---|---|
| 1M | F20 | -0.073 [-0.089, -0.058] | -0.113 [-0.118, -0.107] | -0.045 [-0.061, -0.030] | -0.065 [-0.070, -0.060] |
| 1M | F15 | -1.087 [-1.128, -1.043] | -1.261 [-1.278, -1.246] | -0.044 [-0.062, -0.025] | -0.080 [-0.087, -0.074] |
| 1M | F12 | -9.293 [-9.580, -9.024] | -10.624 [-10.722, -10.530] | -2.841 [-2.935, -2.751] | -3.274 [-3.308, -3.238] |
| 1M | F20_T25 | -7.436 [-7.817, -7.093] | -8.303 [-8.416, -8.176] | 0 (same) | 0 (same) |
| 3M | F20 | -0.031 [-0.041, -0.021] | -0.037 [-0.040, -0.034] | -0.006 [-0.013, +0.002] | -0.011 [-0.014, -0.008] |
| 3M | F15 | -0.311 [-0.331, -0.293] | -0.355 [-0.361, -0.349] | -0.056 [-0.067, -0.046] | -0.076 [-0.080, -0.073] |
| 3M | F12 | -3.267 [-3.362, -3.177] | -3.769 [-3.805, -3.735] | -0.858 [-0.894, -0.824] | -1.002 [-1.015, -0.989] |
| 3M | F20_T25 | -3.155 [-3.271, -3.047] | -3.515 [-3.552, -3.480] | -2.315 [-2.520, -2.133] | -2.855 [-2.923, -2.794] |
| 8M | F20 | -0.010 [-0.015, -0.006] | -0.011 [-0.013, -0.010] | -0.005 [-0.008, -0.002] | -0.006 [-0.007, -0.005] |
| 8M | F15 | -0.106 [-0.116, -0.096] | -0.142 [-0.145, -0.138] | -0.004 [-0.011, +0.002] | -0.009 [-0.011, -0.007] |
| 8M | F12 | -1.291 [-1.333, -1.251] | -1.457 [-1.471, -1.442] | -0.322 [-0.339, -0.306] | -0.361 [-0.367, -0.355] |
| 8M | F20_T25 | -0.579 [-0.677, -0.483] | -0.879 [-0.917, -0.845] | -0.714 [-0.782, -0.660] | -0.805 [-0.823, -0.787] |

- **Identical allocations:** the device scenarios (Pi and ESP32-S3 kv8 / kv4) and F30 have the same allocation with
  and without clustering, in every model and both scale widths.
- **The one automatic "CI above 0":** 1M F30 fp16 is +3e-8 on identical allocations. That is GPU noise between two
  Kaggle sessions (0 exactly on step0_rest, where the same allocation is evaluated once), and it counts as 0 under
  the plan rule.
- **F20_T25:** this uses the gcc LUT, whose slow INT4 kernel creates this gain (step2cluster C5). It is not a
  latency result.

**Held-out PPL on the second set, without → with clustering:**

| Model | FP32 | F15, fp32 scales | F15, fp16 scales | F12, fp32 scales | F12, fp16 scales |
|---|---|---|---|---|---|
| 1M | 6.417 | 8.439 -> 7.177 | 7.204 -> 7.124 | 18.600 -> 7.977 | 11.223 -> 7.948 |
| 3M | 4.868 | 5.520 -> 5.164 | 5.209 -> 5.133 | 9.273 -> 5.504 | 6.506 -> 5.504 |
| 8M | 4.161 | 4.449 -> 4.307 | 4.301 -> 4.292 | 6.000 -> 4.544 | 4.890 -> 4.529 |

## V2: the gains replicate on unseen windows

- **F12 with fp16 scales on step0_rest** (the pass rule): -3.274 / -1.002 / -0.361, all with CI < 0.
- **Sign flips:** none of the 18 F20 / F15 / F12 cases (2 scale widths × 3 budgets × 3 models) changes sign between
  the two sets.
- **Lost significance:** none.
- **Gained significance:** two fp16 cases that were not significant on the 512 windows are significant on the larger
  set: 3M F20 (-0.011 [-0.014, -0.008]) and 8M F15 (-0.009 [-0.011, -0.007]). The 8M F15 fp16 gain that
  step2cluster called "lost" is real but small.

## V3: the gain is not only "fp32 scales are expensive"

Share of the fp32-scale gain left with fp16 scales at F12, (R2on_both − R2off) / (R1_both − R0), with a bootstrap
CI:

| Model | 512 windows | step0_rest |
|---|---|---|
| 1M | -2.841 / -9.293 = 30.6 % [29.8, 31.3] | -3.274 / -10.624 = 30.8 % [30.6, 31.1] |
| 3M | -0.858 / -3.267 = 26.3 % [25.6, 27.0] | -1.002 / -3.769 = 26.6 % [26.4, 26.8] |
| 8M | -0.322 / -1.291 = 24.96 % [24.0, 25.9] | -0.361 / -1.457 = 24.8 % [24.5, 25.1] |

- **Rule met on 2 / 3 models** (1M, 3M). 8M sits at the 25 % threshold.
- **Meaning:** about three quarters of the fp32-scale gain is the cost of fp32 scales; a quarter to a third is the
  clustering format itself.

## V5: the refinement fix changes little where it was not needed

Scenarios where `--refine-both` picked a different allocation than the published refinement (both − path A):

| Run | Model | Scenario | 512 windows | step0_rest |
|---|---|---|---|---|
| R1_both | 1M | F20 | -0.013 [-0.025, -0.001] | -0.017 [-0.021, -0.013] |
| R1_both | 1M | F15 | +0.003 [-0.003, +0.009] | +0.004 [+0.002, +0.006] |
| R1_both | 1M | F12 | +0.007 [-0.011, +0.025] | +0.007 [+0.001, +0.014] |
| R1_both | 8M | esp32s3_kv4 | -0.472 [-0.547, -0.406] | -0.448 [-0.470, -0.425] |
| R1_both | 8M | F12 | -0.011 [-0.017, -0.004] | -0.009 [-0.011, -0.007] |
| R2on_both | 1M | F15 | +0.005 [-0.001, +0.011] | +0.006 [+0.004, +0.008] |
| R2on_both | 3M | F15 | +0.006 [+0.001, +0.012] | +0.002 [+0.000, +0.004] |
| R2on_both | 8M | F15 | -0.002 [-0.006, +0.003] | +0.000 [-0.001, +0.002] |
| R2on_both | 8M | F12 | -0.011 [-0.018, -0.003] | -0.003 [-0.006, -0.000] |

- **Everywhere else** the allocation is identical. In `refine_paths.csv`, path B is often marked the winner on
  scenarios where both paths reached the same allocation (calibration PPLs equal up to GPU noise).
- **Outside 8M kv4,** the changes are at most 0.017 PPL and go both ways. The calibration stories cannot separate
  allocations this close; a few small held-out losses (+0.002 to +0.007 on step0_rest) come from that.
- **Re-inserted options:** in some scenarios path B's start contained options that were pruned as dominated in the
  clustering-on space (up to 9 for 8M F12, `refine_paths.csv`). They were put back for path B only, as planned.

## Verdicts

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| V1 | With `--refine-both`, clustering is never worse than no clustering | **Supported** | No CI above 0 in 48 scenario × scale cases on the 512 windows (the one automatic flag is identical-allocation noise of +3e-8, 0 under the plan rule), none on step0_rest. The 8M kv4 loss (+0.472) becomes 0. |
| V2 | The F15 / F12 gains replicate on unseen windows | **Supported** | F12 fp16 on step0_rest: -3.274 / -1.002 / -0.361, all CI < 0. No sign flip and no lost significance in 18 cases; two fp16 cases gain significance. |
| V3 | The gain is not only "fp32 scales are expensive" | **Supported** (2 / 3 models; 8M at the threshold) | fp16 share of the fp32 gain at F12 on step0_rest: 30.8 % / 26.6 % / 24.8 %. |
| V4 | Step 3 needs no change | **Corrected for 8M** | See `STEP3_CLUSTER_RESULTS.md`: 1M / 3M identical; 8M -0.016 [-0.022, -0.010] with 5 clustered units. |
| V5 | The refinement fix changes nothing where it was not needed | **Corrected** | R1_both changes 1M F20 (-0.013 [-0.025, -0.001]) and 8M F12 (-0.011 [-0.017, -0.004]) with CI < 0, both improvements. 1M F15 / F12 change with CIs that include 0. All changes ≤ 0.013 PPL on the 512 windows (8M esp32s3_kv4, the fixed case, is excluded by the claim). |

## Step 4: the decision rule and what was done

- **Outcome of the rule** (prompt 3): V1, V2 and V3 are supported, so the rule says **go**: a clustered format in the
  `.saja` writer, MLP k16 first, for the storage-sweep artifacts (F15 / F12). V4 is corrected for 8M, so the rule
  says the 8M MCU artifact would adopt clustering.
- **What was done:** nothing in Step 4. The user decided on 2026-11-12: "no modification in step4". The go / no-go
  is recorded here as a finding only. Step 4 and its files stay as published, and clustering remains a
  simulated Step 2 / Step 3 result.
- **Two cautions for anyone who builds it later:**
  1. **Not comparable to Step 4's files:** these are pre-KD allocations. Step 4 applies KD recovery to its files, and
     whether KD shrinks the clustering gain is not tested.
  2. **Latency:** clustering's speed benefit is not shown. Under zig cc the lookup kernel is about 3× slower than
     INT4 (step2cluster C5), and nothing has been timed on a device.

## Not tested

- **fp16 scales:** rounding the group scales to fp16 is not simulated. R2 changes only the storage model.
- **Device:** no device runs. The on-device plan is in `../../../clusturing_changes_prompt_4.md` (on hold).
- **Search and compiler:** the zig cc LUT was not re-run (C5 stands). Clustering with head pruning or SVD, and
  codebook fine-tuning, were not tested.
- **KD:** the clustering gain after Step 4 KD is not tested.
