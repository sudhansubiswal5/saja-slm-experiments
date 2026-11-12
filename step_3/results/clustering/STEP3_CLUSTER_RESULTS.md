# Step 3 with clustering: results (claim V4, check V-K3)

**Run:** part of Kaggle notebook **step2clusterval** (version 1, T4 ×2), 2026-11-12, 20:46–21:47 IST. All Step 3 tasks
exited 0.
- **Plan:** `../../../step_2/STEP2_CLUSTER_VALIDATION_PLAN.md`.
- **Log:** `../../STEP3_LOG.md`.
- **Step 2 part:** `../../../step_2/results/clustering_validation/STEP2_CLUSTER_VALIDATION.md`.

**Sources** (every number below comes from a file in this folder):
- `STEP3_CLUSTER_REPORT.md` (generated), `step3_cluster_summary.csv`, `step3_cluster_per_scheme.csv`,
  `verdicts_step3_cluster.json`;
- `{pub,off,on}/<model>/step2_rerun.json` and `window_nll.npz`;
- the audit in `../../../step_2/results/clustering_validation/audit/`.

The published Step 3 (`../`, including `kv_for_step4_esp32s3.json`) is not changed.

## Setup

- **What was re-solved:** the Step 2 ILP + refinement at the ESP32-S3 budget (6 MiB storage, 320 KB RAM, 200 ms),
  with the exact Step 3 KV bytes in the RAM limit and the KV cache simulated in every PPL.
- **KV schemes:** the 5 published ones.
- **Selection:** as published, the scheme whose refined allocation has the lowest calibration PPL with KV.
- **Configs:**
  - `pub`: default code path, the LUT of the published Step 3 (Kaggle "step 0" output, no clustered rows).
  - `off`: the re-timed gcc LUT (has clustered rows), clustering off, per-window NLL.
  - `on`: the same LUT, clustering on (k16 / k8 options, Step 1 codebooks), per-window NLL.
- **Statistics:** held-out PPL on Step 1's 512 windows; paired bootstrap 1,000 resamples, seed 0.

## Checks

| Check | Result |
|---|---|
| V-K3 `pub` = published Step 3 | **Pass.** All 21 records (2 Step 2 re-measures + 5 schemes, × 3 models) have the same allocation and \|ΔPPL\| ≤ 2.6e-7. The selected scheme, allocation and PPL equal `kv_for_step4_esp32s3.json` for all 3 models. |
| LUT effect (`off` vs `pub`) | The re-timed LUT changes nothing: all 21 records have the same allocation and ΔPPL = 0. The latency limit never binds at 200 ms. |
| V-K4 budgets | **Pass.** Every allocation of `pub` / `off` / `on` fits F, S and T (re-added by the audit). |
| V-K5 audit | **Pass** (the PPL from per-window NLL, CIs, totals and clustered storage; see the Step 2 file). |

## V4: does clustering change the Step 3 selection?

Selected scheme per model, clustering on − off:

| Model | Scheme (off / on) | PPL off | PPL on | Diff [95 % CI] | Clustered units (on) | Storage off / on (B) | RAM off / on (B) |
|---|---|---|---|---|---|---|---|
| 1M | n3_k4v4_s4w252 / same | 5.6892 | 5.6892 | 0 (same allocation) | - | 4,264,476 / 4,264,476 | 176,640 / 176,640 |
| 3M | n3_k4v8_s4w124 / same | 4.2709 | 4.2709 | 0 (same allocation) | - | 6,264,604 / 6,264,604 | 278,208 / 278,208 |
| 8M | n3_k4v8_s4w60 / same | 3.8476 | 3.8316 | **-0.0160 [-0.0216, -0.0101]** | L1 / L3 / L4 / L5 MLP k16, L7 attention k16 | 6,190,108 / 6,289,436 | 295,296 / 295,296 |

- **1M and 3M:** clustering is never chosen, for any of the 5 schemes (identical allocations).
- **8M:** the same KV scheme is selected.
  - **What changed:** the MLP of layers 1, 3, 4 and 5 goes INT4 → k16 (k16 is smaller than INT4 with fp32 scales).
    The bytes saved pay for layer 6 going INT4 → INT8 (attention and MLP), and the attention of layer 7 goes INT4 →
    k16.
  - **Result:** calibration PPL goes 4.0896 → 4.0752, and held-out PPL improves by 0.016.

**8M, all schemes** (on − off; the selection uses calibration PPL):

| Scheme | PPL off | PPL on | Diff [95 % CI] | Calib off / on |
|---|---|---|---|---|
| n3_k4v4_s4w60 | 3.8606 | 3.8460 | -0.0146 [-0.0201, -0.0079] | 4.0994 / 4.0879 |
| n3_k4v8_s4w60 | 3.8476 | 3.8316 | -0.0160 [-0.0216, -0.0101] | 4.0896 / 4.0752 |
| n3_k4v4_s4w124 | 4.1287 | 4.1519 | +0.0232 [+0.0143, +0.0312] | 4.1545 / 4.1504 |
| n3_k4v8_s4w124 | 5.2190 | 5.2808 | +0.0618 [+0.0402, +0.0847] | 5.1413 / 5.2736 |
| n3_k4v4_s4w252 | 7.3293 | 7.2884 | -0.0409 [-0.0510, -0.0313] | 7.0222 / 6.9688 |

The two larger-window schemes get worse with clustering. This is the same greedy-refinement effect as the Step 2 8M
kv4 case (this re-solve uses the published refinement, not `--refine-both`). It does not touch the selected scheme.

## Verdict

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| V4 | Step 3 needs no change | **Corrected for 8M; supported for 1M and 3M** | 1M / 3M: identical allocations. 8M: -0.0160 [-0.0216, -0.0101], within 0.02 but with a CI that excludes 0 and 5 clustered units, so the pass rule fails. |

## What this means for the hand-off (Step 4)

- **The rule** (prompt 3) says the 8M ESP32-S3 artifact would adopt clustering. The clustered selection is saved for
  traceability as `on/tinystories-8m/kv_for_step4_esp32s3_cluster_on.json` (the same format as the published
  hand-off).
- **Not adopted:** the user decided on 2026-11-12, "no modification in step4". The published
  `kv_for_step4_esp32s3.json` stays the hand-off, and this is a finding only.
- **Caution, file size:** the clustered 8M allocation uses 6,289,436 B of the 6,291,456 B storage budget, which
  leaves 2,020 B.
  - Step 2's storage model counts the weights only. In Step 5 the runtime file metadata (6,336 B for 3M) already put
    the 3M ESP32 file 2,752 B over 6 MiB.
  - So a clustered 8M file would most likely not fit in 6 MiB either. This is computed, not built.
- **The gain is small:** 0.016 PPL, about 0.4 % of 3.85, and it is simulated only.

## Not tested

- **Refinement:** `--refine-both` in the Step 3 re-solve (the published refinement was used, as the plan says).
- **Device:** a real clustered ESP32 file, and any on-device numbers (no ESP32-S3 board).
- **Second set:** the step0_rest windows were used for Step 2 only, not for Step 3.
