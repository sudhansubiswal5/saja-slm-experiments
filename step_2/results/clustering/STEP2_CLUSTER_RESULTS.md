# Step 2 + k-means clustering: results

**Run:** Kaggle notebook **step2cluster** (version 1, T4 ×2), 2026-11-12, finished 18:08 IST after about 30 min.

**Plan and pass rules:** `../../STEP2_CLUSTER_PLAN.md`. **Log:** `../../STEP2_LOG.md`.

**Sources:** every number below comes from a file in this folder:
- `STEP2_CLUSTER_REPORT.md` (generated)
- `runs.csv`, `comparisons.csv`, `choices.csv`, `uniform_k4.csv`, `additivity.csv`, `checks.json`, `verdicts.json`
- `<run>/<model>/<scenario>.json`, `lut/`

The published Step 2 results in `../` are unchanged.

## Setup

- **New options per layer:**
  - attention `ak16` / `ak8` (all heads only);
  - MLP `mk16` / `mk8` (full rank only);
  - head `k16` / `k8`.
- **Codebooks:** one float32 codebook per matrix, the exact Step 1 codebooks, applied as `cb[idx]` with
  nearest-centroid indices.
- **Not combined in this round:** clustering with head pruning or SVD. The LUT has no rows for it, and Step 1 did not
  score it.
- **Option space:** 193 → 253 options per layer (1M), 385 → 469 (3M), 513 → 613 (8M).
- **Storage:** `n·log2(k)/8 + 4k` bytes per clustered matrix.
- **Allocation:** ILP + refinement exactly as published, with the same scenarios and data. The reported method is
  `ilp_refined`.
- **Statistics:** PPL on the 512 held-out windows, with paired bootstrap 95 % CIs (1,000 resamples, seed 0).
- **Runs:**

  | Run | Clustering | Scales | LUT | Score |
  |---|---|---|---|---|
  | R0 | off | fp32 | gcc | S |
  | R1 | on | fp32 | gcc | S |
  | R2off / R2on | off / on | fp16 | gcc | S |
  | R3off / R3on | off / on | fp32 | zig cc (latency scenarios only) | S |
  | R4off / R4on | off / on | fp32 | gcc | KL |

- **LUTs** (`lut_meta.json`): all on the same Kaggle CPU (model 85), single-threaded.
  - `kaggle_cpu`: gcc -O3 -march=native, the published re-timed file.
  - `kaggle_cpu_zig`: zig cc -O3 -march=native.
  - `kaggle_cpu_gcc_rerun`: gcc, built in the same session as the zig LUT.

## Checks: all pass

| Check | Result |
|---|---|
| K1 R0 = published Step 2 | **Storage sweeps F30 / F20 / F15 / F12:** same allocations for uniform, ILP and ILP + refine on all 3 models; max \|ΔPPL\| 7.0e-7. **Device scenarios:** also identical (max \|ΔPPL\| 1.1e-6). Only F20_T25 differs (3M +0.14, 8M +0.49 PPL), because the gcc LUT was re-timed after the published run (spec note 8). The control for F20_T25 is therefore R0, not the published number. |
| K2 storage | **Asserts:** all-k16 / all-k8 = Step 0 `clustered_bytes` (8M: 3,898,396 / 2,927,644 B), with both scale widths. **Uniform INT8 / 4 / 3:** bytes = the published JSON. |
| K3 codebooks | Nearest-centroid indices = `kmeans_1d(w, k, 1000)` for `w1.0`: 0 mismatches for k16 and k8 on every model. |
| K4 uniform formats | Signs agree with Step 0 on all 3 models (table below). |
| K5 budgets | No allocation over F, S or T in any run. |
| Run-to-run noise | The FP32 base window NLL differs between runs by ≤ 4.8e-7 (GPU float reductions). This is why the report flags "+0.000 [+0.000, +0.000]" on identical allocations. Differences below 1e-4 PPL with identical allocations are treated as 0. |

### K4: uniform formats on the 512 windows (`uniform_k4.csv`)

| Model | k16 − INT4 | k8 − INT3 | Step 0 sign |
|---|---|---|---|
| 1M | +0.106 [+0.080, +0.132] | −2.091 [−2.218, −1.965] | k16 worse; k8 better |
| 3M | +0.100 [+0.083, +0.116] | −0.212 [−0.270, −0.158] | k16 worse; k8 better |
| 8M | +0.091 [+0.080, +0.102] | +0.454 [+0.417, +0.491] | k16 worse; k8 worse |

## Main result: clustering vs no clustering at the same budget (R1 − R0, `ilp_refined`)

| Model | F20 | F15 | F12 | F20_T25 (gcc LUT) | ESP32-S3 kv8 / kv4 | F30, rpi3bplus |
|---|---|---|---|---|---|---|
| 1M | −0.060 [−0.078, −0.043] | **−1.090** [−1.132, −1.046] | **−9.301** [−9.587, −9.033] | −7.436 [−7.817, −7.093] | 0 / 0 | 0 |
| 3M | −0.031 [−0.041, −0.021] | **−0.311** [−0.331, −0.293] | **−3.267** [−3.362, −3.177] | −3.155 [−3.271, −3.047] | 0 / 0 | 0 |
| 8M | −0.010 [−0.015, −0.006] | **−0.106** [−0.116, −0.096] | **−1.281** [−1.322, −1.240] | −0.579 [−0.677, −0.483] | 0 / **+0.472** [+0.406, +0.547] | 0 |

Held-out PPL without → with clustering (`runs.csv`):

| Model | F15 | F12 |
|---|---|---|
| 1M | 7.332 → 6.242 | 16.242 → 6.941 |
| 3M | 4.773 → 4.462 | 8.019 → 4.753 |
| 8M | 3.801 → 3.694 | 5.185 → 3.904 |

FP32 is 5.575 / 4.197 / 3.564.

- **The gain grows as the budget tightens.** At F30 and on the Pi budget the ILP picks no clustering, and nothing
  changes.
- **ESP32-S3:** the binding constraint is RAM, through the KV cache. Clustering only reduces storage, so the
  allocation does not change, except in one case.
- **The one loss: 8M `esp32s3_kv4`, +0.47 PPL.** It comes from the refinement search, not from the clustered option.
  - Before refinement the two ILP solutions are equal: −0.0009 [−0.0062, +0.0040].
  - **R0:** refinement escaped in two rounds (calibration PPL 6.479 → 6.004, held-out 6.207).
  - **R1:** the larger option space changed the K-best candidates, and refinement stopped after one round at 6.679.
  - The clustered space contains R0's refined allocation, so this is a search failure of the greedy refinement.

## Where the ILP puts clustering (C2, `choices.csv`, R1 `ilp_refined`, all scenarios)

| Model | attn k16 | attn k8 | mlp k16 | mlp k8 | head k16 | head k8 |
|---|---|---|---|---|---|---|
| 1M | 5 | 0 | 9 | 2 | 2 | 0 |
| 3M | 11 | 0 | 16 | 2 | 1 | 0 |
| 8M | 9 | 1 | 22 | 2 | 1 | 0 |

- **Totals:** 83 clustered units; 57 (69 %) are MLP or head, and 47 of them are MLP k16.
- **Attention k16 appears in 25 units** (30 %): 23 at F12 / F15, plus one each at 1M F20_T25 and 3M F20.
- **k8 is rare:** 6 MLP units and 1 attention unit, all at F12.
- **Head k8 is never chosen.**

## Robustness

**fp16 scales (C4, R2on − R2off).** fp16 scales make INT3 / INT4 cheaper, so the INT-only allocation gets much better
on its own. For example, 1M F12 goes from 16.242 with fp32 scales to 9.754.

| Model | F15 | F12 |
|---|---|---|
| 1M | −0.049 [−0.066, −0.031] | −2.841 [−2.935, −2.751] |
| 3M | −0.063 [−0.073, −0.052] | −0.858 [−0.894, −0.824] |
| 8M | −0.003 [−0.008, +0.002] | −0.311 [−0.328, −0.294] |

- The gain shrinks by 5–22× at F15 and disappears for 8M F15. It survives at F12 on all 3 models.
- PPL without → with clustering: 1M 9.754 → 6.914, 3M 5.610 → 4.753, 8M 4.194 → 3.883.

**LUT compiler (C5, R3, zig cc).**
- **Kernel times change a lot under zig cc:** INT4 becomes fast (8M layer-0 MLP: zig 113 µs vs gcc 651 µs), INT8
  becomes faster, and the k16 lookup kernel stays at 382 µs (gcc 396 µs). Whole-model 8M ms/token, zig vs gcc:
  INT8 1.68 vs 2.09, INT4 2.08 vs 9.57, k16 5.99 vs 6.02 (`lut_meta.json`).
- **F20_T25 under zig cc:** the ILP chooses INT4. It picks clustering only on 8M (2 units), and clustering gives no
  gain: R3on − R3off = 0 / 0 / +0.002 [−0.001, +0.005].
- **Held-out PPL at F20_T25:**

  | Model | gcc, no clustering (R0) | gcc, clustering (R1) | zig cc, clustering (R3on) |
  |---|---|---|---|
  | 1M | 55.919 | 48.483 | 6.259 |
  | 3M | 18.854 | 15.699 | 4.359 |
  | 8M | 8.239 | 7.660 | 3.641 |

  - The gcc LUT's slow INT4 kernel dominates every latency-bound number, with or without clustering.
  - Without clustering, zig cc vs gcc (R3off − R0) is −49.7 / −14.5 / −4.6 PPL.
- **Device scenarios:** the latency limit never binds, so the zig and gcc allocations are identical.
- **Machine drift:** the gcc rebuild in the same session is a median 7 % slower than the published gcc LUT (p5–p95
  1.01–1.12). The CPU model is the same.

**KL score (C6, R4on − R4off).**

| Model | F15 | F12 |
|---|---|---|
| 1M | −0.985 [−1.021, −0.947] | −9.293 [−9.580, −9.024] |
| 3M | −0.296 [−0.315, −0.279] | −3.259 [−3.353, −3.168] |
| 8M | −0.106 [−0.116, −0.096] | −1.209 [−1.248, −1.170] |

The units chosen are almost the same as under S. One difference: under KL, 8M esp32s3_kv4 shows no loss
(+0.002, CI includes 0).

## Does the additive objective still hold? (C3, `additivity.csv`)

- **Allocations:** 60 per model and setting, measured on calibration PPL:
  - 10 K-best ILP allocations at each of F20, F15 and F12;
  - 30 random allocations that meet F30.
- **"On" pool clustered units per allocation:**
  - ILP: 3–9 (1M), 4–13 (3M), 4–18 (8M).
  - Random, where half the layers drew clustered options: 1–5, 2–6 and 3–9.

| Model | ρ off | ρ on | ρ on, ≥ 2 clustered units | ρ on − off [95 % CI] |
|---|---|---|---|---|
| 1M | 0.980 | 0.982 | 0.980 (n = 58) | +0.002 [−0.019, +0.022] |
| 3M | 0.972 | 0.979 | 0.979 (n = 60) | +0.007 [−0.024, +0.040] |
| 8M | 0.968 | 0.968 | 0.968 (n = 60) | −0.001 [−0.033, +0.035] |

- **Across the full range of allocations,** summed S ranks clustered allocations as well as unclustered ones.
- **Caveat:** within the 10 near-optimal ILP allocations of one budget, ρ is low and unstable for both settings.
  - Off: −0.55 to 0.81. On: −0.37 to 0.94.
  - Per pool: `rho_*_ilp_F*` in `additivity.csv`.
  - This matches the published Step 2 finding that the refinement is needed near the optimum. It does not get
    worse with clustering.
- **Refinement corrections (R1 logs):** mean α on clustered units 1.02 / 1.07 / 1.02, against 1.08 / 1.12 / 1.09
  on other compressed units. The in-context damage of clustered layers is no more underestimated than that of other
  layers.

## Verdicts

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| C1 | Clustering lowers held-out PPL at tight storage budgets (F15, F12, ESP32-S3) | **Supported at F15 / F12; corrected for ESP32-S3** | CI < 0 at F15 and F12 on all 3 models (−0.106 to −9.301). ESP32-S3: no gain, because RAM / KV binds. 8M kv4 is +0.47 worse, from the refinement search (ILP solutions equal). |
| C2 | Chosen mostly as `mk8` / head `k8`, rarely in attention | **Corrected** | MLP or head is 57 / 83 (rule passes), but the format is k16, not k8: MLP k16 47, MLP k8 6, head k16 4, head k8 0. Attention k16 is not rare: 25 / 83. |
| C3 | The additive objective holds with cluster options | **Supported** | ρ_on 0.968–0.982 ≥ 0.8; ρ_on − ρ_off CIs include 0. Near-optimum ranking is weak with and without clustering. |
| C4 | C1 holds with fp16 scales | **Corrected** | The gain survives at F12 on all models (−0.31 to −2.84) and at F15 on 1M / 3M (−0.05 / −0.06). It is lost at 8M F15 (−0.003, CI includes 0). Gains are 5–22× smaller than with fp32 scales at F15. |
| C5 | Latency-constrained results do not depend on the LUT compiler | **Corrected** | Under zig cc, F20_T25 uses INT4, clustering gives no gain (0 / 0 / +0.002, n.s.) and PPL is far lower. The gcc F20_T25 clustering gains are an artifact of the gcc INT4 kernel. The zig cc numbers are the main ones for latency scenarios. |
| C6 | C1 holds with the KL score | **Supported** | Same verdict: CI < 0 at F15 and F12 on all 3 models (−0.106 to −9.293). |

The automatic verdicts in `verdicts.json` say C1 "supported" and C2 "supported" (by the share rule only). The table
above refines them with the ESP32-S3 part of C1 and the k16 / k8 content of C2.

## Not tested

- Clustering combined with head pruning or SVD, per-row codebooks, and codebook fine-tuning.
- A real clustered runtime file: no `.saja` clustered format. Storage is the byte model, PPL is simulated.
- Latency on any device other than the Kaggle x86 CPU (no Pi runs). The LUT is a sum of kernel times.
- The KV-cache error (as in the published Step 2), and Steps 3–6.
- Refinement started from both the clustered and the unclustered ILP solution (it would remove the 8M kv4 loss).
