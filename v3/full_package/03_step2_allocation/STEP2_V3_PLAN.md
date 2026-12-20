# Step 2 (v3): plan, checks and claims for one full run

Written 2026-11-24, **before the code**. The verdict column at the end is filled in only from the outputs of the run.

## Why a new run

The v3 Step 2 results come from several runs, and no run has every v3 setting at once (`STEP2_V3.md`):
- **S = KL, no k16 / k8** (`step6kl`);
- **k16 / k8 with the old S, or with KL but one refinement path** (`step2cluster`, `step2clusterval`);
- **zig cc LUT** only with the old S and one path.

Three planned items (M2, M3, M6) were never run. This run puts all of it together.

## Inputs

| Input | From |
|---|---|
| S = KL for every option (`out_err`), KL head order, k16 / k8 codebooks, Hessian score per option, held-out windows | Kaggle output `step1v3` (v2) |
| Models, calibration set, `val.bin`, original gcc LUT | Kaggle output `step-0` |
| Models code, storage formulas | dataset `step-0-code` |
| `step2_allocate.py` / `step2_config.py` (unchanged copies of `Llm_evaluation/step_2`), re-timed gcc LUT, zig cc LUT, reference results of `step6kl` | new dataset `step-2-v3-code` |

## Runs (GPU kernel `step2v3`)

All use S = KL. "Both paths" = refinement from the k16 / k8 ILP (path A) and from the no-cluster ILP (path B); the
lower **calibration** PPL wins (tie → A).

| Run | k16 / k8 | Group scales | LUT | Paths | Scenarios |
|---|---|---|---|---|---|
| `repro` | off | fp32 | original gcc | A | all 8 |
| `off` / `on` | off / on | fp32 | zig cc | A / both | all 8 |
| `off16` / `on16` | off / on | fp16 | zig cc | A / both | all 8 |
| `off_gcc` / `on_gcc` | off / on | fp32 | re-timed gcc | A / both | the 3 device budgets + F20_T25 |

- **Scenarios:** Pi budget kv8, MCU budget kv8 / kv4, F30, F20, F15, F12 (storage), F20_T25 (storage + latency).
- **Methods per scenario:** best uniform (and uniform k16 / k8), ILP, ILP + refinement. `off` and `on` also have the
  **Hessian-trace ILP** (same option space, same refinement), which replaces the missing k16 / k8 Hessian baseline.
- **Every solve is timed,** including the re-solves inside the refinement.
- **Held-out sets:** Step 1's 512 windows and the 5,888 unseen windows `step0_rest` (allocations re-evaluated, not
  re-solved). Selection never sees either.

**M2 option-family ablation** (S = KL, fp32 scales, zig cc LUT; F20, F15, F12, MCU kv8, MCU kv4; ILP and refined):
- **Cumulative:** bits → + k16/k8 → + heads → + SVD → + drop.
- **Leave-one-out:** all − one family (k16/k8, heads, SVD, drop). Bits are always on.

**M6 latency sweep** (F = 20 % of FP32, with and without k16 / k8):
- **zig cc LUT:** T = 50, 25, 20, 17.5, 15, 12.5, 10, 7.5 and 5 % of the dense FP32 latency.
- **re-timed gcc LUT:** T = 75, 50, 35 and 25 %, the reviewer's list.

**M3 ILP scale-up** (CPU kernel `step2v3cpu`, no GPU): synthetic problems of L ∈ {9, 16, 32, 64} layers with
m ∈ {50, 200, all ≈ 270} options per layer. Each layer is a copy of a real 8M layer's option list with lognormal
noise (σ = 0.3) on S, so the layers differ. Budgets: F15; F20 + T25; F20 + RAM (activations + 60 % of the FP32-model
KV cache). Three seeds, 120 s limit, one solve at a time. Reported: variables, constraints, status, seconds.

The same CPU kernel runs a **smoke test** (1M, two scenarios, plus ablation, sweep and report) first. The GPU kernel is
pushed only after it passes. **Changed on 2026-11-24 at 22:57, before any result:** the CPU smoke test was too slow
(72 min without a result), so it is now the first cell of the GPU kernel, and the notebook stops if it fails. M3 runs in
its own CPU kernel, `step2v3scale`.

## Checks (must hold before any claim is read)

| # | Check | Pass rule |
|---|---|---|
| K1 | `repro` = the Step 6 KL run: all 24 scenarios, uniform / ILP / refined | same allocations; \|ΔPPL\| ≤ 1e-4 |
| K2 | Storage model: `repro` scale bytes 4 and `*16` scale bytes 2; all-k16 / all-k8 and uniform INT8 / 4 / 3 = Step 0's formulas | asserts pass |
| K3 | Codebooks: nearest-centroid indices = `kmeans_1d` of Step 0 (one matrix per k) | 0 mismatches |
| K4 | Base PPL = the value in `step1v3` | \|Δ\| ≤ 1e-4 |
| K5 | Every allocation is within F, S and T | no violation |
| K6 | Second held-out set: windows 512–6,399 of `val.bin`, no overlap with the first 512 | asserts pass |
| K7 | Every ILP solve is proven optimal | no other status |

## Claims under test (the v3 text)

Statistics: paired bootstrap over windows (1,000 resamples, percentile 95 % CI, one index set per model and set).
Differences below 1e-4 PPL between identical allocations are noise and count as 0. "Refined" is the final method:
both paths when k16 / k8 are in the space, path A otherwise. "Numbers" rules test the figures in the text, not only
their order (lesson from Step 1 C5).

| # | Claim (v3 text) | Experiment | Supported if | Otherwise |
|---|---|---|---|---|
| S1 | Solved exactly, ≤ 7.5 s per problem | All first solves in all runs; re-solves reported | All optimal, and max of the first solves ≤ 7.5 s | **corrected** with the measured max |
| S2 | Refinement improved 8 of 24 scenarios, never worse (k16 / k8 in the space) | `on`: refined − ILP, 512 windows | Exactly 8 improve (by > 1e-4), and none has a CI above 0 | **corrected** with the measured counts |
| S3 | Baselines: best uniform, unrefined ILP, Hessian-trace ILP | `on` and `off`: refined vs each baseline | (descriptive: differences and CIs) | — |
| S4 | k16 / k8 lower held-out PPL at F15 and F12 on all models, −0.106 to −9.301 | `on` − `off`, refined, 512 windows | CI < 0 at F15 and F12 on all 3 models, and both ends of the range within 10 % of the text | **corrected** if CIs hold but the range differs; **rejected** if a CI does not hold |
| S5 | Gain replicates on unseen windows: F12 fp16 −3.27 / −1.00 / −0.36 | `on16` − `off16` at F12 on `step0_rest` | CI < 0 on all 3 models, and each number within 10 % of the text | **corrected** / **rejected** as S4 |
| S6 | fp16 scales: the gain is smaller and "disappears" at 8M F15 | `on16` − `off16` vs `on` − `off` | \|fp16 gain\| < \|fp32 gain\| at F15 on all 3 models, and 8M F15 CI includes 0 on 512 **and** step0_rest | **corrected** as measured (a CI < 0 on either set means the gain does not disappear) |
| S7 | No gain on the Pi and MCU budgets, because RAM binds | `on` − `off` and `on16` − `off16` at the 3 device budgets; which constraint is at its limit | No CI below 0 and no CI above 0 (or identical allocations) in any case; the binding resource is RAM in every case where there is a constraint to bind | **corrected** as measured; Pi: "nothing binds" if no resource is within 1 % of its limit |
| S8 | zig cc LUT at F20_T25: no gain from k16 / k8; the gcc gains came from gcc's slow INT4 kernel | `on` − `off` (zig) and `on_gcc` − `off_gcc` at F20_T25 | zig CI includes 0 on all models; gcc CI < 0 on at least one model | **corrected** as measured |
| S9 | Both search paths remove the 8M refinement loss; then clustering is never worse | `on` − `off`, `on16` − `off16` with both paths and with path A only, all 8 scenarios, both sets | No CI above 0 with both paths (path A-only losses are reported) | **corrected** with the cases |

M2, M3 and M6 have no claim in the text; their tables are reported as measured. They replace the "Planned" line once
the run has finished.

## Not tested here

- **Steps 3–6 with the new allocations.** The KV-cache error is not simulated here (as in the published Step 2), and
  no device run is done. Latency is the sum of LUT kernel times.
- **Clustered formats in a runtime file.** Storage is the byte model.
- **Per-window results of the ablation and sweep on `step0_rest`.** They use the 512 windows only.
- **M3:** the synthetic problems are copies of the 8M option tables with noise, not a real larger model.

## Verdicts

Filled in on 2026-11-25 from Kaggle `step2v3` **v2** (outputs: `results/v3_run/`). The pass rules above were not changed
after the run started. All checks K1-K7 pass, and the independent audit found no errors. Full numbers:
`results/v3_run/STEP2_V3_RESULTS.md`. Values are 1M / 3M / 8M.

| # | Verdict |
|---|---|
| S1 | **Corrected.** Every solve is optimal, but the largest first solve is 11.0 s (8M F20_T25, gcc LUT, k16 / k8), above 7.5 s. The text's own setting (`repro`) gives 7.14 s; the v3 setting (zig cc LUT) gives at most 1.76 s for first solves and 2.06 s for any solve. |
| S2 | **Corrected.** `repro` gives the text's 8 of 24 and 0 worse. In the v3 setting (`on`) 5 improve and 1 is worse (1M F20, +0.001, n.s.; +0.004 [+0.002, +0.006] on the unseen windows). |
| S3 | Descriptive. The Hessian ILP with k16 / k8 and the same refinement is within 0.013 PPL of ours at every storage and latency budget. It is 3.740 / 2.487 / 0.107 worse at 3M kv8 / 8M kv8 / 8M kv4 (MCU). |
| S4 | **Supported.** CI < 0 in all 6 cases; -0.106 to -9.293, both ends within 10 % of the text. |
| S5 | **Corrected.** All CIs < 0: -3.263 / -0.999 / -0.319. The 8M number is 11.5 % from the text (limit 10 %). |
| S6 | **Corrected.** The fp16 gain is smaller on all models, but at 8M F15 it does not disappear: -0.008 [-0.010, -0.006] on the unseen windows (512: -0.005, CI includes 0). |
| S7 | **Corrected.** One gain: 8M MCU kv4, fp32 scales, -0.007 [-0.012, -0.002]. On the Pi budget nothing binds; on the MCU budgets of 3M and 8M RAM **and** storage are at their limit. |
| S8 | **Supported.** zig cc: identical allocations on all models (fp32 scales). gcc: 0 / -2.366 / -1.419. |
| S9 | **Supported.** No CI above 0 in 96 cases with both paths. The +0.47 8M loss of the old score does not occur with KL. |

**Planned items, done:** M2, M3 and M6 (`results/v3_run/`, `results/scaleup/`).
