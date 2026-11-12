# Step 2 + clustering, validation: plan (written before any code change)

- **Spec:** `../clusturing_changes_prompt_3.md`.
- **Logs:** `STEP2_LOG.md` and `../step_3/STEP3_LOG.md`.
- **New outputs:** `results/clustering_validation/` and `../step_3/results/clustering/` only.
  - Not touched: `results/` (published Step 2), `results/clustering/` (step2cluster v1) and `../step_3/results/`
    (published Step 3).
- **Kaggle notebook:** `step2clusterval`.

## What exists (read 2026-11-12)

- **Step 2 code** (`step2_allocate.py`, `step2_config.py`, commit `47cd9ca`):
  - **Refinement:** `refine(P, E, a0)` starts from one ILP solution. Each round it keeps a candidate only if
    calibration PPL improves by 0.1 %.
  - **Evaluation:** `Evaluator` reads the 512 held-out windows from `eval_windows.npz`. It keeps the per-window mean
    NLL of the last held-out evaluation (`last_win`).
  - **Imports:** Steps 3, 4 and 6 import `Problem`, `load_scores`, `build_groups`, `Evaluator`, `refine`,
    `solve_ilp` and `kv_bytes`. Every change below is opt-in, and the defaults stay as they are.
- **Held-out windows:**
  - Step 1's `eval_windows.npz` is the first 512 windows of `val.bin` (window i = tokens `256·i … 256·i + 256`, the
    same rule as Step 0's `eval_windows`).
  - Step 0 reported its validation loss on the first 6,400 such windows, before and after training. It never selected
    a checkpoint on them.
  - Step 3's long-generation streams start at token 131,073 (right after the 512 windows). They overlap Step 0
    windows 512 … about 1,024, but Step 3 never used them for any selection.
- **Step 3** (`step3_kv.py::step2_rerun`):
  - Re-solves the Step 2 ILP + refinement for the ESP32-S3 with the Step 3 KV bytes. The KV error is simulated in
    every PPL (`KVEvaluator`).
  - Selection: the lowest calibration PPL with KV among the 5 schemes.
  - Its `_nll` returns a scalar, so there is no per-window NLL and no CI yet.
  - It used the gcc LUT from the Kaggle "step 0" output. That file has no clustered rows (`wk16` / `wk8`): `git show
    940c3c1:step_0/results/latency_lut/lut_kaggle_cpu_per_layer.csv` has 0 `wk16` rows. The re-timed file
    (`77acebc`, also used by step2cluster) has 79.
- **Published 8M ESP32-S3 result** (`kv_for_step4_esp32s3.json`): `n3_k4v8_s4w60`, storage 6,190,108 B (20.0 % of
  FP32), RAM 295,296 B, held-out PPL 3.8476.

## Code changes (all opt-in; the defaults reproduce the published runs)

1. **`step2_config.py`:**
   - `REFINE_BOTH = False`.
   - `EVAL_SET = "step1_512"` (or `"step0_rest"`). `STEP0_REST = (512, 6400)` sets the Step 0 window range.
   - `CLUSTER_OUT` can be overridden with the `STEP2_CLUSTER_OUT` environment variable. The default is still
     `OUT / "clustering"`.
2. **`--refine-both`** (`step2_allocate.py`; it only acts when clustering is on):
   - **Path A:** the published refinement from the clustering-on ILP solution, unchanged. It stays in the record as
     `ilp_refined`.
   - **Path B:** start from the clustering-off ILP solution.
     - First it is refined in the clustering-off space, exactly as in the clustering-off run (R0 / R2off). This is
       recorded as `refine_off_space`.
     - Then the refinement continues in the clustering-on space from that result (`refine_off_start`).
     - Every option of the start allocation is a member of the larger space. If pruning of dominated options removed
       one, it is put back into path B's copy of the option list. The number of re-inserted options is recorded.
   - **Result `ilp_refined_both`:** the path with the lower calibration PPL wins. On a tie, path A wins.
   - **Why path B first repeats the off-space refinement:** refining from the off-ILP start inside the larger space
     sees different K-best candidates, the same mechanism that broke 8M kv4. Repeating the off-space path first
     means path B's calibration PPL can never be above the clustering-off run's. The held-out PPL is still not
     guaranteed, and V1 tests it.
   - **Recorded:** both paths with their logs, calibration and held-out PPL, and the winner.
   - **Output folder:** `<run>_both` (for example `R1_both`).
3. **`--eval-set step0_rest`** (`Evaluator`): Step 0 windows 512 … 6,399 of `val.bin`, 256 tokens each.
   - That is 5,888 windows and 1,507,328 predicted tokens.
   - **Asserted before use (V-K2):**
     - Step 0 windows 0 … 511 equal `eval_windows.npz` (x and y), so the index mapping is exact.
     - The predicted-token positions of the two sets do not overlap.
     - No window of the new set has the same 257 tokens as any of the 512 windows.
   - **Recorded:** the number of windows and tokens, and the one shared boundary token. Token 131,072 is the last
     target of window 511 and the first input of window 512: context, not a target.
4. **`--reeval <run dir> …`:**
   - Evaluates stored allocations by option name on `EVAL_SET` without re-solving.
   - Methods: `ilp_refined` and `ilp_refined_both`, all scenarios.
   - Identical allocations within one model are evaluated once.
   - Writes `<CLUSTER_OUT>/reeval_<set>/<run>/<model>/{reeval.json, window_nll.npz}`, including the FP32 base.
5. **`step3_kv.py`** (opt-in flags `--step2-only`, `--step2-cluster {off,on}` and `--per-window`):
   - `step2_rerun(name, data, cluster=None, per_window=False)`. The default call is unchanged.
   - `cluster` is passed into `load_scores` / `Problem`.
   - `per_window` replaces the scalar `_nll` with per-sequence sums (`KVSim.nll_win_fn`, new), so the KV-simulated
     held-out PPL keeps per-window NLL.
   - The KV schemes, KV simulation, refinement and selection rule are exactly as published.
   - **Outputs:** `STEP3_OUT/<model>/step2_rerun.json` (+ `window_nll.npz`).
6. **New reporting code** (no change to the published reports):
   - `step2_cluster_validation.py`: V-K1, V-K2, V-K4, V1–V3 and V5, paired CIs and refinement paths. Writes
     `results/clustering_validation/STEP2_CLUSTER_VALIDATION_REPORT.md` and the CSVs.
   - `../step_3/step3_cluster_report.py`: V-K3 and V4.
   - The pure-Python audit (V-K5) lives in `results/clustering_validation/audit/`.

## Runs (Kaggle `step2clusterval`, T4 ×2)

**Step 2:**
- **LUT:** the current re-timed gcc LUT `kaggle_cpu` (gcc -O3 -march=native), as in step2cluster.
- **Score:** S. **Data:** the published scenarios and selection data.

| Run | What | Purpose |
|---|---|---|
| `R0` | default settings (`--runs R0`) | V-K1 |
| `R1_both` | `--runs R1 --refine-both` | V1, V5 |
| `R2on_both` | `--runs R2on --refine-both` (fp16 scales) | V1, V3 |
| reeval | `--reeval` R0, R1, R2off, R2on (step2cluster v1) + R1_both, R2on_both, `--eval-set step0_rest` | V2, V3 |

**Step 3:** ESP32-S3, the 5 published KV schemes.

| Config | LUT | Clustering | Per-window NLL | Purpose |
|---|---|---|---|---|
| `pub` | Kaggle "step 0" output (the published Step 3 LUT) | off | no (default code path) | V-K3 |
| `off` | re-timed gcc LUT (has clustered rows) | off | yes | V4 control |
| `on` | re-timed gcc LUT | on | yes | V4 |

- **Why `off` is needed next to `pub`:**
  - The clustered options need the re-timed LUT.
  - The latency limit (200 ms) does not bind, but the latency values enter the pruning of dominated options, so they
    can change the refinement's single-layer swaps.
  - V4 compares `on` with `off`. `off` is also compared with `pub`, which shows the LUT effect.

**Statistics:**
- Paired bootstrap, 1,000 resamples over windows, seed 0. There is one index set per model and evaluation set,
  shared by all comparisons, with percentile 95 % CIs.
- Differences below 1e-4 PPL between identical allocations are GPU reduction noise and are treated as 0 (step2cluster
  measured ≤ 4.8e-7 NLL drift).

## Checks

| # | Check | Pass rule |
|---|---|---|
| V-K1 | The default settings reproduce R0 of step2cluster on all 8 scenarios, and the published Step 2 on all scenarios except F20_T25 (gcc LUT re-timed, known from K1). Also: path A of `R1_both` / `R2on_both` = `ilp_refined` of step2cluster R1 / R2on | same allocations, \|ΔPPL\| ≤ 1e-4 |
| V-K2 | The second set is disjoint from the 512 windows | the asserts pass; windows and tokens reported |
| V-K3 | Step 3 `pub` reproduces the published `kv_for_step4_esp32s3.json` and all 5 scheme records | same selected scheme, same allocation, \|ΔPPL\| ≤ 1e-4 |
| V-K4 | Every allocation meets F, S and T (all methods, both paths, Step 3 too) | `feasible` true; re-added by the audit |
| V-K5 | The pure-Python audit passes on the new outputs | PPL recomputed from the window NLL; independent bootstrap gives the same CI-sign verdicts; budgets and storage re-added; quoted numbers found in the CSVs |

- **If V-K1, V-K2 or V-K3 fails:** the run is stopped and reported.
- **V-K4 and V-K5:** reported either way.

## Claims

| # | Claim | Experiment | Supported if | Otherwise |
|---|---|---|---|---|
| V1 | With `--refine-both`, clustering is never worse than no clustering | `R1_both` / `R2on_both` (`ilp_refined_both`) vs step2cluster R0 / R2off (`ilp_refined`), all 8 scenarios, 512 windows (the second set also reported) | no scenario has a CI of PPL(on) − PPL(off) entirely above 0 | corrected: list where and why |
| V2 | The F15 / F12 gains replicate on unseen windows | reeval on `step0_rest`: R1_both − R0 and R2on_both − R2off at F20 / F15 / F12 (published R1 − R0 also reported) | CI < 0 at F12 on all 3 models for R2on_both − R2off, and the sign agrees with the 512-window result in every case | corrected with the cases that flip or lose significance |
| V3 | The gain is not only "fp32 scales are expensive" | the share (R2on_both − R2off) / (R1_both − R0) at F12, on both sets | the share is ≥ 25 % on ≥ 2 models (on `step0_rest`; the 512-window share is also reported) | corrected with the shares |
| V4 | Step 3 needs no change | Step 3 `on` vs `off`, the selected scheme per model, 512 windows, KV simulated | on all 3 models, either \|PPL(on) − PPL(off)\| ≤ 0.02 with a CI that includes 0, or the selected allocation has no clustered unit | corrected: Step 3 adopts clustering where the CI is < 0 |
| V5 | The refinement fix changes nothing where it was not needed | `R1_both`: `ilp_refined_both` vs `ilp_refined` (path A), all scenarios except 8M esp32s3_kv4 | identical allocations, or a CI of the difference that includes 0 | corrected with the scenarios that change |

## Decision rule for Step 4 (stated in the report)

- **Go:** a clustered format in the Step 4 `.saja` writer, MLP k16 first, needed only for the storage-sweep artifacts
  (F15 / F12), if V1, V2 and V3 are supported.
- **MCU artifact:** stays as it is (no clustering) if V4 is supported.
- **Otherwise:** no-go; clustering stays a Step 2 result only.

## Not tested in this round

- **fp16 scales:** the Evaluator rounds group scales in float32 in every run. R2 changes the storage model only;
  rounding the scales to fp16 (relative error ≤ 2⁻¹¹) is not simulated. This is the same as step2cluster.
- **Latency:** no on-device latency (no Pi). Latency is a sum of LUT rows, and the compiler is always named (gcc
  here). The zig cc result of step2cluster (C5) is not re-run.
- **Out of scope:** clustering with head pruning or SVD, codebook fine-tuning, and a clustered `.saja` file. The last
  one is Step 4's job and is decided from this report.
