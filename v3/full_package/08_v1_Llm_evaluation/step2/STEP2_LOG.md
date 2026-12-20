# Step 2 log

## 2026-11-10: published Step 2

- ILP (OR-Tools + SCIP) + greedy refinement, `step2_allocate.py`.
- Kaggle `step2`. Version 1 (batch) was canceled while queued. Version 2 was run interactively in the browser editor,
  then Quick Saved with output.
- Results are in `results/` (`STEP2_RESULTS.md`, `STEP2_REPORT.md`, `summary.csv`, `<model>/<scenario>.json`).

## 2026-11-12: clustering, prompt 2 (`clusturing_changes_prompt_2.md`)

- **Request (user):** carry the k16 / k8 weight clustering from Steps 0–1 into the Step 2 option space. Test the
  claims C1–C6 with checks K1–K5. Write first, then implement. Kaggle only; no Pi.
- **Read first:**
  - the Step 0 clustering code / LUT / `clustered_bytes`;
  - the Step 1 cluster table, codebooks and per-window NLL code;
  - Step 6 part B (additivity) and how Step 6 imports Step 2.
- **Found:** the local `lut_kaggle_cpu_per_layer.csv` (gcc, re-timed in `step0cluster`) is newer than the one in the
  Kaggle "step 0" output. It will be uploaded with `step-2-code`, so R0 uses the current file.
- **Wrote `STEP2_CLUSTER_PLAN.md`** before any code change.
- **Deviation:** the zig cc LUT is built inside `step2cluster` (on the notebook CPU), together with a gcc rebuild in
  the same session as a machine control, instead of in a separate CPU notebook. The reasons are in the plan.
- **Code changes** (as listed in the plan):
  - `step2_config.py`: clustering switches, extra LUT folder, score, C3 settings.
  - `step2_allocate.py`:
    - `load_scores(cluster, score)` with a required-key assert;
    - `build_groups(cluster)` with ak / mk / head k options and `cmat_bytes`;
    - `storage_checks` (K2);
    - Evaluator `cb[idx]` with the Step 1 codebooks and per-window NLL;
    - `uniform_cluster`, the K3 `kmeans_check`, the K4 `--uniform-all`, the C3 `--additivity`, `--cluster-report` and
      `--runs R0..R4`.
  - `step_0/step0_build_lut.py`: `--compiler {auto,gcc,zig}` and `--out-dir`. The default behaviour is unchanged.
  - New notebook `step2cluster.ipynb`.
- **Local checks** (NumPy stubbed; `scratchpad/local_check_step2.py`): all passed on 1M / 3M / 8M.
  - Every score key exists for cluster off / on × S / KL.
  - Every LUT key exists for kv32 / kv8 / kv4.
  - With clustering off, the option names and values are identical to the published ones, and the published F15
    allocations are in the space.
  - **K2:** all-k16 / all-k8 storage = `clustered_bytes`: 538,972 / 404,924 (1M), 1,536,476 / 1,154,172 (3M),
    3,898,396 / 2,927,644 (8M) B. Uniform INT8 / 4 / 3 = the published JSON bytes (F30 / F20 / F15 / rpi rows).
  - **Float16 scales:** 8M uniform w4 = 4,378,652 B (4.18 MiB, same as Step 0 int4h) and w3 = 3,409,948 B, which is
    now smaller than all-k16 (3,898,396 B).
- Options per layer, off → on: 193 → 253 (1M), 385 → 469 (3M), 513 → 613 (8M). Head: 4 → 6.
- **Kaggle staging:**
  - `step-2-code` is flat (subfolders avoided). It holds the code, the plan, `device_budgets.json`, the current gcc
    `lut_kaggle_cpu_*` and `proxies_<model>.csv` (Step 6 KL).
  - `step-0-code` gets a new version with the `--compiler` build script.
  - Kernel `step2cluster` takes the step-0, step1, step1cluster and step2 outputs as kernel sources.
- **Kaggle `step2cluster` v1** (pushed via CLI; it went straight to RUNNING, finished 18:08 IST, about 30 min):
  - LUT builds: zig cc and a gcc rerun. Both passed the self-test.
  - 10 queued tasks on 2 T4s, all exit 0, then `--cluster-report`.
  - The private notebook page returned 404 in the in-app browser (not signed in there), so it was monitored with
    `kaggle kernels status` only.
- **Results copied** to `results/clustering/`: runs R0–R4, additivity, the LUTs, logs, the generated report, CSVs
  and verdicts. `git status` shows nothing changed under the published `results/`.
- **Checked before claiming:**
  - **Base-window drift between runs** is ≤ 4.8e-7 NLL (GPU reductions). So "+0.000 [+0.000, +0.000]" on identical
    allocations is noise and is treated as 0.
  - **8M esp32s3_kv4 R1 +0.47:** the ILP solutions are equal (−0.0009, CI includes 0). The R0 refinement escaped in
    2 rounds; R1's stopped after 1 round because the K-best candidates changed. This is a search failure, not the
    option.
  - **C3 per pool:** within the near-optimal ILP pools ρ is −0.55 to 0.94, with and without clustering. The overall
    ρ is high because the pools span a wide range.
  - **LUTs:** the gcc rerun is a median 7 % slower than the published gcc LUT (same CPU 85). Under zig cc INT4 is
    fast (8M L0 MLP 113 µs vs gcc 651 µs), and F20_T25 changes completely.
- **Verdicts** (`results/clustering/STEP2_CLUSTER_RESULTS.md`):
  - **C1:** supported at F15 / F12, corrected for ESP32-S3.
  - **C2:** corrected (k16, not k8; attention 25 / 83).
  - **C3:** supported.
  - **C4:** corrected (gain lost at 8M F15 with fp16 scales).
  - **C5:** corrected (no clustering gain under zig cc).
  - **C6:** supported.
  - **K1–K5** pass. K1 differs only at F20_T25, from the re-timed LUT.
- The automatic C1 / C2 verdicts were refined by hand: the ESP32 part of C1 and the k16 / k8 content of C2.
- Fixed in the write-up after cross-checking with `choices.csv` and `additivity/*.json`:
  - attention k16 is not only at F12 / F15 (also 1M F20_T25 and 3M F20);
  - the C3 "on" pool has 1–18 clustered units, not 2–11;
  - the fp16 gain shrink is 5–22×.
- **Not changed:** Steps 3+. The paper and the GitHub results repo are not updated yet.
- **Audit ("check", user):** independent, pure Python (no NumPy). Scripts and output are in `results/clustering/audit/`.
  - **PPL:** all 506 held-out PPLs recompute exactly from the per-window NLL files.
  - **CIs:** an independent paired bootstrap (different random draws) on the 44 non-zero comparisons moves the CI
    bounds by at most 0.08 × the CI width. No "CI < 0" or "CI > 0" verdict changes.
  - **Totals and budgets:** storage / RAM / latency / sum S re-add from the per-layer rows for all 506 records. All
    fit F, S and T, and no clustered option appears in a clustering-off run.
  - **LUT rows:** 1,232 chosen layers have exactly the latency of their run's LUT row (gcc or zig).
  - **Storage:** 75 clustered options match `n·log2(k)/8 + 4k` from first principles.
  - **Quoted numbers:** 91 numbers in `STEP2_CLUSTER_RESULTS.md` regenerated from the CSVs and found verbatim.
  - **Published files:** `git diff` of `step_2/results` (published files) is empty.
  - **Downstream code:** Steps 3 and 6 subclass `Evaluator` with a scalar `_nll`. The new `ppl()` sums it as
    before (no per-window record for them). `Problem`, `load_scores` and `quantize` keep their signatures and
    defaults (Steps 3, 4, 6).
  - **Result:** no problems found.

## 2026-11-12: clustering validation, prompt 3 (`../clusturing_changes_prompt_3.md`)

- **Request (user):** validate the step2cluster result before Step 4.
  - Make the refinement unable to lose to the smaller space.
  - Use a second held-out set, and compare against the fair fp16-scale baseline.
  - Re-run Step 3 with clustering.
  - Give claims V1–V5 and checks V-K1–V-K5, then a Step 4 go / no-go.
  - Kaggle notebook `step2clusterval`; new outputs only in `results/clustering_validation/` and
    `step_3/results/clustering/`.
- **Read first:**
  - `step2_allocate.py` / `step2_config.py` (`refine`, `Evaluator`, `run_model`, `cluster_report`), the step2cluster
    notebook and Kaggle staging, and the audit scripts;
  - `step3_kv.py::step2_rerun`;
  - how the held-out windows were built (`step0_train.py` / `step0_cluster.py::eval_windows`,
    `step1_profile.py::prepare_eval`).
- **Found:**
  1. **Step 1's 512 windows** are Step 0 windows 0–511 of `val.bin` (same rule). So windows 512–6,399 are a clean
     second set: target positions are disjoint, and one boundary token is shared as context.
  2. **Step 0 used all 6,400 windows** only to report validation loss before and after training. There was no
     checkpoint selection.
  3. **LUT:** the published Step 3 used the Kaggle "step 0" LUT, which has no `wk16` / `wk8` rows (0 vs 79 in
     `77acebc`). So the Step 3 clustering run needs the re-timed LUT, and a clustering-off control on the same LUT.
  4. **Step 3's `KVEvaluator._nll` is a scalar,** so there is no per-window NLL for CIs. An opt-in per-window
     function is needed.
  5. **The Evaluator never rounds scales to fp16.** R2 changes only the storage model. This is noted in the plan as
     untested.
- **Wrote `STEP2_CLUSTER_VALIDATION_PLAN.md`** before any code change.
- **Design decision, refine-both path B:** start from the clustering-off ILP solution, first refined in the off space
  (the R0 path), then continued in the on space. This way the calibration PPL can never be above the off run's. The
  held-out PPL is tested by V1.
- **Code changes** (all opt-in; the defaults are unchanged):
  - `step2_config.py`: `REFINE_BOTH`, `EVAL_SET`, `STEP0_REST`, `REEVAL_METHODS`; `CLUSTER_OUT` can be overridden
    with `STEP2_CLUSTER_OUT`.
  - `step2_allocate.py`:
    - `load_eval_set` with the V-K2 asserts;
    - `refine_both` (path A as published; path B = off-space refinement from the off ILP, then continued in the on
      space, with pruned start options re-inserted; winner by calibration PPL);
    - `reeval`;
    - the flags `--refine-both`, `--eval-set` and `--reeval`. With `--refine-both` the output folder is `<run>_both`.
  - New `step2_cluster_validation.py`: report, V-K1 / V-K2 / V-K4 / V1–V3 / V5.
  - `step_3/step3_kv.py`: `KVSim.nll_win_fn`; `step2_rerun(cluster, per_window)`; `step2_only`; the flags
    `--step2-only`, `--step2-cluster` and `--per-window`.
  - New `step_3/step3_cluster_report.py`: V-K3, V4.
  - New notebook `step2clusterval.ipynb`.
- **Local checks** (NumPy stubbed; `scratchpad/val/local_check_val.py`):
  - The defaults are unchanged (`REFINE_BOTH` False, `EVAL_SET` step1_512, `CLUSTER_OUT` = results/clustering).
  - All 2,126 stored option names of step2cluster R0 / R1 / R2off / R2on resolve in the reeval space.
  - The off space is a subset of the on space for kv8 and kv4.
  - The Step 3 KV schemes build with clustered options on the re-timed LUT.
  - The published Step 3 hand-off allocation is in the on space.
  - **`step3_cluster_report.py` dry run** on the published Step 3 records: V-K3 passes (logic check only).
  - **The earlier `audit/local_check_step2.py`:** ALL OK.
  - All changed files and notebook cells parse.
- **Kaggle:**
  - New versions of `step-2-code` and `step-3-code` (`step-0-code` is unchanged). The LUT files are byte-identical to
    `results/clustering/lut/`, and `device_budgets.json` is identical to `step_0/`.
  - Kernel `step2clusterval` v1 was pushed via CLI and went straight to RUNNING.
  - **Tasks:**
    - Step 2 runs: 8M R1_both / R2on_both / R0; 3M and 1M R1_both + R2on_both + R0.
    - Step 3: pub / off / on per model.
    - Then reeval per model on step0_rest (step2cluster R0, R1, R2off, R2on + R1_both, R2on_both), then both
      reports.
- **User decision (while `step2clusterval` was running):** "no modification in step4". Step 4 stays as published,
  whatever the go / no-go. The validation report gives the decision rule's outcome as a finding only.
- **Kaggle `step2clusterval` v1 finished** (20:46–21:47 IST, about 60 min). All 13 tasks exited 0 and both reports
  were generated.
  - Downloaded with `kaggle kernels output`.
  - Copied to `results/clustering_validation/` and `../step_3/results/clustering/`.
  - `git status`: no tracked result file changed.
- **Checks:**
  - V-K1 pass (max |ΔPPL| 1.1e-6; path B's off-space stage = the step2cluster off run in 48 / 48).
  - V-K2 pass (5,888 windows, 1,507,328 tokens, 0 repeats).
  - V-K3 pass.
  - V-K4 pass (372 records).
  - **V-K5:** `audit/audit_validation.py` found no problems (708 PPLs, 127 CIs re-bootstrapped, 462 allocations
    re-added, 446 clustered options). `audit/audit_quotes_validation.py` found all 55 quoted values verbatim.
- **Verdicts** (`results/clustering_validation/STEP2_CLUSTER_VALIDATION.md`):
  - **V1 supported.** The automatic "corrected" came from 1M F30 fp16, identical allocations at +3e-8, which is 0
    under the plan's noise rule. The 8M kv4 +0.472 loss becomes 0.
  - **V2 supported.** F12 fp16 on step0_rest is -3.274 / -1.002 / -0.361. No sign flips. 3M F20 and 8M F15 fp16
    become significant.
  - **V3 supported** on 2 / 3 models (30.8 / 26.6 / 24.8 %).
  - **V4 corrected for 8M:** -0.016 [-0.022, -0.010], 5 k16 units, storage 6,289,436 B (2,020 B under 6 MiB).
  - **V5 corrected:** 1M F20 and 8M F12 change, both improvements of ≤ 0.013.
- **Step 4 rule outcome:** "go" (and adopt clustering for the 8M MCU artifact). Per the user ("no modification in
  step4") it is reported as a finding only; Step 4 is not changed.
- **Corrections while writing:**
  - The 8M Step 3 change was first described as "k16 replacing INT4 / INT8". The layer diff shows MLP INT4 → k16
    (L1, L3–L5), L6 INT4 → INT8 and L7 attention INT4 → k16. Fixed.
  - Dropped an unverified "3M is RAM-bound" reason.
