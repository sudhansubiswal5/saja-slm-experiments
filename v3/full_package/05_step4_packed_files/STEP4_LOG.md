# Step 4 (v3): log

## 2026-11-25: one full run on Kaggle (user: v3 Step 4 text + "implement")

### Before the run
- **Question from the user: "do i need raspberry pi?"** No. Packing, export and distillation are offline and run on Kaggle. The
  runtime file is decoded with the Step 5 C runtime built for x86 (scalar kernels). Device results stay in Step 5.
- **Recorded files first:** `step4_recorded_check.py` (pure Python, own byte formulas) on all 74 `.saja`, the 38 recorded Pi exports and
  the 26 clustered `.sajb`. Results in `results/recorded/`:
  - 74 of 74 files have the structure of the text, no clustered tensor;
  - 0 of 74 `.saja` sizes equal a resource model; 74 of 74 blob sums + 28 = weights-only model; 38 of 38 `.sajb` = runtime-file model;
  - the 35 `step6kl` (S = KL) files were never exported to `.sajb`;
  - 77-92 % = `step6kl` at F12 and F20_T25 (76.60 to 92.50).
- **Plan:** `STEP4_V3_PLAN.md` (claims A1-A7, checks K1-K10, pass rules) written before the run code.
- **Code:** `step4_v3.py` (assembly, distillation, clustered exports, C runtime, report, unit tests), `sajb_v3.py` (independent `.sajb`
  reader and memory-plan check), `neon_stub_x86.c`, `make_step4v3_notebook.py`. Unchanged copies: `step4_assemble.py`, `step4_config.py`,
  `step3_kv.py`, `step3_config.py`, `step2_allocate.py`, `step2_config.py`, `step5_export.py`, `step5_cluster_export.py`,
  `runtime_size.py`, `runtime_size_v3.py` and the C files of `step_5/runtime`.
- **Found while tracing:** the v3 allocations equal those of `step6kl` (names and removed heads) except F20_T25. With the zig cc LUT no
  v3 allocation has an SVD layer or a dropped block, and F20_T25 = F20 for 3M and 8M. Therefore `F20_T25_gcc` and `F20_T25_orig` are added.
- **Local checks** (no NumPy / TensorFlow on this PC): scripts compile; all notebook cells parse; weights-only and runtime-file bytes of
  37 allocations from two separate implementations agree with each other and with the recorded values; 50 of 50 measured file sizes;
  the memory-plan checker finds no problem in the 26 recorded clustered `.sajb` and finds both planted overlaps.
- **Mistakes of mine, fixed before the run:** the search for recorded files would have matched `step6kl/.../step4/` as `step4`; the unit
  test used the token counts of the full data sets after cutting them; a wrong path there would have stopped the GPU run.

### Kaggle
- **GPU quota** before the run: 6.97 of 30 h used.
- **Dataset** `step-4-v3-code` (new, private). **Inputs:** `step-0-code`, `step-4-v3-code`, outputs of `step-0`, `step1v3`, `step4`, `step6`,
  `step6kl`.
- **`step4v3cpu`** v1 (CPU, no GPU quota) pushed at 20:31 IST: recorded files, unit tests, a small end-to-end run with the report.
- **`step4v3cpu` v1: COMPLETE, everything passed.**
  - Recorded files: **74 of 74** local `.saja` = the Kaggle outputs of `step4`, `step6`, `step6kl` (SHA-256).
  - **UNIT OK, 29 of 29.** A synthetic 1M model with every feature (INT8 / 4 / 3, FP32, pruned heads, SVD, a dropped block) in four cache
    types: round trips exact, sizes = formulas, NumPy decoder argmax 100 %, C runtime |ΔNLL| per window <= 1.2e-4; a flipped byte and an
    overlapping buffer are found; straight-through gradient is the identity; a clustered file decodes.
  - **Mini run (1M, 3 configs + distilled + clustered): all 10 checks pass.** The 3 files have the same weight and norm bytes as the
    recorded `step6kl` files; key scales within 7.2e-7 (relative); |ΔPPL| <= 5.4e-5.
- **`step4v3`** v1 (T4 x2) pushed at 20:48 IST with the code that passed these tests.
- **Audit** (`audit_step4v3.py`) written while waiting; tested on recorded files: a `.saja` / `.sajb` pair of the same model gives 0 problems
  (3,840 code groups), a pair with different weights is flagged everywhere.
- **`step4v3` v1: COMPLETE** (queued 75 min, started 22:03 IST, COMPLETE 23:32 IST). Smoke test OK; 58 of 58 tasks exit 0 (main tasks 4,860 s);
  GPU quota 6.97 -> 8.43 h. Files: `results/v3_run/` (398 files from `step4v3_results.zip`, zip test ok).
- **8 of 10 checks pass. K6 and K7 FAIL by the rules written before the run; the rules are not changed:**
  - K6: 1 of 28,800 distillation windows shares 64 consecutive tokens with one of the 512 held-out windows (26 with the 5,888 unseen,
    0 with the calibration stories).
  - K7: 2 of 52 files: 8M F15 distilled (argmax 0.9863, PPL 0.0241 apart over 512 tokens) and 3M F20_T25_orig (0.0108 apart at PPL 21).
- **`step4v3diag`** v1 (CPU) pushed at 23:33 IST: is K7 float noise of INT4 cache rounding (decoder vs simulation, simulation vs the same
  simulation with one-ulp weight noise, K8/V8 control), and which held-out windows does K6 touch.
- **`step4v3rt`** v1 (CPU) pushed at 23:32 IST: C runtime on all 52 `.sajb`.
- **Audit on the GPU outputs:** no error except the missing C runtime results (844 values, 107,640 code groups, 1,473 recorded blobs, 52 plans,
  104 distillation rows, 47 CIs re-bootstrapped, 74 published files).
