# Step 3 log

## 2026-11-10: published Step 3

- KV-cache compression (N3): `step3_kv.py`, `step3_config.py`, Kaggle `step3` v1 (about 19 min, T4 ×2).
- Results are in `results/` (`STEP3_RESULTS.md`, `STEP3_REPORT.md`, `<model>/step3.json`,
  `<model>/kv_for_step4_esp32s3.json`).
- (This log was created on 2026-11-12. The entry above is summarised from `results/STEP3_RESULTS.md`.)

## 2026-11-12: Step 3 with clustering (part of `../clusturing_changes_prompt_3.md`, claim V4, check V-K3)

- **Plan:** `../step_2/STEP2_CLUSTER_VALIDATION_PLAN.md`. New outputs go only to `results/clustering/`.
- **Found:**
  - The published Step 3 used the Kaggle "step 0" gcc LUT, which has no clustered rows.
  - `KVEvaluator._nll` returns a scalar, so there was no per-window NLL and no CI.
- **Planned:** three configs of the Step 2 re-solve at the ESP32-S3 budget:
  - `pub`: default code path and the published LUT. This is V-K3, the reproduction check.
  - `off`: the re-timed LUT, clustering off, per-window NLL.
  - `on`: the re-timed LUT, clustering on, per-window NLL.
  - V4 = `on` vs `off`, using the published selection rule (lowest calibration PPL with KV).
- **Code changes** (opt-in; the default `step3_kv.py` run is unchanged):
  - `KVSim.nll_win_fn` (per-sequence NLL sums);
  - `step2_rerun(name, data, cluster=None, per_window=False)`;
  - `step2_only()`;
  - flags `--step2-only`, `--step2-cluster {off,on}`, `--per-window`;
  - new `step3_cluster_report.py` (V-K3, V4, and `kv_for_step4_esp32s3_cluster_on.json` for traceability).
- **Local dry run:** the report's V-K3 logic passes on the published records (NumPy stubbed).
- **Run:** part of Kaggle `step2clusterval` v1 (see `../step_2/STEP2_LOG.md`).
- **Results** (`results/clustering/STEP3_CLUSTER_RESULTS.md`; Kaggle `step2clusterval` v1, all Step 3 tasks exit 0):
  - **V-K3 pass:** `pub` reproduces all 21 published records (|ΔPPL| ≤ 2.6e-7) and the 3 hand-offs.
  - **LUT:** the re-timed LUT (`off`) changes nothing vs `pub`.
  - **V4 corrected for 8M:** same scheme (n3_k4v8_s4w60), held-out 3.8476 → 3.8316, -0.0160 [-0.0216, -0.0101],
    with 5 clustered units. 1M and 3M are identical.
  - **Two larger-window 8M schemes got worse with clustering** (+0.023 / +0.062): the published greedy refinement,
    not `--refine-both`. They do not touch the selection.
- **Not adopted** (user: "no modification in step4"). The published `kv_for_step4_esp32s3.json` stays the hand-off.
  The clustered selection is saved as `on/tinystories-8m/kv_for_step4_esp32s3_cluster_on.json` for traceability.
- **Caution:** the clustered 8M allocation leaves 2,020 B under 6 MiB. Step 5's runtime file metadata (6,336 B for
  3M) suggests a real file would not fit; this was not built.
