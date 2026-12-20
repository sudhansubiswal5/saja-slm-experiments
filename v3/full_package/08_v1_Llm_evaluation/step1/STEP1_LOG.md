# Step 1 - work log

A chronological record of decisions, commands, dead ends and results. Secrets are never written here.

## Earlier Step 1 work (2026-11-10, reconstructed for the record)

- **Code:** `step1_profile.py` and `step1_config.py`. Kaggle notebook **step1** (version 2, T4 ×2): 67 / 129 / 228
  options; S vs dPPL ρ 0.988 / 0.987 / 0.979. Results are in `results/` (`STEP1_RESULTS.md`).
- **Dead end:** version 1 sat in "Queued" behind a stale interactive GPU session. That session was stopped, and
  version 2 ran.
- **Kaggle step1-cheap:** forward scores from 8 / 16 / 32 / 64 stories. Results are in `results/cheap/`. With 8
  stories ρ stays at 0.98–0.99, at 0.13–0.16× the Hessian time.

## Clustering options (2026-11-12, spec `clusturing_changes_prompt_1.md`)

### 1. Plan written before code

- Read:
  - `step_0/step0_cluster.py`: `kmeans_1d`, codebooks stored as `k16x/<matrix>.<layer>`;
  - `step_0/CLUSTERING_EXPERIMENTS.md`;
  - `step_1/step1_profile.py`;
  - `step_6/step6_tier1.py`: the KL proxy is `sum p0 (log p0 - log p1)` averaged over the calibration tokens, inside
    a subclass of Step 1's Profiler.
- Wrote `STEP1_CLUSTER_PLAN.md`: changes, checks K1–K6, claims C1–C6 with pass rules, and what is not tested.
- **Decisions:**
  - **Paired reference rows.** The published rows have no per-window NLL, so `w4` / `w3` are re-measured on the
    same windows to pair them with `k16` / `k8`. They are stored separately and checked against the published
    dPPL (K2).
  - **Published Hessian traces for the new rows.** The new rows' Hessian scores are on the same scale as the
    published ones. The Hutchinson run is repeated only as a check (K3).
  - **KL** is computed with the same formula as Step 6, on the same 256 calibration stories. Step 6's
    `proxies.csv` holds the KL of the published rows for the all-rows ρ.
  - **k-means:** converged (≤ 1,000 iterations, shift < 1e-7), i.e. Step 0's `k16x` / `k8x`.
- **Environment:** this PC has no NumPy (system Python 3.15). The NumPy checks therefore run as the first cell of
  the Kaggle notebook (K5); locally, only `py_compile`.

### 2. Code changes (after the plan)
- `step1_config.py`: added `CLUSTER_KS = (16, 8)`, `CLUSTER_ITERS = 1000`, `CLUSTER_FAMILY = "cluster"`,
  `CLUSTER_REF_BITS = (4, 3)`, `CLUSTER_OUT = OUT / "clustering"`, `BOOT_RESAMPLES = 1000`.
- `step1_profile.py`:
  - `cluster(w, k)`: Step 0 `kmeans_1d`, returns `cb[idx]` plus iterations, last shift and relative error.
  - `Profiler.clustered()` caches one codebook per (layer, matrix, k).
  - `run()`: k16 / k8 rows after each layer's quantization options, and after the head quantization. The default
    full run now includes them.
  - `eval_ppl()` also keeps the per-window mean NLL. The PPL formula is unchanged.
  - `forward_metrics()` computes KL(logits) when `--only cluster` is set, with the same formula as Step 6.
  - `--only cluster` (`_run_cluster`):
    - new rows plus paired `w4` / `w3` reference rows;
    - K1 stop rule, |base PPL − published| ≤ 1e-4;
    - Hessian score from the published traces, with Hutchinson re-run as check K3;
    - checks K2 / K4 / K5 / K6;
    - writes only under `results/clustering/<model>/`.
  - `--cluster-report`:
    - paired bootstrap (1,000 window resamples, one index set per model), per unit and per component mean;
    - layer-rank ρ;
    - ρ of every score vs dPPL (new / all rows), and row-bootstrap CI of ρ(KL) − ρ(S);
    - rule-based verdicts C1–C6.
- `step1cluster.ipynb`:
  - a NumPy check cell: 1M `wq.0` codebooks vs Step 0 `k16x` / `k8x`, and the eval windows vs `val.bin`;
  - per-GPU runs (GPU 0: 8M; GPU 1: 1M then 3M);
  - the report, then a zip.
- Local checks: `py_compile` of both scripts, `ast.parse` of every notebook code cell.
- **Dead end:** the notebook generator's `'\n'` strings became real newlines through the shell heredoc, which made
  cell 1 unparsable. Replaced them with `chr(10)`.

### 3. Kaggle
- Dataset `step-1-code`, new version (2026-11-12 11:01 UTC): the updated `step1_config.py` / `step1_profile.py`
  plus `ref_<model>_proxies.csv`, copied from `step_6/results/proxies/<model>/proxies.csv` (Step 6 KL of the
  published rows).
- Notebook **step1cluster** version 1 pushed with the Kaggle CLI from the scratchpad (`kernels push -p kcl`).
  - Datasets: `step-1-code`, `step-0-code`. The `step-0-code` files match the local Step 0 code (same sizes;
    uploaded 10:02 UTC).
  - Notebook outputs: `step-0`, `step1`, `step0cluster`.
  - Machine: T4 ×2.

### 4. Version 1 failed: bug in the reference-row flag (dead end)
- step1cluster v1 ran about 8 min and ended with ERROR on both GPUs: `KeyError: (0, 'attn', 'k16')` in
  `_run_cluster` while joining the reference rows to the published table.
- **Cause:** in `measure()`, the local `ref = self.orig[layer]` (the original weights) shadowed the new `ref=` flag,
  so every row was stored with a truthy `_ref` and treated as a reference row. All measurements had completed;
  only the bookkeeping at the end failed.
- **Fix:** renamed the flag to `is_ref`.
- **What v1 already showed** (logs in the downloaded output, not kept as results):
  - K1 base PPL 3.563891 (8M) and 5.575331 (1M), |diff| ≤ 8.3e-8 vs published;
  - the NumPy cell's 1M `wq.0` codebooks equal Step 0 `k16x` / `k8x` exactly (max |diff| 0.0; 117 and 40
    iterations);
  - the eval windows are identical to `val.bin`.
- Re-uploaded `step-1-code` and pushed **step1cluster v2**.

### 5. Version 2: complete
- step1cluster v2 finished. Outputs were downloaded with `kaggle kernels output sudhansubiswal5/step1cluster` into
  the scratchpad, then copied to `results/clustering/` together with `kaggle_step1cluster.log`. No published
  file was touched.
- **Checks K1–K6 pass on all three models:**
  - K1: base PPL |diff| ≤ 8.3e-8;
  - K2: re-measured w4 / w3 dPPL ≤ 2.6e-7 from published, S identical;
  - K3: traces rel. diff ≤ 3.3e-7;
  - K4: 272 codebooks converged, max 507 iterations;
  - K5: codebooks equal Step 0 `k16x` / `k8x` exactly;
  - K6: all rows finite.
- **8M time:** 330 s (k-means 74 s, forward scores 68 s, dPPL 117 s, Hutchinson 70 s).
- **Results:**
  - k16 is never better than w4: worse in attention and the head, within ≤ 0.005 PPL in the MLP.
  - k8 beats w3 in the MLP and the head on all models, and in attention only on 1M.
  - S vs dPPL: 0.994 / 0.979 / 0.965 (new rows).
  - KL is slightly better, but not resolved on the new rows.
- **Verdicts:** C1, C2, C3, C5 corrected; C4, C6 supported.
- Wrote `results/clustering/STEP1_CLUSTER_RESULTS.md` and filled the plan's verdict table.
  - **Erratum:** the new-row count is 4L + 2, not 4L + 4.
  - **Count correction while writing:** per-layer CI counts were re-derived from `bootstrap_pairs.csv`. A first
    by-eye count (MLP 2/4, 5/9) was wrong; the correct counts are 3/4 and 6/9.
- **Not done:** Step 2 and later are unchanged (user decides). Not pushed to the GitHub results repo, and nothing
  committed.

### 6. Stored and handed over (user: "store the results and give step 2 prompt, save the prompt in step2 folder")
- Wrote `../step_2/clusturing_changes_prompt_2.md`: the Step 2 clustering spec, built on the Step 1 results. It
  covers:
  - options `ak16/ak8` (all heads), `mk16/mk8` (full rank), head `k16/k8`;
  - storage assert against `clustered_bytes()`, and Step 1 codebooks in the evaluator;
  - a control run on the current LUT (the LUT was re-timed after the published Step 2);
  - runs R0–R4 (fp16 scales, zig cc LUT, KL score), checks K1–K5, claims C1–C6.
- README: added the clustering summary and the raw-results row.
- Committed `step_0/` (clustering work), `step_1/` and the Step 2 prompt on branch `experiments`, then pushed to
  remote `saja` (private `saja-slm-experiments`). `step_6/` (KL switch, in progress) was left out, as before.
