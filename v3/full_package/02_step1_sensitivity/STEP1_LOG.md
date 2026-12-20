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

## 2026-11-23: Step 1 v3, stored in `llm_compression/step1`

- **Request (user):** the v3 Step 1 text (from `Methodology_Architecture_v3`), then "store step1 results in this
  folder" (`llm_compression`), "name them as step1".
- **Folder:** copied `Llm_evaluation/step_1` here as `step1`, without `__pycache__`. The original folder is not
  changed.
- **Finding:** v3 defines S = KL. The Step 1 profile with S := KL had been run inside Step 6 (`step6kl` K1). Its
  files were copied to `results/v3/sources/kl_profile/`, and the Tier 1 proxies and allocation samples to
  `results/v3/sources/step6_tier1/`.
- **`step1_v3_assemble.py`** (pure Python, no run): merges the KL profile with the k16 / k8 rows into the v3 table
  (85 / 155 / 266 options) and recomputes every ρ.
- **Checks V1–V5 pass:**
  - base PPL agrees ≤ 8.3e-8;
  - shared options: ΔdPPL ≤ 9.1e-7;
  - KL of w4 / w3 identical in both runs;
  - all rows finite;
  - all 24 reported ρ reproduced to 3 decimals.
- **Text check:** every number in the v3 Step 1 text matches a file, with one exception. In the k16 / k8 bullet,
  "S predicts their ΔPPL at ρ 0.965–0.994" is the relative logit error. With S = KL it is 0.980–0.998.
- **Also new:** KL over all v3 options, including k16 / k8, is 0.998 / 0.998 / 0.997.
- **Write-up:** corrected text in `STEP1_V3.md`.
- **Not done:** `Methodology_Architecture_v3.docx` is not changed. No Kaggle run was made.

## 2026-11-23: Step 1 v3 run (user: "start implementing step1")

### Plan and code
- **Plan:** `STEP1_V3_PLAN.md`, written before the code.
  - One Kaggle run with S = KL and every v3 option, in three parts:
    - **P:** profile with S = KL, relative logit error, Fisher, Hessian, true ΔPPL and per-window NLL;
    - **C:** cheap scores from 8–64 stories;
    - **W:** whole allocations with k16 / k8 in Step 2's option space.
  - Checks K1–K6 and claims C1–C6 (the v3 Step 1 bullets), each with a pass rule.
- **`step1_v3.py`:**
  - builds on `step1_profile.Profiler` and `step2_allocate`, both unchanged;
  - `V3Profiler` combines Step 6's `KLProfiler` (out_err := KL, out_err_s = relative logit error) and the Tier 1
    Fisher / weight-MSE scores;
  - part W follows Step 6 part B, with `cluster=True` and S = KL as the noisy ILP cost;
  - adds K6b: the allocator's evaluator must reproduce single-option PPLs (head order, codebooks, quantizer);
  - `--report` computes the checks, ρ, bootstrap CIs and verdicts.
- **`make_step1v3_notebook.py`:** writes `step1v3.ipynb` and stages the flat dataset files.
- **Dataset `step-1-v3-code`** (new, private) contains:
  - the code above, plus Step 2's `step2_allocate.py` / `step2_config.py` copied from `Llm_evaluation/step_2`;
  - the 420-kernel `lut_kaggle_cpu_per_layer.csv`;
  - reference tables / codebooks for K3–K4, from step6kl, step1cluster and Step 6 Tier 1.
- **Local checks:** `py_compile` of every script, and `ast.parse` of every notebook cell. NumPy is not installed
  locally.

### Kaggle
- **Kernel `sudhansubiswal5/step1v3`** v1 pushed:
  - machine: T4 ×2, internet on (for `pip install ortools`);
  - inputs: `step-0-code`, `step-1-v3-code`, and the outputs of `step-0` and `step1`.
- **Dead end:** `kaggle datasets create -p <Git-Bash absolute path>` failed on the mixed-slash temp path. It worked
  with a relative path run from the staging folder.
- **Status:** queued at 12:50 IST, behind `step0slmbench` (also queued, from another session).
- **15:49 IST:** still queued after 3 h, and `step0slmbench` is still queued too, so nothing of ours is running from
  the CLI. Possible causes:
  - an interactive GPU session open on kaggle.com, the cause of the earlier Step 1 v1 queue;
  - the weekly GPU quota used up.

  The CLI cannot show either. The built-in browser is not signed in to Kaggle. Waiting on the user to check the
  Kaggle page.
- **Restart:** the user confirmed that GPU quota was available. `step0slmbench` completed between 15:54 and
  17:44 IST, but `step1v3` v1 was still queued. On the user's request, v1 was cancelled (CANCEL_ACKNOWLEDGED
  at 17:45) and **v2** was pushed with the same notebook and datasets. It was RUNNING at 17:46 IST.
- **Note:** Kaggle CLI 2.2.5 has no cancel command. The SDK's `cancel_kernel_session` needs a session id,
  which neither the push nor the status response returns.

## 2026-11-23: k16 / k8 bullet corrected in the v3 methodology docx

- **What:** in `Llm_evaluation/Methodology_Architecture_v3.docx`, the k16 / k8 bullet's "S predicts their ΔPPL at
  ρ 0.965–0.994" became "S (= KL) predicts their ΔPPL at ρ 0.980–0.998, against 0.965–0.994 for the relative logit
  error". Sources: `results/v3/spearman_v3.csv` and `STEP1_V3.md`.
- **Figure:** the Step 1 box of the architecture figure gives "S = KL predicts its ΔPPL at ρ 0.980–0.998". It was
  redrawn with `draw_architecture_v3.py`; the only pixels changed are in that one line. The new PNG was put into
  the docx in place of the old one.
- **How:** python-docx, editing the docx in place. Changes in the docx:
  - `document.xml`: only this sentence;
  - `image1.png`: the new figure;
  - the other XML parts: re-serialised only, with the same content.

  The docx was not rebuilt, so any edits made in Word are kept. `build_methodology_v3.py` has the same fix, so a
  rebuild keeps it.
- **Backups:** `Llm_evaluation/architecture_v3/backup/`.

## 2026-11-23: Step 1 v3 run results (Kaggle step1v3 v2)

- **Run:** v2 ran from 17:46 to 18:07 IST, wall time 1,140 s, status COMPLETE.
  - Outputs: downloaded with `kaggle kernels output` and copied to `results/v3_run/`, with the kernel log as
    `kaggle_kernel_v2.log`.
  - Summary: `results/v3_run/STEP1_V3_RESULTS.md`. Verdicts: `STEP1_V3_PLAN.md`.
- **Checks K1–K6:** all pass.
  - Base PPL |Δ| ≤ 5.3e-8.
  - S identical to step6kl.
  - k16 / k8 KL identical to step1cluster, and the codebooks identical.
  - Fisher matches Tier 1 to 6e-8.
  - All budgets met.
- **Local recheck (pure Python):**
  - recomputed ρ(KL / relative logit error / Fisher / Hessian) from the raw tables; it matches the report;
  - all 85 / 155 / 266 options match the assembled two-run table `results/v3/`, with S identical and
    |ΔdPPL| ≤ 1.5e-5.
- **Verdicts:**
  - C1, C2, C3, C4 and C6 are supported.
  - C5: the pass rule (budgeted ≥ 0.98 and F12 < budgeted) is met, but the text's numbers are not reproduced.
    With k16 / k8 in the option space and KL as the ILP cost, the measured values are budgeted 0.993–0.998 and
    F12 0.979–0.996. The text has 0.987–0.994 and 0.77–0.84.
  - The higher F12 ρ is not explained by a more spread-out pool: the 8M F12 PPL CV is 0.09, against 0.29 in
    Tier 1. Whether it comes from k16 / k8 or from the KL cost is not separated by this run.
- **Lesson:** C5's pass rule tested only the order of the two numbers, not the range in the text. It should have
  tested the range as well.
- **New proposed text corrections** (docx not changed):
  - Fisher 0.97–0.99;
  - Hessian 0.93–0.98 with k16 / k8;
  - the whole-allocation numbers above.
