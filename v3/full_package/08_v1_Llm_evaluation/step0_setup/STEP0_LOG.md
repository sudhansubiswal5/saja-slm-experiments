# Step 0 — Inputs and setup: work log

Chronological record of Step 0. Results summary: `results/STEP0_RESULTS.md`.

## 2026-11-10

- **Scope from the user:** base models TinyStories-1M/3M/8M in llama2.c format, a 128–256-story calibration set,
  device budgets (F, S, T) and a per-device kernel latency LUT, implemented in TensorFlow on Kaggle.
- **Decision (user):** no pretrained 1M/3M/8M llama2.c checkpoints exist, so we pre-train our own Llama-style models
  (vocab 2,048, context 256) and export them to llama2.c `.bin`.
- **Code written:** `llama_config.py`, `llama_tf.py` (Keras 3 model), `llama2c_format.py` (.bin / tokenizer.bin I/O and
  a NumPy port of `run.c`), `step0_prepare_data.py`, `step0_train.py`, `lut_bench.c` + `step0_build_lut.py`,
  `device_budgets.json` + `step0_budget_check.py`, `step0_kaggle.ipynb`.
- **Local smoke test (CPU):**
  - The tokenizer port matched SentencePiece on 200/200 stories.
  - The 1M model ran for 100 steps (loss 7.64 -> 4.76).
  - The exported `.bin` matched the TensorFlow logits.
  - Output: `results/local_smoke_test/`.
- **Kaggle "step 0", version 1:** failed. Keras' LossScaleOptimizer does not work under MirroredStrategy
  (merge_call error, TF 2.21).
  - **Fix:** one training process per T4 (GPU 0: 8M; GPU 1: 1M then 3M).
- **Kaggle "step 0", version 2:** finished 15:14 IST, about 2 h 20 min.
  - Held-out PPL 6.34 / 4.81 / 4.11.
  - All exports passed (≤ 1.3e-5).
  - Results downloaded into `results/` (the 1.1 GB `train.bin` was skipped).

## 2026-11-11

- **Figures (user: "generate graphs and model architecture", scope: Step 0 only):**
  - Wrote `step0_figures.py`, which reads only `results/` and needs only matplotlib and numpy. It ran locally in a
    scratch venv, with no TensorFlow.
  - Figures `fig0`–`fig6` are in `results/figures/` as PNG, PDF and SVG.
  - Palette: the dataviz skill's validated default categorical slots, in fixed order. The validator script was
    not run because Node is not installed.
  - First render had overlaps. Fixed them:
    - the "× N layers" label and the layer frame
    - the budget labels, now legend entries
    - the tick labels in fig2
    - the 1M segment labels in fig3
    - the legend over a value label in fig4
    - the histogram label in fig6
  - Re-rendered and checked every figure.
- **Observation from the LUT (fig4 B):** an INT8 KV cache is slower than FP32 in the plain-C attention kernel on
  the Kaggle CPU, because of per-element dequantization. Recorded in `STEP0_RESULTS.md`.
- **Presentation (user: "generate a ppt for presentation include model 0"):**
  - Wrote `step0_make_ppt.py`, which builds `results/Step0_Presentation.pptx` with python-pptx. Node is not
    installed, so pptxgenjs could not be used.
  - The deck has 12 slides at 16:9:
    - title
    - at a glance
    - Model 0 architecture
    - sizes table + parameter split
    - data / calibration
    - Kaggle training flow
    - loss curves
    - perplexity + export check
    - storage vs F
    - RAM vs S
    - latency LUT
    - takeaways
  - Every graph is a native, editable PowerPoint chart built from `results/`. The architecture slide uses
    `fig0_model_architecture.png`. Every slide has speaker notes.
  - Checks:
    - `validate.py` (pptx skill) passed.
    - All slides were exported to PNG with PowerPoint (COM) and checked.
  - Fixed after the first render:
    - log axes drawing bars down from 1 and showing "30." tick labels
    - stacked-bar labels missing and the value axis at the top
    - chart titles PowerPoint added automatically
    - the loss axis zoomed to 1.3–2.6 (pre-training loss 7.6 noted in text)
    - perplexity label 6.35 → 6.34, now taken from the loss like the rest of the deck
    - card heights
- **Architecture deck (user: "focus on model architecture"):**
  - Kept `Step0_Presentation.pptx` and added `results/Step0_Model_Architecture.pptx`, built by
    `step0_make_arch_ppt.py`.
  - Moved the shared slide helpers into `ppt_common.py`. The first deck rebuilds with the same shapes on every slide.
  - The deck has 13 slides:
    - title
    - the whole model
    - six design choices
    - sizes + sizing rules
    - one layer with tensor shapes (8M)
    - attention block
    - SwiGLU MLP
    - parameter shares
    - decode view: per-token cost + latency
    - .bin byte layout
    - export verification
    - what the sizes achieve
    - summary
  - Every number is computed from the configs and `results/`. The parameter formula
    V·d + N(4d² + 3·d·h_ff + 2d) + d and the h_ff rule reproduce the stored counts. The .bin sections sum to the
    exact file sizes, and the script asserts it.
  - Checks:
    - `validate.py` passed.
    - All slides were rendered with PowerPoint and checked.
  - Fixed after the first render:
    - the title running into the subtitle
    - the slide 5 arrow, now pointing from the attention half to the MLP half
    - the "1.3e-05" format, now "1.3e-5"
    - card heights

## 2026-11-12

- **Request (user):** "use some clustering algorithm" in the weight-matrix multiplications to reduce model size and
  speed the matmul up with lookups. User asked first for a review of Step 0.
- **Review result:** Step 0 has no clustered path yet.
  - `lut_bench.c` only has uniform group-wise matvec kernels (32/8/4/3 bits).
  - `step0_budget_check.storage_bytes` only models group scales (fp32 per 32 weights, +1 bit/weight).
  - `LUT_BITS` lists no clustered options.
- **Computed sizes:** indices + fp32 codebook per matrix; Step 0 storage model for the others (MiB).

  | Model | INT4 g32 | INT3 g32 | k-means 16 | k-means 8 |
  |---|---|---|---|---|
  | 1M | 0.64 | 0.51 | 0.51 | 0.39 |
  | 3M | 1.83 | 1.46 | 1.47 | 1.10 |
  | 8M | 4.64 | 3.71 | 3.72 | 2.79 |

  - k = 16 has the size of INT3 g32, but with 16 levels.
  - A per-row codebook is too costly: 8M grows to 5.32 MiB.
- **Lookup matmul (8M W1, 256->704):** with a shared 16-entry codebook, a table of 256 × 16 products replaces 180,224
  multiplies with 4,096. Lookups and adds stay at 180,224.
- **Speed is not guaranteed.** Step 0 measured INT4/INT3 unpacking as slower than INT8 on x86. Any speed claim must
  come from new LUT kernels. Per the "no Pi" decision, latency would be x86 LUT only.
- **Status:** proposal only; waiting for the user's go-ahead. Nothing was changed.
- **Go-ahead (user):** "first write in and then implement". Wrote `CLUSTERING_PLAN.md` first, then implemented it.
- **`lut_bench.c`:** new kernels `cmatvec`, `lmatvec`, `lmatvec2` and `cembed`.
  - `lmatvec2` uses a byte-pair table (two 4-bit indices per lookup).
  - New `--selftest`: all three matvec kernels equal the plain C[idx]·x within 5.2e-6, for 3-bit and 4-bit indices.
  - `step0_build_lut.py` now runs the self-test before profiling.
- **`step0_build_lut.py`:**
  - New options `wk16` / `wk8` per layer (all heads) and in the head row.
  - Each clustered matvec uses the fastest measured variant; the meta file records which.
  - New meta entry `ms_per_token_by_weight_format`.
- **`step0_budget_check.py`:** `clustered_bytes()` (index bits + float32 codebook per matrix) and `k16` / `k8` rows.
- **`step0_cluster.py`** (new):
  - 1-D k-means per matrix: quantile seeding, ≤ 100 iterations (raised from 50 after a check showed the cap was hit).
  - Uniform INT8/4/3 g32 fake-quant baselines.
  - Measures held-out PPL on the Step 0 windows, top-1 agreement, weight error and bytes.
  - NumPy check on 1M weights: k16 relative error 0.096–0.107 (INT4 g32: 0.092–0.098); k8 0.18–0.20 (INT3: 0.21–0.23).
- **Local LUT (`local_pc`):** 420 kernels.
  - 8M, ms per token: FP32 7.03, INT8 1.05, INT4 1.45, INT3 4.67, k16 4.20, k8 9.28.
  - Kernel chosen for clustered matvecs: `lmatvec2` 48×, `cmatvec` 28×, `lmatvec` 20×.
  - Plain-C lookups beat FP32 and INT3, but not INT8 / INT4 on x86.
- **Kaggle:** `step-0-code` dataset updated; notebook **step0cluster** pushed (T4, inputs: `step-0-code` + the
  "step 0" output).
- **Kaggle step0cluster (finished 12:44 IST):** FP32 losses reproduce Step 0 exactly (1.8476 / 1.5707 / 1.4133).
  - 8M: k16 PPL 4.404 at 3.72 MiB, vs INT3 5.579 at the same size and INT4 4.295 at 4.64 MiB.
  - 8M: k8 PPL 6.132 at 2.79 MiB.
  - k-means hit the 100-iteration cap on most matrices.
- **Kaggle CPU LUT (420 kernels):** 8M ms/token — FP32 9.30, INT8 2.09, INT4 9.57, INT3 9.06, k16 6.02, k8 11.69.
  Kernel chosen: `lmatvec2` 48×, `cmatvec` 48×.
- **Results copied into `results/`:** `clustering/`, `lut_kaggle_cpu_*`, and the Kaggle log.
  - Budget check re-run locally with the new k16 / k8 rows.
  - New figure `fig7_clustering_vs_uniform` (fixed overlapping x ticks; PPL labels now from the loss).
  - Results table appended to `STEP0_RESULTS.md`.
- **Not done:** the decks (`Step0_*.pptx`) and Steps 1–6 do not include clustering yet.
- **Decks updated with clustering (user: "Yes, update decks"):**
  - New `ppt_clustering.py` with three shared slides, all read from `results/clustering` and the latency LUTs:
    - codebook + indices, and the lookup matmul (4.02 vs 5.02 bits/weight)
    - perplexity of INT4 / k16 / INT3 / k8 with a size table
    - 8M ms/token on both CPUs
  - `Step0_Presentation.pptx`: now 15 slides. Clustering is slides 12–14; the takeaways have a 4th card and a
    clustering hand-off line.
  - `Step0_Model_Architecture.pptx`: now 16 slides. Clustering is slides 11–13, after the .bin layout; the summary
    is now "Model 0 in five lines".
  - Fixed "bit-for-bit" in the summary's speaker notes to "matches numerically".
  - Checks: both decks pass `validate.py`; the new and changed slides were rendered with PowerPoint and checked,
    with no layout fixes needed.
- **"Do experimentation then claim" (user):** wrote `CLUSTERING_EXPERIMENTS.md`, listing claims C1–C8 with an
  experiment and a pass rule for each:
  - **E1:** bootstrap CIs on per-window NLL.
  - **E2:** float16-scale INT4 / INT3 baselines.
  - **E3:** k-means with up to 1,000 iterations.
  - **E4:** 5 timing runs per compiler, with gcc + zig cc on Kaggle.
- **Code:** `step0_cluster.py` extended for E1–E3 (methods int4h / int3h / k16x / k8x; per-window NLL saved;
  1,000-resample paired bootstrap). New `step0_timing_repeat.py` for E4. NumPy-only checks of the parser, sizes and
  bootstrap passed. Size check: 8M INT4 with float16 scales = 4.18 MiB, so k16 (3.72) is 11 % smaller, not 20 %.
- **E4 local (zig cc, 5 runs), 8M ms/token mean ± sd:** FP32 9.53 ± 0.77, INT8 1.43 ± 0.10, INT4 2.13 ± 0.46,
  INT3 4.84 ± 0.49, k16 5.92 ± 0.97, k8 9.38 ± 0.77.
  - k16 / INT4 = 2.23–3.13: k16 is slower in all runs, for all 3 models.
  - Fastest 4-bit kernel: `lmatvec2` in 57 of 60 shape-runs; `cmatvec` in the other 3.
  - The laptop's run-to-run spread is up to ~20 % (single-run numbers from before were lower).
- **Kaggle:** `step-0-code` updated; step0cluster version 2 pushed (internet on, for `pip install ziglang`).
- **step0cluster version 2 (finished 15:44 IST):** FP32 losses reproduce Step 0.
  - **E1 (paired bootstrap, 1,000 resamples):**
    - INT3 − k16 = +7.40 / +2.86 / +1.18 (CIs > 0).
    - k16 − INT4 = +0.08 / +0.13 / +0.11 (CIs > 0).
    - INT3 − k8 = +2.41 / +0.29 / −0.55, each sign outside its CI.
  - **E2:** float16 scales leave PPL unchanged (CI includes 0). INT4 fp16 is 4.18 MiB for 8M, so k16 is 11 %
    smaller, not 20 %.
  - **E3:** converged k-means (≤ 507 iterations, every matrix converged) changes PPL by ≤ 0.015; k8 gets slightly
    worse.
  - **E4, Kaggle CPU, 5 runs:**
    - gcc: INT4 8.97 ms vs k16 5.68 ms (ratio 0.57–0.65).
    - zig cc: INT4 1.87 ms vs k16 5.59 ms (ratio 2.6–3.1).
    - The earlier "depends on the CPU" was really the gcc INT4 build.
    - `lmatvec2` won 120/120.
- **Verdicts** in `CLUSTERING_EXPERIMENTS.md`: C1 / C4 / C7 supported, C2 / C3 corrected, C6 rejected as stated,
  C5 checked.
- **Write-up:** replaced the clustering section of `STEP0_RESULTS.md` with tested claims; all numbers were
  cross-checked against the JSON files (fixed 4.30→4.29, +2.5→+2.4 %, a CI bound 14.79→14.78).
- **fig7 redone:** fp16-scale baselines, converged k-means, CI bars, legend below the panels, rotated ticks.
- **Decks rebuilt:**
  - Slide titles: "k-means 16: beats INT3, trails INT4" and "Lookup matmul is not faster than a good INT4 kernel".
  - Takeaway and summary lines corrected.
  - Both decks pass `validate.py`; the changed slides were rendered and checked.
- **Next step (user: "what to do, proceed to step1 again", then "write a prompt of changes"):**
  - Advised extending Steps 1–2 with the clustering options instead of a full Step 1 rerun; the base models are
    unchanged, so existing rows stay valid.
  - Wrote the hand-off prompt `../CLUSTERING_CHANGE_PROMPT.md`. It covers:
    - Step 1 `k16` / `k8` rows with a `--only cluster` mode
    - Step 2 options, with a storage assert against `clustered_bytes()`
    - a clang LUT, because the gcc LUT favours clustering
    - float32 vs float16 scales
    - with/without-clustering comparisons with bootstrap CIs
    - plan-first, claims-with-verdicts, Kaggle-only, no Pi, logging
- **Step-1-only prompt (user: "just write the prompt upto step1, name it clusturing changes prompt_1"):** wrote
  `../clusturing_changes_prompt_1.md`.
  - Covers Step 1 only, with Step 2 explicitly out of scope.
  - Adds Step 1 claims to test: k16 vs w4 and k8 vs w3 per layer, with bootstrap CIs; whether the sensitivity rank
    stays the same; ρ > 0.8.
  - The earlier full prompt `../CLUSTERING_CHANGE_PROMPT.md` (Steps 1–2) is kept for later.

## 2026-11-23

- **"use slm bench too" (user):** read the SLM-Bench paper (Findings of EMNLP 2025, arXiv 2508.15478 v2) with a
  web-fetch agent.
  - 11 metrics: correctness (accuracy, F1, BLEU, ROUGE, METEOR, perplexity), computation (runtime, FLOPs) and
    consumption (cost, CO2, energy via Zeus).
  - 23 datasets, ≥ 1B models fine-tuned with LoRA.
  - Code: github.com/slm-bench/slm-bench-experiments.
- **User decision:** "Efficiency metrics only". Plan to be saved as `step0_slm_bench.md`, then implemented.
- **Plan written** (`step0_slm_bench.md`):
  - Workloads G1 (generate 1,000 tokens), G2 (held-out evaluation), G3 (300 pre-training steps, extrapolated) on the
    T4 with the FP32 base models only. In TensorFlow the compressed formats are just dequantized FP32, so measuring
    them there would be meaningless.
  - C1: per-token decode for 6 formats in the C kernels, with gcc and zig cc, RAPL energy if readable.
  - Claims S1–S5 with pass rules.
- **Code:**
  - `step0_slm_bench.py`: Zeus → NVML fallback, RAPL, CodeCarbon intensity, analytic FLOPs, SLM-Bench medals.
  - `step0slmbench.ipynb`.
  - Checks: syntax ok; FLOPs sanity (decode 2.39 / 6.68 / 16.68 MFLOP per token); local RAPL not readable
    (Windows).
- **Kaggle:** `step-0-code` re-uploaded from the current local folder (nothing on Kaggle was missing locally);
  notebook **step0slmbench** v1 pushed (T4, internet on).
- **Methodology Architecture v3 (user: "which steps needs to change, make methodology architecture 3"):**
  - Read `Methodology_Architecture_v2.docx` (22 Nov). Since v2, only the SLM-Bench work is new; but v2 described
    clustering as "studied in Steps 0–3" and missed the Step 5 Pi validation.
  - **Steps that change:** 0, 1, 2, 3, 5 and 6. Step 4 stays unchanged by decision.
  - **Figure:** `architecture_v3/draw_architecture_v3.py` → `architecture_v3.png`, from the v2 Pillow script with
    blue "v3:" items. Fixed a missing star glyph in Arial by using a "v3:" prefix.
  - **Document:** `architecture_v3/build_methodology_v3.py` → `../Methodology_Architecture_v3.docx`.
    - v2 text kept; new "What changed in v3" table; "New in v3" bullets in Steps 0–5.
    - Step 6 table: new SLM-Bench row. Contributions table: new "v3" clustering row.
    - Every number checked against the Step 1/2/3/5 clustering reports and Step 0 results.
    - Rendered through Word (5 pages) and checked.
  - **Not done yet:** SLM-Bench is marked "running". Once step0slmbench finishes, set `SLM_DONE` / `SLM` in
    the builder and `SLM_STATUS` in the figure script, then rebuild.
- **step0slmbench v1 results (finished 12:12 IST):**
  - Zeus energy works on the T4 (idle 27.9 W).
  - G2 losses reproduce Step 0 exactly.
  - CodeCarbon puts the run in the Netherlands (Groningen) at 0.254 kg CO2/kWh.
  - RAPL is not readable, so CPU energy is "not measurable", as planned.
  - G3 check: for 3M and 8M, energy/step × steps agrees with power × published time within 3.1 % / 4.1 %. 1M took
    0.935 s/step vs 0.089 published. Diagnosis: `train.bin` was memmapped and read lazily from a cold disk by the
    first model. A measurement artifact, not a result.
- **Fix:** `step0_slm_bench.py` now loads the token stream into RAM before timing and has `--models`, `--workloads`
  and `--tag` options. Notebook v2 re-runs G3 for all 3 models (`--tag g3rerun`). The v1 files are saved in
  `results/slm_bench/`.
- **Another session** ("Step 0 inputs and setup") had written `step0_slm_bench_report.py` (verdicts S1–S5 by the
  plan's rules; `claims.json`, `tables.md`).
  - Kept it and changed it to use the g3rerun files, keeping the v1 S2 result as `S2_v1`.
  - It found that `cpu_name()` returned "85" (the x86 numeric "model" line matched first). Fixed in
    `step0_build_lut.py`; existing Kaggle meta files still say 85.
- **23 Nov 13:20:** notebook step0slmbench v2 still "Queued" on Kaggle. The first watcher exited on the queued
  status by mistake; restarted a watcher that waits for complete / error (up to 3 h). The built-in browser is not
  signed in to Kaggle, so the Active Events panel (stale GPU session) could not be checked.
- **23 Nov 16:28:** step0slmbench v2 still "Queued" after 3 h of watching (since at least 13:19). Not started, so
  no G3 re-run results yet; the SLM-Bench section and Methodology v3 still wait on it. Likely causes: a stale
  interactive GPU session (Active Events) or the weekly GPU quota; needs the user's Kaggle sign-in to check.
- **"Finish without re-run" (user, 23 Nov):** the queued v2 G3 re-run is dropped (still queued on Kaggle; not
  cancelled from here).
  - `step0_slm_bench_report.py`: S2 now marks a model invalid when its measured s/step > 1.5× the published one
    (a post-hoc check, stated as such) → "supported for 3M, 8M; 1M invalid". A numeric CPU name is shown as
    "/proc/cpuinfo model 85 (name not recorded)".
  - Re-ran the report on the v1 files: S1 supported, S2 supported for 3M / 8M with 1M invalid, S3 not testable,
    S4 and S5 supported (runtime).
  - Wrote the SLM-Bench section in `results/STEP0_RESULTS.md` and the verdict table in `step0_slm_bench.md`.
- **Methodology v3 finished (23 Nov):** `architecture_v3/draw_architecture_v3.py` (SLM_STATUS "done"; LUT box shows
  0.065 / 0.14 / 0.24 J per token, Step 6 shows INT8 fastest and k16 2.6–3.3× slower than INT4) and
  `build_methodology_v3.py` (SLM_DONE = True; Step 0 bullet with the SLM-Bench numbers; Step 6 row; the
  "On-device cost" cell now says CPU energy is not measurable on Kaggle). Rebuilt `architecture_v3.png` and
  `Methodology_Architecture_v3.docx`; rendered through Word → PDF (5 pages) and checked; no "running" left for
  SLM-Bench.
