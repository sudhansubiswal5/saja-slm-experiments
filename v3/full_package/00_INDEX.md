# SAJA paper files: index

Made on 16 December 2026. Start here, then open the files of the section you are writing.

## 1. How to use this package

- **For a chat or a project that does not accept a zip:** unzip it and upload this index, the `*_PLAN.md` files, the `*_RESULTS.md` files and the CSV files of folders 02 to 07. The `details/` folders are only needed to trace a single number.
- **Order of trust:** folders 02 to 07 (v3 runs and WikiText-2) come first. Folder 08 (v1, `Llm_evaluation`) is older. Use v1 for Step 0, the v1 Raspberry Pi runs and the history. Steps 1 to 4 of v1 are replaced by v3.
- **Verdict words:** *supported* = the claim passed the rule written before the run. *Corrected* = use the measured wording or numbers, not the old text. *Rejected* = do not claim it. *Descriptive* = numbers only, no pass rule.
- **Do not mix settings.** v1 uses the old score (relative logit error), v3 uses KL. Latency tables differ by compiler (gcc or zig cc). Say which one a number comes from.

## 2. Claims, verdicts and where the numbers are

PPL triples are for 1M / 3M / 8M. FP32 held-out PPL on TinyStories: 5.575 / 4.197 / 3.564.

| Paper topic | Claim | Verdict | Result to use | File |
|---|---|---|---|---|
| Setup | Models, data, budgets, latency table | - | Step 0 was not run again in v3 | `08_v1_Llm_evaluation/step0_setup/STEP0_RESULTS.md` |
| Efficiency (SLM-Bench) | Energy per generated token on a T4 grows with model size | Supported | 0.064-0.067 / 0.138-0.143 / 0.234-0.240 J. Not edge energy | `08_v1_Llm_evaluation/step0_setup/slm_bench/claims.json` |
| Sensitivity score (N1) | C1: k16 is never better than INT4 | Supported | MLP difference at most 0.005 PPL | `02_step1_sensitivity/cluster_pairs.csv` |
| | C2: k8 beats INT3 in the MLP and the head, loses in attention on 3M and 8M | Supported | see plan | `02_step1_sensitivity/cluster_pairs.csv` |
| | C3: KL ranks options better than the other scores | Supported | rho 0.998 / 0.998 / 0.997 | `02_step1_sensitivity/spearman_v3.csv` |
| | C4: KL predicts the k16 / k8 options | Supported | rho 0.996 / 0.998 / 0.980. Not significantly better than the old score on these rows | `02_step1_sensitivity/spearman_v3.csv` |
| | C5: summed score ranks whole allocations | Corrected | budgeted 0.993 / 0.998 / 0.996, F12 0.979 / 0.996 / 0.986 | `02_step1_sensitivity/fidelity.csv` |
| | C6: 8 calibration stories are enough | Supported | rho 0.996 / 0.996 / 0.993. The full 256-story score costs 1.1 / 1.9 / 3.3 times the Hessian time | `02_step1_sensitivity/cheap.csv` |
| Allocation (N2) | S1: solved exactly in at most 7.5 s | Corrected | all optimal. Largest first solve 11.0 s (gcc table), 1.76 s with zig cc | `03_step2_allocation/solves.csv` |
| | S2: refinement improves 8 of 24, never worse | Corrected | 5 improve, 1 is slightly worse (1M F20) | `03_step2_allocation/STEP2_V3_RESULTS.md` |
| | S3: baselines | Descriptive | Hessian ILP within 0.013 PPL at storage and latency budgets, clearly worse in 3 microcontroller cases | `03_step2_allocation/baselines.csv` |
| | S4: k16 / k8 lower PPL at F15 and F12 | Supported | -0.106 to -9.293 | `03_step2_allocation/comparisons.csv` |
| | S5: the gain holds on unseen windows | Corrected | F12, fp16 scales: -3.263 / -0.999 / -0.319 | `03_step2_allocation/comparisons.csv` |
| | S6: the fp16 gain disappears at 8M F15 | Corrected | smaller, but it does not disappear: -0.008 on the unseen windows | `03_step2_allocation/comparisons.csv` |
| | S7: no gain at device budgets because RAM binds | Corrected | one small gain (8M, INT4 cache, -0.007). Nothing binds on the Pi budget | `03_step2_allocation/comparisons.csv` |
| | S8: no gain with the zig cc latency table | Supported | same allocations | `03_step2_allocation/comparisons.csv` |
| | S9: with both search paths clustering is never worse | Supported | 96 cases | `03_step2_allocation/comparisons.csv` |
| | M2 ablation, M3 scale-up, M6 latency sweep | Measured | M3: 108 of 108 solves optimal | `03_step2_allocation/ablation.csv`, `scaleup.csv`, `latency_sweep.csv` |
| KV cache (N3) | V1, V3: cache format and exact byte model | Supported | packed cache equals the simulation and the byte formula | `04_step3_kv_cache/checks.json` |
| | V2: design choices | Descriptive | per-channel keys, INT8 values and outlier channels help. Clip search and the 4 sinks do not | `04_step3_kv_cache/comparisons.csv` |
| | V4: calibration PPL picks the best scheme | Corrected | fails for 8M without k16 / k8: 0.240 PPL worse | `04_step3_kv_cache/comparisons.csv` |
| | V5: sequential is never worse than joint | Corrected | same on 1M and 3M. 8M with k16 / k8: weights-first is 0.006 worse. **Do not claim that joint is better** | `04_step3_kv_cache/comparisons.csv` |
| | V6: effect of clustering at the microcontroller budget | Corrected | 8M -0.0134 at the same scheme, 6,277,376 B, fits 6 MiB | `04_step3_kv_cache/mcu.csv` |
| | V7: KIVI and StreamingLLM | Descriptive | ours better on 3M and 8M, KIVI-4 equal or slightly better on 1M | `04_step3_kv_cache/quality.csv` |
| Packed files | A1: one packed file holds everything | Corrected | decoder check K7 fails for 2 of 52 files | `05_step4_packed_files/verdicts.json` |
| | A2: `.saja` size equals the resource model | Corrected | 0 of 42 equal. The `.sajb` file does, 42 of 42 | `05_step4_packed_files/sizes.csv` |
| | A3: `.sajb` export with memory plan | Supported | 52 of 52 files, PPL within 0.0007. C runtime on x86, not on the Pi | `05_step4_packed_files/runtime.csv` |
| | A4, A5, A7 | see file | file bookkeeping | `05_step4_packed_files/verdicts.json` |
| | A6: distillation closes 77-92 % of the gap | Corrected | 31.5-85.9 % on the 512 windows | `05_step4_packed_files/kd.csv` |
| Raspberry Pi 4 (N4) | R7a: lower PPL than uniform INT3 at the same or smaller size | Corrected | PPL lower by 5.553 / 2.304 / 1.036, but the files are 17-19 % **larger** | `06_step5_raspberry_pi/comparison.csv` |
| | R7b: not slower than uniform INT3 | Supported | time ratio 0.73-0.82 | `06_step5_raspberry_pi/comparison.csv` |
| | R7c: not slower than llama.cpp | Supported | 2.39-2.71 times faster with 8-bit activations, one core, 1-8M models | `06_step5_raspberry_pi/comparison.csv` |
| | R7d: PPL against llama.cpp | Descriptive | INT8 equal. **Q4_0 is better** than our INT4 by 0.184 / 0.071 / 0.030, with files 8-10 % smaller | `06_step5_raspberry_pi/comparison.csv` |
| | v1: 8M microcontroller-budget file, 3.37 ms/token, 270 KiB arena | Measured | v1 file (old score) on the Pi 4 | `06_step5_raspberry_pi/recorded_check.json` |
| Second dataset (R1) | W1: lower PPL than uniform on WikiText-2 | Corrected | 11 of 12 cases | `07_wikitext2/comparisons.csv` |
| | W2: lower KL than uniform | Supported | 12 of 12 | `07_wikitext2/comparisons.csv` |
| | W3, W4: clustering and distillation help at F15 and F12 | Supported | 6 of 6 each. Distillation hurts at 8M F20 by 1.46 PPL | `07_wikitext2/comparisons.csv` |
| | W5: cost of the bounded cache | Descriptive | at most 0.1 % on 1M, 0.5-3.5 % on 3M and 8M, about 11 % on the 8M clustered files | `07_wikitext2/w5_kv.csv` |
| Other calibration text (M7) | W6: the score works with other text | Supported | rho 0.962 / 0.924 / 0.912 | `07_wikitext2/verdicts.json` |
| | W7: WikiText-2 calibration still beats uniform on TinyStories | **Rejected** | 5 of 6. 1M F20: 6.502 against 6.299 | `07_wikitext2/verdicts.json` |

## 3. What the paper must say

- **Datasets:** all models are trained on TinyStories. On WikiText-2 the 1M FP32 model (PPL 402.5) is worse than a unigram model (303.4), so only its KL result counts. FP32 PPL is also high for 3M (253.6) and 8M (189.6).
- **Step 4 checks:** K6 and K7 failed by the rules written before the run. K6: 1 of 28,800 distillation windows overlaps the held-out windows. K7: 2 of 52 files differ more than allowed between the NumPy decoder and the simulation. Step 4 has no written summary yet.
- **Devices:** all edge timings are from a Raspberry Pi 4. The ESP32-S3 is only a memory budget: no board was used, so there is no ESP32 speed or energy result.
- **Not measured:** energy on the Pi (no power meter), a real microcontroller, public checkpoints (stories15M / 42M / 110M), GPTQ and AWQ, WikiText-2 on the Pi.
- **Old text:** the v3 method document and the paper drafts in folder 01 were written before these corrections. Where they differ from section 2, section 2 is right.

## 4. Names

| Name | Meaning |
|---|---|
| F30, F20, F15, F12 | storage budget in % of the FP32 size |
| F20_T25 | F20 plus a latency budget |
| esp32s3, rpi3bplus | memory budget configurations, not devices that were run |
| off / on | without / with k-means options k16 and k8 |
| tf / kd | training-free / distilled |
| `n3_k4v8_s4w60` | KV cache: INT4 keys, INT8 values, 4 sinks, 60-token window |

## 5. Files

### 01_paper_and_method

| File | What it is |
|---|---|
| `Literature_Review_final.xlsx` | Literature review table |
| `Methodology_Architecture_v3.docx` | v3 method text. **Its numbers are not corrected yet**: use section 2 of this index |
| `Reviewer_Comments_Risk_Sheet.md` | Expected reviewer comments (R1-R9, M1-...) that the v3 steps answer |
| `architecture_v3.png` | Architecture figure of the v3 text |
| `draft_6page_v1/03_final_validation.md` | v1: number check of the early draft against the result files |
| `draft_6page_v1/SAJA_overleaf_project.zip` | v1: 6-page IEEE draft as an Overleaf project |
| `draft_7page_v2/PAGE_FIT_GUIDE.md` | What to cut or add to reach 7 pages |
| `draft_7page_v2/main.tex` | 7-page IEEE draft, version 2 (LaTeX) |
| `draft_7page_v2/references.bib` | References of that draft |
| `draft_long/PHASE1_2_BLUEPRINT.md` | Approved blueprint of the long draft |
| `draft_long/SAJA_overleaf.zip` | Long journal draft as an Overleaf project, with 8 PDF figures |
| `latest_paper_2026-12-09.pdf` | Latest compiled paper draft, older than the WikiText-2 and Step 5 v3 results |
| `project_context_2026-12-09.md` | Short project overview of 9 December. **Its status section is out of date** for Steps 4 and 5 and WikiText-2 |

### 02_step1_sensitivity

| File | What it is |
|---|---|
| `STEP1_LOG.md` | Step 1 v3: work log |
| `STEP1_V3_PLAN.md` | Step 1 v3: plan, checks, claims with pass rules, and verdicts |
| `STEP1_V3_RESULTS.md` | Summary with the proposed corrected text |
| `STEP1_V3_RUN_REPORT.md` | Full tables |
| `cheap.csv` | C6: number of calibration stories and time |
| `checks.json` | Checks K1-K6 |
| `cluster_pairs.csv` | C1, C2: k16 / k8 against INT4 / INT3, with intervals |
| `component_means.csv` | C1, C2: means per component |
| `fidelity.csv` | C5: summed score against PPL of whole allocations |
| `rho_diff_ci.csv` | C3: intervals of the differences between scores |
| `spearman_v3.csv` | C3, C4: rank correlation of each score with the PPL change |
| `verdicts.json` | C1-C6 values |
| `details/` (46 files) | Step 1 per-model tables (every option, its scores and PPL change) and run logs |

### 03_step2_allocation

| File | What it is |
|---|---|
| `STEP2_LOG.md` | Step 2 v3: work log |
| `STEP2_V3_PLAN.md` | Step 2 v3: plan, checks, claims with pass rules, and verdicts |
| `STEP2_V3_RESULTS.md` | Summary with the proposed corrected text |
| `STEP2_V3_RUN_REPORT.md` | Full tables |
| `ablation.csv` | M2: ablation of the option families |
| `audit_output.txt` | Independent audit (4 borderline intervals, no error) |
| `baselines.csv` | S3: uniform, unrefined ILP and Hessian ILP against SAJA |
| `checks.json` | Checks K1-K7 |
| `comparisons.csv` | S4-S9: with against without k16 / k8, with intervals |
| `latency_sweep.csv` | M6: latency budget sweep (Pareto curve) |
| `scaleup.csv` | M3: ILP solve time when the problem grows |
| `scaleup_second_session.csv` | M3: the same on a second CPU |
| `solves.csv` | S1: every ILP solve, time and status |
| `tables.md` | Short tables |
| `verdicts.json` | S1-S9 values |
| `details/` (165 files) | Step 2 allocations per model and scenario (which option each layer gets). `on` / `off` = with / without k16 and k8, `16` = fp16 scales, `gcc` = gcc latency table |

### 04_step3_kv_cache

| File | What it is |
|---|---|
| `STEP3_LOG.md` | Step 3 v3: work log |
| `STEP3_V3_PLAN.md` | Step 3 v3: plan, checks, claims with pass rules, and verdicts |
| `STEP3_V3_RESULTS.md` | Summary with the proposed corrected text |
| `STEP3_V3_RUN_REPORT.md` | Full tables |
| `audit_output.txt` | Independent audit (1 borderline interval, no error) |
| `checks.json` | Checks K1-K9 |
| `comparisons.csv` | V2, V4-V7: differences with intervals |
| `long.csv` | Long generation (2,048 tokens) |
| `mcu.csv` | V4-V6: allocations at the microcontroller budget |
| `quality.csv` | V2, V7: PPL of every cache scheme, KIVI and StreamingLLM included |
| `tables.md` | Short tables |
| `verdicts.json` | V1-V7 values |
| `details/` (206 files) | Step 3 records per model and cache scheme, and run logs |

### 05_step4_packed_files

| File | What it is |
|---|---|
| `STEP4_LOG.md` | Step 4 v3: work log |
| `STEP4_V3_PLAN.md` | Step 4 v3: plan, checks, claims with pass rules |
| `STEP4_V3_RUN_REPORT.md` | Full tables. No written summary exists yet |
| `audit_output.txt` | Independent audit (0 errors) |
| `checks.json` | Checks K1-K10. **K6 and K7 fail by their rules** |
| `comparisons.csv` | A6: differences with intervals |
| `diag/diag.log` | Log of the diagnostic |
| `diag/diag_k6.json` | Where the one overlapping distillation window is |
| `diag/diag_k7.json` | Diagnostic of the two K7 differences |
| `files.csv` | Size and PPL of every file |
| `kd.csv` | A6: distillation, 3 seeds |
| `published.json` | A4: the 74 published files |
| `recorded_check.md` | Check of the earlier recorded files |
| `rt.json` | A3: raw C runtime output |
| `runtime.csv` | A3: C runtime on x86 against the simulation |
| `sizes.csv` | A2, A3: file sizes against the byte models |
| `verdicts.json` | A1-A7 values. Verdicts are only here, not in the plan |
| `details/` (62 files) | Step 4 run logs |

### 06_step5_raspberry_pi

| File | What it is |
|---|---|
| `STEP5_LOG.md` | Step 5 v3 (R7): work log |
| `STEP5_V3_PLAN.md` | Step 5 v3 (R7): plan, checks, claims with pass rules, and verdicts |
| `audit_output.txt` | Independent audit (194 checks, 0 problems) |
| `bench.json` | Every timed run on the Pi (speed, temperature, throttle flags, memory) |
| `comparison.csv` | R7: size, PPL and ms/token of SAJA, uniform and llama.cpp files on the Pi 4 |
| `convert.json` | llama.cpp conversion and tensor types |
| `llamacpp_tied.patch` | The change made to the llama.cpp converter for the tied embedding |
| `ppl.json` | PPL of every file on the Pi |
| `recorded_check.json` | The numbers of the v1 Pi runs, read again from their files |
| `run.log` | Run log of the Pi |
| `verdicts.json` | R7a-R7d and K1-K7 values |

### 07_wikitext2

| File | What it is |
|---|---|
| `WIKITEXT2_LOG.md` | WikiText-2: work log |
| `WIKITEXT2_PLAN.md` | WikiText-2: plan, checks, claims with pass rules, and verdicts |
| `audit_output.txt` | Independent audit (1,845 checks, one borderline interval) |
| `comparisons.csv` | W1-W4: differences with window and article intervals |
| `files.csv` | PPL, KL and top-1 agreement of all 52 files on both datasets |
| `verdicts.json` | W1-W7 and C1-C6 values |
| `w5_kv.csv` | W5: cost of the KV cache |
| `details/` (28 files) | WikiText-2 raw records of Parts A and B and run logs |

### 08_v1_Llm_evaluation

| File | What it is |
|---|---|
| `README.md` | v1: overview of the experiments |
| `step0_setup/CLUSTERING_EXPERIMENTS.md` | Step 0 (still current): its tests |
| `step0_setup/CLUSTERING_PLAN.md` | Step 0 (still current): plan of the whole-model clustering study |
| `step0_setup/STEP0_LOG.md` | Step 0 (still current): work log |
| `step0_setup/STEP0_RESULTS.md` | Step 0 (still current): models, training, data, budgets, latency table |
| `step0_setup/device_budgets.json` | Step 0 (still current): the Raspberry Pi and ESP32-S3 budgets |
| `step0_setup/step0_slm_bench.md` | Step 0 (still current): plan of the SLM-Bench efficiency metrics (added in v3) |
| `step1/STEP1_LOG.md` | v1, replaced by the v3 run: work log |
| `step1/STEP1_REPORT.md` | v1, replaced by the v3 run: tables |
| `step1/STEP1_RESULTS.md` | v1, replaced by the v3 run: summary |
| `step1/spearman.csv` | v1, replaced by the v3 run: tables |
| `step2/STEP2_LOG.md` | v1, replaced by the v3 run: work log |
| `step2/STEP2_REPORT.md` | v1, replaced by the v3 run: tables |
| `step2/STEP2_RESULTS.md` | v1, replaced by the v3 run: summary |
| `step2/summary.csv` | v1, replaced by the v3 run: tables |
| `step3/STEP3_LOG.md` | v1, replaced by the v3 run: work log |
| `step3/STEP3_REPORT.md` | v1, replaced by the v3 run: tables |
| `step3/STEP3_RESULTS.md` | v1, replaced by the v3 run: summary |
| `step3/summary.csv` | v1, replaced by the v3 run: tables |
| `step4/STEP4_REPORT.md` | v1, replaced by the v3 run: tables |
| `step4/STEP4_RESULTS.md` | v1, replaced by the v3 run: summary |
| `step4/summary.csv` | v1, replaced by the v3 run: tables |
| `step5/STEP5_LOG.md` | v1: work log |
| `step5/STEP5_REPORT.md` | v1: tables |
| `step5/summary.csv` | v1: tables |
| `step6/STEP6KL_REPORT.md` | v1 Step 6 repeated with the KL score |
| `step6/STEP6_LOG.md` | v1 Step 6: work log of the reviewer experiments |
| `step6/STEP6_REPORT.md` | v1 Step 6: proxies, whole allocations, Hessian ILP, joint against sequential, intervals (old score) |
| `step6/ci.csv` | v1 Step 6: PPL with intervals |
| `step6/ci_kl.csv` | v1 Step 6 with KL: PPL with intervals |
| `step6/paired.csv` | v1 Step 6: paired tests |
| `step6/proxies_spearman.csv` | v1 Step 6: score comparison |
| `step0_setup/clustering/` (4 files) | Step 0: k16 / k8 on whole models |
| `step0_setup/figures/` (16 files) | Step 0 figures (model, training, storage, latency, clustering) |
| `step0_setup/latency_lut/` (12 files) | Step 0: latency table and its repeats (x86 CPU, not the Pi) |
| `step0_setup/models/` (9 files) | Step 0: training curves and model summaries |
| `step0_setup/reports/` (3 files) | Step 0: training summary and budget check |
| `step0_setup/slm_bench/` (8 files) | Step 0 v3: energy, CO2, FLOPs and runtime |
| `step1/clustering/` (9 files) | v1, replaced by the v3 run: k16 / k8 clustering results |
| `step2/clustering/` (12 files) | v1, replaced by the v3 run: k16 / k8 clustering results |
| `step2/clustering_validation/` (4 files) | v1, replaced by the v3 run: validation of the clustering gain |
| `step3/clustering/` (5 files) | v1, replaced by the v3 run: k16 / k8 clustering results |
| `step5/clustering/` (10 files) | v1: k16 / k8 clustering results |
| `step5/pi/` (26 files) | v1 Pi 4 measurements: speed, memory, PPL, kernels, temperature. Source of the 3.37 ms/token and 270 KiB numbers |
| `step5/tflite/` (6 files) | v1: TFLite baseline files |
| `step6/pi/` (7 files) | v1 Step 6: check of the changed files on the Pi 4 |

## 6. Left out on purpose

- Model weights, packed model files and token files (several hundred MB), and the code. They stay in `Desktop\llm_compression` and `Desktop\Llm_evaluation`.
- Per-window NLL arrays (`.npz` and `results/pi/ppl`), from which the intervals were computed. The intervals themselves are in the CSV files.
- Repeats of older runs used only as checks (`repro`, `pubS`, `reeval_step0_rest`).
- The PDFs of the cited papers. They are in `Desktop\Llm_evaluation`.
- Address, login and access notes of the Raspberry Pi: masked or removed in the copied logs. The original logs are unchanged.
