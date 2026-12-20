# Number check of the 9 Dec paper against the v3 result files

Paper: `latest_paper_2026-12-09.pdf` (6 pages, "SAJA: Sensitivity-Aware Joint Weight and KV-Cache Compression…").
Results: `SAJA_paper_files.zip` of 16 Dec, folders 02-06 (v3) and 08 (v1). Plan and classes: `../CLOSEOUT_PLAN.md`, Part 2.
Checked 2026-12-20. Values are 1M / 3M / 8M unless stated.

## The setting the paper is in (read this first)

The paper describes the method **without the k16 / k8 codebook options** (it counts 67 / 129 / 228 options, = v3 "without
k16 / k8"), and its latency-bound scenario **F20_T25 uses the original gcc latency table**. The v3 runs (Steps 1-4) use S = KL,
the **zig cc** table and k16 / k8 as an option family (index: "Steps 1 to 4 of v1 are replaced by v3").
- Storage-budget numbers do not depend on the latency table, so Table II and most of Sections IV-B/C are reproduced by the v3
  `off` run to the printed digits.
- Everything about F20_T25 changes with the zig cc table (Step 2 S8): F20_T25 becomes the same as F20 for 3M and 8M, and SVD
  and block removal are never chosen at any storage or MCU budget (Step 2 M2: "change nothing in all 15 cases").
- With k16 / k8 the PPL at F15 / F12 drops by 0.106 to 9.293 (Step 2 S4). The paper does not report this.

**Result: 11 WRONG, 8 UNSUPPORTED (no result file found in the package), 0 REJECTED; the other 44 rows are OK or OK-v1, several of them only with a qualifier.** The paper does not pass the
rule of the plan yet. Corrected text: `CORRECTED_TEXT.md`.

## Abstract and introduction

| # | Paper | Class | Result file and setting |
|---|---|---|---|
| 1 | Spearman ρ 0.997-0.998 (KL), 0.93-0.96 Hessian | OK | `02/spearman_v3.csv`, without k16 / k8: KL 0.998 / 0.997 / 0.997, Hessian 0.960 / 0.945 / 0.932 |
| 2 | beats best uniform at every storage budget where one fits | OK | `03/baselines.csv` `off`: CI < 0 at F20 and F15 on all models |
| 3 | beats a Hessian-trace allocation at the tightest budgets | OK, needs qualifier | `off` F12: −8.003 / −2.697 / −1.1 against the unrefined Hessian ILP. **With the same refinement** the gap is −3.805 / −2.697 / −1.058 (still significant); with k16 / k8 (`on`) it is within 0.013 at every storage budget and only the MCU budgets keep a clear gap (Step 2 S3) |
| 4 | 6 MiB / 320 KiB: +2.88 → +0.52, sequential +0.28 | OK | `04/mcu.csv`, `rt_off`, 8M: 6.446 first round, 4.085 selected, 3.846 runner-up (FP32 3.564) |
| 5 | C runtime reproduces 38 packed files within 0.001 on a Pi 4 | OK-v1, must say so | v1 Pi runs (`08/step5/pi/validate`), files of the **old score** (relative logit error), not the KL / v3 files. v3: 52 files within 0.0007 with the C runtime on **x86** (Step 4 A3) |
| 6 | 8M exceeds 6 MiB by 1.4× at uniform 8-bit; KV + activations 1,196 KiB with 8-bit cache | UNSUPPORTED | not in the v3 files of the package (likely Step 0 / v1). 8.78 MB uniform-8 file (`06/comparison.csv` U8 8,777,280 B = 1.40× of 6 MiB) supports the 1.4× |
| 7 | 53.4 over 2,048-token streams | OK | `04/long.csv`, 8M dense FP32: 53.44 |
| 8 | 67-228 options per model | OK | 85 − 18 / 155 − 26 / 266 − 38 (`02/STEP1_V3_RESULTS.md`) |
| 9 | eight stories at 0.11-0.14× the Hessian cost | OK (loose) | `02/cheap.csv`: 0.112 / 0.117 / 0.134× |
| 10 | F15: uniform 3-bit +1.27 → +0.24 (7.75M) | OK | `03/baselines.csv` `off`: 4.837 → 3.801. With k16 / k8: 3.694 (+0.130) |
| 11 | F12: 1.1-8.0 points better than Hessian allocation | OK, needs qualifier | see #3 |
| 12 | 3.37 ms per token, 270 KiB arena (7.75M MCU file) | OK-v1, must say so | v1 file (old score), K4/V8 4+60 (`06/recorded_check.json`). The v3 8M MCU file (K4/V4 4+124, KL) has a 306,896 B = 299.7 KiB arena and was **never timed on the Pi** |

## Section III (method)

| # | Paper | Class | Result file and setting |
|---|---|---|---|
| 13 | last 128 positions of an FP32 cache cost at most 0.02 | OK | `04/quality.csv`, FP32 `s0w128`: +0.016 / +0.016 / +0.019 |
| 14 | removing the first block costs up to +250.7 | UNSUPPORTED | Step 1 per-model tables are in `02/details/`; not traced here |
| 15 | 193-513 choices per block | UNSUPPORTED | not traced |
| 16 | keys: static scales from a **per-channel MSE clip search** | WRONG (as a benefit) | Step 3 V2: the clip search is **worse** than absmax on 3M / 8M (CI > 0 in 14 of 18 INT4-key cases, never < 0). Keep the description only if it says it does not help, or switch to absmax |
| 17 | s = 4 sink tokens in every candidate scheme | WRONG (as a benefit) | Step 3 V2: 4 sinks cost +0.020 to +0.036 at 64 tokens, CI > 0 in 24 of 24. The paper's ablation already says "no benefit"; the method text should not present them as part of the design without that |
| 18 | selects the scheme with the lowest calibration PPL | OK (rule), see #31 | Step 3 V4 |

## Section IV-A/B (setup, score)

| # | Paper | Class | Result file and setting |
|---|---|---|---|
| 19 | FP32 PPL 5.575 / 4.197 / 3.564; 256 stories, 54,795 tokens; 512 windows | OK | index; `02/checks.json` K1, K2 |
| 20 | latencies from 354 decode kernels on an x86 CPU | WRONG (which table) | the paper's F20_T25 numbers come from the **gcc** table; v3 uses the **zig cc** table. Say which, and use zig cc (Step 2 S8) |
| 21 | Table I, all 15 rows | OK | `02/spearman_v3.csv`, without k16 / k8 (every cell equal to 3 decimals) |
| 22 | relative logit error 0.981-0.988; Hessian 0.932-0.960 | OK | same file |
| 23 | Fisher 0.97-0.98, block-local 0.96-0.98, weight error 0.93-0.94, Wanda-style 0.85-0.89 | OK | same file, without k16 / k8: 0.975-0.984, 0.965-0.976, 0.929-0.944, 0.849-0.893. With k16 / k8 Fisher is 0.971-0.989 |
| 24 | random scores 0.00 ± 0.13 | UNSUPPORTED | not in the v3 files |
| 25 | 8 stories: ρ ≥ 0.992, agrees with 256 at ρ ≥ 0.993 | OK | `02/cheap.csv`: 0.993 / 0.994 minimum (v3 option set) |
| 26 | whole allocations: 60 budgeted at ρ 0.987-0.994, 15 near-equal F12 at 0.77-0.84, "which is where refinement matters" | WRONG | from the v1 Step 6 Tier 1 pool (relative-logit ILP cost). v3 (KL cost, k16 / k8): budgeted **0.993-0.998**, F12 **0.979-0.996** (`02/fidelity.csv`). The reason given for refinement does not hold in v3 |

## Section IV-C (storage budgets) and Table II

| # | Paper | Class | Result file and setting |
|---|---|---|---|
| 27 | Table II, Uniform / Hessian / ILP / SAJA / +KV columns | OK | `03/baselines.csv` `off` and `05/files.csv` (+KV = PPL from the file with the selected cache), all spot-checked cells equal (e.g. F12: 16.242 / 8.054 / 5.097; +KV 16.278 / 8.259 / 5.247; Hessian 24.245 / 10.751 / 6.154) |
| 28 | 20 %: increase of uniform 4-bit cut by 43-55 %; 15 %: +7.31 / +2.88 / +1.27 → +1.65 / +0.56 / +0.24 | OK | computed from Table II cells |
| 29 | Hessian ILP within 0.11 at 15 % | OK | 1M F15: 7.337 vs 7.227 (−0.110) |
| 30 | F20_T25: prunes heads, removes a block or factorizes MLPs, keeps 8-bit weights; cost of 75 % latency cut **+50.3 / +12.7 / +4.5** | WRONG | gcc table (`05/files.csv` `F20_T25_orig`: 55.92 / 16.95 / 8.03 weights-only). **zig cc table: 6.259 / 4.359 / 3.636, i.e. +0.68 / +0.16 / +0.07**, 3M and 8M identical to F20, no SVD and no dropped block (Step 4 log; Step 2 S8, M2) |
| 31 | KL gives equal or better allocations than relative logit error in 11 of 12 | UNSUPPORTED | v1 `step6kl`; not in the v3 files of the package |
| 32 | F15 top-1 agreement 75 / 84 / 88 %, KL 0.25 / 0.12 / 0.07 vs uniform 56 / 67 / 76 % | UNSUPPORTED | not in the v3 files of the package |
| 33 | "Intervals are about ±2.5 %" (Table II caption) | OK-v1 | v1 Step 6 bootstrap (index: "about ±2.5 % of PPL") |

## Section IV-D (device budgets), Table III

| # | Paper | Class | Result file and setting |
|---|---|---|---|
| 34 | Pi budget: FP32 weights, full 8-bit cache, at most +0.001 | OK | `05/files.csv` rpi3bplus_kv8: +0.0000 / +0.0001 / +0.0006 |
| 35 | first round prunes 17 of 72 heads (+10.0); full 4-bit cache +2.88 | OK | Table III: 13.579 − 3.564 = +10.0; 6.446 − 3.564 = +2.88 |
| 36 | 3M keeps all heads in a 5.60 MiB file (4.271); weight-only model 2,752 B over | OK | `05/runtime.csv` 5,870,272 B; Step 3 finding 7 |
| 37 | 1M 8-bit 4+252: 5.582, full context 5.575 | OK | `04/mcu.csv`, `05/files.csv` |
| 38 | 8M tie 4.0920 vs 4.0941, 58 heads, 3.846 (+0.28) vs 4.085 (+0.52) | OK | Step 3 V4 |
| 39 | sequential returns runner-up, 0.24 better (0.22-0.26) | OK | Step 3 V5: +0.2395 [+0.2213, +0.2572] |
| 40 | beats first-round 4-bit caches by 0.27 / 0.05 / 2.36 | OK | Table III differences |
| 41 | beats Hessian ILP at the same budget by 0.18 (8M) | UNSUPPORTED | not traced in the v3 files |
| 42 | 2,048 tokens: 53.4 with 36 MiB FP32 cache, 4.19 with a 368 KiB INT4 4+124 cache | OK | `04/long.csv` 8M: 37,748,736 B / 53.44; `stream_k4c_o16_v4_s4w124` 376,704 B / 4.190 |
| 43 | **"The packed files match the resource model to the byte"** | WRONG | Step 4 A2: **0 of 42 `.saja` equal a byte model**; the `.sajb` runtime files do (42 of 42) |
| 44 | NumPy decoder agrees with the simulation on 99.4-100 % of greedy tokens | WRONG | Step 4 K7 (v3 files): 99.4-100 % holds for the 25 training-free files (`05/files.csv`), but a distilled file reaches only **98.6 %**, and K7 fails for 2 of 52 files (one on PPL, 0.011). Say which files, or cite the C runtime result instead |
| 45 | Table III all cells | OK (spot-checked) | `04/mcu.csv` `rt_off`; RAM / KV KiB of the 8M rows not recomputed |

## Section IV-E (Raspberry Pi 4), Table IV

All of this section is **v1** (files of the old score, gcc). It is the only Pi evidence for the MCU files and stays valid as v1,
but the paper must say these are not the v3 / KL files (the Table IV caption says so for two rows only).

| # | Paper | Class | Note |
|---|---|---|---|
| 46 | 38 files within 0.001; 8-bit activations ≤ 0.13 % | OK-v1 | `08/step5/pi/validate` |
| 47 | 3.37 ms, 3.5× faster than FP32-weight config, NEON+A8 up to 9.4× scalar | OK-v1 | Table IV: 11.77 / 3.37 = 3.49 |
| 48 | cycles per MAC 0.37-0.42 / 0.42-0.47 / 0.78-0.81; 4-bit 2-18 % slower than 8-bit | OK-v1 | `08/step5/pi/kbench` (not recomputed) |
| 49 | x86 table ranks Pi latency of 18 files at ρ = 0.82, 0.7-3.0× off | OK-v1, **table mismatch** | measured against the **gcc** table. Against the zig cc table (used in v3) this was never computed |
| 50 | MCU arenas 259-285 KiB | OK-v1 | v1 files. v3 MCU arenas: 285.1 / 259.2 / 299.7 KiB (`05/runtime.csv`) |
| 51 | 3.45-3.52 ms over 1,024 tokens | OK-v1 | not recomputed |
| 52 | TFLite full INT8: +22-44 % PPL; 3.8-9.6× lower latency; 4.0-9.8× smaller arena | OK-v1 | `08/step5/tflite`. **Missing:** the 16 Dec R7 run gives a stronger, same-device baseline (llama.cpp, uniform files): see `CORRECTED_TEXT.md` |
| 53 | Table IV, all rows | OK-v1 | v1 Pi files |

## Section IV-F (ablation) and conclusion

| # | Paper | Class | Result file and setting |
|---|---|---|---|
| 54 | refinement never increased held-out PPL, improved 8 of 24 | OK for the paper's setting | Step 2 S2 `repro`: 8 of 24, 0 worse. **With k16 / k8: 5 better, 1 worse (1M F20, +0.004 on unseen windows)** |
| 55 | 5.157 → 5.096 (8M F12) | OK | `03/baselines.csv` `off` |
| 56 | 18.50 → 16.95 (3M F20_T25) | WRONG (table) | gcc table (`F20_T25_orig` 16.947). With zig cc 3M F20_T25 = F20 = 4.359, refinement does not change it |
| 57 | each ILP optimal in ≤ 7.5 s | OK (gcc) | Step 2 S1: ≤ 7.14 s in the paper's setting; zig cc ≤ 1.76 s first solve, ≤ 2.06 s any solve; gcc with k16 / k8 up to 17.6 s |
| 58 | each refinement ≤ 42 s | UNSUPPORTED | not traced |
| 59 | 8-bit cache lossless; per-channel keys cut per-token increase 11-60 %; 128 positions ≤ +0.02, 32 positions +0.56-0.68; sinks no benefit | OK / partly | Step 3 V2 supports lossless 8-bit, per-channel, sinks. 11-60 % and 32-position numbers not traced |
| 60 | **distillation closes 77-92 % of the gap at F12 and F20_T25** | WRONG | Step 4 A6: **31.4-85.9 %**; F12 76.0-85.9 %; 77-92 % only with gcc-table F20_T25 |
| 61 | distillation lowers the 8M MCU file 4.085 → **3.718** | WRONG (digit) | `05/files.csv`: kd 8M esp32s3 **3.716** (3.7155) |
| 62 | conclusion: "+2.88 to +0.52", "38 files on a Pi 4", "4.085 against 3.846" | OK / OK-v1 | as #4, #5, #38 |
| 63 | "four compression families" (contribution 2, Sec. III-B) | WRONG (in v3) | with the zig cc table SVD and block removal are **never selected** (Step 2 M2, 15 of 15). Keep them as options but say they were not used |

## What the paper does not have (v3 results it should report or decide against)

- k16 / k8 options: −0.106 to −9.293 PPL at F15 / F12, replicated on unseen windows (Step 2 S4, S5).
- Unseen-window replication (5,888 windows) for every main comparison.
- KIVI and StreamingLLM baselines at the MCU budget (Step 3 V7): ours better on 3M and 8M; KIVI-4 equal or slightly better on 1M.
- Pi 4 R7 (16 Dec): same-runtime uniform files and llama.cpp Q8_0 / Q4_0. SAJA F15 PPL lower than uniform INT3 by 5.553 / 2.304 /
  1.036 but its file is 17-19 % **larger**; 0.73-0.82× the time of INT3; 2.39-2.71× faster than llama.cpp with INT8
  activations; **Q4_0 has lower PPL than our INT4** by 0.184 / 0.071 / 0.030 with 8-10 % smaller files.
- WikiText-2 (index rows W1-W7): W7 is **rejected** and must not be claimed.
