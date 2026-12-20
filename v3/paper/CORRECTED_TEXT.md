# Corrected text for the 9 Dec paper: full v3 setting (with k16 / k8)

The user chose this setting on 2026-12-20: **S = KL, the zig cc kernel table, k16 / k8 codebooks as an option family, and
refinement over both search paths**. This text is proposed, not applied (the Overleaf source of the 9 Dec PDF is not in the
package). Each item gives the place in `latest_paper_2026-12-09.pdf`, the new text and the result file. Row numbers refer to
`PAPER_NUMBER_CHECK.md` and folder numbers to `SAJA_paper_files.zip`. Values are 1.07M / 3.05M / 7.75M; FP32 PPL is 5.575 /
4.197 / 3.564. The earlier version, with both settings, is in `CORRECTED_TEXT_before_choice.md`.

## 1. Abstract

- "…selects each layer's weight bit-width, retained attention heads, low-rank MLP rank or removal…" → "…selects for each layer
  a weight bit-width or a 16- or 8-entry k-means codebook, the retained attention heads, a low-rank MLP rank or removal…"
- "…against 0.93–0.96 for a Hessian-trace score" → "…against 0.93–0.98 for a Hessian-trace score" *(02/spearman_v3.csv, all
  options: 0.975 / 0.950 / 0.931)*.
- "…beats the best uniform quantization at every storage budget where one fits and a Hessian-trace allocation at the tightest
  budgets." → "…beats the best uniform quantization at every storage budget where one fits. It also beats a Hessian-trace
  allocation at the microcontroller-class budget, and matches it within 0.013 at storage budgets once both are refined."
  *(03/baselines.csv `on`)*
- "…bounded caches reduce the 7.75M model's perplexity increase from +2.88 to +0.52, although a sequential weights-then-cache
  pipeline reaches +0.28 on this model." → "…bounded caches with codebook-compressed MLPs reduce the 7.75M model's perplexity
  increase from +2.88 to +0.27." *(04/mcu.csv `rt_on`: 3.832; first round 6.446)*
- "A static-arena C runtime with NEON low-bit kernels reproduces the simulated perplexity of 38 packed files within 0.001 on a
  Raspberry Pi 4." → "A static-arena C runtime reproduces the simulated perplexity of all 52 packed files within 0.0007. On a
  Raspberry Pi 4 it decodes 2.4–2.7× faster than llama.cpp at the same weight bit-width." *(05/runtime.csv; 06/comparison.csv
  R7c)*

## 2. Introduction, contributions

- Bullet 1: "67–228 options per model" → "85–266 options per model"; "0.11–0.14×" → "0.11–0.13×" *(02/cheap.csv)*.
- Bullet 2: "An exactly solved allocation over four compression families…; at 15% of FP32 storage it reduces the perplexity
  increase of uniform 3-bit quantization from +1.27 to +0.24 (7.75M), and at 12% it is 1.1–8.0 points better than a
  Hessian-trace allocation." →
  "An exactly solved allocation over five option families (bit-width, codebooks, heads, SVD rank, block removal) with exact
  byte models for the runtime file and the KV cache. At 15% of FP32 storage it reduces the perplexity increase of uniform 3-bit
  quantization from +7.31 / +2.88 / +1.27 to +0.67 / +0.27 / +0.13. The codebooks alone lower perplexity by 0.11–9.29 at 15%
  and 12% storage, and the gain replicates on 5,888 unseen windows." *(03/baselines.csv `on`; 03/comparisons.csv S4, S5)*
- Keep "…joint weight–cache selection does not beat a sequential pipeline on our models."
- Bullet 3: "A static-memory C runtime validated on a Raspberry Pi 4 that reproduces the simulated perplexity of 38 packed files
  within 0.001 and decodes a 7.75M microcontroller-class file at 3.37 ms per token in a 270 KiB arena." → "A static-memory C
  runtime that reproduces the simulated perplexity of 52 packed files within 0.0007. On one Cortex-A72 core it decodes a 7.75M
  microcontroller-class file from an earlier allocation at 3.37 ms per token in a 270 KiB arena, and it runs 2.4–2.7× faster
  than llama.cpp." *(05/runtime.csv; 06/recorded_check.json; 06/comparison.csv)*

## 3. Section III (method)

- III-B Options: after the SVD clause, add "a k-means codebook with 16 or 8 shared FP32 values per matrix and 4- or 3-bit
  indices (k16, k8),". Change "67, 129 and 228 (layer, option) pairs" → "85, 155 and 266".
- III-B: the "193–513 choices per block" must be counted again with codebooks (row 15, untraced).
- III-B Greedy refinement: add at the end "The refinement starts from two points, the ILP solutions with and without codebook
  options, and keeps the better result." *(Step 2 S9)*
- III-C Cache format: keep "with static scales calibrated by a per-channel MSE clip search" and add "(the clip search did not
  lower held-out perplexity; Sec. IV-F)". *(04/tables.md V2)*
- III-C Packed file: add "and codebooks" to "bit-packed codes and group scales, SVD factors, physically removed heads and omitted
  blocks". Add: "The size of the exported runtime file equals the byte model of Eq. (3) exactly."
- III-C Distillation: add "Codebook files are not distilled."

## 4. Section IV-A/B (setup, score)

- "latencies come from a table of 354 decode kernels measured on an x86 CPU" → "…a table of decode kernels compiled with zig cc
  and measured on an x86 CPU". *(354 was the count for the gcc table; count again in `08/step0_setup/latency_lut/`.)*
- Add to the evaluation sentence: "and repeated on 5,888 further validation windows not used for any choice".
- **Table I**: the "All" column becomes KL 0.998 / 0.998 / 0.997; Srel 0.990 / 0.990 / 0.978; SH 0.975 / 0.950 / 0.931. Add a
  "Codebook" column (18 / 26 / 38 options): KL 0.996 / 0.998 / 0.980; Srel 0.994 / 0.979 / 0.965; SH 0.969 / 0.920 / 0.886. The
  Quant, SVD, Heads and Drop columns stay. *(02/spearman_v3.csv)*
- Text: "the relative logit error from the same passes 0.981–0.988, and the Hessian score 0.932–0.960" → "0.978–0.990" and
  "0.931–0.975". "A diagonal Fisher score reaches 0.97–0.98, block-local errors 0.96–0.98, a weight-error norm 0.93–0.94, a
  Wanda-style saliency 0.85–0.89" → "0.971–0.989, 0.956–0.973, 0.916–0.961, 0.811–0.885". Add: "On the codebook options alone,
  KL is not significantly better than the relative logit error." *(02/rho_diff_ci.csv)* "random scores 0.00 ± 0.13" is
  untraced.
- 8 stories: "ρ ≥ 0.992 … ρ ≥ 0.993, at 0.11–0.14×" → "ρ ≥ 0.993 … ρ ≥ 0.994, at 0.11–0.13×". *(02/cheap.csv)*
- Whole allocations: "ranks 60 budgeted allocations per model at ρ of 0.987–0.994, but the 15 near-equal allocations of F12
  only at 0.77–0.84, which is where refinement matters." → "ranks the budgeted allocations of each model at ρ of 0.993–0.998
  and the near-equal allocations of F12 at 0.979–0.996." *(02/fidelity.csv)*

## 5. Section IV-C (storage budgets) and Table II

**New Table II** (held-out PPL on the 512 windows. Hessian = Hessian ILP, with the value after the same refinement in brackets.
+KV = PPL from the packed file with the model's selected bounded cache):

| Model | Budget | Uniform | Hessian | ILP | SAJA | +KV |
|---|---|---|---|---|---|---|
| 1.07M | F30 | 5.578 (8b) | 5.578 | 5.578 | 5.578 | 5.585 |
| | F20 | 6.299 (4b) | 5.916 (5.906) | 5.906 | 5.907 | 5.913 |
| | F15 | 12.885 (3b) | 6.242 (6.245) | 6.249 | 6.245 | 6.254 |
| | F12 | – | 7.016 (6.949) | 6.949 | 6.949 | 6.960 |
| 3.05M | F30 | 4.198 (8b) | 4.198 | 4.198 | 4.198 | 4.272 |
| | F20 | 4.512 (4b) | 4.342 (4.328) | 4.328 | 4.328 | 4.402 |
| | F15 | 7.078 (3b) | 4.465 (4.462) | 4.462 | 4.462 | 4.545 |
| | F12 | – | 4.804 (4.753) | 4.753 | 4.753 | 4.849 |
| 7.75M | F30 | 3.564 (8b) | 3.564 | 3.564 | 3.564 | 3.635 |
| | F20 | 3.724 (4b) | 3.632 (3.632) | 3.631 | 3.631 | 3.839 |
| | F15 | 4.837 (3b) | 3.701 (3.699) | 3.694 | 3.694 | 3.906 |
| | F12 | – | 4.095 (3.909) | 3.901 | 3.896 | 4.111 |

*Sources: 03/baselines.csv run `on` (uniform, hessian_ilp, hessian_ilp_refined_both, ilp, ilp_refined_both); +KV from
05/files.csv (training-free F30, clustered `on_F20` / `on_F15` / `on_F12`).*

**Caution about the 7.75M +KV column.** The codebook files use the 7.75M MCU scheme of the codebook run (K4/V8 4+60), not
K4/V4 4+124. Their +KV values at F20 and F15 (3.839 / 3.906) are therefore higher than those of the no-codebook files (3.713 /
3.877), although their weights are better. Say this in the caption, or report +KV with one fixed scheme.

**Text of IV-C:**
"Below 30% of FP32 storage, SAJA significantly beats the best uniform setting wherever one fits (Table II). At 20% it reduces
the increase of uniform 4-bit quantization by 54–58%, and at 15% it reduces that of 3-bit quantization from +7.31, +2.88 and
+1.27 to +0.67, +0.27 and +0.13. At 12%, where no uniform setting fits, it mixes 4-bit weights, codebooks and head pruning.
The codebook options decide these budgets: without them perplexity is higher by 0.98 / 0.30 / 0.11 at 15% and 9.29 / 3.30 /
1.20 at 12% (all intervals below zero; −3.26 / −1.00 / −0.32 on unseen windows with FP16 scales). Before refinement the Hessian
ILP is worse at 12% by 0.07 / 0.05 / 0.20 (significant). With the same refinement it reaches the same allocation for 1.07M and
3.05M and is 0.013 worse for 7.75M. SVD and block removal were never selected at any storage or MCU budget. Under F20_T25 the
latency budget binds only for the 1.07M model (6.259 against 5.907 at F20): the codebook lookup kernel is about three times
slower than the 4-bit kernel, so it is not chosen. For 3.05M and 7.75M, F20_T25 equals F20."
*(03/baselines.csv, 03/comparisons.csv, 03/ablation.csv, 03/latency_sweep.csv; Step 2 M2, M6, S8)*
- Remove "+50.3, +12.7 and +4.5" and the "keeps 8-bit weights" sentence: they come from the gcc table. If you keep them, label
  them "with an earlier gcc-compiled kernel table".
- "The KL score gives equal or better allocations than the relative logit error in 11 of 12 scenarios" and the top-1 and KL
  numbers at F15 (75 / 84 / 88 %) are untraced and come from no-codebook files. Recompute them or remove them.

## 6. Section IV-D (device budgets), Table III

- Table III, 7.75M: replace the "SAJA: K4/V4, 4+124" row with **"SAJA: K4/V8, 4+60, 5 k16 MLPs | 72/72 | 5.99 | 268.9 | 288.4 |
  3.832"**. Replace the "Runner-up" row with **"Without codebooks: K4/V4, 4+124 | 58/72 | 5.95 | 296.3 | 317.8 | 4.085"**.
  *(04/mcu.csv `rt_on` final: 6,277,376 B, KV 275,328 B, RAM 295,296 B; `rt_off`)* The 1.07M and 3.05M rows do not change:
  codebooks change nothing there (Step 3 V6).
- Text, 7.75M: "For the 7.75M model, two schemes tie on the calibration stories (4.0920 against 4.0941); selection picks the one
  with 58 heads, but on held-out data the runner-up with all 72 heads is clearly better (3.846, +0.28, against 4.085, +0.52)." →
  "For the 7.75M model, SAJA keeps all 72 heads with a K4/V8 4+60 cache and k16 codebooks in five MLPs, in a 5.99 MiB file
  (3.832, +0.27). The selection is fragile. The two best schemes differ by only 0.004 in calibration perplexity (not
  significant), and without codebook options the rule picks the worse of two near-tied schemes (4.085 instead of 3.846)."
  *(04/tables.md V4; Step 3 V6)*
- Joint vs sequential: "…for the 7.75M model both sequential pipelines return the runner-up, which is significantly better (0.24
  points lower, interval 0.22–0.26). On our models the joint formulation therefore guarantees feasibility but does not improve
  quality" → "…for the 7.75M model the cache-first pipeline returns the same configuration, and the weights-first pipeline
  returns one that is 0.006 worse (interval 0.004–0.009). Without codebook options, both sequential pipelines are 0.24 better than
  the joint selection, because they avoid the near-tie. On our models the joint formulation guarantees feasibility, but we do not
  claim that it improves quality." *(Step 3 V5)*
- "it beats the first-round 4-bit caches by 0.27, 0.05 and 2.36 points" → "…by 0.27, 0.05 and 2.61 points" (6.446 − 3.832).
  "and the Hessian ILP at the same budget by 0.18 for the 7.75M model" → "and the refined Hessian ILP by 0.11 (7.75M, 4-bit
  cache), and by 2.49 and 3.74 with an 8-bit cache (7.75M and 3.05M)". *(03/baselines.csv `on`, esp32s3_kv4 and kv8)*
- Add: "At this budget our caches beat KIVI and StreamingLLM on the 3.05M and 7.75M models; on the 1.07M model KIVI-4 is equal or
  slightly better." *(04/quality.csv, Step 3 V7)*
- Last sentence: "The packed files match the resource model to the byte, and a NumPy decoder … agrees with the simulation on
  99.4–100% of greedy tokens." → "The exported runtime files equal the byte model to the byte (52 of 52, codebook files
  included). The C runtime reproduces the simulated perplexity of all 52 files within 0.0007 on 256 held-out windows (x86, scalar
  kernels)." *(05/runtime.csv)*

## 7. Section IV-E (Raspberry Pi 4), Table IV

- First sentence, add: "The device runs use files from an earlier allocation (relative logit error, no codebooks, same byte
  model). The KL and codebook files were checked with the same runtime on x86 (Sec. IV-D) but not timed on the device."
- Table IV caption: "MCU rows of the 3.05M and 7.75M models are files of the relative-logit-error allocation" → "All rows are
  files of the relative-logit-error allocation without codebooks."
- "the x86 table ranks the measured latencies of 18 files only at Spearman ρ = 0.82": add "(the earlier gcc-compiled table)".
- New, after the TFLite sentence (16 Dec run, `06/comparison.csv`): "In the same runtime, the F15 files have lower perplexity
  than uniform 3-bit files by 5.55, 2.30 and 1.04, although they are 17–19% larger, and they run in 0.73–0.82 of the time.
  Against llama.cpp (one core, FP32 KV cache), our runtime with 8-bit activations is 2.39–2.71× faster at the same weight
  bit-width. At 8 bits the perplexity is equal, while llama.cpp's Q4_0 has 0.03–0.18 lower perplexity than our INT4, with files
  8–10% smaller." *(These Pi files are also no-codebook files; say so.)*

## 8. Section IV-F (ablation)

- Refinement: "In the 24 first-round scenarios, refinement never increased held-out perplexity and improved it in 8, for example
  from 5.157 to 5.096 (7.75M, F12) and from 18.50 to 16.95 (3.05M, F20 T25); each ILP solves to optimality in at most 7.5 s" →
  "Without codebooks, refinement improved 8 of 24 scenarios and never increased held-out perplexity (e.g. 5.157 to 5.096, 7.75M
  F12). With codebooks and both starting points it improved 5 and slightly increased one (1.07M F20, +0.004 on unseen windows).
  Every ILP (2,280 solves) is proven optimal, the first solve in at most 1.8 s on a 2.0 GHz Xeon." *(Step 2 S1, S2)* "each
  refinement takes at most 42 s" is untraced.
- Cache design: replace "attention sinks gave no benefit on our models" with "the per-channel MSE clip search did not lower
  held-out perplexity, and the four sink tokens cost 0.002–0.036 at equal cache length". *(Step 3 V2)*
- Distillation: "closes 77–92% of the gap to FP32 at F12 and F20 T25 and lowers the 7.75M MCU file from 4.085 to 3.718" →
  "closes 76–86% of the gap to FP32 at F12 and 31–77% at F20 and F20_T25 (no-codebook files; three seeds within 0.6 points at
  F12), and lowers the no-codebook 7.75M MCU file from 4.085 to 3.716. Codebook files were not distilled." *(05/kd.csv,
  05/files.csv)*

## 9. Conclusion

- "The score ranks single options at ρ of 0.997–0.998; the allocation significantly beats uniform quantization wherever it fits
  and a Hessian-trace allocation at the tightest budgets; bounded caches cut the 7.75M model's increase under a 6 MiB/320 KiB
  budget from +2.88 to +0.52; and a static-arena C runtime reproduces the simulated perplexity of 38 files on a Raspberry Pi 4."
  → "The score ranks single options at ρ of 0.997–0.998. The allocation significantly beats uniform quantization wherever it
  fits, and a Hessian-trace allocation at the microcontroller-class budget. Codebooks and bounded caches cut the 7.75M model's
  increase under a 6 MiB/320 KiB budget from +2.88 to +0.27. A static-arena C runtime reproduces the simulated perplexity of all
  52 files, and runs 2.4–2.7× faster than llama.cpp on a Cortex-A72 core."
- "…for the 7.75M model the calibration set did not separate two near-tied cache schemes (4.085 against 3.846 held-out)" → "…the
  calibration set does not reliably separate near-tied cache schemes (without codebooks it picked a scheme 0.24 worse for the
  7.75M model)".
- "several final files were not measured on the device" → "the KL and codebook files were not timed on the device".

## 10. Numbers that still need a source (trace them on the PC or remove them)

1,196 KiB (introduction), +250.7 (III-A), choices per block (III-B), the kernel count of the zig cc table, random 0.00 ± 0.13,
11 of 12, top-1 75 / 84 / 88 %, refinement ≤ 42 s, per-channel 11–60 %, 32 positions +0.56–0.68.

## 11. What only a Pi can add

Timings for the codebook 7.75M MCU file (6,277,376 B; 276,864 B arena on x86) and the other KL files. Until then Sec. IV-E stays
a v1 result with the provenance sentence above. See `../PI_DEPENDENCIES.md`.
