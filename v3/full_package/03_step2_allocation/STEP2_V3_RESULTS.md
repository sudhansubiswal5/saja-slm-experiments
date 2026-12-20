# Step 2 (v3): results of the full run

**Run:** Kaggle kernel `sudhansubiswal5/step2v3` **v2** (T4 x2), 2026-11-25, 01:10–03:25 IST. All 18 tasks exited 0.
Main tasks 6,660 s; about 2.25 GPU hours in total, including the smoke test. CPU of the session: Intel Xeon @ 2.00 GHz,
4 vCPU (all solver times below, unless stated).

**Plan and pass rules:** `../../STEP2_V3_PLAN.md` (written before the code). **Log:** `../../STEP2_LOG.md`.
**Code:** `../../step2_v3.py`, byte-identical to the code that ran. **Audit:** `audit_output.txt`.

**Settings:** S = KL, heads ordered by KL, k16 / k8 options, refinement over both search paths, zig cc LUT (`on`); the
same without k16 / k8 (`off`); both again with fp16 group scales (`off16`, `on16`) and with the gcc LUT for the
latency-bound scenarios (`off_gcc`, `on_gcc`). "512" = Step 1's held-out windows; "unseen" = 5,888 other windows of
`val.bin`. Neither set is used for selection.

## Checks: all pass

| Check | Result |
|---|---|
| K1 `repro` = Step 6 KL run | 72 of 72 rows: same allocations, max \|ΔPPL\| 7.8e-6 |
| K2 storage model | asserts pass with scale bytes 4 and 2, on all models |
| K3 codebooks | 0 index mismatches (k16 and k8, all models) |
| K4 base PPL = Step 1 v3 | \|Δ\| ≤ 1.4e-7 |
| K5 budgets | 607 allocations, none over F, S or T |
| K6 second window set | 5,888 windows, 0 repeats of the 512 |
| K7 solver | 2,280 solves in the seven runs, all proven optimal |

**Independent audit** (`audit_step2v3.py`, own byte formulas, no shared code): no errors.
- 607 PPLs and 466 unseen-window PPLs recomputed from the stored window NLLs;
- 607 allocations re-added from their option names and checked against every budget;
- 216 comparisons recomputed, 72 `repro` rows compared with the original Step 6 files;
- 343 checks that no recorded allocation of the same space has a smaller summed S than the ILP;
- 252 ablation allocations and 156 sweep points checked (bytes, budgets, families); the ablation's "all" equals the main
  run in 15 of 15 cases.

The audit's only flags are 4 intervals that touch 0 (two cases, each listed for both paths and path A). With 10,000
draws and three seeds, the two cases stay on their recorded side: 8M fp16 MCU kv4 includes 0 (+0.004 [−0.000, +0.008])
and 8M fp16 F20_T25 is just below 0 (−0.0036, upper end −0.0000 to −0.0002). **Neither should be used as evidence.**

## Verdicts

| # | Claim (v3 text) | Verdict | Measured |
|---|---|---|---|
| S1 | Solved exactly, ≤ 7.5 s | **Corrected** | All solves optimal. First solves: `repro` (the text's setting) ≤ **7.14 s**; v3 setting (zig cc LUT, `on`) ≤ **1.76 s**, any solve ≤ 2.06 s; gcc LUT with k16 / k8 (8M F20_T25) **11.0 s**, and 17.6 s for one re-solve inside the refinement. |
| S2 | Refinement improved 8 of 24, never worse | **Corrected for the v3 setting** | `repro`: **8 of 24, 0 worse**, all 8 significant (the text is reproduced). With k16 / k8 (`on`): 5 better (2 significant), 1 worse on 512 (1M F20 +0.001, n.s.). On unseen windows: 5 better, all significant, and **1 worse: 1M F20 +0.004 [+0.002, +0.006]**. With fp16 scales (`on16`): 6 better and **4 worse** on 512, of which 3M F15 +0.0065 and 8M F15 +0.0033 are significant. |
| S3 | Baselines: uniform, ILP, Hessian ILP | descriptive | Hessian ILP now run with k16 / k8 as well. After the same refinement it is within 0.013 PPL of ours at every storage budget. On the MCU budgets ours is better for 3M kv8 (−3.740), 8M kv8 (−2.487) and 8M kv4 (−0.107), and equal for 3M kv4 and 1M (ours minus Hessian). Before refinement the storage gaps are larger, up to −0.199 (8M F12). |
| S4 | k16 / k8 gain at F15 / F12, −0.106 to −9.301 | **Supported** | CI < 0 in all 6 cases; range **−0.106 to −9.293** (both ends within 1 %). F15: −0.982 / −0.296 / −0.106; F12: −9.293 / −3.302 / −1.200. |
| S5 | Replicates on unseen windows, fp16 F12: −3.27 / −1.00 / −0.36 | **Corrected (8M number)** | −3.263 / −0.999 / **−0.319**, all CI < 0. 8M is 11.5 % below the text (limit 10 %); 1M and 3M are within 0.3 %. |
| S6 | fp16 gain is smaller and disappears at 8M F15 | **Corrected** | Smaller at F15 on all models and both sets. At 8M F15 it is −0.005 [−0.011, +0.002] on the 512 windows but **−0.008 [−0.010, −0.006] on the unseen windows**: small, not gone. |
| S7 | No gain on the Pi and MCU budgets, where RAM binds | **Corrected** | 17 of 18 cases: same allocation or no significant change. One gain: **8M MCU kv4, fp32 scales, −0.007 [−0.012, −0.002]** (unseen −0.010 [−0.012, −0.008]), from one k16 MLP. On the Pi budget nothing binds (storage ≤ 92 %, RAM ≤ 48 %); on the MCU budgets of 3M and 8M **both** storage and RAM are at 96 % or more; 1M fits in FP32. |
| S8 | zig cc: no gain at F20_T25; the gcc gains came from gcc's slow INT4 kernel | **Supported** | zig cc: identical allocations on all models. gcc: 0 (1M), −2.366 [−2.540, −2.187] (3M), −1.419 [−1.496, −1.343] (8M). With fp16 scales, zig cc, 8M: −0.004, borderline (see the audit note). |
| S9 | Both search paths remove the 8M loss; then clustering is never worse | **Supported** | 96 cases (8 scenarios × 2 scale widths × 3 models × 2 window sets): no CI above 0 with both paths. Path A alone has one, 8M F20_T25 on the unseen windows (+0.002 [+0.001, +0.003]). **The +0.47 8M MCU kv4 loss of the earlier run does not occur with KL.** The nearest case to a loss is 8M fp16 MCU kv4 (+0.004, CI includes 0; unseen −0.001). |

**Two lessons for the text:** (1) numbers measured under the old score or an earlier LUT must say so: S5, S7 and the
8M loss of S9 all changed with S = KL. (2) The refinement claim depends on which windows and which option space are
meant.

## What else was measured

- **M2 (option families), at F20, F15, F12, MCU kv8 and MCU kv4:**
  - Storage budgets: k16 / k8 decide. Without them PPL is worse by 0.082 / 0.982 / 9.293 (1M, F20 / F15 / F12),
    0.031 / 0.296 / 3.302 (3M) and 0.005 / 0.106 / 1.200 (8M). Bits alone cannot meet F12 on any model.
  - MCU budgets: head pruning decides. Without it, 3M kv8 is 145.4 and 8M kv4 is 110.5, 8M kv8 is 3,363 PPL; bits alone
    cannot meet 3M kv8, 8M kv8 or 8M kv4.
  - **SVD and block drop change nothing in all 15 cases** (identical allocations). They are used only in the sweep, at
    T ≤ 12.5 % (zig cc) or T ≤ 35 % (gcc), where PPL is already far from FP32.
  - Not covered: latency-bound scenarios.
- **M3 (ILP scale-up):** all 108 synthetic problems optimal. Up to 64 layers × 250 options (15,892 variables) solves in
  ≤ 4.4 s in the AMD EPYC session and ≤ 7.0 s in the Intel Xeon session, except 64 layers × 200 options with storage
  + latency (up to 13.8 s and 21.9 s). Times depend on the CPU by about 1.6×. Synthetic copies of the 8M tables, not a larger
  model.
- **M6 (latency sweep):** with the zig cc LUT, 3M and 8M lose nothing down to T = 25 % (1M loses 0.27 PPL there); below it PPL rises
  quickly
  (T = 20 %: 8.6 / 5.3 / 3.8; T = 10 %: 130 / 44 / 16). k16 / k8 give no gain at any T ≤ 25 % (no clustered option is
  ever chosen there), because the zig cc lookup kernel is about 3× slower than INT4. With the gcc LUT they give large
  gains (up to −16.4 at 1M T = 35 %), which come from gcc's slow INT4 kernel. This sweep fills the "latency results look
  broken" comment (M6): at T = 25 % with zig cc the 8M PPL is 3.64, against 7.80 (gcc).

## Corrected text (proposed, not applied)

- Solved exactly with SCIP in OR-Tools; **every solve proven optimal (2,280 in the run), in ≤ 2.1 s with the zig cc
  LUT (Intel Xeon 2.0 GHz); with the gcc LUT ≤ 7.1 s without k16 / k8 and ≤ 17.6 s with them**.
- Greedy refinement with per-layer α-corrected costs on calibration perplexity; **without k16 / k8 it improved 8 of 24
  scenarios and never worsened held-out perplexity. With k16 / k8 and both search paths it improves 5 of 24 and worsens
  one (1M F20, +0.004 on unseen windows); with fp16 scales 4 of 24 worsen by up to 0.007 (test windows)**.
- Baselines: best uniform setting, ILP without refinement, Hessian-trace ILP, **run with k16 / k8 as well: after the
  same refinement the Hessian ILP is within 0.013 PPL of ours at every storage budget; on the MCU budgets it is
  0.1–3.7 PPL worse for 3M kv8, 8M kv8 and 8M kv4, and equal for 3M kv4**.
- New in v3: with k16 / k8 options the ILP lowers held-out perplexity at F15 and F12 on all models (95 % CI < 0;
  −0.106 to −9.293 with fp32 scales), and the gain replicates on unseen validation windows (F12 with fp16 scales:
  −3.26 / −1.00 / −0.32). With fp16 scales the gain is smaller; **at 8M F15 it is −0.008 [−0.010, −0.006] on the
  unseen windows and not significant on the 512.** There is no gain on the Pi budget, **where nothing binds,** or on the
  MCU-class budgets, where **RAM and storage** bind, **except 8M MCU kv4 with fp32 scales (−0.007)**.
- New in v3: latency-constrained scenarios use the zig cc LUT: with it, clustering gives no gain at F20_T25 **(identical
  allocations with fp32 scales)**; the gcc gains **(3M −2.4, 8M −1.4, 1M 0)** came from gcc's slow INT4 kernel. Refining
  over both search paths: clustering is never significantly worse in 96 cases **(path A alone has one loss of 0.002)**.
- **Done (v3):** option-family ablation (M2), ILP scale-up (M3), latency-budget sweep (M6): see `STEP2_V3_RESULTS.md`.

The docx and the builder have not been changed.

## Not tested

- **Steps 3–6 with these allocations:** the KV-cache error is not simulated here. KD recovery, packed files and device
  runs do not exist for them. Every latency is a sum of x86 kernel times.
- **fp16 scales:** only the storage model uses them. The rounding of the scales is not simulated.
- **Other calibration draws or seeds:** one calibration set, one model per size.
- **M2 on latency-bound scenarios, and M2 / M6 on the unseen windows.**

---

# Tables (generated by `step2_v3_summary.py` from the files in this folder)

### Clustering gain (on - off, both paths), held-out PPL; `*` = 95 % CI excludes 0

| model | scenario | fp32 scales, 512 | fp32 scales, unseen | fp16 scales, 512 | fp16 scales, unseen |
|---|---|---|---|---|---|
| 1M | F30 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 1M | F20 | -0.082 [-0.099, -0.067] * | -0.111 [-0.116, -0.106] * | -0.034 [-0.047, -0.021] * | -0.051 [-0.055, -0.047] * |
| 1M | F15 | -0.982 [-1.018, -0.945] * | -1.171 [-1.187, -1.154] * | -0.044 [-0.062, -0.025] * | -0.080 [-0.087, -0.074] * |
| 1M | F12 | -9.293 [-9.580, -9.024] * | -10.624 [-10.722, -10.530] * | -2.834 [-2.928, -2.743] * | -3.263 [-3.297, -3.228] * |
| 1M | F20_T25 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 1M | rpi3bplus_kv8 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 1M | esp32s3_kv8 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 1M | esp32s3_kv4 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 3M | F30 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 3M | F20 | -0.031 [-0.041, -0.021] * | -0.037 [-0.040, -0.034] * | -0.009 [-0.017, -0.002] * | -0.012 [-0.015, -0.009] * |
| 3M | F15 | -0.296 [-0.315, -0.279] * | -0.352 [-0.358, -0.345] * | -0.056 [-0.067, -0.046] * | -0.076 [-0.080, -0.073] * |
| 3M | F12 | -3.302 [-3.403, -3.210] * | -3.816 [-3.853, -3.782] * | -0.848 [-0.884, -0.815] * | -0.999 [-1.013, -0.987] * |
| 3M | F20_T25 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 3M | rpi3bplus_kv8 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 3M | esp32s3_kv8 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 3M | esp32s3_kv4 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 8M | F30 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 8M | F20 | -0.005 [-0.009, -0.000] * | -0.009 [-0.011, -0.007] * | -0.002 [-0.006, +0.001] | -0.004 [-0.005, -0.003] * |
| 8M | F15 | -0.106 [-0.116, -0.096] * | -0.142 [-0.145, -0.138] * | -0.005 [-0.011, +0.002] | -0.008 [-0.010, -0.006] * |
| 8M | F12 | -1.200 [-1.239, -1.161] * | -1.327 [-1.340, -1.314] * | -0.281 [-0.298, -0.264] * | -0.319 [-0.325, -0.313] * |
| 8M | F20_T25 | 0 (same allocation) | 0 (same allocation) | -0.004 [-0.007, -0.000] * | -0.004 [-0.005, -0.002] * |
| 8M | rpi3bplus_kv8 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 8M | esp32s3_kv8 | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) | 0 (same allocation) |
| 8M | esp32s3_kv4 | -0.007 [-0.012, -0.002] * | -0.010 [-0.012, -0.008] * | +0.004 [-0.000, +0.008] | -0.001 [-0.003, +0.000] |

### Final method vs the Hessian ILP, run `on` (512 windows); difference = ours - Hessian, negative is better

| model | scenario | ours | Hessian ILP | difference | Hessian ILP + refinement (both paths) | difference |
|---|---|---|---|---|---|---|
| 1M | F20 | 5.907 | 5.916 | -0.009 [-0.022, +0.004] | 5.906 | +0.001 [-0.004, +0.006] |
| 1M | F15 | 6.245 | 6.242 | +0.003 [-0.003, +0.009] | 6.245 | 0 (same allocation) |
| 1M | F12 | 6.949 | 7.016 | -0.068 [-0.087, -0.047] * | 6.949 | 0 (same allocation) |
| 1M | F20_T25 | 6.259 | 6.259 | 0 (same allocation) | 6.259 | 0 (same allocation) |
| 1M | esp32s3_kv8 | 5.575 | 5.575 | 0 (same allocation) | 5.575 | 0 (same allocation) |
| 1M | esp32s3_kv4 | 5.575 | 5.575 | 0 (same allocation) | 5.575 | 0 (same allocation) |
| 3M | F20 | 4.328 | 4.342 | -0.014 [-0.018, -0.011] * | 4.328 | 0 (same allocation) |
| 3M | F15 | 4.462 | 4.465 | -0.003 [-0.008, +0.002] | 4.462 | 0 (same allocation) |
| 3M | F12 | 4.753 | 4.804 | -0.051 [-0.060, -0.042] * | 4.753 | 0 (same allocation) |
| 3M | F20_T25 | 4.359 | 4.359 | 0 (same allocation) | 4.359 | 0 (same allocation) |
| 3M | esp32s3_kv8 | 8.614 | 12.355 | -3.740 [-3.894, -3.588] * | 12.355 | -3.740 [-3.894, -3.588] * |
| 3M | esp32s3_kv4 | 4.198 | 4.198 | 0 (same allocation) | 4.198 | 0 (same allocation) |
| 8M | F20 | 3.631 | 3.632 | -0.000 [-0.004, +0.004] | 3.632 | -0.000 [-0.004, +0.004] |
| 8M | F15 | 3.694 | 3.701 | -0.007 [-0.010, -0.003] * | 3.699 | -0.005 [-0.009, -0.002] * |
| 8M | F12 | 3.896 | 4.095 | -0.199 [-0.210, -0.187] * | 3.909 | -0.013 [-0.021, -0.005] * |
| 8M | F20_T25 | 3.636 | 3.638 | -0.002 [-0.004, +0.001] | 3.638 | -0.002 [-0.004, +0.001] |
| 8M | esp32s3_kv8 | 13.578 | 16.064 | -2.487 [-2.638, -2.332] * | 16.064 | -2.487 [-2.638, -2.332] * |
| 8M | esp32s3_kv4 | 6.282 | 6.603 | -0.322 [-0.363, -0.283] * | 6.389 | -0.107 [-0.154, -0.060] * |

### M2: held-out PPL of each option-family variant (refined, 512 windows); `+x` = worse than the full space by x, `=` = same allocation, `ns` = different allocation, CI includes 0

| model | scenario | bits | bits+k | bits+k+heads | bits+k+heads+svd | all | all-k | all-heads | all-svd | all-drop |
|---|---|---|---|---|---|---|---|---|---|---|
| 1M | F20 | 5.990 (+0.082) | 5.907 (=) | 5.907 (=) | 5.907 (=) | 5.907 | 5.990 (+0.082) | 5.907 (=) | 5.907 (=) | 5.907 (=) |
| 1M | F15 | 7.227 (+0.982) | 6.245 (=) | 6.245 (=) | 6.245 (=) | 6.245 | 7.227 (+0.982) | 6.245 (=) | 6.245 (=) | 6.245 (=) |
| 1M | F12 | infeasible | 6.949 (=) | 6.949 (=) | 6.949 (=) | 6.949 | 16.242 (+9.293) | 6.949 (=) | 6.949 (=) | 6.949 (=) |
| 1M | esp32s3_kv8 | 5.575 (=) | 5.575 (=) | 5.575 (=) | 5.575 (=) | 5.575 | 5.575 (=) | 5.575 (=) | 5.575 (=) | 5.575 (=) |
| 1M | esp32s3_kv4 | 5.575 (=) | 5.575 (=) | 5.575 (=) | 5.575 (=) | 5.575 | 5.575 (=) | 5.575 (=) | 5.575 (=) | 5.575 (=) |
| 3M | F20 | 4.359 (+0.031) | 4.328 (=) | 4.328 (=) | 4.328 (=) | 4.328 | 4.359 (+0.031) | 4.328 (=) | 4.328 (=) | 4.328 (=) |
| 3M | F15 | 4.792 (+0.330) | 4.462 (=) | 4.462 (=) | 4.462 (=) | 4.462 | 4.758 (+0.296) | 4.462 (=) | 4.462 (=) | 4.462 (=) |
| 3M | F12 | infeasible | 4.753 (=) | 4.753 (=) | 4.753 (=) | 4.753 | 8.054 (+3.302) | 4.753 (=) | 4.753 (=) | 4.753 (=) |
| 3M | esp32s3_kv8 | infeasible | infeasible | 8.614 (=) | 8.614 (=) | 8.614 | 8.614 (=) | 145.449 (+136.835) | 8.614 (=) | 8.614 (=) |
| 3M | esp32s3_kv4 | 4.198 (=) | 4.198 (=) | 4.198 (=) | 4.198 (=) | 4.198 | 4.198 (=) | 4.198 (=) | 4.198 (=) | 4.198 (=) |
| 8M | F20 | 3.636 (+0.005) | 3.631 (=) | 3.631 (=) | 3.631 (=) | 3.631 | 3.636 (+0.005) | 3.631 (=) | 3.631 (=) | 3.631 (=) |
| 8M | F15 | 3.809 (+0.114) | 3.693 (-0.002 ns) | 3.694 (=) | 3.694 (=) | 3.694 | 3.801 (+0.106) | 3.693 (-0.002 ns) | 3.694 (=) | 3.694 (=) |
| 8M | F12 | infeasible | 3.905 (+0.008) | 3.896 (=) | 3.896 (=) | 3.896 | 5.096 (+1.200) | 3.905 (+0.008) | 3.896 (=) | 3.896 (=) |
| 8M | esp32s3_kv8 | infeasible | infeasible | 13.578 (=) | 13.578 (=) | 13.578 | 13.578 (=) | 3362.866 (+3349.289) | 13.578 (=) | 13.578 (=) |
| 8M | esp32s3_kv4 | infeasible | infeasible | 6.282 (=) | 6.282 (=) | 6.282 | 6.288 (+0.007) | 110.525 (+104.244) | 6.282 (=) | 6.282 (=) |

### M3: ILP scale-up, seconds, median (max) of 3 seeds; first session (AMD EPYC 7B12) / second session (Intel Xeon 2.20 GHz)

| layers x options | variables | F15 | F20_T25 | F20_R60 |
|---|---|---|---|---|
| 9 x 50 | 456 | 0.01 (0.01) / 0.01 (0.02) | 0.04 (0.09) / 0.06 (0.14) | 0.23 (0.23) / 0.37 (0.39) |
| 9 x 200 | 1806 | 0.02 (0.06) / 0.03 (0.09) | 0.17 (0.25) / 0.27 (0.41) | 0.11 (0.12) / 0.19 (0.19) |
| 9 x all | 2246 | 0.03 (0.03) / 0.05 (0.05) | 0.11 (0.17) / 0.19 (0.27) | 0.10 (0.13) / 0.17 (0.21) |
| 16 x 50 | 806 | 0.01 (0.07) / 0.02 (0.11) | 0.09 (0.22) / 0.15 (0.40) | 0.18 (0.51) / 0.30 (0.84) |
| 16 x 200 | 3206 | 0.07 (0.16) / 0.11 (0.25) | 0.55 (0.63) / 0.86 (1.01) | 0.26 (0.36) / 0.41 (0.59) |
| 16 x all | 4011 | 0.05 (0.05) / 0.08 (0.08) | 0.45 (0.81) / 0.72 (1.28) | 0.22 (0.33) / 0.36 (0.54) |
| 32 x 50 | 1606 | 0.06 (0.07) / 0.10 (0.12) | 0.28 (0.35) / 0.45 (0.56) | 0.96 (1.35) / 1.54 (2.08) |
| 32 x 200 | 6406 | 0.11 (0.35) / 0.18 (0.61) | 1.04 (2.11) / 1.70 (3.53) | 1.58 (3.53) / 2.56 (5.74) |
| 32 x all | 7967 | 0.19 (0.45) / 0.32 (0.74) | 1.29 (1.74) / 2.13 (2.82) | 1.61 (1.86) / 2.65 (3.07) |
| 64 x 50 | 3206 | 0.08 (0.11) / 0.12 (0.18) | 0.45 (0.49) / 0.78 (0.85) | 0.68 (0.76) / 1.08 (1.27) |
| 64 x 200 | 12806 | 0.19 (0.43) / 0.31 (0.71) | 11.04 (13.79) / 17.78 (21.94) | 1.17 (2.06) / 2.01 (3.47) |
| 64 x all | 15892 | 0.71 (1.32) / 1.14 (2.24) | 3.26 (4.42) / 5.41 (7.04) | 2.55 (2.88) / 4.36 (4.87) |

### M6: latency sweep, refined held-out PPL without -> with k16 / k8 (F = 20 % of FP32)

| LUT | T (fraction of FP32 latency) | 1M | 3M | 8M |
|---|---|---|---|---|
| zig cc | 50 % | 5.990 -> 5.907 | 4.359 -> 4.328 | 3.636 -> 3.631 |
| zig cc | 25 % | 6.259 -> same | 4.359 -> same | 3.636 -> same |
| zig cc | 20 % | 8.635 -> same | 5.262 -> same | 3.790 -> same |
| zig cc | 17.5 % | 13.713 -> same | 6.497 -> same | 4.372 -> same |
| zig cc | 15 % | 27.702 -> same | 9.150 -> same | 5.971 -> same |
| zig cc | 12.5 % | 67.667 -> same | 16.420 -> same | 8.305 -> same |
| zig cc | 10 % | 129.566 -> same | 44.157 -> same | 15.912 -> same |
| zig cc | 7.5 % | 1642 -> same | 117.525 -> same | 52.550 -> same |
| zig cc | 5 % | 10382367 -> same | 847.885 -> same | 257.557 -> same |
| gcc | 75 % | 7.703 -> 5.909 | 4.426 -> 4.332 | 3.654 -> 3.631 |
| gcc | 50 % | 16.508 -> 6.748 | 6.991 -> 4.472 | 4.444 -> 3.640 |
| gcc | 35 % | 32.280 -> 15.878 | 11.205 -> 7.202 | 5.855 -> 4.576 |
| gcc | 25 % | 47.483 -> same | 16.266 -> 13.900 | 7.795 -> 6.377 |
