# Step 3 (v3): results of the full run

**Run:** Kaggle kernel `sudhansubiswal5/step3v3` **v2** (T4 x2), 2026-11-25. Smoke test passed at 16:25 IST; finished at
about 20:00 IST. All 38 tasks exited 0 (29 main tasks: 12,060 s). GPU quota 3.16 -> 6.97 h (v1 and v2 together).
**Plan and pass rules:** `../../STEP3_V3_PLAN.md` (written before the code; not changed after the run started).
**Log:** `../../STEP3_LOG.md`. **Code:** `../../step3_v3.py`, byte-identical to the code that ran.
**All tables:** `tables.md`. **Audit:** `audit_output.txt`.

**Settings:** S = KL, MCU budget 6 MiB / 320 KiB / 200 ms. `rt` = exact runtime-file bytes (the v2 storage model), `wt` =
weights-only bytes; `off` / `on` = without / with k16 / k8 (`on` refines over both search paths). "512" = Step 1's held-out
windows, "unseen" = 5,888 other windows. Values are 1M / 3M / 8M. Everything is simulated; no device was used.

## Checks: all pass

| Check | Result |
|---|---|
| K1a published Step 3 | 84 schemes and 18 long runs, max \|ΔPPL\| 3.6e-7 |
| K1b Step 6 KL run | 54 records, selections and sequential results: same allocations, max \|ΔPPL\| 9.8e-7 |
| K1c recorded clustering re-solve (old S) | 30 of 30: same allocations, max \|ΔPPL\| 3.8e-8 |
| K2 runtime-file bytes | 50 of 50 measured files |
| K3 codebooks, K4 base PPL | 0 mismatches, \|Δ\| ≤ 1.4e-7 |
| K5 budgets | 495 allocations, no violation |
| K6 unseen windows | 5,888 windows, none repeats one of the 512 |
| K7 solver | 1,978 solves, all proven optimal (largest first solve 0.87 s) |
| K8 packed bytes | 525 scheme x head-count cases equal |
| K9 decoders vs simulation | 15 of 15: argmax ≥ 0.9961, \|ΔPPL\| ≤ 0.0015, bytes equal |

**Independent audit** (`audit_step3v3.py`, own formulas, no shared code): no errors. Recomputed: 2,484 PPLs, 495 allocations,
309 comparisons, 15 selections, 72 sequential candidates; 114 CIs re-bootstrapped. Its one flag is an interval that touches 0
(MSE clip vs absmax, INT4 + outliers, 3M, 512 windows). With 10,000 draws and three seeds its lower end is −0.00002 to
+0.00004, so **that interval is not evidence either way** (the unseen windows are clear).

## Verdicts

| # | Claim (v3 text) | Verdict | Measured |
|---|---|---|---|
| V1 | Cache format as described | **Supported** | K8 and K9 pass for every format and model. |
| V2 | Design choices | descriptive | Help (CI < 0): per-channel instead of per-token INT4 keys (−0.165 / −0.045 / −0.007), INT8 values (−0.041 / −0.021 / −0.013), INT8 outlier channels (3M and 8M on both sets; 1M on unseen only). K8/V8 full is nearly free (≤ +0.0006). **The MSE clip search and the 4 sinks do not help** (findings 1 and 2). |
| V3 | Exact byte model feeds the RAM constraint | **Supported** | 495 allocations: RAM = activations + packed cache bytes. |
| V4 | Lowest calibration PPL is selected | **Corrected** | The rule is applied, but it is not reliable for 8M. 1M and 3M: the best scheme is picked. **8M `rt_off`: K4/V4 4+124 (4.0853) is picked instead of K4/V8 4+60 (3.8458): +0.240 [+0.221, +0.257]** (unseen +0.212). 8M `rt_on` picks the best one, but by a calibration margin of −0.0042 [−0.0363, +0.0262]. With weights-only bytes and the 5 published schemes it also fails for **1M** (K4/V4 4+252 instead of K4/V8 4+124: +0.022 [+0.016, +0.028], unseen +0.026, `off` and `on`) and for 8M `wt_off` (+0.215, unseen +0.178). |
| V5 | Joint and sequential reach the same or a better configuration | **Corrected** | 1M and 3M: identical. 8M `rt_off`: both sequential orders are better than joint by 0.240 (unseen 0.212), because they avoid the V4 error. 8M `rt_on`: cache → weights is identical; **weights → cache is worse by +0.0062 [+0.0036, +0.0090]** (unseen +0.0056). |
| V6 | 1M / 3M unchanged; 8M same scheme, 5 k16 units, −0.016 | **Corrected** | 1M and 3M unchanged: holds. The −0.016 run is reproduced (−0.0160 [−0.0216, −0.0101]), but with the **old S and weights-only bytes; its file is 6,320,448 B, 28,992 B over 6 MiB**. In the v3 setting: 5 k16 MLPs, 6,277,376 B (**fits**), **−0.0134 [−0.0187, −0.0073]** at the same scheme K4/V8 4+60. The selected scheme is **not** the same: K4/V4 4+124 → K4/V8 4+60. |
| V7 | KIVI, StreamingLLM-only (R2) | descriptive | At the MCU budget ours is better than every baseline on 3M and 8M, and than StreamingLLM and KIVI-2 on 1M. **1M KIVI-4 is not beaten** (+0.002 [−0.000, +0.005] on 512; +0.006 [+0.005, +0.007] on unseen). |

**The selected-vs-selected difference of 8M (−0.253, unseen −0.228) is not a clustering gain.** Almost all of it is the
scheme change. Clustering moved two near-tied calibration values enough to flip the choice (−0.0021 one way, −0.0042 the
other; both CIs include 0).

## Findings the text does not have

1. **The MSE clip search does not lower held-out PPL.** For INT4 keys without outliers it is worse than absmax scales on 3M
   and 8M (+0.010 / +0.015 on 512, +0.015 / +0.018 on unseen) and on 1M on unseen (+0.004). With outliers: worse on 1M and 8M on
   both sets and on 3M on unseen. K4/V8 4+60: worse on 3M and 8M. For INT8 the difference is at most 0.0002. Over the 18 INT4-key cases the interval is above 0 in 14, includes 0 in 4 and is never below 0.
2. **The 4 sinks cost quality at equal capacity** (CI above 0 in all 24 cases): +0.020 to +0.036 at 64 tokens and +0.002 to
   +0.017 at 128 (512 windows). At 2,048 tokens a plain 64-token window is also slightly better than 4 + 60
   (6.58 / 5.04 / 4.36 against 6.62 / 5.10 / 4.41; no CI computed).
3. **`cstream` picks the best scheme in all 15 run x model cases**, also where calibration fails. Caution: it was designed
   after the 8M failure was known, and there are only 3 models, so this is a lead, not proof.
4. **At full context, KIVI-4 beats our INT4-key cache** (FP32 weights): KIVI-4 R32 loses +0.004 / +0.001 / +0.001 at 205 / 461 / 921 KB;
   our K4/V8 with outliers loses +0.067 / +0.042 / +0.035 at 214 / 482 / 963 KB. KIVI-2 R32 (149 / 335 / 670 KB, +0.129 / +0.067 / +0.041) is
   worse than our K8/V8 4+124 (142 / 319 / 638 KB, +0.024 / +0.024 / +0.023).
5. **KIVI's cache grows with the text.** At 2,048 tokens KIVI-4 reaches 1.3 / 2.9 / 5.8 MiB and PPL 67 / 54 / 54, like the dense
   FP32 cache; our K4/V8 4+124 stays at 113 / 254 / 507 KB and 6.41 / 4.86 / 4.18.
6. **Clustering is not always better, even with both paths.** With weights-only bytes, 8M K4/V4 4+124 gets worse with k16: +0.0082 [+0.0016, +0.0151] (unseen +0.0108), and K4/V8 4+124 +0.0242 [+0.0061, +0.0431] on the 512 windows only. Its calibration PPL improved in both cases, so this is calibration and held-out data disagreeing again. Neither scheme is the selected one. With runtime-file bytes no scheme gets worse (largest +0.0025, CI includes 0).
7. **Weights-only bytes accept files that do not fit 6 MiB:** the selected 3M allocation is 6,294,208 B (2,752 B over, `off` and `on`), 8M 6,316,736 B (`off`) and 6,320,448 B (`on`). With runtime-file bytes every selected file fits.
8. **Equal-byte comparisons are not all wins.** Against FP16 StreamingLLM 4+124 on FP32 weights, our K4/V8 4+252 has fewer bytes
   (219 / 492 / 984 vs 256 / 576 / 1,152 KB) but is worse by 0.058 / 0.038 / 0.021. The rule for this table takes our largest cache within
   the baseline's bytes, not our best one; K8/V8 4+124 is at +0.024 with 142 / 319 / 638 KB, against +0.019 / +0.020 / +0.020.

## MCU budget, held-out PPL (512 windows, `rt_on`)

| | 1M | 3M | 8M |
|---|---|---|---|
| Ours (selected) | 5.582 (K8/V8 4+252) | 4.271 (K4/V8 4+124) | **3.832** (K4/V8 4+60, 5 k16) |
| StreamingLLM FP16, best | 5.594 (4+124) | 4.375 (4+60) | 4.313 (4+28) |
| KIVI-4 R32 | 5.579 | 6.246 | 9.470 |
| KIVI-2 R32 | 5.705 | 4.527 | 6.936 |

On 3M and 8M KIVI loses because its 256-token cache does not fit 320 KiB with all heads, so the ILP prunes heads. That is a
property of this budget, not of KIVI's quantizer. On 1M KIVI-4 also needs less RAM (226,752 B against 301,568 B).

## Corrected text (proposed, not applied to the docx)

- Keys per channel in INT4 with the 1/16 largest channels in INT8, or all INT8; static scales; cached before RoPE.
  *(The MSE clip search is used, but it does not lower held-out perplexity.)*
- The scheme with the lowest calibration perplexity is selected. It picks the best bounded scheme for 1M and 3M; **for 8M
  without clustering it picks one that is 0.24 worse on held-out data** (calibration 4.0920 vs 4.0941, a near-tie). The
  sequential orders give the same configuration for 1M and 3M. For 8M they are 0.24 better without k16 / k8; with k16 / k8,
  cache-first is identical and weights-first is 0.006 worse.
- New in v3: re-solved at the MCU-class budget **with S = KL and the runtime-file byte model**: 1M and 3M are unchanged; for 8M,
  k16 lowers the perplexity of K4/V8 4+60 by **0.013** (CI excludes 0) with 5 k16 MLPs, in a 6,277,376 B file that fits 6 MiB.
  *(The earlier 0.016 came from the old score and from a file 28,992 B over 6 MiB.)* Simulated only.
- KIVI and StreamingLLM-only were run (R2): ours is better at the MCU budget for 3M and 8M; for 1M, KIVI-4 is equal or slightly
  better. At full context on FP32 weights, KIVI-4 is better than our INT4 keys.

## Not tested

- Any device (no ESP32-S3 board, no Pi run). No `.sajb` file with clustered tensors was built; its bytes are computed.
- KIVI's kernels (FP16 for scale and zero point is an assumption); a KIVI cache with a bounded window.
- StreamingLLM windows other than 12 / 28 / 60 / 124 / 252; other models or data; fp16 group scales; a different calibration
  set used for selection.
