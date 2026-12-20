# Step 5 (v3): plan, checks and pass rules

Written 2026-12-16, **before the run code**. The scope is the user's Step 5 text, with nothing added or dropped. The verdicts at the end are
filled in only from outputs.

## Status of each item in the text

| Item | Status |
|---|---|
| Static memory, kernels, SIMD-friendly shapes | Done (Step 5, 11 Nov). Not run again. |
| Results on the Pi 4 (38 files; 3.37 ms/token in 270 KiB) | Done. Re-read from the files: largest difference 0.00026 over the 35 Step 5 files. The 3 others come from the Step 6 Pi run. |
| k-means kernels and 24 clustered files | Done (13 Nov). The ranges in the text are reproduced from the CSV files. |
| **Planned: llama.cpp (Q8_0, Q4_0) and uniform files in the same runtime (R7)** | **This plan.** |
| Planned: energy per token with a USB power meter (M5) | Not possible now: there is no meter. Stays "planned". No estimate is reported as a measurement. |
| Planned: files on a real microcontroller (R4) | Needs an ESP32-S3 board. Stays "planned" until there is one. |

`step5_recorded_check.py` re-reads the recorded numbers (`results/recorded/recorded_check.json`).

**Setting of the recorded numbers.** The 3.37 ms file and the 28,992 B overrun are from the first allocations (old score). The v3 files of
Step 4 are different: the 8M MCU file has a 299.7 KiB arena, and its clustered version has 6,277,376 B and fits 6 MiB. They have not
been on the Pi. They are not part of this text, so this plan does not run them.

## R7: what is compared

Everything on the Raspberry Pi 4, one pinned core, the same 512 held-out windows of 256 tokens, the same three models.

| Group | Files per model | Runtime |
|---|---|---|
| Uniform | INT8, INT4, INT3 (Step 2's `uniform` at F30 / F20 / F15) | ours (`saja2`) |
| llama.cpp | F32 (conversion check only), Q8_0, Q4_0 | llama.cpp, one fixed commit, recorded |
| SAJA | F15 and F12, unclustered (`P1_*_off`, already on the Pi) | ours (`saja2`) |

- **Cache:** FP32, full 256-token context in all three groups, so only weights and runtime differ. These are the cache settings of the
  recorded `P1` files and of Step 2's simulated PPL.
- **Activations:** ours with FP32 and with 8-bit activations. llama.cpp uses its own kernels.
- **llama.cpp tensors:** all matrices, the tied embedding included, get the named type (`--pure`), as in our uniform files.
- **PPL:** a small program feeds llama.cpp the same token ids as our runtime, so its tokenizer is not involved.
- **Speed:** 256 greedy tokens from BOS, median of 5 runs, core 3, after warm-up. Timed before the PPL runs, on a cool board.
- **Also reported:** file bytes and peak RSS.

## Checks (must hold before any comparison is read)

| # | Check | Pass rule |
|---|---|---|
| K1 | Uniform files, on the PC | weights = Step 2's simulated weights, max \|dW\| = 0; bytes of each matrix = Step 2's storage model |
| K2 | Uniform files, on the Pi, FP32 activations | PPL = Step 2's recorded `uniform` PPL, \|ΔPPL\| <= 0.001, 9 of 9 |
| K3 | llama.cpp conversion | F32 GGUF PPL = our FP32 PPL (5.5753 / 4.1973 / 3.5639), \|ΔPPL\| <= 0.001 |
| K4 | llama.cpp quantization | every matrix of the Q8_0 / Q4_0 file has the named type; the norms are F32 |
| K5 | Same conditions | the two SAJA files timed again in this session are within 5 % of their recorded ms/token |
| K6 | Thermal | throttle flags are 0 during every timed run |
| K7 | Audit | PPLs recomputed from the stored per-window NLL; confidence intervals reproduced |

## Claims under test

Paired bootstrap over the 512 windows: 1,000 resamples, seed 0, 95 % CI.

| # | Claim | Supported if |
|---|---|---|
| R7a | At the same or smaller size, SAJA F15 has lower PPL than uniform INT3 in the same runtime | CI below 0 on all 3 models |
| R7b | SAJA F15 is not slower than uniform INT3 in the same runtime | ms/token ratio <= 1.00 on all 3 models, for both activation modes |
| R7c | Our runtime is not slower than llama.cpp at the same weight bits (INT8 vs Q8_0, INT4 vs Q4_0) | ms/token of our 8-bit-activation run <= llama.cpp on all 6 pairs |
| R7d | PPL of our uniform INT8 / INT4 against Q8_0 / Q4_0 | descriptive: difference with CI |

R7a also needs the sizes. If a SAJA F15 file is larger than the uniform INT3 file, the text must say so and the claim is **corrected**.
Any claim that fails is reported as **corrected** or **rejected** with the measured numbers. The rules are not changed after the run.

## Not tested

- A Pi 3 B+, a microcontroller, energy, more than one core.
- llama.cpp's K-quants and imatrix quantization: the text names Q8_0 and Q4_0 only.

## Verdicts

Run on the Pi 4 on 2026-12-16. Values from `results/r7/verdicts.json` and `comparison.csv`; audit `audit_step5_r7.py`: 194 checks, 0 problems.

| # | Result |
|---|---|
| K1 | holds, 9 of 9 files |
| K2 | holds, 9 of 9, max \|ΔPPL\| 4.3e-7 |
| K3 | holds: 5.57534 / 4.19734 / 3.56389 |
| K4 | holds, 9 of 9 files |
| K5 | holds: ratio to the recorded time 0.992 to 0.999 |
| K6 | holds: throttle flags 0x0 in all 39 timed runs, at most 63.7 °C |
| K7 | holds |
| **R7a** | **corrected.** SAJA F15 has lower PPL on all 3 models (ΔPPL -5.553 [-5.728, -5.390], -2.304 [-2.376, -2.234], -1.036 [-1.070, -1.001]), but its files are 17-19 % **larger** than uniform INT3 (671,168 vs 573,376; 1,866,176 vs 1,571,264; 4,685,376 vs 3,933,760 B). "At the same or smaller size" must be removed |
| **R7b** | **supported.** ms/token ratio F15 / INT3 0.73 to 0.82, all 3 models, both activation modes |
| **R7c** | **supported.** With INT8 activations our runtime needs 1/2.39 to 1/2.71 of the time of llama.cpp at the same weight bits, 6 of 6 pairs |
| **R7d** | INT8 vs Q8_0: PPL equal within 0.002. INT4 vs Q4_0: **Q4_0 is better** by 0.184 / 0.071 / 0.030 PPL (INT8 activations), and its files are 8-10 % smaller |

Must be said with R7c: one core of a Pi 4 (Cortex-A72, no dotprod), models of 1-8M parameters, llama.cpp commit `3f4c934b`, FP32 KV cache and a
tied classifier in its file. Its own default KV cache (FP16) was not timed.
The 8M PPL runs raised the sticky "soft temperature limit" flag; it came after the speed runs, and PPL does not depend on the clock.
