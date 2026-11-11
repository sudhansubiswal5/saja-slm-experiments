# Step 4 - Compressed model assembly (13) + optional KD recovery (14): results

Kaggle notebook **"step4"** (sudhansubiswal5/step4, version 1), batch run on GPU T4 x2 on 2026-11-11, one process per
GPU. Inputs: the "step 0", "step1", "step2", "step3" notebook outputs and the datasets `step-2-code`, `step-3-code`,
`step-4-code`. Code: `step_4/step4_assemble.py`, `step4_config.py`. Full tables: `STEP4_REPORT.md`, `summary.csv`,
per-model details in `<model>/step4.json`. Compressed models: `<model>/artifacts/<config>.saja` (training-free) and
`<config>_kd.saja` (KD).

## Method

**13. Assembly.** Each allocation is applied for real and written to one packed `.saja` file:
- **Quantize:** group-wise symmetric INT8 / INT4 / INT3 codes, bit-packed, one FP32 scale per 32 weights (the Step 2
  quantizer, so the file holds exactly what Steps 2-3 evaluated).
- **SVD:** an MLP matrix with rank r is stored as two factors, U*S (out x r) and V^T (r x in).
- **Heads:** removed heads are cut out of wq / wk / wv (rows) and wo (columns), so the matrices really shrink.
- **Blocks:** dropped blocks are not stored at all.
- **KV scheme:** the Step 3 scheme, its static per-channel key scales and its INT8-outlier bitmask (re-calibrated
  on the assembled weights) are stored in the file.

Configs per model: `esp32s3` (Step 3's selected allocation + KV scheme), Step 2's `F30 / F20 / F15 / F12 / F20_T25`
sweeps (with the model's ESP32 KV scheme attached), and `rpi3bplus_kv8` (FP32 weights + full-context INT8 cache).

**14. KD recovery (reported separately).** Teacher = FP32 SLM with a full FP32 cache. Student = the assembled model
with the same bits, heads, SVD ranks, dropped blocks and KV rules, trained through fake quantization
(straight-through estimator). 300 steps x 32 windows x 256 tokens (2.5M tokens of TinyStories **train**), AdamW-style
updates without weight decay, lr 2e-4 with warmup and cosine decay, KL(teacher || student). At steps 100, 200 and 300
the weights are re-quantized and the key scales re-calibrated. The checkpoint with the lowest **calibration** PPL is
kept, and the training-free model (step 0) is one of the candidates. Held-out PPL is only reported.

## Results (held-out PPL; FP32 = 5.575 / 4.197 / 3.564)

**1. The files are exactly what Steps 2-3 evaluated.** This holds for all 21 files:
- Weights + scales + norms in the file match Step 2's storage model to the byte.
- The weights read back from the file are bit-identical (max |dW| = 0).
- The held-out PPL computed from the file equals the Step 2 / Step 3 number. ESP32-S3 with KV: 5.689 / 4.271 / 3.848,
  the same as Step 3.
- Overhead on top of the storage model: 7-22 KB (JSON header + KV key scales and masks).

**2. The ESP32-S3 files fit the 6 MB flash budget:**

| model | file | KV cache (256 tok) | val PPL (dPPL) |
|---|---|---|---|
| 1M | 4.07 MB (FP32 weights) | 156 KB, INT4 K/V, 4 sinks + 252 window | 5.689 (+0.114) |
| 3M | 5.99 MB | 254 KB, INT4 K / INT8 V, 4 + 124 | 4.271 (+0.074) |
| 8M | 5.92 MB | 269 KB, INT4 K / INT8 V, 4 + 60 | 3.848 (+0.284) |

**3. A NumPy decoder runs the packed file directly.** It uses the compact matrices, SVD factors as two matmuls,
skipped blocks and Step 3's real packed ring-buffer cache. Over 512 tokens (2x the trained context) it agrees with the
TF simulation:
- Argmax agreement 99.2-100 %, PPL within 0.01.
- Max |dlogit| <= 0.45. These are single INT4 rounding flips of float-order differences in the cache.
- Measured KV bytes equal the Step 3 formula exactly in every config.

**4. KD recovery (separate from the training-free results):**

| model | config | training-free | KD | gap to FP32 closed |
|---|---|---|---|---|
| 8M | esp32s3 | 3.848 | **3.775** | 25 % |
| 8M | F15 | 4.026 | 3.826 | 43 % |
| 8M | F12 | 5.442 | 4.116 | 71 % |
| 3M | F12 | 8.212 | 4.937 | 82 % |
| 1M | F12 | 16.759 | 7.199 | 85 % |
| 1M | F20_T25 (block dropped) | 56.701 | 9.520 | 92 % |

- KD helps most where the training-free damage is largest: the 3-bit allocations and the configs with a dropped
  block.
- For the mild configs (1M / 3M `esp32s3`, `F30`) no KD checkpoint beat the training-free calibration PPL, so the
  training-free model is kept. Their held-out PPL did drop a little by step 300 (1M 5.689 -> 5.673, 3M 4.271 ->
  4.256), but held-out PPL is never used for selection.
- KD cost: 0.6-7 min per config on one T4.

## Evidence limits
- The compressed files are real, but no measurements on a device were made. Speed is the NumPy decoder on the
  Kaggle CPU, not ESP32 / Raspberry Pi latency.
- KD uses 300 steps and one learning rate (no search). KD numbers are kept apart from the training-free results.
