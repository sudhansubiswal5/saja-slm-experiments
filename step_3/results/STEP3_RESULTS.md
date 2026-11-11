# Step 3 - KV-cache compression (N3): results

Kaggle notebook **"step3"** (sudhansubiswal5/step3, version 1), batch run on GPU T4 x2 on 2026-11-10, about 19 minutes,
one process per GPU. Inputs: the "step 0", "step1" and "step2" notebook outputs and the datasets `step-2-code` and
`step-3-code`. Code: `step_3/step3_kv.py` and `step3_config.py`. Full tables are in `STEP3_REPORT.md` and `summary.csv`,
per-model details in `<model>/step3.json`.

## Method

- **Keys (9):** quantized per channel, before RoPE. Static scales are calibrated offline on the 256 calibration stories:
  per-channel absmax, then a per-channel MSE search over clip ratios 0.5-1.0 (mean chosen ratio 0.63-0.78). The
  1/16 of channels with the largest |K| in each layer (8 / 12 / 16 channels for 1M / 3M / 8M) are kept in INT8, the
  rest INT4.
- **Values (10):** per-token INT4 or INT8, with one dynamic scale per (token, head) over 32 values.
- **Sinks + window (11):** the first 4 tokens are kept in FP16, plus a ring buffer of the last W tokens. Keys are
  cached before RoPE and rotated with their cache position when read (StreamingLLM re-indexing), so no attention
  distance ever exceeds sinks + W - 1.
- **Memory model (12):** nominal `KV = 2 * L * h_kv * d_h * ctx * b / 8`. The exact count adds static key scales
  (n x 4 B), the outlier bitmask (n / 8 B), value scales (ctx x h x 4 B) and FP16 sinks. The exact count replaces the
  Step 2 placeholder in the RAM constraint, per layer and per number of heads kept.
- **Simulation:** a TensorFlow forward pass applies exactly these cache rules in parallel form. A separate NumPy
  decoder holds a real packed cache (INT4 nibbles, INT8 outliers, FP16 sinks, ring buffer) and decodes token by
  token. It checks the simulation and measures the real bytes.
- **PPL:** selection uses the calibration stories only. Reported PPL is on Step 1's 512 held-out windows (131k
  tokens). Long-generation PPL uses 32 streams of 2,048 tokens taken from TinyStories validation right after those
  windows.

## Results (held-out PPL; FP32 = 5.575 / 4.197 / 3.564)

**1. Keys have outlier channels, values don't.** The largest key channel is about 3x the median channel (up to 3.9x).
For values it is about 1.5-1.8x. So per-channel scales suit keys and per-token scales suit values.

**2. Quantization at the full 256-token context (dPPL, 1M / 3M / 8M):**

| scheme | KV (8M) | dPPL 1M | dPPL 3M | dPPL 8M |
|---|---|---|---|---|
| INT8 K + V | 1.23 MB (-73 %) | +0.000 | +0.000 | +0.001 |
| INT4 per-token K + V (what Step 2's kv4 assumed) | 720 KB | +0.276 | +0.119 | +0.062 |
| INT4 per-channel K, INT4 V | 657 KB | +0.111 | +0.075 | +0.055 |
| + INT8 outliers (1/16), INT4 V | 675 KB | +0.108 | +0.062 | +0.048 |
| + INT8 outliers (1/16), INT8 V | 963 KB | +0.067 | +0.042 | +0.035 |

- INT8 KV is free.
- At INT4, per-channel keys halve the error of per-token keys on 1M and 3M.
- INT8 outlier channels help a bit more, at 2.7 % extra KV bytes.
- With INT4 keys, INT8 values remove about a third of the remaining error.

**3. Window size matters more than sinks for these models.**
- A 128-token cache costs only +0.02 PPL in FP32.
- A 64-token cache costs +0.15-0.19, and a 32-token cache costs +0.56-0.68.
- At the same capacity, adding sinks does not help and is slightly worse (W=64: +0.150 without sinks vs +0.170
  with 4 sinks on 8M). These models were trained on random 256-token crops, and stories start with BOS at many
  positions, so no strong "first token" sink formed. The sinks are kept because they cost only 4 tokens, keep the
  scheme robust, and the long-text test below shows no loss.

**4. Long generation: constant RAM, no breakdown (2,048 tokens = 8x the trained context).**

| model | full FP32 cache (grows) | 4 sinks + 60-token window, INT4 (fixed) | 4 sinks + 124-token window, INT4 (fixed) |
|---|---|---|---|
| 1M | PPL 66.8, 8.0 MB at the end; 6.7 -> 127 by the last bucket | PPL 6.75, 45 KB | PPL 6.45, 82 KB |
| 3M | PPL 53.3, 18.0 MB | PPL 5.17, 101 KB | PPL 4.88, 184 KB |
| 8M | PPL 53.4, 36.0 MB | PPL 4.47, 201 KB | PPL 4.19, 368 KB |

- The full cache fails as soon as attention distances pass 256: PPL goes 4.4 -> 13.8 -> 89-129 for 8M.
- The bounded cache keeps PPL flat across all 8 buckets (8M W124: 4.48 at the start, 4.17 at the end) while using
  about 100x less memory.

**5. The NumPy decoder with the real packed cache matches the simulation.**
- Measured cache bytes equal the formula exactly for all three models (45,824 / 103,104 / 206,208 B).
- The cache stays that size from token 128 to token 1,024 of a sampled generation; a dense FP32 cache would reach
  4.2 / 9.4 / 18.9 MB by then.
- Logits agree to within 5e-4 for 3M. For 1M and 8M a few INT4 rounding ties flip between GPU and CPU arithmetic
  (max |dlogit| 0.06 / 0.33), but greedy tokens agree on 100 % / 99.84 % of positions and PPL matches to 0.002.
- The 8M sample (`tinystories-8m/generation_sample.txt`, 1,024 tokens, temperature 0.8) stays a coherent story
  well past token 256.

**6. ESP32-S3 re-allocation (Step 2 ILP + refinement, now with the real KV term, KV error simulated in every PPL):**

| model | Step 2 (kv4, full context) as claimed | same allocation, KV simulated | Step 3 selected scheme | Step 3 PPL (dPPL) |
|---|---|---|---|---|
| 1M | 5.575 | 5.851 (+0.276) | 4 sinks + 252, K4/V4 | 5.689 (+0.114) |
| 3M | 4.198 | 4.317 (+0.120) | 4 sinks + 124, K4/V8 | 4.271 (+0.074) |
| 8M | 6.207 | 6.384 (+2.820) | 4 sinks + 60, K4/V8 | **3.848 (+0.284)** |

- **8M on the ESP32-S3:** with a full 256-token cache, KV took ~290 KB of the 320 KB RAM budget, so Step 2 had to
  prune heads heavily. The bounded cache needs 269 KB of KV with every head kept. The ILP then keeps all 8 heads in
  every layer, and the error drops 10x (+2.82 -> +0.28). Step 2's ESP32 kv8 allocation was even worse (+10.2).
- For 3M and 8M, a larger window (124 / 252) pushes KV back into the RAM limit and forces head pruning again. The
  joint optimisation picks the window that balances the two. Selection was by calibration PPL. The held-out ranking
  agrees for 3M and 8M; for 1M, held-out PPL prefers K4/V8 with a 124-token window (5.667 vs 5.689).
- 1M fits in FP32 weights on the ESP32-S3 at every window; the KV choice only trades quality, so the largest window
  wins.

## Output for Step 4 (assembly)

`<model>/kv_for_step4_esp32s3.json` holds:
- the selected KV scheme (bits, outlier share, sinks, window);
- the per-layer weight allocation re-solved with it;
- the static key scales and per-channel bit widths (`k_scales.scale`, `k_scales.qmax` = 7 or 127) for that
  allocation;
- the RAM, storage and KV bytes, and the held-out PPL.

The Raspberry Pi 3 B+ needs no KV compression for RAM (the full FP32 cache fits), but INT8 KV is free, and a bounded
window is still required for generation past 256 tokens.

## Limits

- All quality numbers are simulated on a GPU. Real on-device RAM and latency come in Step 5.
- Latency still uses the Kaggle-CPU LUT attention row at the LUT context. It does not yet reflect the shorter
  attention over a 64-128-token cache, so latency is overestimated, which is the safe direction.
