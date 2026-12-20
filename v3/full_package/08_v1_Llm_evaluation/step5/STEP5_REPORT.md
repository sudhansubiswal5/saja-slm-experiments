# Step 5 — Edge-aware deployment (N4): results

Device: **Raspberry Pi 4 Model B** (4× Cortex-A72 @ 1.8 GHz, 2 GB, NEON without SDOT), Raspberry Pi OS (2026-10-06, kernel 6.18 aarch64), gcc 14.2 `-O3 -mcpu=cortex-a72`. The paper's device table names a Pi 3 B+ (Cortex-A53); by the user's decision every measured number here is labelled **Pi 4**. ESP32-S3: no board, so only exact byte counts (arena / flash) are reported for it — no ESP-NN or CCOUNT measurements.

Timing: one core (core 3) pinned, 0.5 s warm-up so the `ondemand` governor is at 1.8 GHz, median of 5 runs of 256 greedy tokens from BOS; cycles / instructions from the Cortex-A72 PMU (`perf_event_open`, user space). Work log with every step and decision: `step_5/STEP5_LOG.md`.

## 1. Correctness: the C runtime reproduces Step 4

Logits on the 512-token validation stream (256 for the full-cache Pi scheme) vs Step 4's NumPy `CompactDecoder` re-run on the Pi, and held-out PPL (512 windows × 256 tokens) vs Step 4's simulated value.

| model | config | stream PPL Step 4 (Kaggle) | Step 4 decoder on Pi | C runtime | max abs dlogit | argmax agree | held-out PPL Step 4 | held-out PPL C (W-only) | held-out PPL C (W+A8) | A8 cost |
|---|---|---|---|---|---|---|---|---|---|---|
| 1M | esp32s3 | 9.0868 | 9.0868 | 9.0868 | 6.2e-04 | 1.0000 | 5.689 | 5.689 | 5.689 | +0.00 % |
| 1M | rpi3bplus_kv8 | – | 6.9055 | 6.9056 | 1.7e-02 | 1.0000 | 5.575 | 5.575 | 5.575 | +0.00 % |
| 1M | F30 | 9.1104 | 9.1104 | 9.1104 | 1.2e-04 | 1.0000 | 5.692 | 5.692 | 5.696 | +0.07 % |
| 1M | F20 | 9.8980 | 9.8975 | 9.8980 | 2.3e-01 | 1.0000 | 6.116 | 6.116 | 6.123 | +0.10 % |
| 1M | F20_kd | 9.0355 | 9.0355 | 9.0331 | 5.2e-01 | 0.9980 | 5.799 | 5.799 | 5.802 | +0.05 % |
| 1M | F15 | 12.0498 | 12.0498 | 12.0498 | 3.4e-05 | 1.0000 | 7.553 | 7.553 | 7.563 | +0.13 % |
| 1M | F15_kd | 9.2682 | 9.2678 | 9.2680 | 6.2e-02 | 1.0000 | 6.061 | 6.061 | 6.062 | +0.01 % |
| 1M | F12 | 24.4019 | 24.4086 | 24.4019 | 2.8e-01 | 1.0000 | 16.759 | 16.759 | 16.762 | +0.01 % |
| 1M | F12_kd | 11.8503 | 11.8501 | 11.8503 | 1.5e-01 | 1.0000 | 7.199 | 7.199 | 7.202 | +0.05 % |
| 1M | F20_T25 | 77.0768 | 77.0769 | 77.0768 | 1.8e-03 | 1.0000 | 56.701 | 56.701 | 56.755 | +0.10 % |
| 1M | F20_T25_kd | 15.0976 | 15.0976 | 15.0976 | 1.3e-05 | 1.0000 | 9.520 | 9.520 | 9.519 | -0.01 % |
| 3M | esp32s3 | 6.6009 | 6.6041 | 6.6042 | 2.2e-01 | 1.0000 | 4.271 | 4.271 | 4.272 | +0.02 % |
| 3M | rpi3bplus_kv8 | – | 5.5219 | 5.5216 | 5.1e-02 | 1.0000 | 4.197 | 4.197 | 4.197 | +0.00 % |
| 3M | F30 | 6.5875 | 6.5849 | 6.5863 | 1.7e-01 | 0.9980 | 4.272 | 4.272 | 4.273 | +0.03 % |
| 3M | F20 | 6.7122 | 6.7117 | 6.7118 | 1.6e-01 | 0.9961 | 4.440 | 4.440 | 4.443 | +0.05 % |
| 3M | F20_kd | 6.6340 | 6.6366 | 6.6341 | 4.4e-01 | 1.0000 | 4.309 | 4.309 | 4.309 | +0.01 % |
| 3M | F15 | 7.3266 | 7.3270 | 7.3273 | 1.3e-01 | 1.0000 | 4.857 | 4.857 | 4.858 | +0.02 % |
| 3M | F15_kd | 6.8741 | 6.8739 | 6.8728 | 1.4e-01 | 1.0000 | 4.419 | 4.419 | 4.420 | +0.02 % |
| 3M | F12 | 13.2416 | 13.2422 | 13.2423 | 1.2e-01 | 1.0000 | 8.212 | 8.212 | 8.216 | +0.04 % |
| 3M | F12_kd | 7.2893 | 7.2891 | 7.2893 | 5.4e-02 | 1.0000 | 4.937 | 4.937 | 4.938 | +0.01 % |
| 3M | F20_T25 | 23.8731 | 23.8732 | 23.8732 | 1.7e-02 | 1.0000 | 18.854 | 18.854 | 18.863 | +0.05 % |
| 3M | F20_T25_kd | 8.7156 | 8.7156 | 8.7147 | 6.6e-02 | 1.0000 | 5.748 | 5.748 | 5.750 | +0.03 % |
| 8M | esp32s3 | 6.1036 | 6.1002 | 6.1033 | 2.2e-01 | 0.9980 | 3.848 | 3.848 | 3.848 | +0.01 % |
| 8M | esp32s3_kd | 5.8667 | 5.8691 | 5.8693 | 2.5e-01 | 1.0000 | 3.775 | 3.775 | 3.776 | +0.02 % |
| 8M | rpi3bplus_kv8 | – | 4.6442 | 4.6445 | 3.1e-02 | 1.0000 | 3.564 | 3.565 | 3.565 | +0.00 % |
| 8M | F30 | 5.9322 | 5.9255 | 5.9267 | 5.3e-01 | 0.9980 | 3.764 | 3.764 | 3.766 | +0.04 % |
| 8M | F30_kd | 5.8438 | 5.8450 | 5.8435 | 1.5e-01 | 0.9980 | 3.744 | 3.744 | 3.744 | -0.01 % |
| 8M | F20 | 6.1036 | 6.1002 | 6.1033 | 2.2e-01 | 0.9980 | 3.848 | 3.848 | 3.848 | +0.01 % |
| 8M | F20_kd | 5.9013 | 5.9036 | 5.9029 | 2.4e-01 | 1.0000 | 3.775 | 3.775 | 3.776 | +0.01 % |
| 8M | F15 | 6.3285 | 6.3344 | 6.3286 | 2.8e-01 | 1.0000 | 4.026 | 4.026 | 4.026 | +0.01 % |
| 8M | F15_kd | 5.9946 | 5.9932 | 5.9934 | 1.4e-01 | 0.9980 | 3.826 | 3.826 | 3.827 | +0.02 % |
| 8M | F12 | 8.0736 | 8.0753 | 8.0743 | 1.3e-01 | 0.9980 | 5.442 | 5.441 | 5.445 | +0.06 % |
| 8M | F12_kd | 6.5491 | 6.5477 | 6.5487 | 1.8e-01 | 0.9941 | 4.116 | 4.116 | 4.116 | +0.01 % |
| 8M | F20_T25 | 10.7253 | 10.7236 | 10.7231 | 1.4e-01 | 0.9980 | 7.959 | 7.959 | 7.961 | +0.03 % |
| 8M | F20_T25_kd | 7.0794 | 7.0760 | 7.0784 | 1.8e-01 | 1.0000 | 4.414 | 4.414 | 4.416 | +0.05 % |

*W-only* = FP32 activations (the arithmetic Steps 2–4 evaluated). *W+A8* = activations quantized to INT8 per 32-group inside the matvec kernels (runq.c style). Max |Δlogit| of 0.1–0.5 with identical PPL comes from INT4 KV-cache rounding boundaries: a different float summation order flips a key by one level (Step 4 saw the same vs TensorFlow).

## 2. Static memory plan (17) and KV ring buffer (18)

One tensor arena per model = persistent region (residual stream + every layer's KV ring: FP16 sinks + `window` slots, keys INT4 + INT8 outlier channels, values INT4/INT8 with per-(slot, head) scales) + transient activations placed by a liveness-based greedy first-fit planner. Two allocations at load time (weights file, arena); none per token.

| model | config | KV sinks+window | file KB | KV ring KB | activations naive KB | activations planned KB | arena KB | budget (ESP32 320 KB SRAM + 6 MB flash / Pi 64 MB) | Pi 4 peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| 1M | esp32s3 | 4+252 | 4203.9 | 153.7 | 17.7 | 8.9 | 163.1 | ESP32 ✓ | 5.8 |
| 1M | rpi3bplus_kv8 | full | 4203.7 | 272.0 | 17.7 | 8.9 | 281.4 | Pi ✓ | 5.9 |
| 1M | F30 | 4+252 | 1213.9 | 153.7 | 17.7 | 8.9 | 163.1 | ESP32 ✓ | 2.9 |
| 1M | F20 | 4+252 | 853.9 | 153.7 | 17.7 | 8.9 | 163.1 | ESP32 ✓ | 2.6 |
| 1M | F15 | 4+252 | 659.2 | 144.1 | 17.7 | 8.9 | 153.5 | ESP32 ✓ | 2.4 |
| 1M | F12 | 4+252 | 537.2 | 115.3 | 17.7 | 8.9 | 124.7 | ESP32 ✓ | 2.2 |
| 1M | F20_T25 | 4+252 | 857.8 | 57.6 | 16.2 | 8.9 | 67.1 | ESP32 ✓ | 2.5 |
| 3M | esp32s3 | 4+124 | 6146.7 | 249.0 | 19.3 | 9.3 | 259.2 | ESP32 ✗ | 7.8 |
| 3M | rpi3bplus_kv8 | full | 11958.3 | 612.0 | 22.3 | 9.3 | 622.1 | Pi ✓ | 13.8 |
| 3M | F30 | 4+124 | 3386.7 | 249.0 | 19.3 | 9.3 | 259.2 | ESP32 ✓ | 5.1 |
| 3M | F20 | 4+124 | 2378.7 | 249.0 | 19.3 | 9.3 | 259.2 | ESP32 ✓ | 4.1 |
| 3M | F15 | 4+124 | 1814.3 | 235.2 | 19.3 | 9.3 | 245.3 | ESP32 ✓ | 3.6 |
| 3M | F12 | 4+124 | 1456.4 | 200.6 | 19.3 | 9.3 | 210.8 | ESP32 ✓ | 3.2 |
| 3M | F20_T25 | 4+124 | 2399.8 | 117.6 | 18.3 | 9.3 | 127.7 | ESP32 ✓ | 4.0 |
| 8M | esp32s3 | 4+60 | 6075.3 | 259.6 | 21.3 | 9.8 | 270.4 | ESP32 ✓ | 7.8 |
| 8M | rpi3bplus_kv8 | full | 30344.8 | 1224.0 | 27.3 | 11.8 | 1236.8 | Pi ✓ | 32.4 |
| 8M | F30 | 4+60 | 8563.3 | 259.6 | 21.3 | 9.8 | 270.4 | ESP32 ✗ | 10.2 |
| 8M | F20 | 4+60 | 6075.3 | 259.6 | 21.3 | 9.8 | 270.4 | ESP32 ✓ | 7.8 |
| 8M | F15 | 4+60 | 4567.1 | 256.0 | 21.3 | 9.8 | 266.8 | ESP32 ✓ | 6.3 |
| 8M | F12 | 4+60 | 3657.8 | 191.1 | 21.3 | 9.8 | 202.0 | ESP32 ✓ | 5.3 |
| 8M | F20_T25 | 4+60 | 6081.1 | 133.4 | 22.3 | 9.8 | 144.2 | ESP32 ✓ | 7.7 |

* 3M esp32s3 ✗: the weights (6,287,872 B) fit the 6,291,456 B flash budget, but the `.sajb` runtime metadata (header, layer / buffer / tensor tables, alignment: 6,336 B) puts the file 2,752 B over. Step 2's storage model counts weights only; a real ESP32 build must reserve this metadata in the flash budget.
* 8M F30 ✗: F30 is a compression-ratio scenario, not an ESP32 target (8.77 MB of weights; only the arena fits the SRAM budget).

**Ring buffer in use (1024 generated tokens, 4× the trained context; NEON, A8):** ms/token per 64-token bucket. Latency grows while the window fills, then stays flat — memory and time per token are constant however long the text gets.

| model | config | 0–63 | 64–127 | 128–191 | 192–255 | 256–319 | 320–383 | 384–447 | 448–511 | 512–575 | 576–639 | 640–703 | 704–767 | 768–831 | 832–895 | 896–959 | 960–1023 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1M | esp32s3 | 1.49 | 1.75 | 2.00 | 2.26 | 2.39 | 2.39 | 2.39 | 2.44 | 2.39 | 2.39 | 2.39 | 2.38 | 2.39 | 2.39 | 2.42 | 2.44 |
| 1M | F20 | 0.46 | 0.71 | 0.97 | 1.22 | 1.35 | 1.35 | 1.35 | 1.35 | 1.35 | 1.35 | 1.35 | 1.35 | 1.35 | 1.35 | 1.36 | 1.35 |
| 1M | F20_T25 | 0.29 | 0.39 | 0.49 | 0.59 | 0.64 | 0.64 | 0.64 | 0.64 | 0.63 | 0.63 | 0.64 | 0.63 | 0.64 | 0.64 | 0.63 | 0.64 |
| 3M | esp32s3 | 3.17 | 3.60 | 3.82 | 3.80 | 3.82 | 3.82 | 3.79 | 3.80 | 3.78 | 3.80 | 3.80 | 3.82 | 3.83 | 3.82 | 3.83 | 3.85 |
| 3M | F20 | 1.19 | 1.69 | 1.92 | 1.93 | 1.93 | 1.92 | 1.93 | 1.93 | 1.93 | 1.93 | 1.93 | 1.93 | 1.93 | 1.93 | 1.93 | 1.93 |
| 3M | F20_T25 | 1.10 | 1.34 | 1.46 | 1.48 | 1.47 | 1.47 | 1.49 | 1.46 | 1.45 | 1.47 | 1.52 | 1.45 | 1.45 | 1.43 | 1.46 | 1.45 |
| 8M | esp32s3 | 2.97 | 3.45 | 3.45 | 3.48 | 3.47 | 3.45 | 3.46 | 3.45 | 3.46 | 3.49 | 3.47 | 3.45 | 3.45 | 3.45 | 3.52 | 3.45 |
| 8M | F20 | 3.06 | 3.55 | 3.55 | 3.55 | 3.55 | 3.55 | 3.56 | 3.56 | 3.56 | 3.53 | 3.52 | 3.52 | 3.54 | 3.54 | 3.55 | 3.55 |
| 8M | F20_T25 | 2.46 | 2.72 | 2.72 | 2.72 | 2.72 | 2.72 | 2.72 | 2.72 | 2.72 | 2.72 | 2.72 | 2.72 | 2.73 | 2.72 | 2.72 | 2.73 |

## 3. Latency on the Pi 4 (one core) — kernels (16)

| model | config | scalar ms/tok | NEON W-only ms/tok | NEON W+A8 ms/tok | speed-up | Mcycles/tok (A8) | IPC (A8) | tok/s (A8) | time split % attn-mv / attn+KV / MLP-mv / classifier / other |
|---|---|---|---|---|---|---|---|---|---|
| 1M | esp32s3 | 2.625 | 1.894 | 1.874 | 1.4× | 3.36 | 0.80 | 534 | 17 / 28 / 37 / 16 / 1 |
| 1M | rpi3bplus_kv8 | 2.553 | 1.845 | 1.862 | 1.4× | 3.33 | 0.66 | 537 | 17 / 27 / 38 / 17 / 2 |
| 1M | F30 | 3.256 | 1.317 | 0.889 | 3.7× | 1.59 | 1.51 | 1125 | 10 / 59 / 19 / 8 / 5 |
| 1M | F20 | 3.563 | 1.299 | 0.882 | 4.0× | 1.58 | 1.54 | 1133 | 9 / 61 / 17 / 8 / 5 |
| 1M | F15 | 4.415 | 1.312 | 0.846 | 5.2× | 1.52 | 1.60 | 1183 | 10 / 58 / 21 / 8 / 3 |
| 1M | F12 | 5.959 | 1.393 | 0.859 | 6.9× | 1.54 | 1.56 | 1164 | 10 / 45 / 28 / 14 / 3 |
| 1M | F20_T25 | 2.157 | 0.783 | 0.439 | 4.9× | 0.79 | 1.46 | 2279 | 7 / 46 / 27 / 15 / 5 |
| 3M | esp32s3 | 7.707 | 4.061 | 3.038 | 2.5× | 5.41 | 0.78 | 329 | 22 / 23 / 33 / 19 / 2 |
| 3M | rpi3bplus_kv8 | 7.139 | 5.510 | 5.579 | 1.3× | 9.99 | 0.53 | 179 | 22 / 19 / 47 / 11 / 1 |
| 3M | F30 | 8.287 | 3.347 | 1.833 | 4.5× | 3.26 | 1.21 | 546 | 15 / 44 / 31 / 7 / 3 |
| 3M | F20 | 9.030 | 3.115 | 1.694 | 5.3× | 3.03 | 1.34 | 590 | 15 / 48 / 28 / 7 / 4 |
| 3M | F15 | 11.280 | 3.038 | 1.679 | 6.7× | 3.01 | 1.38 | 595 | 14 / 46 / 29 / 6 / 5 |
| 3M | F12 | 16.505 | 3.469 | 1.996 | 8.3× | 3.56 | 1.34 | 501 | 15 / 33 / 39 / 8 / 4 |
| 3M | F20_T25 | 6.590 | 2.336 | 1.247 | 5.3× | 2.22 | 1.11 | 802 | 14 / 31 / 41 / 10 / 4 |
| 8M | esp32s3 | 21.426 | 6.932 | 3.365 | 6.4× | 5.97 | 1.15 | 297 | 20 / 28 / 43 / 5 / 4 |
| 8M | rpi3bplus_kv8 | 16.919 | 11.903 | 11.769 | 1.4× | 20.93 | 0.55 | 85 | 25 / 18 / 51 / 5 / 1 |
| 8M | F30 | 19.509 | 7.239 | 3.652 | 5.3× | 6.50 | 1.02 | 274 | 20 / 26 / 46 / 4 / 4 |
| 8M | F20 | 21.458 | 6.838 | 3.325 | 6.5× | 5.90 | 1.17 | 301 | 20 / 29 / 43 / 5 / 4 |
| 8M | F15 | 28.884 | 7.024 | 3.573 | 8.1× | 6.35 | 1.21 | 280 | 20 / 27 / 45 / 4 / 4 |
| 8M | F12 | 37.616 | 7.528 | 3.994 | 9.4× | 7.11 | 1.22 | 250 | 18 / 19 / 57 / 3 / 3 |
| 8M | F20_T25 | 16.738 | 5.363 | 2.713 | 6.2× | 4.83 | 1.00 | 369 | 15 / 20 / 54 / 6 / 6 |

Pi budget (Step 0): 25.0 ms/token — every configuration is far below it on the Pi 4.

### Matvec kernels (K × N, random data; cycles per multiply-accumulate)

| K×N | FP32 scalar | FP32 NEON | INT8 scalar A8 | INT8 NEON W-only | INT8 NEON A8 | INT4 scalar A8 | INT4 NEON W-only | INT4 NEON A8 | INT3 scalar A8 | INT3 NEON W-only | INT3 NEON A8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 128×128 | 3.05 | 0.79 | 2.90 | 1.15 | 0.41 | 4.26 | 1.25 | 0.47 | 8.87 | 1.70 | 0.81 |
| 192×192 | 3.03 | 0.77 | 2.85 | 1.15 | 0.39 | 4.05 | 1.23 | 0.45 | 8.82 | 1.68 | 0.79 |
| 352×128 | 3.02 | 0.76 | 2.82 | 1.21 | 0.42 | 4.04 | 1.21 | 0.44 | 8.81 | 1.67 | 0.78 |
| 128×352 | 3.05 | 0.79 | 2.90 | 1.16 | 0.40 | 4.10 | 1.25 | 0.46 | 8.84 | 1.72 | 0.81 |
| 256×256 | 3.03 | 0.78 | 2.82 | 1.13 | 0.38 | 4.13 | 1.21 | 0.44 | 8.78 | 1.68 | 0.79 |
| 512×192 | 3.02 | 0.64 | 2.76 | 1.15 | 0.39 | 4.06 | 1.20 | 0.43 | 8.75 | 1.69 | 0.78 |
| 192×512 | 3.04 | 0.82 | 2.81 | 1.14 | 0.38 | 4.07 | 1.22 | 0.44 | 8.80 | 1.69 | 0.79 |
| 256×704 | 3.17 | 1.27 | 2.77 | 1.13 | 0.37 | 4.04 | 1.21 | 0.43 | 8.81 | 1.68 | 0.79 |
| 704×256 | 3.13 | 1.21 | 2.74 | 1.14 | 0.38 | 4.02 | 1.24 | 0.45 | 8.79 | 1.70 | 0.78 |
| 128×2048 | 3.20 | 1.70 | 2.83 | 1.15 | 0.38 | 4.07 | 1.24 | 0.45 | 8.87 | 1.70 | 0.79 |
| 192×2048 | 3.23 | 2.59 | 2.78 | 1.15 | 0.38 | 4.12 | 1.22 | 0.44 | 8.83 | 1.69 | 0.78 |
| 256×2048 | 3.23 | 2.17 | 2.77 | 1.16 | 0.41 | 4.01 | 1.21 | 0.42 | 8.81 | 1.68 | 0.79 |

## 4. SIMD-friendly shapes and depth vs width pruning (15)

Every matrix the runtime executes has rows and columns that are multiples of 32 (head_dim = group size = 32, hidden 352 / 512 / 704, SVD rank 128; head removal and block dropping keep that), so no kernel ever takes a remainder path: 4-row NEON blocking, 16-lane INT8 vectors and the 32-value unpack groups always divide evenly.

Rows sweep (K = 256, NEON): cycles/MAC for N = 248 … 256 (multiples of 4 marked by the 4-row blocking).

| kernel | 248 ✓ | 249 | 250 | 251 | 252 ✓ | 253 | 254 | 255 | 256 ✓ |
|---|---|---|---|---|---|---|---|---|---|
| INT8 a8 | 0.380 | 0.397 | 0.383 | 0.380 | 0.388 | 0.378 | 0.385 | 0.386 | 0.375 |
| INT4 a8 | 0.434 | 0.435 | 0.437 | 0.437 | 0.433 | 0.438 | 0.440 | 0.433 | 0.435 |
| INT3 a8 | 0.792 | 0.798 | 0.793 | 0.799 | 0.792 | 0.792 | 0.801 | 0.795 | 0.793 |
| INT8 f32 | 1.141 | 1.159 | 1.142 | 1.141 | 1.156 | 1.137 | 1.144 | 1.145 | 1.133 |

FP32 K sweep (N = 256, NEON; K not a multiple of 8 hits the scalar tail):

| K | 248 ✓ | 249 | 250 | 251 | 252 | 253 | 254 | 255 | 256 ✓ |
|---|---|---|---|---|---|---|---|---|---|
| cycles/MAC | 0.737 | 0.844 | 0.812 | 0.814 | 0.729 | 0.808 | 0.783 | 0.864 | 0.784 |

Depth vs width at matched parameter count (8M F30, all INT8, no retraining):

| variant | block params (M) | ms/tok W-only | ms/tok A8 | A8 time saved | PPL (128 win) | KV ring KB |
|---|---|---|---|---|---|---|
| base | 7.225 | 7.236 | 3.759 | 0.0 % | 3.348 | 259.6 |
| depth_drop_block4 | 6.423 | 6.474 | 3.340 | 11.1 % | 5.502 | 230.8 |
| width_rm3heads_l1-8 | 6.439 | 6.302 | 3.097 | 17.6 % | 8.076 | 173.1 |
| depth_drop_block8 | 6.423 | 6.571 | 3.257 | 13.4 % | 5.260 | 230.8 |
| width_rm3heads_l0-7 | 6.439 | 7.026 | 3.139 | 16.5 % | 7.366 | 173.3 |

## 5. TinyML baseline: standard TFLite / TensorFlow Lite Micro

FP32 Step 0 models exported as a single-token decode step with the KV cache as input/output tensors (full 256-token FP32 or INT8 cache, static shapes). `dyn` = dynamic-range PTQ (INT8 weights), `int8` = full-integer PTQ (INT8 weights + activations + KV I/O). PPL on the first 128 held-out windows (Kaggle, TFLite interpreter); SAJA on the same 128 windows from the C runtime.

| model | deployment | model KB | PPL (128 win) | LiteRT/XNNPACK ms/tok | TFLM or SAJA ms/tok | arena KB |
|---|---|---|---|---|---|---|
| 1M | TFLite fp32 | 5254.5 | 4.918 | 9.471 | 6.237 | 2220.5 |
| 1M | TFLite dyn | 1430.8 | 4.922 | 8.679 | not supported | – |
| 1M | TFLite int8 | 1439.8 | 6.102 | 7.142 | 16.220 | 644.9 |
| 1M | SAJA esp32s3 (W-only / A8) | 4203.9 | 5.015 / 5.015 | – | 1.874 | 163.1 |
| 1M | SAJA F20 (W-only / A8) | 853.9 | 5.382 / 5.385 | – | 0.882 | 163.1 |
| 1M | SAJA F15 (W-only / A8) | 659.2 | 6.676 / 6.682 | – | 0.846 | 153.5 |
|  |  |  |  |  |  |  |
| 3M | TFLite fp32 | 13526.6 | 3.713 | 22.448 | 15.571 | 4863.2 |
| 3M | TFLite dyn | 3587.8 | 3.717 | 18.802 | not supported | – |
| 3M | TFLite int8 | 3600.9 | 4.541 | 16.380 | 35.744 | 1370.8 |
| 3M | SAJA esp32s3 (W-only / A8) | 6146.7 | 3.771 / 3.773 | – | 3.038 | 259.2 |
| 3M | SAJA F20 (W-only / A8) | 2378.7 | 3.914 / 3.916 | – | 1.694 | 259.2 |
| 3M | SAJA F15 (W-only / A8) | 1814.3 | 4.279 / 4.282 | – | 1.679 | 245.3 |
|  |  |  |  |  |  |  |
| 8M | TFLite fp32 | 32430.8 | 3.167 | 45.189 | 34.556 | 9563.3 |
| 8M | TFLite dyn | 8476.6 | 3.170 | 38.961 | not supported | – |
| 8M | TFLite int8 | 8495.9 | 4.568 | 32.407 | 72.424 | 2663.1 |
| 8M | SAJA esp32s3 (W-only / A8) | 6075.3 | 3.415 / 3.415 | – | 3.365 | 270.4 |
| 8M | SAJA F20 (W-only / A8) | 6075.3 | 3.415 / 3.415 | – | 3.325 | 270.4 |
| 8M | SAJA F15 (W-only / A8) | 4567.1 | 3.571 / 3.571 | – | 3.573 | 266.8 |
|  |  |  |  |  |  |  |

Keras FP32 vs FP32 `.tflite` PPL (export sanity check): 1M 4.9183 / 4.9183, 3M 3.7131 / 3.7131, 8M 3.1673 / 3.1673

## 6. Thermal state during the runs

22346 one-second samples: SoC temperature 41.9–84.7 °C (median 74.5 °C); firmware throttle flags seen: 0x0, 0x80000, 0x80008, 0xe0000, 0xe0008 (see below).

The first non-zero flag (`0x80000`, soft temperature limit occurred) appears at 16:16:05; the last timed measurement (bench, kbench, variants, TFLite / TFLM timing) finished at 15:52:54, so **every latency number above was measured without throttling**. After that only the untimed held-out PPL run was active: 3–4 parallel workers kept the passively cooled Pi at 80–84 °C, a heat guard paused the workers at 82 °C (continued at 72 °C), and the firmware's soft limit (bit 3, `0x80008`) capped the clock at times. A clock cap slows that run but cannot change its PPL values, so its `seconds` field is not a speed measurement.

## 7. What is and is not shown

* Measured on a **Pi 4 (Cortex-A72)**, not the Pi 3 B+ (Cortex-A53) of the device table; the A72 is an out-of-order core and much faster per clock, so these latencies are not Pi 3 B+ latencies.
* **ESP32-S3:** arena and file sizes are exact (same planner, same packed format), but no ESP-NN kernels, no CCOUNT cycles and no flash-streaming latency were measured (no board).
* TFLite Micro on a Cortex-A core runs its portable reference kernels (CMSIS-NN is Cortex-M only, ESP-NN Xtensa only), so its latency is the reference-kernel latency.
* The TFLite baseline uses the FP32 Step 0 models with TFLite's own quantizers; the −30 attention-mask bias (instead of −1e9) is the one change made so full-integer PTQ has a usable score scale.
