# Step 0 - Inputs and setup: results

Kaggle notebook **"step 0"** (sudhansubiswal5/step-0, version 2, GPU T4 x2, TF 2.21 / Keras 3.13),
finished 2026-11-10 15:14 IST after about 2 h 20 min. Code: `step_0/*.py`, data in `results/`.

## 1. Base models (llama2.c format)

Llama-style decoders (RMSNorm, RoPE, SwiGLU, tied classifier), 2,048-token BPE vocabulary,
context 256, pre-trained from scratch on TinyStories in TensorFlow, exported to llama2.c `.bin` (v0).

| Model | dim / layers / heads | Params | Steps x batch | Tokens | Train time | Held-out loss | Held-out PPL | .bin size |
|---|---|---|---|---|---|---|---|---|
| tinystories-1m | 128 / 4 / 4 | 1,066,112 | 10k x 128 | 328 M | 15 min | 7.609 -> **1.848** | 2015 -> **6.34** | 4.3 MB |
| tinystories-3m | 192 / 6 / 6 | 3,049,920 | 15k x 128 | 492 M | 46 min | 7.637 -> **1.571** | 2073 -> **4.81** | 12.2 MB |
| tinystories-8m | 256 / 9 / 8 | 7,754,496 | 20k x 128 | 655 M | 2 h 6 min | 7.643 -> **1.413** | 2086 -> **4.11** | 31.1 MB |

- Held-out = 6,400 fixed windows of 256 tokens from TinyStories validation (same for all models).
- Export check (all passed): the `.bin` reloaded and run through a NumPy port of llama2.c `run.c`
  matches the TensorFlow logits to <= 1.3e-5, with the same top-1 token at 100 % of positions.
- Train and validation loss stay close (8M: 1.379 vs 1.413), so there's no sign of overfitting.
- Greedy samples from "Once upon a time" are coherent stories for all three sizes; the 8M is the most consistent
  (`models/<name>/summary.json`).
- `.bin` files: `models/tinystories-{1m,3m,8m}.bin`, tokenizer: `data/tokenizer.bin` (run.c format).

## 2. Calibration data

- 256 stories drawn at random (seed 0) from the TinyStories train split and **removed from pre-training**.
- `data/calibration.npz`: `tokens` (256 x 256, BOS + story, zero-padded), `lengths`, `train_index`.
  Mean length 214 tokens; 76 stories are cut at 256 tokens. Text: `data/calibration_stories.jsonl`.
- Corpus: 2,119,233 train stories (544 M tokens), 21,990 validation stories (5.5 M tokens).
- run.c tokenizer port = SentencePiece on 200/200 validation stories, and decoding round-trips on 200/200.

## 3. Device budgets (`step_0/device_budgets.json`, starting values - edit as needed)

| Device | Storage F | RAM S | Latency T |
|---|---|---|---|
| Raspberry Pi 3 B+ | 32 MB | 64 MB | 25 ms/token |
| ESP32-S3 (512 KB SRAM, weights in flash) | 6 MB | 320 KB | 200 ms/token |

Budget check (`reports/budget_check.md` / `.csv`, uniform bit-widths):
- **Pi 3 B+**: every model fits F and S at every bit-width.
- **ESP32-S3**: RAM is the binding limit (KV cache + buffers).
  - 1M fits at any weight bit-width with an 8-bit KV cache.
  - 3M needs <= 8-bit weights, plus a 4-bit KV cache or a 64-token window.
  - 8M needs <= 4-bit weights and a 64-token KV window.
  - This is the gap that Steps 2 and 3 (allocation, KV compression) have to close.
- The latency column uses the Kaggle-CPU LUT as a stand-in, so it isn't a device measurement yet.

## 4. Latency LUT

354 decode kernels (matvec at 32/8/4/3 bits incl. head-pruned and SVD shapes, attention at
4 contexts x KV 32/8/4 bits, RMSNorm, RoPE, SwiGLU, embedding), single-threaded, median of 7 repeats.
Expanded to 1,807 per-layer rows (model x layer x option).

| Device | File | Dense FP32 ms/token (1M / 3M / 8M) | matvec 256x704 at FP32 / INT8 / INT4 / INT3 (us) |
|---|---|---|---|
| Kaggle CPU (Xeon, gcc) | `latency_lut/lut_kaggle_cpu_*` | 1.13 / 3.56 / 9.42 | 203 / 39 / 210 / 207 |
| This PC (Intel, zig cc) | `latency_lut/lut_local_pc_*` | 0.93 / 3.24 / 7.62 | 163 / 18 / 27 / 82 |

Finding: with plain-C kernels, INT4 / INT3 are **not** automatically faster than INT8, because unpacking
the bits costs time and the cost differs by CPU. That's why the allocation step needs the measured LUT and not
bit-width as a proxy for latency.

## Still open

- Run `python3 step0_build_lut.py --device rpi3bplus` on the Raspberry Pi; the ESP32-S3 LUT needs an ESP-IDF build of `lut_bench.c`.
- Confirm or change the F / S / T values in `device_budgets.json`.
