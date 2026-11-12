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

## Figures (`results/figures/`, each as PNG 300 dpi + PDF + SVG; made by `step_0/step0_figures.py`)

| File | Shows |
|---|---|
| `fig0_model_architecture` | Llama-style decoder block diagram + size table for 1M / 3M / 8M + llama2.c export layout |
| `fig1_training_curves` | training and validation loss per 1,000 steps for the three models (log scale) |
| `fig2_quality_and_storage` | A: held-out perplexity; B: file size at FP32 / INT8 / INT4 / INT3 vs the 6 MiB MCU budget |
| `fig3_parameter_breakdown` | parameters in the embedding, attention, MLP and norms (MLP is 51-63 %) |
| `fig4_latency_lut` | A: one 256->704 matvec at each bit-width on both CPUs; B: attention latency vs context and KV bit-width |
| `fig5_mcu_ram_budget` | RAM (KV cache + buffers) per model and KV scheme vs the 320 KiB MCU budget |
| `fig6_calibration_lengths` | token-length histogram of the 256 calibration stories |

Also visible in fig4 B: in this plain-C kernel, an INT8 KV cache makes attention *slower* than FP32
on the Kaggle CPU (191 vs 73 µs at 256 tokens), because every element is dequantized. The cache saves
memory, not time, unless the kernel works on the quantized values directly.

## Still open

- Run `python3 step0_build_lut.py --device rpi3bplus` on the Raspberry Pi; the ESP32-S3 LUT needs an ESP-IDF build of `lut_bench.c`.
- Confirm or change the F / S / T values in `device_budgets.json`.

## Presentation

`results/Step0_Presentation.pptx`: 12 slides with editable charts and speaker notes. It is built from these
results by `step_0/step0_make_ppt.py`.

`results/Step0_Model_Architecture.pptx`: 13-slide deck focused on the Model 0 architecture: design choices, sizing
rules, tensor shapes, attention and MLP blocks, parameter shares, decode cost, the .bin layout and export
verification. Built by `step_0/step0_make_arch_ppt.py`.

## k-means weight clustering (added 2026-11-12; design `step_0/CLUSTERING_PLAN.md`, tests `step_0/CLUSTERING_EXPERIMENTS.md`)

Every claim below was tested before it was written (experiments E1–E4); the first, untested version of this
section has been replaced.

**Setup**
- One float32 codebook per weight matrix, with k = 16 (4-bit index) or k = 8 (3-bit index). k-means runs to
  convergence (≤ 1,000 iterations; every matrix converged).
- Baselines: uniform symmetric INT4 / INT3 at group size 32, with float32 or float16 scales.
- Post-training, no fine-tuning. Quality simulated in TensorFlow on the 6,400 Step 0 validation windows.
- 95 % CIs: 1,000 bootstrap resamples of the windows, paired for the differences.

**Quality and size** (PPL with 95 % CI; MiB)

| Model | INT4 g32, fp16 scales | k-means 16 | INT3 g32, fp16 scales | k-means 8 |
|---|---|---|---|---|
| 1M | 7.20 [7.15, 7.26] · 0.58 | 7.27 [7.21, 7.33] · 0.51 | 14.66 [14.54, 14.78] · 0.45 | 12.27 [12.17, 12.37] · 0.39 |
| 3M | 5.17 [5.13, 5.20] · 1.64 | 5.28 [5.24, 5.32] · 1.47 | 8.15 [8.08, 8.21] · 1.28 | 7.86 [7.80, 7.92] · 1.10 |
| 8M | 4.29 [4.26, 4.33] · 4.18 | 4.40 [4.36, 4.43] · 3.72 | 5.58 [5.53, 5.62] · 3.25 | 6.14 [6.09, 6.19] · 2.79 |

- FP32: 6.34 / 4.81 / 4.11. INT8 g32: at most +0.002.
- float32 scales give the same PPL as float16 scales (paired CI includes 0), but cost 0.5 bit per weight more
  (INT4: 0.64 / 1.83 / 4.64 MiB).
- Full numbers: `results/clustering/summary.json`. Per-window NLL: `window_nll_<model>.npz`.

**Speed** (8M, ms per token, mean ± sd of 5 runs; dense, all weights in one format, single-threaded C on x86)

| Setup | FP32 | INT8 | INT4 | INT3 | k-means 16 | k-means 8 |
|---|---|---|---|---|---|---|
| Kaggle CPU, gcc | 9.01 ± 0.03 | 2.04 ± 0.06 | 8.97 ± 0.03 | 8.74 ± 0.04 | 5.68 ± 0.07 | 11.41 ± 0.08 |
| Kaggle CPU, zig cc | 9.80 ± 0.44 | 1.40 ± 0.05 | 1.87 ± 0.04 | 6.26 ± 0.24 | 5.59 ± 0.07 | 10.82 ± 0.04 |
| Local PC, zig cc | 9.53 ± 0.77 | 1.43 ± 0.10 | 2.13 ± 0.46 | 4.84 ± 0.49 | 5.92 ± 0.97 | 9.38 ± 0.77 |

Files: `results/latency_lut/timing_repeat_<device>.{json,csv}`.

**Claims, with the evidence behind them**

1. **Supported:** at INT3-like size, k-means 16 has much lower perplexity than INT3 g32 with float32 scales.
   - PPL(INT3) − PPL(k16) = +7.40 / +2.86 / +1.18, all 95 % CIs above 0.
   - The paired differences in claims 1, 2 and 4 use the 100-iteration k-means runs; the converged runs differ by
     at most 0.015 PPL (claim 5) and give the same signs.
   - Against INT3 with float16 scales, k16 is 0.47 MiB larger for 8M (3.72 vs 3.25).
2. **Corrected:** k-means 16 is *not* "near-INT4". It is measurably worse: PPL(k16) − PPL(INT4) = +0.08 / +0.13 /
   +0.11, all CIs above 0 (8M: 4.40 vs 4.29, +2.4 %).
3. **Corrected:** the size saving against INT4 is 11 % with float16 scales (8M: 3.72 vs 4.18 MiB), not 20 %.
   20 % holds only against float32 scales.
4. **Supported:** k-means 8 beats INT3 on 1M and 3M but loses on 8M. PPL(INT3) − PPL(k8) = +2.41 / +0.29 / −0.55,
   with each sign outside its CI. k8 is also the smallest file (2.79 MiB for 8M).
5. **Checked:** running k-means to convergence changes PPL by at most 0.015, compared with the 100-iteration cap.
   - k16 improved by 0.006–0.015.
   - k8 got 0.005–0.010 *worse*: lower weight error does not always mean lower perplexity.
   - Converged numbers are reported.
6. **Corrected:** "speed depends on the CPU" was wrong. On the *same* Kaggle CPU the order flips with the compiler:
   - gcc: k16 / INT4 = 0.57–0.65; k16 is faster in every run, because gcc's INT4 unpack loop is slow (8.97 ms).
   - zig cc: k16 / INT4 = 2.6–3.1; k16 is slower in every run (INT4 1.87 ms).
   - Local PC, zig cc: 2.2–3.1, slower.
   - The clustered kernel itself is about 5.6–5.9 ms everywhere.
   - Supported conclusion: the lookup matvec is **not** faster than a well-compiled INT4 kernel. It beats FP32, and
     INT3 / INT4 only when their kernels are poorly compiled. INT8 is the fastest in every setup.
7. **Supported, with a qualification:** the byte-pair lookup kernel (`lmatvec2`) is the fastest 4-bit clustered
   kernel in 177 of 180 shape-runs (Kaggle 120/120, local 57/60). For 3-bit indices, `cmatvec` wins in 161 of 180.
8. **Arithmetic, not a measurement:** the table lookup cuts multiplies per matvec from N·K to K·k (8M W1: 180,224 →
   4,096). It does not cut the N·K lookups and adds, which is why it is not faster.

**Not tested**
- No fine-tuning.
- No on-device timing (no Pi runs, user decision).
- Latency is a sum of measured kernels, not an end-to-end run.
- Kernels are scalar C; no NEON/AVX table-lookup instructions.
- Clustering is not yet in Steps 1–6.
