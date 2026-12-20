# Step 0 addition: SLM-Bench efficiency metrics for the base models and weight formats

Status: plan written 2026-11-23, before implementation. Results go to `step_0/results/slm_bench/`; every action
is logged in `STEP0_LOG.md`.

## Source and scope

- **Source:** SLM-Bench, "A Comprehensive Benchmark of Small Language Models on Environmental Impacts" (Findings of
  EMNLP 2025; arXiv 2508.15478 v2). It reports 11 metrics in three groups:
  - **Correctness:** accuracy, F1, BLEU, ROUGE, METEOR, perplexity.
  - **Computation:** runtime, FLOPs.
  - **Consumption:** energy (kWh, measured with **Zeus**), CO2 (kg, ML CO2 impact method), cost (USD).
- **Scope (user decision, 2026-11-23): efficiency metrics only.** That means the computation and consumption groups.
  - SLM-Bench's 23 task datasets are not used: our 1–8M TinyStories models (2,048-token vocabulary, 256-token
    context) would be at chance on most of them.
  - Correctness stays the Step 0 held-out perplexity, which is SLM-Bench's own perplexity metric applied to our data.

## What can and cannot be measured

- **GPU (TensorFlow, Kaggle T4):** only the **FP32** base models are measured.
  - The compressed formats exist in TensorFlow only as dequantized FP32 weights, so their GPU runtime and energy
    would equal FP32. Measuring them there would produce meaningless numbers, and is not done.
- **CPU (C kernels from `lut_bench.c`, Kaggle CPU):** the weight formats (FP32, INT8, INT4, INT3, k-means 16,
  k-means 8) really differ here, so the per-format comparison is made on the CPU.
- **No Raspberry Pi runs.**

## Workloads and metrics

| ID | Workload | Hardware | Models / formats | Runtime | FLOPs | Energy | CO2 | Cost |
|---|---|---|---|---|---|---|---|---|
| G1 | Generate 1,000 tokens (SLM-Bench App. F protocol) | T4 GPU | 1M / 3M / 8M, FP32 | measured | analytic | Zeus | CodeCarbon | from energy |
| G2 | Held-out evaluation: the 6,400 Step 0 windows (1.64M tokens) | T4 GPU | 1M / 3M / 8M, FP32 | measured | analytic | Zeus | CodeCarbon | from energy |
| G3 | Pre-training energy (SLM-Bench measures training) | T4 GPU | 1M / 3M / 8M | measured for 300 steps | analytic | Zeus, extrapolated to the published step count | CodeCarbon | from energy |
| C1 | Decode one token, all weights in one format | Kaggle CPU, gcc and zig cc | 1M / 3M / 8M × 6 formats | LUT sum (as in Step 0) | analytic (+ multiply count for lookups) | RAPL package power × time, if readable | from energy | from energy |

**G1 details**
- 1,000 new tokens as 4 stories of 250 tokens (the context is 256), greedy, batch 1.
- The TensorFlow model has no KV cache, so every step recomputes the prefix. FLOPs are counted for exactly that
  computation, and the deviation from SLM-Bench (which used cached decoding on an L4) is stated.

**G3 details**
- 300 steps with the Step 0 recipe: batch 128 × 256, mixed precision, one T4.
- Energy per step × the published steps (10k / 15k / 20k) = extrapolated pre-training energy. It is cross-checked
  against measured average power × the published training time (889 / 2,778 / 7,560 s).

**Metric definitions**
- **Runtime:** wall-clock seconds of the measured window, after one warm-up run.
- **FLOPs (analytic):** 2 × multiply-accumulates of all matmuls, plus attention (q·k and a·v). SLM-Bench used a
  platform built-in counter; the formula is stated.
- **Energy:**
  - GPU: Zeus `ZeusMonitor` (NVML energy counter). If Zeus fails, the NVML total-energy counter is read directly.
    The tool used is recorded.
  - CPU: Intel RAPL package energy (`/sys/class/powercap`). If it cannot be read on Kaggle, CPU energy is reported
    as **not measurable**, not estimated.
  - Idle power is measured for 30 s before the runs and reported, not subtracted.
- **CO2:** CodeCarbon's tracker for the same window, with its region and carbon intensity recorded. If CodeCarbon
  fails, CO2 = energy × the intensity CodeCarbon reports for the region, or the result is marked missing.
- **Cost:** energy (kWh) × an electricity price of USD 0.15/kWh. This is **an assumption, stated next to every cost
  figure**, and set in one place. Kaggle itself is free; SLM-Bench used its cloud bill.
- **Ranking:** SLM-Bench-style medals, per metric (gold = 3, silver = 2, bronze = 1):
  - G1–G3: across the 3 models.
  - C1: across the 6 formats per model.

## Claims to test (verdicts are filled in only from the results)

| # | Claim | Experiment | Accept if |
|---|---|---|---|
| S1 | Energy per generated token grows with model size on the GPU | G1, 3 repeats | 1M < 3M < 8M, with the repeat ranges not overlapping |
| S2 | Pre-training energy extrapolated from 300 steps agrees with the published run | G3 | Step-energy extrapolation and power × published time agree within 15 % |
| S3 | On the CPU, the per-token energy order of the formats follows their runtime order | C1, 5 repeats, RAPL | Same order in ≥ 4 of 5 repeats (only if RAPL is readable) |
| S4 | k-means 16 is not more energy-efficient per token than INT4 with a good compiler | C1, zig cc | Energy (or runtime, if no RAPL) k16 / INT4 > 1 in every repeat |
| S5 | INT8 is the most efficient format per token on the CPU | C1 | INT8 has the lowest energy (or runtime) in every repeat, both compilers |

**Verdicts (2026-11-23, notebook step0slmbench v1; details in `results/STEP0_RESULTS.md`)**

| # | Verdict | Evidence |
|---|---|---|
| S1 | supported | J/token 0.064–0.067 / 0.138–0.143 / 0.234–0.240 (1M / 3M / 8M) |
| S2 | supported for 3M, 8M; 1M invalid | 3.1 % / 4.1 %; 1M timing disk-bound (10.5× the published s/step), re-run not done |
| S3 | not testable | RAPL not readable on Kaggle |
| S4 | supported (runtime) | zig cc k16 ÷ INT4 = 2.64–3.27, > 1 in every repeat |
| S5 | supported (runtime) | INT8 fastest in 5 / 5 repeats, both compilers, all models |

## Files

| File | Change |
|---|---|
| `step0_slm_bench.py` (new) | G1–G3 on GPU and C1 on CPU; measurement helpers (Zeus / NVML / RAPL / CodeCarbon); writes `results/slm_bench/{summary.json, metrics.csv, medals.csv}` |
| `step0slmbench.ipynb` (new) | Kaggle notebook "step0slmbench": T4, internet on (pip `zeus`, `codecarbon`, `ziglang`); inputs `step-0-code` + the "step 0" output |
| `STEP0_LOG.md`, `results/STEP0_RESULTS.md` | log; a results section written only after the run |

## Limits, stated up front

- Efficiency only: no SLM-Bench task accuracy.
- GPU numbers are for FP32 TensorFlow, not for the compressed formats.
- CPU energy only if RAPL is readable on Kaggle.
- CO2 depends on CodeCarbon's region lookup for the Kaggle machine.
- Cost uses an assumed electricity price.
- Single-threaded scalar C kernels; no on-device (Pi) measurement.
