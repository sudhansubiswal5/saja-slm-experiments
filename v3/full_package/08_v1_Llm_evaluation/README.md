# SAJA: Sensitivity-Aware Joint Compression Allocation for Small Language Models on Edge Devices (experiments)

This repository holds the code, logs and results for the experiments behind the paper *Sensitivity-Aware Joint
Compression Allocation for Decoder Small Language Models under Edge Device Budgets*. It also has the Raspberry Pi
runtime and scripts needed to reproduce the on-device measurements.

Three Llama-style decoders (1M / 3M / 8M parameters) are trained from scratch on TinyStories. Each one is compressed to
fit two device budgets:

- **Raspberry Pi 3 B+** (budget used for allocation): 32 MB storage, 64 MB RAM, 25 ms/token. All timings were measured
  on a Raspberry Pi 4 instead (see the note in Step 5).
- **ESP32-S3**: 6 MB flash, 320 KB SRAM, 200 ms/token.

The compression choices are per-layer weight bit-width, attention-head pruning, MLP SVD rank, block drop and the
KV-cache scheme. One exact ILP picks all of them together from forward-only sensitivity scores.

Each step was run as a Kaggle notebook (TensorFlow, GPU T4 x2). Steps 5 and 6 also ran on a Raspberry Pi 4.

## Repository layout

| Folder | Step | What it contains |
|---|---|---|
| [`step_0/`](step_0) | Inputs and setup | Model training, llama2.c export, calibration set, device budgets, latency LUT |
| [`step_1/`](step_1) | N1: sensitivity profiling | Forward-only sensitivity table S(l, o), Hessian traces, Spearman validation |
| [`step_2/`](step_2) | N2: joint allocation | Exact ILP (OR-Tools + SCIP) + greedy PPL refinement for every budget scenario |
| [`step_3/`](step_3) | N3: KV-cache compression | Per-channel INT4 keys + INT8 outliers, attention sinks + ring window, re-allocation |
| [`step_4/`](step_4) | Assembly + KD | Packed `.saja` model files, NumPy reference decoder, optional KD recovery |
| [`step_5/`](step_5) | N4: edge deployment | C runtime (scalar + NEON), static memory planner, Pi 4 measurements, TFLite/TFLM baseline |
| [`step_6/`](step_6) | Revision experiments (Tier 1) | Extra proxies, multi-layer fidelity, Hessian-ILP baseline, joint vs sequential, bootstrap CIs |
| [`rpi_access.md`](rpi_access.md) | Pi | Board, OS, SSH and safe-shutdown notes for the Raspberry Pi used |

Each step folder has the scripts (`stepN_*.py`, `stepN_config.py`), the Kaggle notebook (`stepN.ipynb`) and a
`results/` folder. The summary of each step is in `results/STEPN_RESULTS.md` and the full tables are in
`results/STEPN_REPORT.md`. Steps 5 and 6 also have a work log (`STEP5_LOG.md`, `STEP6_LOG.md`) that records every
action, decision and dead end.

## Headline results

Held-out perplexity (PPL) is measured on 512 windows of 256 tokens from TinyStories validation (131k tokens). FP32
baselines: **5.575 / 4.197 / 3.564** (1M / 3M / 8M).

### Step 0: base models

| Model | dim / layers / heads | Params | Held-out PPL (Step 0 eval) | `.bin` size |
|---|---|---|---|---|
| tinystories-1m | 128 / 4 / 4 | 1.07 M | 6.34 | 4.3 MB |
| tinystories-3m | 192 / 6 / 6 | 3.05 M | 4.81 | 12.2 MB |
| tinystories-8m | 256 / 9 / 8 | 7.75 M | 4.11 | 31.1 MB |

The Step 0 and Step 1 PPL values differ because they use different windows and precision; all later steps use the
Step 1 baseline. On the ESP32-S3, RAM is the binding limit: the 8M model needs ≤ 4-bit weights and a 64-token KV
window even before any optimisation.

### Step 1: forward-only sensitivity

The output-logit error S(l, o) ranks the single-option damage almost exactly like the measured ΔPPL:

| Score | ρ vs ΔPPL (1M / 3M / 8M) | ρ vs Hessian score |
|---|---|---|
| **S (out_err)** | **0.988 / 0.987 / 0.979** | 0.939 / 0.928 / 0.913 |
| Hessian score (HAWQ-V2 style) | 0.955 / 0.947 / 0.932 | – |

With only 8–16 calibration stories, S keeps ρ ≥ 0.98. That costs 6–8× less than the Hessian traces and 7–36× less
than measuring ΔPPL.

**Weight clustering (k-means, one float32 codebook per matrix).** In Step 0 (whole model), k16 trails INT4 by +0.08
to +0.13 PPL at about 11 % less storage than INT4 with float16 scales. It is not faster than a well-compiled INT4
kernel. In Step 1 (single options, `step_1/results/clustering/STEP1_CLUSTER_RESULTS.md`):
- **k8 beats w3** in the MLP and the head on all three models; in attention it loses on 3M and 8M.
- **k16 is never better than w4.**
- **S predicts the cluster rows' ΔPPL** with ρ 0.994 / 0.979 / 0.965.

In Step 2 (joint allocation with clustered options, `step_2/results/clustering/STEP2_CLUSTER_RESULTS.md`):
- **Lower held-out PPL at tight storage budgets** on all three models, with paired 95 % CIs below 0. For example,
  8M at F12 goes from 5.19 to 3.90, and 3M at F15 from 4.77 to 4.46.
- **No change** at F30, on the Pi budget, or on the MCU budget, where RAM / KV binds.
- **Format used:** mostly MLP k16 (47 of 83 clustered units), and attention k16 in 25.
- **With float16 INT scales:** the gain is 5–22× smaller at F15 (lost for 8M) and survives at F12.
- **With a zig cc LUT:** clustering gives no latency-scenario gain. The gcc gains come from gcc's slow INT4 kernel.

Validation (`step_2/results/clustering_validation/STEP2_CLUSTER_VALIDATION.md`, Kaggle `step2clusterval`):
- **Refinement fix:** refining from both the clustering-on and the clustering-off ILP solutions (`--refine-both`)
  removes the one loss (8M ESP32-S3 kv4, +0.47 → 0). Clustering is then never worse.
- **Replicates on unseen data:** the gains hold on Step 0 validation windows 512–6,399, which were never used for
  selection. With float16 scales, F12 changes by −3.27 / −1.00 / −0.36 PPL, all with CIs below 0, and there are no
  sign flips.
- **Fair baseline:** with float16 scales, 31 / 27 / 25 % of the float32-scale gain remains at F12.
- **Step 3 with clustering** (`step_3/results/clustering/STEP3_CLUSTER_RESULTS.md`):
  - unchanged for 1M and 3M;
  - for 8M, −0.016 PPL with 5 k16 units, leaving 2,020 B under the 6 MiB budget.

Clustering is not part of Steps 4–6: the Step 4 files are unchanged, by decision.

**Hardware validation on the Raspberry Pi 4** (`step_5/results/clustering/STEP5_CLUSTER_RESULTS.md`, plan
`step_5/STEP5_CLUSTER_PLAN.md`):
- **Setup:** clustered kernels and a Step 5-only `.sajb` v2 format; the published runtime is unchanged, and the
  published files give bit-identical logits. Checks HK1–HK6 pass.
- **Correctness:** the device PPL of all 24 Step 2 allocations equals the simulation, with identical greedy tokens.
- **Kernel speed:** the NEON table-lookup k16 kernel runs at INT4 speed (0.95–1.00 cycles/MAC ratio), and k8 at
  ~0.9× INT3. The centroid-bucket "lookup" kernel is ~4× slower. So clustering is a storage / quality result, not a
  kernel speed-up.
- **Quality gain:** the F15 / F12 PPL gain holds on the device against fp32 scales (6 / 6), and against fp16 scales
  at F12 (3 / 3). There is no clear gain at 8M F15 with fp16 scales.
- **Cost:** ≤ +1.4 % ms/token. At F12 the clustered allocations are 8–13 % faster, because k16 replaces INT3.
- **ESP32-S3 (computed):** the clustered 8M file is 28,992 B over 6 MiB, because of ~31 KB of runtime metadata
  that Step 2's storage model leaves out.

### Step 2: joint ILP vs uniform quantization (held-out PPL)

| Model | Budget | Uniform | ILP + refine |
|---|---|---|---|
| 1M | F = 15 % | 12.885 (INT3) | **7.332** |
| 3M | F = 15 % | 7.078 (INT3) | **4.773** |
| 8M | F = 15 % | 4.837 (INT3) | **3.801** |
| 8M | F = 12 % | none fits | **5.185** |
| 8M | ESP32-S3, KV INT4 | none fits | **6.207** |

The ILP beats uniform quantization at every budget. Refinement on end-to-end PPL helps in 11 of 24 scenarios,
mostly under the tightest budgets.

### Step 3: KV cache

- An INT8 KV cache costs no PPL.
- At INT4, per-channel keys with 1/16 INT8 outlier channels halve the error of per-token INT4 keys.
- A bounded cache (4 sinks + 60/124-token ring window) keeps PPL flat over 2,048 tokens (8× the trained context)
  with about 100× less memory. A full cache breaks down past 256 tokens: 8M PPL rises to 53.
- **8M on the ESP32-S3: ΔPPL drops from +2.82 to +0.28** (PPL 3.848), because the bounded cache leaves enough RAM to
  keep every attention head.

### Step 4: packed model files

The 21 `.saja` files match Steps 2 and 3 exactly: weights read back bit-identical and PPL is equal. The ESP32-S3 files
are 4.07 / 5.99 / 5.92 MB. KD recovery (reported separately from the training-free results) closes 25–92 % of the
gap to FP32. Example: 8M ESP32-S3, 3.848 → 3.775.

### Step 5: Raspberry Pi 4 (one Cortex-A72 core, NEON, INT8 activations)

| Model | Config | ms/token | tok/s | Arena KB | Held-out PPL |
|---|---|---|---|---|---|
| 1M | F20 | 0.882 | 1133 | 163 | 6.116 |
| 3M | esp32s3 | 3.038 | 329 | 259 | 4.271 |
| 8M | esp32s3 | 3.365 | 297 | 270 | 3.848 |
| 8M | rpi3bplus_kv8 (FP32 weights) | 11.769 | 85 | 1237 | 3.564 |

- The C runtime reproduces Step 4 exactly: argmax agreement 99.4–100 % and identical held-out PPL. INT8 activations
  cost ≤ 0.13 % PPL.
- NEON kernels are 1.3–9.4× faster than scalar code, and every configuration is far under the 25 ms/token budget.
- The ring-buffer KV cache keeps latency and memory flat over 1,024 generated tokens.
- Baseline at the same 128 windows (8M): TFLite full-INT8 PTQ reaches PPL 4.568 and runs at 72.4 ms/token on TFLM
  (reference kernels) with a 2.6 MB arena. SAJA esp32s3 reaches 3.415 at 3.37 ms/token with a 270 KB arena.
- Every latency number was taken before the Pi reached its soft thermal limit (thermal log in
  `step_5/results/pi/thermal_log.csv`).

### Step 6: revision experiments (Tier 1)

- **Other proxies:** KL(logits) ranks options even better than S (ρ 0.996–0.997) at the same cost. Fisher, Hessian,
  weight-MSE and saliency follow, and a random proxy gives ρ ≈ 0.
- **Multi-layer fidelity:** summed S ranks allocations across budgets with ρ 0.98–0.99. Within the tightest budget
  (F12) it ranks them weakly (ρ 0.67–0.78), which is where refinement helps.
- **Hessian-trace ILP baseline:** ties at F30 / F20 and at the MCU budget. It loses clearly at F12
  (8M 6.15 vs 5.18) and under the latency constraint (8M 763.9 vs 7.75).
- **Joint vs sequential:** weights→cache and cache→weights give the same result as joint at the MCU budget. The
  ESP32 gain comes from the bounded per-channel cache design.
- **Exact runtime-file size model** (`step_6/runtime_size.py`): matches all 35 runtime files to the byte. The 3M
  ESP32 file is re-solved to 5,870,272 B, which now fits under 6 MB.
- **Error bars:** 95 % bootstrap CIs are about ±2.5 % of PPL. SAJA beats uniform quantization with P = 1.0, and
  every KD gain is significant.
- **Pi re-validation of the re-solved ESP32-S3 files** (Raspberry Pi 4, one core; full held-out set):

  | File | Runtime file B | Arena B | NEON+A8 ms/token | PPL simulated | PPL on Pi (W-only / A8) |
  |---|---|---|---|---|---|
  | 1M esp32s3_v6 (K8/V8 full context) | 4,304,576 | 288,144 | 1.805 | 5.5753 | 5.5753 / 5.5753 |
  | 1M esp32s3_v6_bounded (K8/V8, 4 + 252) | 4,304,576 | 291,984 | 1.800 | 5.5818 | 5.5818 / 5.5818 |
  | 3M esp32s3_v6 (K4/V8, 4 + 124) | 5,870,272 | 265,376 | 2.794 | 4.2715 | 4.2715 / 4.2722 |

  All three files fit the ESP32-S3 budget (runtime file ≤ 6 MiB, arena < 320 KiB). With FP32 activations (W-only),
  the PPL on the Pi equals the simulated PPL. The timings were taken before any thermal throttling. The first
  throttle flag appeared later, during the PPL run, which is not timed.

## Reproducing

### Kaggle steps (0–4, 5 export, 6)

Each `stepN.ipynb` was run on Kaggle (GPU T4 x2, TF 2.21 / Keras 3.13). Each notebook takes the earlier steps'
notebook outputs plus a `step-N-code` dataset made from this folder's `.py` files. The work was run only on Kaggle:
there is no local TensorFlow setup. The step reports name the exact notebook versions and inputs.

### Raspberry Pi (Steps 5 and 6)

Device: Raspberry Pi 4 Model B (4× Cortex-A72 @ 1.8 GHz, 2 GB), Raspberry Pi OS 64-bit (kernel 6.18), gcc 14.2.
Board and access notes: [`rpi_access.md`](rpi_access.md).

1. Copy `step_5/` to `~/saja/step_5` on the Pi. Also copy the `.saja` files (`step_4/results/<model>/artifacts/`)
   and the evaluation windows (`step_1/results/data/eval_windows.npz`).
2. Build the runtime:

   ```bash
   cd ~/saja/step_5/runtime && make
   ```

3. Run the phases of `step5_pi.py`: `export` → `validate` → `bench` → `kbench` → `variants` → `sample` → `mem` →
   `baseline` → `ppl`. The chaining scripts are in [`step_5/pi_scripts/`](step_5/pi_scripts):
   `phase2.sh`, `phase3.sh`, `heat_guard.sh` (pauses the workers at 82 °C) and `stop_at20.sh`.
   `step_5/tools/pi_monitor.py` shows progress and temperature.
4. TFLite Micro baseline: `step_5/tflm/tflm_run.cc`. LiteRT/XNNPACK baseline: `step_5/step5_litert.py`.
5. Step 6 re-validation of the re-solved files: `step_6/step6_pi.sh` (with `heat_guard6.sh`).

Timing protocol: core 3 pinned, 0.5 s warm-up, median of 5 runs of 256 greedy tokens, cycles from the Cortex-A72 PMU.

## Raw results included

| Kind | Where |
|---|---|
| Trained models (llama2.c `.bin`) + tokenizer | `step_0/results/models/`, `step_0/results/data/` |
| Latency LUTs | `step_0/results/latency_lut/` |
| Sensitivity tables | `step_1/results/<model>/sensitivity_table.csv` |
| Weight clustering (Step 0 whole-model, Step 1 single options, Step 2 allocation runs R0–R4 and their validation, Step 3 re-solve; codebooks, per-window NLL) | `step_0/results/clustering/`, `step_1/results/clustering/`, `step_2/results/clustering/`, `step_2/results/clustering_validation/`, `step_3/results/clustering/` |
| Allocations per scenario | `step_2/results/<model>/<scenario>.json` |
| KV schemes for assembly | `step_3/results/<model>/kv_for_step4_esp32s3.json` |
| Packed compressed models | `step_4/results/<model>/artifacts/*.saja`, `step_6/results/<model>/artifacts/*_v6.saja` |
| TFLite baseline models | `step_5/results/kaggle/step_5_results/tflite/` |
| Pi measurements (JSON + logs) | `step_5/results/pi/`, `step_6/results/pi/results6/` (complete Step 6 run; `_snapshot_2329/` is a partial copy made mid-run) |
| Clustering hardware validation (exported `.sajb` + simulation references; Pi kbench, LUT, bench, PPL; report, verdicts, audit) | `step_5/results/kaggle/clustering/`, `step_5/results/pi/clustering/`, `step_5/results/clustering/` |
| Per-window NLL for bootstrap CIs | `step_6/results/<model>/perwin.npz` |
| Kaggle / GPU logs | `step_*/results/*.log` |

Left out to keep the repository small, all of them can be regenerated:

- the Pi reference-logit dumps (`step_5/results/pi/validate/ref/*.npy`, 137 MB), which `step5_pi.py validate`
  rebuilds;
- `step_5_results.zip`, a copy of the extracted `step_5/results/kaggle/step_5_results/`;
- the Step 0 local smoke-test Keras weights.

## Evidence limits

- On-device latencies are **Raspberry Pi 4 (Cortex-A72)** numbers, not Pi 3 B+ (Cortex-A53) numbers.
- No ESP32-S3 board was used. For the ESP32-S3 only exact byte counts (flash file, SRAM arena) are reported; there
  are no latency or cycle measurements.
- The Step 2 latency constraints use a Kaggle-CPU latency LUT as a proxy.
- KD results are reported separately from the training-free results.
- The Step 6 findings (KL is a better proxy than S; joint and sequential give the same result; the Hessian ILP ties
  at mild budgets) are not yet reflected in the paper.
