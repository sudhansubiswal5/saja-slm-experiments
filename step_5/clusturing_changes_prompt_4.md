# Clustering changes, prompt 4: hardware validation of clustering on the Raspberry Pi (Step 5)

Copy everything below the line into a new session, or use it as the spec for this step.
- **Earlier prompts:**
  - prompt 1 (Step 1): `clusturing_changes_prompt_1.md`;
  - prompt 2 (Step 2): `step_2/clusturing_changes_prompt_2.md`;
  - prompt 3 (validation of Step 2 and the Step 3 check): `clusturing_changes_prompt_3.md`.
- **Scope:**
  - on-device validation of k-means weight clustering: kernels, whole models, memory and PPL, on the Pi 4;
  - Step 4 is **not** modified (user decision, 2026-11-12);
  - every new file and result lives in `step_5/` only.

---

## Context

I am building **SAJA**: sensitivity-aware joint compression of decoder small language models for edge budgets, in
`C:\Users\sudha\Desktop\Llm_evaluation`. Every step has its own folder (`step_0/` … `step_6/`) with code, a Kaggle
notebook and a `results/` folder.

- **Base models:** self-trained Llama-style TinyStories 1M / 3M / 8M (llama2.c `.bin` in `step_0/results/models/`).
- **Clustering so far (all simulated, nothing on hardware):**
  - **Step 0:** whole-model k16 / k8 study (`step_0/CLUSTERING_EXPERIMENTS.md`).
    - **Quality:** k16 beats INT3 and is 0.08–0.13 PPL worse than INT4.
    - **Speed:** the k16 lookup kernel is **not** faster than a well-compiled INT4. On the same Kaggle x86 CPU,
      k16/INT4 = 0.6 with gcc but 3.0 with zig cc. The earlier result depended on the compiler.
  - **Step 1:** single-option sensitivity rows for k16 / k8 (`step_1/results/clustering/`). The codebooks are in
    `<model>/codebooks.npz`, one float32 codebook per matrix.
  - **Step 2:** clustering in the ILP (`step_2/results/clustering/`, Kaggle `step2cluster` v1).
    - **Gains:** lower held-out PPL at F15 / F12 on all models (8M F12 5.19 → 3.90 with fp32 scales). The choice is
      mostly MLP k16, and attention k16 in about 30 % of units.
    - **No gain:** at F30, on the Pi budget or on ESP32-S3.
    - **fp16 scales:** the gain shrinks 5–22× at F15 (gone for 8M) and survives at F12.
  - **Validation** (prompt 3, Kaggle `step2clusterval`): `--refine-both`, a second held-out set and Step 3 with
    clustering.
    - Results: `step_2/results/clustering_validation/` and `step_3/results/clustering/`.
    - **Read the verdicts V1–V5 first.** If that run is not downloaded or audited yet, finish it before starting here.
- **Step 4 is unchanged.** There is no clustered `.saja` format. The Step 4 files contain no clustering.
- **Step 5 (published, 2026-11-11):** a custom TinyML-style C runtime on the Pi.
  - **Code:**
    - `step_5/runtime/`: `kernels_scalar.c`, `kernels_neon.c`, `saja.c`, `main.c`, the `.sajb` format in `saja.h`;
    - `step5_export.py`: `.saja` → `.sajb`, the static arena planner and the KV ring;
    - `step5_pi.py`: the driver; `step5_report.py`;
    - `pi_scripts/heat_guard.sh`.
  - **Results:** `step_5/results/` (`STEP5_REPORT.md`, `pi/{validate,bench,kbench,ppl,...}`).
  - **What it showed:**
    - the C runtime reproduces Step 4 PPL to ≤ 0.001;
    - NEON kernel cycles per MAC for FP32 / INT8 / INT4 / INT3, W-only and A8;
    - ms/token per artifact;
    - every timed number was unthrottled.
  - It has **no clustered kernel and no clustered file**.
- **Hardware:**
  - **The board is a Raspberry Pi 4 Model B** (4× Cortex-A72 @ 1.8 GHz, 2 GB, gcc 14.2), not the Pi 3 B+ of the
    device table. Label every number "Pi 4 (Cortex-A72)".
  - **Access:** `rpi_access.md`. Key-only SSH: `ssh -i ~/.ssh/id_ed25519_rpi -o BatchMode=yes …`. Never type the
    password. The PC must be on NITD Wi-Fi, and the Pi's IP changes (MAC `DC-A6-32-F2-1D-B6`).
  - **ESP32-S3:** no board. ESP32 numbers stay computed (arena / file bytes), never measured.

## Open issues this prompt must close

1. **Clustering speed is known only on x86.** It flips with the compiler, and nobody has timed the lookup kernel on
   an ARM edge CPU.
2. **No clustered model has run on hardware.** The F15 / F12 PPL gains are simulated (TF `Evaluator`, `cb[idx]`).
3. **The runtime stores FP32 scales.** The fair fp16-scale baseline (R2) has never been built or run, and fp16
   rounding of the scales was never simulated.
4. **Drift check:** are the published Step 5 numbers still reproducible on the same board? This is the control for
   any new latency.

## Goal

Decide, with on-device evidence:
- whether the clustered kernels are correct;
- how fast they are on the Pi 4 compared with INT4 / INT8 / FP32 (and which x86 compiler the Pi ranking agrees with);
- whether clustered allocations give the simulated PPL on the device;
- whether the F15 / F12 gain holds on the device against the fp32- and fp16-scale baselines;
- what clustering costs in ms/token, file bytes and arena bytes.

End with a clear statement of what clustering is (and is not) on real hardware. Steps 4 and 6 are **not** changed by
this prompt; any consequence goes into the report as a finding.

## Rules I want followed

- **Write first:** `step_5/STEP5_CLUSTER_PLAN.md` (changes, experiments, checks, claims with pass rules), before any
  code change.
- **Experiment, then claim:**
  - No result without a measurement.
  - PPL differences: paired bootstrap 95 % CIs over windows (1,000 resamples, seed 0).
  - Kernel timings: median of ≥ 5 repeats, plus the spread (min–max).
  - Write "supported / corrected / rejected" next to each claim.
- **Do not modify Step 4** (`step_4/` code, files or results).
  - Clustered runtime files are a Step 5 **validation format** only: a new `.sajb` tensor kind, written by a new
    exporter from the Step 2 allocation JSON + the Step 1 codebooks + the Step 0 `.bin`.
  - The Step 2 / Step 3 code and published results are also not changed.
- **Keep the published runtime behaviour.**
  - Existing `.sajb` (version 1) files must load and give bit-identical logits with the new runtime.
  - Clustered kernels and the new tensor kind are additions; the default build and the default `main` path do not
    change.
- **Kaggle for TensorFlow and NumPy work:**
  - This means reference logits / PPL of every exported allocation with the Step 2 simulation, plus exporting the
    `.sajb` files if NumPy is not on the Pi.
  - Name the notebook `step5cluster`, with essential imports only, via the Kaggle CLI as before.
  - Code datasets: `step-0-code`, `step-2-code`, a new version of `step-5-code`.
  - Kernel sources: `step-0`, `step1`, `step1cluster`, `step2`, `step2cluster`, `step2clusterval`, `step4`, `step5`.
  - If it is stuck in "Queued", run it in the browser editor and Quick Save with "Save output for this version".
- **Pi runs:**
  - Start detached (`setsid nohup`) with `heat_guard.sh`.
  - Pin timing to core 3 with nothing else running.
  - Use at most 3 PPL workers.
  - Record the SoC temperature and throttle flags for every timed run. **A timed number counts only if the throttle
    flags were 0 during it**; otherwise repeat it after cooling.
- **Locally:** syntax checks and pure-Python checks only. This PC has no NumPy.
- **Log everything** in `step_5/STEP5_LOG.md`: decisions, commands, outcomes and dead ends.
- **Do not overwrite published results.**
  - Kaggle outputs: `step_5/results/kaggle/clustering/`.
  - Pi outputs: `step_5/results/pi/clustering/`.
  - Report: `step_5/results/clustering/`.
- **Commit** on `experiments` and push to `saja` only when I approve.

## Changes

1. **Clustered kernels** (`step_5/runtime/`, new functions):
   - **Formats:**
     - k16: 4-bit indices in the INT4 nibble layout (value i | value i+16), so the unpack is reused;
     - k8: 3-bit indices in the INT3 two-plane layout (u in [0, 7]);
     - one float32 codebook per matrix.
   - **Variants** (implement and time each):
     - (a) scalar gather `y += cb[idx] · x`;
     - (b) NEON: unpack the indices, gather the codebook into float lanes, FMA;
     - (c) centroid-bucket accumulation: per row, sum `x` per centroid, then k multiplies, `y = Σ_c cb[c] · s_c`.
       This is the "lookup" trick the clustering claim rests on.
   - **Activations:** FP32 (W-only, the arithmetic Step 2 simulated). An A8 variant is optional, reported
     separately.
2. **`.sajb` tensor kind `c`** (clustered: k, index bits, codebook offset), read by `saja.c`.
   - Version-1 files are unchanged.
   - `matvec` dispatches on the kind.
   - Optional: fp16 scales for INT matrices (opt-in tensor flag) for the fair R2 baseline.
3. **Exporter `step5_cluster_export.py`** (new; `step5_export.py` stays as it is):
   - **Inputs:** a Step 2 allocation (option names from the run JSON), the Step 0 `.bin` and the Step 1 codebooks.
   - **Packing:**
     - non-clustered matrices are quantized exactly like the Step 2 `Evaluator` (`quantize`, group 32, RTN);
     - head removal and SVD are as in the allocation;
     - clustered matrices are `assign_nearest` with the Step 1 codebook.
   - Same arena planner and KV ring as `step5_export.py`.
   - **Asserts:**
     - the dequantized weights equal the Step 2 `Evaluator.layer_mats` output (max |Δ| = 0);
     - the tensor bytes equal the Step 2 storage model (`n·log2(k)/8 + 4k` per clustered matrix, Step 2 scale bytes
       for INT matrices).
4. **Kernel bench** (`kbench` extension): cycles/MAC (PMU) for k16 / k8 variants (a)–(c) next to the published FP32 /
   INT8 / INT4 / INT3 rows, on the same shapes as `STEP5_REPORT.md` §3.
5. **Portable LUT on the Pi** (`step_0/lut_bench.c` via `step0_build_lut.py --compiler gcc --device rpi4_gcc --out-dir
   <pi results>`; Step 0 code unchanged):
   - It gives Pi rows for every Step 2 option, including `wk16` / `wk8`, directly comparable with the Kaggle gcc /
     zig cc LUTs.
   - If zig is available on the Pi, add `--compiler zig` as well.

## Artifacts to build (all from Step 2, no Step 4 KD; same budgets)

| Pair | Off (no clustering) | On (clustering) | Scales | Budgets | Purpose |
|---|---|---|---|---|---|
| P1 | step2cluster `R0` `ilp_refined` | `R1_both` `ilp_refined_both` (prompt 3) | fp32 | F15, F12 (F20 optional) | H3, H4 |
| P2 | `R2off` `ilp_refined` | `R2on_both` `ilp_refined_both` | fp16 (needs change 2, optional part) | F15, F12 | H3b (fair baseline) |
| P3 | Step 3 `off` selection | Step 3 `on` selection (only if V4 was "corrected") | fp32 | ESP32-S3 | memory only (computed) |

- **All 3 models.**
- **Controls:** 3 published Step 5 artifacts per model (`esp32s3`, `F15`, `F12`), re-run unchanged.

## Experiments and claims

**Checks first:**

| # | Check | Pass rule |
|---|---|---|
| HK1 | The published `.sajb` files with the new runtime (control) | logits bit-identical to `results/pi/validate`; ms/token within ±5 % of `STEP5_REPORT.md` §3 (unthrottled) |
| HK2 | Clustered kernels (scalar, NEON, bucket) vs a float reference `W = cb[idx]` on random shapes | max \|Δy\| ≤ 1e-5 · ‖y‖∞ |
| HK3 | Exported weights = Step 2 `Evaluator` weights; file tensor bytes = Step 2 storage model (+ the `.sajb` metadata, reported apart) | max \|Δ\| = 0; byte equality |
| HK4 | Device PPL of every exported allocation vs the Kaggle TF simulation (512 windows; second set if time) | \|ΔPPL\| ≤ 0.005, greedy-token agreement ≥ 99.5 % |
| HK5 | Thermal | throttle flags 0 for every timed number |
| HK6 | Pure-Python audit of all new results (PPL from per-window NLL, CIs, bytes, quoted numbers) | no problems |

- **If HK1–HK3 fail:** stop and report.

**Claims:**

| # | Claim | Experiment | Supported if | Otherwise |
|---|---|---|---|---|
| H1 | On the Pi 4 the best k16 kernel is not slower than INT4 (W-only) per MAC | kbench, all shapes, median of ≥ 5 | k16 / INT4 cycles-per-MAC ratio ≤ 1.0 on ≥ 75 % of shapes | corrected with the ratios (and the same for k8 vs INT3) |
| H2 | The Pi ranking of k16 vs INT4 / INT8 agrees with the zig cc LUT, not the gcc LUT | Pi LUT (`rpi4_gcc`) vs `kaggle_cpu` (gcc) and `kaggle_cpu_zig` | the Pi k16/INT4 whole-model ratio is on the same side of 1 as zig cc | corrected: which x86 LUT the Pi agrees with |
| H3 | The clustering PPL gain holds on the device | P1: device PPL(on) − device PPL(off), paired over windows, F15 / F12, 3 models | CI < 0 in every case, and within 0.005 of the simulated difference | corrected with the cases |
| H3b | It also holds against the fp16-scale baseline on the device | P2, same test | CI < 0 at F12 on all 3 models | corrected (or "not run" if fp16 scales are not implemented) |
| H4 | Clustering costs ≤ 10 % ms/token at the same budget | P1 / P2: ms/token on vs off, NEON W-only, one core, median of ≥ 5 | (on − off) / off ≤ 0.10 on every pair | corrected with the measured costs |
| H5 | Clustered files and arenas are as predicted and fit the budgets | P1 / P2 / P3: file bytes, arena bytes, peak RSS (`/proc/self/status` VmHWM) | file bytes = Step 2 model + metadata; arena = planner; the ESP32 rows fit 6 MiB / 320 KB (computed) | corrected with the overshoot |

## Report

Write `step_5/results/clustering/STEP5_CLUSTER_RESULTS.md` (hand-written, every number traceable) and
`STEP5_CLUSTER_REPORT.md` (generated) with:
- the board, OS, compiler, flags, clock and thermal state;
- the check table HK1–HK6;
- **Kernels:** cycles/MAC for FP32 / INT8 / INT4 / INT3 / k16 / k8 (all variants) per shape. Also Pi LUT vs Kaggle
  gcc / zig cc whole-model ratios.
- **Per model and pair:**
  - device PPL (512 windows) with CIs vs the simulated PPL;
  - the paired on − off difference;
  - ms/token, file bytes, arena bytes, peak RSS;
  - the clustered units.
- the control rows (published Step 5 artifacts re-run);
- every claim with a verdict;
- a short "what this means" section: is clustering a storage-only result, a speed result, or both, on the Pi 4?
  What stays untested (ESP32-S3, Pi 3 B+ / Cortex-A53, A8 clustered kernels if not done)?

## Store the results

| What | Where |
|---|---|
| Plan | `step_5/STEP5_CLUSTER_PLAN.md` |
| Log | `step_5/STEP5_LOG.md` (new section "Clustering hardware validation") |
| New code | `step_5/runtime/` (additions only), `step_5/step5_cluster_export.py`, `step_5/step5_cluster_report.py`, `step_5/step5cluster.ipynb` |
| Kaggle outputs (references, exported `.sajb`) | `step_5/results/kaggle/clustering/` |
| Pi raw results (kbench, LUT, validate, bench, ppl, thermal) | `step_5/results/pi/clustering/` (no `*.npy` reference caches; they are regenerable) |
| Reports, CSVs, verdicts, audit | `step_5/results/clustering/` (+ `audit/`) |
| GitHub | branch `experiments` → remote `saja`, after my approval; README updated |

Published results (`step_5/results/{pi,kaggle}/*` outside `clustering/`, `STEP5_REPORT.md`, `summary.csv`) must stay
byte-identical. Check this with `git diff`.

## Done when

- [ ] `step_5/STEP5_CLUSTER_PLAN.md` is written before any code change.
- [ ] HK1–HK6 pass, or a failed check is reported and the run stopped.
- [ ] H1–H5 have verdicts; every number is traceable to a results file.
- [ ] Nothing published is overwritten; Step 4 is untouched; the log is complete; committed / pushed only on my
  approval.
- [ ] A short closing summary for me:
  - is the clustered kernel faster or slower than INT4 on the Pi 4, and by how much;
  - does the F15 / F12 PPL gain hold on the device (fp32 and fp16 baselines);
  - what clustering costs in ms/token and bytes;
  - what is still untested.
