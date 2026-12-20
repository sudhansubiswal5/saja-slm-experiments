# Step 5 clustering hardware validation: plan (prompt 4)

Spec: `clusturing_changes_prompt_4.md`. Written **before any code change** (2026-11-12). The log is in
`STEP5_LOG.md`, section "Clustering hardware validation".

**Prerequisite met:** prompt 3 (Kaggle `step2clusterval` v1) is downloaded and audited:
- `step_2/results/clustering_validation/STEP2_CLUSTER_VALIDATION.md`, `step_3/results/clustering/`;
- V1 supported, V2 supported, V3 supported on 2 / 3 models, V4 corrected for 8M, V5 corrected;
- V-K1–V-K5 pass.

**Not touched:** `step_4/`, the Step 2 / Step 3 code and results, the published Step 5 runtime behaviour, and the
published Step 5 results. All new outputs go under `clustering/` folders.

## 1. What changes, and why each change is safe

### 1.1 `.sajb` version 2 (additions only)

The file layout and the TensorDesc stay as they are (`<40s6I>`: name, kind, bits, rows, cols, off, scale_off). There
are new **kinds**, and a new **KV mode**:

| Addition | Encoding | Used by |
|---|---|---|
| kind 3 `c`: clustered matrix | `bits` = index bits (4 → k16, 3 → k8; k = 2^bits); `off` = index codes; `scale_off` = float32 codebook of k values, sorted ascending (`assign_nearest` order) | P1 / P2 / P3 "on" |
| kind 4 `qh`: INT matrix with fp16 scales | as kind 1 (`q`), but the scales are IEEE fp16, `[rows][K/32]` | P2 (fair fp16-scale baseline) |
| KV `k_bits = v_bits = 32` | FP32 keys / values, full cache, no key scales | every PPL artifact (see 1.4) |

- **Index layouts (reusing the existing unpack layouts):**
  - k16: the INT4 nibble layout, unsigned (byte i = idx i | idx i+16 << 4).
  - k8: the INT3 two-plane layout with u = idx in [0, 7] (INT3 uses u = q + 3 in [0, 6]).
- **Version rule:** a file is written as version 2 only if it uses one of the additions above; otherwise it is
  version 1, exactly as before.
- **Loader:** the loader accepts versions 1 and 2. The version-1 code paths are not edited; new branches are only
  reached for the new kinds and for KV bits 32.
- **Check:** HK1 proves the v1 paths are unchanged (bit-identical logits, old binary vs new binary).

### 1.2 Clustered kernels (`step_5/runtime/`, new functions, W-only = FP32 activations)

| Variant | What it does | Where |
|---|---|---|
| (a) `gather` | scalar: per weight, unpack the index, `acc += cb[idx] * x` | `kernels_scalar.c` |
| (b) `tbl` | NEON: unpack 16 indices into a byte vector; gather the 4 bytes of each float32 centroid with 4 `vqtbl1q_u8` lookups on byte planes of the codebook; zip them into 4 float lanes; FMA with x (4 rows per pass, like `mv_qf`) | `kernels_neon.c` |
| (c) `bucket` | centroid-bucket accumulation: per row `s[c] += x[i]` for c = idx[i], then `y = Σ_c cb[c] · s[c]` (k multiplies per row) | `kernels_scalar.c` |

- **Kernel choice:** set with `--ckern gather|tbl|bucket`. The default is `tbl` with `--impl neon`, and `gather` with
  `--impl scalar`.
- **Not implemented, with the reason recorded:**
  - **A NEON form of (c):** NEON has no scatter-add. A mask form costs about k compare-and-accumulate steps per weight
    (16× the work of (b) for k16), so it cannot be the fast path.
  - **An A8 clustered kernel:** optional in the spec, and not done.
- **fp16-scale INT kernels:**
  - **Kernels:** `mv_qf` variants that read `__fp16` scales (an always-inline flag, so the same code as the fp32-scale
    kernels).
  - **Coverage:** scalar and NEON, W-only. The embedding row lookup supports `c` and `qh`.
- **Self-test (`saja ktest`, HK2):**
  - Random shapes, codes and codebooks; every variant is compared with a double-precision reference `W = cb[idx]`
    (`qh` against `W = q · (float)fp16(s)`).
  - It prints the max |Δy| / ‖y‖∞.

### 1.3 Exporter `step5_cluster_export.py` (new; `step5_export.py` unchanged)

**Inputs:**
- a Step 2 run JSON and method (`ilp_refined` / `ilp_refined_both`);
- the Step 0 `.bin`;
- the Step 1 `codebooks.npz`;
- the head order from Step 1 `summary.json`.

**Packing** (codes are computed with the Step 2 functions, imported from `step2_allocate.py`):

| Matrix | Packing |
|---|---|
| INT b | `quantize`'s codes `q = clip(round(w / s), ±qmax)` with `s = max|w_g| / qmax` (`s == 0 → 1`); scales fp32. For P2, `s16 = fp16(s)` and `q = clip(round(w / s16))` (see 1.5). |
| clustered k | `idx, cb = assign_nearest(w, codebook)`, the sorted codebook stored |
| heads removed (Step 2 `heads_removed`) | rows of wq / wk / wv and the matching 32-column group of wo physically removed (Step 2 zeroes them: same arithmetic, head_dim = group size) |
| SVD rank r | `us = U·S`, `vt` from `Evaluator._svd`; each factor quantized separately (Step 2 `quantize(us) @ quantize(vt)`) |
| dropped block | not written (`live = 0`) |
| tied embedding / classifier | the head option (`w32` / `w8` / `w4` / `w3` / `k16` / `k8`) |

**KV:**
- **PPL artifacts:** FP32 full cache (cap = 256).
- **P3 memory-only files:** the Step 3 scheme of the selection (sinks + window, INT4 keys + INT8 outlier channels,
  INT4 / INT8 values). Key scales are taken from Step 3's JSON when present, otherwise set to 1 and the file is flagged
  as memory-only.

**Arena:** the same liveness planner (`step5_export.plan_arena`) and the same buffer timeline.

**Asserts (HK3):**
- **Weights:** the dequantized compact weights, expanded back to the zeroed-head layout (and `us @ vt` for SVD), equal
  `Evaluator.layer_mats(o)` and the head option of `Evaluator.apply`, with max |Δ| = 0.
- **Clustered bytes:** for every clustered matrix, the index bytes equal `n·log2(k)/8` and the codebook bytes equal
  `4k`.
- **INT bytes:** for every INT matrix, the code bytes equal `n·b/8` and the scale bytes equal `n/32 · scale_bytes`.
- **Payload total:** Σ (matrix + norm payload) + 28 (Step 2's `.bin` header) = the run JSON's `storage_bytes`.
- **Metadata:** the rest of the file (header, descriptors, 64-B alignment, RoPE tables, KV index tables) is reported
  separately.

### 1.4 Why the PPL artifacts use an FP32 KV cache

Step 2's `Evaluator` simulates **weights only**: the TF model attends over the full FP32 context. If the device ran a
quantized KV cache, KV rounding would mix into the HK4 / H3 comparison. So every PPL / latency artifact of P1 and P2
uses the FP32 full cache, on and off alike.
- **H4 latency:** on and off share the same KV and attention cost. The profile split (matvec time alone) is reported
  too.
- **Deployment KV memory:** P3 uses the real Step 3 schemes.

### 1.5 fp16 scales (open issue 3)

- **R2off / R2on_both:** these were selected with 2-byte scales in the storage model, but simulated with fp32 scale
  arithmetic. The device files store real fp16 scales (kind `qh`), with codes recomputed against the rounded scale so
  the stored codes and scales are self-consistent.
- **Kaggle:** the Kaggle notebook evaluates the P2 allocations twice:
  - "sim-fp32" (the published Step 2 arithmetic);
  - "sim-fp16" (patched `quantize`: `s16 = float16(s)`, `q = clip(round(w / s16))`, `W = q · s16`).
- **Uses:**
  - "sim-fp16" is the HK4 reference for P2.
  - sim-fp16 − sim-fp32 closes open issue 3 as a measured number.

## 2. Artifacts (all from Step 2, no KD, same budgets)

| Pair | Off | On | Scales | Budgets | Models | Files |
|---|---|---|---|---|---|---|
| P1 | `step_2/results/clustering/R0` `ilp_refined` | `clustering_validation/R1_both` `ilp_refined_both` | fp32 | F15, F12 | 1M, 3M, 8M | 12 |
| P2 | `clustering/R2off` `ilp_refined` | `clustering_validation/R2on_both` `ilp_refined_both` | fp16 (`qh`) | F15, F12 | 1M, 3M, 8M | 12 |
| P3 | Step 3 `off` selection | Step 3 `on` selection (V4 corrected for 8M only) | fp32 | ESP32-S3 | 8M (1M / 3M: on = off, same allocation) | 2, memory only |
| Controls | published `esp32s3`, `F15`, `F12` `.sajb` | — | — | — | 1M, 3M, 8M | 9, re-run unchanged |

- F20 (optional in the spec) is left out to keep the Pi time bounded. If an "on" allocation equals its "off"
  allocation, the pair is reported as "same allocation" and not run twice.

## 3. Where each part runs

| Work | Where | Why |
|---|---|---|
| Plan, C code, exporter, notebook, report and audit scripts | this PC (syntax checks + pure Python only; no NumPy here) | spec |
| Export of all `.sajb` files, HK3 asserts, reference PPL / per-window NLL / greedy tokens (sim-fp32 and sim-fp16) | Kaggle notebook `step5cluster` (GPU) | needs TF (`Evaluator`), NumPy and the Step 1 codebooks |
| HK1, HK2, kbench, LUT, PPL, bench, memory | Pi 4, key-only SSH | on-device evidence |

**Kaggle inputs:**
- **Code datasets:** `step-0-code`, `step-2-code`, a new version of `step-5-code`.
- **Kernel sources:** `step-0`, `step1`, `step1cluster`, `step2`, `step2cluster`, `step2clusterval`, `step4`, `step5`.
- If the notebook is stuck in "Queued": open it in the browser editor and Quick Save with "Save output for this
  version".

**Kaggle outputs:**
- **Per artifact:** the `.sajb`, a plan JSON, `ref.json` (PPL, per-window NLL, HK3 numbers) and greedy tokens
  `argmax.u16` (512 × 256).
- **Downloaded to:** `step_5/results/kaggle/clustering/`.

## 4. Pi procedure (order matters for the thermal rule)

The throttle register has sticky bits (16–19) that stay set until reboot. So:
- **Timed work first:** all timed work runs **right after a fresh boot**, before anything heats the board.
- **HK5 pass rule for a timed number:**
  - every 1 Hz thermal sample during it has the live flags (bits 0–3) = 0, and the sticky bits did not change during
    it;
  - otherwise the number is repeated after cooling.
- **Logging:** `get_throttled` is logged before and after every timed command, and the 1 Hz thermal log runs
  throughout.

**Steps:**

| # | Step | Details |
|---|---|---|
| 1 | Build | New binary `saja2` in a separate folder. The published binary `saja` stays as it is. Record the gcc version and flags. |
| 2 | HK1 | **Logits:** for all 35 published `.sajb`, logits on the published validation stream with `saja` and with `saja2`, compared byte for byte (`cmp`). The two binaries are compiled from different sources, so this proves the v1 paths are unchanged. **Timing:** NEON W-only and A8 bench of the 9 control files (core 3, 256 tokens, 5 runs) against `STEP5_REPORT.md` §3. |
| 3 | HK2 | `saja2 ktest` (all variants, k16 / k8, `qh`, 20 random shapes). |
| 4 | kbench (H1) | The 12 published shapes × {FP32, INT8, INT4, INT3 W-only (same-session control), k16 / k8 × (a) (b) (c)}; core 3; 7 repeats each. Median, min and max of cycles/MAC (PMU) and time. |
| 5 | Portable LUT (H2) | `step0_build_lut.py --compiler gcc --device rpi4_gcc --out-dir <pi results>` (Step 0 code unchanged; pinned to core 3 with `taskset`). zig only if it is already installed on the Pi; nothing new is installed. |
| 6 | H4 bench | All P1 / P2 artifacts: NEON W-only, core 3, 256 tokens, 5 runs (median, min, max), profile split, peak RSS. |
| 7 | PPL (HK4, H3, H3b) | All P1 / P2 artifacts: 512 windows × 256, NEON W-only. Per-window NLL (float64) and greedy tokens (uint16) written to files. ≤ 3 workers, `heat_guard.sh`. Untimed, so the throttle rule does not apply; it is logged anyway. |
| 8 | Memory (H5) | `info` (file, arena, VmHWM) for every new file, including P3. |

- **Detached:** every long command is started with `setsid nohup`. The run is resumable (JSON rows are kept, like the
  published `step5_pi.py`).
- **Driver:** new `step5_cluster_pi.py`; `step5_pi.py` is not changed.

## 5. Checks (all must pass before claims are stated)

| # | Check | Pass rule | Computed by |
|---|---|---|---|
| HK1 | Published `.sajb` with the new runtime | logits byte-identical (old vs new binary) for all 35 files; NEON W-only and A8 ms/token of the 9 controls within ±5 % of `STEP5_REPORT.md` §3 (unthrottled) | Pi driver + report |
| HK2 | Clustered and fp16-scale kernels vs a double reference | max \|Δy\| ≤ 1e-5 · ‖y‖∞ for every variant and shape | `saja2 ktest` |
| HK3 | Exported weights and bytes | max \|Δ\| = 0 vs `Evaluator`; tensor bytes = Step 2 storage model (+ metadata reported apart) | exporter asserts (Kaggle) |
| HK4 | Device vs simulation | \|PPL_device − PPL_sim\| ≤ 0.005 and greedy-token agreement ≥ 99.5 % on 512 windows (P1 vs sim-fp32, P2 vs sim-fp16) | report |
| HK5 | Thermal | every timed number satisfies the rule in section 4 | report, from the thermal log |
| HK6 | Audit | pure-Python recomputation of every PPL from per-window NLL, of the CIs (same seed), of the byte sums, and of every number quoted in `STEP5_CLUSTER_RESULTS.md` | `step5_cluster_report.py --audit` |

If HK1, HK2 or HK3 fails, the run stops and the failure is reported.

## 6. Claims and pass rules

**Statistics:**
- **PPL differences:** paired bootstrap over the 512 windows: 1,000 resamples, seed 0, percentile 95 % CI of
  `exp(mean NLL_on) − exp(mean NLL_off)`. Per-window NLL is the window's mean token NLL; PPL = exp(mean over windows),
  as in Step 2.
- **Timings:** median of ≥ 5 repeats, plus min–max.

| # | Claim | Computation | Supported if | Otherwise |
|---|---|---|---|---|
| H1 | The best k16 kernel is not slower than INT4 per MAC (W-only) | per shape: min over (a), (b), (c) of the median k16 cycles/MAC ÷ the median INT4 NEON W-only cycles/MAC (same session); the same for k8 vs INT3 | ratio ≤ 1.0 on ≥ 75 % of the 12 shapes | corrected with the ratios |
| H2 | The Pi ranking agrees with the zig cc LUT, not the gcc LUT | whole-model ratio per model = Σ LUT(all layers `attn wk16_kv8_heads{H}` + `mlp wk16_full`) + head `wk16`, divided by the same with `w4`; for `rpi4_gcc`, `kaggle_cpu` (gcc) and `kaggle_cpu_zig` | the Pi ratio is on the same side of 1 as zig cc for all 3 models | corrected: which LUT the Pi agrees with |
| H3 | The clustering PPL gain holds on the device (fp32 scales) | P1: device on − off, paired CI, F15 / F12 × 3 models | CI < 0 in every case **and** \|device diff − sim diff\| ≤ 0.005 | corrected with the cases |
| H3b | It also holds against the fp16-scale baseline | P2: same test (sim = sim-fp16) | CI < 0 at F12 on all 3 models | corrected |
| H4 | Clustering costs ≤ 10 % ms/token at the same budget | P1 / P2: (on − off) / off of the median NEON W-only ms/token, core 3 | ≤ 0.10 on every pair | corrected with the measured costs |
| H5 | Clustered files and arenas are as predicted and fit | file bytes = Step 2 model + metadata; arena = planner; ESP32 rows (P3) fit 6 MiB flash and 320 KB SRAM (computed) | all equalities hold and the P3 rows fit | corrected with the overshoot |

**H5, expected risk:**
- The 8M "on" ESP32 allocation is 6,289,436 B in Step 2's model, 2,020 B under 6 MiB.
- The `.sajb` metadata is about 6 KB, so the file will probably not fit. Step 5 found the same for 3M `esp32s3`.
- If so, it is reported as an overshoot, not hidden.

## 7. Outputs

| What | Where |
|---|---|
| Plan | `step_5/STEP5_CLUSTER_PLAN.md` (this file) |
| Log | `step_5/STEP5_LOG.md`, section "Clustering hardware validation" |
| New code | `step_5/runtime/` (additions), `step_5/step5_cluster_export.py`, `step_5/step5_cluster_pi.py`, `step_5/step5_cluster_report.py`, `step_5/step5cluster.ipynb` |
| Kaggle outputs | `step_5/results/kaggle/clustering/` |
| Pi raw results | `step_5/results/pi/clustering/` (no `*.npy`) |
| Reports, CSVs, verdicts, audit | `step_5/results/clustering/` (+ `audit/`): `STEP5_CLUSTER_REPORT.md` (generated), `STEP5_CLUSTER_RESULTS.md` (hand-written) |
| GitHub | branch `experiments` → remote `saja`, only after the user approves; README updated |

- **Published results:** `step_5/results/{pi,kaggle}/*` outside `clustering/`, `STEP5_REPORT.md` and `summary.csv`
  stay byte-identical. This is checked with `git diff --stat` before the commit.

## 8. Known limits (stated up front)

- **One board:** Pi 4 (Cortex-A72) only. Nothing here measures the Pi 3 B+ (Cortex-A53) or the ESP32-S3 (P3 is
  computed bytes).
- **Clustered kernels:** W-only only; no A8 clustered kernel. No NEON bucket kernel (reason in 1.2).
- **Second held-out set:** not run unless time allows (512 windows of Step 1 only).
- **PPL artifacts use an FP32 KV cache:** their arena is not a deployment arena. The deployment memory claim is P3.
