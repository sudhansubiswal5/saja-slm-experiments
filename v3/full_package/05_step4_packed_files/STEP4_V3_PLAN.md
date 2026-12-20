# Step 4 (v3): plan, checks and claims for one full run

Written 2026-11-25, **before the run code**. The verdict section at the end is filled in only from outputs. The check of the
recorded files (`step4_recorded_check.py`, pure Python) was run first; its result is stated below as known.

## Why a new run

| Text | Comes from | Differs from the v3 method in |
|---|---|---|
| packed `.saja` files | `step4` (old S), `step6` (old S), `step6kl` (S = KL) | F20_T25 used the original gcc LUT (v3: zig cc) |
| "exported once to .sajb" | Steps 5 and 6 on the Pi | old-S files only; **the 35 KL files were never exported** (user, 12 Nov: no use of Pi) |
| "77-92 % of the gap" | `step6kl`, F12 and F20_T25 | F20_T25 from the original gcc LUT; one seed; 512 windows; no CI |
| clustered files | `step5cluster` (old S) | exported straight from the allocation, no `.saja`; MCU file 28,992 B over 6 MiB |

## Known from the recorded files, before the run (`results/recorded/`)

1. 74 `.saja` files (35 `step4`, 4 `step6`, 35 `step6kl`): all version 1, only FP32 / INT8 / INT4 / INT3 tensors, no clustered
   tensor, structure as the text says (0 problems). Features: 8 files with a dropped block, 6 with SVD, 36 with pruned heads.
2. **The size of the `.saja` file equals no resource model (0 of 74).** It is 5,299 to 22,489 B above the weights-only model and
   6,833 to 35,567 B below the runtime-file model. What holds: weight + scale + norm bytes + 28 = weights-only model (74 of 74),
   and `.sajb` size = runtime-file model (38 of 38 Pi exports).
3. 77-92 % is right for `step6kl` at F12 and F20_T25 (76.6 to 92.5). Old S: 70.6 to 92.3. With F15 included: 54 to 92.
4. The v3 allocations (`step2v3 off`, `step3v3 rt_off`) equal those of `step6kl` in names and removed heads for every config
   except F20_T25. With the zig cc LUT **no v3 allocation has an SVD layer or a dropped block**, and F20_T25 = F20 for 3M and 8M.

## Configurations (per model)

| Config | Allocation from | KV scheme |
|---|---|---|
| esp32s3 | `step3v3 rt_off`, scheme with the lowest calibration PPL | the same (1M K8/V8 4+252, 3M K4/V8 4+124, 8M K4/V4 4+124) |
| rpi3bplus_kv8 | `step2v3 off` | K8/V8, full 256-token cache |
| F30, F20, F15, F12, F20_T25 | `step2v3 off` (zig cc LUT) | the model's MCU scheme, as published |
| F20_T25_gcc | `step2v3 off_gcc` (re-timed gcc LUT) | the model's MCU scheme |
| F20_T25_orig | `step6kl` (original gcc LUT; the config behind "77-92") | the model's MCU scheme |

The last two are kept because SVD, dropped blocks and the 77-92 % would otherwise not be tested. A config with the allocation
and scheme of another one is not repeated. **Clustered set** (kept apart, `.sajb` only, as in Step 5): `on_F20`, `on_F15`,
`on_F12` (`step2v3 on`, both paths) and `on_esp32s3` (`step3v3 rt_on`, 8M only: 1M / 3M have no clustered unit).

## Parts

**A. Assembly** (GPU kernel `step4v3`). `step4_assemble.py` unchanged writes the `.saja`; `step5_export.py` unchanged writes the
`.sajb` and the memory plan. Every file: bytes, round trip `.saja` -> weights, `.sajb` -> weights (own reader), arena plan, PPL
from the file (calibration, 512, 5,888 unseen windows, per window), NumPy decoder with the packed cache. The published decoder
covers INT4 keys only; it is extended to INT8 keys (1M MCU scheme) and to the full cache (Pi config).

**B. Distillation.** `step4_assemble.distill` unchanged: 300 steps x 32 windows x 256 tokens, lr 2e-4, KL(teacher || student),
straight-through estimator, checkpoint by calibration PPL (step 0 included). Seed 0 for every config except rpi3bplus_kv8; **seeds 1
and 2 as well** for F15, F12 and the F20_T25 variants.

**C. Clustered exports.** `step5_cluster_export.py` unchanged, with the KV scheme and key scales of the config.

**D. Runtime decode** (CPU kernel `step4v3rt`, after the GPU run). The Step 5 C runtime (`saja.c`, `kernels_scalar.c`, `main.c`
unchanged) built for x86 with zig cc, NEON file replaced by a stub, `--impl scalar --act f32`. Every `.sajb` of parts A, B (seed 0)
and C on the first 256 held-out windows: per-window NLL and greedy tokens against the TF simulation from the file.

**E. Recorded files.** SHA-256 of the 74 local `.saja` against the Kaggle outputs of `step4`, `step6`, `step6kl`.

**F. KD data.** Overlap of the sampled training windows with the calibration stories and the held-out windows.

A CPU kernel `step4v3cpu` runs the unit tests first (no GPU quota). The GPU kernel starts with a smoke test and stops if it fails.

## Checks (must hold before any claim is read)

| # | Check | Pass rule |
|---|---|---|
| K1 | Reproduction of the 21 `step6kl` training-free files | every weight and norm blob byte-identical; key scales: max relative difference <= 1e-5, outlier masks equal; PPL with KV \|Δ\| <= 1e-4 |
| K2 | Byte models | runtime-file formula = 50 measured files; weights-only formula = Step 2 storage for every allocation |
| K3 | Round trips | `.saja` and `.sajb` weights = assembled weights, max \|dW\| = 0; key scales and channel lists equal |
| K4 | FP32 PPL | = `step3v3` base, 512 and unseen, \|Δ\| <= 1e-4 |
| K5 | PPL from the file | = Step 2 v3 (weights only) and, for esp32s3, Step 3 v3 (with KV), 512 and unseen, \|Δ\| <= 1e-4 |
| K6 | Data | unseen windows disjoint; KD tokens come from `train.bin`; no KD window shares 64 consecutive tokens with a calibration story or one of the 512 windows (the count is reported either way) |
| K7 | NumPy decoder vs simulation | argmax >= 0.99, \|ΔPPL\| <= 0.01 (the published Step 4 level), cache bytes = formula |
| K8 | Export is deterministic | a second export of the same `.saja` has the same SHA-256 |
| K9 | Memory plan | buffers alive at the same time do not overlap, all inside the arena, arena = persistent + transient (own re-computation) |
| K10 | Recorded files | all 74 local files = Kaggle outputs |

## Claims under test (the v3 text)

Paired bootstrap over windows: 1,000 resamples, seed 0, percentile 95 % CI, one index set per model and set. "512" and "unseen"
are both reported. Gap closed = (retraining-free − distilled) / (retraining-free − FP32 with a full FP32 cache), in PPL.

| # | Claim (v3 text) | Supported if | Otherwise |
|---|---|---|---|
| A1 | Bit-packed codes, one FP32 scale per 32 weights, SVD factors, removed heads, omitted blocks, KV parameters in one `.saja` | the independent parser finds no problem in any file of the run, K3 and K7 pass, and each feature occurs in at least one file | **corrected** |
| A2 | `.saja` size equals the resource model to the byte | every `.saja` size = the resource model its allocation was solved with | **corrected** with the equalities that do hold (known point 2; they must hold for every file of this run too) |
| A3 | Exported once to `.sajb` with the memory plan | one `.sajb` per `.saja`, size = runtime-file model for every file, K8 and K9 pass, MCU files <= 6 MiB with arena <= 320 KiB, and the C runtime gives \|ΔPPL\| <= 0.001 on the 256 windows for every file | **corrected** as measured |
| A4 | Published `.saja` / `.sajb` unchanged, no clustered format | K10 passes, git shows no change after 11 Nov, no clustered tensor in any `.saja` | **corrected**. The published `.sajb` files are only on the Pi: their sizes are checked, their bytes are **not** |
| A5 | Clustered files exported only for the Step 5 validation | descriptive: which recorded files hold clustered tensors. New: does the v3 8M MCU file have the 6,277,376 B that Step 3 computed, and does it decode? | - |
| A6 | Distillation (300 steps, KL, STE) closes 77-92 % of the gap at the tightest budgets | "tightest" = F12 and F20_T25, the reading that gives the text's numbers. In the v3 setting (seed 0, 512 windows, zig cc LUT): smallest within 5 points of 77, largest within 5 points of 92, and distilled − retraining-free has a CI below 0 on all 3 models, both configs, both sets | **corrected** with the measured ranges per config, seed and set |
| A7 | Reported separately from the retraining-free results | descriptive: no retraining-free file or number of the run uses distilled weights (file hashes differ, tables separate) | - |

## Not tested here

- **Any device.** No Raspberry Pi run (user rule; not needed for this step) and no ESP32-S3 board. NEON kernels, INT8 activations,
  ms/token and real memory use belong to Step 5. The C runtime is checked with its scalar kernels on an x86 CPU.
- **The bytes of the published `.sajb` files** (only on the Pi).
- **Distillation choices.** One learning rate, 300 steps, one teacher. Clustered allocations are not distilled.
- **Selection.** Allocations and KV schemes are taken from Steps 2 and 3 as they are, including the 8M near-tie (Step 3, V4).

## Verdicts

(to be filled in from the outputs)
