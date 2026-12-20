# Step 4 (v3): results of the full run

**Runs (Kaggle):** `step4v3cpu` v1 (unit tests + mini run, all pass), `step4v3` v1 (T4 x2, 2026-11-25, 58 of 58 tasks exit 0),
`step4v3rt` v1 (CPU: C runtime on all 52 `.sajb`), `step4v3diag` v1 (CPU: K6 / K7 diagnostic, log ends "DIAG OK").
**Plan and pass rules:** `STEP4_V3_PLAN.md` (written before the code; not changed after the run). **Log:** `STEP4_LOG.md`.
**All tables:** `STEP4_V3_RUN_REPORT.md`. **Audits:** `audit_output.txt` (run audit: 0 errors, 52 C runtime rows) and
`audit_step4_writeup.txt` (this write-up against the result files).
Written 2026-12-20 from the result files only. No device was used: the C runtime ran with its scalar kernels on an x86 CPU.

**Settings:** S = KL, zig cc LUT, allocations from Step 2 v3 `off` and Step 3 v3 `rt_off` / `rt_on`. "512" = Step 1's held-out
windows, "unseen" = the 5,888 other windows. 25 training-free, 17 distilled (seed 0) and 10 clustered files = 52 files.

## Checks: 8 of 10 pass. K6 and K7 FAIL by the rules written before the run

| Check | Result |
|---|---|
| K1 reproduction of 21 `step6kl` files | pass: blobs byte-identical, max \|ΔPPL\| 3.1e-7 |
| K2 byte models | pass: 50 of 50 measured files, 36 weights-only sizes |
| K3 round trips | pass: 52 of 52 |
| K4 FP32 PPL, K5 PPL from file | pass: \|Δ\| ≤ 2.7e-7 and ≤ 3.6e-6 (82 values) |
| **K6 data** | **FAIL**: 1 of 28,800 distillation windows shares a run of ≥ 64 tokens with one of the 512 held-out windows (0 with the calibration stories; 26 with the unseen windows) |
| **K7 NumPy decoder vs simulation** | **FAIL**: 2 of 52 files. 8M F15 distilled: argmax 0.9863, \|ΔPPL\| 0.0241. 3M F20_T25_orig: argmax 0.9941, \|ΔPPL\| 0.0108 (PPL 21.0) |
| K8 export deterministic, K9 memory plan, K10 recorded files | pass: 52, 52, 74 of 74 |

### What the diagnostic shows (descriptive; the checks stay FAIL)

**K6** (`diag/diag_k6.json`). The one window comes from **seed 1** and touches held-out windows **83-84**, with a shared run of
**166 tokens**. Seed 0 and seed 2 touch none of the 512 windows. Against the unseen windows: 7 / 7 / 12 distillation windows
(seeds 0 / 1 / 2), longest shared run 246 / 252 / 243 tokens. So:
- every A6 number of the verdict (seed 0, "512") comes from a run with **no overlap with the 512 windows**;
- the seed-0 numbers on the unseen windows come from a run that shares text with **7 of 5,888** unseen windows;
- the seed-1 files (F15, F12 and the F20_T25 variants) saw 2 of the 512 windows. Their PPLs are within the seed spread of the
  seed-0 and seed-2 files (`kd.csv`), but the effect of the overlap itself was not measured.
TinyStories has many near-duplicate stories, so a 64-token rule on the training split is strict; the plan's rule is kept as written.

**K7** (`diag/diag_k7.json`, 8 streams x 512 tokens per file, CPU). Three comparisons per stream: the NumPy decoder against the
simulation, the simulation against itself with one-ulp weight noise ("noise"), and the decoder with a K8/V8 cache ("k8").

| File | decoder: min argmax / max \|ΔPPL\| one stream | noise | K8/V8 control |
|---|---|---|---|
| 8M F15 distilled (failed) | 0.9922 / 0.0036 | 0.9902 / 0.0071 | 1.0000 / 0.0014 |
| 3M F20_T25_orig (failed) | 0.9922 / 0.0296 | 0.9922 / 0.0078 | 0.9961 / 0.0109 |
| 8M F15 training-free (passed) | 0.9844 / 0.0177 | 0.9883 / 0.0107 | 0.9961 / 0.0006 |
| 3M F15 training-free (passed) | 0.9980 / 0.0080 | 0.9961 / 0.0080 | 0.9961 / 0.0010 |

- Stream 0 is the K7 sequence: the decoder gives the same PPL as in the GPU run to every digit (5.598647 and 21.013904), but the
  **simulation moves between the GPU run and the CPU run**: 8M F15 distilled 5.5745 → 5.5960, 3M F20_T25_orig 21.0031 → 21.0033.
- **8M F15 distilled:** on the CPU the decoder is 0.0026 from the simulation (argmax 0.9922), and one-ulp noise in the simulation
  itself moves PPL as much (up to 0.0071). Most of the 0.0241 in the run is the simulation changing between GPU and CPU.
- **3M F20_T25_orig is not explained this way.** On the CPU the decoder still differs by 0.0106 on stream 0 and by up to 0.0296
  on one stream, about 4x the noise level. Over all 4,096 tokens the difference is +0.0079 (PPL 19.71). It is a high-PPL file
  from the old gcc LUT, kept only as a comparison config.
- With a K8/V8 cache the differences shrink about tenfold for the 8M files. The INT4 key / value rounding amplifies small float
  differences into different integer codes.
- The **C runtime**, a separate implementation of the same packed cache, matches the simulation for both failed files within
  0.0007 (A3, `runtime.csv`): 8M F15 distilled +2.6e-5, 3M F20_T25_orig +6.6e-4. So no file was found to be wrong; what K7 shows
  is that the NumPy reference decoder does not meet the 0.01 level on 2 INT4-cache files.

## Verdicts

| # | Claim (v3 text) | Verdict | Measured |
|---|---|---|---|
| A1 | One `.saja` holds packed codes, FP32 scale per 32 weights, SVD factors, removed heads, omitted blocks, KV parameters | **Corrected** | The parser finds no problem in 25 training-free files; every feature occurs (dropped block 1 file, SVD 5, pruned heads 13). K3 passes. **K7 fails** for 2 of 52 files, so the rule for "supported" is not met. |
| A2 | `.saja` size equals the resource model to the byte | **Corrected** | **0 of 42** `.saja` files equal any byte model. What holds: blobs + 28 B = weights-only model (42 of 42), `.sajb` = runtime-file model (42 of 42). The `.saja` is 5,318 to 22,489 B above the weights-only model. |
| A3 | Exported once to `.sajb` with a memory plan | **Supported** | 52 of 52: size = runtime-file model, K8, K9 pass. C runtime (x86, scalar, zig cc / clang 22.1.8) on 256 windows: **max \|ΔPPL\| 0.0007**, greedy agreement ≥ 0.9959. MCU files fit: 1M 4,304,576 B / 291,984 B arena; 3M 5,870,272 / 265,376; 8M 6,234,816 / 306,896; 8M clustered 6,277,376 / 276,864. |
| A4 | Published files unchanged, no clustered format | **Supported for `.saja`** | K10: 74 of 74 local `.saja` = Kaggle outputs, git shows no change after 11 Nov, no clustered tensor. The 38 published `.sajb` are only on the Pi: sizes match, **bytes not checked**. |
| A5 | Clustered files only for Step 5 | descriptive | 13 of 26 recorded `.sajb` hold clustered tensors. The v3 8M MCU file is 6,277,376 B as Step 3 computed and decodes. |
| A6 | Distillation closes 77-92 % of the gap at the tightest budgets | **Corrected** | v3 setting, seed 0, F12 and F20_T25: **31.4 to 85.9 %**, every CI of the difference below 0. F12: 76.0-85.9 % on all 3 models. F20_T25 = F20 for 3M and 8M: 52.3-52.5 % and 31.4-31.5 %; 1M F20_T25: 75.5-76.6 %. The 77-92 % comes back only with the old gcc-LUT allocations `F20_T25_orig` (83.4-92.5 %), whose retraining-free PPL is 55.9 / 17.3 / 8.2. |
| A7 | Distilled results reported separately | descriptive | 17 distilled files, none equal to a training-free file. |

## Corrected text (proposed, not applied)

- *Packed file.* Each configuration is written to one `.saja` file with bit-packed INT8 / INT4 / INT3 codes, one FP32 scale per
  group of 32 weights, SVD factors, removed heads, omitted blocks and the KV-cache parameters. An independent parser and
  byte-exact round trips confirm this for all files. **Its size is not the resource model:** the weight, scale and norm bytes
  plus a 28-byte header equal the weights-only model, and the file adds 5.3-22.5 KB of metadata.
- *Runtime file.* Each `.saja` is exported once to a `.sajb` file with a static memory plan; **the `.sajb` size equals the
  runtime-file byte model used by the ILP for all 42 files**. The C runtime (scalar kernels, x86) reproduces the simulated
  perplexity of all 52 files within 0.0007 on 256 held-out windows; the MCU-class files are at most 6,277,376 B with arenas of at
  most 306,896 B, inside 6 MiB / 320 KiB.
- *Reference decoder.* A NumPy decoder with the packed cache matches the simulation within 0.01 PPL for 50 of 52 files. The two
  others (INT4 caches) differ by 0.011 and 0.024; for one of them most of the difference is the simulation changing between GPU
  and CPU. *(Only if the paper mentions the NumPy decoder; otherwise cite the C runtime result.)*
- *Distillation.* Optional KL distillation (300 steps, straight-through estimator) closes **76-86 % of the gap to FP32 at F12**
  on all three models and 31-77 % at F20 / F20_T25 (seed 0; 512 and unseen windows; all CIs below 0). Three seeds agree within
  0.6 points at F12. *(The earlier 77-92 % came from the gcc-LUT F20_T25 allocations.)* One of 28,800 distillation windows of
  seed 1 overlaps 2 of the 512 held-out windows; the seed-0 numbers above have no such overlap.

## Not tested

- Any device: NEON kernels, INT8 activations, ms/token and real memory belong to Step 5 (done on the Pi 4 on 16 Dec for R7 only).
- Bytes of the 38 published `.sajb` files (only on the Pi). The effect of the seed-1 overlap on its own PPL.
- Why the NumPy decoder differs for 3M F20_T25_orig beyond the noise level (would need a float64 decoder run on Kaggle).
