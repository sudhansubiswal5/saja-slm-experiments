# Clustering: claims under test

Written 2026-11-12, after the first clustering run and before any final claim (user: "do experimentation then
claim"). Each claim made so far is listed with the experiment that can confirm or reject it. The verdicts are filled
in only from the experiment outputs, in `results/clustering/` and `results/latency_lut/timing_repeat_*`.

| # | Claim made so far | Why it is not proven yet | Experiment | Accept if |
|---|---|---|---|---|
| C1 | k-means 16 has far better perplexity than INT3 at the same size | One number per model, no uncertainty | **E1:** per-window NLL on the 6,400 windows → bootstrap 95 % CI of PPL and of the paired difference (1,000 resamples) | The CI of PPL(INT3) − PPL(k16) is above 0 for all 3 models |
| C2 | k-means 16 is "near-INT4" in quality | "Near" is undefined | **E1:** paired CI of PPL(k16) − PPL(INT4), stated as numbers | Reported as a measured gap with its CI; no "near" without the numbers |
| C3 | k-means 16 is 20 % smaller than INT4 | INT4 was charged float32 scales; float16 scales are common | **E2:** INT4 / INT3 g32 with float16 scales (4.5 / 3.5 bits per weight), size and PPL | Restate the saving against both scale formats |
| C4 | k-means 8 beats INT3 on 1M / 3M, loses on 8M | No uncertainty | **E1:** paired CI of PPL(INT3) − PPL(k8) | The sign is stable inside the CI per model |
| C5 | The k-means result is final although it hit the 100-iteration cap | Not converged | **E3:** rerun with up to 1,000 iterations; compare PPL and the last centroid shift | The PPL change is inside the E1 CI, or report the better number |
| C6 | k-means 16 is faster than INT4 on the Kaggle CPU and slower on the local PC ("depends on the CPU") | One profiling run per device; the two devices also used **different compilers** (gcc vs zig/clang) | **E4:** repeat the timing 5 times per device; on Kaggle, build with both gcc and zig cc | Ratio k16 / INT4 per run; the spread must not cross 1. Attribute the difference to the CPU only if it holds with the same compiler |
| C7 | The byte-pair lookup kernel is the fastest clustered kernel | One run | **E4:** same repeated runs, per kernel | It wins in every run |
| C8 | Clustering cuts multiplies from N·K to K·k | Arithmetic, not a measurement | None needed; keep it worded as an operation count | — |

## Run plan

- **E1–E3:** `step0_cluster.py` on Kaggle (GPU), notebook **step0cluster** version 2.
- **E4:** `step0_timing_repeat.py`: 5 separate process runs for each available compiler.
  - Kaggle CPU: gcc and zig cc (via pip `ziglang`).
  - Local PC: zig cc, since gcc is not installed.
- **Not tested:**
  - No fine-tuning.
  - No on-device timing (no Pi runs, user decision).
  - Latency stays a sum of measured kernels, not an end-to-end run.

## Verdicts (filled in 2026-11-12 from step0cluster version 2 and the local E4 runs)

| # | Verdict | Evidence |
|---|---|---|
| C1 | **Supported** | PPL(INT3) − PPL(k16) = +7.40 / +2.86 / +1.18 (1M / 3M / 8M); all 95 % CIs above 0 |
| C2 | **Corrected** | k16 is measurably worse than INT4: +0.08 / +0.13 / +0.11 PPL, CIs above 0. "Near-INT4" was dropped |
| C3 | **Corrected** | Saving vs INT4 is 11 % with float16 scales (8M 3.72 vs 4.18 MiB); 20 % only vs float32 scales. float16 scales do not change PPL (CI includes 0) |
| C4 | **Supported** | PPL(INT3) − PPL(k8) = +2.41 / +0.29 / −0.55; each sign outside its CI |
| C5 | **Checked** | Converged k-means changes PPL by ≤ 0.015 (k16 better, k8 slightly worse); converged numbers are reported |
| C6 | **Rejected as stated** | Same Kaggle CPU: gcc k16/INT4 = 0.57–0.65 (faster in all runs), zig cc 2.6–3.1 (slower in all runs); local zig cc 2.2–3.1. The difference is the INT4 kernel's compilation, not the CPU. The lookup matvec is not faster than a well-compiled INT4 kernel; INT8 is fastest everywhere |
| C7 | **Supported, qualified** | `lmatvec2` fastest 4-bit kernel in 177/180 shape-runs (Kaggle 120/120, local 57/60) |
| C8 | Arithmetic | Unchanged: fewer multiplies, same number of lookups and adds |
