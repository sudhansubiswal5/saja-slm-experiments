<!-- Paste this in place of "## Verdicts / (to be filled in from the outputs)" at the end of STEP4_V3_PLAN.md.
     Nothing above that heading is changed. -->

## Verdicts

Filled in on 2026-12-20 from `results/v3_run/` (`checks.json`, `verdicts.json`, `runtime.csv`, `kd.csv`, `sizes.csv`) and
`results/diag/` only. The pass rules above are unchanged. Details: `results/v3_run/STEP4_V3_RESULTS.md`; transcription audit:
`audit_step4_writeup.txt` (68 checks, OK).

**Checks:** K1-K5 and K8-K10 pass. **K6 FAIL** (1 of 28,800 distillation windows, seed 1, shares 166 tokens with held-out windows
83-84). **K7 FAIL** (8M F15 distilled: argmax 0.9863, |ΔPPL| 0.0241; 3M F20_T25_orig: |ΔPPL| 0.0108). The diagnostic
(`step4v3diag`) is descriptive and does not change either result.

| # | Verdict | One line |
|---|---|---|
| A1 | **corrected** | structure and features confirmed in every file, but K7 fails for 2 of 52 files |
| A2 | **corrected** | 0 of 42 `.saja` equal a byte model; blobs + 28 = weights-only and `.sajb` = runtime-file model hold for 42 of 42 |
| A3 | **supported** | 52 of 52 `.sajb` = runtime-file model, K8 / K9 pass, MCU files fit, C runtime (x86 scalar) max \|ΔPPL\| 0.0007 |
| A4 | **supported for `.saja`** | 74 of 74 equal the Kaggle outputs; the 38 published `.sajb` bytes are only on the Pi and not checked |
| A5 | descriptive | 13 of 26 recorded `.sajb` clustered; v3 8M MCU file 6,277,376 B as computed, decodes |
| A6 | **corrected** | 31.4-85.9 % (F12: 76.0-85.9 %), all CIs < 0; 77-92 % only with the gcc-LUT `F20_T25_orig` allocations |
| A7 | descriptive | 17 distilled files, none equal to a training-free file |

**Exposure to the failed checks.** K7 concerns the NumPy reference decoder; A3 uses the C runtime, which matches the simulation
for both K7 files (+2.6e-5, +6.6e-4). K6 concerns seed 1; the A6 verdict uses seed 0, which has no window touching the 512.
