# SAJA v3 (KL score, zig cc kernel table, k16 / k8 codebooks)

The v3 runs (Steps 1-5, Kaggle T4 x2 and a Raspberry Pi 4) replace Steps 1-4 of the v1 code in the folders above.

| Folder | What it holds |
|---|---|
| `paper_results/` | The result files (CSV / JSON) behind every number of the paper, with a README mapping tables and claims to files |
| `paper/` | Number check of the 9 Dec paper draft (`PAPER_NUMBER_CHECK.md`) and the corrected text in the v3 setting (`CORRECTED_TEXT.md`) |
| `step4/` | Step 4 v3 results, verdicts, log entries and the independent audit of the write-up (`audit_step4_writeup.py`, 68 checks OK) |
| `CLOSEOUT_PLAN.md` | Plan, checks and pass rules for this close-out, written before the scripts |
| `PI_DEPENDENCIES.md` | What still needs a Raspberry Pi |
| `full_package/` | The whole 16 Dec paper-files package: v3 plans, logs, results and details of Steps 1-5 and WikiText-2, paper drafts, and the v1 files not committed before (SLM-Bench, `step6kl`). Start at `full_package/00_INDEX.md` |

The v3 notebook code (`step1_v3.py` ... `step5_r7_*.py`) is still to be added from the local `llm_compression` folder.

## Raspberry Pi 4 results

All device timings are from one Cortex-A72 core of a Raspberry Pi 4 Model B. No microcontroller board was used: the ESP32-S3
budget (6 MiB / 320 KiB) is a memory budget only.

**Step 5 v3, run R7 (16 Dec 2026)**: `full_package/06_step5_raspberry_pi/` (`comparison.csv`, `bench.json`, `ppl.json`,
`verdicts.json`; audit 194 checks, 0 problems). Same runtime, uniform files and llama.cpp (commit 3f4c934, FP32 KV cache):

| Claim | Verdict | Result |
|---|---|---|
| R7a: lower PPL than uniform INT3 at the same or smaller size | corrected | F15 PPL lower by 5.553 / 2.304 / 1.036, but files 17-19 % **larger** |
| R7b: not slower than uniform INT3 | supported | time ratio 0.73-0.82 |
| R7c: not slower than llama.cpp | supported | 2.39-2.71x faster with 8-bit activations, same weight bits |
| R7d: PPL against llama.cpp | descriptive | INT8 equal; Q4_0 better than our INT4 by 0.184 / 0.071 / 0.030 with 8-10 % smaller files |

Thermal: throttle flags 0x0 in all 39 timed runs, at most 63.7 C.

**v1 Pi runs (11-12 Nov 2026)**: `step_5/results/pi/` and `step_6/results/pi/` in this repo (copies in
`full_package/08_v1_Llm_evaluation/step5/pi/`). Files of the old score (relative logit error), no codebooks:
38 files reproduce the simulated PPL within 0.001 on the device; 7.75M MCU file 3.37 ms/token in a 270 KiB arena;
TFLite full-INT8 on TFLM 72.4 ms/token at PPL 4.568 vs SAJA 3.37 ms/token at 3.415 on the same 128 windows.

**Not run on the Pi:** the v3 (KL) and codebook files, including the 7.75M MCU codebook file (6,277,376 B). They were checked
with the same C runtime on x86 only (all 52 within 0.0007 PPL). See `PI_DEPENDENCIES.md`.
