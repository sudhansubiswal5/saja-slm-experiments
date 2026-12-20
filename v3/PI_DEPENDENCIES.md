# What still needs a Raspberry Pi (and what does not)

Status on 2026-12-20. Everything not listed under "Needs a Pi" is done or can be done without one.

## Done without a Pi (this close-out)

| Item | Where |
|---|---|
| Step 4 v3: `step4v3rt` output (was already in the folder), K6 / K7 verdicts, plan verdicts, log entry, results with corrected text | `step4/` |
| Independent audit of the Step 4 write-up: 68 checks, OK | `step4/audit_step4_writeup.txt` |
| Validation: every number of the 9 Dec paper against the result files (63 rows: 11 wrong, 8 untraced) | `paper/PAPER_NUMBER_CHECK.md` |
| Corrected text for the paper, keyed to the PDF | `paper/CORRECTED_TEXT.md` |

## Needs a Pi

| Item | Why it needs the Pi | Needed for the paper? |
|---|---|---|
| Time and check the **v3 (KL) files** on the Pi, in particular the 8M MCU file (K4/V4 4+124, or K4/V8 4+60 with 5 k16 MLPs if Part B is adopted) | Table IV and the "3.37 ms / 270 KiB" claim are v1 (old-score) files. The v3 files were only run on x86 | Only if the paper wants Pi timings of the exact files it reports. Otherwise keep the v1 rows and the provenance sentence (Corrected text A6) |
| Byte check of the 38 published `.sajb` files | They exist only on the Pi (Step 4 A4) | No. Sizes already match |
| Kernel table built on the Pi, re-allocation, predicted-vs-measured latency (Reviewer risk sheet R4 / M4) | Needs Pi kernel timings | Recommended by the risk sheet, not required for the current claims |
| llama.cpp with its default FP16 KV cache | Extra control not in the R7 plan | No |
| Step 6 v3 Pi re-validation | Device run | Only if Step 6 v3 is planned |

## Needs neither a Pi nor anything new, but is not done

| Item | What it takes |
|---|---|
| Apply `CORRECTED_TEXT.md` in Overleaf | The Overleaf source of the 9 Dec PDF; not in the package |
| Trace the 8 untraced numbers | Files on the PC (table in `CORRECTED_TEXT.md`) |
| Zig cc table vs Pi latency (row 49) | Possible from the existing R7 `bench.json` and the zig cc table, if the allocations of the R7 files are on the PC |
| Float64 NumPy decoder for 3M F20_T25_orig (open K7 question) | One CPU Kaggle run; not needed for any claim |
| Copy the `step4/` files into `Desktop\llm_compression` | The PC must be online in the Claude app. Compare with the PC copy of `results/v3_run/` first |
