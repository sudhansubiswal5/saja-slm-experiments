# SAJA v3 close-out without a Raspberry Pi: plan, checks and pass rules

Written 2026-12-20, **before any code or write-up**. The user has no Raspberry Pi now ("i dont have pi just go till pi").
This plan covers every remaining step that needs neither a Pi nor a new Kaggle run. Pass rules below are not changed after
the scripts are run.

## Source of truth

The PC folder `Desktop\llm_compression` was not reachable from this session (device offline). Everything here is read from
the 16 Dec package `SAJA_paper_files.zip` (project files), which holds the v3 result files of Steps 1-5 and WikiText-2.
**Before copying anything into the PC folder, compare `05_step4_packed_files/*` with `llm_compression\step4\results\v3_run\`**
(file sizes / SHA-256). If they differ, the PC files win and this write-up must be redone from them.

## What the context file says is left, and what was found

| Item (context file, 9 Dec) | Found in the 16 Dec package | Needs a Pi? |
|---|---|---|
| Download `step4v3rt` output | Already done: `rt.json` and `runtime.csv` have the C runtime columns for 52 of 52 files, audit `C runtime rows: 52`, 0 errors | No (x86 C runtime on Kaggle CPU) |
| K6 / K7 verdicts | Checks failed by their rules; diagnostic `step4v3diag` finished ("DIAG OK") but never written up | No |
| Step 4 log entry after the diagnostic | Missing | No |
| Verdicts in `STEP4_V3_PLAN.md` | Section still says "to be filled in"; automatic verdicts exist in `verdicts.json` | No |
| `STEP4_V3_RESULTS.md` with "Corrected text" | Missing (Steps 1-3 have one) | No |
| "Validation" | Read as: check every number in the latest paper (9 Dec PDF) against the v3 result files and the index verdicts | No |
| Corrected v3 text into the paper | Paper source of the 9 Dec PDF is on Overleaf, not in the package. Deliver replacement text keyed to the PDF | No |
| Step 5 v3 (R7) | Already run on the Pi on 16 Dec; verdicts in its plan | Done |
| Step 6 v3 | Not started | Partly (see `PI_DEPENDENCIES.md`) |

## Part 1: Step 4 v3 write-up

Outputs (in `step4/`): `STEP4_V3_PLAN_verdicts.md` (text to paste under "## Verdicts" of the plan), `STEP4_LOG_entries.md`
(entries to append to the log), `STEP4_V3_RESULTS.md`, `audit_step4_writeup.py` + `audit_step4_writeup.txt`.

Rules for the write-up:
- K6 and K7 **stay FAIL**. The diagnostic is reported as descriptive evidence; it does not turn a check into a pass.
- A claim whose supported-rule needs K7 (A1) cannot be "supported". A6 does not depend on K7; its exposure to K6 is stated.
- Every number in the write-up is taken from a file of the package and names that file.

Checks of the write-up (`audit_step4_writeup.py`, reads only the result files, shares no code with `step4_v3.py`):

| # | Check | Pass rule |
|---|---|---|
| W1 | C runtime (A3) | from `runtime.csv`: 52 rows, every `plan_ok`, `sajb_bytes = runtime_file_model` for all, max \|c_ppl − sim_ppl\| recomputed ≤ 0.001 and equal to the number in the write-up to 4 significant digits; min greedy equal |
| W2 | MCU files | the 5 esp32s3 files: `sajb_bytes` ≤ 6 MiB (6,291,456) and `arena_bytes` ≤ 320 KiB (327,680); numbers in the write-up equal |
| W3 | K7 numbers | from `checks.json` and the run report: the two failing files, their argmax and \|ΔPPL\| equal the write-up |
| W4 | K7 diagnostic | from `diag/diag_k7.json` rows: recompute per file min argmax and max one-stream \|ΔPPL\| for decoder / noise / k8; equal to the write-up to 4 digits |
| W5 | K6 | from `diag/diag_k6.json`: per seed the held-out windows hit and longest run; equal to the write-up; total hitting the 512 = 1 |
| W6 | A6 | from `kd.csv`, seed 0, configs F12 and F20_T25 (F20 where F20_T25 = F20): min and max gap closed over 3 models x 2 sets, every CI of the difference < 0; equal to the write-up to 1 decimal |
| W7 | A2 | from `sizes.csv`: count of `.saja` = any model (0), `.sajb` = runtime-file model (42), range of `.saja − weights-only` |
| W8 | Seeds touched by K6 | A6 verdict rows use seed 0 only (by construction of the rule); state whether seed 0 has 0 windows hitting the 512 |

The audit passes only if W1-W8 all pass. If one fails, the write-up is corrected from the file, never the reverse.

## Part 2: validation of the 9 Dec paper (number check)

Output: `paper/PAPER_NUMBER_CHECK.md`.

Method: take every numeric claim in the text of `latest_paper_2026-12-09.pdf`. For each, find the v3 result (index section 2,
then the result file). Classify:

| Class | Meaning |
|---|---|
| OK | equals the result file (to the printed digits) in the same setting (score, LUT, set) |
| OK-v1 | a v1 number that is still the current source (Step 0, v1 Pi runs), and the text says so or must say so |
| WRONG | a v3 result exists and differs |
| UNSUPPORTED | no result file contains it |
| REJECTED | the index marks the claim rejected |

Pass rule for the paper: no WRONG, UNSUPPORTED or REJECTED left in the corrected text. (The current PDF is expected to fail;
the point is the list.)

## Part 3: corrected text

Output: `paper/CORRECTED_TEXT.md`: for each WRONG / UNSUPPORTED / REJECTED item, the PDF sentence, the replacement sentence,
and the result file + setting each number comes from. Nothing is applied to Overleaf from here.

## Not in scope

- Any run on a Pi, an ESP32-S3 or a power meter. Any new Kaggle run (kaggle.com is blocked from this environment).
- Changing any pass rule or verdict produced by an earlier run.
