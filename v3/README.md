# SAJA v3 (KL score, zig cc kernel table, k16 / k8 codebooks)

The v3 runs (Steps 1-5, Kaggle T4 x2 and a Raspberry Pi 4) replace Steps 1-4 of the v1 code in the folders above.

| Folder | What it holds |
|---|---|
| `paper_results/` | The result files (CSV / JSON) behind every number of the paper, with a README mapping tables and claims to files |
| `paper/` | Number check of the 9 Dec paper draft (`PAPER_NUMBER_CHECK.md`) and the corrected text in the v3 setting (`CORRECTED_TEXT.md`) |
| `step4/` | Step 4 v3 results, verdicts, log entries and the independent audit of the write-up (`audit_step4_writeup.py`, 68 checks OK) |
| `CLOSEOUT_PLAN.md` | Plan, checks and pass rules for this close-out, written before the scripts |
| `PI_DEPENDENCIES.md` | What still needs a Raspberry Pi |

The v3 notebook code (`step1_v3.py` ... `step5_r7_*.py`) is still to be added from the local `llm_compression` folder.
