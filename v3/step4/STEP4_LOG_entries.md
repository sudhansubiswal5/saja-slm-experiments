<!-- Append below the last line of STEP4_LOG.md -->

### After the GPU run (25-26 Nov, recorded on 20 Dec from the result files)
- **`step4v3diag` v1: COMPLETE**, `results/diag/diag.log` ends "DIAG OK". Outputs `diag_k6.json`, `diag_k7.json`.
- **`step4v3rt` v1: COMPLETE.** `rt.json` (raw C runtime output) and the C runtime columns of `runtime.csv` are filled for
  52 of 52 files. The run audit was re-run with them: 0 errors, 52 C runtime rows (`audit_output.txt`).
  These outputs were already in the folder by 16 Dec (they are in `SAJA_paper_files.zip`); the log entry was missing.

## 2026-12-20: write-up without a Pi (user: "i dont have pi just go till pi")
- No new run. Plan for the write-up and its audit written first: `saja_v3_closeout/CLOSEOUT_PLAN.md` (checks W1-W8).
- Source: `SAJA_paper_files.zip` of 16 Dec (the PC folder was not reachable from the session). **Compare with the PC copy of
  `results/v3_run/` and `results/diag/` before trusting this entry.**
- **K6 and K7 stay FAIL.** Diagnostic, descriptive only:
  - K6: the one window is from seed 1 (held-out windows 83-84, 166-token run). Seeds 0 and 2 touch none of the 512. Unseen
    windows: 7 / 7 / 12 per seed.
  - K7: the decoder gives the same PPL on the CPU as in the GPU run, but the simulation moves (8M F15 distilled 5.5745 → 5.5960).
    On the CPU, 8M F15 distilled is within the noise of the simulation itself. **3M F20_T25_orig is not explained by noise**
    (0.0106 on the K7 sequence, up to 0.0296 on one stream, noise 0.0078). The C runtime matches the simulation for both files.
- **Verdicts written** into the plan: A1 corrected, A2 corrected, A3 supported, A4 supported for `.saja`, A5 descriptive,
  A6 corrected (31.4-85.9 %; F12 76.0-85.9 %), A7 descriptive.
- `results/v3_run/STEP4_V3_RESULTS.md` written, ending with "Corrected text (proposed, not applied)".
- `audit_step4_writeup.py` (reads only result files, no shared code): 68 checks, **AUDIT OK**. First run passed; nothing changed
  after it.
- Open: why the NumPy decoder exceeds the noise level for 3M F20_T25_orig (a float64 decoder run on Kaggle would tell).
  Not needed for any claim: that config is a comparison only.
