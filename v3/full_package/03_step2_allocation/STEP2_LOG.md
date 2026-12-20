# Step 2 (v3): log

## 2026-11-23: check of the v3 text

- `STEP2_V3.md` and `step2_v3_check.py`: every number of the v3 Step 2 text against the recorded runs. No new run.

## 2026-11-24: one full run on Kaggle (user: "implement step 2 in kaggle")

### Before the run
- **Plan first:** `STEP2_V3_PLAN.md` (runs, checks K1–K7, claims S1–S9 with pass rules) was written before the code.
- **Code:** `step2_v3.py` (runs, second refinement path, Hessian ILP on the same space, M2, M6, report) and
  `step2_v3_scale.py` (M3). They call `Llm_evaluation/step_2/step2_allocate.py` / `step2_config.py`, which are
  copied to Kaggle unchanged.
- **`make_step2v3_notebook.py`:** writes `step2v3.ipynb` (GPU) and `step2v3cpu.ipynb` (CPU), and stages the dataset.
- **Found while reading:**
  - The Step 6 KL run used the **original** gcc LUT (FP32 1.2307 ms for 1M), not the re-timed one. The `repro` run
    therefore reads the original LUT from the `step-0` output.
  - The original LUT has no k16 / k8 rows, so the storage asserts use the zig cc LUT (storage does not depend on it).
  - `R4` (step2cluster, KL) is not the Step 6 KL run with a new LUT: it took the KL scores of the S-ordered heads.
    This run uses the Step 1 v3 table, where the heads are ordered by KL.
- **Mistakes of mine, fixed before the run:**
  - `STEP2_V3.md` named the 8M MCU kv4 case as the largest refinement gain of the KL run. It is 3M F20_T25
    (18.500 → 16.947).
  - In `step2_v3.py`: the S4 test compared against the wrong number of cases; the re-evaluation left the evaluator on
    the unseen windows; a `max` over tuples could compare dicts on a tie.
- **Local checks** (NumPy is stubbed; no local NumPy, TF or OR-Tools): all scripts compile; all notebook cells parse;
  63 allocations of the Step 6 KL run exist in the no-cluster space with the recorded storage; the ablation variants
  nest as expected, and "all" / "all − k" equal the full / no-cluster spaces; the storage asserts pass with scale
  bytes 4 and 2; every required option has a Hessian score.
- **Audit:** `audit_step2v3.py` shares no code with the run. Its byte formulas were tested on 294 allocations of
  step2cluster R0 / R1 / R2off / R2on: 0 mismatches.

### Kaggle
- **Dataset** `step-2-v3-code` (new, private). **Inputs of both kernels:** `step-0-code`, `step-2-v3-code`, outputs of
  `step-0` and `step1v3`.
- **GPU quota** before the run: 0.91 of 30 h used.
- **`step2v3cpu`** v1 (CPU, no GPU quota) pushed at 21:43 IST: smoke test on 1M, then M3.
- **Wrong estimate, and a design mistake:** the smoke test on CPU was still running after 72 min (I expected a few
  minutes), and its output was captured, so the live log could not show progress.
- **Change of plan (22:57 IST, before any result):**
  - the smoke test is now the first cell of the GPU kernel, with live output; the notebook stops if it fails;
  - M3 moved to its own CPU kernel, `step2v3scale`.
  - `step2v3cpu` v1 is left running: the CLI cannot cancel a run, and it uses no GPU quota. Its output is not used.
- **`step2v3`** v1 (T4 x2) pushed at 22:57 IST: QUEUED. The code in the dataset was downloaded back and is
  byte-identical to `step2_v3.py` here.
- **`step2v3scale`** v1 pushed at 22:57 IST: COMPLETE, 108 problems in 97 s.
  - Files: `results/scaleup/scaleup.csv`, `scale.log`.
  - All 108 problems are proven optimal and within budget. Largest time 13.79 s (64 layers x 200 options,
    storage + latency, seed 2).
- **`step2v3cpu`** v1 finished later (COMPLETE). **The smoke test passed on CPU:** SMOKE OK on 1M, F15 + MCU kv4 (gcc
  runs: F20_T25). Files: `results/smoke_cpu/`.
  - K1: `repro` = the Step 6 KL run (6 of 6 rows, max |dPPL| 8.5e-7). K3: 0 index mismatches. K4: base PPL equal to
    Step 1 v3 to 4.1e-7. K5: 53 allocations, none over budget. K7: 211 solves, all optimal.
  - It also ran M3 a second time, in another session: `results/scaleup/scaleup_second_session.csv`.
  - **Report bug seen in the smoke test:** S5 prints "rejected" when its F12 runs are missing. It cannot happen in the
    full run, and the verdicts are read from the CSV / JSON files, so the running code was not changed.
- **Network:** the two first watchers on this PC ended with a DNS error. Kaggle was not affected.
- **M3, two sessions:** `scaleup.csv` ran on an AMD EPYC 7B12, `scaleup_second_session.csv` on an Intel Xeon @ 2.20 GHz
  (model 79). All 108 problems are optimal in both, with identical objectives. On solves above 0.2 s the second is
  1.54-1.80x slower (median 1.64x, n = 55). Largest solve: 13.79 s and 21.94 s. **Solve times are quoted with their CPU.**
- **Audit dry run** on the smoke output: the only flags are the two models and the 256-window set that the smoke test
  does not cover (64 flags). 53 PPLs, 53 allocations, 18 comparisons and 6 repro rows pass.
- **Restart (user: "Yes, restart it"):** `step2v3` v1 was still QUEUED after 41 min. Kaggle's active-events list showed it
  as the only active event (no interactive GPU session), with no reason given; GPU quota 29.09 h left. v1 was stopped in
  the browser at 23:38 IST (CANCEL_ACKNOWLEDGED; it had never started, so it used no GPU time and has no outputs).
  **v2** was pushed at 23:38 IST with the same notebook and the same dataset: QUEUED.
- **v2 started** at about 01:10 IST on 2026-11-25 (seen by the watcher at 01:10:42), so it waited about 92 min in the queue.
  The smoke test passed on the GPU: SMOKE OK, exit 0, 330 s. The full run then started.

### Results (checked 2026-11-25, 14:39 IST)
- **`step2v3` v2: COMPLETE.** 18 of 18 tasks exit 0; main tasks 6,660 s; GPU quota 0.91 -> 3.16 h. The watcher in this
  app had stopped with the earlier session, so the status was read from Kaggle.
- **Files:** `results/v3_run/` (298 files from `step2v3_results.zip`, zip test ok; `kaggle_kernel_v2.log`).
- **Audit** (`audit_step2v3.py`, extended to M2 and M6; `audit_output.txt`): no errors. Its 4 flags are two intervals that
  touch 0, each for both paths and path A. With 10,000 draws and three seeds they stay on the recorded side; 400 draws
  in the first version of the check were too few.
- **Verdicts:** S4, S8, S9 supported; S1, S2, S5, S6, S7 corrected; S3 descriptive.
- **Found while writing:** four sentences of my draft did not match the files (M3 maxima, the 1M latency knee, the MCU
  Hessian comparison, the solver sentence). Fixed before the document was finished.
