# Step 3 (v3): log

## 2026-11-25: one full run on Kaggle (user: "push in kaggle code and test")

### Before the run
- **Plan first:** `STEP3_V3_PLAN.md` (parts A–E, checks K1–K9, claims V1–V7 with pass rules) was written before the code.
- **Code:** `step3_v3.py` (runs, KIVI and StreamingLLM simulation, NumPy decoders, joint vs sequential, report),
  `runtime_size_v3.py` (exact runtime-file bytes with k16 / k8), `make_step3v3_notebook.py`, `audit_step3v3.py`.
  `step3_kv.py`, `step3_config.py`, `step2_allocate.py`, `step2_config.py` and `runtime_size.py` are used unchanged.
- **KIVI details** were read from the paper (arXiv 2402.02750v2) and the KIVI code (`llama_kivi.py`, `utils_quant.py`):
  keys after RoPE, groups of G = 32 tokens per channel; values per token in groups of 32; residual R = 128 (paper) and
  32; attention before the flush. The Triton kernels were not read, so FP16 for scale and zero point is an assumption.
- **Local checks** (no NumPy / TensorFlow on this PC):
  - `runtime_size_v3.py` = 50 of 50 measured `.sajb` files (26 from step5cluster, 21 from Step 5, 3 from Step 6), and
    0 mismatches with `runtime_size.py` on 2,628 options without k16 / k8.
  - The audit's own formulas = 54 of 54 Step 6 KL records and 30 of 30 clustering records.
  - The 8M allocation behind the text's "0.016" is 6,320,448 B by this formula too: 28,992 B over 6 MiB.
  - All notebook cells parse; all scripts compile.
- **Mistakes of mine, fixed before the run:** the smoke test decoded fewer tokens than the 256-slot ring (the byte
  check would have failed); weights-only runs were filtered by the runtime-file size; a layer with two k16 units was
  counted once; parallel tasks of one run could have written the same base file at the same time.

### Kaggle
- **Dataset** `step-3-v3-code` (new, private). **Inputs of both kernels:** `step-0-code`, `step-3-v3-code`, outputs of
  `step-0`, `step1v3`, `step1`, `step1cluster`.
- **GPU quota** before the run: 3.16 of 30 h used.
- **`step3v3cpu`** v1 (CPU, no GPU quota) pushed at about 15:10 IST: unit tests.
  - v1: 26 of 27 tests passed. U9 compared against a simulator that still held key scales from a smaller calibration
    batch (a bug of the test; the evaluator's value was already the recorded one). The test was fixed.
  - **v2: UNIT OK, 27 of 27.** Among them: runtime bytes = 50 measured files; packed cache bytes = formula in 525 cases;
    `rt` option bytes = `runtime_size.py` (7,711 options); NumPy decoders = simulation for K4/V4, K4/V8, K8/V8,
    StreamingLLM FP16, KIVI-4 and KIVI-2 (argmax 100 %, PPL within 0.0005, bytes equal); evaluator = `step3_kv`.
- **`step3v3`** v1 (T4 x2) pushed at 15:13 IST and started at once (no queue). The code it runs has the same SHA-256 as
  `step3_v3.py` here (81173e2e...). It starts with the smoke test.
- **`step3v3` v1 stopped by its smoke test** (15:21 IST; 0.13 GPU h): all compute parts ran, then the report failed on a
  keyword clash of mine (`compare(..., a=..., b=...)`). The full run was not started, as designed. Two fixes: the
  keyword names; the report + assertions are now callable on their own (`--smoke-report`).
- **Report test without GPU:** `step3v3cpu` v3 ran the report on the 51 smoke outputs of v1 (`smoke_out.bin` in the dataset):
  **SMOKE OK**. K1a max |ΔPPL| 2.6e-7, K1b 2.6e-7, K2 50 / 50, K3–K9 pass on 1M. (K1c needs the `pubS` runs, which the
  smoke test does not include.)
- **`step3v3` v2** (T4 x2) pushed at 15:28 IST with the same notebook; code SHA-256 5e40d65d...
- **v2 waited about 50 min in the queue** and passed the smoke test (SMOKE OK, 16:25 IST). The full run started.

### Results (2026-11-25, 20:00 IST)
- **`step3v3` v2: COMPLETE**, 38 of 38 tasks exit 0 (29 main tasks: 12,060 s); GPU quota 3.16 -> 6.97 h (v1 + v2).
  It took longer than my first estimate of 3 hours (about 3 h 35 min from the smoke test to the end).
- **Files:** `results/v3_run/` (452 files from `step3v3_results.zip`, zip test ok; `kaggle_kernel_v2.log`).
- **Audit:** no errors; one interval touches 0 (`borderline_check.py`).
- **Verdicts:** V1, V3 supported; V4, V5, V6 corrected; V2, V7 descriptive.
- **Not applied:** the text corrections; `Methodology_Architecture_v3.docx` is unchanged.

### Re-check (user: "check")
- Kaggle: `step3v3` and `step3v3cpu` COMPLETE. All 452 files on disk equal the files in the downloaded zip. Audit repeated: same result.
- **Corrected in my documents:** the file count was 452, not 485 (folders were counted). **Added, left out before:** the V4 failures of
  the weights-only runs (1M, 8M), the two 8M cases where clustering is worse held-out, and the weights-only files over 6 MiB.
  The verdicts do not change.
