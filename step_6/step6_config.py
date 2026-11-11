"""Step 6 settings: Tier 1 revision experiments (reviewer risk sheet), reusing the code of Steps 0-4 unchanged.

Inputs (found by the Kaggle notebook and passed as environment variables):
    STEP0_CODE / STEP0_RESULTS   models, calibration.npz, val.bin, latency LUT, device_budgets.json
    STEP1_CODE / STEP1_RESULTS   step1_profile.py; sensitivity tables (S, Hessian score, true dPPL), eval windows
    STEP2_CODE / STEP2_RESULTS   step2_allocate.py; <model>/<scenario>.json allocations
    STEP3_CODE / STEP3_RESULTS   step3_kv.py; <model>/step3.json, kv_for_step4_esp32s3.json
    STEP4_CODE / STEP4_RESULTS   step4_assemble.py; <model>/step4.json, <model>/artifacts/*.saja
Outputs go to STEP6_OUT (Kaggle: /kaggle/working/step_6_results, local: step_6/results).
Importing this module sets the environment so that the earlier steps' configs find the same inputs and never write
into their own result folders.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _p(env, default):
    return Path(os.environ.get(env, default))


STEP0_CODE = _p("STEP0_CODE", ROOT / "step_0")
STEP0_RESULTS = _p("STEP0_RESULTS", STEP0_CODE / "results")
STEP1_CODE = _p("STEP1_CODE", ROOT / "step_1")
STEP1_RESULTS = _p("STEP1_RESULTS", STEP1_CODE / "results")
STEP2_CODE = _p("STEP2_CODE", ROOT / "step_2")
STEP2_RESULTS = _p("STEP2_RESULTS", STEP2_CODE / "results")
STEP3_CODE = _p("STEP3_CODE", ROOT / "step_3")
STEP3_RESULTS = _p("STEP3_RESULTS", STEP3_CODE / "results")
STEP4_CODE = _p("STEP4_CODE", ROOT / "step_4")
STEP4_RESULTS = _p("STEP4_RESULTS", STEP4_CODE / "results")
OUT = _p("STEP6_OUT", "/kaggle/working/step_6_results" if ON_KAGGLE else HERE / "results")

for k, v in dict(STEP0_CODE=STEP0_CODE, STEP0_RESULTS=STEP0_RESULTS, STEP1_RESULTS=STEP1_RESULTS,
                 STEP2_CODE=STEP2_CODE, STEP2_RESULTS=STEP2_RESULTS, STEP3_CODE=STEP3_CODE,
                 STEP3_RESULTS=STEP3_RESULTS).items():
    os.environ[k] = str(v)
os.environ.setdefault("STEP0_BUDGETS", str(STEP0_CODE / "device_budgets.json"))
# the earlier steps' own output folders: scratch space under OUT (Step 4's assemble() writes new files here)
os.environ["STEP1_OUT"] = str(OUT / "_scratch_step1")
os.environ["STEP2_OUT"] = str(OUT / "_scratch_step2")
os.environ["STEP3_OUT"] = str(OUT / "_scratch_step3")
os.environ["STEP4_OUT"] = str(OUT)
for p in (STEP4_CODE, STEP3_CODE, STEP2_CODE, STEP1_CODE, STEP0_CODE, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import step0_config as C0  # noqa: E402
import step3_config as C3  # noqa: E402

KV = C3.KV
MODELS = list(C0.MODELS)
SEQ_LEN = C0.SEQ_LEN
SEED = 0
MCU = "esp32s3"                   # the microcontroller-class budget (6 MiB storage, 320 KiB RAM)
PI = "rpi3bplus"                  # the Raspberry Pi budget (file name only)

# ---------------------------------------------------------------- A. extra sensitivity proxies (R8)
# For every Step 1 option (same perturbations): KL(p_FP32 || p_option) on the calibration tokens, the diagonal
# empirical Fisher F = E_seq[g^2] (per-sequence gradients, 256 calibration stories) -> score sum F * dW^2, and the
# plain weight error sum dW^2. "random" (rho of random scores) is computed in the report.
N_RANDOM_PROXY = 100              # random score draws for the random baseline

# ---------------------------------------------------------------- B. multi-layer fidelity (R5)
FID_BUDGETS = (0.30, 0.20, 0.15, 0.12)   # storage fractions for the budgeted pool
FID_PER_BUDGET = 15                      # distinct allocations per fraction (ILP with log-normal noise on S)
FID_NOISE_SIGMA = 1.0
FID_RANDOM = 40                          # allocations with a uniformly random option per layer (no budget)
FID_WINDOWS = 128                        # held-out windows for the measured PPL (first 128 of the 512)

# ---------------------------------------------------------------- D. MCU budget re-solve (R6)
# Storage = exact bytes of the runtime file (step_6/runtime_size.py, checked 35/35 against Step 5).
# Candidate set C = the five Step 3 schemes + full-context and bounded INT8 caches + K4/V8 with the longest ring.
ORIG_SCHEMES = list(C3.STEP2_KV_SCHEMES)
NEW_SCHEMES = [
    KV("n6_k8v8_full", k_bits=8, v_bits=8),                                   # full 256-token context
    KV("n6_k8v8_s4w124", k_bits=8, v_bits=8, sinks=4, window=124),
    KV("n6_k8v8_s4w252", k_bits=8, v_bits=8, sinks=4, window=252),
    KV("n6_k4v8_s4w252", k_bits=4, v_bits=8, k_out_frac=C3.OUT_FRAC, sinks=4, window=252),
]
ALL_SCHEMES = ORIG_SCHEMES + NEW_SCHEMES

# ---------------------------------------------------------------- F. per-window statistics (M1, R9)
SWEEPS = ("F30", "F20", "F15", "F12", "F20_T25")
BOOTSTRAP = 10_000                # resamples of the 512 held-out windows (paired for differences)
