"""Step 2 settings: inputs from Steps 0 and 1, the per-layer option space, budget scenarios, refinement.

Inputs (found by the Kaggle notebook and passed as environment variables):
    STEP0_CODE     llama_tf.py, llama_config.py, llama2c_format.py, step0_config.py, device_budgets.json
    STEP0_RESULTS  models/tinystories-*.bin, data/calibration.npz, latency_lut/lut_<device>_per_layer.csv
    STEP1_RESULTS  <model>/sensitivity_table.csv (S(l, o) = out_err), <model>/summary.json (head order),
                   data/eval_windows.npz (held-out windows for the reported PPL)
Outputs go to STEP2_OUT (Kaggle: /kaggle/working/step_2_results, local: step_2/results).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
HERE = Path(__file__).resolve().parent
STEP0_CODE = Path(os.environ.get("STEP0_CODE", HERE.parent / "step_0"))
STEP0_RESULTS = Path(os.environ.get("STEP0_RESULTS", STEP0_CODE / "results"))
STEP1_RESULTS = Path(os.environ.get("STEP1_RESULTS", HERE.parent / "step_1" / "results"))
BUDGETS_FILE = Path(os.environ.get("STEP0_BUDGETS", STEP0_CODE / "device_budgets.json"))
OUT = Path(os.environ.get("STEP2_OUT", "/kaggle/working/step_2_results" if ON_KAGGLE else HERE / "results"))

sys.path.insert(0, str(STEP0_CODE))
import step0_config as C0  # noqa: E402

MODELS = list(C0.MODELS)
GS = C0.LUT_GROUP_SIZE            # 32, group size of every quantized matrix (and of its scales)
WEIGHT_BITS = (32, 8, 4, 3)       # 32 = left in FP32
SCALE_BYTES = 4                   # one FP32 scale per group of GS weights (same as Step 0 storage_bytes);
                                  # --scale-bytes 2 = float16 scales (clustering run R2)

# ---------------------------------------------------------------- k-means weight clustering (STEP2_CLUSTER_PLAN.md)
# Off by default: the published run is reproduced unchanged. On (--cluster): attention ak16 / ak8 (all heads only),
# MLP mk16 / mk8 (full rank only) and head k16 / k8, one float32 codebook of k values per matrix (Step 1 codebooks).
USE_CLUSTER = False
CLUSTER_KS = (16, 8)
CLUSTER_INDEX_BITS = {16: 4, 8: 3}
CLUSTER_OUT = Path(os.environ.get("STEP2_CLUSTER_OUT", OUT / "clustering"))   # validation: .../clustering_validation
STEP1_CLUSTER = Path(os.environ.get("STEP1_CLUSTER", STEP1_RESULTS / "clustering"))   # <model>/codebooks.npz + table
STEP6_PROXIES = Path(os.environ.get("STEP6_PROXIES", HERE.parent / "step_6" / "results" / "proxies"))
EXTRA_LUT_DIR = Path(os.environ["STEP2_LUT_DIR"]) if os.environ.get("STEP2_LUT_DIR") else None  # searched first
SCORE = "out_err"                 # S (published); "kl" = KL(logits) for every row (Step 6 proxies + cluster rows)
BOOT_RESAMPLES = 1000             # paired bootstrap over the 512 held-out windows (Step 1 clustering rule)
ADD_ILP_BUDGETS = (0.20, 0.15, 0.12)   # C3: K-best ILP allocations per storage fraction
ADD_ILP_K = 10
ADD_RANDOM = 30                   # C3: random allocations that meet ADD_RANDOM_F
ADD_RANDOM_F = 0.30
LATENCY_SCENARIOS = ("rpi3bplus_kv8", "esp32s3_kv8", "esp32s3_kv4", "F20_T25")   # run R3

# ---------------------------------------------------------------- clustering validation (STEP2_CLUSTER_VALIDATION_PLAN.md)
# Off by default: the published runs are unchanged.
REFINE_BOTH = False               # --refine-both: also refine from the clustering-off ILP solution, keep the lower calib PPL
EVAL_SET = "step1_512"            # held-out set of Evaluator: Step 1's 512 windows (published) or "step0_rest"
STEP0_REST = (512, 6400)          # "step0_rest" = Step 0 validation windows 512 .. 6399 of val.bin (256 tokens each)
REEVAL_METHODS = ("ilp_refined", "ilp_refined_both")

# ---------------------------------------------------------------- option space of one layer l
# One option per layer = (attention bits, heads kept) x (MLP bits, full or SVD rank r), or "drop".
# The tied embedding / classifier (l = -1) is its own group with options w32 / w8 / w4 / w3.
# The additive cost of a combined option is the sum of the Step 1 single-option scores:
#     S(l, attn wb + heads h + mlp wb' + svd r) = S(attn wb) + S(heads h) + S(mlp wb') + S(svd r)
# The greedy refinement below corrects where this sum is wrong.

# ---------------------------------------------------------------- KV cache (placeholder until Step 3)
# Step 3 designs the KV scheme; here it is a fixed input per scenario that sets the KV term of the RAM
# constraint and the attention kernel of the latency LUT. Its quality cost is not simulated in Step 2.
#   name: (bits, cached tokens)
KV_SCHEMES = {"kv32": (32, C0.SEQ_LEN), "kv8": (8, C0.SEQ_LEN), "kv4": (4, C0.SEQ_LEN)}

# ---------------------------------------------------------------- budget scenarios
# "device": the budgets of step_0/device_budgets.json (latency from that device's LUT, or the Kaggle CPU
#           LUT as a stand-in when the device has not been profiled yet).
# "sweep":  storage F as a fraction of the model's FP32 file and latency T as a fraction of its dense FP32
#           latency on the LUT device; RAM unconstrained. Uniform INT8 is about 0.28 of FP32 storage.
DEVICE_SCENARIOS = [("rpi3bplus", "kv8"), ("esp32s3", "kv8"), ("esp32s3", "kv4")]
SWEEP_SCENARIOS = [
    # name        F frac  T frac  KV
    ("F30",       0.30,   None,   "kv8"),
    ("F20",       0.20,   None,   "kv8"),
    ("F15",       0.15,   None,   "kv8"),
    ("F12",       0.12,   None,   "kv8"),
    ("F20_T25",   0.20,   0.25,   "kv8"),
]
FALLBACK_LUT_DEVICE = "kaggle_cpu"

# ---------------------------------------------------------------- ILP
SOLVER = "SCIP"                   # OR-Tools pywraplp backend (exact MILP); CBC as fallback
SOLVER_TIME_LIMIT_S = 120
K_BEST = 4                        # alternative ILP solutions (no-good cuts) offered to the refinement

# ---------------------------------------------------------------- greedy refinement (end-to-end PPL)
# Selection uses the calibration stories (never the held-out windows); reported PPL uses the
# 512 held-out windows of Step 1, so the refinement cannot overfit the reported number.
REFINE_ROUNDS = 4
REFINE_TOL = 1e-3                 # relative calibration-PPL improvement needed to accept a move
ALPHA_CLIP = (0.25, 8.0)          # bounds of the per-layer non-additivity correction
PPL_BATCH = 64
SEED = 0
