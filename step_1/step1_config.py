"""Step 1 settings: where the Step 0 inputs are, the option catalogue and the validation sizes.

Inputs reused from Step 0 (located by the Kaggle notebook and passed as environment variables):
    STEP0_CODE     folder with llama_tf.py, llama_config.py, llama2c_format.py, step0_config.py
    STEP0_RESULTS  folder with models/tinystories-*.bin and data/{calibration.npz, tok2048.model}
Outputs go to STEP1_OUT (Kaggle: /kaggle/working/step_1_results, local: step_1/results).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
HERE = Path(__file__).resolve().parent
STEP0_CODE = Path(os.environ.get("STEP0_CODE", HERE.parent / "step_0"))
STEP0_RESULTS = Path(os.environ.get("STEP0_RESULTS", STEP0_CODE / "results"))
OUT = Path(os.environ.get("STEP1_OUT", "/kaggle/working/step_1_results" if ON_KAGGLE else HERE / "results"))

sys.path.insert(0, str(STEP0_CODE))
import step0_config as C0  # noqa: E402

MODELS = list(C0.MODELS)          # tinystories-1m / 3m / 8m
SEED = 0

# ---------------------------------------------------------------- 5. option catalogue per layer l
# Every option is applied ALONE to the uncompressed model; joint choices are Step 2's job.
#   attn / mlp  w{8,4,3}         group-wise symmetric round-to-nearest, group = 32 along the input dim
#                                (same format as the Step 0 LUT kernels in lut_bench.c)
#   mlp         svd{r}           rank-r truncated SVD of w1, w2, w3 (ranks = Step 0 LUT ranks)
#   attn        prune_head{j}    remove head j only (gives the per-head order)
#   attn        heads{h}         keep h heads: remove the H-h heads with the lowest S(l, prune_head)
#   block       drop             skip the whole transformer block
#   head (l=-1) w{8,4,3}         tied embedding / classifier quantized
#   attn / mlp  k{16,8}          k-means weight clustering, one float32 codebook per matrix (Step 0
#                                step0_cluster.kmeans_1d, converged); family "cluster"
#   head (l=-1) k{16,8}          the same for the tied embedding / classifier
QUANT_BITS = (8, 4, 3)
GROUP_SIZE = C0.LUT_GROUP_SIZE    # 32
CLUSTER_KS = (16, 8)              # 4-bit / 3-bit indices
CLUSTER_ITERS = 1000              # cap; stops earlier at centroid shift < 1e-7 (Step 0 "k16x" / "k8x")
CLUSTER_FAMILY = "cluster"
CLUSTER_REF_BITS = (4, 3)         # w4 / w3 re-measured as paired references for k16 / k8
CLUSTER_OUT = OUT / "clustering"  # --only cluster writes here; the published results stay untouched
BOOT_RESAMPLES = 1000             # paired bootstrap over the held-out windows (as step0_cluster.py)

# ---------------------------------------------------------------- 6. forward-pass metrics
N_PROFILE = 256                   # calibration stories used for every forward-only score (all of them)
PROFILE_BATCH = 64

# ---------------------------------------------------------------- 8. validation
EVAL_WINDOWS = 512                # held-out TinyStories-valid windows of SEQ_LEN tokens for the true dPPL
EVAL_BATCH = 64
HUTCH_SAMPLES = 64                # Hutchinson probes for tr(H) of every weight matrix
HESS_BATCH = 32                   # calibration sequences per Hessian-vector product
RHO_TARGET = 0.8
