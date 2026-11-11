"""Step 4 settings: compressed model assembly (13) and optional knowledge-distillation recovery (14).

Inputs (found by the Kaggle notebook and passed as environment variables):
    STEP0_CODE     llama_tf.py, llama_config.py, llama2c_format.py, step0_config.py, step0_build_lut.py
    STEP0_RESULTS  models/tinystories-*.bin, data/calibration.npz, data/val.bin, data/train.bin, data/tok2048.model
    STEP1_RESULTS  data/eval_windows.npz (held-out windows)
    STEP2_CODE     step2_allocate.py, step2_config.py (Step 2 group quantizer and storage model)
    STEP2_RESULTS  <model>/<scenario>.json (refined allocations of the sweep and Raspberry Pi scenarios)
    STEP3_CODE     step3_kv.py, step3_config.py (KV-cache simulation, static key scales, packed-cache decoder)
    STEP3_RESULTS  <model>/kv_for_step4_esp32s3.json (ESP32-S3 allocation + KV scheme selected in Step 3)
Outputs go to STEP4_OUT (Kaggle: /kaggle/working/step_4_results, local: step_4/results).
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
STEP2_CODE = Path(os.environ.get("STEP2_CODE", HERE.parent / "step_2"))
STEP2_RESULTS = Path(os.environ.get("STEP2_RESULTS", STEP2_CODE / "results"))
STEP3_CODE = Path(os.environ.get("STEP3_CODE", HERE.parent / "step_3"))
STEP3_RESULTS = Path(os.environ.get("STEP3_RESULTS", STEP3_CODE / "results"))
OUT = Path(os.environ.get("STEP4_OUT", "/kaggle/working/step_4_results" if ON_KAGGLE else HERE / "results"))

for p in (STEP0_CODE, STEP2_CODE, STEP3_CODE):
    sys.path.insert(0, str(p))
import step0_config as C0  # noqa: E402
import step3_config as C3  # noqa: E402

KV = C3.KV
MODELS = list(C0.MODELS)
SEQ_LEN = C0.SEQ_LEN
GS = C0.LUT_GROUP_SIZE            # 32: group size of every quantized matrix (one FP32 scale per group)
SEED = 0

# ---------------------------------------------------------------- 13. which allocations are assembled
# "esp32s3": the allocation + KV scheme Step 3 selected for the ESP32-S3 (ILP re-solved with the KV term).
# Step 2 scenarios: their refined allocation. The sweeps get the model's Step 3 ESP32 KV scheme attached
# (Step 2 only assumed a placeholder cache); the Raspberry Pi gets a full-context INT8 cache, which its
# 64 MB RAM budget allows and which Step 3 measured as free (dPPL <= 0.001).
STEP2_CONFIGS = [  # (Step 2 scenario file, KV scheme to attach)
    ("rpi3bplus_kv8", "rpi"),
    ("F30", "esp32s3"),
    ("F20", "esp32s3"),
    ("F15", "esp32s3"),
    ("F12", "esp32s3"),
    ("F20_T25", "esp32s3"),
]
RPI_KV = KV("k8c_v8", k_bits=8, v_bits=8)
ARTIFACT_MAGIC = b"SAJA"
ARTIFACT_VERSION = 1

# packed-file decoder check (NumPy, compact layout + real packed ring-buffer cache) vs the TF simulation
DECODER_TOKENS = 512              # 2x the trained context, so the ring buffer wraps many times
SAMPLE_TOKENS = 256               # sampled story from the ESP32-S3 file (training-free and KD)
SAMPLE_TEMPERATURE = 0.8
PPL_BATCH = 64

# ---------------------------------------------------------------- 14. optional KD recovery
# Student = the assembled model: same bits, heads, SVD ranks, dropped blocks and KV scheme. Weights are
# trained through fake quantization (straight-through estimator); removed heads and dropped blocks stay
# removed; the KV cache rules (static key scales from the training-free model, per-token values, sinks +
# window) are applied in the forward pass with a straight-through estimator too.
# Teacher = the FP32 SLM with a full FP32 cache. Loss = KL(teacher || student) on TinyStories train
# windows (never the calibration stories or the held-out windows).
# Checkpoints are re-quantized, the key scales re-calibrated, and the one with the lowest calibration PPL
# (step 0 = training-free included) is kept; the held-out PPL is reported, never used for selection.
KD_SKIP = ("rpi3bplus_kv8",)      # FP32 weights + INT8 cache: nothing to recover
KD_STEPS = 300
KD_BATCH = 32                     # windows of SEQ_LEN tokens
KD_LR = 2e-4                      # peak; linear warmup, cosine decay to 0
KD_WARMUP = 20
KD_BETAS = (0.9, 0.95)
KD_GRAD_CLIP = 1.0
KD_TEMPERATURE = 1.0
KD_EVAL_EVERY = 100
