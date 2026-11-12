"""Step 0 settings: model sizes, data sizes, training recipe and output folders.

Runs unchanged on Kaggle (outputs go to /kaggle/working/step_0_results) and on the local PC
(outputs go to step_0/results next to this file). Override the folder with STEP0_OUT=<path>.
"""
from __future__ import annotations

import os
from pathlib import Path

from llama_config import LlamaConfig

ON_KAGGLE = Path("/kaggle/working").exists()
HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("STEP0_OUT", "/kaggle/working/step_0_results" if ON_KAGGLE else HERE / "results"))

DATA_DIR = OUT / "data"          # tokenizer, token streams, calibration set
MODEL_DIR = OUT / "models"       # <name>.bin (llama2.c), <name>.weights.h5, training logs
LUT_DIR = OUT / "latency_lut"    # per-device latency look-up tables
REPORT_DIR = OUT / "reports"     # budget check, summaries

SEED = 0

# ---------------------------------------------------------------- 1. base models
# One shared 2,048-token SentencePiece BPE vocabulary (byte fallback) for all three models.
# Sizes are total stored parameters with the classifier tied to the embedding.
VOCAB_SIZE = 2048
SEQ_LEN = 256

MODELS = {
    "tinystories-1m": LlamaConfig("tinystories-1m", dim=128, n_layers=4, n_heads=4, vocab_size=VOCAB_SIZE, max_seq_len=SEQ_LEN),
    "tinystories-3m": LlamaConfig("tinystories-3m", dim=192, n_layers=6, n_heads=6, vocab_size=VOCAB_SIZE, max_seq_len=SEQ_LEN),
    "tinystories-8m": LlamaConfig("tinystories-8m", dim=256, n_layers=9, n_heads=8, vocab_size=VOCAB_SIZE, max_seq_len=SEQ_LEN),
}

# Pre-training recipe (llama2.c defaults, scaled to the model size).
TRAIN = {
    #                 peak lr  steps   batch (sequences of SEQ_LEN tokens)
    "tinystories-1m": dict(lr=1e-3, steps=10_000, batch=128),
    "tinystories-3m": dict(lr=8e-4, steps=15_000, batch=128),
    "tinystories-8m": dict(lr=6e-4, steps=20_000, batch=128),
}
WARMUP_STEPS = 1_000
MIN_LR_FRACTION = 0.1      # cosine decay to 10 % of the peak
WEIGHT_DECAY = 0.1
BETAS = (0.9, 0.95)
GRAD_CLIP = 1.0
STEPS_PER_EPOCH = 1_000    # Keras "epoch" = checkpoint interval (resume granularity)
EVAL_BATCHES = 50

# ---------------------------------------------------------------- 2. calibration data
# Stories taken out of the TinyStories *train* split before tokenizer training and
# pre-training, so they are never trained on; used only for forward passes in later steps.
N_CALIB = 256
TOKENIZER_TRAIN_STORIES = 200_000

# ---------------------------------------------------------------- 3. device budgets -> device_budgets.json
# ---------------------------------------------------------------- 4. latency LUT     -> step0_build_lut.py
LUT_BITS = (32, 8, 4, 3)
LUT_GROUP_SIZE = 32
SVD_RANK_FRACTIONS = (0.125, 0.25, 0.5)   # rank r = fraction x dim, for the MLP weights
ATTN_CONTEXTS = (32, 64, 128, 256)

# k-means weight clustering (CLUSTERING_PLAN.md): one codebook of k float32 values per weight matrix
CLUSTER_KS = (16, 8)                      # 4-bit and 3-bit indices
CLUSTER_ITERS = 100
CLUSTER_DIR = OUT / "clustering"


def ensure_dirs():
    for d in (DATA_DIR, MODEL_DIR, LUT_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
