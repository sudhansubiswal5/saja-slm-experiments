"""Step 3 settings: KV-cache compression (N3) - quantized keys / values, attention sinks + sliding window.

Inputs (found by the Kaggle notebook and passed as environment variables):
    STEP0_CODE     llama_tf.py, llama_config.py, llama2c_format.py, step0_config.py, device_budgets.json
    STEP0_RESULTS  models/tinystories-*.bin, data/calibration.npz, data/val.bin, data/tok2048.model, latency_lut/
    STEP1_RESULTS  data/eval_windows.npz (held-out windows), <model>/sensitivity_table.csv, <model>/summary.json
    STEP2_CODE     step2_allocate.py, step2_config.py (the ILP is re-solved with the Step 3 KV memory model)
    STEP2_RESULTS  <model>/<scenario>.json (Step 2 allocations, re-measured here with the KV cache simulated)
Outputs go to STEP3_OUT (Kaggle: /kaggle/working/step_3_results, local: step_3/results).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

ON_KAGGLE = Path("/kaggle/working").exists()
HERE = Path(__file__).resolve().parent
STEP0_CODE = Path(os.environ.get("STEP0_CODE", HERE.parent / "step_0"))
STEP0_RESULTS = Path(os.environ.get("STEP0_RESULTS", STEP0_CODE / "results"))
STEP1_RESULTS = Path(os.environ.get("STEP1_RESULTS", HERE.parent / "step_1" / "results"))
STEP2_CODE = Path(os.environ.get("STEP2_CODE", HERE.parent / "step_2"))
STEP2_RESULTS = Path(os.environ.get("STEP2_RESULTS", STEP2_CODE / "results"))
OUT = Path(os.environ.get("STEP3_OUT", "/kaggle/working/step_3_results" if ON_KAGGLE else HERE / "results"))

sys.path.insert(0, str(STEP0_CODE))
import step0_config as C0  # noqa: E402

MODELS = list(C0.MODELS)
SEQ_LEN = C0.SEQ_LEN              # 256, the context the models were trained on
SEED = 0


# ---------------------------------------------------------------- one KV-cache scheme
@dataclass(frozen=True)
class KV:
    """How the K / V cache of every layer is stored.

    k_bits / v_bits   32 = FP32, else symmetric INT8 / INT4 round-to-nearest
    k_mode            "channel": one static scale per channel, calibrated offline (keys have outlier channels)
                      "token":   one dynamic scale per (token, head), like the values
    k_out_frac        share of key channels kept in INT8 (the largest-|K| channels of the layer), rest k_bits
    v_bits            values: dynamic per-(token, head) scale, group = head_dim (32) values
    sinks             first `sinks` tokens are kept for the whole generation, stored in FP16
    window            the most recent `window` tokens (current one included); None = full cache, no eviction
    Keys are cached before RoPE and rotated with their cache position when read (StreamingLLM), so the
    distance query -> sink never exceeds sinks + window - 1, however long the generation runs.
    """
    name: str
    k_bits: int = 32
    v_bits: int = 32
    k_mode: str = "channel"
    k_out_frac: float = 0.0
    sinks: int = 0
    window: int | None = None

    @property
    def quantized(self):
        return self.k_bits < 32 or self.v_bits < 32

    def capacity(self, T=SEQ_LEN):
        """Tokens held in the cache when generating T tokens (constant once the window is full)."""
        return T if self.window is None else min(T, self.sinks + self.window)

    def lut_kv_bits(self):
        """Attention row of the Step 0 latency LUT (kv32 / kv8 / kv4)."""
        return 32 if not self.quantized else (4 if max(self.k_bits, self.v_bits) <= 4 else 8)


# ---------------------------------------------------------------- 3a. quantization ablation (full 256 context)
OUT_FRAC = 1 / 16                 # 8 / 12 / 16 INT8 key channels per layer for 1M / 3M / 8M
QUANT_SCHEMES = [
    KV("fp32"),
    KV("k8t_v8", k_bits=8, v_bits=8, k_mode="token"),
    KV("k8c_v8", k_bits=8, v_bits=8),
    KV("k4t_v4", k_bits=4, v_bits=4, k_mode="token"),            # naive INT4 (what Step 2's kv4 assumed)
    KV("k4c_v4", k_bits=4, v_bits=4),
    KV("k4c_o32_v4", k_bits=4, v_bits=4, k_out_frac=1 / 32),
    KV("k4c_o16_v4", k_bits=4, v_bits=4, k_out_frac=1 / 16),
    KV("k4c_o8_v4", k_bits=4, v_bits=4, k_out_frac=1 / 8),
    KV("k4c_o16_v8", k_bits=4, v_bits=8, k_out_frac=1 / 16),
    KV("k4c_o16_v4_s4", k_bits=4, v_bits=4, k_out_frac=1 / 16, sinks=4),   # + FP16 sinks, still full cache
]

# ---------------------------------------------------------------- 3b. sinks + sliding window (cache = sinks + window)
CAPACITIES = (32, 64, 128)
SINK_COUNTS = (0, 1, 4)
WINDOW_BASES = [KV("fp32"), KV("k4c_o16_v4", k_bits=4, v_bits=4, k_out_frac=OUT_FRAC)]


def window_schemes():
    out = []
    for base in WINDOW_BASES:
        for cap in CAPACITIES:
            for s in SINK_COUNTS:
                out.append(KV(f"{base.name}_s{s}w{cap - s}", base.k_bits, base.v_bits, base.k_mode,
                              base.k_out_frac, s, cap - s))
    return out


# ---------------------------------------------------------------- 3c. long generation (beyond the trained context)
LONG_LEN = 2048                   # 8x the trained context
LONG_STREAMS = 32                 # streams of the TinyStories validation token stream, after the Step 1 windows
LONG_BATCH = 2
LONG_BUCKET = 256
LONG_SCHEMES = [
    KV("dense_fp32"),                                                         # full cache, grows with the text
    KV("window_fp32_s0w64", window=64),                                       # sliding window, no sinks
    KV("stream_fp32_s4w60", sinks=4, window=60),
    KV("stream_k4c_o16_v4_s4w60", k_bits=4, v_bits=4, k_out_frac=OUT_FRAC, sinks=4, window=60),
    KV("stream_k4c_o16_v4_s4w124", k_bits=4, v_bits=4, k_out_frac=OUT_FRAC, sinks=4, window=124),
    KV("stream_k4c_o16_v4_s4w252", k_bits=4, v_bits=4, k_out_frac=OUT_FRAC, sinks=4, window=252),
]

# ---------------------------------------------------------------- 3d. memory model -> Step 2 RAM constraint
# Per layer with h heads kept (n = h * head_dim channels), cache capacity c = sinks + window, q = c - sinks:
#   K: q * (n_out * 8 + (n - n_out) * k_bits) / 8  +  sinks * n * 2 (FP16)  +  n * 4 (static scales) + n / 8 (outlier mask)
#   V: q * n * v_bits / 8  +  q * h * 4 (per-token, per-head scales)  +  sinks * n * 2 (FP16)
# Nominal formula of the method:  KV bytes = 2 * L * h_kv * d_h * ctx * b / 8
SCALE_BYTES = 4
SINK_BYTES = 2

# Device scenarios re-solved with Step 2's ILP + refinement, now with the KV term from this step and the KV
# cache simulated inside every PPL evaluation (so the refinement sees the KV error too).
STEP2_DEVICES = ["esp32s3"]
STEP2_KV_SCHEMES = [
    KV("n3_k4v4_s4w60", k_bits=4, v_bits=4, k_out_frac=OUT_FRAC, sinks=4, window=60),
    KV("n3_k4v8_s4w60", k_bits=4, v_bits=8, k_out_frac=OUT_FRAC, sinks=4, window=60),
    KV("n3_k4v4_s4w124", k_bits=4, v_bits=4, k_out_frac=OUT_FRAC, sinks=4, window=124),
    KV("n3_k4v8_s4w124", k_bits=4, v_bits=8, k_out_frac=OUT_FRAC, sinks=4, window=124),
    KV("n3_k4v4_s4w252", k_bits=4, v_bits=4, k_out_frac=OUT_FRAC, sinks=4, window=252),
]
# The Step 2 scenarios assumed these caches; their allocations are re-measured with the cache simulated.
STEP2_ASSUMED = {"kv8": KV("k8t_v8", k_bits=8, v_bits=8, k_mode="token"),
                 "kv4": KV("k4t_v4", k_bits=4, v_bits=4, k_mode="token")}

# ---------------------------------------------------------------- calibration of the static key scales
CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5)   # per-channel MSE search
CALIB_SKIP = 4                    # positions < 4 are sinks (FP16) and left out of the key statistics
PPL_BATCH = 64

# ---------------------------------------------------------------- reference decoder (NumPy, real packed cache)
REF_LEN = 640                     # tokens decoded one at a time to check the TF simulation
REF_SCHEME = KV("ref_k4c_o16_v4_s4w60", k_bits=4, v_bits=4, k_out_frac=OUT_FRAC, sinks=4, window=60)
GEN_TOKENS = 1024                 # sampled with the streaming cache, constant RAM
GEN_TEMPERATURE = 0.8
