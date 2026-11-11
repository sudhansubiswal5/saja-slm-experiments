"""Step 0.1 - pre-train the TinyStories-1M/3M/8M base models in TensorFlow and export to llama2.c.

For each model:
  * pre-train on the train.bin token stream (random SEQ_LEN windows), AdamW, warmup + cosine,
    mixed precision + XLA on one GPU (on Kaggle T4 x2 the notebook runs one process per GPU)
  * resumable: Keras BackupAndRestore every STEPS_PER_EPOCH steps (re-run the same command)
  * held-out loss / perplexity on val.bin before and after training
  * export <name>.bin (llama2.c v0) and check it: reload the file and compare the NumPy port of
    run.c with the TensorFlow logits on a validation story
  * greedy sample story for a quick look

    python step0_train.py --models tinystories-1m tinystories-3m tinystories-8m
    python step0_train.py --models tinystories-1m --steps 200          # smoke test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

import step0_config as C  # noqa: E402
from llama2c_format import Llama2cTokenizer, read_model_bin, reference_forward, write_model_bin  # noqa: E402
from llama_tf import LlamaTF, count_params  # noqa: E402


class WarmupCosine(keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, peak, warmup, total, min_frac):
        self.peak, self.warmup, self.total, self.min_frac = peak, warmup, total, min_frac

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warm = self.peak * (step + 1.0) / self.warmup
        prog = tf.clip_by_value((step - self.warmup) / max(1, self.total - self.warmup), 0.0, 1.0)
        cos = self.peak * (self.min_frac + (1 - self.min_frac) * 0.5 * (1 + tf.cos(math.pi * prog)))
        return tf.where(step < self.warmup, warm, cos)

    def get_config(self):
        return dict(peak=self.peak, warmup=self.warmup, total=self.total, min_frac=self.min_frac)


def train_dataset(tokens: np.ndarray, batch: int, seed: int) -> tf.data.Dataset:
    n, T = tokens.size, C.SEQ_LEN

    def gen():
        rng = np.random.default_rng(seed)
        offs = np.arange(T + 1)
        while True:
            idx = rng.integers(0, n - T - 1, size=batch)
            yield tokens[idx[:, None] + offs].astype(np.int32)

    ds = tf.data.Dataset.from_generator(gen, output_signature=tf.TensorSpec((batch, T + 1), tf.int32))
    return ds.map(lambda b: (b[:, :-1], b[:, 1:]), num_parallel_calls=tf.data.AUTOTUNE).prefetch(8)


def eval_windows(tokens: np.ndarray, batch: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed, non-overlapping validation windows (same for every model and every evaluation)."""
    T = C.SEQ_LEN
    n_win = min(C.EVAL_BATCHES * batch, (tokens.size - 1) // T)
    idx = np.arange(n_win) * T
    w = tokens[idx[:, None] + np.arange(T + 1)].astype(np.int32)
    return w[:, :-1], w[:, 1:]


def heldout_loss(model, xv, yv, batch) -> float:
    total, count = 0.0, 0
    for i in range(0, len(xv), batch):
        logits = model(xv[i:i + batch], training=False)
        loss = keras.losses.sparse_categorical_crossentropy(yv[i:i + batch], logits, from_logits=True)
        total += float(tf.reduce_sum(loss))
        count += int(np.prod(loss.shape))
    return total / count


def greedy_sample(model, tok: Llama2cTokenizer, prompt: str, n_new: int = 150) -> str:
    ids = tok.encode(prompt, bos=True)
    for _ in range(n_new):
        if len(ids) >= C.SEQ_LEN:
            break
        nxt = int(tf.argmax(model(np.array([ids], np.int32))[0, -1]))
        if nxt == 1:  # next story starts
            break
        ids.append(nxt)
    return tok.decode(ids)


def train_one(name: str, train_tok: np.ndarray, val_tok: np.ndarray, tok: Llama2cTokenizer,
              strategy, steps_override: int | None, use_mixed: bool, force: bool = False) -> dict:
    cfg, hp = C.MODELS[name], dict(C.TRAIN[name])
    if steps_override:
        hp["steps"] = steps_override
    steps = hp["steps"]
    batch = hp["batch"] - hp["batch"] % strategy.num_replicas_in_sync
    out_dir = C.MODEL_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").exists() and not force:
        print(f"=== {name}: already trained, skipping (use --force to retrain)")
        return json.loads((out_dir / "summary.json").read_text())
    print(f"\n=== {name}: {count_params(cfg):,} params, {steps:,} steps x {batch} x {C.SEQ_LEN} tokens")

    with strategy.scope():
        model = LlamaTF(cfg).build_now()
        opt = keras.optimizers.AdamW(
            learning_rate=WarmupCosine(hp["lr"], min(C.WARMUP_STEPS, steps // 10 or 1), steps, C.MIN_LR_FRACTION),
            weight_decay=C.WEIGHT_DECAY, beta_1=C.BETAS[0], beta_2=C.BETAS[1], clipnorm=C.GRAD_CLIP)
        opt.exclude_from_weight_decay(var_names=["norm"])  # norms: no decay (embeddings + matrices: decay)
        if use_mixed:
            opt = keras.optimizers.LossScaleOptimizer(opt)
        model.compile(optimizer=opt,
                      loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                      jit_compile=use_mixed)  # XLA on GPU only

    xv, yv = eval_windows(val_tok, batch)
    loss_before = heldout_loss(model, xv, yv, batch)
    print(f"held-out loss before training: {loss_before:.4f} (ppl {math.exp(loss_before):.2f})")

    spe = min(C.STEPS_PER_EPOCH, steps)
    epochs = math.ceil(steps / spe)
    log_csv = out_dir / "train_log.csv"
    t0 = time.time()
    hist = model.fit(
        train_dataset(train_tok, batch, C.SEED), steps_per_epoch=spe, epochs=epochs,
        validation_data=tf.data.Dataset.from_tensor_slices((xv, yv)).batch(batch),
        callbacks=[keras.callbacks.BackupAndRestore(str(out_dir / "backup")),
                   keras.callbacks.CSVLogger(str(log_csv), append=True)],
        verbose=2,
    )
    train_s = time.time() - t0

    loss_after = heldout_loss(model, xv, yv, batch)
    print(f"held-out loss after training:  {loss_after:.4f} (ppl {math.exp(loss_after):.2f})")
    model.save_weights(str(out_dir / f"{name}.weights.h5"))

    # ---- llama2.c export + verification against the run.c port
    weights = model.to_numpy()
    bin_path = C.MODEL_DIR / f"{name}.bin"
    size = write_model_bin(bin_path, cfg, weights)
    cfg2, w2 = read_model_bin(bin_path, name)
    # float32 copy of the model loaded from the .bin, so the check is not blurred by float16
    policy = keras.mixed_precision.global_policy()
    keras.mixed_precision.set_global_policy("float32")
    model32 = LlamaTF(cfg2).from_numpy(w2)
    keras.mixed_precision.set_global_policy(policy)
    probe = [int(t) for t in val_tok[:64]]
    ref = reference_forward(cfg2, w2, probe)
    tfl = model32(np.array([probe], np.int32))[0].numpy()
    max_diff = float(np.abs(ref - tfl).max())
    same_argmax = float((ref.argmax(-1) == tfl.argmax(-1)).mean())
    print(f"llama2.c export {bin_path.name}: {size / 1e6:.2f} MB, |run.c - TF| max {max_diff:.2e}, "
          f"argmax agreement {same_argmax:.3f}")

    result = {
        "model": name, "config": cfg.to_dict(), "train": {**hp, "batch": batch, "seq_len": C.SEQ_LEN,
        "tokens_seen": steps * batch * C.SEQ_LEN, "replicas": strategy.num_replicas_in_sync,
        "mixed_precision": use_mixed, "seconds": round(train_s, 1),
        "tokens_per_s": round(steps * batch * C.SEQ_LEN / max(train_s, 1e-9))},
        "heldout_loss_before": round(loss_before, 4), "heldout_ppl_before": round(math.exp(loss_before), 3),
        "heldout_loss_after": round(loss_after, 4), "heldout_ppl_after": round(math.exp(loss_after), 3),
        "final_train_loss": round(float(hist.history["loss"][-1]), 4) if hist.history.get("loss") else None,
        "llama2c_bin": bin_path.name, "llama2c_bin_bytes": size,
        "export_check": {"max_abs_logit_diff": max_diff, "argmax_agreement": same_argmax,
                         "passed": bool(max_diff < 1e-3 and same_argmax >= 0.98)},
        "sample": greedy_sample(model32, tok, "Once upon a time"),
    }
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    print("sample:", result["sample"][:300])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(C.MODELS))
    ap.add_argument("--steps", type=int, default=None, help="override the step count (smoke tests)")
    ap.add_argument("--force", action="store_true", help="retrain models that already have a summary")
    args = ap.parse_args()
    C.ensure_dirs()
    keras.utils.set_random_seed(C.SEED)

    gpus = tf.config.list_physical_devices("GPU")
    use_mixed = bool(gpus)
    if use_mixed:
        keras.mixed_precision.set_global_policy("mixed_float16")
    # single device: Keras' LossScaleOptimizer cannot run under MirroredStrategy (merge_call error)
    strategy = tf.distribute.OneDeviceStrategy("/gpu:0" if gpus else "/cpu:0")
    print(f"TF {tf.__version__}, Keras {keras.__version__}, GPUs: {[g.name for g in gpus]}")

    train_tok = np.fromfile(C.DATA_DIR / "train.bin", dtype=np.uint16)
    val_tok = np.fromfile(C.DATA_DIR / "val.bin", dtype=np.uint16)
    tok = Llama2cTokenizer(C.DATA_DIR / "tokenizer.bin", C.VOCAB_SIZE)

    for m in args.models:
        train_one(m, train_tok, val_tok, tok, strategy, args.steps, use_mixed, args.force)
    print(f"\nwrote {collect_summaries()}")


def collect_summaries():
    """Merge models/<name>/summary.json into reports/pretraining_summary.json (safe to re-run)."""
    out = {}
    for name in C.MODELS:
        p = C.MODEL_DIR / name / "summary.json"
        if p.exists():
            out[name] = json.loads(p.read_text())
    path = C.REPORT_DIR / "pretraining_summary.json"
    path.write_text(json.dumps(out, indent=2))
    return path


if __name__ == "__main__":
    main()
