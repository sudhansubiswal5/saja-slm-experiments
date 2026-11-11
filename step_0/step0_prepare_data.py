"""Step 0.1 + 0.2 - TinyStories data, tokenizer and calibration set.

  1. Load TinyStories (roneneldan/TinyStories, train + validation).
  2. Hold out N_CALIB random train stories as the calibration set (never trained on).
  3. Train a 2,048-token SentencePiece BPE tokenizer (llama2.c settings) and export tokenizer.bin.
  4. Tokenize train / validation into uint16 streams, every story prefixed with BOS (id 1).
  5. Check that the run.c tokenizer port reproduces SentencePiece on validation stories.

Outputs (in DATA_DIR): tok2048.model, tokenizer.bin, train.bin, val.bin,
calibration.npz, calibration_stories.jsonl, data_summary.json

    python step0_prepare_data.py                 # full data (Kaggle)
    python step0_prepare_data.py --max-train 20000 --max-val 2000   # quick run
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import step0_config as C
from llama2c_format import Llama2cTokenizer, write_tokenizer_bin


def load_tinystories(max_train: int | None, max_val: int | None, local_dir: str | None):
    if local_dir:  # plain-text mirror: one story per block, stories separated by <|endoftext|>
        def read(name, limit):
            with open(os.path.join(local_dir, name), encoding="utf-8") as f:
                stories = [s.strip() for s in f.read().split("<|endoftext|>")]
            stories = [s for s in stories if s]
            return stories[:limit] if limit else stories
        return read("TinyStories-train.txt", max_train), read("TinyStories-valid.txt", max_val)

    from datasets import load_dataset

    ds = load_dataset("roneneldan/TinyStories")
    tr, va = ds["train"], ds["validation"]
    if max_train:
        tr = tr.select(range(min(max_train, len(tr))))
    if max_val:
        va = va.select(range(min(max_val, len(va))))
    clean = lambda col: [s.strip() for s in col if s and s.strip()]  # noqa: E731
    return clean(tr["text"]), clean(va["text"])


def train_tokenizer(stories: list[str], prefix: str):
    import sentencepiece as spm

    txt = prefix + "_train.txt"
    with open(txt, "w", encoding="utf-8") as f:
        for s in stories:
            f.write(s.replace("\n", " ") + "\n")  # one story per line for the trainer
    spm.SentencePieceTrainer.train(
        input=txt, model_prefix=prefix, model_type="bpe", vocab_size=C.VOCAB_SIZE,
        self_test_sample_size=0, input_format="text", character_coverage=1.0,
        num_threads=os.cpu_count(), split_digits=True, allow_whitespace_only_pieces=True,
        byte_fallback=True, unk_surface=r" \342\201\207 ", normalization_rule_name="identity",
        remove_extra_whitespaces=False,  # keeps SentencePiece identical to the run.c encoder
        max_sentence_length=16384, minloglevel=2,
    )
    os.remove(txt)
    return spm.SentencePieceProcessor(model_file=prefix + ".model")


def tokenize_stream(sp, stories: list[str]) -> np.ndarray:
    ids = sp.encode(stories, out_type=int, num_threads=os.cpu_count())
    lens = np.fromiter((len(x) + 1 for x in ids), dtype=np.int64, count=len(ids))
    out = np.empty(int(lens.sum()), dtype=np.uint16)
    pos = 0
    for x in ids:
        out[pos] = 1  # BOS
        out[pos + 1:pos + 1 + len(x)] = x
        pos += len(x) + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-val", type=int, default=None)
    ap.add_argument("--local-dir", default=None, help="folder with TinyStories-train.txt / -valid.txt")
    args = ap.parse_args()
    C.ensure_dirs()
    t0 = time.time()

    train, val = load_tinystories(args.max_train, args.max_val, args.local_dir)
    print(f"loaded {len(train):,} train / {len(val):,} validation stories ({time.time() - t0:.0f}s)")

    rng = np.random.default_rng(C.SEED)
    perm = rng.permutation(len(train))
    calib_idx = np.sort(perm[:C.N_CALIB])
    calib = [train[i] for i in calib_idx]
    keep = np.ones(len(train), bool)
    keep[calib_idx] = False
    train = [s for s, k in zip(train, keep) if k]
    tok_src = [train[i] for i in rng.permutation(len(train))[:C.TOKENIZER_TRAIN_STORIES]]

    t1 = time.time()
    prefix = str(C.DATA_DIR / f"tok{C.VOCAB_SIZE}")
    sp = train_tokenizer(tok_src, prefix)
    tok_bin = C.DATA_DIR / "tokenizer.bin"
    write_tokenizer_bin(tok_bin, prefix + ".model")
    print(f"tokenizer trained on {len(tok_src):,} stories ({time.time() - t1:.0f}s)")

    t2 = time.time()
    train_ids, val_ids = tokenize_stream(sp, train), tokenize_stream(sp, val)
    train_ids.tofile(C.DATA_DIR / "train.bin")
    val_ids.tofile(C.DATA_DIR / "val.bin")
    print(f"tokens: train {train_ids.size:,}  val {val_ids.size:,} ({time.time() - t2:.0f}s)")

    # calibration set: BOS + story, truncated / zero-padded to SEQ_LEN
    cal_tok = np.zeros((len(calib), C.SEQ_LEN), np.int32)
    cal_len = np.zeros(len(calib), np.int32)
    for i, ids in enumerate(sp.encode(calib, out_type=int)):
        ids = ([1] + ids)[:C.SEQ_LEN]
        cal_tok[i, :len(ids)] = ids
        cal_len[i] = len(ids)
    np.savez(C.DATA_DIR / "calibration.npz", tokens=cal_tok, lengths=cal_len,
             train_index=calib_idx.astype(np.int64))
    with open(C.DATA_DIR / "calibration_stories.jsonl", "w", encoding="utf-8") as f:
        for i, s in zip(calib_idx, calib):
            f.write(json.dumps({"train_index": int(i), "text": s}) + "\n")

    # the run.c tokenizer port must agree with SentencePiece, otherwise llama2.c sees other ids
    port = Llama2cTokenizer(tok_bin, C.VOCAB_SIZE)
    n_chk = min(200, len(val))
    agree = sum(port.encode(s, bos=False) == sp.encode(s) for s in val[:n_chk])
    roundtrip = sum(port.decode([1] + sp.encode(s)) == s for s in val[:n_chk])

    summary = {
        "dataset": "roneneldan/TinyStories" if not args.local_dir else args.local_dir,
        "train_stories": len(train), "val_stories": len(val), "calibration_stories": len(calib),
        "train_tokens": int(train_ids.size), "val_tokens": int(val_ids.size),
        "avg_tokens_per_story": round(train_ids.size / max(1, len(train)), 1),
        "vocab_size": C.VOCAB_SIZE, "tokenizer_train_stories": len(tok_src),
        "calibration_tokens_mean": float(cal_len.mean()),
        "calibration_truncated": int((cal_len == C.SEQ_LEN).sum()),
        "runc_tokenizer_agreement": f"{agree}/{n_chk}",
        "runc_decode_roundtrip": f"{roundtrip}/{n_chk}",
        "seed": C.SEED, "seconds": round(time.time() - t0, 1),
    }
    (C.DATA_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
