"""Step 5 TinyML baseline on the Pi: LiteRT (TensorFlow Lite runtime, XNNPACK delegate) latency + PPL.

    ~/saja/litert-venv/bin/python step5_litert.py bench <model.tflite> [--tokens 256 --reps 5 --threads 1]
    ~/saja/litert-venv/bin/python step5_litert.py ppl   <model.tflite> --windows 32

Same host loop as step5_tflite.TFLiteDecoder (KV cache kept by the host, k_new / v_new written at row t, INT8
requantization for the full-integer model), but without TensorFlow. `invoke_ms` is the interpreter's own time;
`step_ms` adds the Python-side copies of the KV-cache tensors in and out (an in-process C++ app would avoid most).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

DATA = Path.home() / "saja" / "data"


class Dec:
    def __init__(self, path, threads):
        self.it = Interpreter(model_path=str(path), num_threads=threads)
        self.it.allocate_tensors()
        r = self.it.get_signature_runner()
        self.ind, self.outd = r.get_input_details(), r.get_output_details()
        sh = self.ind["k_cache"]["shape"]
        self.L, self.CAP, self.D = int(sh[0]), int(sh[1]), int(sh[2])
        self.V = int(self.outd["logits"]["shape"][-1])
        self.kq = self.ind["k_cache"]["dtype"] == np.int8
        self.invoke_ns = 0.0
        self.reset()

    def reset(self):
        dt = np.int8 if self.kq else np.float32
        zk = self.ind["k_cache"]["quantization"][1] if self.kq else 0
        zv = self.ind["v_cache"]["quantization"][1] if self.kq else 0
        self.kc = np.full((self.L, self.CAP, self.D), zk, dt)
        self.vc = np.full((self.L, self.CAP, self.D), zv, dt)

    @staticmethod
    def deq(d, a):
        s, z = d["quantization"]
        return (a.astype(np.float32) - z) * s if d["dtype"] == np.int8 else a

    def requant(self, a, dout, din):
        if not self.kq:
            return a
        s, z = din["quantization"]
        return np.clip(np.round(self.deq(dout, a) / s) + z, -128, 127).astype(np.int8)

    def step(self, tok, t):
        it, i = self.it, self.ind
        it.set_tensor(i["token"]["index"], np.array([tok], np.int32))
        it.set_tensor(i["pos"]["index"], np.array([t], np.int32))
        it.set_tensor(i["k_cache"]["index"], self.kc)
        it.set_tensor(i["v_cache"]["index"], self.vc)
        a = time.perf_counter_ns()
        it.invoke()
        self.invoke_ns += time.perf_counter_ns() - a
        o = self.outd
        self.kc[:, t] = self.requant(it.get_tensor(o["k_new"]["index"]), o["k_new"], i["k_cache"])[:, 0]
        self.vc[:, t] = self.requant(it.get_tensor(o["v_new"]["index"]), o["v_new"], i["v_cache"])[:, 0]
        return self.deq(o["logits"], it.get_tensor(o["logits"]["index"]))[0]


def bench(path, tokens, reps, threads):
    os.sched_setaffinity(0, {3} if threads == 1 else set(range(os.cpu_count())))
    d = Dec(path, threads)
    t0 = time.time()
    while time.time() - t0 < 0.5:                       # warm-up / clock ramp
        d.reset()
        for t in range(16):
            d.step(1, t)
    steps, invokes = [], []
    for _ in range(reps):
        d.reset()
        d.invoke_ns = 0.0
        tok, a = 1, time.perf_counter_ns()
        for t in range(tokens):
            tok = int(np.argmax(d.step(tok, t)))
        steps.append((time.perf_counter_ns() - a) / tokens / 1e6)
        invokes.append(d.invoke_ns / tokens / 1e6)
    return dict(runtime="litert", model=Path(path).name, threads=threads, tokens=tokens, reps=reps,
                step_ms=float(np.median(steps)), invoke_ms=float(np.median(invokes)),
                model_bytes=Path(path).stat().st_size, peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cache_dtype="int8" if d.kq else "float32", L=d.L, cap=d.CAP, dim=d.D)


def ppl(path, windows):
    d = Dec(path, 1)
    X = np.fromfile(DATA / "eval_x.i32", np.int32).reshape(-1, 256)[:windows]
    Y = np.fromfile(DATA / "eval_y.i32", np.int32).reshape(-1, 256)[:windows]
    s, n, a = 0.0, 0, time.time()
    for x, y in zip(X, Y):
        d.reset()
        for t in range(len(x)):
            lg = d.step(int(x[t]), t).astype(np.float64)
            m = lg.max()
            s += m + math.log(np.exp(lg - m).sum()) - lg[int(y[t])]
            n += 1
    return dict(runtime="litert", model=Path(path).name, windows=windows, tokens=n, ppl=math.exp(s / n), seconds=time.time() - a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bench", "ppl"])
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--windows", type=int, default=32)
    a = ap.parse_args()
    r = bench(a.model, a.tokens, a.reps, a.threads) if a.mode == "bench" else ppl(a.model, a.windows)
    print(json.dumps(r))
