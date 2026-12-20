# Step 5 (v3) log

## 2026-12-16

- Scope: the user's Step 5 text. Only R7 can be run (no USB meter for M5, no ESP32 board for R4). Plan and pass rules written before the run code.
- Recorded check: the numbers in the text are reproduced (`results/recorded/recorded_check.json`).
- Uniform files: 9/9 exported on the PC; K1 passed.
- 11:06: Pi reachable at rpi.local (<pi-address>), strict host-key check passed, 36 C, throttle 0x0. The user approved copying, building and running.
- New folder on the Pi: `~/saja/step5_v3`. Nothing outside it is written. `saja2` is the November binary (md5 f85690d0ebe27f73abf754573c26e277).
- llama.cpp commit `3f4c934b9534bc311f8cc3ed8259e6c58455ac91`, GCC 14.2, Release, `-mcpu=cortex-a72+crc` (GGML_NATIVE), no dotprod.
  This commit has repacked NEON kernels for CPUs without dotprod (Q8_0 and Q4_0, 4x8), so it is a current baseline, not a scalar fallback.
- One change to its converter: `output.weight` is not stored, because the classifier is tied. The stock converter writes a second copy of the
  embedding, which would make the llama.cpp files larger than necessary. Saved as `llamacpp_tied.patch`. Kernels are unchanged.
- The KV cache is set to FP32 (llama.cpp's default is FP16), as the plan says.

### R7 run on the Pi (2026-12-16)
- 11:27-11:34: 39 speed runs. 11:34-15:24: 39 PPL runs, 3 at a time, with the heat guard (pause at 80 C, continue at 70 C). `R7_DONE`.
- Copied to `results/pi/`; every file has the same md5 as on the Pi. `step5_r7_report.py` -> `results/r7/`. Audit: 194 checks, 0 problems.
- Verdicts are in the plan: R7a corrected (the F15 file is larger than uniform INT3), R7b and R7c supported, R7d descriptive (Q4_0 has lower PPL than our INT4).
- Not done: llama.cpp with its default FP16 KV cache (an extra control, not in the plan). No docx or paper text was changed.
