# Step 5 — Edge-aware deployment (N4): work log

Running log of everything done for Step 5, newest entries at the bottom. Times are local (IST), date 2026-11-11.
Results go to `step_5/results/`; this file records *what was done and why*, including dead ends.

## Step 5 definition (from the user)

15. SIMD-friendly shapes: dimensions kept at multiples of 4, 8 or 16; depth pruning preferred over width pruning.
16. Kernels: ARM NEON on the Pi and ESP-NN on the ESP32, plus custom INT4/INT3 unpack kernels.
17. Static memory planning: a single tensor arena with in-place operations.
18. KV cache: a fixed-size ring buffer holding sinks plus the window.

| Device | CPU | Clock | Memory | Storage | Kernels | Cycle counter |
|---|---|---|---|---|---|---|
| Raspberry Pi 3 B+ (2018) | 4× Cortex-A53 | 1.4 GHz | 1 GB LPDDR2 | microSD | ARM NEON | PMU |
| ESP32-S3 | Xtensa LX7 | 240 MHz | 512 KB SRAM | External flash | ESP-NN | CCOUNT |

## Decisions taken with the user

| # | Question | Decision |
|---|---|---|
| D1 | Theoretical (LUT) latency or real hardware? | User: *"i have pi use that why only theoretical value"* → **measure on the user's Pi**. |
| D2 | The board turned out to be a **Raspberry Pi 4 Model B**, not a 3 B+ | User chose **"Measure as Pi 4"**: real numbers are labelled Pi 4 (Cortex-A72); Pi 3 B+ latency stays the Step 0 LUT estimate. A72 ≠ A53, so capping the clock would not emulate a Pi 3. |
| D3 | "use tiny ml" — what does it mean for the runtime? | User chose **"Both, compared"**: (a) custom TinyML-style C runtime (single static arena, no malloc at run time, NEON + custom INT4/INT3 kernels, sink+window KV ring) that runs the Step 4 `.saja` files exactly, and (b) a TFLite / TFLite Micro INT8 baseline, compared on latency, memory and PPL. |
| D4 | ESP32-S3 | Not available yet (question not answered). ESP32 numbers are limited to what can be computed exactly (arena / KV bytes vs the 320 KB budget); no CCOUNT / ESP-NN measurements are claimed. |

## Log

### 1. Reading Steps 0–4 (inputs to Step 5)
- Read `step_4/results/STEP4_REPORT.md`, `step_4/step4_config.py`, `step_4/step4_assemble.py` (`.saja` writer/reader, `CompactDecoder`), `step_3/step3_kv.py` (`RefDecoder` pack/unpack, RoPE, RMSNorm, KV byte formula), `step_0/llama_config.py`, `step_0/step0_config.py`, `step_0/lut_bench.c`, `step_0/device_budgets.json`.
- Key facts used by the runtime:
  - Models: 1M (dim 128, 4 layers, 4 heads, hidden 352), 3M (192, 6, 6, 512), 8M (256, 9, 8, 704); head_dim 32; vocab 2048; trained context 256.
  - `.saja` = `SAJA` + u32 version + u32 header length + JSON header + blobs. Quantized tensors: little-endian bitstream of unsigned codes `q + (2^(b-1) - 1)`, then FP32 group scales `[rows][K/32]`.
  - Decoder semantics (must be reproduced): keys cached **before** RoPE and rotated with their cache position on read; FP16 sinks; INT4 key nibbles (`q + 8`, low nibble first) + INT8 outlier channels (mask = `np.packbits`, big-endian bit order) with static per-channel scales; values INT4/INT8 with per-(token, head) scales; positions re-indexed StreamingLLM-style once the window is full; query position `min(t, sinks + window - 1)`.
  - KV schemes: 1M `n3_k4v4_s4w252`, 3M `n3_k4v8_s4w124`, 8M `n3_k4v8_s4w60` (4 sinks, 1/16 of key channels in INT8); Pi config `k8c_v8` full cache (no sinks / window).
  - Step 4 decoder check used the first 513 tokens of the val stream after the Step 1 windows (`val.bin` offset `eval_windows x.size + 1`); e.g. 1M esp32s3 `ppl_decoder` = 9.0868.
- Checked that `step4_assemble.py`, `step3_kv.py`, `step2_allocate.py` import only NumPy at module level (TensorFlow only inside functions) → the real Step 4 `CompactDecoder` can run on the Pi as the reference.

### 2. Finding and connecting to the Pi
- `~/.ssh/id_ed25519_rpi` (comment `llm-eval-laptop-to-rpi`) and a `known_hosts` entry for `rpi.local` already existed on the PC.
- PC was on wired Ethernet `10.10.39.214/24` with Wi-Fi disconnected; `rpi.local` did not resolve; no Raspberry Pi MAC on that subnet (ARP sweep + port-22 check of the 20 live hosts).
- User: the Pi joins **NITD** Wi-Fi → connected the PC's Wi-Fi to the saved `NITD` profile (`netsh wlan connect name="NITD"`), got `10.10.60.167/22`. `rpi.local` → **10.10.60.132** (MAC `DC-A6-32-…`), host key matched the saved one. A second, unrelated Pi (10.10.60.123) was seen and left alone.
- Key login as `pi`, `sudha`, `sudhansu`, `rpi` was refused.
- User connected the Pi's SSD to the PC; Windows saw `D:` (`bootfs`, CONSISTENT SSD S6 128GB) after a replug. Read (no changes) `cmdline.txt`, `user-data`, `network-config`, `meta-data`, `issue.txt` with secrets masked:
  - username **`sudhansu_biswal`**, hostname `rpi`, SSH enabled with password auth, no SSH key installed, Raspberry Pi OS 2026-10-06 (cloud-init via Raspberry Pi Imager), Wi-Fi at install = a phone hotspot.
  - ⚠ The masking missed a one-time Raspberry Pi Connect token (`rpuak_…`) in `user-data`, so it appeared in the session log; the user was told to re-pair Raspberry Pi Connect if they use it.
  - Did **not** edit the SSD (re-running cloud-init can regenerate host keys); asked the user to install the key with `ssh-copy-id` instead.
- Saved the username/host in `rpi_access.md` (project root) and in Claude's memory.
- After the user installed the key: login OK (`ssh -o HostKeyAlias=rpi.local sudhansu_biswal@10.10.60.132` when mDNS is flaky).

### 3. The board
`Raspberry Pi 4 Model B Rev 1.4` · 4× Cortex-A72 @ 1.8 GHz · 2 GB (1843 MB usable) · NEON (`asimd`, no `asimddp` → no SDOT) · kernel 6.18.60 aarch64 · gcc 14.2.0 · Python 3.13.5 + NumPy 2.2.4 (no sentencepiece) · OS on 128 GB USB SSD (100 GB free) · `throttled=0x0`, 44.8 °C · governor `ondemand` (idle 600 MHz) · no passwordless sudo · `perf_event_paranoid = 2` and the `armv8_cortex_a72` PMU is exposed → user-space PMU counting (cycles, instructions) via `perf_event_open` works without sudo.

### 4. Reference data
- Downloaded Step 0's `val.bin` (10.4 MB) from the Kaggle output of `sudhansubiswal5/step-0` (`kaggle kernels output --file-pattern "val\.bin$"`) into the scratchpad; it provides the exact 513-token stream Step 4's decoder check used.

### 5. Thermal monitor GUI (user request)
- Wrote `step_5/tools/pi_monitor.py` (standard library only): serves a live page with SoC temperature, per-core clock, per-core CPU load and decoded `vcgencmd get_throttled` flags, and appends every 1 s sample to `~/saja/results/thermal_log.csv` (evidence that benchmarks were not throttled).
- Started on the Pi detached (`setsid nohup`); open **http://10.10.60.132:8765**. First reading: 46.7 °C, no throttling, cores at 600 MHz idle (→ benchmarks need a warm-up so `ondemand` ramps to 1.8 GHz).
- Dead end worth remembering: `pkill -f pi_monitor.py` inside an `ssh '…'` command kills the SSH shell itself (its command line contains the pattern); use `pkill -f "^python3 tools/pi_monitor"`.

### 6. Custom runtime — kernels (written, not yet built)
- `step_5/runtime/kernels.h` — ops table (`Ops`) so matvec, attention dot/axpy, RoPE, RMSNorm, SwiGLU, add and softmax all switch between scalar and NEON together; documents the custom weight layouts:
  - INT8: int8 per byte.
  - INT4: per 32-group, byte i = value i (low signed nibble) | value i+16 (high) → NEON unpack is `shl+sshr` / `sshr`, no zip.
  - INT3: per 32-group 12 bytes = 2-bit plane (8 B) + 1-bit plane (4 B) laid out so NEON unpacks with two broadcasts and per-lane variable shifts (no table lookups).
- `step_5/runtime/kernels_scalar.c` — scalar baseline (to be compiled with `-fno-tree-vectorize`).
- `step_5/runtime/kernels_neon.c` — NEON: 4-row blocking, in-register INT4/INT3 unpack, two activation modes: `ACT_F32` (W-only quantization = Step 2–4 arithmetic, must reproduce Step 4 PPL) and `ACT_A8` (int8 activations per 32-group, `vmull_s8`/`vmlal_high_s8` + `vpadalq_s16`, since the A72 has no SDOT).

### 7. Runtime core, exporter and driver (written)
- `step_5/step5_export.py` — `.saja` → `.sajb`: decodes the Step 4 bitstream codes, repacks INT8/INT4/INT3 into the kernel layouts (self-check: random groups decoded with the scalar formula must equal the original codes), writes key INT4/INT8 channel index lists, RoPE tables (`llama_config.rope_tables`, cap = sinks + window), and the **arena plan**: persistent region (x + every layer's KV ring) + transient activations placed by a greedy first-fit planner over op lifetimes (the TFLite-Micro greedy-planner idea). Options `--remove-heads` / `--drop-layers` build structural variants without re-quantization (head_dim = group size, so a head's `wo` columns are exactly one group).
- `step_5/runtime/saja.h`, `saja.c` — loader (2 allocations at load: file + arena; nothing per token), forward pass with in-place residual adds / RoPE / SwiGLU / attention output into `q`, KV ring (`slot = (t − sinks) mod window`), keys pre-RoPE and rotated with re-indexed cache positions on read. Profiling buckets: attention matvec, attention+KV, MLP matvec, classifier, other.
- `step_5/runtime/main.c` — CLI `info | logits | ppl | bench | gen | kbench`, `--impl scalar|neon`, `--act f32|a8`, `--cpu`, `--profile`; PMU via `perf_event_open` (cycles, instructions, cache misses; user space); peak RSS via `getrusage`; 0.5 s warm-up before timing (ondemand governor).
- `step_5/runtime/Makefile` — `-O3 -mcpu=cortex-a72 -fno-fast-math`; scalar kernels built with `-fno-tree-vectorize -fno-tree-slp-vectorize`.
- `step_5/step5_pi.py` — driver that runs on the Pi: `prep`, `export`, `validate`, `ppl`, `bench`, `kbench`, `variants`, `sample`. For the Pi scheme (full INT8 cache) the reference is Step 4's `CompactDecoder` with its `__init__` replicated (every key channel INT8, no sinks/window) because the original asserts a sink+window INT4 scheme.

### 8. Deployment to the Pi (13:18–13:21)
- Staged code of Steps 0/2/3/4 (Python, reference decoder), all Step 4 artifacts + `step4.json`, `eval_windows.npz`, `val.bin`, `tokenizer.bin` and `step_5/` into one 152 MB archive → `scp` (28 s over NITD Wi-Fi) → `~/saja/` on the Pi.
- `make` on the Pi (gcc 14.2): clean build; one `printf` argument slip in `kbench` fixed (`weight_bytes` missing).
- `prep`: 512 × 256 held-out windows + the 513-token val stream (first ids 261 1853 350 1363 …).
- `export`: all **38** artifacts (21 training-free + 17 KD) → `~/saja/sajb/` in 9.5 s; repack self-check passed for every matrix.
  - KV ring bytes match Step 4 exactly, e.g. 1M esp32s3: ring 157 376 B + key scales/masks 2 112 B = **159 488 B** = Step 4 `kv_cache_bytes_measured`.
  - Arena (KV ring + activations) for the ESP32-S3 configs: 1M **166 992 B**, 3M **265 376 B**, 8M **276 864 B** — all under the 320 KB SRAM budget. The planner shrinks the transient activations from ~18–22 KB (naive, one buffer each) to ~9–10 KB.
  - Pi configs (FP32 weights, full INT8 cache): arena 288 KB / 637 KB / 1.27 MB.

### 9. First validation (1M esp32s3)
- Step 4 `CompactDecoder` re-run on the Pi: PPL **9.0868** on the 512-token stream = Step 4's Kaggle value (9.0868).
- C runtime: max |Δlogit| **6.2e-4**, argmax agreement **100 %**, PPL **9.0868** for NEON and scalar. (This config has FP32 weights, so `a8` is identical — activation quantization only applies to quantized matrices.)
- Full validation of all 38 artifacts started in the background on the Pi (`~/saja/results/validate.log`).

### 10. Full validation run (13:21–13:26, interrupted by the break)
- 1M, all 11 artifacts + 3M F12 validated (`results/pi/validate.log`, `validate.json`). Step 4's decoder re-run on the Pi reproduces Step 4's Kaggle `ppl_decoder` to 3–4 decimals on every config; the C runtime (`neon`/`f32`) matches it (e.g. F15 12.0498 = 12.0498, F20_T25 77.0768 = 77.0768, F30 9.1104 = 9.1104), argmax agreement 99.8–100 %.
- Max |Δlogit| reaches 0.1–0.5 on some configs although PPL matches: a key that lands on an INT4 KV rounding boundary flips by one level when the float summation order differs (NEON vs scalar vs NumPy). Step 4 saw the same vs TensorFlow (e.g. F12 2.8e-1).
- `a8` (int8 activations): argmax agreement 93–97 %, PPL within ±1 % on the 512-token stream (held-out PPL still to measure).
- Pi scheme (FP32 weights, full INT8 cache, not decoder-checked in Step 4): reference 6.9055 vs C 6.9056 on 256 tokens.
- Bug fixed: full-cache configs can only run the 256 trained positions → validation uses N = 256 for them (first run stopped there).

### 11. TinyML baseline prepared (not run yet)
- LiteRT 2.3.0 (TFLite runtime) installed on the Pi in `~/saja/litert-venv` (`--system-site-packages`, NumPy 2.2.4).
- `step_5/step5_tflite.py` written (Kaggle): decode-step graph with the KV cache as input/output tensors (full 256 cache), conversions fp32 / dyn (INT8 weights) / int8 (full-integer, INT8 KV I/O, calibrated on 8 calibration stories, 256 samples); mask bias −30 instead of −1e9 so the INT8 score tensor keeps a usable scale; PPL with the TFLite interpreter on the first 128 held-out windows + Keras FP32 PPL as a sanity check. To do before running: switch the evaluator to `Interpreter.get_signature_runner()` (outputs by name) and write `step5.ipynb` + `kernel-metadata.json` (CPU kernel; inputs `step-0`, `step1`, dataset `step-0-code`, new dataset `step-5-code`).

### Break (user unplugged the Pi for dinner, ~13:30)
Results so far copied to `step_5/results/pi/`. Nothing on the Pi is lost (all under `~/saja/`), but background jobs and the thermal monitor stop when the Pi is powered off.

### 12. Resumed (14:05)
- PC still on NITD; Pi found again at 10.10.60.132 (fresh boot, 42.8 °C, `throttled=0x0`). Thermal monitor restarted; `validate` restarted (17 cached references reused).
- Tried to shut the Pi down for the user before the break: `systemctl poweroff` and `sudo` both need the password → the user ran `sudo shutdown -h now` themselves; command documented in `rpi_access.md`.

### 13. TinyML baseline launched
- `step5_tflite.py` evaluator switched to `Interpreter.get_signature_runner()` (inputs/outputs by signature name: `token`, `pos`, `k_cache`, `v_cache` → `logits`, `k_new`, `v_new`).
- `step_5/step5.ipynb` (CPU kernel, 3 processes = 3 models in parallel) + `kernel-metadata.json` (inputs `step-0`, `step1`, datasets `step-0-code`, `step-5-code`). Created Kaggle dataset **`sudhansubiswal5/step-5-code`** (step5_tflite.py) and pushed kernel **`sudhansubiswal5/step5`** v1 → RUNNING at 14:07.
- TensorFlow Lite Micro cloned on the Pi (`~/saja/tflite-micro`, commit a361a52, 2026-11-11). First `make` failed (`OPTIMIZATION_LEVEL is no longer used`); rebuilt with `KERNEL_OPTIMIZATION_LEVEL=-O3 THIRD_PARTY_KERNEL_OPTIMIZATION_LEVEL=-O3 CORE_OPTIMIZATION_LEVEL=-O2 microlite`. On a Cortex-A core TFLM uses its portable reference kernels (CMSIS-NN is Cortex-M only, ESP-NN Xtensa only).
- `step_5/tflm/tflm_run.cc` — TFLM runner: signature-def lookup of the I/O tensors, one static arena, host-side KV-cache update with INT8 requantization, `bench` (ms/token, `arena_used_bytes`, PMU cycles/instructions) and `ppl` modes.
- `step_5/step5_litert.py` — LiteRT (XNNPACK) runner without TensorFlow: `invoke_ms` (interpreter only) and `step_ms` (+ Python cache copies), PPL mode.
- Validation note (8M): the NumPy reference re-run on the Pi differs from Step 4's Kaggle value in the 4th digit (e.g. F20 6.1002 vs 6.1036) — different BLAS summation order flips a few INT4 KV rounding decisions; the C runtime lands in between (6.1033).

### 14. Validation complete (14:20) — 35/35 artifacts
- All **35** artifacts (11 × 1M, 11 × 3M, 13 × 8M; "38" earlier in this log was a miscount) validated, no errors (`results/pi/validate/validate.json`).
- Temperature reached **77.9 °C** while validation (1 core) and the TFLM build (2 cores) ran together; no throttling (`0x0`). Told the user (soft limit 80 °C); timed runs are single-core and ran at 53–69 °C.

### 15. Kaggle `step5` finished (14:07 → 14:19, CPU)
- TensorFlow 2.21. Outputs downloaded (the CLI's per-file download crawled at ~100 kB/s; the 73 MB `step_5_results.zip` it fetched first was complete → extracted instead, `zipfile.testzip()` clean) → `results/kaggle/step_5_results/tflite/`.
- PPL on the first 128 held-out windows:

| model | Keras FP32 | `.tflite` fp32 | dyn (INT8 weights) | int8 (full integer) | sizes fp32 / dyn / int8 |
|---|---|---|---|---|---|
| 1M | 4.9183 | 4.9183 | 4.9218 | 6.1017 (+24 %) | 5.4 / 1.5 / 1.5 MB |
| 3M | 3.7131 | 3.7131 | 3.7167 | 4.5406 (+22 %) | 13.9 / 3.7 / 3.7 MB |
| 8M | 3.1673 | 3.1673 | 3.1700 | 4.5682 (+44 %) | 33.2 / 8.7 / 8.7 MB |

- FP32 export is exact (= Keras). Full-integer PTQ (what TFLM / ESP-NN run) loses 22–44 % PPL: per-tensor INT8 activations of the residual stream / attention scores.
- TFLM library built on the Pi (`gen/linux_aarch64_default_gcc/lib/libtensorflow-microlite.a`).

### 16. Benchmarks running (14:28 →, core 3)
- Chain `bench → kbench → variants → sample` started on the idle, cool Pi (53 °C).
- First numbers (1M F12): scalar 5.96 ms/token → NEON W-only 1.39 → NEON W+A8 0.86 (6.9×); IPC 2.55 → 1.22 → 1.56.
- 1024-token runs show the ring buffer working: ms/token rises while the window fills (0.57 → 1.23) and is then flat (1.24) to token 1024.
- **Measurement bug found:** `peak_rss_kb` used `getrusage().ru_maxrss`, which on Linux keeps the Python parent's peak across `exec` (~25 MB for every model). Fixed (`VmHWM` from `/proc/self/status`) in `main.c` and `tflm_run.cc`; a separate `mem` pass re-measures RSS after the timing chain (rebuilding mid-chain would disturb the timings). RSS values in `bench.json` are therefore not used.
- Added `baseline` command (LiteRT + TFLM on the 9 `.tflite`, TFLM-vs-LiteRT INT8 PPL cross-check on 8 windows, SAJA PPL on the same 128 windows) and `step5_report.py` (report generator, standard library only).

### 17. Timing chain results + progress GUI (14:28–14:50)
- `bench` (63 runs) and `kbench` (213 runs) finished with no throttling (68.6 °C). ESP32 configs, one Pi 4 core: 1M 2.63 → 1.89 → 1.87 ms/token (FP32 weights, memory-bound), 3M 7.71 → 4.06 → 3.04, 8M 21.4 → 6.93 → **3.37** (scalar → NEON W-only → NEON W+A8, 6.4×). 8M Pi scheme (31 MB FP32 weights) 11.8 ms/token at IPC 0.55: memory-bound (weights ≫ 1 MB L2).
- User asked whether the Pi could burn: no — firmware throttles at 80 °C / 85 °C; peak so far 79.4 °C (validation + TFLM build together). PPL run reduced to **3 workers** to stay cooler.
- User asked for a GUI for the progress: the Pi monitor page (`tools/pi_monitor.py`, http://10.10.60.132:8765) now has a **Step 5 progress** panel (`/progress` API): one row per stage (done/total counted from the result files the driver writes, status, ETA from the running driver's elapsed time), the running commands and the tail of the newest log. Read-only — it does not touch the jobs.
- Phase 2 queued on the Pi (`step_5/phase2.sh`): rebuild with the VmHWM fix → `mem` → `baseline` → `ppl`.

### 18. Phase 2 results, power cut, TFLM bug (15:03–15:45)
- Timing chain finished: `variants` (5), `sample` written. Phase 2: rebuilt runtime (VmHWM fix), `mem`: real peak RSS of the C runtime = 2.3–8 MB for the compressed models (≈ weights file + arena + ~1.7 MB code/libc), 33 MB for the 8M FP32 Pi scheme.
- `baseline` ran 28 of 30 rows, then **the college lost power (~15:34)**: Pi rebooted, PC Wi-Fi dropped. Not thermal: max 79.4 °C all day, all 5 861 monitor samples `0x0`. Every result JSON on the Pi checked afterwards — all intact (the thermal CSV got a few NUL bytes at the cut, handled in the report). No persistent journal on the Pi, so no shutdown log.
- Baseline findings from that run:
  - LiteRT (XNNPACK, 1 thread) `invoke_ms` per token: 1M fp32 9.5 / dyn 8.7 / int8 7.1; 3M 22.4 / 18.8 / 16.4; 8M 45.2 / 39.0 / 32.4. The static-shape decode graph re-merges and transposes the full 256-row cache every step.
  - TFLM `dyn` models: **not supported** ("Input type FLOAT32 with filter type INT8 not supported" in FULLY_CONNECTED) — TFLM has no hybrid kernels.
  - **Bug in my TFLM runner:** INT8 PPL 691–19 107 vs LiteRT 3.4–4.9. Cause: the KV cache was kept inside the TFLM input tensors between invocations, but TFLM's planner reuses an input tensor's arena bytes for intermediates after the input is consumed. Fixed: cache kept in host buffers and copied into the input tensors before every `Invoke()` (as LiteRT's `set_tensor`); host KV bytes now reported. Check after the fix (1M, 2 windows): fp32 TFLM 5.49918 vs LiteRT 5.49917 (identical); int8 TFLM 5.629 vs LiteRT 5.670 (different INT8 kernel implementations).
  - SAJA on the same first 128 windows: 1M esp32s3 5.0149 / A8 5.0149, F20 5.3817 / 5.3853, F15 6.6764 / 6.6819; 3M esp32s3 3.7712 / 3.7727, F20 3.9144 / 3.9162, F15 4.2793 / 4.2816; 8M esp32s3 3.4147 / 3.4154.
- Made `baseline` and `ppl` **resumable** (keep valid rows, redo the rest); `baseline` now also cross-checks fp32 TFLM vs LiteRT. Progress GUI updated (baseline 33 rows, `phase3.log`). Phase 3 (`baseline` → `ppl`) started 15:45.

### 19. PPL run restarted, throttling check, all-INT4 idea parked (16:08–16:25)
- `ppl` restarted at 16:12 without the 4 duplicate A8 jobs of all-FP32 configs (Pi schemes + 1M esp32s3: A8 only touches quantized matrices, identical numbers) → 66 jobs, ETA ~18:45–19:15. First restart attempt killed its own SSH shell (`pkill -f "runtime/saja ppl"` matched the ssh command line) — use anchored patterns (`^/home/.../runtime/saja ppl`).
- Throttling check 16:15: 80.3 °C (max 81.3 °C in 30 min), flags `0x0` in all 1 789 samples, all cores 1800 MHz, 0.956 V. Untimed stage, so throttling would only slow it.
- User asked to quantize all weights to 4 bits: wrote `step5_w4.py` (all block matrices INT4 RTN g32, embedding INT8 or INT4, INT8 full KV cache with Step-3-style recalibrated key scales, NumPy cross-check) and split `step5_export.build` into `build` + `build_HT` (in-memory tensors). **User then said "don't do anything now, we will try it later"** → the build was stopped after ~1 min and its partial output deleted. Script kept for later; not run.

### 20. User checks (16:28–16:45)
- User asked how to know the model really runs: showed `ps` (3 × `saja ppl` at 99 % CPU for 18.5 min) and a story generated live with a fresh seed; gave the user commands to verify independently (`top`, `tail -f`, story generation) and pointed to Step 4's own numbers for cross-checking.
- User logged in to the Pi (`rpi.local` did not resolve on Windows → use the IP). Added `step_5/story.py` (one-command story generation, `--list`, `--model`, `--seed`, `--temp`, `--act`).
- With the window open and a fan: 75.4 °C. `get_throttled` = **0x80000** → bit 19 "soft temperature limit has occurred" since the 15:34 reboot, i.e. during the untimed PPL run before the fan (it peaked at 81.3 °C); not active now. All timed benchmarks ran in the previous boot with `0x0` in every thermal-log sample.

### 21. PPL run capped at 20 runs for heat (17:55)
- User: "save the run after 20 runs and shut down, it might burn — prevention is better than cure". At 17:55: 78.4 °C, `0x80000`, 15 of 66 runs saved in `results/ppl/ppl.json`, 3 in flight.
- Added `~/saja/step_5/stop_at20.sh` (started detached on the Pi, so it works without this PC): every 30 s it counts the rows in `ppl.json`; at ≥ 20 it kills `phase3.sh`, the `step5_pi.py ppl` workers and the `saja ppl` processes (anchored `pkill` patterns), then appends `PHASE3_STOPPED_AT_20` with temperature and throttle flags to `phase3.log`. Runs in flight at that moment are lost; `ppl` is resumable, so a later `python3 step5_pi.py ppl` redoes only the missing 46.
- A PC-side watcher copies all of `~/saja/results` to `step_5/results/pi/` when the marker appears.
- Shutdown: `sudo` on the Pi needs the password (`sudo -n` refused), so I can't power it off. The user runs the command in `rpi_access.md`.
- Old watchers (polling for `PHASE3_DONE`) stopped.
- **18:11:02 guard fired:** 20 runs saved, 82.3 °C at that moment, `0x80000`. All PPL processes are gone; at 18:12 the Pi was idle at 62.8 °C. Results were copied to `step_5/results/pi/` at 18:12 (`ppl/ppl.json` has 20 rows).
- 8M rows in this batch: esp32s3 f32 3.8477 / a8 3.8481, esp32s3_kd f32 3.7752 / a8 3.7761, F20 a8 3.8481, F20_kd f32 3.7754 / a8 3.7757. f32 matches Step 4 (3.848 / 3.775), and A8 costs ≤ +0.001 PPL.
- The user confirmed the Pi is shut down.
- Still missing: 46 PPL runs (mostly the 1M/3M configs) and the final `step5_report.py` → `STEP5_REPORT.md`. To resume, run `cd ~/saja/step_5 && (setsid nohup ./phase3.sh >> ~/saja/results/phase3.log 2>&1 < /dev/null &)`; it skips the 20 saved runs.

### 22. PPL run resumed with 2 workers and a heat guard
- User: "start". The PC is now on Ethernet (10.10.39.214) and still reaches the Pi at 10.10.60.132 (routed). Pi booted cold: 43.3 °C, `0x0`, 20 runs intact.
- `step5_pi.py ppl` worker count is now set by `SAJA_PPL_WORKERS` (default 3); resumed with **2 workers**, because 3 had reached 82.3 °C.
- `~/saja/step_5/heat_guard.sh`: every 10 s; at ≥ 84 °C (firmware hard-throttles at 85 °C) it kills the run and logs `PHASE3_STOPPED_HEAT`. The run stays resumable.
- Started `phase3.sh` (46 runs left, 8M F15 / F15_kd first), the heat guard and the monitor GUI (port 8765). PC watcher copies `~/saja/results` back on `PHASE3_DONE`, `PHASE3_STOPPED_HEAT` or a dead job.

- User: "use 4 workers" → killed the 2-worker run about 5 min in (its 2 in-flight runs restart; 20 saved runs kept) and restarted with `SAJA_PPL_WORKERS=4` plus the heat guard. Temperature at restart: 77.4 °C. PC watcher restarted; it also logs the temperature every minute.
- User asked to make the held-out PPL faster. Idea (not implemented): a batched PPL path that unpacks each weight group once per window instead of once per token, keeping per-token arithmetic and KV-ring semantics identical. User then said "keep it as is"; no code changed, and the run continues unchanged.

### 23. Heat stop with 4 workers, pause-style heat guard, network-proof watcher
- With 4 workers the Pi went 77 → 84.2 °C in about 22 min (`0xe0008`: soft limit active plus throttling). At Pi-time 18:48 the guard killed the run, with 26 runs saved (the newest: 8M F15_kd a8 3.8271, 1M esp32s3 f32 5.6892, 1M rpi3bplus_kv8 f32 5.5753).
- User: "resume". `heat_guard.sh` is now a **governor**: at ≥ 82 °C it pauses every `saja ppl` process with SIGSTOP (re-sent every 10 s, so a job the pool starts meanwhile is caught too); at ≤ 72 °C it continues them with SIGCONT; at ≥ 85 °C it kills the run (resumable backstop). Pausing changes wall time only. The `seconds` field of a run paused this way includes the pause, so PPL-run seconds are not a speed measurement (the timed benchmarks are in `bench`/`kbench`). Resumed at 67 °C with 4 workers.
- PC copy after the heat stop silently did not finish: `~/saja/results/validate/ref/*.npy` (141 MB of cached reference logits) made the tar slow. Copies now exclude `*.npy` (the local copy already has the 18:12 versions).
- User: "keep it running even if I switch network". The Pi job never depended on the PC (setsid + nohup, guard on the Pi). The PC watcher now never gives up: if the Pi is unreachable it waits, tries 10.10.60.132 and rpi.local, and copies at the end, retrying until the copy succeeds.
- First snapshot copy failed: GNU tar exits 1 when `thermal_log.csv` grows while it reads ("file changed as we read it"), and that would have made the final copy retry forever. Fixed with `--warning=no-file-changed`, accepting exit ≤ 1, and testing the archive (`tar -tzf`) before extracting. Then the SSH connection was reset because the PC switched to a phone hotspot (`Galaxy A16 5G 8885`), which cannot reach the Pi on NITD. The job keeps running on the Pi; the watcher (`boydi767d`) waits and copies once the PC is back on a network that reaches the Pi.

### 24. Step 5 complete (20:21)
- Held-out PPL finished: Pi-time 20:12 `PHASE3_DONE`, all 66 runs (+4 A8 rows copied for all-FP32 configs) = 70 rows in `results/pi/ppl/ppl.json`. The heat guard paused/continued the workers 128 times; the Pi was idle at 55.5 °C afterwards.
- Results copied to `step_5/results/pi/` (`*.npy` reference caches excluded).
- `step5_report.py` fixes:
  - TFLM timing rows were overwritten by the TFLM-vs-LiteRT 8-window PPL cross-check rows (same model + kind) → `KeyError`. It now keeps timing/error rows only and shows "not supported" for TFLM `dyn`.
  - Added notes for the ✗ budget rows: 3M esp32s3 weights 6,287,872 B fit 6 MiB, but the `.sajb` metadata (6,336 B) puts the file 2,752 B over, which Step 2's weights-only storage model misses. 8M F30 is a ratio scenario, not an ESP32 target.
  - Added a data-driven thermal note: first non-zero throttle flag at 16:16:05, last timed measurement at 15:52:54, so every latency number was measured unthrottled.
- Final: `results/STEP5_REPORT.md` (7 sections) + `results/summary.csv`. Every C-runtime W-only held-out PPL equals Step 4 (largest difference 0.001, 8M rpi3bplus_kv8 3.564 → 3.565 and F12 5.442 → 5.441); A8 costs ≤ 0.13 %.
- Deferred by the user: the all-INT4 experiment (`step5_w4.py`, never run) and the batched-PPL speed-up idea (§22).

## Re-running anything on the Pi
1. PC and Pi on networks that can reach each other (NITD Wi-Fi or college Ethernet): `ssh -i ~/.ssh/id_ed25519_rpi -o HostKeyAlias=rpi.local sudhansu_biswal@10.10.60.132` (IP may change: `Resolve-DnsName rpi.local` or ARP sweep for MAC `DC-A6-32-F2-1D-B6`).
2. Monitor: command in `rpi_access.md`. Long runs: start detached (`setsid nohup`) together with `step_5/heat_guard.sh`; use `SAJA_PPL_WORKERS` (3 is the most the passively cooled Pi sustains below 82 °C).
3. Report: copy `~/saja/results` (without `*.npy`) to `step_5/results/pi/`, then `python step5_report.py`.

## Next
Step 6 (evaluation) — waiting for the user's definition.

## Clustering hardware validation (2026-11-12, spec only so far)

- **Request (user):** "we have clustered in step 1, so we need hardware validation", then "prepare for complete
  hardware validation", then "write a prompt on what to do in step5 and store the results".
- **Already settled:** Step 4 is **not** modified (user: "no modification in step4"). The published Step 5 Pi
  results still hold for the unchanged Step 4 files.
- **Wrote `../clusturing_changes_prompt_4.md`** (the spec for this work):
  - clustered kernels (k16 / k8: scalar, NEON, centroid-bucket) and a Step 5-only clustered `.sajb` tensor kind;
  - a new exporter from Step 2 allocations;
  - Kaggle `step5cluster` for the reference PPL;
  - Pi kbench, a portable LUT on the Pi, the device PPL and ms/token of the clustered vs unclustered F15 / F12
    allocations;
  - checks HK1–HK6 and claims H1–H5;
  - results only in `results/{kaggle,pi,}/clustering/`.
- **Not started:** no code changes and no Pi runs yet. It waits for the prompt-3 verdicts (Kaggle `step2clusterval`)
  and for the user's go-ahead.

### C1. Started (2026-11-12): prerequisites and plan
- **Go-ahead:** the user sent `clusturing_changes_prompt_4.md` as the task.
- **Prerequisite met:** the prompt-3 run (`step2clusterval` v1) is downloaded and audited. V1 supported, V2 supported,
  V3 supported on 2 / 3, V4 corrected for 8M (−0.016 PPL, 5 k16 units), V5 corrected; V-K1–V-K5 pass.
- **Read before planning:**
  - `step2_allocate.py`: `quantize`, `assign_nearest`, `Evaluator.layer_mats`, `build_groups` storage model, HEADER_BYTES = 28;
  - the allocation JSON format (`methods.<m>.layers[]` with `heads_removed`, `attn_k`, `mlp_k`, `head_k`, `svd`);
  - `step5_export.py`, `saja.c`, `kernels_*.c`, `main.c`; the `step2clusterval` notebook pattern; Step 3's off / on ESP32 selections.
- **Finding that shapes the design:** Step 2's `Evaluator` simulates weights only, attending over the full FP32
  context. Device PPL artifacts therefore get a new FP32 full-cache KV mode, so KV rounding does not mix into HK4 / H3.
  Deployment memory is shown separately by the P3 files with the real Step 3 schemes.
- **Wrote `STEP5_CLUSTER_PLAN.md`** before any code change:
  - `.sajb` v2: kinds `c` / `qh` and KV bits 32; v1 files and paths unchanged;
  - kernels (a) gather, (b) NEON tbl, (c) bucket. No NEON bucket and no A8 clustered kernel (reasons recorded);
  - Kaggle `step5cluster` (exports, HK3 asserts, sim-fp32 / sim-fp16 references);
  - Pi order: timed work right after a fresh boot (sticky throttle bits), then PPL;
  - checks HK1–HK6 and claims H1–H5 with exact computations.
- **State:** the Pi is not reachable (powered off since yesterday; this PC is on Ethernet only). It is not needed until
  the Kaggle export is done. Kaggle CLI: `C:\Users\sudha\AppData\Roaming\Python\Python310\Scripts\kaggle.exe`.

### C2. Code written; Kaggle `step5cluster` v1 (HK3 passes for P1 / P2), v2 pushed
- **Runtime additions** (`runtime/`, version-1 paths untouched; the new branches are reached only by v2 kinds or KV bits 32):
  - `kernels.h`: `CKern`, kind docs.
  - `kernels_scalar.c`: `unpack_idx_scalar`, (a) `mv_c_gather`, (c) `mv_c_bucket`, `mv_qh_scalar`.
  - `kernels_neon.c`: (b) `mv_c_tbl` (4 byte-plane `vqtbl1q_u8` lookups + 2 zip levels → float lanes, 4 rows per
    pass), `mv_qh_neon` (a copy of `mv_qf_impl` reading fp16 scales; the published kernel is not edited).
  - `saja.h`: kinds `TK_C` / `TK_QH`; fields appended to `Mat`, `Layer`, `Model`.
  - `saja.c`: loader accepts v1 | v2; `mv_v2` dispatch; clustered / fp16-scale embedding row; FP32 full-cache KV
    (`kv_store` branch, new `attention_f32`); A8 refused for v2 kinds.
  - `main.c`: `--ckern`, `--kind`, `--spread`, `--nll-out`, `--argmax-out`, and `ktest` (HK2).
  - No C compiler on this PC (no gcc / clang / zig): the first compile happens on the Pi.
- **New Python** (all parse):
  - `step5_cluster_export.py`: exporter with the HK3 asserts;
  - `step5_cluster_kaggle.py`: Kaggle driver (exports, sim-fp32 / sim-fp16 references, K0);
  - `step5_cluster_pi.py`: Pi driver;
  - `step5_cluster_report.py`: checks, claims, report, `--audit`;
  - `step5cluster.ipynb`.
- **Kaggle inputs:**
  - `step-2-code` is used unchanged (its `step2_allocate.py` / `step2_config.py` have the same SHA-1 as the local
    committed files).
  - New `step-5-code` versions: code + 24 flat allocation JSONs `ci__<run>__<model>__<budget>.json` (R0, R1_both,
    R2off, R2on_both × F15 / F12 × 3 models) + the 2 P3 JSONs.
  - Kaggle CLI: the Python 3.15 one (`Python315\Scripts\kaggle.exe`, v2.2.5, access-token auth). The Python 3.10 one
    fails (wants kaggle.json).
- **`step5cluster` v1** (T4, went straight to RUNNING, about 3 min):
  - **P1 / P2:** all 24 exports passed HK3 (max |Δw| = 0, every matrix's bytes = Step 2 model, payload + 28 = run
    JSON storage). K0: sim-fp32 PPL = the run JSON val_ppl within 2.4e-8.
  - **P3:** failed with `KeyError 'head_k'`. The published Step 3 JSON predates clustering and has no `*_k` keys.
    Fixed with defaults of 0 (`heads_removed` is optional too), re-uploaded, and pushed v2.
- **First fp16 numbers (sim-fp16 vs the fp32-arithmetic JSON):** 3M P2 F12 off 5.61107 vs 5.61015, 8M P2 F12 off
  4.19469 vs 4.19433, 8M P2 F12 on 3.87191 vs 3.87200. Final numbers come from the report.

### C3. Kaggle `step5cluster` v2 complete (17:23–17:29 Kaggle time); outputs in `results/kaggle/clustering/`
- **Exports:** all 26 exported. HK3 passes on every file (max |Δw| = 0, per-matrix bytes = Step 2 model, payload + 28
  = storage). K0 within 3e-8.
- **Output:** 70 MB: per artifact `.sajb`, `.plan.json`, `.ref.json`, `.argmax.u16`, plus `eval_x.i32` /
  `eval_y.i32` and `summary.json`.
- **P3 cross-check of the exporter:** the new exporter's 8M ESP32 "off" file (published Step 3 allocation + key
  scales) has **exactly** the published `esp32s3.sajb` bytes: file 6,221,120 and arena 276,864.
- **P3 "on" (H5, as predicted in the plan):**
  - The Step 2 model is 6,289,436 B (2,020 B under 6 MiB), but the file is 6,320,448 B, **28,992 B over 6 MiB**.
  - The 31,040 B of runtime metadata (RoPE tables, key scales / index tables, descriptors, alignment) is not in Step
    2's storage model.
  - The arena is 276,864 B (fits 320 KB).
- **Network:** the user switched the Pi on, but this PC was on Ethernet only and its Wi-Fi saw no networks (`netsh
  wlan connect NITD` failed with 0x80342002). Waiting for the user to join NITD; nothing changed in system settings.

### C4. Pi found, build, HK2, smoke test (2026-11-13 ~00:50 Pi time)
- **Network:**
  - Over Ethernet the Pi was not reachable at 10.10.60.132, and DNS / mDNS had no entry for it.
  - With the user's OK I scanned 10.10.60.1–254 for SSH: 6 hosts, none with the Pi's host key. SSH stopped at the
    host-key check before any login.
  - The PC's Wi-Fi was switched off in Windows (software radio off). The user turned it on and joined NITD.
  - The Pi is at **10.10.63.202** (MAC dc-a6-32-f2-1d-b6, host key verified). NITD is a /22, so the 10.10.60.x scan
    could not find it. `rpi_access.md` updated.
- **Pi state:** up 40 min (fresh boot), 50.6 °C idle, `throttled = 0x0`, nothing running, gcc 14.2.0, NumPy 2.2.4.
- **Copied to the Pi:**
  - runtime sources → `~/saja/step_5/runtime_c/` (the published `runtime/` and its `saja` binary untouched);
  - `step5_cluster_pi.py`, `heat_guard_cluster.sh` (the published guard with the `saja2` patterns), `cluster_run.sh`;
  - the current Step 0 LUT code → `~/saja/code_c/step_0/`;
  - the 26 Kaggle `.sajb` → `~/saja/sajb_cluster/<model>/`.
- **Eval windows:** Kaggle's `eval_x.i32` / `eval_y.i32` have the same SHA-1 as the Pi's `~/saja/data` copies, so
  device and simulation score the same 512 windows.
- **Build:** `make` → `saja2` compiled first time (`-O3 -mcpu=cortex-a72 -std=gnu11 -fno-fast-math`; scalar file
  without vectorization). One `-Wmissing-field-initializers` warning on the unchanged `Mat w = {...}` line: the new
  fields are zero-initialized by C, and `kind` is set on the next line.
- **HK2 PASS:** `saja2 ktest 20 0` ran 240 kernel × shape tests; worst relative error 1.43e-6 (limit 1e-5). Worst per
  kernel: k16 gather 1.4e-6, tbl 6.5e-7, bucket 3.6e-7; k8 gather 1.4e-6, tbl 6.6e-7, bucket 4.5e-7; qh ≤ 3.8e-7.
- **Smoke test** (8 windows, not a claim): 8M `P1_F12_on` and `P2_F12_on` on the device vs the Kaggle per-window NLL:
  max |ΔNLL| 1.4e-7 / 3.0e-7, PPL 3.52764 = 3.52764 and 3.54058 = 3.54058; greedy tokens 100 % equal.
- **Timing hint:** 8 windows took 14.5 s for an 8M file (FP32 cache), so a 512-window run is about 15 min per 8M file.

### C5. Full Pi run started (Pi 00:54, user: "Start the run")
- **Started detached on the Pi:**
  - `taskset -c 0 python3 step5_cluster_pi.py thermal` (1 Hz `results/clustering/thermal.csv`);
  - `cluster_run.sh` = `step5_cluster_pi.py all` (hk2, hk1, kbench, lut, bench, ppl, mem);
  - `heat_guard_cluster.sh` (pauses only `saja2 ppl` at ≥ 82 °C, continues at ≤ 72 °C, stops the run at ≥ 85 °C).
- **At start:** 59.9 °C, `0x0`, fresh boot.
- **First HK1 lines:** published 1M files, old vs new binary, f32 and a8 logits are identical.
- **PC watcher:** network-proof; at `CLUSTER_RUN_END` or `CLUSTER_STOPPED_HEAT` it copies `~/saja/results/clustering`
  (without `hk1/tmp`) to `results/pi/clustering/`.

### C6. Paused by the user (Pi 02:46, 2026-11-13): "lets wrap it up we can resume later"
- **Done** (all saved on the Pi and copied to `results/pi/clustering/`; no `hk1/tmp`):
  - HK2 (240 tests pass);
  - HK1: 70 / 70 logits identical (35 published files × f32 / a8), 18 control benches;
  - kbench: 168 rows (12 shapes × 14 kernels);
  - Pi LUT (`lut_rpi4_gcc_*`; zig not on the Pi);
  - bench: 48 rows (24 files × timed + profile).
- **PPL:** 9 / 26 saved (`ppl/ppl.json` + `.nll.f64` / `.argmax.u16`). The run was stopped cleanly (SIGCONT, then kill
  of the driver, `saja2`, the guard and the thermal logger); the in-flight PPL runs are lost and will be redone.
- **Thermal:** the PPL phase (3 workers) held the board at 82–83 °C with the guard pausing and continuing every
  ~10–20 s. `get_throttled` = 0x80000 (sticky soft-limit bit, set during the untimed PPL phase). HK5 on the
  preliminary report: every timed number is unthrottled.
- **Preliminary report** (`python step5_cluster_report.py`; final once all PPL is in):
  - **Checks:** HK1, HK2, HK3, HK5 pass. HK4 incomplete.
  - **H1 supported:** the NEON `tbl` k16 kernel ÷ INT4 NEON W-only = 0.95–1.00 cycles/MAC (≤ 1 on 11 / 12 shapes);
    k8 `tbl` ÷ INT3 = 0.89–0.91 on 12 / 12. So clustered ≈ INT4 speed, not faster.
  - **H2 corrected:** the portable LUT whole-model k16 / INT4 is 0.99 (1M), 1.09 (3M), 1.16 (8M) on the Pi 4, vs
    Kaggle gcc 0.63–0.68 and zig cc 2.38–2.68. The Pi sits near parity, on neither x86 compiler's side for all
    models.
  - **H4 supported:** on − off ms/token from −13.1 % to +1.4 % (largest cost +1.4 %, 3M P1 F15). At F12 the
    clustered allocations are 8–13 % faster.
  - **H5 corrected:** P3 on is 28,992 B over 6 MiB.
  - **H3 / H3b:** not run yet.

## Resume checklist (clustering hardware validation)
1. **Boot and connect:** boot the Pi cold, put this PC on NITD Wi-Fi, and find the Pi
   (`arp -a | grep dc-a6-32-f2-1d-b6`; last IP 10.10.63.202).
2. **Start detached** (the remaining stages are resumable; hk2 / hk1 / kbench / lut / bench skip their saved rows,
   and `ppl` does the missing 17):

   ```sh
   cd ~/saja/step_5
   (setsid nohup taskset -c 0 python3 step5_cluster_pi.py thermal > ~/saja/results/clustering/thermal.out 2>&1 < /dev/null &)
   (setsid nohup ./cluster_run.sh >> ~/saja/results/clustering/run.log 2>&1 < /dev/null &)
   (setsid nohup ./heat_guard_cluster.sh > ~/saja/results/clustering/heat_guard.out 2>&1 < /dev/null &)
   ```

   - **HK1 bench rerun?** `all` re-runs HK2 (fast) and HK1's checks; the HK1 bench rows are kept. Re-running HK1
     bench after a fresh boot is not needed.
   - **Heat:** at 3 workers the board sits at the 82 °C guard. 2 workers (`SAJA_PPL_WORKERS=2` in `cluster_run.sh`'s
     environment) would pause less.
3. **Collect and report:**
   - copy `~/saja/results/clustering` (without `hk1/tmp`) to `results/pi/clustering/`;
   - run `python step5_cluster_report.py --audit`;
   - write `results/clustering/STEP5_CLUSTER_RESULTS.md`, then run the audit again (HK6);
   - commit / push only on the user's approval.

### C7. Resumed (Pi 02:53, 2026-11-13, user: "continue")
- **Pi state:** freshly booted (up 4 min), 46.2 °C, `0x0`; this PC on NITD Wi-Fi (10.10.63.215); the Pi still at
  10.10.63.202.
- **Run:** started `cluster_run.sh` with `SAJA_PPL_WORKERS=2`. Saved stages were skipped as designed (hk2 rerun,
  HK1 / kbench / LUT / bench rows kept); PPL had 17 left.
- **User: "go with 3 workers":** stopped the driver about 40 s in (2 in-flight PPL runs lost, nothing saved lost) and
  restarted it with `SAJA_PPL_WORKERS=3` plus the heat guard. The thermal logger kept running.
- **PC watcher** restarted (copies `~/saja/results/clustering` at `CLUSTER_RUN_END` / `CLUSTER_STOPPED_HEAT`).

### C8. Heat backstop fired with 3 workers (Pi 03:28)
- With 3 workers the guard paused / continued at 82 / 72 °C, but the SoC overshot to **85.7 °C** between 10 s checks
  (`0xe0008`: soft limit + throttling active). The backstop stopped the run (`CLUSTER_STOPPED_HEAT`) as designed.
  Only untimed PPL was running, so no timed number is affected (the timed stages finished in the earlier session
  with flags 0).
- **Saved:** 14 / 26 PPL (all 8M incl. P3, and the 3M F15 pairs). The 5 runs finished in this session:
  8M P2_F12_off 4.19469, 3M P2_F15_on 4.43707, P1_F15_off 4.77334, P1_F15_on 4.46202, P2_F15_off 4.49277.
- **Left:** 12 (3M F12 × 4, 1M × 8). Copied to `results/pi/clustering/`. The Pi cooled to 60.3 °C a few minutes
  later.

- **User: "Resume with 3".** Restarted at Pi 03:32 with `SAJA_PPL_WORKERS=3` plus the heat guard (12 runs left); the PC watcher was restarted.
- **User: "continue with 2"** (Pi 03:45): stopped the 3-worker run (3 in-flight 3M F12 runs, about 13 min in, lost; 14 saved kept) and restarted with `SAJA_PPL_WORKERS=2` plus the heat guard; the PC watcher was restarted.

### C9. Run complete, report, audit (Pi 04:18–04:20, 2026-11-13)
- **2-worker run:** finished all 12 remaining PPL runs (26 / 26) with no heat stop.
- **`mem` stage:** crashed on a key clash (`saja2 info` returns a `model` object, which collided with my `model=`
  field). Fixed in `step5_cluster_pi.py` (info stored under `info`) and in the report, and re-ran `mem` alone:
  26 rows. The thermal logger was stopped; the Pi is idle.
- **Build environment** recorded in `results/pi/clustering/build.json` (gcc 14.2.0-19, Debian 13 trixie, kernel
  6.18.60, CFLAGS, binary SHA-1s) and shown in the generated report's Setup section.
- **`step5_cluster_report.py --audit`:** HK1–HK5 pass and **HK6 ALL OK**.
  - **Verdicts:** H1 supported, H2 corrected, H3 supported, H3b supported, H4 supported, H5 corrected.
  - **Added:** a P3 device-PPL section to the generated report: device on − off −0.0161 [−0.0218, −0.0099] vs the
    Step 3 simulation −0.0160.
- **Wrote `results/clustering/STEP5_CLUSTER_RESULTS.md`** (hand-written).
  - The first audit flagged 2 quoted numbers not in the generated outputs: "0.00001" (my wording) and "14.2" (the gcc
    version, then unrecorded).
  - Fixed by rewording and by recording `build.json`; the audit is then clean.
- **Published results untouched:** `git diff --stat` on the published `step_5/results` (outside `clustering/`),
  `step_2`, `step_3` and `step_4` is empty.
- **Not committed:** waiting for the user's approval (branch `experiments` → remote `saja`).

### C10. Committed and pushed (user: "Commit and push")
- Commit `7a847c8` on `experiments` (202 files: runtime additions, new scripts + notebook, plan, log, README, `rpi_access.md`, `.gitignore` rule for the compiled Pi `lut_bench`, and `results/{kaggle,pi,}/clustering/`), pushed to `saja` main (`0ed4d11..7a847c8`). The Step 6 working-tree changes were left uncommitted.
