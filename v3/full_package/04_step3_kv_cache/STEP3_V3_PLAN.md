# Step 3 (v3): plan, checks and claims for one full run

Written 2026-11-25, **before the code**. The verdict section at the end is filled in only from the outputs of the run.

## Why a new run

The v3 Step 3 text mixes results from runs with different settings:

| Text | Comes from | Differs from the v3 method in |
|---|---|---|
| key / value formats, sinks, window | `step3` v1 | FP32 weights; no confidence intervals |
| "lowest calibration perplexity is selected", joint vs sequential | `step6` (old S), `step6kl` (KL) | no k16 / k8, one refinement path, 512 windows only |
| "8M: same scheme, 5 k16 units, 0.016 lower" | `step2clusterval` | **old S**, weights-only bytes, one path, 5 schemes |
| KIVI, StreamingLLM-only (R2) | never run | - |

Two points are already known from the recorded files and must be tested, not assumed:
- In `step6kl` the 8M selection by calibration PPL takes K4/V4 4+124 (calibration 4.0920, held-out 4.0853), while
  K4/V8 4+60 has calibration 4.0941 and held-out 3.8458.
- The clustered 8M file of the 0.016 claim is 6,320,448 B, 28,992 B over 6 MiB (Step 5). The weights-only byte model
  accepted it; the exact runtime-file bytes (the v2 storage model) would not.

## Inputs

| Input | From |
|---|---|
| S = KL for every option, KL head order, k16 / k8 codebooks, held-out windows | Kaggle output `step1v3` (v2) |
| Models, calibration set, `val.bin`, original gcc LUT | Kaggle output `step-0` |
| Old S tables and codebooks (only for check K1c) | Kaggle outputs `step1`, `step1cluster` |
| Model code, budgets | dataset `step-0-code` |
| `step3_kv.py`, `step3_config.py`, `step2_allocate.py`, `step2_config.py` (unchanged copies), `runtime_size.py`, zig cc and re-timed gcc LUTs, reference results | new private dataset `step-3-v3-code` |

## Parts (GPU kernel `step3v3`, T4 x2)

**A. Cache quality on the FP32 weights** (no allocation). Calibration, 512 windows, unseen windows, per-window NLL.
- The 28 published schemes (10 quantization, 18 window).
- The 9 candidates of the MCU budget.
- New ablations: no clip search (scale = absmax), sinks 0 vs 4 for K4/V8 at 64 and 128 tokens.
- **R2 baselines:**
  - *StreamingLLM-only:* FP16 cache, no quantization, 4 sinks + W, W = 12, 28, 60, 124, 252.
  - *KIVI-4 / KIVI-2:* full 256-token cache, asymmetric min / max, keys **after RoPE** per channel in groups of
    G = 32 tokens, values per token in groups of 32, FP16 residual of R tokens, FP16 scale and zero point. R = 128
    (paper default) and R = 32 (also used in the paper). The cache state follows the KIVI code
    (`llama_kivi.py`): attention is computed before the flush; the key residual is flushed when it reaches R; values
    flush one token per step beyond R. The dtype of scale and zero point is not stated in the code; FP16 is assumed.

**B. Long generation:** 32 streams x 2,048 tokens, per-stream NLL: the 6 published schemes, the v3 candidates K4/V8
4+60 / 4+124 and K8/V8 4+252, StreamingLLM FP16 4+28, KIVI-4 and KIVI-2 (R = 32).

**C. Reference decoders (NumPy, token by token, real packed arrays)** against the TF simulation: K4/V4 4+60 (as
published), K4/V8 4+124, K8/V8 4+252, StreamingLLM FP16 4+28, KIVI-4 R = 32. Also the packed bytes of every scheme for
every head count.

**D. MCU budget** (6 MiB, 320 KiB, 200 ms): for every scheme, ILP + refinement with the KV cache simulated inside every
calibration PPL. All with S = KL.

| Run | Storage model | k16 / k8 | LUT | Paths | Schemes |
|---|---|---|---|---|---|
| `repro` | runtime file | off | original gcc | A | the 9 of Step 6 |
| `rt_off` / `rt_on` | runtime file | off / on | zig cc | A / both | 9 + 9 R2 baselines |
| `wt_off` / `wt_on` | weights only (Step 2) | off / on | zig cc | A / both | the 5 published |
| `pubS_off` / `pubS_on` | weights only | off / on | re-timed gcc | A | the 5 published; **old S**, unchanged `step3_kv.py` |

- "Both paths" = the Step 2 v3 rule: refine from the k16 / k8 ILP (A) and from the refined no-cluster ILP (B); lower
  calibration PPL wins, tie -> A.
- Runtime file bytes with k16 / k8: index codes + float32 codebook as separate 64-byte-aligned blobs + one tensor
  descriptor, as Step 5 wrote them.
- **Selection:** lowest calibration PPL with KV among the bounded caches that fit (full-context K8/V8 only reported).
- Every final allocation is measured on calibration, the 512 windows, the 5,888 unseen windows (`step0_rest`) and
  `cstream`. **`cstream` is a diagnostic:** the same 256 calibration stories joined to one token stream and cut into
  256-token windows, i.e. the format of the held-out windows. It is never used for refinement or selection; it only
  shows which scheme a stream-shaped calibration set would pick.

**E. Joint vs sequential** for `repro`, `rt_off`, `rt_on`: weights -> cache (cache ignored, RAM free, then the best
fitting scheme) and cache -> weights (best scheme on FP32 weights that fits with all heads, then its allocation).

**CPU kernel `step3v3cpu`** runs first (no GPU quota): unit tests of every new piece. The GPU kernel starts with a smoke
test on 1M and stops if it fails.

## Checks (must hold before any claim is read)

| # | Check | Pass rule |
|---|---|---|
| K1a | Parts A, B = published `step3.json` (28 schemes x 3 models; 6 long schemes) | \|ΔPPL\| ≤ 1e-4 (long: ≤ 1e-3) |
| K1b | `repro` = the Step 6 KL run: 27 records, selection, sequential results | same allocations, \|ΔPPL\| ≤ 1e-4 |
| K1c | `pubS_*` = the recorded clustering re-solve (`step_3/results/clustering`): 30 records | same allocations, \|ΔPPL\| ≤ 1e-4 |
| K2 | Byte models: runtime file bytes = the files measured in Steps 5 and 6; `rt` option bytes = `runtime_size.py` without k16 / k8 | all equal |
| K3 | Codebooks: nearest-centroid indices = Step 0 `kmeans_1d` | 0 mismatches |
| K4 | Base PPL = `step1v3` | \|Δ\| ≤ 1e-4 |
| K5 | Every allocation within F, S and T; `rt` files ≤ 6 MiB | no violation |
| K6 | Unseen windows do not overlap the 512 | asserts pass |
| K7 | Every ILP solve proven optimal | no other status |
| K8 | Packed cache bytes = formula, for all schemes and head counts | all equal |
| K9 | Reference decoders = TF simulation | PPL within 0.005 and argmax agreement ≥ 0.995, every scheme and model |

## Claims under test (the v3 text)

Paired bootstrap over windows: 1,000 resamples, seed 0, percentile 95 % CI. Differences below 1e-4 between identical
allocations count as 0. "512" and "unseen" are both reported.

| # | Claim (v3 text) | Supported if | Otherwise |
|---|---|---|---|
| V1 | Cache format: keys per channel INT4 + 1/16 INT8 or all INT8, static MSE-clipped scales, pre-RoPE; values per token and head; 4 FP16 sinks + ring window | K8 and K9 pass | **corrected** |
| V2 | The design choices of V1 (no effect is claimed in the text) | descriptive: paired CIs for per-channel vs per-token, outlier channels, clip search, V8 vs V4, sinks vs none, K8/V8 vs FP32 | - |
| V3 | The exact byte model feeds the RAM constraint | K8 passes and the RAM of every allocation = activations + packed cache bytes | **corrected** |
| V4 | The scheme with the lowest calibration perplexity is selected | in `rt_off` and `rt_on`, for every model, the selected scheme is the best bounded scheme on held-out data, or its regret CI includes 0, on 512 **and** unseen | **corrected** with the regret |
| V5 | Joint and sequential selection reach the same or a better configuration (read as: a sequential order is never worse than joint) | seq − joint has no CI above 0 for either order, on either set, on any model, in `rt_off` and `rt_on` | **corrected** as measured |
| V6 | Re-solved with clustering: 1M and 3M unchanged; 8M same scheme, 5 k16 units, −0.016, CI excludes 0 | in the v3 setting (`rt_on` − `rt_off`): 1M and 3M identical allocation and scheme; 8M same scheme, exactly 5 k16 units, diff within 10 % of −0.016 and CI < 0 on the 512 windows | **corrected**; the source run is checked by K1c, and `wt` shows whether the 8M file fits 6 MiB |
| V7 | KIVI and StreamingLLM-only baselines (planned, R2) | descriptive: cost at equal KV bytes (FP32 weights), at the MCU budget and in long generation, with CIs | - |

## Not tested here

- **Any device.** No ESP32-S3 board; the MCU budget is a byte and latency budget. No Pi run. All quality is simulated.
- **A runtime file with clustered tensors at the MCU budget.** Its bytes are computed with the layout Step 5 wrote.
- **KIVI's kernels.** Only its quantization rules and cache schedule are simulated, on our models, at a 256-token
  context; KIVI was designed for long contexts.
- **fp16 group scales.** The runtime files use fp32 scales.

## Verdicts

Filled in on 2026-11-25 from Kaggle `step3v3` **v2** (outputs: `results/v3_run/`). The pass rules above were not changed after
the run started. Checks K1-K9 all pass; the independent audit found no errors. Full numbers:
`results/v3_run/STEP3_V3_RESULTS.md`.

| # | Verdict |
|---|---|
| V1 | **Supported.** Packed decoders = simulation for 15 of 15 (argmax >= 0.9961, PPL within 0.0015), bytes equal. |
| V2 | Descriptive. Per-channel keys, INT8 values and INT8 outliers help; the MSE clip search and the 4 sinks do not. |
| V3 | **Supported.** 495 allocations: RAM = activations + packed cache bytes. |
| V4 | **Corrected.** 8M `rt_off` picks K4/V4 4+124, 0.240 worse held-out than K4/V8 4+60 (calibration 4.0920 vs 4.0941). |
| V5 | **Corrected.** 1M / 3M identical. 8M: sequential 0.240 better without k16 / k8; with them cache-first is identical and weights-first 0.006 worse. |
| V6 | **Corrected.** 1M / 3M unchanged. 8M: 5 k16 units, but -0.0134 at the same scheme (text 0.016), and the selected scheme changes. The text's allocation is a 6,320,448 B file (over 6 MiB); the v3 one is 6,277,376 B (fits). |
| V7 | Descriptive. Ours is better on 3M and 8M; on 1M KIVI-4 is equal or slightly better (+0.006 on unseen). |
