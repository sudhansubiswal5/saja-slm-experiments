# Step 0 addition: k-means weight clustering for the weight matrices

Status: design written 2026-11-12, then implemented and run the same day (results in `results/STEP0_RESULTS.md`). Results go to `results/clustering/`. Every action is
logged in `STEP0_LOG.md`.

## Goal

Make the weight matrices smaller, and the matrix-vector products cheaper, by replacing each weight with an index into
a small table of shared values (a codebook). Step 0 then has to answer three questions for every base model:

1. **Size:** how many bytes does a clustered model need?
2. **Speed:** is a clustered matvec faster than the existing FP32 / INT8 / INT4 / INT3 kernels?
3. **Quality:** how much held-out perplexity does clustering cost, compared with uniform INT4 / INT3 at a similar size?

## Method

**What is clustered**
- Every 2-D weight: the tied embedding / classifier, and per layer Wq, Wk, Wv, Wo, W1, W2, W3.
- Norm scales stay FP32.

**Codebook**
- One codebook per matrix, k ∈ {16, 8}.
  - k = 16 → 4-bit indices, k = 8 → 3-bit indices.
  - The codebook is k float32 values.
- A codebook per row was rejected: the 8M model would grow to 5.32 MiB.

**Algorithm**
- 1-D k-means (Lloyd's algorithm), minimising squared weight error.
- Initialisation:
  - quantile seeding (the k centroids start at evenly spaced quantiles of the weights)
  - 100 iterations, or until the centroids move less than 1e-7
- Assignment is exact in 1-D: sort the centroids, then `searchsorted` on the midpoints between them.

**Uniform baselines, evaluated the same way**
- INT8 / INT4 / INT3, symmetric, group size 32, one scale per group (as in `lut_bench.c` / llama2.c `runq.c`).
- Weights are rounded to the level grid and scaled back (fake-quantised), so all methods run through the same
  TensorFlow model.

**Quality**
- Held-out loss and perplexity on the exact Step 0 validation windows: 6,400 windows × 256 tokens from `val.bin`.
- Also the top-1 agreement with the FP32 model on the same windows.
- Runs on Kaggle (GPU), reading the trained `.bin` files from the "step 0" notebook output.

**Size**

- **Exact bytes for a clustered file:** 28 B header + index bits + codebooks (k × 4 B per matrix) + FP32 norms.
- **Uniform formats:** the Step 0 storage model, with 1 FP32 scale per 32 weights.

| MiB | INT4 g32 | INT3 g32 | k = 16 | k = 8 |
|---|---|---|---|---|
| 1M | 0.64 | 0.51 | 0.51 | 0.39 |
| 3M | 1.83 | 1.46 | 1.47 | 1.10 |
| 8M | 4.64 | 3.71 | 3.72 | 2.79 |

**Speed:** three new decode kernels in `lut_bench.c`, timed like the existing ones (median of 7 repeats of ≥ 10 ms).

| Kernel | Idea | Work per call (K inputs, N outputs) |
|---|---|---|
| `cmatvec` | Unpack each index, look up its centroid, multiply-add in float | N·K lookups + N·K MACs |
| `lmatvec` | First build a table T[i][c] = x_i · C[c], then each row only looks up and adds | K·k multiplies + N·K lookups/adds |
| `lmatvec2` | k = 16 only: one table entry per *byte* (two 4-bit indices), T2[p][byte] = x_2p·C[lo] + x_2p+1·C[hi] | K/2·256 adds + N·K/2 lookups/adds |

- `lmatvec2` halves the per-row work, the idea used by lookup-table GEMM kernels (LUT-GEMM in the literature review).
- The table must be rebuilt for every new input vector. It only pays off when N is large compared with the table.
- Expected best case: the classifier (2,048 rows) and the MLP W1/W3 (704 rows in 8M).

**Option names**
- In the latency LUT and the budget check: `wk16` and `wk8`.
- Each clustered option uses the fastest of its measured kernels, and that choice is recorded.

## Files to change

| File | Change |
|---|---|
| `lut_bench.c` | Add `cmatvec`, `lmatvec`, `lmatvec2` and `cembed` (embedding row from a codebook) |
| `step0_config.py` | `CLUSTER_KS = (16, 8)`; clustering output folder |
| `step0_build_lut.py` | Profile the clustered kernels for every base matvec shape; add per-layer options `wk16` / `wk8` (full heads, no SVD) |
| `step0_budget_check.py` | Clustered storage model; clustered rows in `budget_check.csv/.md` |
| `step0_cluster.py` (new) | k-means + uniform fake-quant baselines → held-out PPL, top-1 agreement, bytes → `results/clustering/` |
| `step0cluster.ipynb` (new) | Kaggle notebook "step0cluster": inputs = `step-0-code` dataset + "step 0" notebook output |

## Limits, stated up front

- **Latency:** x86 CPUs only — the Kaggle CPU and this PC. No Raspberry Pi runs (user decision, 2026-11-12).
  The kernels are plain C (scalar), like the existing ones; NEON table instructions are not used.
- **Quality:** simulated by dequantising the clustered weights to float in TensorFlow. There is no clustered file
  format or runtime yet.
- **No retraining:** neither clustering-aware nor quantisation-aware fine-tuning. These are post-training numbers.
- **Later steps:** Steps 1–6 do not use the new option until they are extended.
