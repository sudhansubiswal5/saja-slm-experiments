# Step 2 + clustering: plan (written before any code change)

Spec: `clusturing_changes_prompt_2.md`. Log: `STEP2_LOG.md`. Results will go to `results/clustering/` only. Nothing
in the published `results/` is overwritten.

## What exists (read 2026-11-12)

- **Step 2 code** `step2_allocate.py` / `step2_config.py` is unchanged since the published run (Kaggle `step2` v2).
  Step 6 imports it (`load_scores`, `build_groups`, `Problem`, `solve_ilp`, `refine`, `Evaluator`, `kv_bytes`, …),
  so every change keeps the old signatures and the old behaviour when clustering is off.
- **Cluster scores:** `step_1/results/clustering/sensitivity_table_cluster.csv` (S = `out_err`, `kl`, `dppl`,
  4L + 2 rows per model).
- **Codebooks:** `step_1/results/clustering/<model>/codebooks.npz`, keys `k16/wq.0`, `k8/tok_embeddings`, …
  These are the converged Step 0 `kmeans_1d` codebooks (Step 1 check K5: max |Δ| = 0).
- **KL of the published rows:** `step_6/results/proxies/<model>/proxies.csv`, column `kl`.
- **LUT:** `step_0/results/latency_lut/lut_kaggle_cpu_per_layer.csv`, gcc -O3 -march=native, 420 kernels, re-timed in
  `step0cluster`. Clustered rows exist only for all heads (`wk{k}_kv{kv}_heads{H}`), full MLP (`wk{k}_full`) and the
  head (`wk{k}`).
  - This file is newer than the one in the Kaggle "step 0" output, so the local file is uploaded with `step-2-code`.
- **Storage model:** `step_0/step0_budget_check.py::clustered_bytes(cfg, k)`.

## Code changes

1. **`step2_config.py`:**
   - `CLUSTER_KS = (16, 8)` and `CLUSTER_OUT = OUT / "clustering"`.
   - `USE_CLUSTER = False`, so the published run is unchanged.
   - `SCALE_BYTES` settable (`--scale-bytes`, 4 = published, 2 = float16).
   - `SCORE = "out_err"` (`--score kl`).
   - Extra LUT folder (`STEP2_LUT_DIR`) searched before the Step 0 one.
   - Step 1 cluster folder and Step 6 proxies folder as environment variables.
2. **`load_scores(name, cluster=False, score="out_err")`:** returns `(S, order)` as before.
   - With `cluster`, the keys `(l, comp, "k16"/"k8")` are merged in.
   - With `score="kl"`, every value comes from KL: Step 6 proxies for the published rows, `kl` for the cluster rows.
   - Asserts that every key the option space needs exists.
3. **`build_groups(..., cluster=False)`:** adds clustered options.
   - **Attention:** `ak16` / `ak8`, all H heads only.
   - **MLP:** `mk16` / `mk8`, full rank only.
   - **Head:** `k16` / `k8`.
   - **Names:**
     - `ak16h8_m4`: attention k16 with 8 heads, MLP INT4.
     - `a8h8_mk8`: attention INT8 with 8 heads, MLP k8.
     - `k16`: the head.
     - Published names are unchanged.
   - **Storage:** a clustered matrix costs `n·log2(k)/8 + 4k` bytes (one float32 codebook per matrix).
   - **Latency:** the matching LUT rows. `prune_dominated` is unchanged.
   - **Asserts:**
     - an all-clustered model = `clustered_bytes(cfg, k)`;
     - uniform INT8/4/3 = Step 0 `storage_bytes(cfg, b)` (= published) with 4-byte scales, or
       `storage_bytes − mats/32·2` with 2-byte scales (Step 0 `size_bytes` int4h/int3h rule).
4. **`Evaluator`:** a clustered matrix is applied as `cb[idx]`.
   - `cb` is the Step 1 codebook; `idx` is the nearest centroid (`searchsorted` on the midpoints, the same rule as
     the last step of `kmeans_1d`).
   - Check K3: equal to `kmeans_1d(w, k, 1000)` for one matrix per model.
5. **Per-window NLL:** the held-out evaluation also keeps the per-window mean NLL.
   - PPL = exp(sum / tokens), as before.
   - The NLL is saved per (run, scenario, method) in `window_nll.npz`.
6. **Uniform baselines:**
   - `uniform`: the published rule (best feasible of FP32 / INT8 / INT4 / INT3), unchanged.
   - `uniform_cluster`: best feasible of k16 / k8, when clustering is on.
   - **K4:** every uniform format (FP32, w8, w4, w3, k16, k8) is evaluated once per model on the 512 windows.
7. **`step0_build_lut.py --compiler {auto,gcc,zig}` and `--out-dir`:**
   - The notebook builds the zig cc LUT (`kaggle_cpu_zig`), plus a gcc rebuild in the same session
     (`kaggle_cpu_gcc_rerun`) as a control for machine drift.
   - **Deviation from the spec ("CPU notebook"):** both LUTs are built in the `step2cluster` notebook on its CPU,
     before any GPU job starts.
     - Reason: the published gcc LUT was built the same way, in a T4 notebook (`step0cluster`), and building both
       compilers in one session separates the compiler from the machine.
     - The CPU model is recorded in each meta file.
8. **Runs:** `step2_allocate.py --run R1 --cluster --scale-bytes 4 --lut-device kaggle_cpu --score out_err`.
   - Results go to `results/clustering/<run>/<model>/<scenario>.json` plus `window_nll.npz`.
   - The scenarios, ILP, refinement and selection data are exactly the published ones.
9. **`--additivity`** (C3) and **`--cluster-report`:** described below.

## Runs

| Run | Clustering | Scales | LUT (compiler) | Score | Scenarios |
|---|---|---|---|---|---|
| R0 | off | 4 B | `kaggle_cpu` (gcc, current file) | S | all 8 |
| R1 | on | 4 B | `kaggle_cpu` (gcc) | S | all 8 |
| R2off / R2on | off / on | **2 B** | `kaggle_cpu` (gcc) | S | all 8 |
| R3off / R3on | off / on | 4 B | **`kaggle_cpu_zig`** (zig cc) | S | latency scenarios: F20_T25, rpi3bplus_kv8, esp32s3_kv8, esp32s3_kv4 |
| R4off / R4on | off / on | 4 B | `kaggle_cpu` (gcc) | **KL** | all 8 |

- **Reported method:** `ilp_refined` (ILP + refinement exactly as published). `ilp` is reported next to it.
- **T in F20_T25** is 25 % of the dense FP32 latency of the LUT in use, so under zig cc it is a different number of
  ms. This is reported.
- **Bootstrap:** 1,000 resamples of the 512 held-out windows, one index set per model (seed 0), paired across runs.
  This is the Step 1 clustering rule.

## Checks (before any claim)

| # | Check | Pass rule |
|---|---|---|
| K1 | R0 vs published Step 2, storage-only sweeps F30/F20/F15/F12 | same `ilp_refined` allocation and \|ΔPPL\| ≤ 1e-4 (ILP allocation also compared) |
| K2 | storage asserts (code) + uniform storage vs the published JSON | asserts pass; uniform INT8/4/3 bytes = published |
| K3 | nearest-centroid with the Step 1 codebook = `kmeans_1d(w, k, 1000)` | identical indices, one matrix per model per k |
| K4 | uniform k16 / k8 vs uniform w4 / w3 (512 windows) | sign agrees with Step 0: k16 worse than INT4 on all three models; k8 better than INT3 on 1M / 3M, worse on 8M |
| K5 | every reported allocation meets F, S, T | `feasible` true for every `ilp` / `ilp_refined` / uniform record |

If K1–K3 fail, the run is stopped and reported. K4 and K5 are reported either way.

## Claims and pass rules

| # | Claim | Experiment | Supported if | Otherwise |
|---|---|---|---|---|
| C1 | Clustering lowers held-out PPL at tight storage budgets (F15, F12, ESP32-S3) | R1 vs R0, `ilp_refined`, paired CI of PPL(R1) − PPL(R0) per scenario | CI < 0 at F15 and F12 on all 3 models | corrected if only some models / budgets; rejected if CI ≥ 0 (no CI < 0) everywhere |
| C2 | The ILP chooses mostly `mk8` / head `k8`, rarely attention clustering | R1 `ilp_refined`, all scenarios: count clustered units per component and k | more than half of the clustered units are MLP or head | corrected with the counts |
| C3 | The additive objective holds for cluster options across layers | **`--additivity`** (below) | ρ_on ≥ 0.8 and ρ_on − ρ_off not below the lower CI bound of 0 (CI of the difference includes 0 or is > 0) | corrected / rejected with the numbers |
| C4 | C1 holds with float16 scales | R2on vs R2off, same test as C1 | same verdict as C1 | corrected: which budgets lose the gain |
| C5 | Latency-constrained results do not depend on the LUT compiler | R3on vs R1 (and R3off vs R0) at the 4 latency scenarios | same set of clustered units and CI of PPL(R3on) − PPL(R1) includes 0 | corrected; the zig cc numbers become the main ones |
| C6 | C1 holds with the KL score | R4on vs R4off, same test as C1 | same verdict as C1 | corrected with the differences |

### C3 additivity experiment (`--additivity`, Step 6 part B style)

- **Allocation pools**, one per setting (off = R0 option space, on = R1 option space), per model:
  - **ILP:** the 10 best allocations under S (no-good cuts) at each of F20, F15 and F12, giving 30.
  - **Random:** 30 allocations that meet F30.
    - Each layer draws a random option from its unpruned group.
    - In the "on" pool, each layer draws from its clustered options with probability 0.5, so clustering is combined
      across several layers.
- **Measure:** calibration PPL (256 stories, the refinement's selection data). For each allocation the sum of S is
  also recorded, along with the number of clustered units.
- **Statistics:**
  - Spearman ρ(sum S, PPL) per pool, and for the subset of "on" allocations with ≥ 2 clustered units.
  - CI of ρ_on − ρ_off: 1,000 bootstrap resamples of the allocations, resampled independently per pool.
  - The refinement's α corrections in R1, on layers whose option is clustered vs not.

## Not tested in this round

- Clustering combined with head pruning or SVD (no LUT rows; Step 1 did not score it).
- Fine-tuning of codebooks.
- On-device latency (no Pi). Latency is a sum of LUT kernels, and the compiler is always named.
- KV quality (as in the published Step 2).
- Steps 3+ are not changed.
