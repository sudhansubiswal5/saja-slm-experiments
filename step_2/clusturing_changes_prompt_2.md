# Clustering changes, prompt 2: carry k-means weight clustering into Step 2

Copy everything below the line into a new session, or use it as the spec for this step.
This prompt covers **Step 2 only**. Steps 3 and later are decided after Step 2's results.
Prompt 1 (Step 1) is `../clusturing_changes_prompt_1.md`. The earlier combined draft is
`../CLUSTERING_CHANGE_PROMPT.md`; this prompt replaces its Step 2 part.

---

## Context

I am building **SAJA**: sensitivity-aware joint compression of decoder small language models for edge budgets,
in `C:\Users\sudha\Desktop\Llm_evaluation`. Every step has its own folder (`step_0/` … `step_6/`) with code, a
Kaggle notebook and a `results/` folder.

- **Base models:** self-trained Llama-style TinyStories models of 1.07M / 3.05M / 7.75M parameters (llama2.c
  `.bin` in `step_0/results/models/`).
- **Step 2:** `step_2/step2_allocate.py` and `step2_config.py`. Results are in `step_2/results/`, from the Kaggle
  notebook `step2` v2.
  - **Choice:** one option per layer, a multiple-choice knapsack solved as an exact ILP (OR-Tools + SCIP).
  - **Objective:** minimise the sum of the Step 1 scores S(l, o).
  - **Constraints:** storage ≤ F, activations + KV (+ weights in RAM) ≤ S, and the sum of per-layer LUT latencies
    ≤ T.
  - **Then** a greedy refinement on calibration PPL. The PPL is reported on Step 1's 512 held-out windows.
  - **Option space per layer:** (attention w32/8/4/3 × heads kept) × (MLP w32/8/4/3 × full or SVD rank r), or
    block drop; head w32/8/4/3.
  - **Scenarios:** device budgets (`rpi3bplus` kv8, `esp32s3` kv8 / kv4) and sweeps F30 / F20 / F15 / F12 /
    F20_T25.

### Clustering so far

**Step 0** (`step_0/step0_cluster.py`; `step_0/CLUSTERING_EXPERIMENTS.md`; `step_0/results/clustering/`). The
format is one float32 codebook of k values per matrix (k16 / k8), converged k-means. Whole-model results:
- **k16 vs INT4:** k16 has higher PPL than INT4 g32 (+0.08 to +0.13, CIs > 0) at 4.02–4.04 bits/weight, against
  4.52 for INT4 with fp16 scales.
- **k8 vs INT3:** k8 beats INT3 on 1M and 3M but loses on 8M (6.14 vs 5.58), at 3.02–3.04 bits/weight against 3.52
  for INT3 with fp16 scales.
- **Speed:** the lookup matvec is not faster than a well-compiled INT4 kernel. The gcc build favours it, zig cc does
  not.

**Step 1** (`step_1/results/clustering/STEP1_CLUSTER_RESULTS.md`, notebook `step1cluster` v2). Single options, one
(layer, component) at a time:
- **k16 vs w4:** k16 is never better than w4.
  - Attention and head: worse (+0.003 to +0.061 PPL, CIs > 0).
  - MLP: within ≤ 0.005 PPL (3M CI includes 0).
- **k8 vs w3:**
  - **MLP and head:** k8 beats w3 on all 3 models (CIs < 0).
  - **Attention:** k8 beats w3 only on 1M and loses on 3M and 8M.
  - **Outlier:** 8M layer-0 MLP under k8 (+0.073 vs +0.027).
- **Scores:**
  - S predicts the dPPL of the cluster rows with ρ 0.994 / 0.979 / 0.965.
  - KL is slightly higher (0.996 / 0.998 / 0.980), but the difference isn't resolved on these rows.
- **Not tested:** clustering in several layers at once. Step 0's 8M whole-model k8 loss is not explained by any
  single option.

### Inputs that already exist

| What | Where |
|---|---|
| Cluster rows S / KL / Hessian / dPPL | `step_1/results/clustering/sensitivity_table_cluster.csv` (also per model) |
| The exact codebooks used in Step 1 | `step_1/results/clustering/<model>/codebooks.npz` (keys `k16/wq.0`, `k8/tok_embeddings`, …) |
| KL of the published rows | `step_6/results/proxies/<model>/proxies.csv` (Step 6 part A) |
| Clustered latency rows | `step_0/results/latency_lut/lut_<device>_per_layer.csv`: `wk{k}_kv{kv}_heads{H}` (attn, all heads only), `wk{k}_full` (mlp, no SVD), head `wk{k}` |
| Clustered storage | `step_0/step0_budget_check.py::clustered_bytes(cfg, k)`: log2(k)-bit index per weight + one float32 codebook of k values per matrix |

## Goal (Step 2 only)

Add `k16` / `k8` to the Step 2 option space for attention, MLP and the head. Then find out, with evidence:
- whether the allocator chooses them, where, and under which budgets;
- whether allocations with clustering reach a lower held-out PPL than without, at the same budget;
- whether the additive objective still holds when cluster options are combined across layers.

Do **not** change Step 3 or later. I will decide on that from these results.

## Rules I want followed

- **Write first, then implement:** start with `step_2/STEP2_CLUSTER_PLAN.md` (the changes, the experiments, and the
  claims with pass rules). Only then change code.
- **Experiment, then claim:**
  - State no result without a measurement behind it.
  - Use paired bootstrap 95 % CIs over the 512 evaluation windows for PPL differences (as in Step 1 clustering).
  - Write "supported / corrected / rejected" verdicts next to each claim.
- **Kaggle only for TensorFlow work:**
  - Name the notebook `step2cluster`, with essential imports only.
  - Use the Kaggle CLI as before:
    - code datasets `step-2-code` / `step-1-code` / `step-0-code`;
    - earlier notebook outputs as `kernel_sources`: `sudhansubiswal5/step-0`, `sudhansubiswal5/step1`,
      `sudhansubiswal5/step1cluster`, `sudhansubiswal5/step2`.
  - Locally: syntax checks and checks that need no NumPy/TF. This PC has no NumPy.
- **No Raspberry Pi runs.** Latency is the LUT sum only; always name the compiler.
- **Log everything** in `step_2/STEP2_LOG.md`: decisions, commands, dead ends, results.
- **Do not overwrite the published Step 2 results.** New outputs go to `step_2/results/clustering/`.

## Step 2 changes

1. **`step2_config.py`:**
   - `CLUSTER_KS = (16, 8)`, `CLUSTER_OUT = OUT / "clustering"`, and a switch `USE_CLUSTER` (default off, so
     the published run is reproducible).
   - `SCALE_BYTES` must become settable from the command line (4 = published, 2 = float16 scales).
2. **Scores (`load_scores`):** merge the published Step 1 table with the cluster table.
   - Key `(layer, component, "k16" / "k8")`.
   - Scores: `out_err` (S, as published); a `--score kl` variant takes KL for every row (Step 6 proxies for the
     published rows + `kl` of the cluster rows).
   - Check that every key the option space needs exists.
3. **Option space (`build_groups`):**
   - **attention:** add `ak16` / `ak8`, all heads only. The LUT has no clustered rows with fewer heads.
   - **MLP:** add `mk16` / `mk8`, full rank only. The LUT has no clustered SVD rows.
   - **head:** add `k16` / `k8`.
   - Say in the report that clustering is not combined with head pruning or SVD in this round.
   - **Storage:** a clustered matrix costs `n · log2(k) / 8` bytes plus `4k` bytes for its codebook.
     - Add an assert: the whole model with every matrix clustered must equal Step 0's
       `clustered_bytes(cfg, k)` exactly.
     - Add a second assert: the existing w-options are unchanged, i.e. the published uniform INT8 / INT4 / INT3
       storage is reproduced.
   - **Latency:** the matching LUT rows.
   - `prune_dominated` stays as it is.
4. **Evaluator:** apply a clustered matrix as `cb[idx]`.
   - Load the codebooks from `step_1/results/clustering/<model>/codebooks.npz`. These are the exact codebooks behind
     the Step 1 scores.
   - Assign each weight by nearest centroid.
   - Check that this equals `step0_cluster.kmeans_1d(w, k, 1000)` for at least one matrix per model.
5. **Per-window NLL:** make the held-out evaluation keep the per-window NLL (as Step 1 now does) and save it per
   (scenario, method) for the paired bootstrap.
6. **Uniform baselines:** add uniform `k16` and uniform `k8` (every matrix clustered) next to the uniform INT8 /
   INT4 / INT3 baselines.
7. **Latency fairness:**
   - The published `kaggle_cpu` LUT was built with gcc, which favours the lookup kernels.
   - Add `--compiler` to `step0_build_lut.py`, rebuild the Kaggle CPU per-layer LUT with zig cc (`pip install
     ziglang`; CPU notebook), and run the latency-constrained scenarios (F20_T25 and the device scenarios) with both
     LUTs.
   - The storage-only sweeps do not depend on the LUT.
8. **Note: the LUT changed after the published Step 2.** It was re-timed during the clustering work; for example,
   8M L0 `mlp w4_full` went from 638.9 to 650.6 µs. The control is therefore **"without clustering" on the same LUT
   and settings**, not the published numbers.

## Experiments and claims to test

Run every scenario of the published Step 2, for all 3 models, with ILP + refinement exactly as published, in these
configurations:

| Run | Clustering | Scales | LUT | Score |
|---|---|---|---|---|
| R0 control | off | fp32 | current gcc | S |
| R1 | on | fp32 | current gcc | S |
| R2 | off / on | **fp16** | current gcc | S |
| R3 | off / on | fp32 | **zig cc** (latency scenarios only) | S |
| R4 | off / on | fp32 | current gcc | **KL** |

**Checks (before any claim):**

| # | Check | Pass rule |
|---|---|---|
| K1 | R0 reproduces the published Step 2 on the storage-only sweeps (F30 / F20 / F15 / F12) | same allocation and same held-out PPL (\|Δ\| ≤ 1e-4) |
| K2 | Storage asserts | whole-model clustered = `clustered_bytes()`; uniform INT8 / 4 / 3 storage = published |
| K3 | Codebooks | nearest-centroid assignment with the Step 1 codebooks = `kmeans_1d` for one matrix per model |
| K4 | Uniform k16 / k8 vs uniform INT4 / INT3 on the Step 1 windows | sign agrees with Step 0's whole-model result; report the PPL with CIs |
| K5 | Every allocation meets its budgets | storage, RAM and latency within F, S and T |

**Claims:**

| # | Claim (expectation from Steps 0–1) | Experiment | Supported if | Otherwise |
|---|---|---|---|---|
| C1 | Clustering lowers the held-out PPL at tight storage budgets (F15, F12, ESP32-S3) | R1 vs R0 per scenario: paired bootstrap CI of PPL(R1) − PPL(R0) | CI < 0 at F15 and F12 on all 3 models | **Corrected** if only some models or budgets; **rejected** if CI ≥ 0 everywhere |
| C2 | Where chosen: mostly `mk8` / head `k8`, rarely attention clustering (Step 1: k8 beats w3 only in the MLP / head on 3M / 8M) | Count chosen options per component and model, R1 | Most clustered choices are MLP or head | **Corrected** with the measured counts |
| C3 | The additive objective holds for cluster options across layers | Spearman ρ between summed S and measured calibration PPL over ≥ 30 feasible allocations with clustering (ILP K-best + random), next to the same for allocations without clustering (Step 6 part B style); also the refinement's α corrections on clustered layers | ρ ≥ 0.8 and not lower than without clustering by more than the bootstrap CI | **Corrected** / **rejected** with the numbers |
| C4 | C1 still holds with fp16 scales (fair storage: INT3 3.52 vs k8 3.03 bits/weight) | R2: CI of PPL(on) − PPL(off) | Same verdict as C1 | **Corrected:** state which budgets lose the gain |
| C5 | Latency-constrained results don't depend on the LUT compiler | R3 vs R1: choices and PPL at F20_T25 and the device scenarios | Same allocation class and PPL within CI | **Corrected:** report the zig cc numbers as the main ones |
| C6 | The result holds with the KL score | R4 vs R1 | Same verdict as C1 | **Corrected** with the differences |

## Report

Write `step_2/results/clustering/STEP2_CLUSTER_RESULTS.md` with:
- per scenario and model: storage, RAM, LUT latency (with the compiler), held-out PPL with CI, and the PPL difference
  with / without clustering with its CI;
- which layers and components got `k16` / `k8` (a table of choices);
- uniform k16 / k8 vs INT4 / INT3 (K4);
- the additivity result (C3) and the refinement's corrections;
- every claim with its verdict, and every number traceable to a results file.

## Done when

- [ ] `step_2/STEP2_CLUSTER_PLAN.md` written before any code change.
- [ ] K1–K5 pass, or a failed check is reported and the run stopped.
- [ ] R0–R4 done for all 3 models and every scenario (R3: the latency scenarios only).
- [ ] Every claim in the report has a verdict, and every number is traceable to a results file.
- [ ] Nothing published in `step_2/results/` is overwritten; `STEP2_LOG.md` is complete.
- [ ] A short closing summary for me:
  - whether clustering improves the allocation, at which budgets, and by how much (with CIs);
  - which components the ILP gives clustering to;
  - whether the additive objective still holds;
  - how robust the result is to fp16 scales, the LUT compiler and the KL score;
  - what is still untested;
  - your recommendation on whether to carry clustering into Step 3 / Step 4 (assembly needs a clustered format
    in the `.saja` runtime file).
