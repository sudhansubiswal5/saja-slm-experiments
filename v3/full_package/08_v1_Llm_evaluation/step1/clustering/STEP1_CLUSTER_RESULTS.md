# Step 1 - clustering options: results

**Run:** Kaggle notebook **step1cluster**, version 2 (T4 ×2; GPU 0: 8M, GPU 1: 1M then 3M), 2026-11-12. Version 1
failed on a bookkeeping bug; see `../../STEP1_LOG.md`.

**Plan, checks and pass rules:** `../../STEP1_CLUSTER_PLAN.md`.

**Sources:** every number here comes from a file in this folder.
- `STEP1_CLUSTER_REPORT.md` (generated)
- `component_means.csv`, `bootstrap_pairs.csv`, `layer_rank.csv`, `spearman_cluster.csv`, `verdicts.json`
- `<model>/summary.json`, `<model>/kmeans.csv`

## Setup

- **New options:** `k16` / `k8` = one float32 k-means codebook per weight matrix, from Step 0's `kmeans_1d` run to
  convergence. Each option is applied alone to one layer's attention (Wq Wk Wv Wo), one layer's MLP (W1 W2 W3), or
  the tied embedding / head. That is 18 / 26 / 38 new rows for 1M / 3M / 8M.
- **Measurements:** the same as the published rows: forward scores on 256 calibration stories, the Hessian score
  from the published Hutchinson traces, and the true dPPL on the published 512 × 256 held-out windows. KL(logits)
  is added, using Step 6's formula.
- **Paired references:** `w4` / `w3` were re-measured on the same windows, so that each one has per-window NLL for
  the paired bootstrap (1,000 resamples).
- **Untouched:** every published file in `results/`.
- **Plan correction:** `STEP1_CLUSTER_PLAN.md` said "4L + 4 = 20 / 28 / 40 rows". The correct count is 4L + 2
  (2 options × attn / mlp per layer, plus 2 head rows).

## Checks: all pass on all three models

| Check | 1M | 3M | 8M |
|---|---|---|---|
| K1 base PPL vs published (stop if \|Δ\| > 1e-4) | 5.575332 vs 5.575331 (8.3e-8) | 4.197334 (0.0) | 3.563891 (0.0) |
| K2 re-measured w4 / w3: max \|ΔdPPL\| vs published | 2.6e-7 | 6.4e-8 | 1.1e-7 |
| K2 same rows: rel. S diff / rel. Hessian-score diff | 0 / 2e-16 | 0 / 2e-16 | 0 / 2e-16 |
| K3 re-run Hutchinson traces: max rel. diff | 5.5e-8 | 3.3e-7 | 2.5e-7 |
| K4 k-means converged (cap 1,000) | 58 / 58, max 292 iters | 86 / 86, max 420 | 128 / 128, max 507 |
| K5 codebooks = Step 0 `k16x` / `k8x` (max \|Δ\|) | 0.0 (58) | 0.0 (86) | 0.0 (128) |
| K6 every new row finite | yes | yes | yes |

Mean relative weight error (8M): k16 0.104 and k8 0.196, from `kmeans.csv`.

## 1. How sensitive is each component to clustering, compared with w4 / w3?

The table gives the mean dPPL over layers (head: one row), with the paired 95 % CI of the difference
(`component_means.csv`).

| Model | Component | k16 | w4 | **k16 − w4** | k8 | w3 | **k8 − w3** |
|---|---|---|---|---|---|---|---|
| 1M | attn | +0.048 | +0.041 | **+0.008** [+0.005, +0.011] | +0.199 | +0.247 | **−0.048** [−0.055, −0.041] |
| 1M | mlp | +0.073 | +0.068 | **+0.005** [+0.001, +0.009] | +0.281 | +0.444 | **−0.162** [−0.172, −0.153] |
| 1M | head | +0.265 | +0.205 | **+0.061** [+0.048, +0.074] | +1.079 | +1.254 | **−0.175** [−0.211, −0.138] |
| 3M | attn | +0.021 | +0.014 | **+0.006** [+0.005, +0.008] | +0.095 | +0.076 | **+0.019** [+0.016, +0.022] |
| 3M | mlp | +0.023 | +0.022 | **+0.001** [−0.001, +0.003] | +0.091 | +0.129 | **−0.038** [−0.041, −0.035] |
| 3M | head | +0.096 | +0.078 | **+0.018** [+0.011, +0.026] | +0.347 | +0.446 | **−0.099** [−0.116, −0.083] |
| 8M | attn | +0.008 | +0.005 | **+0.003** [+0.003, +0.004] | +0.040 | +0.030 | **+0.011** [+0.009, +0.012] |
| 8M | mlp | +0.009 | +0.008 | **+0.001** [+0.001, +0.002] | +0.039 | +0.046 | **−0.007** [−0.009, −0.006] |
| 8M | head | +0.049 | +0.035 | **+0.014** [+0.010, +0.019] | +0.166 | +0.207 | **−0.041** [−0.050, −0.031] |

- **k16 is never better than w4.** No single layer has a k16 − w4 CI below 0 (`bootstrap_pairs.csv`).
  - Attention and head: the gap is clear. k16 costs 19–66 % more dPPL than w4.
  - MLP: the gap is at most +0.005 PPL, and for 3M the CI includes 0.
- **k8 beats w3 in the MLP and the head on every model, with every CI below 0.**
  - **Attention:** k8 beats w3 only on 1M. On 3M and 8M it is worse.
- **The MLP tolerates clustering best.** Per layer, k16 − w4 in the MLP has a CI that includes 0 in 3/4, 5/6
  and 6/9 layers (1M / 3M / 8M). In attention it does so only in 1/4, 1/6 and 3/9 layers. For k8 − w3, the MLP
  CI is below 0 in 4/4, 6/6 and 6/9 layers (`bootstrap_pairs.csv`).
- **The tied head is the most sensitive single unit** under every option, on every model.

### Most and least sensitive layers (dPPL of the single option, `verdicts.json`)

| Model | attn k16 | attn k8 | mlp k16 | mlp k8 |
|---|---|---|---|---|
| 1M | most L3 (+0.063), least L0 (+0.029) | most L3 (+0.233), least L0 (+0.143) | most L3 (+0.078), least L1 (+0.070) | most L0 (+0.296), least L1 (+0.262) |
| 3M | most L5 (+0.027), least L4 (+0.014) | most L2 (+0.154), least L0 (+0.063) | most L5 (+0.028), least L1 (+0.016) | most L5 (+0.113), least L1 (+0.069) |
| 8M | most L4 (+0.014), least L0 (+0.003) | most L3 (+0.074), least L0 (+0.014) | most L8 (+0.012), least L1 (+0.007) | most **L0 (+0.073)**, least L1 (+0.024) |

- **First-layer attention is the least sensitive** to clustering on 1M and 8M.
- **8M layer-0 MLP under k8** is an outlier: +0.073, against +0.027 for w3 (k8 − w3 = +0.046 [+0.041, +0.051]).
  It is the only MLP unit where k8 clearly loses.
- **Layer 1 MLP is the least sensitive MLP** in every model and option.

## 2. Do the existing scores predict the dPPL of the new options?

Spearman ρ against the true dPPL (`spearman_cluster.csv`). "All rows" means published rows plus new rows: 85 /
155 / 266 rows.

| Score | new rows 1M / 3M / 8M | all rows 1M / 3M / 8M |
|---|---|---|
| **S = out_err** | **0.994 / 0.979 / 0.965** | **0.990 / 0.989 / 0.976** |
| KL(logits) | 0.996 / 0.998 / 0.980 | 0.998 / 0.997 / 0.996 |
| Hessian score | 0.969 / 0.920 / 0.886 | 0.973 / 0.951 / 0.933 |
| block_influence | 0.913 / 0.887 / 0.935 | 0.967 / 0.973 / 0.958 |
| out_err_local | 0.839 / 0.802 / 0.892 | 0.961 / 0.967 / 0.954 |
| saliency | 0.942 / 0.806 / 0.634 | 0.883 / 0.838 / 0.811 |

- **S against the Hessian score, new rows:** 0.975 / 0.937 / 0.923.
- **KL − S on the new rows:** +0.002 [0.000, +0.031], +0.019 [−0.001, +0.076] and +0.015 [−0.005, +0.052] for
  1M / 3M / 8M (row bootstrap, 1,000 resamples).
- S and KL rank the cluster options as well as they rank the published options. Adding the new rows does not lower
  the published ρ (0.988 / 0.987 / 0.979).
- **Saliency is the weak score for clustering on 8M** (0.634).

## Claims and verdicts

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| C1 | k16 hurts more than w4 | **Corrected** | Attention and head: k16 − w4 > 0 on all models (CIs > 0). MLP: > 0 on 1M and 8M, but the difference is ≤ 0.005 PPL; on 3M the CI includes 0 (+0.001 [−0.001, +0.003]). Restated: *k16 is never better than w4. It is clearly worse in attention and the head, and within ≤ 0.005 PPL in the MLP.* |
| C2 | k8 hurts less than w3 on 1M / 3M and more on 8M (Step 0 whole-model pattern) | **Corrected** | The pattern runs by component, not by model. k8 beats w3 in the **MLP and the head on all 3 models** (all CIs < 0). In **attention**, k8 beats w3 only on 1M and loses on 3M and 8M. Step 0's whole-model loss on 8M is not visible in any single MLP or head option. Explaining it (attention, plus errors combining across layers) needs a multi-layer test, which is not done here. |
| C3 | The same layers are most sensitive under clustering as under quantization | **Corrected** | ρ over all (layer, component) units: k16 vs w4 0.883 / 0.786 / 0.639; k8 vs w3 0.933 / 0.538 / 0.516. Only 1M passes 0.8. The most sensitive unit is the same in every case (the head). Within a component, the layer orders differ: many layers lie within each other's CIs, and the 8M L0 MLP behaves differently under k8. |
| C4 | S predicts dPPL of the cluster options (ρ > 0.8) | **Supported** | New rows 0.994 / 0.979 / 0.965; all rows 0.990 / 0.989 / 0.976 |
| C5 | KL predicts dPPL better than S, also for cluster rows | **Corrected** | KL ≥ S on every model (new rows: +0.002 / +0.019 / +0.015; all rows: 0.998 / 0.997 / 0.996 vs 0.990 / 0.989 / 0.976). But on the new rows alone the CIs reach 0 (1M lower bound 0.000) or include it, so the advantage is not resolved on these 18–38 rows. |
| C6 | S agrees with the Hessian score on the cluster options | **Supported** | 0.975 / 0.937 / 0.923 |

## Cost (8M, one T4)

From `tinystories-8m/summary.json`: k-means for 128 codebooks took 74 s, the forward scores for 76 rows 68 s,
dPPL 117 s, and the Hutchinson re-run 70 s. The total was 330 s.

## Not tested

- **Multi-layer / joint use of clustering.** Every number above is for a single option on one layer or the head.
  The additive Step 2 objective has not been checked for cluster options. Step 0's whole-model k8 result on 8M
  (worse than INT3) is not explained by the single options.
- **Speed.** Step 0 found that the lookup matvec is not faster than a well-compiled INT4 kernel (with gcc it is,
  with zig cc it isn't). No latency was measured here, so no speed claim is made. There were no Pi runs.
- **Codebook variants** (shared, per row group, fine-tuned) and **k values other than 16 and 8**.
- **Head pruning, SVD or block drop combined with clustering.**
