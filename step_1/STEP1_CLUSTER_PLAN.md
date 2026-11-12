# Step 1 - clustering options: plan, experiments and claims

Written 2026-11-12, **before any code change** (spec: `clusturing_changes_prompt_1.md`). The verdict column at
the end is filled in only from the measured outputs in `results/clustering/`.
Running log: `STEP1_LOG.md`.

## What is added

Step 0 added k-means weight clustering: one float32 codebook of k values per weight matrix
(`step_0/step0_cluster.py`). Step 1 now scores these as **single options**, like every other Step 1 option: one
(layer, component) at a time, applied to the uncompressed model, with everything else in FP32.

| Option | Component | Applied to | Family |
|---|---|---|---|
| `k16`, `k8` | `attn`, layer l | Wq, Wk, Wv, Wo of layer l. One codebook **per matrix** (4 codebooks) | `cluster` |
| `k16`, `k8` | `mlp`, layer l | W1, W2, W3 of layer l. One codebook per matrix | `cluster` |
| `k16`, `k8` | `head`, layer −1 | the tied embedding / classifier matrix | `cluster` |

That is 4L + 4 new rows per model: 20 / 28 / 40 rows for 1M / 3M / 8M.

- **k-means:** `kmeans_1d` from `step0_cluster.py`, unchanged: quantile seeding, run to convergence (centroid
  shift < 1e-7) with a 1,000-iteration cap. The option keeps the dequantized matrix `cb[idx]`. This is Step 0's
  `k16x` / `k8x` setting.
- **No change** to the base models, the calibration set (256 stories), the held-out windows (512 × 256 tokens from
  Step 0's `val.bin`, i.e. the published `eval_windows.npz`) or any metric definition.

## Code changes

1. **`step1_config.py`:** `CLUSTER_KS = (16, 8)`, `CLUSTER_ITERS = 1000`, family name `"cluster"`, and
   `CLUSTER_OUT = OUT / "clustering"`.
2. **`step1_profile.py`:**
   - `cluster(w, k)` calls `step0_cluster.kmeans_1d(w, k, 1000)` and returns `cb[idx]`. It also records the
     iteration count and the last centroid shift.
   - `run()`: after the quantization options of each layer, `measure(l, "attn"/"mlp", "k{k}", "cluster", ...)`.
     After the layer loop, the head rows `k16` / `k8`. A future full run therefore includes them too.
   - `--only cluster` mode, which measures only:
     - the new cluster rows: forward scores, Hessian score, true dPPL, plus KL(logits) as in Step 6;
     - **paired reference rows** `w4` / `w3` (attn, mlp, head), re-measured on the same windows so that each
       one has per-window NLL for the paired bootstrap. They go to a separate file and are checked against the
       published `w4` / `w3` rows; they are not new sensitivity rows.
   - `eval_ppl()` additionally keeps the per-window mean NLL. The PPL formula is unchanged, so the published
     numbers are reproducible.
   - **Hessian score:** sum over W of tr(H_W)/n_W · ‖ΔW‖², using the **published** traces
     (`<model>/hessian_traces.csv`). The new rows are then on the same scale as the published rows. As a check,
     the 64 Hutchinson probes are re-run (same seed) and the traces are compared with the published ones.
   - **Stop rule:** if the base PPL differs from the published `summary.json` value by more than 1e-4, the run
     raises and writes nothing.
   - `--cluster-report`: bootstrap, ρ and verdict inputs → `STEP1_CLUSTER_REPORT.md` and CSVs.
3. **Outputs:** only under `results/clustering/`. Nothing in `results/` is rewritten.

| File | Content |
|---|---|
| `sensitivity_table_cluster.csv` | new rows, all models; Step 1 columns + `kl` |
| `<model>/quant_ref_table.csv` | re-measured `w4` / `w3` rows + the published dPPL for comparison |
| `<model>/window_nll.npz` | per-window NLL: base, every new row, every reference row |
| `<model>/kmeans.csv` | per matrix: k, iterations, last shift, relative weight error |
| `<model>/hessian_traces_recomputed.csv`, `<model>/summary.json` | checks and timing |
| `bootstrap_pairs.csv`, `component_means.csv`, `layer_rank.csv`, `spearman_cluster.csv`, `STEP1_CLUSTER_REPORT.md` | analysis |

## Run

- Kaggle notebook **`step1cluster`**, GPU T4 ×2, one process per GPU: GPU 0 runs 8M, GPU 1 runs 1M then 3M. The
  report runs after both.
- **Inputs:**
  - datasets `step-1-code` (new version; Step 6 KL proxies of the published rows as `ref_<model>_proxies.csv`) and
    `step-0-code` (`step0_cluster.py`, `llama_tf.py`, ...);
  - notebook outputs `sudhansubiswal5/step-0` (models, `val.bin`, calibration), `sudhansubiswal5/step1` (published
    tables, traces, `eval_windows.npz`) and `sudhansubiswal5/step0cluster` (Step 0 codebooks, for check K5).
- **Locally:** syntax checks only. NumPy is not installed on this PC, so the NumPy checks run as the notebook's
  first cell (K5).

## Checks (must hold before any claim is read)

| # | Check | Pass rule |
|---|---|---|
| K1 | Base PPL equals the published Step 1 value | \|Δ\| ≤ 1e-4 for each model, else stop |
| K2 | Re-measured `w4` / `w3` dPPL equals the published dPPL | max \|Δ\| ≤ 1e-3; S rel. diff ≤ 1e-4 |
| K3 | Re-run Hutchinson traces agree with the published traces | reported; median rel. diff within the published SEM |
| K4 | k-means converged for every matrix | iterations < 1,000 and last shift < 1e-7 for all; otherwise list them |
| K5 | `cluster()` reproduces Step 0's converged codebooks (`k16x` / `k8x`) for the same matrices | max \|Δcodebook\| ≤ 1e-6 |
| K6 | Every new row has finite forward scores, Hessian score, KL and dPPL | no NaN |

## Claims under test

The paired statistics use 1,000 bootstrap resamples of the 512 held-out windows (percentile 95 % CI), as in
`step0_cluster.py`. One resample index set is shared by every option of a model, so the comparisons are paired.

| # | Claim (expectation from Step 0) | Experiment | Supported if | Corrected / rejected if |
|---|---|---|---|---|
| C1 | `k16` hurts more than `w4` (whole-model Step 0: k16 +0.08 to +0.13 PPL worse than INT4) | Per (model, component): mean over layers of dPPL(k16) − dPPL(w4), with paired CI. Per (layer, component): the same difference and its CI | The component-mean CI is above 0 on all 3 models, for attn, mlp and head | **Corrected** if the sign depends on the model or component; **rejected** if the CI is below 0 on all models |
| C2 | `k8` hurts less than `w3` on 1M / 3M but more on 8M (Step 0 whole-model) | Same, with dPPL(k8) − dPPL(w3) | The CI is below 0 on 1M and 3M and above 0 on 8M, for each component | **Corrected** if the per-component pattern differs (stated as measured) |
| C3 | The same layers are most sensitive under clustering as under quantization | Per model, Spearman ρ over all (layer, component) units (2L + 1: 9 / 13 / 19) between dPPL(k16) and dPPL(w4), and between dPPL(k8) and dPPL(w3). Also: is the most sensitive unit the same? | ρ > 0.8 for both pairs on all 3 models | **Corrected** if ρ > 0.8 only for some; **rejected** if ρ < 0.5 |
| C4 | S predicts the dPPL of the cluster options (Step 1 target ρ > 0.8) | ρ(S, dPPL) over the new rows only (20 / 28 / 40), and over all rows (published + new) | ρ > 0.8 for both, on all 3 models | **Corrected** if only the all-rows ρ passes; **rejected** if neither |
| C5 | KL(logits) predicts dPPL better than S (Step 6 finding), also for cluster rows | ρ(KL, dPPL) − ρ(S, dPPL) over the new rows, CI from 1,000 bootstrap resamples of the rows; also ρ over all rows using the Step 6 KL of the published rows | The difference is ≥ 0 on all 3 models and its CI is above 0 on at least one | **Corrected** if KL ≈ S (CIs include 0 everywhere); **rejected** if S is better with a CI below 0 |
| C6 | S agrees with the Hessian score on the cluster options (Step 1 validation) | ρ(S, Hessian score) over the new rows | ρ > 0.8 on all 3 models | **Corrected** / **rejected** as in C4 |

**Descriptive only (no claim):**
- the most and least sensitive layer per component under `k16` / `k8`;
- the mean dPPL per option and component with CIs;
- the saliency, out_err_local and block-influence ρ of the new rows.

## Not tested here

- **Joint allocation with clustering** (Step 2 and later): unchanged by request.
- **Codebooks shared across matrices or per row group,** and fine-tuning of the codebooks.
- **Latency:** Step 0 found that the lookup matvec is not faster than a well-compiled INT4 kernel. It is not
  re-measured, and no speed claim is made. No Pi runs.

## Verdicts

Filled in after the run (step1cluster v2), with details in `results/clustering/STEP1_CLUSTER_RESULTS.md`. All
checks K1–K6 passed on all three models.

| # | Verdict |
|---|---|
| C1 | **Corrected:** k16 is never better than w4. It is clearly worse in attention and the head, and within ≤ 0.005 PPL in the MLP (3M CI includes 0). |
| C2 | **Corrected:** k8 beats w3 in the MLP and the head on all models. In attention it loses on 3M and 8M. The pattern runs by component, not by model. |
| C3 | **Corrected:** unit-rank ρ 0.52–0.93; only 1M > 0.8. The most sensitive unit (the head) is the same throughout. |
| C4 | **Supported:** S vs dPPL 0.994 / 0.979 / 0.965 (new rows), 0.990 / 0.989 / 0.976 (all rows). |
| C5 | **Corrected:** KL ≥ S on every model, but the CIs on the new rows reach or include 0. |
| C6 | **Supported:** S vs Hessian score 0.975 / 0.937 / 0.923. |

**Erratum:** the new-row count is 4L + 2 = 18 / 26 / 38, not "4L + 4 = 20 / 28 / 40".
