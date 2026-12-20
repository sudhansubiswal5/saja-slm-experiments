# Step 1 (v3): plan, checks and claims for one full run

Written 2026-11-23, **before the code**. The verdict column at the end is filled in only from the outputs of the run.
Running log: `STEP1_LOG.md`.

## Why a new run

The v3 Step 1 results already exist, but they come from three separate runs (see `STEP1_V3.md`):
- the KL-score profile, in Step 6;
- the k16 / k8 rows;
- the Step 6 Tier 1 proxies.

That leaves three gaps:
- the Fisher score was never measured for k16 / k8;
- the whole-allocation check never had k16 / k8 inside the allocations;
- the full v3 option set was never measured in one run.

This run fills all three, with the same models, data and metrics.

## What the run does (`step1_v3.py`, Kaggle notebook `step1v3`)

Per model (1M / 3M / 8M), on the same base models, the 256 calibration stories and the 512 × 256 held-out windows of
Step 1:

| Part | What | Output |
|---|---|---|
| **P** profile | Every v3 option applied alone:<br>• attn / mlp w8 / w4 / w3 and k16 / k8;<br>• MLP svd r;<br>• prune_head j, then heads h (heads removed in the order of **S = KL**);<br>• block drop;<br>• head w8 / w4 / w3 / k16 / k8.<br><br>Scores per option:<br>• **S = KL(p_FP32 ‖ p_option)** (one forward pass over the calibration set);<br>• relative logit error (the old S);<br>• block-local error, block influence, saliency;<br>• diagonal empirical Fisher Σ F·ΔW²;<br>• weight MSE;<br>• Hessian score from 64 Hutchinson probes;<br>• true ΔPPL, with per-window NLL. | `<model>/sensitivity_table.csv` (`out_err` = S = KL, `out_err_s` = relative logit error, as in Step 6's KL run), `summary.json`, `hessian_traces.csv`, `window_nll.npz`; `clustering/<model>/` codebooks, k-means log and the k16 / k8 rows in Step 2's format |
| **C** cheap | S from 8 / 16 / 32 / 64 calibration stories (scores only) | `cheap/n<N>/<model>/` |
| **W** whole allocations | Step 2's allocator with k16 / k8 in the option space and S from part P:<br>• 15 distinct ILP allocations at each storage budget F30 / F20 / F15 / F12, cost S × log-normal noise (σ = 1, seed 0);<br>• 40 random allocations.<br><br>For each allocation:<br>• the held-out PPL on the first 128 windows;<br>• the sum of every score. | `<model>/fidelity.json` |

- **Unchanged from Step 6 part B:** the W settings (budgets, 15 per budget, σ, 40 random, 128 windows).
- **Different:** the option space now includes k16 / k8, and the ILP cost is S = KL instead of the relative logit
  error.
- **Latency:** not used. The budgets are storage-only (T = ∞). The LUT `lut_kaggle_cpu_per_layer.csv`, with 420
  kernels, only supplies the option keys.

**Report** (`--report`, on Kaggle where NumPy exists): checks, ρ tables, bootstrap CIs, verdicts →
`STEP1_V3_RUN_REPORT.md` + CSV / JSON.

**Inputs on Kaggle:**
- dataset `step-0-code`: models code, `step0_cluster.kmeans_1d`, `svd_ranks`, budget check;
- new dataset `step-1-v3-code`: this code, Step 2's `step2_allocate.py` / `step2_config.py`, the LUT, and `refs/`
  (the earlier runs' tables and codebooks, for the checks);
- notebook outputs `step-0` (models, calibration, `val.bin`) and `step1` (published base PPL, traces, eval windows).

**Machine:** T4 × 2. GPU 0 runs 8M; GPU 1 runs 1M, then 3M.

## Checks (must hold before any claim is read)

| # | Check | Pass rule |
|---|---|---|
| K1 | Base PPL = published Step 1 value | \|Δ\| ≤ 1e-4, else stop |
| K2 | Eval windows = the first 512 × 256 tokens of `val.bin` = the published `eval_windows.npz` | identical |
| K3a | Options shared with the Step 6 KL profile (same head order expected) | head order identical; S rel. diff ≤ 1e-4; \|ΔdPPL\| ≤ 1e-3; relative logit error rel. diff ≤ 1e-4 |
| K3b | k16 / k8 rows vs the step1cluster run | KL rel. diff ≤ 1e-4; \|ΔdPPL\| ≤ 1e-3 |
| K3c | Fisher of the options shared with Step 6 Tier 1 (quant, SVD, drop, prune_head j) | rel. diff ≤ 1e-3 |
| K3d | Hutchinson traces vs the published Step 1 traces | reported; median rel. diff within the published SEM |
| K4 | k-means converged; codebooks = the step1cluster codebooks | iterations < 1,000; max \|Δ\| ≤ 1e-6 |
| K5 | Every score and ΔPPL is finite | no NaN |
| K6 | Step 2 storage model asserts pass; every budgeted allocation fits its budget | no assert; storage ≤ F |

## Claims under test (the v3 text)

The paired statistics use 1,000 bootstrap resamples of the 512 windows (percentile 95 % CI). One index set is
shared per model. Row-bootstrap CIs resample the options.

| # | Claim (v3 text) | Experiment | Supported if | Otherwise |
|---|---|---|---|---|
| C1 | k16 is never better than w4: clearly worse in attention and the head, within 0.005 PPL in the MLP | Per (model, component): mean over layers of dPPL(k16) − dPPL(w4), paired CI | No CI below 0 anywhere; attention and head CI > 0 on all models; MLP \|mean\| ≤ 0.005 on all models | **corrected** as measured |
| C2 | k8 beats w3 in the MLP and the head on all models, but loses in attention on 3M and 8M | Same, with k8 − w3 | MLP and head CI < 0 on all models; attention CI > 0 on 3M and 8M | **corrected** as measured |
| C3 | S = KL ranks every option at ρ 0.997–0.998 vs ΔPPL, above the relative logit error, Fisher and Hessian | ρ over all v3 options (k16 / k8 included); row-bootstrap CI of ρ(KL) − ρ(other) | ρ(KL) ≥ 0.995 on all models, and the CI of each difference is > 0 on all models | **corrected** if ρ(KL) ≥ 0.995 but some difference CI includes 0; **rejected** if another score is higher |
| C4 | S predicts the ΔPPL of the k16 / k8 options (corrected v3 text: ρ 0.980–0.998) | ρ(KL) over the k16 / k8 rows only | ρ ≥ 0.98 on all models, and ≥ ρ(relative logit error) | **corrected** as measured |
| C5 | Summed S ranks budgeted allocations at ρ 0.987–0.994, but near-equal F12 allocations only at 0.77–0.84 (now with k16 / k8 in the option space) | ρ(summed KL, held-out PPL) per pool | budgeted pool ≥ 0.98 on all models, and F12 pool < budgeted pool on all models | **corrected** as measured |
| C6 | Forward-only S needs few stories (v3 Step 0: 8 stories suffice) | ρ(KL from n stories, ΔPPL); time vs Hessian | n = 8: ρ within 0.01 of n = 256, at ≤ 0.25 × the Hessian time | **corrected** as measured |

**Descriptive only (no claim):**
- per-family ρ of every score;
- most and least sensitive unit per component under k16 / k8;
- the summed-score ρ of the other scores per pool.

## Not tested here

- **Step 2 and later:** the allocations in part W are only used to test the score. The Step 2 results are not
  re-solved.
- **Latency of any option:** no Pi run and no new LUT.

## Verdicts

Filled in on 2026-11-23 from Kaggle `step1v3` **v2** (outputs: `results/v3_run/`; `verdicts.json`, `checks.json`,
`STEP1_V3_RUN_REPORT.md`). All checks K1–K6 pass (K1: |Δ| ≤ 5.3e-8; K3a: S identical, |ΔdPPL| ≤ 1.5e-5; K4:
codebooks identical). Values are 1M / 3M / 8M.

| # | Verdict |
|---|---|
| C1 | **Supported.** k16 − w4: no CI below 0 anywhere. Attention +0.008 / +0.006 / +0.003 and head +0.061 / +0.018 / +0.014, all CIs > 0. MLP +0.005 / +0.001 / +0.001; the 1M mean is 0.0048, so ≤ 0.005, but its CI is above 0. |
| C2 | **Supported.** k8 − w3: MLP −0.162 / −0.038 / −0.007 and head −0.175 / −0.099 / −0.041, all CIs < 0. Attention −0.048 on 1M (k8 better), but +0.019 on 3M and +0.011 on 8M (CIs > 0). |
| C3 | **Supported.** ρ(KL) over all v3 options (85 / 155 / 266) is 0.998 / 0.998 / 0.997. For each other score, the CI of ρ(KL) − ρ(other) is above 0 on all models:<br>• relative logit error 0.990 / 0.990 / 0.978;<br>• Fisher 0.989 / 0.978 / 0.971;<br>• Hessian 0.975 / 0.950 / 0.931. |
| C4 | **Supported.** On the k16 / k8 rows, ρ(KL) is 0.996 / 0.998 / 0.980, against 0.994 / 0.979 / 0.965 for the relative logit error. The CIs of that difference include 0, so KL is not significantly better on these rows. Fisher on these rows: 0.992 / 0.915 / 0.922. |
| C5 | **Pass rule met, but the text's numbers are not reproduced (corrected).** With k16 / k8 in the option space and KL as the ILP cost, summed KL ranks:<br>• budgeted allocations at 0.993 / 0.998 / 0.996 (text: 0.987–0.994);<br>• F12 allocations at 0.979 / 0.996 / 0.986 (text: 0.77–0.84).<br><br>So F12 is still below budgeted, as the rule requires, but the "only 0.77–0.84" gap is almost gone. The rule tested only the order of the two numbers; I should have written it to test the range as well. The 8M F12 pool is not more spread out than the Tier 1 pool (PPL CV 0.09 vs 0.29), so the higher ρ is not explained by a wider pool. This run cannot separate the effect of k16 / k8 from the effect of the KL cost. 74 / 75 / 80 of the 87 / 86 / 87 allocations contain k16 / k8. F30 gave only 2 / 1 / 2 distinct allocations, so it has no ρ. |
| C6 | **Supported.** With 8 stories, ρ vs ΔPPL is 0.996 / 0.996 / 0.993, against 0.998 / 0.998 / 0.997 with 256 stories, at 0.11 / 0.12 / 0.13× the Hessian time. The full 256-story S costs 1.1 / 1.9 / 3.3× the Hessian time. |
