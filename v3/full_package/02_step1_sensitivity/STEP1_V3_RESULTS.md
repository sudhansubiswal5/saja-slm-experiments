# Step 1 (v3): results of the single run

**Source:** Kaggle notebook `sudhansubiswal5/step1v3`, **version 2**, T4 ×2, 2026-11-23 (17:46–18:07 IST). Version 1
was cancelled while still queued. Wall time: 1,140 s. 8M ran on GPU 0 (1,111 s); 1M then 3M ran on GPU 1 (134 s +
379 s).

**Plan and pass rules:** `../../STEP1_V3_PLAN.md`; the verdicts are filled in there. Every number below comes from a
file in this folder, named in the "Source" column. Values are 1M / 3M / 8M.

## 1. Checks: all pass

| Check | Result | Source |
|---|---|---|
| K1 base PPL vs published | \|Δ\| 0 / 0 / 5.3e-8 | `checks.json` |
| K2 eval windows | identical to the published `eval_windows.npz` (512 × 256) | `data/K2_eval_windows.json` |
| K3a vs step6kl (KL profile) | head order identical; S identical (rel Δ 0); \|ΔdPPL\| ≤ 1.5e-5 | `checks.json` |
| K3b vs step1cluster (k16 / k8) | KL identical; \|ΔdPPL\| ≤ 2.5e-7 | `checks.json` |
| K3c Fisher vs Step 6 Tier 1 | rel Δ ≤ 6.1e-8 | `checks.json` |
| K3d Hutchinson traces | median rel Δ ~1e-8, against a median rel SEM of 0.016–0.027 | `checks.json` |
| K4 k-means | 58 / 86 / 128 matrices converged; codebooks identical | `checks.json` |
| K5 finite | no NaN / inf | `checks.json` |
| K6 allocator | all budgets met; single-option PPL reproduced to ≤ 1.9e-7 | `checks.json`, `<model>/fidelity.json` |

This one run also reproduces the earlier two-run v3 table (`../v3/<model>/sensitivity_table_v3.csv`):
- all 85 / 155 / 266 options are matched;
- S is identical;
- \|ΔdPPL\| ≤ 1.5e-5.

These were recomputed locally in pure Python from `<model>/sensitivity_table.csv`.

## 2. Single options: ρ vs measured ΔPPL

| Score | All v3 options (85 / 155 / 266) | k16 / k8 rows only (18 / 26 / 38) | Without k16 / k8 |
|---|---|---|---|
| **S = KL** | **0.998 / 0.998 / 0.997** | **0.996 / 0.998 / 0.980** | 0.998 / 0.997 / 0.997 |
| relative logit error | 0.990 / 0.990 / 0.978 | 0.994 / 0.979 / 0.965 | 0.988 / 0.988 / 0.981 |
| diagonal Fisher | 0.989 / 0.978 / 0.971 | 0.992 / 0.915 / 0.922 | 0.984 / 0.981 / 0.975 |
| Hessian trace | 0.975 / 0.950 / 0.931 | 0.969 / 0.920 / 0.886 | 0.960 / 0.945 / 0.932 |

Source: `spearman_v3.csv`.

- **Bootstrap CIs:** over all options, ρ(KL) − ρ(other) has a 95 % row-bootstrap CI above 0 for the relative logit
  error, Fisher and Hessian on every model. On the k16 / k8 rows alone, the CI vs the relative logit error includes
  0 on all three models. Source: `rho_diff_ci.csv`.
- **New in this run:** the Fisher score for k16 / k8. It is weak on these rows for 3M and 8M (0.915 / 0.922).

## 3. k-means vs the same-size quantization (mean ΔPPL difference over layers, paired 95 % CI)

| | Attention | MLP | Head |
|---|---|---|---|
| k16 − w4 | +0.008 / +0.006 / +0.003 (CIs > 0) | +0.005 / +0.001 / +0.001 (3M CI includes 0) | +0.061 / +0.018 / +0.014 (CIs > 0) |
| k8 − w3 | −0.048 / **+0.019 / +0.011** | −0.162 / −0.038 / −0.007 (CIs < 0) | −0.175 / −0.099 / −0.041 (CIs < 0) |

Source: `component_means.csv`. These are the same values as the earlier step1cluster run (`../../STEP1_V3.md`).

## 4. Cheap scores: S from n calibration stories

| n | ρ vs ΔPPL | Time vs Hessian |
|---|---|---|
| 8 | 0.996 / 0.996 / 0.993 | 0.11 / 0.12 / 0.13× |
| 64 | 0.998 / 0.997 / 0.997 | 0.30 / 0.50 / 0.85× |
| 256 (full) | 0.998 / 0.998 / 0.997 | 1.10 / 1.89 / 3.28× |

Source: `cheap.csv`.

## 5. Whole allocations, with k16 / k8 in the option space (new)

Step 2's allocator was run with `cluster=True`:
- noisy ILP with S = KL as the cost, 15 allocations per budget;
- 40 random allocations;
- held-out PPL on the first 128 windows.

74 / 75 / 80 of the 87 / 86 / 87 allocations contain at least one k16 / k8 option.

| ρ(summed score, PPL) | Budgeted | F12 | F15 | F20 | Random |
|---|---|---|---|---|---|
| **S = KL** | **0.993 / 0.998 / 0.996** | **0.979 / 0.996 / 0.986** | 0.968 / 0.989 / 0.986 | 0.936 / 0.986 / 0.950 | 0.959 / 0.895 / 0.771 |
| relative logit error | 0.988 / 0.996 / 0.997 | 0.979 / 0.982 / 0.993 | 0.943 / 0.982 / 0.982 | 0.943 / 0.971 / 0.961 | 0.940 / 0.895 / 0.830 |
| diagonal Fisher | 0.974 / 0.988 / 0.991 | 0.936 / 0.971 / 0.957 | 0.900 / 0.975 / 0.957 | 0.943 / 0.950 / 0.918 | 0.871 / 0.850 / 0.612 |
| Hessian trace | 0.950 / 0.962 / 0.981 | 0.896 / 0.957 / 0.943 | 0.839 / 0.946 / 0.925 | 0.946 / 0.914 / 0.904 | 0.841 / 0.787 / 0.523 |

Source: `fidelity.csv`, `<model>/fidelity.json`. F30 gave only 2 / 1 / 2 distinct allocations, so it has no ρ.

**This differs from the v3 text.** The text says budgeted 0.987–0.994 and F12 only 0.77–0.84. Those values come
from the Step 6 Tier 1 allocations, which had no k16 / k8 and used the relative logit error as the ILP cost. In the
v3 option space, F12 is ranked at 0.979–0.996.

The higher F12 ρ is not caused by a more spread-out pool:

| Pool | Held-out PPL range | CV |
|---|---|---|
| this run, 8M F12 | 3.56–4.72 | 0.09 |
| Tier 1, 8M F12 | 6.01–15.11 | 0.29 |

(computed from the two `fidelity` sample lists). Two things changed between the runs: the k16 / k8 options and the
ILP cost. This run cannot tell which of them caused the change.

## 6. Proposed corrections to the v3 Step 1 text

The k16 / k8 bullet was already fixed in the docx (`../../STEP1_V3.md`). This run adds three corrections:

| Bullet | v3 text | Measured on the v3 option set |
|---|---|---|
| Validation, Fisher | 0.97–0.98 | 0.971–0.989 (0.975–0.984 without k16 / k8) |
| Validation, Hessian | 0.93–0.96 | 0.931–0.975 (0.932–0.960 without k16 / k8) |
| Whole allocations | budgeted 0.987–0.994, F12 0.77–0.84 | budgeted 0.993–0.998, F12 0.979–0.996 (with k16 / k8, KL cost) |

The other bullets are reproduced as they stand:
- S = KL 0.997–0.998;
- relative logit error 0.981–0.988 without k16 / k8;
- k16 vs w4 and k8 vs w3;
- k16 / k8 ρ 0.980–0.998;
- 8 stories.

The architecture figure says "8 stories at 0.11–0.14× the Hessian time"; this run measured 0.11–0.13×. Timing
varies from run to run.

The whole-allocation change also affects the reason the v3 text gives for refinement at F12 ("where refinement
helps"). That reason was based on the weak F12 ranking, which this run does not show.

## Files

- **Checks and verdicts:** `checks.json`, `verdicts.json`, `STEP1_V3_RUN_REPORT.md` (generated on Kaggle by
  `step1_v3.py --report`).
- **Per model** (`<model>/`):
  - `sensitivity_table.csv`, with `out_err` = S = KL and `out_err_s` = relative logit error;
  - `summary.json`, `hessian_traces.csv`, `window_nll.npz`, `fidelity.json`.
- **k-means:** `clustering/<model>/`, with the codebooks, the k-means log and the k16 / k8 rows in Step 2's format.
- **Cheap scores:** `cheap/n<N>/<model>/`, scores only.
- **Tables:** `spearman_v3.csv`, `rho_diff_ci.csv`, `component_means.csv`, `cluster_pairs.csv`, `cheap.csv`,
  `fidelity.csv`.
- **Logs:**
  - `v3_gpu0.log` and `v3_gpu1.log`: the per-GPU run logs;
  - `kaggle_kernel_v2.log`: the notebook log.
