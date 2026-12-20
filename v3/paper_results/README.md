# Result files behind the paper (full v3 setting)

These are the data files that every number in `CORRECTED_TEXT.md` comes from, copied unchanged from `SAJA_paper_files.zip`
(16 Dec). Setting: S = KL, zig cc kernel table, k16 / k8 codebooks. `on` = with codebooks, `off` = without.
"512" = held-out windows, "unseen" = the 5,888 extra windows.

| Paper part | File | What to read in it |
|---|---|---|
| Table I, score text (Fisher, Hessian, Wanda, ...) | `1_score/spearman_v3.csv` | scope `all`, `k16/k8`, `quant`, `svd`, `heads`, `drop`; score `out_err` = KL, `out_err_s` = relative logit error, `hessian_score` |
| "KL not better on codebook rows" | `1_score/rho_diff_ci.csv` | CIs of ρ differences |
| 8 calibration stories, time vs Hessian | `1_score/cheap.csv` | rows `stories = 8` |
| Whole-allocation ρ (0.993-0.998, F12 0.979-0.996) | `1_score/fidelity.csv` | KL rows, budgeted and F12 |
| Table II (Uniform, Hessian, ILP, SAJA) | `2_allocation/baselines.csv` | run `on`; `refined_ppl` = SAJA; baselines `uniform`, `hessian_ilp`, `hessian_ilp_refined_both`, `ilp` |
| Codebook gain −0.11 to −9.29, unseen −3.26 / −1.00 / −0.32 | `2_allocation/comparisons.csv` | `on − off` rows, fp32 and fp16 scales |
| SVD and block drop never chosen | `2_allocation/ablation.csv` | M2 rows |
| F20_T25, latency sweep | `2_allocation/latency_sweep.csv` | zig cc rows |
| ILP solve times, refinement 8 / 5 of 24 | `2_allocation/solves.csv`, `2_allocation/verdicts.json` | S1, S2 |
| Table II +KV column | `4_packed_files/files.csv` | `file_eval` of training-free F30 and clustered `on_F20/F15/F12` |
| Table III, MCU budget | `3_kv_cache/mcu.csv` | run `rt_on` (SAJA) and `rt_off` (without codebooks), tag `final` |
| Selection near-tie, joint vs sequential, cache design | `3_kv_cache/tables.md`, `3_kv_cache/comparisons.csv` | V2, V4, V5 |
| KIVI / StreamingLLM | `3_kv_cache/quality.csv` | MCU rows |
| 2,048-token generation (53.4, 4.19) | `3_kv_cache/long.csv` | 8M rows |
| Runtime files = byte model, C runtime within 0.0007 | `4_packed_files/runtime.csv`, `4_packed_files/sizes.csv` | `c_minus_sim`, `sajb_bytes` vs `runtime_file_model` |
| Distillation 76-86 % at F12, 4.085 → 3.716 | `4_packed_files/kd.csv`, `4_packed_files/files.csv` | seed 0; kd 8M esp32s3 |
| Step 4 checks (K6, K7 fail) | `4_packed_files/checks.json`, `verdicts.json` | |
| Pi 4, llama.cpp and uniform files (16 Dec) | `5_raspberry_pi_v3/comparison.csv`, `verdicts.json` | R7a-R7d |
| Pi 4, Table IV, 3.37 ms, 270 KiB, TFLite (v1 files) | `6_raspberry_pi_v1/` (`validate`, `bench`, `mem`, `kbench`, `tflite`, `summary.csv`), `5_raspberry_pi_v3/recorded_check.json` | old-score files, say so in the paper |

Every number in the paper must point to one of these files and name the score and kernel table.
