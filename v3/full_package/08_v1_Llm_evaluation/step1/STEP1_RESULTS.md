# Step 1 - Hessian-free sensitivity profiling (N1): results

Kaggle notebook **"step1"** (sudhansubiswal5/step1, version 2, GPU T4 x2, one process per GPU), finished
2026-11-10 21:11 IST after about 13 min. Inputs: the "step 0" notebook output (models, calibration set,
tokenized validation stream) and the dataset `step-1-code`. Code: `step_1/step1_profile.py`, `step1_config.py`.
Full tables: `STEP1_REPORT.md`, `spearman.csv`, `<model>/sensitivity_table.csv`.

## 5. Option catalogue (each option applied alone to the uncompressed model)

| Component | Options | Notes |
|---|---|---|
| attention (wq wk wv wo) | w8, w4, w3 | group-wise symmetric RTN, group 32 (Step 0 LUT format) |
| MLP (w1 w2 w3) | w8, w4, w3, svd{r} | r = 32/64 (1M), 32/64/96 (3M), 32/64/128 (8M) |
| attention heads | prune_head{j}, heads{h} | heads{h} keeps h heads, removing the least sensitive first |
| block | drop | whole transformer block skipped |
| tied embedding / head (l = -1) | w8, w4, w3 | |

That is 67 / 129 / 228 (layer, option) pairs for 1M / 3M / 8M. Option names match the Step 0 latency LUT.

## 6-7. Forward-only metrics -> table S(l, o)

256 calibration stories (54,795 tokens), forward passes only:

- **out_err = S(l, o) = ||Y - Y_o||^2 / ||Y||^2** on the output logits (the table S). The same ratio is also
  recorded at the output of block l (`out_err_local`).
- **saliency**: sum |W - W_o| * ||X||_2. This is Wanda's removed saliency for head pruning and block drop.
- **block_influence**: 1 - cos(x_out, x_out_o) at block l. For a dropped block this is exactly 1 - cos(x_in, x_out).

## 8. Validation: Spearman rho, all options (target > 0.8)

References: the true dPPL on 512 x 256 = 131,072 held-out validation tokens, and a HAWQ-V2-style Hessian score
sum_W tr(H_W)/n_W * ||dW||^2 (tr(H_W) from 64 Hutchinson probes).

| Metric | vs dPPL 1M / 3M / 8M | vs Hessian score 1M / 3M / 8M |
|---|---|---|
| **out_err (S)** | **0.988 / 0.987 / 0.979** | **0.939 / 0.928 / 0.913** |
| out_err_local | 0.967 / 0.973 / 0.964 | 0.914 / 0.910 / 0.892 |
| block_influence | 0.968 / 0.975 / 0.964 | 0.916 / 0.916 / 0.893 |
| saliency | 0.887 / 0.866 / 0.851 | 0.894 / 0.852 / 0.804 |
| *Hessian score itself* | *0.955 / 0.947 / 0.932* | - |

- **S passes on every model against both references.** It also predicts the true dPPL better than the Hessian
  score does (0.98-0.99 vs 0.93-0.96).
- Per family (`STEP1_REPORT.md`), S stays above 0.9 against dPPL for quantization, SVD, heads and drop on every
  model (one exception: 3M block drop at 0.886, from only 6 points).
- Weak spots:
  - **Saliency on SVD:** only 0.31-0.41 against dPPL. Magnitude times norm misses which singular directions matter.
  - **Block drop against the Hessian:** rho is between -0.4 and 0.35. But the Hessian score itself does not predict
    dPPL for drop (-0.40 / -0.20 / 0.37), because a second-order expansion breaks down when a whole block is removed.
    Drop has only 4 / 6 / 9 points per model.

### Cost (one T4, wall-clock seconds)

| | 1M | 3M | 8M |
|---|---|---|---|
| forward-only scores, all 4 metrics | 15.4 | 60.1 | 225.7 |
| Hessian traces (64 probes, once per model) | 21.1 | 41.5 | 79.8 |
| true dPPL (all options) | 23.9 | 113.9 | 438.0 |

With all 256 stories, the forward scores cost about 1.6-1.9x less than the true dPPL. But on 3M and 8M they took
longer than the 64-probe Hessian: they run one forward pass over all 54.8k calibration tokens for each option, while the
Hessian is computed only once.

**Fewer calibration stories: cost target met** (Kaggle notebook "step1-cheap", same T4 split; details in
`cheap/CHEAP_REPORT.md`). The ΔPPL and Hessian references come from the full run; only the forward scores were
recomputed, using the first N stories.

| Stories (tokens) | Seconds 1M / 3M / 8M | Time vs Hessian | S vs dPPL | S vs Hessian | S(N) vs S(256) |
|---|---|---|---|---|---|
| 8 (1,468) | 3.4 / 5.5 / 12.3 | 0.16x / 0.13x / 0.15x | 0.989 / 0.989 / 0.980 | 0.939 / 0.934 / 0.911 | >= 0.997 |
| 16 (3,192) | 2.9 / 6.5 / 17.0 | 0.14x / 0.16x / 0.21x | 0.989 / 0.988 / 0.978 | 0.937 / 0.931 / 0.911 | >= 0.999 |
| 32 (6,708) | 3.7 / 9.4 / 27.6 | 0.18x / 0.23x / 0.35x | 0.988 / 0.988 / 0.979 | 0.939 / 0.930 / 0.914 | >= 0.999 |
| 64 (13,542) | 4.6 / 15.8 / 53.4 | 0.22x / 0.38x / 0.67x | 0.988 / 0.988 / 0.979 | 0.940 / 0.929 / 0.913 | 1.000 |

- **With only 8 stories, S still reaches rho 0.98-0.99 against dPPL and 0.91-0.94 against the Hessian score.** It
  costs 6-8x less than the Hessian and 7-36x less than measuring dPPL. The ranking is practically identical to the
  256-story ranking (rho >= 0.997).
- Per family, every rho stays above 0.8 at every N. The lowest are 1M SVD at 0.905 and 3M block drop at 0.886 (6 points),
  the same as the full run.
- The 1M times at N = 8 and 16 (3.4 s, 2.9 s) are dominated by fixed overhead such as tf.function tracing, so the
  ordering between them is noise.
- **Use 16 stories as the default for later steps.** At that size the 8M scores cost 0.21x the Hessian, with margin
  against short-story variance.

## What the table says (mean dPPL per option over layers)

| Option | 1M | 3M | 8M |
|---|---|---|---|
| attn / mlp w8 | +0.000 / +0.000 | +0.000 / +0.000 | +0.000 / +0.000 |
| attn / mlp w4 | +0.040 / +0.068 | +0.014 / +0.022 | +0.005 / +0.008 |
| attn / mlp w3 | +0.247 / +0.444 | +0.076 / +0.129 | +0.030 / +0.046 |
| head (tied embedding) w4 / w3 | +0.205 / +1.253 | +0.078 / +0.446 | +0.035 / +0.207 |
| mlp svd, smallest / largest rank | +8.97 / +2.46 | +2.99 / +0.67 | +1.29 / +0.22 |
| remove 1 head (any) / keep H-1 (least sensitive removed) | +0.72 / +0.39 | +0.19 / +0.09 | +0.05 / +0.02 |
| block drop | +84.8 | +13.1 | +3.49 |

- INT8 is free everywhere and INT4 is close to free. INT3 costs more in the MLP than in attention, and the most in
  the tied embedding / head.
- Layer 0 is the most sensitive layer in every model: dropping it or applying SVD to its MLP gives the largest S.
- Larger models tolerate every option better, which suits the 8M model and the ESP32-S3 budget gap from Step 0.
- The per-layer head order (least sensitive first) is in `<model>/summary.json`. Step 2 can use it for heads{h}.

## Checks

- The instrumented forward pass used for the activation norms matches the model's logits exactly (max diff 0.0).
- Hutchinson traces: median relative standard error 1.6 % / 1.9 % / 2.7 %, worst 10 % / 18 % / 27 %, and no
  negative traces.
- **Base PPL here is 5.58 / 4.20 / 3.56, against 6.34 / 4.81 / 4.11 in Step 0.** Step 1 uses the first 512 windows
  of the same validation stream in FP32, while Step 0 averaged 6,400 windows under mixed precision. dPPL always uses
  the Step 1 baseline, so the rankings aren't affected, but the absolute numbers aren't comparable with Step 0.
