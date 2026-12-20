# Step 1 - Hessian-free sensitivity profiling: results

## tinystories-1m

base PPL 5.575 (131,072 held-out tokens), 67 (layer, option) pairs, 54,795 calibration tokens.

| Cost | seconds | passes |
|---|---|---|
| forward-only scores (all 4 metrics) | 15.4 | 268 forward batches |
| Hessian traces (64 Hutchinson probes) | 21.1 | 64 HVP batches |
| true dPPL | 23.9 | 544 forward batches |

Spearman rho (all options / per family):

| metric | vs | all | quant | svd | heads | drop |
|---|---|---|---|---|---|---|
| out_err | dppl | 0.988 | 0.966 | 0.905 | 0.972 | 1.000 |
| out_err | hessian_score | 0.939 | 0.993 | 0.833 | 0.653 | -0.400 |
| out_err_local | dppl | 0.967 | 0.933 | 0.857 | 0.936 | 0.600 |
| out_err_local | hessian_score | 0.914 | 0.952 | 0.857 | 0.689 | 0.400 |
| saliency | dppl | 0.887 | 0.944 | 0.405 | 0.717 | -0.400 |
| saliency | hessian_score | 0.894 | 0.975 | 0.857 | 0.956 | 1.000 |
| block_influence | dppl | 0.968 | 0.938 | 0.714 | 0.934 | 0.600 |
| block_influence | hessian_score | 0.916 | 0.956 | 0.976 | 0.683 | 0.400 |
| hessian_score | dppl | 0.955 | 0.973 | 0.667 | 0.700 | -0.400 |

Most / least sensitive by S = out_err:

| layer | option | S | dPPL |
|---|---|---|---|
| 0 | block drop | 3.317e-01 | +250.7091 |
| 3 | block drop | 2.176e-01 | +37.7772 |
| 1 | block drop | 1.626e-01 | +28.5917 |
| 2 | block drop | 1.472e-01 | +22.0657 |
| 0 | mlp svd32 | 1.268e-01 | +17.2655 |
| 3 | mlp svd32 | 1.008e-01 | +5.3183 |
| 1 | mlp svd32 | 9.418e-02 | +7.5202 |
| 2 | mlp svd32 | 8.015e-02 | +5.7683 |
| 1 | mlp w8 | 6.112e-06 | +0.0003 |
| 3 | attn w8 | 4.853e-06 | +0.0002 |
| 0 | attn w8 | 3.140e-06 | +0.0001 |
| 1 | attn w8 | 3.125e-06 | +0.0004 |
| 2 | attn w8 | 3.017e-06 | +0.0002 |

## tinystories-3m

base PPL 4.197 (131,072 held-out tokens), 129 (layer, option) pairs, 54,795 calibration tokens.

| Cost | seconds | passes |
|---|---|---|
| forward-only scores (all 4 metrics) | 60.1 | 516 forward batches |
| Hessian traces (64 Hutchinson probes) | 41.5 | 64 HVP batches |
| true dPPL | 113.9 | 1040 forward batches |

Spearman rho (all options / per family):

| metric | vs | all | quant | svd | heads | drop |
|---|---|---|---|---|---|---|
| out_err | dppl | 0.987 | 0.963 | 0.967 | 0.966 | 0.886 |
| out_err | hessian_score | 0.928 | 0.997 | 0.839 | 0.792 | -0.086 |
| out_err_local | dppl | 0.973 | 0.934 | 0.957 | 0.957 | 0.714 |
| out_err_local | hessian_score | 0.910 | 0.957 | 0.827 | 0.799 | -0.029 |
| saliency | dppl | 0.866 | 0.947 | 0.307 | 0.786 | -0.257 |
| saliency | hessian_score | 0.852 | 0.985 | 0.814 | 0.914 | 0.943 |
| block_influence | dppl | 0.975 | 0.944 | 0.909 | 0.949 | 0.600 |
| block_influence | hessian_score | 0.916 | 0.971 | 0.911 | 0.800 | 0.086 |
| hessian_score | dppl | 0.947 | 0.962 | 0.763 | 0.810 | -0.200 |

Most / least sensitive by S = out_err:

| layer | option | S | dPPL |
|---|---|---|---|
| 0 | block drop | 2.167e-01 | +46.9627 |
| 5 | block drop | 1.757e-01 | +9.8909 |
| 0 | mlp svd32 | 1.103e-01 | +6.7110 |
| 4 | block drop | 1.098e-01 | +5.6972 |
| 1 | block drop | 1.047e-01 | +5.8304 |
| 3 | block drop | 9.716e-02 | +5.0459 |
| 2 | block drop | 9.525e-02 | +5.0752 |
| 5 | mlp svd32 | 7.922e-02 | +2.1317 |
| 2 | attn w8 | 2.487e-06 | +0.0000 |
| 4 | attn w8 | 1.947e-06 | +0.0000 |
| 1 | attn w8 | 1.742e-06 | -0.0001 |
| 3 | attn w8 | 1.578e-06 | +0.0002 |
| 0 | attn w8 | 1.526e-06 | +0.0001 |

## tinystories-8m

base PPL 3.564 (131,072 held-out tokens), 228 (layer, option) pairs, 54,795 calibration tokens.

| Cost | seconds | passes |
|---|---|---|
| forward-only scores (all 4 metrics) | 225.7 | 912 forward batches |
| Hessian traces (64 Hutchinson probes) | 79.8 | 64 HVP batches |
| true dPPL | 438.0 | 1832 forward batches |

Spearman rho (all options / per family):

| metric | vs | all | quant | svd | heads | drop |
|---|---|---|---|---|---|---|
| out_err | dppl | 0.979 | 0.977 | 0.961 | 0.954 | 0.917 |
| out_err | hessian_score | 0.913 | 0.993 | 0.728 | 0.816 | 0.350 |
| out_err_local | dppl | 0.964 | 0.937 | 0.886 | 0.942 | 0.533 |
| out_err_local | hessian_score | 0.892 | 0.947 | 0.546 | 0.804 | -0.050 |
| saliency | dppl | 0.851 | 0.952 | 0.358 | 0.790 | -0.167 |
| saliency | hessian_score | 0.804 | 0.954 | 0.907 | 0.742 | 0.533 |
| block_influence | dppl | 0.964 | 0.945 | 0.878 | 0.937 | 0.867 |
| block_influence | hessian_score | 0.893 | 0.956 | 0.778 | 0.792 | 0.317 |
| hessian_score | dppl | 0.932 | 0.972 | 0.659 | 0.821 | 0.367 |

Most / least sensitive by S = out_err:

| layer | option | S | dPPL |
|---|---|---|---|
| 0 | block drop | 2.000e-01 | +16.2336 |
| 0 | mlp svd32 | 1.328e-01 | +5.4917 |
| 8 | block drop | 1.046e-01 | +2.0268 |
| 3 | block drop | 9.429e-02 | +3.5351 |
| 4 | block drop | 8.208e-02 | +2.3121 |
| 0 | mlp svd64 | 7.725e-02 | +2.2522 |
| 6 | block drop | 6.576e-02 | +1.5543 |
| 5 | block drop | 6.065e-02 | +1.7709 |
| 8 | attn w8 | 9.837e-07 | +0.0000 |
| 1 | mlp w8 | 8.060e-07 | +0.0000 |
| 1 | attn w8 | 6.831e-07 | -0.0000 |
| 7 | attn w8 | 6.801e-07 | +0.0000 |
| 0 | attn w8 | 3.155e-07 | -0.0000 |
