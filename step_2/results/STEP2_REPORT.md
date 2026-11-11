# Step 2 - budget-driven joint allocation (N2): results

## tinystories-1m

FP32 PPL: calibration 5.702, held-out 5.575 (131,072 tokens). PPL evaluations: 124 calibration, 23 held-out.

| scenario | F MB | RAM KB | T ms | method | storage MB | RAM KB | ms/token | sum S | val PPL | dPPL | ILP / refine |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rpi3bplus_kv8 | 32.00 | 65536 | 25.00 | uniform | 4.067 | 4443 | 1.231 | 0.000e+00 | 5.575 | +0.000 | FP32 |
| rpi3bplus_kv8 | 32.00 | 65536 | 25.00 | ilp | 4.067 | 4443 | 1.231 | 0.000e+00 | 5.575 | +0.000 | optimal 0.02s |
| rpi3bplus_kv8 | 32.00 | 65536 | 25.00 | ilp_refined | 4.067 | 4443 | 1.231 | 0.000e+00 | 5.575 | +0.000 | 5 evals 1s, rho(S,PPL) 0.50 |
| esp32s3_kv8 | 6.00 | 320 | 200.00 | uniform | 4.067 | 279 | 1.231 | 0.000e+00 | 5.575 | +0.000 | FP32 |
| esp32s3_kv8 | 6.00 | 320 | 200.00 | ilp | 4.067 | 279 | 1.231 | 0.000e+00 | 5.575 | +0.000 | optimal 0.01s |
| esp32s3_kv8 | 6.00 | 320 | 200.00 | ilp_refined | 4.067 | 279 | 1.231 | 0.000e+00 | 5.575 | +0.000 | 5 evals 1s, rho(S,PPL) 0.50 |
| esp32s3_kv4 | 6.00 | 320 | 200.00 | uniform | 4.067 | 151 | 1.171 | 0.000e+00 | 5.575 | +0.000 | FP32 |
| esp32s3_kv4 | 6.00 | 320 | 200.00 | ilp | 4.067 | 151 | 1.171 | 0.000e+00 | 5.575 | +0.000 | optimal 0.01s |
| esp32s3_kv4 | 6.00 | 320 | 200.00 | ilp_refined | 4.067 | 151 | 1.171 | 0.000e+00 | 5.575 | +0.000 | 5 evals 1s, rho(S,PPL) 0.50 |
| F30 | 1.22 | - | - | uniform | 1.147 | 279 | 0.443 | 5.764e-05 | 5.578 | +0.003 | INT8 |
| F30 | 1.22 | - | - | ilp | 1.147 | 279 | 0.443 | 5.764e-05 | 5.578 | +0.003 | optimal 0.01s |
| F30 | 1.22 | - | - | ilp_refined | 1.147 | 279 | 0.443 | 5.764e-05 | 5.578 | +0.003 | 10 evals 2s, rho(S,PPL) 1.00 |
| F20 | 0.81 | - | - | uniform | 0.639 | 279 | 1.488 | 1.890e-02 | 6.299 | +0.724 | INT4 |
| F20 | 0.81 | - | - | ilp | 0.795 | 279 | 1.165 | 1.199e-02 | 5.998 | +0.422 | optimal 0.01s |
| F20 | 0.81 | - | - | ilp_refined | 0.795 | 279 | 1.165 | 1.235e-02 | 5.990 | +0.414 | 19 evals 4s, rho(S,PPL) 0.73 |
| F15 | 0.61 | - | - | uniform | 0.512 | 279 | 1.462 | 1.067e-01 | 12.885 | +7.310 | INT3 |
| F15 | 0.61 | - | - | ilp | 0.610 | 230 | 1.391 | 3.749e-02 | 7.693 | +2.117 | optimal 0.11s |
| F15 | 0.61 | - | - | ilp_refined | 0.605 | 263 | 1.449 | 3.923e-02 | 7.332 | +1.757 | 19 evals 4s, rho(S,PPL) -0.32 |
| F12 | 0.49 | - | - | uniform | - | - | - | - | - | - | none fits |
| F12 | 0.49 | - | - | ilp | 0.485 | 214 | 1.333 | 1.278e-01 | 16.619 | +11.044 | optimal 0.01s |
| F12 | 0.49 | - | - | ilp_refined | 0.487 | 214 | 1.334 | 1.279e-01 | 16.242 | +10.667 | 19 evals 4s, rho(S,PPL) 0.32 |
| F20_T25 | 0.81 | - | 0.31 | uniform | - | - | - | - | - | - | none fits |
| F20_T25 | 0.81 | - | 0.31 | ilp | 0.810 | 116 | 0.289 | 2.081e-01 | 56.737 | +51.161 | optimal 0.06s |
| F20_T25 | 0.81 | - | 0.31 | ilp_refined | 0.802 | 116 | 0.305 | 2.087e-01 | 55.919 | +50.343 | 19 evals 6s, rho(S,PPL) 0.58 |

Refined allocation per scenario (layer -1 = tied embedding / classifier, then layers 0..L-1; aXhY_mZ[rR] = attention X bits with Y heads, MLP Z bits [SVD rank R]):

- **rpi3bplus_kv8**: `w32 | a32h4_m32 | a32h4_m32 | a32h4_m32 | a32h4_m32`
- **esp32s3_kv8**: `w32 | a32h4_m32 | a32h4_m32 | a32h4_m32 | a32h4_m32`
- **esp32s3_kv4**: `w32 | a32h4_m32 | a32h4_m32 | a32h4_m32 | a32h4_m32`
- **F30**: `w8 | a8h4_m8 | a8h4_m8 | a8h4_m8 | a8h4_m8`
- **F20**: `w8 | a4h4_m4 | a8h4_m4 | a4h4_m4 | a4h4_m4`
- **F15**: `w4 | a4h3_m4 | a4h4_m4 | a3h4_m3 | a4h4_m4`
- **F12**: `w3 | a4h3_m3 | a3h2_m3 | a3h3_m3 | a3h4_m3`
- **F20_T25**: `w8 | a8h2_m8 | a8h1_m8 | drop | a4h3_m8`

## tinystories-3m

FP32 PPL: calibration 4.284, held-out 4.197 (131,072 tokens). PPL evaluations: 151 calibration, 22 held-out.

| scenario | F MB | RAM KB | T ms | method | storage MB | RAM KB | ms/token | sum S | val PPL | dPPL | ILP / refine |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rpi3bplus_kv8 | 32.00 | 65536 | 25.00 | uniform | 11.635 | 12521 | 3.856 | 0.000e+00 | 4.197 | +0.000 | FP32 |
| rpi3bplus_kv8 | 32.00 | 65536 | 25.00 | ilp | 11.635 | 12521 | 3.856 | 0.000e+00 | 4.197 | +0.000 | optimal 0.05s |
| rpi3bplus_kv8 | 32.00 | 65536 | 25.00 | ilp_refined | 11.635 | 12521 | 3.856 | 0.000e+00 | 4.197 | +0.000 | 5 evals 2s, rho(S,PPL) 0.10 |
| esp32s3_kv8 | 6.00 | 320 | 200.00 | uniform | - | - | - | - | - | - | none fits |
| esp32s3_kv8 | 6.00 | 320 | 200.00 | ilp | 5.904 | 317 | 1.752 | 7.691e-02 | 9.617 | +5.420 | optimal 0.15s |
| esp32s3_kv8 | 6.00 | 320 | 200.00 | ilp_refined | 5.904 | 317 | 1.764 | 7.744e-02 | 9.352 | +5.155 | 21 evals 10s, rho(S,PPL) 0.03 |
| esp32s3_kv4 | 6.00 | 320 | 200.00 | uniform | 3.279 | 320 | 1.000 | 4.414e-05 | 4.198 | +0.001 | INT8 |
| esp32s3_kv4 | 6.00 | 320 | 200.00 | ilp | 5.974 | 320 | 1.846 | 2.302e-05 | 4.198 | +0.001 | optimal 0.05s |
| esp32s3_kv4 | 6.00 | 320 | 200.00 | ilp_refined | 5.974 | 320 | 1.846 | 2.302e-05 | 4.198 | +0.001 | 10 evals 5s, rho(S,PPL) 0.30 |
| F30 | 3.49 | - | - | uniform | 3.279 | 608 | 1.186 | 4.414e-05 | 4.198 | +0.001 | INT8 |
| F30 | 3.49 | - | - | ilp | 3.279 | 608 | 1.186 | 4.414e-05 | 4.198 | +0.001 | optimal 0.02s |
| F30 | 3.49 | - | - | ilp_refined | 3.279 | 608 | 1.186 | 4.414e-05 | 4.198 | +0.001 | 12 evals 6s, rho(S,PPL) 1.00 |
| F20 | 2.33 | - | - | uniform | 1.826 | 608 | 4.148 | 1.447e-02 | 4.512 | +0.315 | INT4 |
| F20 | 2.33 | - | - | ilp | 2.295 | 608 | 3.191 | 7.619e-03 | 4.359 | +0.162 | optimal 0.02s |
| F20 | 2.33 | - | - | ilp_refined | 2.295 | 608 | 3.191 | 7.619e-03 | 4.359 | +0.162 | 12 evals 6s, rho(S,PPL) 0.30 |
| F15 | 1.75 | - | - | uniform | 1.463 | 608 | 3.990 | 8.152e-02 | 7.078 | +2.880 | INT3 |
| F15 | 1.75 | - | - | ilp | 1.744 | 575 | 4.049 | 2.432e-02 | 4.773 | +0.576 | optimal 0.02s |
| F15 | 1.75 | - | - | ilp_refined | 1.744 | 575 | 4.049 | 2.432e-02 | 4.773 | +0.576 | 12 evals 6s, rho(S,PPL) 0.10 |
| F12 | 1.40 | - | - | uniform | - | - | - | - | - | - | none fits |
| F12 | 1.40 | - | - | ilp | 1.392 | 511 | 3.734 | 9.671e-02 | 8.048 | +3.851 | optimal 0.06s |
| F12 | 1.40 | - | - | ilp_refined | 1.395 | 495 | 3.702 | 9.713e-02 | 8.019 | +3.822 | 23 evals 11s, rho(S,PPL) 0.03 |
| F20_T25 | 2.33 | - | 0.96 | uniform | - | - | - | - | - | - | none fits |
| F20_T25 | 2.33 | - | 0.96 | ilp | 2.320 | 300 | 0.964 | 1.566e-01 | 19.855 | +15.658 | optimal 2.06s |
| F20_T25 | 2.33 | - | 0.96 | ilp_refined | 2.320 | 300 | 0.964 | 1.621e-01 | 18.713 | +14.515 | 34 evals 27s, rho(S,PPL) -0.85 |

Refined allocation per scenario (layer -1 = tied embedding / classifier, then layers 0..L-1; aXhY_mZ[rR] = attention X bits with Y heads, MLP Z bits [SVD rank R]):

- **rpi3bplus_kv8**: `w32 | a32h6_m32 | a32h6_m32 | a32h6_m32 | a32h6_m32 | a32h6_m32 | a32h6_m32`
- **esp32s3_kv8**: `w32 | a32h2_m8 | a32h3_m32 | a32h4_m8 | a32h2_m8 | a32h2_m8 | a32h5_m8`
- **esp32s3_kv4**: `w32 | a8h6_m8 | a8h6_m8 | a32h6_m8 | a8h6_m8 | a8h6_m8 | a32h6_m32`
- **F30**: `w8 | a8h6_m8 | a8h6_m8 | a8h6_m8 | a8h6_m8 | a8h6_m8 | a8h6_m8`
- **F20**: `w8 | a4h6_m4 | a4h6_m4 | a8h6_m4 | a4h6_m4 | a4h6_m4 | a8h6_m8`
- **F15**: `w4 | a4h5_m4 | a3h6_m3 | a4h5_m4 | a4h6_m4 | a4h6_m4 | a4h6_m4`
- **F12**: `w3 | a3h5_m3 | a3h4_m3 | a4h5_m3 | a3h5_m3 | a3h4_m3 | a3h6_m3`
- **F20_T25**: `w8 | a4h2_m8 | a3h3_m8 | drop | a3h5_m8 | a8h3_m8 | a8h4_m8`

## tinystories-8m

FP32 PPL: calibration 3.641, held-out 3.564 (131,072 tokens). PPL evaluations: 215 calibration, 21 held-out.

| scenario | F MB | RAM KB | T ms | method | storage MB | RAM KB | ms/token | sum S | val PPL | dPPL | ILP / refine |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rpi3bplus_kv8 | 32.00 | 65536 | 25.00 | uniform | 29.581 | 31487 | 9.773 | 0.000e+00 | 3.564 | -0.000 | FP32 |
| rpi3bplus_kv8 | 32.00 | 65536 | 25.00 | ilp | 29.581 | 31487 | 9.773 | 0.000e+00 | 3.564 | -0.000 | optimal 0.13s |
| rpi3bplus_kv8 | 32.00 | 65536 | 25.00 | ilp_refined | 29.581 | 31487 | 9.773 | 0.000e+00 | 3.564 | +0.000 | 5 evals 4s, rho(S,PPL) 0.90 |
| esp32s3_kv8 | 6.00 | 320 | 200.00 | uniform | - | - | - | - | - | - | none fits |
| esp32s3_kv8 | 6.00 | 320 | 200.00 | ilp | 5.974 | 309 | 2.656 | 1.164e-01 | 14.338 | +10.774 | optimal 0.49s |
| esp32s3_kv8 | 6.00 | 320 | 200.00 | ilp_refined | 5.974 | 309 | 2.656 | 1.183e-01 | 13.774 | +10.210 | 29 evals 28s, rho(S,PPL) 0.37 |
| esp32s3_kv4 | 6.00 | 320 | 200.00 | uniform | - | - | - | - | - | - | none fits |
| esp32s3_kv4 | 6.00 | 320 | 200.00 | ilp | 5.954 | 319 | 3.940 | 4.985e-02 | 6.679 | +3.116 | optimal 0.35s |
| esp32s3_kv4 | 6.00 | 320 | 200.00 | ilp_refined | 5.985 | 319 | 3.877 | 5.410e-02 | 6.207 | +2.643 | 43 evals 42s, rho(S,PPL) 0.36 |
| F30 | 8.87 | - | - | uniform | 8.333 | 1196 | 2.464 | 3.306e-05 | 3.564 | +0.001 | INT8 |
| F30 | 8.87 | - | - | ilp | 8.333 | 1196 | 2.464 | 3.306e-05 | 3.564 | +0.001 | optimal 0.03s |
| F30 | 8.87 | - | - | ilp_refined | 8.333 | 1196 | 2.464 | 3.306e-05 | 3.564 | +0.001 | 15 evals 12s, rho(S,PPL) 1.00 |
| F20 | 5.92 | - | - | uniform | 4.638 | 1196 | 9.889 | 1.087e-02 | 3.724 | +0.160 | INT4 |
| F20 | 5.92 | - | - | ilp | 5.903 | 1196 | 7.339 | 4.855e-03 | 3.639 | +0.075 | optimal 0.04s |
| F20 | 5.92 | - | - | ilp_refined | 5.903 | 1196 | 7.339 | 4.855e-03 | 3.639 | +0.075 | 15 evals 12s, rho(S,PPL) 0.20 |
| F15 | 4.44 | - | - | uniform | 3.714 | 1196 | 9.669 | 6.135e-02 | 4.837 | +1.273 | INT3 |
| F15 | 4.44 | - | - | ilp | 4.431 | 1179 | 9.812 | 1.521e-02 | 3.801 | +0.237 | optimal 0.09s |
| F15 | 4.44 | - | - | ilp_refined | 4.431 | 1179 | 9.812 | 1.521e-02 | 3.801 | +0.237 | 15 evals 13s, rho(S,PPL) 1.00 |
| F12 | 3.55 | - | - | uniform | - | - | - | - | - | - | none fits |
| F12 | 3.55 | - | - | ilp | 3.546 | 841 | 8.821 | 6.029e-02 | 5.507 | +1.943 | optimal 0.08s |
| F12 | 3.55 | - | - | ilp_refined | 3.546 | 889 | 8.947 | 6.128e-02 | 5.185 | +1.621 | 29 evals 27s, rho(S,PPL) -0.33 |
| F20_T25 | 5.92 | - | 2.44 | uniform | - | - | - | - | - | - | none fits |
| F20_T25 | 5.92 | - | 2.44 | ilp | 5.900 | 614 | 2.442 | 9.333e-02 | 8.572 | +5.008 | optimal 4.73s |
| F20_T25 | 5.92 | - | 2.44 | ilp_refined | 5.916 | 630 | 2.438 | 9.885e-02 | 7.748 | +4.184 | 43 evals 48s, rho(S,PPL) 0.41 |

Refined allocation per scenario (layer -1 = tied embedding / classifier, then layers 0..L-1; aXhY_mZ[rR] = attention X bits with Y heads, MLP Z bits [SVD rank R]):

- **rpi3bplus_kv8**: `w32 | a32h8_m32 | a32h8_m32 | a32h8_m32 | a32h8_m32 | a32h8_m32 | a32h8_m32 | a32h8_m32 | a32h8_m32 | a32h8_m32`
- **esp32s3_kv8**: `w8 | a8h1_m4 | a8h1_m4 | a32h1_m8 | a8h4_m8 | a8h4_m8 | a8h2_m8 | a8h2_m8 | a8h1_m8 | a8h1_m8`
- **esp32s3_kv4**: `w8 | a4h1_m4 | a8h3_m4 | a8h6_m4 | a8h5_m4 | a8h6_m8 | a8h4_m8 | a8h4_m8 | a8h1_m8 | a8h5_m8`
- **F30**: `w8 | a8h8_m8 | a8h8_m8 | a8h8_m8 | a8h8_m8 | a8h8_m8 | a8h8_m8 | a8h8_m8 | a8h8_m8 | a8h8_m8`
- **F20**: `w8 | a4h8_m4 | a4h8_m4 | a4h8_m4 | a8h8_m4 | a8h8_m4 | a8h8_m4 | a4h8_m4 | a4h8_m8 | a8h8_m8`
- **F15**: `w4 | a3h7_m3 | a3h8_m3 | a4h8_m4 | a4h8_m4 | a4h8_m4 | a4h8_m4 | a4h8_m4 | a4h8_m4 | a4h8_m4`
- **F12**: `w4 | a3h4_m3 | a3h4_m3 | a3h7_m3 | a3h8_m3 | a4h7_m3 | a4h5_m3 | a4h5_m3 | a3h7_m3 | a3h6_m3`
- **F20_T25**: `w8 | a8h2_m3 | drop | a8h5_m8 | a8h8_m8 | a8h8_m8 | a8h4_m8r128 | a8h4_m8 | a8h1_m8 | a3h5_m8`
