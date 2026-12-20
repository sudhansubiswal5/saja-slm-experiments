GPU: Tesla T4, energy via zeus, idle 27.89 W (not subtracted), TF 2.21.0. Cost at USD 0.15/kWh (assumed).

| Workload | Model | Repeats | Runtime s (mean ± sd) | GFLOPs | Energy J | J / unit | gCO2 | Cost USD |
|---|---|---|---|---|---|---|---|---|
| G1 generate 1,000 tokens | 1M | 3 | 1.79 ± 0.04 | 679.5 | 65.4 | 0.0654 per token | 0.005 | 0.000003 |
| G1 generate 1,000 tokens | 3M | 3 | 2.19 ± 0.07 | 1,862.3 | 141.3 | 0.1413 per token | 0.010 | 0.000006 |
| G1 generate 1,000 tokens | 8M | 3 | 3.59 ± 0.09 | 4,571.8 | 237.4 | 0.2374 per token | 0.017 | 0.000010 |
| G2 held-out evaluation | 1M | 1 | 2.86 ± 0.00 | 4,348.7 | 192.6 | 0.0001 per token | 0.014 | 0.000008 |
| G2 held-out evaluation | 3M | 1 | 6.90 ± 0.00 | 11,918.5 | 456.5 | 0.0003 per token | 0.032 | 0.000019 |
| G2 held-out evaluation | 8M | 1 | 14.73 ± 0.00 | 29,259.5 | 975.2 | 0.0006 per token | 0.069 | 0.000041 |
| G3 pre-training (300 steps) | 1M | 1 | 280.59 ± 0.00 | 78,275.8 | 9,728.9 | 32.4296 per step | 0.685 | 0.000405 |
| G3 pre-training (300 steps) | 3M | 1 | 57.33 ± 0.00 | 214,533.6 | 3,798.5 | 12.6615 per step | 0.268 | 0.000158 |
| G3 pre-training (300 steps) | 8M | 1 | 108.73 ± 0.00 | 526,670.4 | 7,217.7 | 24.0591 per step | 0.508 | 0.000301 |

| Model | G2 held-out loss | Step 0 logged loss |
|---|---|---|
| 1M | 1.8476 | 1.8476 |
| 3M | 1.5707 | 1.5707 |
| 8M | 1.4133 | 1.4133 |

| Model | s/step measured | s/step published | kWh (energy/step × steps) | kWh (power × published time) | rel. diff | Pre-training PFLOPs |
|---|---|---|---|---|---|---|
| 1M | 0.9353 | 0.0889 | 0.0901 | 0.0086 | 90.5 % | 2.61 |
| 3M | 0.1911 | 0.1852 | 0.0528 | 0.0511 | 3.1 % | 10.73 |
| 8M | 0.3624 | 0.3780 | 0.1337 | 0.1394 | 4.1 % | 35.11 |

CPU: x86 Kaggle CPU, /proc/cpuinfo model 85 (name not recorded); RAPL readable: False; compilers: gcc (-O3 -DGS=32 -march=native, selftest ok); zig cc (-O3 -DGS=32 -march=native, selftest ok)

| Compiler | Model | FP32 | INT8 | INT4 | INT3 | k-means 16 | k-means 8 |
|---|---|---|---|---|---|---|---|
| gcc | 1M | 1.11 ± 0.02 | 0.34 ± 0.01 | 1.39 ± 0.01 | 1.35 ± 0.04 | 0.83 ± 0.02 | 1.74 ± 0.02 |
| gcc | 3M | 3.53 ± 0.10 | 0.88 ± 0.05 | 3.85 ± 0.05 | 3.78 ± 0.13 | 2.53 ± 0.09 | 4.88 ± 0.08 |
| gcc | 8M | 9.36 ± 0.10 | 2.05 ± 0.05 | 9.56 ± 0.14 | 9.35 ± 0.15 | 6.36 ± 0.14 | 12.20 ± 0.39 |
| zig cc | 1M | 1.27 ± 0.02 | 0.24 ± 0.00 | 0.31 ± 0.01 | 0.92 ± 0.01 | 0.84 ± 0.01 | 1.61 ± 0.01 |
| zig cc | 3M | 3.90 ± 0.07 | 0.63 ± 0.01 | 0.83 ± 0.02 | 2.57 ± 0.03 | 2.42 ± 0.16 | 4.56 ± 0.06 |
| zig cc | 8M | 9.96 ± 0.05 | 1.46 ± 0.05 | 1.96 ± 0.06 | 6.46 ± 0.10 | 5.94 ± 0.09 | 11.38 ± 0.11 |

(ms/token, mean ± sd over repeats; FLOPs per token at context 128: 1M 2.39 MFLOP, 3M 6.68 MFLOP, 8M 16.68 MFLOP)
