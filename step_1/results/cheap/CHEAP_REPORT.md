# Step 1 - forward-only scores with fewer calibration stories

References (true dPPL, Hessian score, their cost) come from the full Step 1 run.

## tinystories-1m

Reference cost: Hessian 21.1 s, true dPPL 23.9 s, forward scores with 256 stories 15.4 s.

| stories | tokens | seconds | vs Hessian time | S vs dPPL (all / quant / svd / heads / drop) | S vs Hessian (all) | S(N) vs S(256) | BI vs dPPL (all) |
|---|---|---|---|---|---|---|---|
| 8 | 1,468 | 3.4 | 0.16x | 0.989 / 0.969 / 0.905 / 0.968 / 1.000 | 0.939 | 0.997 | 0.966 |
| 16 | 3,192 | 2.9 | 0.14x | 0.989 / 0.973 / 0.905 / 0.976 / 1.000 | 0.937 | 0.999 | 0.967 |
| 32 | 6,708 | 3.7 | 0.18x | 0.988 / 0.966 / 0.905 / 0.971 / 1.000 | 0.939 | 1.000 | 0.967 |
| 64 | 13,542 | 4.6 | 0.22x | 0.988 / 0.966 / 0.905 / 0.973 / 1.000 | 0.940 | 1.000 | 0.967 |

## tinystories-3m

Reference cost: Hessian 41.5 s, true dPPL 113.9 s, forward scores with 256 stories 60.1 s.

| stories | tokens | seconds | vs Hessian time | S vs dPPL (all / quant / svd / heads / drop) | S vs Hessian (all) | S(N) vs S(256) | BI vs dPPL (all) |
|---|---|---|---|---|---|---|---|
| 8 | 1,468 | 5.5 | 0.13x | 0.989 / 0.962 / 0.967 / 0.966 / 0.886 | 0.934 | 0.998 | 0.975 |
| 16 | 3,192 | 6.5 | 0.16x | 0.988 / 0.962 / 0.967 / 0.967 / 0.886 | 0.931 | 0.999 | 0.973 |
| 32 | 6,708 | 9.4 | 0.23x | 0.988 / 0.962 / 0.971 / 0.965 / 0.886 | 0.930 | 1.000 | 0.975 |
| 64 | 13,542 | 15.8 | 0.38x | 0.988 / 0.963 / 0.971 / 0.964 / 0.886 | 0.929 | 1.000 | 0.975 |

## tinystories-8m

Reference cost: Hessian 79.8 s, true dPPL 438.0 s, forward scores with 256 stories 225.7 s.

| stories | tokens | seconds | vs Hessian time | S vs dPPL (all / quant / svd / heads / drop) | S vs Hessian (all) | S(N) vs S(256) | BI vs dPPL (all) |
|---|---|---|---|---|---|---|---|
| 8 | 1,468 | 12.3 | 0.15x | 0.980 / 0.979 / 0.947 / 0.956 / 0.917 | 0.911 | 0.998 | 0.962 |
| 16 | 3,192 | 17.0 | 0.21x | 0.978 / 0.977 / 0.956 / 0.953 / 0.917 | 0.911 | 0.999 | 0.961 |
| 32 | 6,708 | 27.6 | 0.35x | 0.979 / 0.976 / 0.955 / 0.956 / 0.917 | 0.914 | 0.999 | 0.963 |
| 64 | 13,542 | 53.4 | 0.67x | 0.979 / 0.977 / 0.965 / 0.955 / 0.917 | 0.913 | 1.000 | 0.964 |
