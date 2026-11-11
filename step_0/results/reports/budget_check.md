# Step 0 - budget check (uniform settings, full context)

## rpi3bplus: Raspberry Pi 3 B+ (4x Cortex-A53 @ 1.4 GHz, 1 GB LPDDR2, microSD)
F = 32.0 MB, S = 65536 KB, T = 25.0 ms/token

| model | weights | KV | storage MB | RAM KB | ms/token | F | S | T |
|---|---|---|---|---|---|---|---|---|
| tinystories-1m | 32b | 32b | 4.067 | 5205.3 | 1.129 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 32b | 8b | 4.067 | 4443.3 | 1.231 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 8b | 32b | 1.147 | 2215.3 | 0.342 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 8b | 8b | 1.147 | 1453.3 | 0.443 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 4b | 32b | 0.639 | 1695.3 | 1.387 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 4b | 8b | 0.639 | 933.3 | 1.488 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 3b | 32b | 0.512 | 1565.3 | 1.36 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 3b | 8b | 0.512 | 803.3 | 1.462 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 32b | 32b | 11.635 | 14238.8 | 3.561 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 32b | 8b | 11.635 | 12521.3 | 3.856 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 8b | 32b | 3.279 | 5682.8 | 0.892 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 8b | 8b | 3.279 | 3965.3 | 1.186 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 4b | 32b | 1.826 | 4194.8 | 3.853 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 4b | 8b | 1.826 | 2477.3 | 4.148 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 3b | 32b | 1.463 | 3822.8 | 3.695 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 3b | 8b | 1.463 | 2105.3 | 3.99 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 32b | 32b | 29.581 | 34924.5 | 9.416 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 32b | 8b | 29.581 | 31486.5 | 9.773 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 8b | 32b | 8.333 | 13166.5 | 2.107 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 8b | 8b | 8.333 | 9728.5 | 2.464 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 4b | 32b | 4.638 | 9382.5 | 9.532 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 4b | 8b | 4.638 | 5944.5 | 9.889 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 3b | 32b | 3.714 | 8436.5 | 9.313 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 3b | 8b | 3.714 | 4998.5 | 9.669 (proxy:kaggle_cpu) | yes | yes | yes |

## esp32s3: ESP32-S3 (Xtensa LX7 @ 240 MHz, 512 KB SRAM, external flash, no PSRAM)
F = 6.0 MB, S = 320 KB, T = 200.0 ms/token

| model | weights | KV | storage MB | RAM KB | ms/token | F | S | T |
|---|---|---|---|---|---|---|---|---|
| tinystories-1m | 32b | 32b | 4.067 | 1040.8 | 1.129 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-1m | 32b | 8b | 4.067 | 278.8 | 1.231 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 8b | 32b | 1.147 | 1040.8 | 0.342 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-1m | 8b | 8b | 1.147 | 278.8 | 0.443 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 4b | 32b | 0.639 | 1040.8 | 1.387 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-1m | 4b | 8b | 0.639 | 278.8 | 1.488 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 3b | 32b | 0.512 | 1040.8 | 1.36 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-1m | 3b | 8b | 0.512 | 278.8 | 1.462 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 32b | 32b | 11.635 | 2325.0 | 3.561 (proxy:kaggle_cpu) | no | no | yes |
| tinystories-3m | 32b | 8b | 11.635 | 607.5 | 3.856 (proxy:kaggle_cpu) | no | no | yes |
| tinystories-3m | 8b | 32b | 3.279 | 2325.0 | 0.892 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | 8b | 8b | 3.279 | 607.5 | 1.186 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | 4b | 32b | 1.826 | 2325.0 | 3.853 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | 4b | 8b | 1.826 | 607.5 | 4.148 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | 3b | 32b | 1.463 | 2325.0 | 3.695 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | 3b | 8b | 1.463 | 607.5 | 3.99 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-8m | 32b | 32b | 29.581 | 4633.5 | 9.416 (proxy:kaggle_cpu) | no | no | yes |
| tinystories-8m | 32b | 8b | 29.581 | 1195.5 | 9.773 (proxy:kaggle_cpu) | no | no | yes |
| tinystories-8m | 8b | 32b | 8.333 | 4633.5 | 2.107 (proxy:kaggle_cpu) | no | no | yes |
| tinystories-8m | 8b | 8b | 8.333 | 1195.5 | 2.464 (proxy:kaggle_cpu) | no | no | yes |
| tinystories-8m | 4b | 32b | 4.638 | 4633.5 | 9.532 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-8m | 4b | 8b | 4.638 | 1195.5 | 9.889 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-8m | 3b | 32b | 3.714 | 4633.5 | 9.313 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-8m | 3b | 8b | 3.714 | 1195.5 | 9.669 (proxy:kaggle_cpu) | yes | no | yes |
