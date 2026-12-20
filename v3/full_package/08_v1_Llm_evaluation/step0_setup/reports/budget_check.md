# Step 0 - budget check (uniform settings, full context)

## rpi3bplus: Raspberry Pi 3 B+ (4x Cortex-A53 @ 1.4 GHz, 1 GB LPDDR2, microSD)
F = 32.0 MB, S = 65536 KB, T = 25.0 ms/token

| model | weights | KV | storage MB | RAM KB | ms/token | F | S | T |
|---|---|---|---|---|---|---|---|---|
| tinystories-1m | 32b | 32b | 4.067 | 5205.3 | 1.131 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 32b | 8b | 4.067 | 4443.3 | 1.229 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 8b | 32b | 1.147 | 2215.3 | 0.337 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 8b | 8b | 1.147 | 1453.3 | 0.434 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 4b | 32b | 0.639 | 1695.3 | 1.329 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 4b | 8b | 0.639 | 933.3 | 1.426 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 3b | 32b | 0.512 | 1565.3 | 1.298 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 3b | 8b | 0.512 | 803.3 | 1.396 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | k16 | 32b | 0.514 | 1567.1 | 0.801 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | k16 | 8b | 0.514 | 805.1 | 0.898 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | k8 | 32b | 0.386 | 1436.2 | 1.658 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | k8 | 8b | 0.386 | 674.2 | 1.755 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 32b | 32b | 11.635 | 14238.8 | 3.547 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 32b | 8b | 11.635 | 12521.3 | 3.829 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 8b | 32b | 3.279 | 5682.8 | 0.879 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 8b | 8b | 3.279 | 3965.3 | 1.162 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 4b | 32b | 1.826 | 4194.8 | 3.674 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 4b | 8b | 1.826 | 2477.3 | 3.956 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 3b | 32b | 1.463 | 3822.8 | 3.662 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 3b | 8b | 1.463 | 2105.3 | 3.945 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | k16 | 32b | 1.465 | 3825.5 | 2.426 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | k16 | 8b | 1.465 | 2108.0 | 2.708 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | k8 | 32b | 1.101 | 3452.1 | 4.658 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | k8 | 8b | 1.101 | 1734.6 | 4.94 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 32b | 32b | 29.581 | 34924.5 | 9.302 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 32b | 8b | 29.581 | 31486.5 | 9.639 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 8b | 32b | 8.333 | 13166.5 | 2.087 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 8b | 8b | 8.333 | 9728.5 | 2.424 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 4b | 32b | 4.638 | 9382.5 | 9.572 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 4b | 8b | 4.638 | 5944.5 | 9.909 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 3b | 32b | 3.714 | 8436.5 | 9.061 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | 3b | 8b | 3.714 | 4998.5 | 9.398 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | k16 | 32b | 3.718 | 8440.5 | 6.022 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | k16 | 8b | 3.718 | 5002.5 | 6.358 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | k8 | 32b | 2.792 | 7492.5 | 11.691 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-8m | k8 | 8b | 2.792 | 4054.5 | 12.028 (proxy:kaggle_cpu) | yes | yes | yes |

## esp32s3: ESP32-S3 (Xtensa LX7 @ 240 MHz, 512 KB SRAM, external flash, no PSRAM)
F = 6.0 MB, S = 320 KB, T = 200.0 ms/token

| model | weights | KV | storage MB | RAM KB | ms/token | F | S | T |
|---|---|---|---|---|---|---|---|---|
| tinystories-1m | 32b | 32b | 4.067 | 1040.8 | 1.131 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-1m | 32b | 8b | 4.067 | 278.8 | 1.229 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 8b | 32b | 1.147 | 1040.8 | 0.337 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-1m | 8b | 8b | 1.147 | 278.8 | 0.434 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 4b | 32b | 0.639 | 1040.8 | 1.329 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-1m | 4b | 8b | 0.639 | 278.8 | 1.426 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | 3b | 32b | 0.512 | 1040.8 | 1.298 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-1m | 3b | 8b | 0.512 | 278.8 | 1.396 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | k16 | 32b | 0.514 | 1040.8 | 0.801 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-1m | k16 | 8b | 0.514 | 278.8 | 0.898 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-1m | k8 | 32b | 0.386 | 1040.8 | 1.658 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-1m | k8 | 8b | 0.386 | 278.8 | 1.755 (proxy:kaggle_cpu) | yes | yes | yes |
| tinystories-3m | 32b | 32b | 11.635 | 2325.0 | 3.547 (proxy:kaggle_cpu) | no | no | yes |
| tinystories-3m | 32b | 8b | 11.635 | 607.5 | 3.829 (proxy:kaggle_cpu) | no | no | yes |
| tinystories-3m | 8b | 32b | 3.279 | 2325.0 | 0.879 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | 8b | 8b | 3.279 | 607.5 | 1.162 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | 4b | 32b | 1.826 | 2325.0 | 3.674 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | 4b | 8b | 1.826 | 607.5 | 3.956 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | 3b | 32b | 1.463 | 2325.0 | 3.662 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | 3b | 8b | 1.463 | 607.5 | 3.945 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | k16 | 32b | 1.465 | 2325.0 | 2.426 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | k16 | 8b | 1.465 | 607.5 | 2.708 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | k8 | 32b | 1.101 | 2325.0 | 4.658 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-3m | k8 | 8b | 1.101 | 607.5 | 4.94 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-8m | 32b | 32b | 29.581 | 4633.5 | 9.302 (proxy:kaggle_cpu) | no | no | yes |
| tinystories-8m | 32b | 8b | 29.581 | 1195.5 | 9.639 (proxy:kaggle_cpu) | no | no | yes |
| tinystories-8m | 8b | 32b | 8.333 | 4633.5 | 2.087 (proxy:kaggle_cpu) | no | no | yes |
| tinystories-8m | 8b | 8b | 8.333 | 1195.5 | 2.424 (proxy:kaggle_cpu) | no | no | yes |
| tinystories-8m | 4b | 32b | 4.638 | 4633.5 | 9.572 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-8m | 4b | 8b | 4.638 | 1195.5 | 9.909 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-8m | 3b | 32b | 3.714 | 4633.5 | 9.061 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-8m | 3b | 8b | 3.714 | 1195.5 | 9.398 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-8m | k16 | 32b | 3.718 | 4633.5 | 6.022 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-8m | k16 | 8b | 3.718 | 1195.5 | 6.358 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-8m | k8 | 32b | 2.792 | 4633.5 | 11.691 (proxy:kaggle_cpu) | yes | no | yes |
| tinystories-8m | k8 | 8b | 2.792 | 1195.5 | 12.028 (proxy:kaggle_cpu) | yes | no | yes |
