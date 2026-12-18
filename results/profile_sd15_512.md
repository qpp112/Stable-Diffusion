**SD15 UNet, 512x512, one CFG-batched call (batch 2), fp16. GPU: NVIDIA A30, FLOPs per call 1.61 T**

| Config | wall ms | GPU busy ms | GPU idle | launches | attention | norm | conv | gemm | copy | inductor fused | elementwise | other | TFLOP/s (wall) | % of FP16 peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 43.8 | 43.3 | 1% | 1140 | 5.9 (14%) | 3.3 (8%) | 17.8 (41%) | 8.1 (19%) | 2.0 (5%) | 0.0 (0%) | 6.0 (14%) | 0.1 (0%) | 36.7 | 22% |
| channels_last | 36.4 | 35.5 | 2% | 1042 | 6.0 (17%) | 3.4 (10%) | 8.7 (25%) | 7.7 (22%) | 5.1 (14%) | 0.0 (0%) | 4.5 (13%) | 0.2 (0%) | 44.1 | 27% |
| triton | 42.0 | 41.5 | 1% | 1073 | 5.9 (14%) | 2.0 (5%) | 17.9 (43%) | 8.1 (20%) | 2.1 (5%) | 0.0 (0%) | 5.4 (13%) | 0.1 (0%) | 38.2 | 23% |
| compile | 32.0 | 30.9 | 3% | 766 | 6.1 (20%) | 3.9 (13%) | 11.8 (38%) | 8.1 (26%) | 0.2 (1%) | 0.8 (3%) | 0.0 (0%) | 0.0 (0%) | 50.2 | 30% |
| int8 | 76.1 | 74.2 | 2% | 3494 | 5.8 (8%) | 3.3 (4%) | 17.4 (23%) | 7.0 (9%) | 14.2 (19%) | 0.0 (0%) | 26.6 (36%) | 0.1 (0%) | 21.1 | 13% |

Times are GPU ms per UNet call (share of GPU busy time). Categories come from kernel names (see `CATEGORIES` in scripts/profile_unet.py); unmatched names are listed in the JSON.
