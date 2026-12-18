**SDXL UNet, 1024x1024, one CFG-batched call (batch 2), fp16. GPU: NVIDIA A30, FLOPs per call 13.52 T**

| Config | wall ms | GPU busy ms | GPU idle | launches | attention | norm | conv | gemm | copy | inductor fused | elementwise | other | TFLOP/s (wall) | % of FP16 peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eager | 207.0 | 205.5 | 1% | 2208 | 22.2 (11%) | 14.9 (7%) | 33.7 (16%) | 100.5 (49%) | 4.5 (2%) | 0.0 (0%) | 29.1 (14%) | 0.7 (0%) | 65.3 | 40% |
| channels_last | 209.7 | 208.5 | 1% | 2157 | 22.1 (11%) | 14.8 (7%) | 25.8 (12%) | 99.7 (48%) | 17.7 (8%) | 0.0 (0%) | 27.8 (13%) | 0.7 (0%) | 64.5 | 39% |
| triton | 201.1 | 199.8 | 1% | 2167 | 22.2 (11%) | 10.2 (5%) | 33.7 (17%) | 101.1 (51%) | 4.6 (2%) | 0.0 (0%) | 27.3 (14%) | 0.7 (0%) | 67.2 | 41% |
| compile | 184.1 | 182.1 | 1% | 1809 | 22.5 (12%) | 17.4 (10%) | 32.4 (18%) | 101.1 (56%) | 1.9 (1%) | 6.7 (4%) | 0.1 (0%) | 0.0 (0%) | 73.4 | 45% |
| int8 | 483.3 | 479.3 | 1% | 12668 | 20.3 (4%) | 13.7 (3%) | 30.5 (6%) | 84.4 (18%) | 115.1 (24%) | 0.0 (0%) | 214.5 (45%) | 0.6 (0%) | 28.0 | 17% |

Times are GPU ms per UNet call (share of GPU busy time). Categories come from kernel names (see `CATEGORIES` in scripts/profile_unet.py); unmatched names are listed in the JSON.
