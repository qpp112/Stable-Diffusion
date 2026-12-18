**SD15 512x512, 20 DPM-Solver++(2M) steps, CFG on, fp16, median of 3 runs. GPU: NVIDIA A30, torch 2.14.1+cu126, triton 3.8.0**

| # | Configuration | UNet s/step | Speed-up | VAE s | Total s | Peak VRAM (GiB) | UNet weights (GiB) | Warm-up s | PSNR vs baseline (dB) | Status |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | fp16 + SDPA, eager (baseline) | 0.045 | 1.00x | 0.07 | 0.98 | 2.55 | 1.60 | 6 | identical | ok |
| 1 | + cuDNN autotuning | 0.044 | 1.02x | 0.07 | 0.96 | 2.55 | 1.60 | 3 | 46.6 | ok |
| 2 | + cuDNN autotuning + channels_last | 0.037 | 1.23x | 0.07 | 0.81 | 2.55 | 1.60 | 13 | 49.2 | ok |
| 3 | + cuDNN autotuning + Triton GroupNorm | 0.043 | 1.05x | 0.05 | 0.91 | 2.55 | 1.60 | 9 | 48.7 | ok |
| 4 | torch.compile | 0.032 | 1.40x | 0.07 | 0.72 | 2.55 | 1.60 | 46 | 44.1 | ok |
| 5 | torch.compile + CUDA graphs | 0.032 | 1.42x | 0.07 | 0.71 | 2.55 | 1.60 | 74 | 44.1 | ok |
| 6 | torch.compile + CUDA graphs + Triton GN | 0.031 | 1.44x | 0.05 | 0.68 | 2.55 | 1.60 | 110 | 48.4 | ok |
| 7 | torch.compile + CUDA graphs + channels_last | 0.030 | 1.50x | 0.07 | 0.68 | 2.55 | 1.60 | 152 | 47.3 | ok |
| 8 | INT8 W8A8, eager | 0.077 | 0.59x | 0.07 | 1.61 | 2.32 | 1.38 | 2 | 18.3 | ok |
| 9 | INT8 W8A8 + torch.compile + CUDA graphs | 0.033 | 1.37x | 0.07 | 0.73 | 2.32 | 1.38 | 107 | 17.7 | ok |
| 10 | torch.compile, one full-UNet graph | 0.033 | 1.37x | 0.07 | 0.73 | 2.55 | 1.60 | 29 | 49.6 | ok |
