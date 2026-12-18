**SDXL 1024x1024, 20 DPM-Solver++(2M) steps, CFG on, fp16, median of 3 runs. GPU: NVIDIA A30, torch 2.14.1+cu126, triton 3.8.0**

| # | Configuration | UNet s/step | Speed-up | VAE s | Total s | Peak VRAM (GiB) | UNet weights (GiB) | Warm-up s | PSNR vs baseline (dB) | Status |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | fp16 + SDPA, eager (baseline) | 0.215 | 1.00x | 0.87 | 5.18 | 7.62 | 4.78 | 3 | identical | ok |
| 1 | + cuDNN autotuning | 0.206 | 1.04x | 0.83 | 4.97 | 7.81 | 4.78 | 7 | 48.9 | ok |
| 2 | + cuDNN autotuning + channels_last | 0.210 | 1.02x | 0.83 | 5.03 | 7.81 | 4.78 | 12 | 47.4 | ok |
| 3 | + cuDNN autotuning + Triton GroupNorm | 0.200 | 1.07x | 0.68 | 4.69 | 7.81 | 4.78 | 11 | 48.5 | ok |
| 4 | torch.compile | 0.185 | 1.16x | 0.83 | 4.53 | 7.81 | 4.78 | 51 | 48.6 | ok |
| 5 | torch.compile + CUDA graphs | 0.187 | 1.15x | 0.84 | 4.60 | 7.81 | 4.78 | 87 | 47.0 | ok |
| 6 | torch.compile + CUDA graphs + Triton GN | 0.186 | 1.15x | 0.69 | 4.43 | 7.81 | 4.78 | 348 | 47.2 | ok |
| 7 | torch.compile + CUDA graphs + channels_last | 0.187 | 1.15x | 0.84 | 4.61 | 7.81 | 4.78 | 148 | 48.1 | ok |
| 8 | INT8 W8A8, eager | 0.491 | 0.44x | 0.84 | 10.68 | 5.74 | 2.73 | 7 | 32.3 | ok |
| 9 | INT8 W8A8 + torch.compile + CUDA graphs | 0.191 | 1.13x | 0.84 | 4.67 | 5.74 | 2.73 | 1040 | 32.4 | ok |
| 10 | torch.compile, one full-UNet graph | - | - | - | - | - | - | - | - | error |
