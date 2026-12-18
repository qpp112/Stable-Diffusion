**GroupNorm + bias + SiLU, GPU: NVIDIA A30 (peak DRAM 933 GB/s), torch 2.14.1+cu126**

| Shape | N x C x H x W | dtype | pytorch us (GB/s) | inductor us (GB/s) | triton us (GB/s) | Triton vs PyTorch | Triton % of peak BW | Triton rel. err |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SDXL UNet lvl 0 @1024, ResBlock | 2x320x128x128 | fp16 | 577 (73) | 150 (281) | 105 (398) | 5.47x | 43% | 2.8e-04 |
| SDXL UNet lvl 1 @1024, ResBlock | 2x640x64x64 | fp16 | 296 (71) | 76 (277) | 61 (341) | 4.82x | 37% | 2.7e-04 |
| SDXL UNet lvl 2 @1024, ResBlock | 2x1280x32x32 | fp16 | 143 (73) | 47 (223) | 43 (244) | 3.33x | 26% | 3.2e-04 |
| SDXL UNet decoder skip-concat | 2x2560x32x32 | fp16 | 246 (85) | 79 (266) | 58 (359) | 4.21x | 39% | 2.8e-04 |
| SD 1.5 UNet lvl 0 @512, ResBlock | 2x320x64x64 | fp16 | 134 (78) | 44 (238) | 39 (269) | 3.45x | 29% | 3.2e-04 |
| SD 1.5 UNet lvl 3 @512, ResBlock | 2x1280x8x8 | fp16 | 40 (16) | 14 (46) | 23 (29) | 1.77x | 3% | 3.5e-04 |
| VAE decoder 512 ch @256 px (fp32) | 1x512x256x256 | fp32 | 2238 (120) | 532 (505) | 504 (533) | 4.44x | 57% | 3.2e-07 |
| VAE decoder 256 ch @512 px (fp32) | 1x256x512x512 | fp32 | 3662 (147) | 1002 (536) | 980 (548) | 3.74x | 59% | 3.2e-07 |
