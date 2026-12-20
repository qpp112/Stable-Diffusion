# Speed: where a denoising step spends its time, and what each optimisation removes

The memory work ([memory.md](memory.md)) made SDXL fit an 8 GB card. This part is about time per step
on a fixed GPU (NVIDIA A30, 24 GB, Ampere; torch 2.14.1 + cu126, Triton 3.8.0, Python 3.10, UCI HPC3).
Every optimisation is optional and composable, and each is compared with the eager fp16 output:

| Option (`MemoryOptions`) | What it does |
|---|---|
| `norm="triton"` | fused GroupNorm + time-embedding add + SiLU kernel (`sdscratch/kernels/groupnorm.py`) |
| `compile="default"` | `torch.compile` (Inductor) of the UNet, block by block |
| `compile="reduce-overhead"` | the same plus CUDA graphs |
| `quantize="int8"` | W8A8 transformer linear layers on INT8 tensor cores (`sdscratch/kernels/int8.py`) |
| `channels_last=True` | NHWC activations for cuDNN convolutions |

## Summary

| Measured on the A30 | SDXL, 1024 px | SD 1.5, 512 px |
|---|---:|---:|
| eager fp16 + SDPA, UNet time per step | 215 ms | 45.1 ms |
| fastest configuration | 185 ms (**1.16x**, `torch.compile`) | 30.1 ms (**1.50x**, compile + CUDA graphs + channels_last) |
| fused Triton GroupNorm: VAE decode | 827 -> 677 ms (**-18%**) | 66 -> 48 ms (**-28%**) |
| best image end to end (20 steps + decode) | 5.18 -> 4.43 s (1.17x) | 0.98 -> 0.68 s (1.44x) |
| UNet time in GEMMs / convolutions (profiler) | 49% / 16% | 19% / 41% |
| achieved FP16 throughput (eager) | 65 TFLOP/s, 40% of peak | 37 TFLOP/s, 22% of peak |

- **Profile first.** SDXL at 1024 px is dominated by matrix multiplications, which cuBLAS already
  runs at a reasonable fraction of peak. SD 1.5 at 512 px is dominated by convolutions, so NHWC layout
  and Inductor's layout choices help it much more.
- **The fused GroupNorm kernel** is 3.3-5.5x faster than PyTorch's GroupNorm + add + SiLU at SDXL
  UNet shapes and reaches up to 59% of the A30's peak DRAM bandwidth. End to end it saves about 3%
  of the UNet time and 18-28% of the VAE decode.
- **CUDA graphs change the step time by about 1% either way**, because the GPU is idle only 1-3% of
  each step: these models are big enough that launching kernels from Python keeps up.
- **INT8 is a memory win, not a speed win, on this GPU.** With `torch.compile` it runs at fp16 speed
  while the SDXL UNet's weights shrink from 4.78 to 2.73 GiB. Eager INT8 is 2.3x slower, and the INT8
  GEMMs themselves were only 1.2x faster than FP16.

Raw results: [`results/kernels_groupnorm.md`](../results/kernels_groupnorm.md),
[`results/profile_sdxl_1024.md`](../results/profile_sdxl_1024.md),
[`results/profile_sd15_512.md`](../results/profile_sd15_512.md),
[`results/speed_sdxl_1024.md`](../results/speed_sdxl_1024.md),
[`results/speed_sd15_512.md`](../results/speed_sd15_512.md) (plus `.json` with every field).

## 1. Where the time goes

`scripts/profile_unet.py` runs one CFG-batched UNet call (batch 2) under `torch.profiler` and groups
the CUDA kernels by name. It also counts FLOPs with `torch.utils.flop_counter` and compares the
achieved rate with the A30's dense FP16 tensor-core peak (165 TFLOP/s). GPU idle = 1 - (sum of
kernel times) / (wall time), the time the GPU waits for the CPU to launch work.

| ms per UNet call (share) | SDXL 1024, eager | SDXL, compiled | SD 1.5 512, eager | SD 1.5, compiled |
|---|---:|---:|---:|---:|
| GEMM (linear layers) | 100.5 (49%) | 101.1 (56%) | 8.1 (19%) | 8.1 (26%) |
| convolution (cuDNN) | 33.7 (16%) | 32.4 (18%) | 17.8 (41%) | 11.8 (38%) |
| elementwise | 29.1 (14%) | 0.1 | 6.0 (14%) | 0.0 |
| attention (FlashAttention via SDPA) | 22.2 (11%) | 22.5 (12%) | 5.9 (14%) | 6.1 (20%) |
| GroupNorm + LayerNorm | 14.9 (7%) | 17.4 (10%) | 3.3 (8%) | 3.9 (13%) |
| Inductor-fused kernels, copies, other | 5.2 | 8.6 | 2.1 | 1.0 |
| **wall time** | **207.0** | **184.1** | **43.8** | **32.0** |
| kernel launches | 2,208 | 1,809 | 1,140 | 766 |
| GPU idle | 1% | 1% | 1% | 3% |
| TFLOP/s (% of FP16 peak) | 65.3 (40%) | 73.4 (45%) | 36.7 (22%) | 50.2 (30%) |

One SDXL UNet call at 1024 px is 13.5 TFLOPs; one SD 1.5 call at 512 px is 1.6 TFLOPs. Categories
come from kernel names (`CATEGORIES` in the script), so they are approximate: Inductor's fused
LayerNorm kernels contain "norm" and are counted there.

What the profile says before any optimisation:
- **SDXL's linear layers are half the step**, run by cuBLAS. Nothing above the GEMM library can
  make them faster, which caps what fusion can do for SDXL.
- **SD 1.5's convolutions are 41% of the step.** cuDNN converts NCHW activations to NHWC internally
  for its tensor-core kernels, so running the whole UNet in `channels_last` cuts convolution time
  from 17.8 to 8.7 ms. Some of that comes back as layout copies (2.0 -> 5.1 ms). Inductor picks
  better layouts on its own (11.8 ms).
- **Elementwise ops are 14% in both models**: GELU, the GEGLU multiply, residual adds. That is the
  part `torch.compile` fuses away.
- **The GPU is almost never idle**, so CUDA graphs have little to remove.

## 2. The fused GroupNorm kernel

### Why it exists

Each UNet ResBlock runs `h + emb[:, :, None, None]` -> `GroupNorm` -> `SiLU` on an activation-sized
tensor. These ops do about one FLOP per byte, so DRAM bandwidth limits them. Counting passes over
the tensor (R = read, W = write):

| Call site | PyTorch ops | passes | fused passes |
|---|---|---:|---:|
| ResBlock `out_layers` (bias + GN + SiLU) | add (R+W), GN stats (R), GN apply (R+W), SiLU (R+W) | 7 | 3 |
| ResBlock `in_layers`, UNet/VAE output (GN + SiLU) | GN (R, R+W), SiLU (R+W) | 5 | 3 |
| SpatialTransformer / VAE attention input (GN only) | GN (R, R+W) | 3 | 3 |

Summed over the 46 GroupNorm call sites of one SDXL UNet call, that is 3.31 GB of traffic unfused
and 1.86 GB fused (SD 1.5 at 512 px: 61 sites, 0.91 vs 0.54 GB). At the A30's 933 GB/s, that would
be only 3.6 -> 2.0 ms of a 210 ms step. **That estimate assumed PyTorch runs at full bandwidth, and it
doesn't** (see below), which is why the measured saving is larger than predicted.

### Design

For an NCHW-contiguous tensor, the values of group g of sample n are one contiguous run of
`C/G * H * W` numbers. The op is split into three kernels:

1. **stats** (grid `N*G x chunks`): each program loads up to 4,096 consecutive values of one group,
   adds the per-(n, c) bias, and writes that chunk's mean and M2 = sum (v - mean)^2. The values sit
   in registers, so the two-pass formula costs one DRAM read.
2. **finalize** (grid `N*G`): merges the chunks with the parallel-variance formula of Chan, Golub &
   LeVeque, `M2 = sum_k [M2_k + n_k (mean_k - mean)^2]`. A group holds 10^5-10^6 values, and the
   textbook `E[x^2] - E[x]^2` loses digits in fp32 when the mean is large compared with the spread.
   The kernel then folds mean, 1/std, gamma, beta and the bias into one `(scale, shift)` pair per
   (n, c).
3. **apply** (grid `N*C x blocks`): `y = x * scale + shift`, then SiLU. The arithmetic is done in
   fp32 and rounded once to the output dtype.

`group_norm_act` (in `sdscratch/kernels/norm.py`) uses the kernel only when it applies: CUDA
tensor, NCHW-contiguous, affine GroupNorm, no autograd. Everything else, channels_last included,
takes the original PyTorch path. That path is the original module code, so with `norm="torch"`
(the default) the diffusers parity results are unchanged. The op is registered with
`torch.library.custom_op`, so `torch.compile` treats it as one opaque node. `tests/test_kernels.py`
checks it against an fp32 reference in fp16, bf16 and fp32, including odd sizes with masked tails,
groups of 80 channels and groups split over 64 chunks.

### Measured (`scripts/benchmark_kernels.py`)

GroupNorm + bias + SiLU at shapes from the real models, median of 50 calls with the L2 cache flushed
before each. Effective bandwidth = (one read of x + one write of y) / time.

| Shape (N x C x H x W) | PyTorch eager | `torch.compile` (Inductor) | **Triton kernel** | vs PyTorch | % of peak BW |
|---|---:|---:|---:|---:|---:|
| SDXL UNet level 0, 2x320x128x128 fp16 | 577 us | 150 us | **105 us** | 5.47x | 43% |
| SDXL UNet level 1, 2x640x64x64 | 296 us | 76 us | **61 us** | 4.82x | 37% |
| SDXL UNet level 2, 2x1280x32x32 | 143 us | 47 us | **43 us** | 3.33x | 26% |
| SDXL decoder skip-concat, 2x2560x32x32 | 246 us | 79 us | **58 us** | 4.21x | 39% |
| SD 1.5 level 0, 2x320x64x64 | 134 us | 44 us | **39 us** | 3.45x | 29% |
| SD 1.5 level 3, 2x1280x8x8 | 40 us | **14 us** | 23 us | 1.77x | 3% |
| VAE decoder, 1x512x256x256 fp32 | 2,238 us | 532 us | **504 us** | 4.44x | 57% |
| VAE decoder, 1x256x512x512 fp32 | 3,662 us | 1,002 us | **980 us** | 3.74x | 59% |

- PyTorch's unfused path reaches only 70-150 GB/s, 8-16% of the A30's 933 GB/s (16 GB/s on the
  tiny 8x8 shape).
- The Triton kernel beats Inductor's own fused kernel on 7 of 8 shapes. The exception is the tiny
  8x8 level of SD 1.5, where three kernel launches cost more than the data movement.
- It is also more accurate in fp16: max error 2.8e-4 vs 7.7e-4 for PyTorch, which rounds after the
  add, after the norm and after SiLU.

End to end (`benchmark_speed.py`, cuDNN autotuning on in both rows): the norm category of an SDXL
UNet call drops from 14.9 to 10.2 ms, the step from 206 to 200 ms (-3%), and the fp32 VAE decode
from 827 to 677 ms (-18%). On SD 1.5 at 512 px the step goes from 44.3 to 42.8 ms (-3%) and the
decode from 66 to 48 ms (-28%).

## 3. torch.compile and CUDA graphs

- `compile="default"`: Inductor generates fused Triton kernels for the elementwise and normalisation
  ops between the cuDNN convolutions, cuBLAS GEMMs and attention.
- `compile="reduce-overhead"`: also records the compiled code as CUDA graphs and replays them. The
  CUDA graph reuses its output buffers on the next replay, so `StableDiffusion._call_unet` copies the
  UNet output out; without that copy, the multistep solvers' stored history would be silently
  overwritten.
- Offloading is rejected (its hooks move weights inside the forward pass), and shapes must not change.

**Block-wise ("regional") compilation is the default** (`compile_scope="blocks"`). Each input,
middle and output block of the UNet is compiled as its own graph with `nn.Module.compile`. The
whole-UNet graph (`compile_scope="full"`) fails for SDXL on Python 3.10 with
`SystemError: excessive stack use: stack is 3368 deep`: CPython 3.10 refuses to compile a function
whose stack would be deeper than 3,000 entries. The likely source is that the whole-UNet graph takes
every weight tensor of SDXL's UNet (about 1,700) as an input; the largest block has a few hundred.
For SD 1.5, where both scopes work, they run at nearly the same speed (32.2 ms per step block-wise,
32.9 ms as one graph), and the single graph compiles faster (29 vs 46 s).

| UNet ms per step (speed-up vs eager) | SDXL 1024 | SD 1.5 512 |
|---|---:|---:|
| eager fp16 + SDPA | 214.7 | 45.1 |
| + cuDNN autotuning | 206.4 (1.04x) | 44.3 (1.02x) |
| + cuDNN autotuning + channels_last | 209.5 (1.02x) | 36.7 (1.23x) |
| `torch.compile` | **184.6 (1.16x)** | 32.2 (1.40x) |
| + CUDA graphs | 187.0 (1.15x) | 31.8 (1.42x) |
| + CUDA graphs + Triton GroupNorm | 186.1 (1.15x) | 31.2 (1.44x) |
| + CUDA graphs + channels_last | 187.2 (1.15x) | **30.1 (1.50x)** |
| one-time compile cost (warm-up), compile / + graphs | 51 s / 87 s | 46 s / 74 s |

All compiled rows include cuDNN autotuning. The four SDXL compiled rows are within 1.5% of each
other; there the Triton kernel's gain shows up in the VAE decode (843 -> 690 ms), not the UNet.

## 4. INT8 (W8A8)

The A30 has INT8 tensor cores (330 dense TOP/s, twice its FP16 rate) but no FP8. `quantize="int8"`
replaces every `nn.Linear` inside the SpatialTransformers: the q/k/v/out projections, the GEGLU
feed-forward, and SDXL's linear proj_in/proj_out.

- Weights: symmetric int8, one scale per output channel, quantized once.
- Activations: symmetric int8, one scale per token, quantized on every call.
- `torch._int_mm` multiplies int8 x int8 into exact int32 accumulators, which are rescaled to fp16.
- The time-embedding MLPs (only `batch` rows), convolutions and norms stay in fp16.

| | SDXL 1024 | SD 1.5 512 |
|---|---:|---:|
| UNet weights, fp16 -> INT8 | 4.78 -> **2.73 GiB** | 1.60 -> 1.38 GiB |
| peak VRAM (fp16 with cuDNN autotuning -> INT8) | 7.81 -> **5.74 GiB** | 2.55 -> 2.32 GiB |
| UNet ms per step: eager INT8 | 491.0 (0.44x) | 76.9 (0.59x) |
| UNet ms per step: INT8 + compile + CUDA graphs | 190.6 (1.13x) | 32.9 (1.37x) |
| image PSNR vs fp16 eager, seed 0 | 32.4 dB | 17.7 dB |
| image PSNR vs fp16 eager, mean over seeds 0-15 (INT8 eager) | 29.8 dB | 19.0 dB |
| one-time compile cost | 1,040 s | 107 s |

- **Eager INT8 is slow** because quantizing and rescaling the activations runs as hundreds of small
  kernels (12,668 launches per SDXL call vs 2,208); `torch.compile` fuses them.
- **The INT8 GEMMs are only 1.2x faster than FP16** (about 84 vs 100 ms per SDXL call). The INT8
  kernels picked for these shapes use 64x64 and 128x64 tiles, smaller than the FP16 kernels'
  128x128 and 160x128, which is a likely reason. So even fused, INT8 lands at fp16 speed; its real
  benefit here is memory: 2 GiB less for the SDXL UNet.
- **Quality across 16 seeds** (`scripts/seed_sweep.py`; [`results/seed_sweep_sd15_bench.md`](../results/seed_sweep_sd15_bench.md),
  [`results/seed_sweep_sdxl_bench.md`](../results/seed_sweep_sdxl_bench.md)). For reference, compiled
  images average 44.4 dB PSNR against eager fp16 on SD 1.5 (range 32-54) and 43.2 dB on SDXL (32-50):
  the same picture, with tiny arithmetic differences that grow over 20 steps. INT8 averages 29.8 dB on
  SDXL (22-36): close, with small changes in fur and texture. On SD 1.5 it averages 19.0 dB (16-25):
  scene, pose and quality stay, but details such as the snow and the ground change. Judging INT8
  fairly needs a distribution metric such as FID rather than PSNR.

![fp16 vs compiled vs INT8 images](../assets/speed_image_check.jpg)

*Each row uses one seed (SD 1.5: seed 10, SDXL: seed 1), picked from the 16-seed sweep for clearly
visible legs: at seed 0 both foxes have only three visible legs, in the fp16 reference too, so that
is the model, not the optimisations. PSNR is against the fp16 image in the same row.*

## 5. Reproduce

```bash
sbatch hpc3/speed.slurm                                         # all of the below; resumable after preemption
python -m pytest -q tests/test_kernels.py                       # GPU tests need a GPU job
python scripts/benchmark_kernels.py                             # GroupNorm kernel vs PyTorch vs Inductor
python scripts/profile_unet.py --model sdxl --size 1024         # time by kernel category
python scripts/benchmark_speed.py --model sdxl --size 1024      # end-to-end ladder (--autotune adds max-autotune)
python scripts/benchmark_speed.py --model sd15 --size 512
sbatch hpc3/seed_sweep.slurm                                    # 16 seeds: fp16 / compile / INT8 images + PSNR
```

On HPC3's free-gpu partition, jobs were preempted after 10-25 minutes; the results above were
collected across several chained, resumed jobs on A30 nodes (see [`hpc3/README.md`](../hpc3/README.md);
logs in [`results/hpc3_speed_job_log.txt`](../results/hpc3_speed_job_log.txt)).
