# Speed: where a denoising step spends its time, and what each optimisation removes

The memory work ([memory.md](memory.md)) made SDXL fit an 8 GB card. This part is about time per step
on a fixed GPU (NVIDIA A30, 24 GB, Ampere). Every optimisation is optional, composable, and checked
against the eager fp16 output:

| Option (`MemoryOptions`) | What it does | Where it helps |
|---|---|---|
| `norm="triton"` | fused GroupNorm + time-embedding add + SiLU kernel (`sdscratch/kernels/groupnorm.py`) | memory-bound norm path; VAE decoder |
| `compile="default"` | `torch.compile` (Inductor) of the UNet: fuses elementwise ops, LayerNorm, GEGLU | many small kernels |
| `compile="reduce-overhead"` | the same plus CUDA graphs: one graph launch per step instead of hundreds to thousands of kernel launches | CPU launch overhead |
| `quantize="int8"` | W8A8 transformer linear layers on INT8 tensor cores (`sdscratch/kernels/int8.py`) | GEMM-heavy SDXL transformer blocks |
| `channels_last=True` | NHWC activations for cuDNN convolutions | convolutions |

Scripts: `scripts/profile_unet.py` (where the time goes), `scripts/benchmark_kernels.py` (the
GroupNorm kernel alone, vs PyTorch and Inductor), `scripts/benchmark_speed.py` (end-to-end ladder
with image PSNR against fp16). `sbatch hpc3/speed.slurm` runs all three.

## 1. Measure first

`profile_unet.py` runs one CFG-batched UNet call (batch 2) under `torch.profiler` and groups the
kernels by name into conv / GEMM / attention / norm / elementwise / Inductor-fused / copies. It
also reports:

- **GPU idle %**: 1 - (sum of kernel times) / (wall time). Time the GPU spends waiting for the CPU
  to launch the next kernel. This is the overhead CUDA graphs remove.
- **TFLOP/s**: FLOPs from `torch.utils.flop_counter` divided by wall time, against the A30's dense
  FP16 tensor-core peak of 165 TFLOP/s. This shows how far the step is from being compute-bound.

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

### Expected gain (analytic, before measuring)

Summing over all GroupNorm call sites of one UNet call (CFG batch 2, fp16), assuming nothing stays
in the A30's 24 MB L2 cache:

| UNet call | GroupNorm sites | traffic unfused | fused | at 933 GB/s |
|---|---:|---:|---:|---:|
| SDXL @ 1024 px | 46 | 3.31 GB | 1.86 GB | 3.6 ms -> 2.0 ms |
| SD 1.5 @ 512 px | 61 | 0.91 GB | 0.54 GB | 1.0 ms -> 0.6 ms |

At bandwidth speed, the norm path is under 2% of SDXL's 210 ms eager step. **The fused kernel
cannot speed up the SDXL UNet by more than a few percent**, unless PyTorch's GroupNorm runs well
below peak bandwidth (the profiler shows whether it does). The places where it can matter are:

- the **VAE decoder**, which runs in fp32 on 128-512 channels at up to 512 x 512 per tile;
- **small images**, where SD 1.5's step is short and fixed costs count for more.

This analysis is the reason for the profiler: it decides which kernel is worth writing.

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

Traffic: 2 reads + 1 write of x. The extra launches touch only kilobytes.

`group_norm_act` (in `sdscratch/kernels/norm.py`) uses the kernel only when it applies: CUDA
tensor, NCHW-contiguous, affine GroupNorm, no autograd. Everything else, channels_last included,
takes the original PyTorch path. That path is the original module code, so with `norm="torch"`
(the default) the diffusers parity results are unchanged. The op is registered with
`torch.library.custom_op`, so `torch.compile` treats it as one opaque node.

Correctness checks: `tests/test_kernels.py` compares the kernel against an fp32 reference in fp16,
bf16 and fp32. The cases include real model shapes, odd sizes with masked tails, groups of 80
channels, and groups split over 64 chunks.

## 3. torch.compile and CUDA graphs

- `compile="default"`: Inductor generates fused Triton kernels for the elementwise and normalisation
  ops between the cuDNN convolutions, cuBLAS GEMMs and attention.
- `compile="reduce-overhead"`: also records the compiled code as CUDA graphs and replays them, so
  the kernels of a step no longer have to be launched one by one from Python. The CUDA graph reuses
  its output buffers on the next replay, so `StableDiffusion._call_unet` copies the UNet output
  out. Without that copy, the multistep solvers' stored history would be silently overwritten.
- Constraints: offloading is rejected (its hooks move weights inside the forward pass), and shapes
  must not change. Compilation happens on the first call, so the benchmark reports it separately
  as warm-up time.

**Block-wise ("regional") compilation is the default** (`compile_scope="blocks"`). Each input,
middle and output block of the UNet is compiled as its own graph with `nn.Module.compile`. The
whole-UNet graph (`compile_scope="full"`) fails for SDXL on Python 3.10 with
`SystemError: excessive stack use: stack is 3368 deep`. CPython 3.10 refuses to compile a function
whose stack would be deeper than 3,000 entries. The likely source is that the whole-UNet graph takes
every weight tensor of SDXL's UNet (about 1,700) as an input. The largest SDXL block has only a few
hundred, so block-wise compilation stays far below the limit. It also compiles faster, and the
cost is that Inductor cannot fuse across block boundaries. The speed ladder runs both scopes.

## 4. INT8 (W8A8)

The A30 has INT8 tensor cores (330 dense TOP/s, twice its FP16 rate) but no FP8. `quantize="int8"`
replaces every `nn.Linear` inside the SpatialTransformers. These are the q/k/v/out projections, the
GEGLU feed-forward, and SDXL's linear proj_in/proj_out, and they hold most of SDXL's parameters.

- Weights: symmetric int8, one scale per output channel, quantized once.
- Activations: symmetric int8, one scale per token, quantized on every call.
- `torch._int_mm` multiplies int8 x int8 into exact int32 accumulators, which are then rescaled
  and returned in fp16.

The time-embedding MLPs see only `batch` rows, too few for the int8 GEMM, so they stay in fp16,
as do the convolutions and norms. In eager mode, quantizing the activations adds elementwise passes;
`torch.compile` fuses those passes. INT8 trades accuracy for speed and memory, so the benchmark
reports the image PSNR against fp16 alongside the time.

## 5. Reproduce

```bash
sbatch hpc3/speed.slurm                                          # everything below, ~2-4 h on an A30
python -m pytest -q tests/test_kernels.py                       # GPU tests need a GPU job
python scripts/benchmark_kernels.py                             # GroupNorm kernel vs PyTorch vs Inductor
python scripts/profile_unet.py --model sdxl --size 1024         # time by kernel category
python scripts/benchmark_speed.py --model sdxl --size 1024      # end-to-end ladder
python scripts/benchmark_speed.py --model sd15 --size 512
```
