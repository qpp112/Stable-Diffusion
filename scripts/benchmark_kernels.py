"""Micro-benchmark: fused Triton GroupNorm(+bias)+SiLU vs PyTorch eager vs torch.compile (Inductor).

The shapes are GroupNorm inputs that occur in the SDXL / SD 1.5 UNets (CFG batch 2) and in the VAE
decoder (fp32, 512-px tiles). For each shape and version:

  time        median over --iters calls, L2 cache flushed before each call (as triton.testing does)
  eff. GB/s   (bytes of x read once + bytes of y written once) / time. This is the traffic of an ideal
              one-pass op, so dividing by the GPU's peak DRAM bandwidth gives % of the memory roofline.
  rel. err    max |out - fp32 reference| / max |reference|

  python scripts/benchmark_kernels.py
  python scripts/benchmark_kernels.py --no-compile        # skip the Inductor column (faster)
"""

import argparse
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# (label, (N, C, H, W), dtype, groups, eps, has time-embedding bias)
SHAPES = [
    ("SDXL UNet lvl 0 @1024, ResBlock", (2, 320, 128, 128), "fp16", 32, 1e-5, True),
    ("SDXL UNet lvl 1 @1024, ResBlock", (2, 640, 64, 64), "fp16", 32, 1e-5, True),
    ("SDXL UNet lvl 2 @1024, ResBlock", (2, 1280, 32, 32), "fp16", 32, 1e-5, True),
    ("SDXL UNet decoder skip-concat", (2, 2560, 32, 32), "fp16", 32, 1e-5, False),
    ("SD 1.5 UNet lvl 0 @512, ResBlock", (2, 320, 64, 64), "fp16", 32, 1e-5, True),
    ("SD 1.5 UNet lvl 3 @512, ResBlock", (2, 1280, 8, 8), "fp16", 32, 1e-5, True),
    ("VAE decoder 512 ch @256 px (fp32)", (1, 512, 256, 256), "fp32", 32, 1e-6, False),
    ("VAE decoder 256 ch @512 px (fp32)", (1, 256, 512, 512), "fp32", 32, 1e-6, False),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--peak-gbps", type=float, help="override the datasheet DRAM bandwidth")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "kernels_groupnorm"))
    a = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from sdscratch.gpuinfo import gpu_peaks
    from sdscratch.kernels import group_norm_act, reference_group_norm_act, set_norm_backend, triton_available

    if not triton_available():
        sys.exit("needs a CUDA GPU with Triton")
    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    peak = a.peak_gbps or gpu_peaks(gpu)[2]
    dtypes = {"fp16": torch.float16, "fp32": torch.float32}
    flush = torch.empty(256 * 2**20, dtype=torch.int8, device=dev)    # larger than any L2 cache

    def bench(fn):
        for _ in range(5):
            fn()
        times = []
        for _ in range(a.iters):
            flush.zero_()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) * 1e-3)
        return statistics.median(times)

    def eager(x, gn, b):
        if b is not None:
            x = x + b[:, :, None, None]
        return F.silu(gn(x))

    compiled = None if a.no_compile else torch.compile(eager, dynamic=False)
    rows = []
    for label, shape, dt, groups, eps, has_bias in SHAPES:
        torch.manual_seed(0)
        dtype = dtypes[dt]
        n, c, h, w = shape
        x = (torch.randn(shape, device=dev) * 1.5 + 0.3).to(dtype)
        gn = nn.GroupNorm(groups, c, eps=eps).to(dev, dtype)
        with torch.no_grad():
            gn.weight.copy_(torch.rand(c, device=dev) + 0.5)
            gn.bias.copy_(torch.randn(c, device=dev) * 0.1)
        b = torch.randn(n, c, device=dev, dtype=dtype) if has_bias else None
        ref = reference_group_norm_act(x, gn, b, silu=True)
        nbytes = 2 * x.numel() * x.element_size()
        row = {"shape": label, "nchw": list(shape), "dtype": dt, "bias": has_bias, "bytes": nbytes}

        versions = [("pytorch", lambda: eager(x, gn, b))]
        if compiled is not None:
            torch._dynamo.reset()      # fresh compile per shape (avoids hitting the recompile limit)
            versions.append(("inductor", lambda: compiled(x, gn, b)))
        versions.append(("triton", lambda: group_norm_act(x, gn, b, silu=True)))
        with torch.no_grad():
            for name, fn in versions:
                set_norm_backend("triton" if name == "triton" else "torch")
                out = fn()
                err = ((out.float() - ref).abs().max() / ref.abs().max()).item()
                t = bench(fn)
                row[name] = {"us": t * 1e6, "gbps": nbytes / t / 1e9, "rel_err": err}
        set_norm_backend("torch")
        rows.append(row)
        print(label, {k: row[k] for k in ("pytorch", "inductor", "triton") if k in row}, flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out + ".json", "w") as f:
        json.dump({"gpu": gpu, "torch": torch.__version__, "peak_gbps": peak, "rows": rows}, f, indent=1)

    names = [k for k in ("pytorch", "inductor", "triton") if k in rows[0]]
    head = " | ".join(f"{k} us (GB/s)" for k in names)
    lines = [f"**GroupNorm + bias + SiLU, GPU: {gpu}"
             + (f" (peak DRAM {peak:.0f} GB/s)" if peak else "") + f", torch {torch.__version__}**", "",
             f"| Shape | N x C x H x W | dtype | {head} | Triton vs PyTorch | Triton % of peak BW | Triton rel. err |",
             "|---|---|---|" + "---:|" * len(names) + "---:|---:|---:|"]
    for r in rows:
        cells = " | ".join(f"{r[k]['us']:.0f} ({r[k]['gbps']:.0f})" for k in names)
        pct = f"{100 * r['triton']['gbps'] / peak:.0f}%" if peak else "-"
        lines.append(f"| {r['shape']} | {'x'.join(map(str, r['nchw']))} | {r['dtype']} | {cells} | "
                     f"{r['pytorch']['us'] / r['triton']['us']:.2f}x | {pct} | {r['triton']['rel_err']:.1e} |")
    with open(a.out + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
