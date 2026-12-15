"""Where does one UNet step spend its GPU time? A torch.profiler breakdown by kernel category.

For each configuration (fresh subprocess each): load the model, warm up, then time and profile
``--iters`` CFG-batched UNet calls (batch 2) on random latents at ``--size``. Reported per step:

  wall ms         time per UNet call with synchronisation (what the user waits for)
  GPU busy ms     sum of kernel times; wall - busy = time the GPU sat idle waiting for the CPU to
                  launch work (what CUDA graphs remove)
  launches        CUDA kernels per UNet call
  per category    GPU ms and share for conv / GEMM / attention / norm / elementwise /
                  Inductor-fused / copies / other (categorised by kernel name, so approximate)
  TFLOP/s         model FLOPs (torch.utils.flop_counter, eager fp16 run) / time, and % of the
                  GPU's dense FP16 tensor-core peak

  python scripts/profile_unet.py --model sdxl --size 1024
  python scripts/profile_unet.py --model sd15 --size 512 --configs eager triton compile
"""

import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CONFIGS = {
    "eager": dict(),
    "channels_last": dict(channels_last=True),
    "triton": dict(norm="triton"),
    "compile": dict(compile="default"),
    "int8": dict(quantize="int8"),
}
# first match wins; names are lower-cased first
CATEGORIES = [
    ("attention", r"flash|fmha|attention|attn"),
    ("norm", r"norm|moments|fusedparams|_gn_|welford"),
    ("conv", r"conv|fprop|dgrad|wgrad|implicit|winograd|nchwtonhwc|nhwctonchw|cudnn"),
    ("gemm", r"gemm|gemv|cutlass|xmma|s16816|s1688|imma|triton_tem|_int_mm|matmul"),
    ("copy", r"memcpy|memset|copy|catarray|cat_|transpose"),
    ("inductor fused", r"^triton_"),
    ("elementwise", r"elementwise|vectorized|unrolled|reduce|silu|gelu|sigmoid|softmax"),
]
ORDER = [c for c, _ in CATEGORIES] + ["other"]


def categorise(name: str) -> str:
    low = name.lower()
    for cat, pat in CATEGORIES:
        if re.search(pat, low):
            return cat
    return "other"


def kernel_events(prof):
    """(name, total GPU us, count) for every device-side event in the profile."""
    out = []
    for e in prof.key_averages():
        if "CUDA" not in str(getattr(e, "device_type", "")):
            continue
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = getattr(e, "self_cuda_time_total", 0.0)
        out.append((e.key, float(t), int(e.count)))
    return out


def worker(cfg: dict) -> dict:
    import time
    import traceback

    import torch
    from torch.profiler import ProfilerActivity, profile

    from sdscratch.pipeline import MemoryOptions, StableDiffusion

    torch.backends.cudnn.benchmark = True
    res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    try:
        mem = MemoryOptions(channels_last=bool(cfg.get("channels_last")), norm=cfg.get("norm", "torch"),
                            compile=cfg.get("compile", "none"), quantize=cfg.get("quantize", "none"))
        pipe = StableDiffusion.from_pretrained(cfg["model"], checkpoint=cfg.get("checkpoint"), device="cuda",
                                               dtype=torch.float16, memory=mem)
        ucfg = pipe.spec.unet
        lat = cfg["size"] // pipe.spec.vae.downsample_factor
        g = torch.Generator("cpu").manual_seed(0)
        x = torch.randn(2, ucfg.in_channels, lat, lat, generator=g).to("cuda", torch.float16)
        if cfg.get("channels_last"):
            x = x.contiguous(memory_format=torch.channels_last)
        t = torch.full((2,), 500.0, device="cuda")
        ctx = torch.randn(2, 77, ucfg.context_dim, generator=g).to("cuda", torch.float16)
        y = None
        if ucfg.adm_in_channels:
            y = torch.randn(2, ucfg.adm_in_channels, generator=g).to("cuda", torch.float16)
        call = pipe._call_unet
        with torch.no_grad():
            if cfg.get("count_flops"):
                from torch.utils.flop_counter import FlopCounterMode
                with FlopCounterMode(display=False) as fc:
                    pipe.unet(x, t, ctx, y)
                res["flops"] = fc.get_total_flops()
            for _ in range(cfg["warmup"]):
                call(x, t, ctx, y)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(cfg["iters"]):
                call(x, t, ctx, y)
            torch.cuda.synchronize()
            res["wall_ms"] = 1000 * (time.perf_counter() - t0) / cfg["iters"]
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(cfg["iters"]):
                    call(x, t, ctx, y)
                torch.cuda.synchronize()
        events = kernel_events(prof)
        if not events:
            raise RuntimeError("the profiler returned no CUDA kernel events")
        cats = {c: {"ms": 0.0, "launches": 0} for c in ORDER}
        unknown = {}
        for name, us, count in events:
            c = categorise(name)
            cats[c]["ms"] += us / 1000 / cfg["iters"]
            cats[c]["launches"] += count / cfg["iters"]
            if c == "other":
                unknown[name[:160]] = unknown.get(name[:160], 0.0) + us / 1000 / cfg["iters"]
        res["busy_ms"] = sum(v["ms"] for v in cats.values())
        res["launches"] = sum(v["launches"] for v in cats.values())
        res["categories"] = cats
        res["top_kernels"] = sorted(((n[:160], us / 1000 / cfg["iters"], c / cfg["iters"]) for n, us, c in events),
                                    key=lambda r: -r[1])[:25]
        res["uncategorised"] = sorted(unknown.items(), key=lambda kv: -kv[1])[:15]
        trace_dir = os.path.join(ROOT, "outputs", "profiles")
        os.makedirs(trace_dir, exist_ok=True)
        prof.export_chrome_trace(os.path.join(trace_dir, f"{cfg['model']}_{cfg['size']}_{cfg['name']}.json"))
        res["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        res.update(status="error", error=f"{type(e).__name__}: {e}"[:500])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["sd15", "sdxl"], default="sdxl")
    ap.add_argument("--checkpoint")
    ap.add_argument("--size", type=int)
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--peak-tflops", type=float, help="override the datasheet FP16 tensor-core peak")
    ap.add_argument("--out")
    ap.add_argument("--resume", action="store_true",
                    help="keep configs already saved in <out>.partial.json (after a preempted job)")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.worker:
        print("RESULT " + json.dumps(worker(json.loads(a.worker))), flush=True)
        return

    from sdscratch.gpuinfo import gpu_peaks

    size = a.size or (1024 if a.model == "sdxl" else 512)
    out = a.out or os.path.join(ROOT, "results", f"profile_{a.model}_{size}")
    configs = list(a.configs)
    if "eager" in configs:                      # eager first: its FLOP count is used for every row
        configs.remove("eager")
        configs.insert(0, "eager")
    partial = out + ".partial.json"
    results, flops = {}, None
    if a.resume and os.path.exists(partial):
        with open(partial) as f:
            results = json.load(f)
        flops = next((r["flops"] for r in results.values() if r.get("flops")), None)
        print(f"resuming: {sorted(results)} already done", flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for name in configs:
        if name in results:
            continue
        cfg = dict(CONFIGS[name], name=name, model=a.model, checkpoint=a.checkpoint, size=size,
                   warmup=a.warmup, iters=a.iters, count_flops=(name == "eager"))
        print(f"\n=== {name}", flush=True)
        proc = subprocess.run([sys.executable, __file__, "--worker", json.dumps(cfg)], capture_output=True, text=True)
        line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
        r = json.loads(line[-1][7:]) if line else {"status": "crashed", "error": proc.stderr[-800:]}
        if r.get("status") != "ok" and proc.stderr:
            r["stderr_tail"] = proc.stderr[-2000:]
        flops = r.get("flops", flops)
        results[name] = r
        with open(partial, "w") as f:
            json.dump(results, f, indent=1)
        print({k: r.get(k) for k in ("status", "wall_ms", "busy_ms", "launches", "error")}, flush=True)

    gpu = next((r["gpu"] for r in results.values() if r.get("gpu")), "?")
    peak = a.peak_tflops or gpu_peaks(gpu)[0]
    with open(out + ".json", "w") as f:
        json.dump({"gpu": gpu, "peak_fp16_tflops": peak, "flops_per_step": flops, "configs": results}, f, indent=1)
    if os.path.exists(partial):
        os.remove(partial)

    ok = [(n, r) for n, r in results.items() if r.get("status") == "ok"]
    lines = [f"**{a.model.upper()} UNet, {size}x{size}, one CFG-batched call (batch 2), fp16. GPU: {gpu}"
             + (f", FLOPs per call {flops / 1e12:.2f} T" if flops else "") + "**", "",
             "| Config | wall ms | GPU busy ms | GPU idle | launches | " + " | ".join(ORDER)
             + " | TFLOP/s (wall) | % of FP16 peak |",
             "|---|---:|---:|---:|---:|" + "---:|" * len(ORDER) + "---:|---:|"]
    for n, r in ok:
        idle = max(0.0, 1 - r["busy_ms"] / r["wall_ms"])
        cells = " | ".join(f"{r['categories'][c]['ms']:.1f} ({100 * r['categories'][c]['ms'] / r['busy_ms']:.0f}%)"
                           for c in ORDER)
        tf = flops / (r["wall_ms"] / 1000) / 1e12 if flops else None
        tf_txt = f"{tf:.1f}" if tf else "-"
        pct_txt = f"{100 * tf / peak:.0f}%" if (tf and peak) else "-"
        lines.append(f"| {n} | {r['wall_ms']:.1f} | {r['busy_ms']:.1f} | {100 * idle:.0f}% | {r['launches']:.0f} | "
                     f"{cells} | {tf_txt} | {pct_txt} |")
    for n, r in results.items():
        if r.get("status") != "ok":
            lines.append(f"| {n} | {r.get('status')}: {r.get('error', '')[:80]} |")
    lines += ["", "Times are GPU ms per UNet call (share of GPU busy time). Categories come from kernel names "
              "(see `CATEGORIES` in scripts/profile_unet.py); unmatched names are listed in the JSON."]
    with open(out + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if ok:
            fig, ax = plt.subplots(figsize=(8.5, 0.6 * len(ok) + 1.6))
            left = [0.0] * len(ok)
            colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7", "#9c755f"]
            for ci, c in enumerate(ORDER):
                vals = [r["categories"][c]["ms"] for _, r in ok]
                ax.barh([n for n, _ in ok], vals, left=left, color=colors[ci % len(colors)], label=c)
                left = [lft + v for lft, v in zip(left, vals)]
            for i, (_, r) in enumerate(ok):
                ax.plot([r["wall_ms"]] * 2, [i - 0.4, i + 0.4], c="k", lw=1.5)
            ax.set_xlabel("ms per UNet call (bars: GPU kernel time by category; black tick: wall time)")
            ax.set_title(f"{a.model.upper()} UNet {size}x{size} on {gpu}")
            ax.invert_yaxis()
            ax.legend(fontsize=7, ncol=3, loc="lower right")
            fig.tight_layout()
            fig.savefig(out + ".png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
