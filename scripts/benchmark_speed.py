"""Speed ladder: how much time per denoising step each optimisation buys, and what it costs.

Each configuration runs in a fresh subprocess (clean CUDA allocator; a crash or OOM only loses
that row). It does one warm-up generation (which includes torch.compile and CUDA-graph capture),
then ``--repeats`` timed generations, and reports the median. Columns:

  UNet s/step       - denoising-loop time / steps (CFG on: one batch-2 UNet call per step)
  VAE s, total s    - decode time and end-to-end time of one image (text encoders included)
  peak VRAM         - torch.cuda.max_memory_allocated over the stages
  UNet weights      - bytes of the UNet's parameters + buffers (shows what INT8 saves)
  warm-up s         - first generation, i.e. compile/autotune cost paid once per process
  PSNR              - image vs the first row (fp16 eager), so changes to the picture are visible

  python scripts/benchmark_speed.py --model sdxl --size 1024 --steps 20
  python scripts/benchmark_speed.py --model sd15 --size 512 --steps 20
  python scripts/benchmark_speed.py --model sdxl --only 0 5 6        # a subset of rows (by index)
  python scripts/benchmark_speed.py --model sdxl --autotune          # also torch.compile max-autotune (slow)
"""

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Rows after 1 all include cuDNN autotuning (torch.backends.cudnn.benchmark) and are not cumulative.
# torch.compile rows compile each UNet block separately unless they say "full-UNet graph".
CUDNN = dict(cudnn_benchmark=True)
ROWS = [
    ("fp16 + SDPA, eager (baseline)", dict()),
    ("+ cuDNN autotuning", dict(CUDNN)),
    ("+ cuDNN autotuning + channels_last", dict(CUDNN, channels_last=True)),
    ("+ cuDNN autotuning + Triton GroupNorm", dict(CUDNN, norm="triton")),
    ("torch.compile", dict(CUDNN, compile="default")),
    ("torch.compile + CUDA graphs", dict(CUDNN, compile="reduce-overhead")),
    ("torch.compile + CUDA graphs + Triton GN", dict(CUDNN, compile="reduce-overhead", norm="triton")),
    ("torch.compile + CUDA graphs + channels_last", dict(CUDNN, compile="reduce-overhead", channels_last=True)),
    ("INT8 W8A8, eager", dict(CUDNN, quantize="int8")),
    ("INT8 W8A8 + torch.compile + CUDA graphs", dict(CUDNN, quantize="int8", compile="reduce-overhead")),
    ("torch.compile, one full-UNet graph", dict(CUDNN, compile="default", compile_scope="full")),
]
AUTOTUNE = [("torch.compile max-autotune", dict(CUDNN, compile="max-autotune"))]


def worker(cfg: dict) -> dict:
    import statistics
    import time
    import traceback

    import torch

    from sdscratch.kernels import module_bytes
    from sdscratch.pipeline import MemoryOptions, StableDiffusion

    torch.backends.cudnn.benchmark = bool(cfg.get("cudnn_benchmark"))
    mem = MemoryOptions(attention="sdpa", channels_last=bool(cfg.get("channels_last")),
                        norm=cfg.get("norm", "torch"), compile=cfg.get("compile", "none"),
                        quantize=cfg.get("quantize", "none"), compile_scope=cfg.get("compile_scope", "blocks"))
    result = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    try:
        import triton
        result["triton"] = triton.__version__
    except ImportError:
        pass
    try:
        pipe = StableDiffusion.from_pretrained(cfg["model"], checkpoint=cfg.get("checkpoint"), device="cuda",
                                               dtype=torch.float16, memory=mem)
        result["unet_weights_gib"] = module_bytes(pipe.unet) / 2**30
        kw = dict(height=cfg["size"], width=cfg["size"], sampler="dpm++2m", seed=0, progress=False)
        t0 = time.perf_counter()
        pipe(cfg["prompt"], steps=3, **kw)                 # compile / CUDA-graph capture / cuDNN autotune
        torch.cuda.synchronize()
        result["warmup_s"] = time.perf_counter() - t0
        runs = [pipe(cfg["prompt"], steps=cfg["steps"], **kw) for _ in range(cfg["repeats"])]
        per_step = [r.report.stages["unet"].seconds / cfg["steps"] for r in runs]
        vae = [r.report.stages["vae"].seconds for r in runs]
        total = [sum(v.seconds for v in r.report.stages.values()) for r in runs]
        os.makedirs(os.path.dirname(cfg["image"]), exist_ok=True)
        runs[-1].images[0].save(cfg["image"])
        result.update(status="ok", unet_s_per_step=statistics.median(per_step), unet_s_per_step_runs=per_step,
                      vae_s=statistics.median(vae), total_s=statistics.median(total),
                      peak_gb=max(r.report.peak_gb for r in runs))
    except torch.cuda.OutOfMemoryError as e:
        result.update(status="OOM", error=str(e).splitlines()[0][:200])
    except Exception as e:  # noqa: BLE001 - report and keep the ladder going
        traceback.print_exc()
        result.update(status="error", error=f"{type(e).__name__}: {e}"[:500])
    return result


def psnr(path_a: str, path_b: str):
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float64)
    mse = float(((a - b) ** 2).mean())
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["sd15", "sdxl"], default="sdxl")
    ap.add_argument("--checkpoint")
    ap.add_argument("--size", type=int)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--prompt", default="a photograph of a red fox in a snowy birch forest, golden hour, 85mm")
    ap.add_argument("--only", type=int, nargs="*",
                    help="row indices to run (row 0 is always added: it is the reference)")
    ap.add_argument("--autotune", action="store_true", help="add torch.compile mode=max-autotune (long compile)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="keep rows already saved in <out>.partial.json (after a preempted job)")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.worker:
        print("RESULT " + json.dumps(worker(json.loads(a.worker))), flush=True)
        return

    size = a.size or (1024 if a.model == "sdxl" else 512)
    out = a.out or os.path.join(ROOT, "results", f"speed_{a.model}_{size}")
    rows_all = ROWS + (AUTOTUNE if a.autotune else [])
    idx = sorted(set([0] + list(a.only))) if a.only else list(range(len(rows_all)))
    partial = out + ".partial.json"            # rewritten after every row, deleted at the end
    done = {}
    if a.resume and os.path.exists(partial):
        with open(partial) as f:
            done = {r["index"]: r for r in json.load(f)}
        print(f"resuming: rows {sorted(done)} already done", flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = []
    for i in idx:
        name, opts = rows_all[i]
        if i in done and done[i].get("config") == name:
            rows.append(done[i])
            continue
        cfg = dict(opts, model=a.model, checkpoint=a.checkpoint, size=size, steps=a.steps, repeats=a.repeats,
                   prompt=a.prompt, image=os.path.join(out + "_images", f"{i}.png"))
        print(f"\n=== [{i}] {name}", flush=True)
        proc = subprocess.run([sys.executable, __file__, "--worker", json.dumps(cfg)], capture_output=True, text=True)
        line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
        res = json.loads(line[-1][7:]) if line else {"status": "crashed", "error": proc.stderr[-800:]}
        if res.get("status") != "ok" and proc.stderr:
            res["stderr_tail"] = proc.stderr[-2000:]
        res.update(config=name, index=i, image=cfg["image"])
        rows.append(res)
        with open(partial, "w") as f:
            json.dump(rows, f, indent=1)
        print({k: res.get(k) for k in ("status", "unet_s_per_step", "vae_s", "total_s", "peak_gb", "warmup_s",
                                        "error")}, flush=True)

    base = rows[0] if rows and rows[0]["status"] == "ok" else None
    for r in rows:
        if base and r["status"] == "ok":
            r["speedup"] = base["unet_s_per_step"] / r["unet_s_per_step"]
            r["psnr_db"] = psnr(base["image"], r["image"])

    with open(out + ".json", "w") as f:
        json.dump(rows, f, indent=1)
    if os.path.exists(partial):
        os.remove(partial)

    meta = next((r for r in rows if r.get("gpu")), {})
    lines = [f"**{a.model.upper()} {size}x{size}, {a.steps} DPM-Solver++(2M) steps, CFG on, fp16, "
             f"median of {a.repeats} runs. GPU: {meta.get('gpu', '?')}, torch {meta.get('torch', '?')}, "
             f"triton {meta.get('triton', '-')}**", "",
             "| # | Configuration | UNet s/step | Speed-up | VAE s | Total s | Peak VRAM (GiB) | UNet weights (GiB) "
             "| Warm-up s | PSNR vs baseline (dB) | Status |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        if r["status"] == "ok":
            p = r.get("psnr_db")
            ptxt = "-" if p is None else ("identical" if p == float("inf") else f"{p:.1f}")
            lines.append(f"| {r['index']} | {r['config']} | {r['unet_s_per_step']:.3f} | {r.get('speedup', 1):.2f}x "
                         f"| {r['vae_s']:.2f} | {r['total_s']:.2f} | {r['peak_gb']:.2f} | {r['unet_weights_gib']:.2f} "
                         f"| {r['warmup_s']:.0f} | {ptxt} | ok |")
        else:
            lines.append(f"| {r['index']} | {r['config']} | - | - | - | - | - | - | - | - | {r['status']} |")
    with open(out + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ok = [r for r in rows if r["status"] == "ok"][::-1]
        if ok:
            fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(ok) + 1.3))
            vals = [1000 * r["unet_s_per_step"] for r in ok]
            bars = ax.barh([r["config"] for r in ok], vals, color="#4e79a7")
            for b, r in zip(bars, ok):
                ax.text(b.get_width() * 1.01, b.get_y() + b.get_height() / 2,
                        f"{1000 * r['unet_s_per_step']:.0f} ms ({r.get('speedup', 1):.2f}x)", va="center", fontsize=8)
            ax.set_xlim(0, max(vals) * 1.3)
            ax.set_xlabel("UNet time per denoising step (ms, CFG batch 2) - lower is better")
            ax.set_title(f"{a.model.upper()} {size}x{size} on {meta.get('gpu', '?')}")
            fig.tight_layout()
            fig.savefig(out + ".png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
