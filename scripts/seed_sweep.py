"""Render one prompt at many seeds in several configurations; contact sheets + PSNR across seeds.

Two uses:
  * picking a showcase seed honestly: look at all seeds side by side instead of the first one
    (seed 0 of the fox prompt gives a fox with only three visible legs);
  * a sturdier quality check than one image: PSNR of each configuration against fp16 eager,
    summarised over every seed (mean / min / max).

Configurations match rows of scripts/benchmark_speed.py:
  fp16     fp16 + SDPA, eager                  (row 0, the reference)
  compile  cuDNN autotuning + torch.compile    (row 4)
  int8     cuDNN autotuning + INT8 W8A8, eager (row 8; same picture as INT8 + compile)
  gallery  the `balanced` preset used for the README gallery (model offload + tiled VAE)

Each configuration runs in its own process; images already on disk are skipped, so a preempted job
can simply be resubmitted.

  python scripts/seed_sweep.py --model sdxl --tag sdxl_bench --configs fp16 compile int8 --seeds 16
  python scripts/seed_sweep.py --model sdxl --tag sdxl_gallery --configs gallery --steps 25 \\
      --prompt "a red fox in a snowy birch forest, golden hour, 85mm photograph"
"""

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CONFIGS = {
    "fp16": dict(),
    "compile": dict(cudnn_benchmark=True, compile="default"),
    "int8": dict(cudnn_benchmark=True, quantize="int8"),
    "gallery": dict(preset="balanced"),
}


def worker(cfg: dict) -> dict:
    import time

    import torch

    from sdscratch.pipeline import PRESETS, MemoryOptions, StableDiffusion

    opts = CONFIGS[cfg["config"]]
    torch.backends.cudnn.benchmark = bool(opts.get("cudnn_benchmark"))
    if opts.get("preset"):
        mem = PRESETS[opts["preset"]]
    else:
        mem = MemoryOptions(attention="sdpa", compile=opts.get("compile", "none"),
                            quantize=opts.get("quantize", "none"))
    todo = [s for s in cfg["seeds"] if not os.path.exists(cfg["pattern"].format(seed=s))]
    if not todo:
        return {"status": "ok", "generated": 0}
    pipe = StableDiffusion.from_pretrained(cfg["model"], checkpoint=cfg.get("checkpoint"), device="cuda",
                                           dtype=torch.float16, memory=mem)
    t0 = time.perf_counter()
    for seed in todo:
        res = pipe(cfg["prompt"], steps=cfg["steps"], height=cfg["size"], width=cfg["size"],
                   sampler="dpm++2m", seed=seed, progress=False)
        path = cfg["pattern"].format(seed=seed)
        tmp = path + ".tmp.png"
        res.images[0].save(tmp)
        os.replace(tmp, path)                  # never leave a half-written image behind a preemption
        print(f"seed {seed} done ({time.perf_counter() - t0:.0f} s)", flush=True)
    return {"status": "ok", "generated": len(todo)}


def psnr(path_a: str, path_b: str) -> float:
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float64)
    mse = float(((a - b) ** 2).mean())
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def contact_sheet(paths: dict, out: str, labels: dict, cols: int = 4, thumb: int = 256) -> None:
    from PIL import Image, ImageDraw

    seeds = sorted(paths)
    rows = -(-len(seeds) // cols)
    sheet = Image.new("RGB", (cols * thumb, rows * (thumb + 18)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, s in enumerate(seeds):
        x, y = (i % cols) * thumb, (i // cols) * (thumb + 18)
        sheet.paste(Image.open(paths[s]).convert("RGB").resize((thumb, thumb), Image.LANCZOS), (x, y + 18))
        draw.text((x + 4, y + 3), labels.get(s, f"seed {s}"), fill="black")
    sheet.save(out, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["sd15", "sdxl"], default="sdxl")
    ap.add_argument("--checkpoint")
    ap.add_argument("--tag", help="name of this sweep (output folder and results file); required")
    ap.add_argument("--configs", nargs="+", default=["fp16"], choices=list(CONFIGS))
    ap.add_argument("--prompt", default="a photograph of a red fox in a snowy birch forest, golden hour, 85mm")
    ap.add_argument("--seeds", type=int, default=16, help="seeds 0 .. N-1")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--size", type=int)
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.worker:      # the per-configuration subprocess: gets everything from the JSON, not from flags
        print("RESULT " + json.dumps(worker(json.loads(a.worker))), flush=True)
        return
    if not a.tag:
        ap.error("--tag is required")

    size = a.size or (1024 if a.model == "sdxl" else 512)
    base = os.path.join(ROOT, "outputs", "seed_sweep", a.tag)
    seeds = list(range(a.seeds))
    failed = []
    for name in a.configs:
        os.makedirs(os.path.join(base, name), exist_ok=True)
        cfg = dict(config=name, model=a.model, checkpoint=a.checkpoint, prompt=a.prompt, steps=a.steps,
                   size=size, seeds=seeds, pattern=os.path.join(base, name, "{seed:02d}.png"))
        print(f"\n=== {a.tag}: {name}", flush=True)
        proc = subprocess.run([sys.executable, __file__, "--worker", json.dumps(cfg)], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(proc.stdout[-3000:], flush=True)
        if proc.returncode != 0:
            failed.append(name)

    # contact sheets, and PSNR of every configuration against fp16 for each seed
    summary = {"tag": a.tag, "model": a.model, "prompt": a.prompt, "steps": a.steps, "size": size,
               "seeds": seeds, "configs": {}}
    for name in a.configs:
        paths = {s: os.path.join(base, name, f"{s:02d}.png") for s in seeds}
        paths = {s: p for s, p in paths.items() if os.path.exists(p)}
        if not paths:
            continue
        labels, per_seed = {}, {}
        if name != "fp16" and "fp16" in a.configs:
            for s, p in paths.items():
                ref = os.path.join(base, "fp16", f"{s:02d}.png")
                if os.path.exists(ref):
                    per_seed[s] = psnr(ref, p)
                    labels[s] = f"seed {s}: {per_seed[s]:.1f} dB"
        contact_sheet(paths, os.path.join(base, f"{name}_sheet.jpg"), labels)
        entry = {"images": len(paths)}
        if per_seed:
            vals = [v for v in per_seed.values() if v != float("inf")] or [float("inf")]
            entry.update(psnr_per_seed=per_seed, psnr_mean=sum(vals) / len(vals), psnr_min=min(vals),
                         psnr_max=max(vals))
        summary["configs"][name] = entry

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", f"seed_sweep_{a.tag}")
    with open(out + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    lines = [f"**{a.model.upper()} {size}x{size}, {a.steps} DPM-Solver++(2M) steps, seeds 0-{a.seeds - 1}: "
             f"\"{a.prompt}\"**", "", "| Config | images | PSNR vs fp16, mean (dB) | min | max |",
             "|---|---:|---:|---:|---:|"]
    for name, e in summary["configs"].items():
        if "psnr_mean" in e:
            lines.append(f"| {name} | {e['images']} | {e['psnr_mean']:.1f} | {e['psnr_min']:.1f} "
                         f"| {e['psnr_max']:.1f} |")
        else:
            lines.append(f"| {name} | {e['images']} | - | - | - |")
    with open(out + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if failed:
        sys.exit(f"configs with errors: {failed}")


if __name__ == "__main__":
    main()
