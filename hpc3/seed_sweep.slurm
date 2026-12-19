#!/bin/bash
# Seed sweep for the showcase images (scripts/seed_sweep.py):   sbatch hpc3/seed_sweep.slurm
# Renders the fox prompts at seeds 0-15: the README gallery settings, and the benchmark settings in
# fp16 / torch.compile / INT8. Resumable: finished images are skipped, finished steps leave a marker
# in outputs/sweep_done/. ~15-20 min of GPU time; chain submissions like hpc3/speed.slurm.
#SBATCH --job-name=sd-sweep
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

module load python/3.10.2            # before `set -u`: Lmod scripts can trip on unset variables
set -uo pipefail
source ${ENV_DIR:-/pub/$USER/envs/sdscratch}/bin/activate
cd "$SLURM_SUBMIT_DIR"
export TRITON_CACHE_DIR=/pub/$USER/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=/pub/$USER/.cache/inductor

DONE=outputs/sweep_done
mkdir -p "$DONE"
step() {
    local name=$1; shift
    if [ -f "$DONE/$name" ]; then echo "=== skip $name (done)"; return; fi
    echo "=== $name"
    "$@" && touch "$DONE/$name"
}

step sdxl_gallery python scripts/seed_sweep.py --model sdxl --tag sdxl_gallery --configs gallery --steps 25 \
    --prompt "a red fox in a snowy birch forest, golden hour, 85mm photograph"
step sd15_bench python scripts/seed_sweep.py --model sd15 --tag sd15_bench --configs fp16 compile int8
step sdxl_bench python scripts/seed_sweep.py --model sdxl --tag sdxl_bench --configs fp16 compile int8
