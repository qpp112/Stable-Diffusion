#!/bin/bash
# Speed study (docs/performance.md):   sbatch hpc3/speed.slurm
# GPU tests -> GroupNorm kernel micro-benchmark -> profiler breakdowns -> end-to-end speed ladders.
#
# free-gpu jobs can be preempted at any moment. This script is safe to resubmit unchanged:
# finished steps leave a marker in outputs/speed_done/ and are skipped, and the profiler and
# ladders resume config by config from results/*.partial.json. Start over: rm -r outputs/speed_done
# Chain several submissions so each preemption resumes automatically (see hpc3/README.md).
#SBATCH --job-name=sd-speed
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A30:1             # same GPU as the README's memory numbers; use gpu:1 if the queue is long
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00              # ~1-2 h of GPU time in total
#SBATCH --output=slurm-%x-%j.out

module load python/3.10.2            # before `set -u`: Lmod scripts can trip on unset variables
set -uo pipefail                     # no -e: one failed step should not stop the others
source ${ENV_DIR:-/pub/$USER/envs/sdscratch}/bin/activate
cd "$SLURM_SUBMIT_DIR"
export TRITON_CACHE_DIR=/pub/$USER/.cache/triton           # keep compiler caches off the $HOME quota
export TORCHINDUCTOR_CACHE_DIR=/pub/$USER/.cache/inductor
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch, triton; print('torch', torch.__version__, '| triton', triton.__version__)"

DONE=outputs/speed_done
mkdir -p "$DONE"
step() {                             # step <name> <command...>: run once; a marker records success
    local name=$1; shift
    if [ -f "$DONE/$name" ]; then echo "=== skip $name (done)"; return; fi
    echo "=== $name"
    "$@" && touch "$DONE/$name"
}

step tests     python -m pytest -q tests/test_kernels.py tests/test_models.py
step kernels   python scripts/benchmark_kernels.py
step prof_sdxl python scripts/profile_unet.py --model sdxl --size 1024 --resume
step prof_sd15 python scripts/profile_unet.py --model sd15 --size 512 --resume
step speed_sd15 python scripts/benchmark_speed.py --model sd15 --size 512 --steps 20 --resume
step speed_sdxl python scripts/benchmark_speed.py --model sdxl --size 1024 --steps 20 --resume
# max-autotune (add --autotune) compiles for 30+ min, longer than free-gpu jobs usually survive.
