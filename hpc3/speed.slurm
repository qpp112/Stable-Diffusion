#!/bin/bash
# Speed study (docs/performance.md):   sbatch hpc3/speed.slurm
# GPU tests -> GroupNorm kernel micro-benchmark -> profiler breakdowns -> end-to-end speed ladders.
# Each script writes its own results/ files, so a preempted job only loses the step that was running.
#SBATCH --job-name=sd-speed
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A30:1             # same GPU as the README's memory numbers; use gpu:1 if the queue is long
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00              # ~2-4 h expected; torch.compile max-autotune is the slow part
#SBATCH --output=slurm-%x-%j.out

module load python/3.10.2            # before `set -u`: Lmod scripts can trip on unset variables
set -uo pipefail                     # no -e: one failed step should not stop the others
source ${ENV_DIR:-/pub/$USER/envs/sdscratch}/bin/activate
cd "$SLURM_SUBMIT_DIR"
export TRITON_CACHE_DIR=/pub/$USER/.cache/triton           # keep compiler caches off the $HOME quota
export TORCHINDUCTOR_CACHE_DIR=/pub/$USER/.cache/inductor
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch, triton; print('torch', torch.__version__, '| triton', triton.__version__)"

python -m pytest -q tests/test_kernels.py tests/test_models.py
python scripts/benchmark_kernels.py
python scripts/profile_unet.py --model sdxl --size 1024
python scripts/profile_unet.py --model sd15 --size 512
python scripts/benchmark_speed.py --model sd15 --size 512 --steps 20
python scripts/benchmark_speed.py --model sdxl --size 1024 --steps 20 --autotune
