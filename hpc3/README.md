# Running on UCI HPC3

Login needs the campus network or the UCI VPN, plus a DUO push (or an SSH key with a passphrase).
`free-gpu` is free for everyone but jobs can be preempted; `gpu` needs a lab GPU account.
Docs: https://rcic.uci.edu/slurm/slurm.html

## One-time setup

`$HOME` has a 50 GB quota and PyTorch's CUDA wheels plus pip's cache take several GB, so the
virtualenv, the pip cache, the model weights (~11 GB) and the repo itself all live in `/pub/$USER`.

```bash
ssh <ucinetid>@hpc3.rcic.uci.edu
srun -c 4 -p free --mem=16G --pty /bin/bash -i        # build on a compute node, not the login node

echo 'export PIP_CACHE_DIR=/pub/$USER/.cache/pip' >> ~/.bashrc
echo 'export HF_HOME=/pub/$USER/hf_cache' >> ~/.bashrc
echo 'export ENV_DIR=/pub/$USER/envs/sdscratch' >> ~/.bashrc
source ~/.bashrc
mkdir -p /pub/$USER/envs $PIP_CACHE_DIR $HF_HOME

module load python/3.10.2
cd /pub/$USER
git clone https://github.com/qpp112/Stable-Diffusion.git
cd Stable-Diffusion
python3 -m venv $ENV_DIR
source $ENV_DIR/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"
exit
```

(`bash hpc3/setup_env.sh` does the same thing.) Check your home usage with `df -h ~`.

## Interactive GPU session (first run / debugging)

```bash
srun -p free-gpu --gres=gpu:1 -c 4 --mem=32G -t 02:00:00 --pty /bin/bash -i
module load python/3.10.2
source $ENV_DIR/bin/activate
cd /pub/$USER/Stable-Diffusion

python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest -q
python scripts/generate.py --model sd15 --prompt "a lighthouse on a cliff at dusk, oil painting"
python scripts/generate.py --model sdxl --prompt "a red fox in a snowy birch forest, golden hour" --preset balanced
python scripts/parity_check.py --model sd15        # optional: pip install diffusers transformers accelerate
```

## Batch jobs

```bash
cd /pub/$USER/Stable-Diffusion
sbatch hpc3/benchmark.slurm          # tests + toy study + memory ladders + sampler comparisons (several hours)
sbatch hpc3/generate.slurm "a watercolor fox in a snowy forest"
squeue -u $USER                      # job status
tail -f slurm-sd-scratch-bench-<jobid>.out
```

### Speed study (`docs/performance.md`)

Run the GPU tests interactively first (about 5 minutes); they catch a broken kernel before a long job:

```bash
srun -p free-gpu --gres=gpu:1 -c 4 --mem=32G -t 01:00:00 --pty /bin/bash -i
module load python/3.10.2 && source $ENV_DIR/bin/activate && cd /pub/$USER/Stable-Diffusion
python -m pytest -q tests/test_kernels.py          # GPU tests run here; they are skipped on CPU
python scripts/benchmark_kernels.py --no-compile   # 1-minute sanity check of the Triton kernel
exit
sbatch hpc3/speed.slurm                            # full study, ~2-4 h
```

free-gpu jobs are cancelled when a paying user needs the GPU (`CANCELLED ... DUE TO PREEMPTION` at
the end of the log); on HPC3 that happened after 10-25 minutes. The job is safe to resubmit:
finished steps are skipped (markers in `outputs/speed_done/`), and the profiler and speed ladders
continue from the last saved configuration. Submitting a chain of jobs, each starting when the
previous one ends for any reason, makes the resuming automatic; once everything is done, the
remaining jobs skip every step and exit within a minute:

```bash
j=$(sbatch --parsable hpc3/speed.slurm)
for i in 1 2 3 4 5 6 7; do j=$(sbatch --parsable --dependency=afterany:$j hpc3/speed.slurm); done
squeue -u $USER
```

To start from scratch: `rm -r outputs/speed_done results/*.partial.json`.

### Seed sweep for the showcase images

`sbatch hpc3/seed_sweep.slurm` renders the fox prompts at seeds 0-15 (README gallery settings, and
fp16 / torch.compile / INT8 at the benchmark settings), writes contact sheets to
`outputs/seed_sweep/<tag>/` and PSNR-across-seeds tables to `results/seed_sweep_*.md`. Resumable and
chainable in the same way as the speed job.

Outputs land in `results/` and `outputs/hpc3/`. Copy them to your laptop with
`rsync -av <ucinetid>@hpc3.rcic.uci.edu:/pub/<ucinetid>/Stable-Diffusion/results/ results/`.
