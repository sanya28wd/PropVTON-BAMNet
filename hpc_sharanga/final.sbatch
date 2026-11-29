#!/usr/bin/env bash
#SBATCH --job-name=bamnet-final-1128-01
#SBATCH --partition=gpu_h100_4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/shivang/incidentdesk/bamnet-final-20261128-01/logs/slurm-%j.out
#SBATCH --error=/scratch/shivang/incidentdesk/bamnet-final-20261128-01/logs/slurm-%j.err

set -euo pipefail
source /scratch/shivang/incidentdesk/p04/code/env.sh
RUN=/scratch/shivang/incidentdesk/bamnet-final-20261128-01
PY="$RUN/env/bin/python"
export PYTHONPATH="$RUN/code"
export PYTHONUNBUFFERED=1
export TORCH_HOME="$RUN/cache/torch"
export HF_HOME="$RUN/cache/hf"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export MPLCONFIGDIR="$RUN/cache/mpl"
export MPLBACKEND=Agg
export XDG_CACHE_HOME="$RUN/cache/xdg"
export TMPDIR="$RUN/cache/tmp"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
workers=$((SLURM_CPUS_PER_TASK - 1))
mkdir -p "$TORCH_HOME" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TMPDIR" "$RUN/backups"
cd "$RUN/code"
trap 'job_exit_code=$?; printf "{\"exit_code\":%s,\"slurm_job_id\":\"%s\"}\n" "$job_exit_code" "$SLURM_JOB_ID" > "$RUN/job_status.json"; exit "$job_exit_code"' EXIT

nvidia-smi --query-gpu=name,memory.total --format=csv
"$PY" -c 'import torch; print("PyTorch",torch.__version__,"CUDA",torch.version.cuda,flush=True); assert torch.cuda.is_available()'
"$PY" train_final.py --run-name bamnet_hpc_smoke_20261128_01 \
  --epochs 1 --max-steps 10 --lambda-boundary 0 --lambda-leak 0 --num-workers "$workers"
"$PY" train_final.py --run-name bamnet_hpc_final_20261128_01 \
  --epochs 20 --lambda-boundary 0 --lambda-leak 0 --num-workers "$workers"
"$PY" -m scripts.evaluate_final --run-name bamnet_hpc_final_20261128_01 \
  --num-workers "$workers" --num-swap 100 --seed 0
sha256sum checkpoints/bamnet_hpc_final_20261128_01/*.pt > "$RUN/backups/checkpoints.sha256"
tar -czf "$RUN/backups/results.tar.gz" \
  checkpoints/bamnet_hpc_final_20261128_01 \
  outputs/eval/bamnet_hpc_final_20261128_01 \
  logs/bamnet_hpc_final_20261128_01
sha256sum "$RUN/backups/results.tar.gz" > "$RUN/backups/results.tar.gz.sha256"
