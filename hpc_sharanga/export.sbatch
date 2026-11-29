#!/usr/bin/env bash
#SBATCH --job-name=bamnet-export-1129-01
#SBATCH --partition=gpu_h100_4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/shivang/incidentdesk/bamnet-final-20261128-01/logs/export-%j.out
#SBATCH --error=/scratch/shivang/incidentdesk/bamnet-final-20261128-01/logs/export-%j.err

# Export BAM-Net test masks (bamnet_M) for CatVTON, using the final checkpoint.
set -euo pipefail
RUN=/scratch/shivang/incidentdesk/bamnet-final-20261128-01
PY="$RUN/env/bin/python"
OUT=outputs/bamnet_export_20261129_01
export PYTHONPATH="$RUN/code" PYTHONUNBUFFERED=1
export TORCH_HOME="$RUN/cache/torch" HF_HOME="$RUN/cache/hf" HF_HUB_OFFLINE=1
export MPLCONFIGDIR="$RUN/cache/mpl" XDG_CACHE_HOME="$RUN/cache/xdg" TMPDIR="$RUN/cache/tmp"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd "$RUN/code"

nvidia-smi --query-gpu=name,memory.total --format=csv
"$PY" -m scripts.export_masks --run-name bamnet_hpc_final_20261128_01 --out "$OUT" \
  --num-workers $((SLURM_CPUS_PER_TASK - 1))
tar -czf "$RUN/backups/bamnet_export_20261129_01.tar.gz" -C outputs bamnet_export_20261129_01
sha256sum "$RUN/backups/bamnet_export_20261129_01.tar.gz" > "$RUN/backups/bamnet_export_20261129_01.tar.gz.sha256"
