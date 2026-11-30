#!/usr/bin/env bash
#SBATCH --job-name=propvton-ab-1129
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/YOUR_USER/propvton-catvton/logs/ab-%j.out
#SBATCH --error=/scratch/YOUR_USER/propvton-catvton/logs/ab-%j.err
# Exp A (M0) vs Exp B (BAM-Net mask) with frozen CatVTON. SHARD/NUM_SHARDS come from --export.
set -euo pipefail
R=/scratch/YOUR_USER/propvton-catvton
export PYTHONUNBUFFERED=1 HF_HOME="$R/cache/hf" HUGGINGFACE_HUB_CACHE="$R/cache/hf/hub" HF_HUB_OFFLINE=1
export XDG_CACHE_HOME="$R/cache/xdg" TMPDIR="$R/cache/tmp" MPLCONFIGDIR="$R/cache/mpl" TORCH_HOME="$R/cache/torch"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd "$R"
for i in $(seq 1 90); do grep -q WEIGHTS_DONE "$R/logs/setup2.log" 2>/dev/null && break; echo "waiting for weights ($i)"; sleep 60; done
grep -q WEIGHTS_DONE "$R/logs/setup2.log"
nvidia-smi --query-gpu=name,memory.total --format=csv
"$R/env/bin/python" "$R/jobs/run_ab.py" --pairs "$R/jobs/eval_pairs_ordered.txt" --out "$R/outputs/ab" \
  --shard "${SHARD:-0}" --num-shards "${NUM_SHARDS:-1}" --stop-after-minutes 240
