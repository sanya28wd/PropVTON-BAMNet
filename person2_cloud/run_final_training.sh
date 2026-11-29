#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/propvton_final_20261128"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
trap 'job_exit_code=$?; printf "{\"exit_code\":%s}\n" "$job_exit_code" > job_status.json; sudo shutdown -h now; exit "$job_exit_code"' EXIT

.venv/bin/python train_final.py --run-name bamnet_final_smoke_20261128 \
  --epochs 1 --max-steps 10 --lambda-boundary 0 --lambda-leak 0 --num-workers 7
.venv/bin/python train_final.py --run-name bamnet_final_official_20261128 \
  --epochs 20 --lambda-boundary 0 --lambda-leak 0 --num-workers 7
.venv/bin/python -m scripts.evaluate_final --run-name bamnet_final_official_20261128 \
  --num-workers 7 --num-swap 100 --seed 0
