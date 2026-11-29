#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/person2"
export CUDA_HOME=/usr/local/cuda
export PATH="$HOME/person2/.venv/bin:$CUDA_HOME/bin:$PATH"
export CC=/usr/bin/gcc-12
export CXX=/usr/bin/g++-12
export MAX_JOBS=4
export TORCH_CUDA_ARCH_LIST=8.9
export PYTHONPATH="$HOME/person2/catvtoncode/Comfyui-CatVTON"
.venv/bin/python -u -m cloud.benchmark_automasker \
  --input-dir "$HOME/person2/data/VTON-HD/train/image" \
  --models "$HOME/person2/checkpoints/CatVTON" \
  --output-dir "$HOME/person2/data/derived/train" \
  --count 100
