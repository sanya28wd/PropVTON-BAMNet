#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/person2"
export CUDA_HOME=/usr/local/cuda
export PATH="$HOME/person2/.venv/bin:$CUDA_HOME/bin:$PATH"
export CC=/usr/bin/gcc-12
export CXX=/usr/bin/g++-12
export MAX_JOBS=4
export TORCH_CUDA_ARCH_LIST=8.9

.venv/bin/python -m pip install --retries 2 --timeout 30 ./cloud
.venv/bin/python -m pip install --retries 2 --timeout 30 --use-pep517 --no-build-isolation --no-deps ./third_party/detectron2-v0.6
.venv/bin/python -m pip install --retries 2 --timeout 30 --use-pep517 --no-build-isolation --no-deps ./third_party/detectron2-v0.6/projects/DensePose
.venv/bin/python -m pip check
PYTHONPATH="$HOME/person2/catvtoncode/Comfyui-CatVTON" .venv/bin/python -c 'from model.cloth_masker import AutoMasker; print("AUTOMASKER_IMPORT_READY", flush=True)'
