#!/usr/bin/env bash
set -euo pipefail
project_directory="$HOME/propvton_final_20261128"
test ! -e "$project_directory"
test -x "$HOME/propvton/.venv/bin/python"
test -d "$HOME/person2/data/VTON-HD/train/image"
test -d "$HOME/person2/data/VTON-HD/test/image"
mkdir -p "$project_directory"
tar -xzf "$HOME/bamnet-final-20261128.tar.gz" -C "$project_directory"
ln -s "$HOME/propvton/.venv" "$project_directory/.venv"
ln -s "$HOME/person2/data/VTON-HD" "$project_directory/data/VITON-HD"
cd "$project_directory"
.venv/bin/python -c 'import torch; from pathlib import Path; from train_final import final_dataset; dataset = final_dataset(Path("splits/val.txt"), 0.0); sample = dataset[0]; assert torch.cuda.is_available(); assert sample["input"].shape == (11,512,384); assert not torch.any(sample["target"] * sample["protected"]); print("GPU and official inputs ready:",torch.cuda.get_device_name(0),len(dataset),flush=True)'
tmux new-session -d -s bamnet_final_20261128 'bash person2_cloud/run_final_training.sh > training.log 2>&1'
tmux list-sessions
