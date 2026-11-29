"""Train once on official inputs using the existing BAM-Net training loop."""
import argparse
from pathlib import Path

import torch

from bamnet.official_dataset import OfficialBAMDataset
from train import get_args, run_training


def final_dataset(split_file: Path, random_garment_prob: float) -> OfficialBAMDataset:
    return OfficialBAMDataset(Path("data/VITON-HD"), Path("data/derived"), split_file, "train",
                              512, 384, random_garment_prob, Path("configs/garment_aspect.json"),
                              Path("configs/garment_sleeves_official.json"))


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Final cloud training requires an available CUDA GPU")
    parsed: argparse.Namespace = get_args()
    args: argparse.Namespace = argparse.Namespace(**{
        **vars(parsed), "input_source": "official_schp_lip_dwpose", "pose_min_raw_score": 0.2,
        "protected_hand_parts": [3, 4], "sleeve_file": "configs/garment_sleeves_official.json",
    })
    if args.no_sleeve_aware or args.lambda_boundary != 0 or args.lambda_leak != 0:
        raise ValueError("Final training requires sleeve-aware targets and explicit --lambda-boundary 0 --lambda-leak 0")
    if (Path("checkpoints") / args.run_name).exists():
        raise FileExistsError(f"Refusing to overwrite an existing training run: {args.run_name}")
    run_training(args, final_dataset(Path("splits/train.txt"), 0.5), final_dataset(Path("splits/val.txt"), 0.0))


if __name__ == "__main__":
    main()
