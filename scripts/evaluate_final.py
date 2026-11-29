"""Evaluate the final checkpoint against the same official validation targets."""
import argparse
import json
import random
from pathlib import Path
from typing import TypedDict

import torch

from scripts.evaluate_bamnet import (
    average, compare_with_baseline, garment_swap_check, get_args, load_model,
    print_swap, print_table, save_sample_grid, save_swap_grid,
)
from train_final import final_dataset
from bamnet.official_dataset import OfficialBAMDataset


class FinalEvaluation(TypedDict):
    run_name: str
    input_source: str
    m0_baseline: dict[str, float]
    bamnet: dict[str, float]
    garment_swap: dict[str, float]
    garment_swap_per_person: list[dict[str, str | float]]


def main() -> None:
    args: argparse.Namespace = get_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Final cloud evaluation requires an available CUDA GPU")
    model: torch.nn.Module
    config: dict[str, str | int | float | bool | list[int]]
    model, config = load_model(args.run_name, "cuda")
    if config.get("input_source") != "official_schp_lip_dwpose":
        raise ValueError(f"Checkpoint does not identify official training inputs: run={args.run_name}")
    dataset: OfficialBAMDataset = final_dataset(Path("splits/val.txt"), 0.0)
    m0_scores: list[dict[str, float]]
    bamnet_scores: list[dict[str, float]]
    person_ids: list[str]
    m0_scores, bamnet_scores, person_ids = compare_with_baseline(model, dataset, "cuda", args.num_workers)
    m0_average: dict[str, float] = average(m0_scores)
    bamnet_average: dict[str, float] = average(bamnet_scores)
    print_table(m0_average, bamnet_average)
    swap_summary: dict[str, float]
    swap_rows: list[dict[str, str | float]]
    swap_summary, swap_rows = garment_swap_check(model, dataset, "cuda", args.num_swap, args.seed)
    print_swap(swap_summary)
    output: Path = Path("outputs/eval") / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    selected: list[str] = random.Random(args.seed).sample(person_ids, 6)
    save_sample_grid(model, dataset, "cuda", selected, "Official-input validation samples", str(output / "random_samples.png"))
    save_swap_grid(model, dataset, "cuda", swap_rows[:4], str(output / "garment_swap.png"))
    result: FinalEvaluation = {
        "run_name": args.run_name, "input_source": "official_schp_lip_dwpose",
        "m0_baseline": m0_average, "bamnet": bamnet_average,
        "garment_swap": swap_summary, "garment_swap_per_person": swap_rows,
    }
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
