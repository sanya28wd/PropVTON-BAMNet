"""
Evaluate a trained BAM-Net on the validation set (no training happens here).

How to run:
    python scripts/evaluate_bamnet.py --run-name bamnet_v1

It does 4 checks:
  1. M0 baseline   - how good is the AutoMasker mask M0 on its own? (BAM-Net must beat it)
  2. Boundary F    - how accurate are the mask EDGES (within 3 px)?
  3. Garment swap  - same person, sleeveless vs long-sleeve garment: does the mask grow?
  4. Pictures      - random samples, worst samples, and swap examples

Outputs (in outputs/eval/<run-name>/):
    results.json         all the numbers
    random_samples.png   6 random val people
    worst_samples.png    the 6 val people with the lowest Dice (failure cases)
    garment_swap.png     4 people, each with a sleeveless and a long-sleeve garment
"""

import argparse
import json
import os
import random
import sys

import cv2
import matplotlib
matplotlib.use("Agg")                      # save to file, no window
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bamnet.dataset import BAMDataset, load_ids, IMAGENET_MEAN, IMAGENET_STD


# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(description="Evaluate BAM-Net")
    parser.add_argument("--run-name", default="bamnet_v1", help="which checkpoints/<run-name>/best.pt to load")
    parser.add_argument("--num-swap", type=int, default=100, help="how many people for the garment-swap check")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(run_name, device):
    """Load the best checkpoint of a training run."""
    path = os.path.join("checkpoints", run_name, "best.pt")
    checkpoint = torch.load(path, map_location="cpu")
    # encoder_weights=None: we load our own trained weights, no need to download ImageNet ones
    model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=11, classes=1)
    model.load_state_dict(checkpoint["model"])
    model = model.to(device).eval()
    print("Loaded", path, "(epoch", checkpoint["epoch"], ")")
    return model, checkpoint["config"]


@torch.no_grad()
def predict(model, inputs, initial_mask, protected, device):
    """
    Run BAM-Net and apply the gating, exactly like at test time:
        M = (prob >= 0.5) * M0 * (1 - P)
    inputs: (B, 11, H, W). Returns (raw_mask, final_mask), both (B, 1, H, W) numpy 0/1.
    """
    prob = torch.sigmoid(model(inputs.to(device))).cpu()
    raw_mask = (prob >= 0.5).float()
    final_mask = raw_mask * initial_mask * (1 - protected)
    return raw_mask.numpy(), final_mask.numpy()


# ---------------------------------------------------------------
# Metrics (all on 0/1 numpy masks of shape (H, W))
# ---------------------------------------------------------------
def dice_and_iou(mask, target):
    intersection = (mask * target).sum()
    total = mask.sum() + target.sum()
    union = ((mask + target) > 0).sum()
    dice = 2 * intersection / max(total, 1)
    iou = intersection / max(union, 1)
    return float(dice), float(iou)


def edge_of(mask):
    """The outline of a mask: pixels in the mask whose neighbour is outside it."""
    mask = mask.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    return mask - cv2.erode(mask, kernel)


def boundary_f_score(mask, target, tolerance=3):
    """
    Compare only the EDGES of the two masks.
      precision = % of predicted edge pixels that are within `tolerance` px of a target edge
      recall    = % of target edge pixels that are within `tolerance` px of a predicted edge
      F         = 2 * precision * recall / (precision + recall)
    """
    pred_edge = edge_of(mask)
    target_edge = edge_of(target)
    if pred_edge.sum() == 0 or target_edge.sum() == 0:
        return 0.0

    size = 2 * tolerance + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    near_target = cv2.dilate(target_edge, kernel)     # "close to the target edge" zone
    near_pred = cv2.dilate(pred_edge, kernel)         # "close to the predicted edge" zone

    precision = (pred_edge * near_target).sum() / pred_edge.sum()
    recall = (target_edge * near_pred).sum() / target_edge.sum()
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def all_metrics(mask, target, protected, initial_mask, mask_for_leak):
    """All numbers for one image. `mask_for_leak` is the mask BEFORE gating with P."""
    dice, iou = dice_and_iou(mask, target)
    return {
        "dice": dice,
        "iou": iou,
        "boundary_f": boundary_f_score(mask, target),
        "leak": float((mask_for_leak * protected).sum() / max(protected.sum(), 1)),
        "area_ratio": float(mask.sum() / max(initial_mask.sum(), 1)),
    }


def average(list_of_dicts):
    result = {}
    for key in list_of_dicts[0]:
        result[key] = float(np.mean([d[key] for d in list_of_dicts]))
    return result


# ---------------------------------------------------------------
# Checks 1 + 2: M0 baseline vs BAM-Net (own garment, like normal validation)
# ---------------------------------------------------------------
def compare_with_baseline(model, dataset, device, num_workers):
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=num_workers)
    m0_scores = []
    bamnet_scores = []
    person_ids = []

    for batch in tqdm(loader, desc="Checks 1+2: baseline vs BAM-Net"):
        raw_mask, final_mask = predict(model, batch["input"], batch["initial_mask"], batch["protected"], device)

        for i in range(final_mask.shape[0]):
            target = batch["target"][i, 0].numpy()
            protected = batch["protected"][i, 0].numpy()
            m0 = batch["initial_mask"][i, 0].numpy()

            # Baseline: just use M0 as the mask
            m0_scores.append(all_metrics(m0, target, protected, m0, m0))
            # BAM-Net: the gated prediction (leak is measured on the raw prediction)
            bamnet_scores.append(all_metrics(final_mask[i, 0], target, protected, m0, raw_mask[i, 0]))
            person_ids.append(batch["person_id"][i])

    return m0_scores, bamnet_scores, person_ids


# ---------------------------------------------------------------
# Check 3: garment swap (sleeveless vs long sleeve on the same person)
# ---------------------------------------------------------------
def garment_swap_check(model, dataset, device, num_people, seed):
    """
    For each person: run BAM-Net once with a sleeveless garment and once with a
    long-sleeve garment. If BAM-Net really reads the garment, the long-sleeve
    mask should be bigger (it must free the arms for the sleeves).
    """
    rng = random.Random(seed)
    val_ids = dataset.ids
    sleeveless = [g for g in val_ids if dataset.sleeves.get(g) == 0.0]
    long_sleeve = [g for g in val_ids if dataset.sleeves.get(g) == 1.0]
    people = rng.sample(val_ids, min(num_people, len(val_ids)))

    rows = []
    for person_id in tqdm(people, desc="Check 3: garment swap"):
        row = {"person_id": person_id}
        for name, pool in [("sleeveless", sleeveless), ("long", long_sleeve)]:
            garment_id = rng.choice(pool)
            sample = dataset.load_pair(person_id, garment_id)
            _, final_mask = predict(model, sample["input"].unsqueeze(0),
                                    sample["initial_mask"].unsqueeze(0),
                                    sample["protected"].unsqueeze(0), device)
            mask = final_mask[0, 0]
            target = sample["target"][0].numpy()
            m0_area = max(sample["initial_mask"].sum().item(), 1)

            dice, _ = dice_and_iou(mask, target)
            row[name + "_garment"] = garment_id
            row[name + "_pred_area"] = float(mask.sum() / m0_area)      # BAM-Net area / M0
            row[name + "_target_area"] = float(target.sum() / m0_area)  # what it should be
            row[name + "_dice"] = dice
        rows.append(row)

    grew = [r["long_pred_area"] > r["sleeveless_pred_area"] for r in rows]
    summary = {
        "num_people": len(rows),
        "sleeveless_pred_area": float(np.mean([r["sleeveless_pred_area"] for r in rows])),
        "long_pred_area": float(np.mean([r["long_pred_area"] for r in rows])),
        "sleeveless_target_area": float(np.mean([r["sleeveless_target_area"] for r in rows])),
        "long_target_area": float(np.mean([r["long_target_area"] for r in rows])),
        "percent_mask_grew": 100.0 * float(np.mean(grew)),
        # Dice with a DIFFERENT garment than the one worn (normal validation never tests this)
        "swapped_garment_dice": float(np.mean([r["sleeveless_dice"] for r in rows]
                                              + [r["long_dice"] for r in rows])),
    }
    return summary, rows


# ---------------------------------------------------------------
# Check 4: pictures
# ---------------------------------------------------------------
def tensor_to_image(tensor):
    """Undo ImageNet normalisation: (3, H, W) tensor -> (H, W, 3) array in [0, 1]."""
    image = tensor.numpy().transpose(1, 2, 0)
    image = image * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(image, 0, 1)


def overlay(person_image, mask, color):
    """Paint a 0/1 mask on top of the person image in the given RGB colour."""
    result = person_image.copy()
    inside = mask > 0.5
    result[inside] = 0.5 * result[inside] + 0.5 * np.array(color)
    return result


def error_map(mask, target):
    """white = correct, red = BAM-Net marks it but shouldn't, blue = BAM-Net missed it."""
    picture = np.zeros(mask.shape + (3,))
    picture[(mask > 0.5) & (target > 0.5)] = [1, 1, 1]
    picture[(mask > 0.5) & (target < 0.5)] = [1, 0, 0]
    picture[(mask < 0.5) & (target > 0.5)] = [0, 0, 1]
    return picture


def save_sample_grid(model, dataset, device, person_ids, title, output_file):
    """One row per person: person | garment | M0 | target M* | BAM-Net M | errors."""
    columns = ["person", "garment", "M0 (red)", "target M* (green)", "BAM-Net M (yellow)", "errors"]
    fig, axes = plt.subplots(len(person_ids), len(columns), figsize=(2 * len(columns), 2.6 * len(person_ids)))

    for row, person_id in enumerate(person_ids):
        sample = dataset.load_pair(person_id, person_id)
        _, final_mask = predict(model, sample["input"].unsqueeze(0), sample["initial_mask"].unsqueeze(0),
                                sample["protected"].unsqueeze(0), device)
        mask = final_mask[0, 0]
        target = sample["target"][0].numpy()
        person = tensor_to_image(sample["person"])
        dice, _ = dice_and_iou(mask, target)

        pictures = [
            person,
            tensor_to_image(sample["garment"]),
            overlay(person, sample["initial_mask"][0].numpy(), [1, 0, 0]),
            overlay(person, target, [0, 1, 0]),
            overlay(person, mask, [1, 1, 0]),
            error_map(mask, target),
        ]
        for col in range(len(columns)):
            axes[row, col].imshow(pictures[col])
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(columns[col], fontsize=9)
        axes[row, 0].set_ylabel(person_id + "\nDice " + str(round(dice, 3)), fontsize=8)

    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(output_file, dpi=100)
    plt.close(fig)
    print("Saved", output_file)


def save_swap_grid(model, dataset, device, swap_rows, output_file):
    """One row per person: person | sleeveless garment | its mask | long garment | its mask."""
    columns = ["person", "sleeveless garment", "BAM-Net M", "long-sleeve garment", "BAM-Net M"]
    fig, axes = plt.subplots(len(swap_rows), len(columns), figsize=(2 * len(columns), 2.6 * len(swap_rows)))

    for row, info in enumerate(swap_rows):
        person_id = info["person_id"]
        pictures = []
        for name in ["sleeveless", "long"]:
            sample = dataset.load_pair(person_id, info[name + "_garment"])
            _, final_mask = predict(model, sample["input"].unsqueeze(0), sample["initial_mask"].unsqueeze(0),
                                    sample["protected"].unsqueeze(0), device)
            person = tensor_to_image(sample["person"])
            pictures.append(tensor_to_image(sample["garment"]))
            pictures.append(overlay(person, final_mask[0, 0], [1, 1, 0]))
        pictures.insert(0, person)

        for col in range(len(columns)):
            axes[row, col].imshow(pictures[col])
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(columns[col], fontsize=9)
        axes[row, 0].set_ylabel(person_id, fontsize=8)
        axes[row, 2].set_xlabel("area " + str(round(info["sleeveless_pred_area"], 2)) + " of M0", fontsize=8)
        axes[row, 4].set_xlabel("area " + str(round(info["long_pred_area"], 2)) + " of M0", fontsize=8)

    fig.suptitle("Garment swap: the long-sleeve mask should be bigger (it frees the arms)", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_file, dpi=100)
    plt.close(fig)
    print("Saved", output_file)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def print_table(m0_avg, bamnet_avg):
    print()
    print("Checks 1+2: M0 baseline vs BAM-Net (500 val images, own garment)")
    print("  metric        M0 only    BAM-Net")
    for key in ["dice", "iou", "boundary_f", "leak", "area_ratio"]:
        print("  " + key.ljust(12), str(round(m0_avg[key], 4)).ljust(10), round(bamnet_avg[key], 4))


def print_swap(summary):
    print()
    print("Check 3: garment swap (" + str(summary["num_people"]) + " val people)")
    print("                  BAM-Net area   target area   (both as a fraction of M0)")
    print("  sleeveless      " + str(round(summary["sleeveless_pred_area"], 3)).ljust(15)
          + str(round(summary["sleeveless_target_area"], 3)))
    print("  long sleeve     " + str(round(summary["long_pred_area"], 3)).ljust(15)
          + str(round(summary["long_target_area"], 3)))
    print("  mask grew for long sleeve in", round(summary["percent_mask_grew"], 1), "% of people")
    print("  Dice with a swapped garment:", round(summary["swapped_garment_dice"], 4))


def main():
    args = get_args()
    device = get_device()
    print("Device:", device)
    output_dir = os.path.join("outputs", "eval", args.run_name)
    os.makedirs(output_dir, exist_ok=True)

    model, config = load_model(args.run_name, device)
    sleeve_aware = not config.get("no_sleeve_aware", False)
    dataset = BAMDataset(split_file="splits/val.txt", random_garment_prob=0.0, sleeve_aware=sleeve_aware)

    # Checks 1 + 2
    m0_scores, bamnet_scores, person_ids = compare_with_baseline(model, dataset, device, args.num_workers)
    m0_avg = average(m0_scores)
    bamnet_avg = average(bamnet_scores)
    print_table(m0_avg, bamnet_avg)

    # Check 3 (needs sleeve lengths, so skip it for the --no-sleeve-aware run)
    swap_summary, swap_rows = None, []
    if sleeve_aware:
        swap_summary, swap_rows = garment_swap_check(model, dataset, device, args.num_swap, args.seed)
        print_swap(swap_summary)

    # Check 4: pictures
    print()
    random.seed(args.seed)
    save_sample_grid(model, dataset, device, random.sample(person_ids, 6),
                     "6 random val people", os.path.join(output_dir, "random_samples.png"))

    worst_order = np.argsort([s["dice"] for s in bamnet_scores])[:6]     # lowest Dice first
    worst_ids = [person_ids[i] for i in worst_order]
    save_sample_grid(model, dataset, device, worst_ids,
                     "6 worst val people (lowest Dice) - failure cases", os.path.join(output_dir, "worst_samples.png"))

    if swap_rows:
        save_swap_grid(model, dataset, device, swap_rows[:4], os.path.join(output_dir, "garment_swap.png"))

    # Save all numbers
    results = {
        "run_name": args.run_name,
        "m0_baseline": m0_avg,
        "bamnet": bamnet_avg,
        "garment_swap": swap_summary,
        "garment_swap_per_person": swap_rows,
        "worst_ids": worst_ids,
    }
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("Saved", os.path.join(output_dir, "results.json"))


if __name__ == "__main__":
    main()
