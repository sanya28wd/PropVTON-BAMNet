"""
Save a picture of a few dataset samples, to check that everything lines up.

How to run:
    python scripts/visualize_dataset.py          # seed 0
    python scripts/visualize_dataset.py 1        # different people (seed 1)
    python scripts/visualize_dataset.py 2        # ... and so on

Output: outputs/dataset_check_<seed>.png
Each row = one sample. Columns:
    person | skeleton | garment | M0 (red) | target M* (green) | protected P (blue) | boundary
"""

import os
import random
import sys

import matplotlib
matplotlib.use("Agg")                      # save to file, no window
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bamnet.dataset import BAMDataset, IMAGENET_MEAN, IMAGENET_STD


NUM_SAMPLES = 6


def tensor_to_image(tensor):
    """Undo ImageNet normalisation: (3, H, W) tensor -> (H, W, 3) array in [0, 1]."""
    image = tensor.numpy().transpose(1, 2, 0)
    image = image * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(image, 0, 1)


def overlay(person_image, mask, color):
    """Paint `mask` on top of the person image in the given RGB colour."""
    result = person_image.copy()
    mask = mask.numpy()[0] > 0.5
    result[mask] = 0.5 * result[mask] + 0.5 * np.array(color)
    return result


def main():
    # The seed decides which people (and which random garments) are shown.
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    random.seed(seed)
    output_file = "outputs/dataset_check_" + str(seed) + ".png"

    dataset = BAMDataset(split_file="splits/val.txt", random_garment_prob=0.5)
    picked = random.sample(range(len(dataset)), NUM_SAMPLES)    # 6 different people

    columns = ["person", "skeleton", "garment", "M0", "target M*", "protected P", "boundary"]
    fig, axes = plt.subplots(NUM_SAMPLES, len(columns), figsize=(2 * len(columns), 2.6 * NUM_SAMPLES))

    for row in range(NUM_SAMPLES):
        sample = dataset[picked[row]]
        person = tensor_to_image(sample["person"])

        pictures = [
            person,
            tensor_to_image(sample["skeleton"]),
            tensor_to_image(sample["garment"]),
            overlay(person, sample["initial_mask"], [1, 0, 0]),
            overlay(person, sample["target"], [0, 1, 0]),
            overlay(person, sample["protected"], [0, 0, 1]),
            sample["boundary_weight"].numpy()[0],
        ]

        for col in range(len(columns)):
            ax = axes[row, col]
            ax.imshow(pictures[col], cmap="gray")
            ax.axis("off")
            if row == 0:
                ax.set_title(columns[col], fontsize=9)

        same_or_random = "own garment" if sample["person_id"] == sample["garment_id"] else "random garment"
        row_label = (sample["person_id"] + "\n" + same_or_random
                     + "\nmargin " + str(sample["margin"]) + "px, sleeve " + str(sample["sleeve"].item()))
        axes[row, 0].set_ylabel(row_label, fontsize=7)
        axes[row, 0].axis("on")              # keep the axis so the label shows
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_file, dpi=100)
    print("Saved", output_file)


if __name__ == "__main__":
    main()
