"""
Compute the garment aspect-ratio range used for the dilation margin d(g).

How to run (after make_splits.py):
    python scripts/garment_aspect_stats.py

It measures width / length of every TRAINING garment mask and saves the
5th and 95th percentiles to configs/garment_aspect.json.
Only training garments are used, so no information leaks from val/test.
"""

import json
import os
import sys

import numpy as np
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bamnet.dataset import load_binary_mask, load_ids
from bamnet.masks import garment_aspect_ratio


DATASET_DIR = "data/VITON-HD"
SPLIT_FILE = "splits/train.txt"
OUTPUT_FILE = "configs/garment_aspect.json"


def main():
    ids = load_ids(SPLIT_FILE)

    aspects = []
    for garment_id in tqdm(ids, desc="Measuring garments"):
        path = os.path.join(DATASET_DIR, "train", "cloth-mask", garment_id + ".jpg")
        cloth_mask = load_binary_mask(path)
        aspects.append(garment_aspect_ratio(cloth_mask))

    aspect_low = float(np.percentile(aspects, 5))
    aspect_high = float(np.percentile(aspects, 95))

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump({"aspect_low": aspect_low, "aspect_high": aspect_high}, f, indent=2)

    print("Aspect ratio 5th percentile: ", round(aspect_low, 3))
    print("Aspect ratio 95th percentile:", round(aspect_high, 3))
    print("Saved to", OUTPUT_FILE)


if __name__ == "__main__":
    main()
