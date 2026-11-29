"""
Measure the sleeve length of every garment in VITON-HD.

How to run:
    python scripts/garment_sleeve_stats.py

Why this works:
    In VITON-HD, garment "00046_00" is worn by the model in image "00046_00".
    So we look at that model's parsing map + pose and check how far down
    the arm the clothes reach.

Output: configs/garment_sleeves.json   {garment_id: sleeve_fraction}
    0.0 = sleeveless, 0.25 = short, 0.5 = elbow, 0.75 = three-quarter, 1.0 = long
    null = could not measure (no arm detected) -> dataset keeps the whole arm editable
"""

import collections
import json
import os
import sys

from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bamnet.dataset import load_keypoints, load_parse_map
from bamnet.masks import measure_sleeve_fraction


DATASET_DIR = "data/VITON-HD"
OUTPUT_FILE = "configs/garment_sleeves.json"


def main():
    sleeves = {}

    for folder in ["train", "test"]:
        image_folder = os.path.join(DATASET_DIR, folder, "image")
        ids = sorted(name[:-4] for name in os.listdir(image_folder) if name.endswith(".jpg"))

        for garment_id in tqdm(ids, desc="Measuring sleeves (" + folder + ")"):
            parse_path = os.path.join(DATASET_DIR, folder, "image-parse-v3", garment_id + ".png")
            pose_path = os.path.join(DATASET_DIR, folder, "openpose_json", garment_id + "_keypoints.json")

            parse_map = load_parse_map(parse_path)
            pose, hands = load_keypoints(pose_path)
            sleeves[garment_id] = measure_sleeve_fraction(parse_map, pose)

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        json.dump(sleeves, f)

    # Print a small summary
    counts = collections.Counter(sleeves.values())
    names = {0.0: "sleeveless", 0.25: "short", 0.5: "elbow", 0.75: "three-quarter", 1.0: "long", None: "unknown"}
    print()
    print("Sleeve lengths of", len(sleeves), "garments:")
    for value in [0.0, 0.25, 0.5, 0.75, 1.0, None]:
        print("  " + names[value].ljust(14), counts.get(value, 0))
    print("Saved to", OUTPUT_FILE)


if __name__ == "__main__":
    main()
