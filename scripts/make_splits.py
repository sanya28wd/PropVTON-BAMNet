"""
Create the train / validation split for BAM-Net.

How to run (after VITON-HD is unzipped into data/VITON-HD):
    python scripts/make_splits.py

What it does:
    1. Reads all training image ids from VITON-HD (e.g. "00006_00").
    2. Keeps only ids that have every file BAM-Net needs.
    3. Randomly picks 500 ids for validation (fixed seed, so it is the same every time).
    4. Writes splits/train.txt and splits/val.txt (one id per line, no ".jpg").

Note on "split by person":
    VITON-HD does not give person ids. Every image id is one photo of one person
    wearing one garment, so we split by image id. The official test set is never
    used here; we only split the official TRAIN folder.
"""

import os
import random


# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
DATASET_DIR = "data/VITON-HD"   # where VITON-HD is unzipped
SPLITS_DIR = "splits"           # where the split files are written
NUM_VAL = 500                   # number of validation ids
SEED = 42                       # fixed seed -> same split every time

# Folders inside data/VITON-HD/train that every sample must have.
# (folder name, file extension)
REQUIRED_FOLDERS = [
    ("image", ".jpg"),            # person photo
    ("cloth", ".jpg"),            # garment photo
    ("cloth-mask", ".jpg"),       # garment mask
    ("image-parse-v3", ".png"),   # human parsing (placeholder for SCHP)
    ("image-densepose", ".jpg"),  # DensePose (placeholder)
    ("openpose_img", ".png"),     # skeleton image (placeholder for DWPose)
    ("openpose_json", ".json"),   # keypoints, used for the hand mask
]


def get_all_train_ids():
    """Return a sorted list of ids from the train/image folder, e.g. ["00000_00", ...]."""
    image_folder = os.path.join(DATASET_DIR, "train", "image")
    ids = []
    for filename in os.listdir(image_folder):
        if filename.endswith(".jpg"):
            image_id = filename[:-4]          # remove ".jpg"
            ids.append(image_id)
    ids.sort()
    return ids


def openpose_filename(image_id):
    """openpose_img files are named like 00000_00_rendered.png."""
    return image_id + "_rendered.png"


def has_all_files(image_id):
    """Check that this id has a file in every required folder."""
    for folder, extension in REQUIRED_FOLDERS:
        if folder == "openpose_img":
            filename = openpose_filename(image_id)
        elif folder == "openpose_json":
            filename = image_id + "_keypoints.json"
        else:
            filename = image_id + extension

        path = os.path.join(DATASET_DIR, "train", folder, filename)
        if not os.path.exists(path):
            return False
    return True


def write_ids(path, ids):
    """Write one id per line."""
    with open(path, "w") as f:
        for image_id in ids:
            f.write(image_id + "\n")


def main():
    # Step 1: read all ids
    all_ids = get_all_train_ids()
    print("Found", len(all_ids), "training images")

    # Step 2: keep only complete samples
    complete_ids = []
    missing_ids = []
    for image_id in all_ids:
        if has_all_files(image_id):
            complete_ids.append(image_id)
        else:
            missing_ids.append(image_id)

    print("Complete samples:", len(complete_ids))
    if len(missing_ids) > 0:
        print("Skipped", len(missing_ids), "samples with missing files, e.g.", missing_ids[:5])

    # Step 3: shuffle with a fixed seed and take the first NUM_VAL as validation
    random.seed(SEED)
    shuffled_ids = complete_ids.copy()
    random.shuffle(shuffled_ids)

    val_ids = sorted(shuffled_ids[:NUM_VAL])
    train_ids = sorted(shuffled_ids[NUM_VAL:])

    # Safety check: no id should be in both lists
    overlap = set(train_ids) & set(val_ids)
    assert len(overlap) == 0, "Train and val overlap!"

    # Step 4: write the files
    os.makedirs(SPLITS_DIR, exist_ok=True)
    write_ids(os.path.join(SPLITS_DIR, "train.txt"), train_ids)
    write_ids(os.path.join(SPLITS_DIR, "val.txt"), val_ids)

    print()
    print("Wrote", len(train_ids), "ids to", os.path.join(SPLITS_DIR, "train.txt"))
    print("Wrote", len(val_ids), "ids to", os.path.join(SPLITS_DIR, "val.txt"))


if __name__ == "__main__":
    main()
