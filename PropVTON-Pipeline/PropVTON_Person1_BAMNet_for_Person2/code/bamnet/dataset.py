"""
PyTorch Dataset for BAM-Net.

Each sample is one (person, garment) pair. It returns a dictionary:

    "input"           (11, H, W)  everything BAM-Net sees, stacked in this order:
                                  Ip (3) | Sp (3) | Ig (3) | mg (1) | M0 (1)
    "person"          (3, H, W)   Ip  person photo, ImageNet-normalised
    "skeleton"        (3, H, W)   Sp  skeleton drawing, ImageNet-normalised
    "garment"         (3, H, W)   Ig  garment photo, ImageNet-normalised
    "garment_mask"    (1, H, W)   mg  0/1
    "initial_mask"    (1, H, W)   M0  0/1
    "target"          (1, H, W)   M*  0/1   (what BAM-Net should predict)
    "protected"       (1, H, W)   P   0/1   (face, hair, lower body, ...)
    "boundary_weight" (1, H, W)   0/1       (edge band used by the boundary loss)
    "person_id", "garment_id"     strings, e.g. "00006_00"

H x W is 512 x 384 by default (half of VITON-HD's 1024 x 768).
"""

import json
import os
import random

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from bamnet import masks


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

FULL_HEIGHT = 1024
FULL_WIDTH = 768


# ---------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------
def load_rgb(path):
    """Load an image as an RGB numpy array (H, W, 3), uint8, at 1024 x 768."""
    image = Image.open(path).convert("RGB")
    image = image.resize((FULL_WIDTH, FULL_HEIGHT), Image.BILINEAR)
    return np.array(image)


def load_binary_mask(path):
    """Load a black/white image as a 0/1 mask (H, W). JPEG noise is removed by thresholding."""
    image = Image.open(path).convert("L")
    image = image.resize((FULL_WIDTH, FULL_HEIGHT), Image.NEAREST)
    return (np.array(image) > 127).astype(np.uint8)


def load_parse_map(path):
    """Load a parsing map. Each pixel value is a label id (0..19), not a colour."""
    image = Image.open(path)                    # palette PNG -> label ids
    image = image.resize((FULL_WIDTH, FULL_HEIGHT), Image.NEAREST)
    return np.array(image)


def load_keypoints(path):
    """
    Read body and hand keypoints from an OpenPose json file.
    All points are (x, y, confidence) in 768 x 1024 pixels (full VITON-HD size).

    Returns:
        pose  - array (25, 3), BODY_25 keypoints
        hands - list of two arrays (21, 3), left and right hand
    """
    with open(path) as f:
        data = json.load(f)

    if len(data["people"]) == 0:                    # no person detected
        empty_pose = np.zeros((25, 3), dtype=np.float32)
        return empty_pose, []

    person = data["people"][0]
    pose = np.array(person["pose_keypoints_2d"], dtype=np.float32).reshape(-1, 3)

    hands = []
    for key in ["hand_left_keypoints_2d", "hand_right_keypoints_2d"]:
        values = np.array(person[key], dtype=np.float32)
        hands.append(values.reshape(-1, 3))         # flat list -> (21, 3)
    return pose, hands


def load_ids(path):
    """Read one id per line from a split file."""
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


# ---------------------------------------------------------------
# Conversion helpers (numpy -> torch)
# ---------------------------------------------------------------
def rgb_to_tensor(image, height, width):
    """uint8 (H, W, 3) -> float tensor (3, h, w), ImageNet-normalised."""
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    image = image.transpose(2, 0, 1)            # (H, W, 3) -> (3, H, W)
    return torch.from_numpy(image)


def mask_to_tensor(mask, height, width):
    """0/1 (H, W) -> float tensor (1, h, w). Nearest resize keeps values 0/1."""
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    mask = mask.astype(np.float32)
    return torch.from_numpy(mask).unsqueeze(0)  # (H, W) -> (1, H, W)


# ---------------------------------------------------------------
# The Dataset
# ---------------------------------------------------------------
class BAMDataset(Dataset):
    def __init__(
        self,
        dataset_dir="data/VITON-HD",
        split_file="splits/train.txt",
        folder="train",                    # VITON-HD folder: "train" or "test"
        height=512,
        width=384,
        random_garment_prob=0.5,           # 0.5 for training, 0.0 for validation
        aspect_stats_file="configs/garment_aspect.json",
        sleeve_file="configs/garment_sleeves.json",
        sleeve_aware=True,                 # False = report's original rule (whole arm editable)
    ):
        self.root = os.path.join(dataset_dir, folder)
        self.ids = load_ids(split_file)
        self.height = height
        self.width = width
        self.random_garment_prob = random_garment_prob

        # Garment aspect-ratio range (5th / 95th percentile of TRAIN garments).
        # Made by scripts/garment_aspect_stats.py
        if os.path.exists(aspect_stats_file):
            with open(aspect_stats_file) as f:
                stats = json.load(f)
            self.aspect_low = stats["aspect_low"]
            self.aspect_high = stats["aspect_high"]
        else:
            print("WARNING:", aspect_stats_file, "not found. Using default aspect range 0.6 - 1.0.")
            print("         Run scripts/garment_aspect_stats.py to compute the real values.")
            self.aspect_low = 0.6
            self.aspect_high = 1.0

        # Sleeve fraction of every garment (0 = sleeveless ... 1 = long sleeve).
        # Made by scripts/garment_sleeve_stats.py
        self.sleeve_aware = sleeve_aware
        self.sleeves = {}
        if sleeve_aware:
            if os.path.exists(sleeve_file):
                with open(sleeve_file) as f:
                    self.sleeves = json.load(f)
            else:
                print("WARNING:", sleeve_file, "not found. Arms will be fully editable.")
                print("         Run scripts/garment_sleeve_stats.py to compute sleeve lengths.")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        person_id = self.ids[index]

        # -------- Choose the garment --------
        # Half of the time (training only) use a RANDOM garment instead of the person's own.
        # This stops BAM-Net from just copying the outline of the clothes the person already wears.
        if random.random() < self.random_garment_prob:
            garment_id = random.choice(self.ids)
        else:
            garment_id = person_id

        return self.load_pair(person_id, garment_id)

    def load_pair(self, person_id, garment_id):
        """Build one sample for a chosen person and a chosen garment."""
        # -------- Load files (all at 1024 x 768) --------
        person = load_rgb(os.path.join(self.root, "image", person_id + ".jpg"))
        skeleton = load_rgb(os.path.join(self.root, "openpose_img", person_id + "_rendered.png"))
        parse_map = load_parse_map(os.path.join(self.root, "image-parse-v3", person_id + ".png"))
        pose, hands = load_keypoints(os.path.join(self.root, "openpose_json", person_id + "_keypoints.json"))

        garment = load_rgb(os.path.join(self.root, "cloth", garment_id + ".jpg"))
        garment_mask = load_binary_mask(os.path.join(self.root, "cloth-mask", garment_id + ".jpg"))

        # -------- Build masks (placeholders from image-parse-v3) --------
        hand_mask = masks.make_hand_mask(hands, parse_map)
        protected = masks.make_protected_mask(parse_map, hand_mask)
        initial_mask = masks.make_initial_mask_placeholder(parse_map, protected)

        aspect = masks.garment_aspect_ratio(garment_mask)
        margin = masks.garment_margin(aspect, self.aspect_low, self.aspect_high)

        # Sleeve-aware arms: only the arm part the NEW garment's sleeves need.
        # .get() returns None if the garment is missing -> whole arm stays editable.
        sleeve_fraction = None
        editable_arms = None
        if self.sleeve_aware:
            sleeve_fraction = self.sleeves.get(garment_id)
            editable_arms = masks.make_editable_arms(parse_map, pose, sleeve_fraction)

        target = masks.make_target_mask(parse_map, initial_mask, protected, margin, editable_arms)
        boundary_weight = masks.make_boundary_weight(target, parse_map)

        # -------- Convert to tensors at the working size (512 x 384) --------
        h = self.height
        w = self.width
        person_t = rgb_to_tensor(person, h, w)
        skeleton_t = rgb_to_tensor(skeleton, h, w)
        garment_t = rgb_to_tensor(garment, h, w)
        garment_mask_t = mask_to_tensor(garment_mask, h, w)
        initial_mask_t = mask_to_tensor(initial_mask, h, w)

        # The 11-channel input, in the fixed order Ip | Sp | Ig | mg | M0
        model_input = torch.cat(
            [person_t, skeleton_t, garment_t, garment_mask_t, initial_mask_t], dim=0
        )

        return {
            "input": model_input,
            "person": person_t,
            "skeleton": skeleton_t,
            "garment": garment_t,
            "garment_mask": garment_mask_t,
            "initial_mask": initial_mask_t,
            "target": mask_to_tensor(target, h, w),
            "protected": mask_to_tensor(protected, h, w),
            "boundary_weight": mask_to_tensor(boundary_weight, h, w),
            "margin": margin,
            # -1 = unknown. Stored as float32 because Apple GPUs (MPS) don't support float64.
            "sleeve": torch.tensor(-1.0 if sleeve_fraction is None else sleeve_fraction, dtype=torch.float32),
            "person_id": person_id,
            "garment_id": garment_id,
        }
