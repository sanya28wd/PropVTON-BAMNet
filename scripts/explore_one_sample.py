"""
Walk through ONE sample step by step, to understand what BAMDataset produces.

How to run:
    python scripts/explore_one_sample.py                 # default person 00046_00, own garment
    python scripts/explore_one_sample.py 03436_00 05825_00   # person 03436_00 wearing garment 05825_00

It prints what happens at each step and saves every piece as a separate image in
    outputs/explore/<person>__<garment>/
"""

import os
import sys

import numpy as np
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bamnet import masks
from bamnet.dataset import load_rgb, load_binary_mask, load_parse_map, load_keypoints
import json


ROOT = "data/VITON-HD/train"


def save_image(array, path):
    """Save an RGB image (H, W, 3) uint8."""
    Image.fromarray(array).save(path)


def save_overlay(person, mask, color, path):
    """Save the person image with `mask` painted on top in `color`."""
    result = person.astype(np.float32).copy()
    inside = mask > 0
    result[inside] = 0.5 * result[inside] + 0.5 * np.array(color)
    Image.fromarray(result.astype(np.uint8)).save(path)


def percent(mask, reference):
    """Area of mask as a percentage of the reference mask."""
    return round(100 * mask.sum() / max(reference.sum(), 1), 1)


def main():
    # ---- Which sample? ----
    person_id = sys.argv[1] if len(sys.argv) > 1 else "00046_00"
    garment_id = sys.argv[2] if len(sys.argv) > 2 else person_id

    out_dir = os.path.join("outputs", "explore", person_id + "__" + garment_id)
    os.makedirs(out_dir, exist_ok=True)
    print("Person:", person_id, "| Garment:", garment_id)
    print("Saving pictures to", out_dir)
    print()

    # ---- Step 1: load the raw files ----
    person = load_rgb(os.path.join(ROOT, "image", person_id + ".jpg"))
    skeleton = load_rgb(os.path.join(ROOT, "openpose_img", person_id + "_rendered.png"))
    parse_map = load_parse_map(os.path.join(ROOT, "image-parse-v3", person_id + ".png"))
    pose, hands = load_keypoints(os.path.join(ROOT, "openpose_json", person_id + "_keypoints.json"))
    garment = load_rgb(os.path.join(ROOT, "cloth", garment_id + ".jpg"))
    garment_mask = load_binary_mask(os.path.join(ROOT, "cloth-mask", garment_id + ".jpg"))

    print("Step 1: load files")
    print("  person image   ", person.shape)
    print("  skeleton image ", skeleton.shape)
    print("  garment image  ", garment.shape)
    print("  garment mask   ", garment_mask.shape, "values", np.unique(garment_mask))
    print("  parse map      ", parse_map.shape, "labels", np.unique(parse_map))
    print()
    save_image(person, os.path.join(out_dir, "1_person.png"))
    save_image(skeleton, os.path.join(out_dir, "1_skeleton.png"))
    save_image(garment, os.path.join(out_dir, "1_garment.png"))
    save_image(garment_mask * 255, os.path.join(out_dir, "1_garment_mask.png"))

    # ---- Step 2: protected mask P ----
    hand_mask = masks.make_hand_mask(hands, parse_map)
    protected = masks.make_protected_mask(parse_map, hand_mask)
    print("Step 2: protected mask P (face, hair, hands, lower body)")
    print("  hand pixels:", int(hand_mask.sum()), "| total protected pixels:", int(protected.sum()))
    print()
    save_overlay(person, protected, [0, 0, 255], os.path.join(out_dir, "2_protected_P.png"))

    # ---- Step 3: initial mask M0 ----
    initial_mask = masks.make_initial_mask_placeholder(parse_map, protected)
    print("Step 3: initial mask M0 (CatVTON-style, big)")
    print("  M0 covers", round(100 * initial_mask.mean(), 1), "% of the image")
    print()
    save_overlay(person, initial_mask, [255, 0, 0], os.path.join(out_dir, "3_M0.png"))

    # ---- Step 4: garment margin d(g) ----
    with open("configs/garment_aspect.json") as f:
        stats = json.load(f)
    aspect = masks.garment_aspect_ratio(garment_mask)
    margin = masks.garment_margin(aspect, stats["aspect_low"], stats["aspect_high"])
    print("Step 4: garment margin d(g)")
    print("  garment width/length =", round(aspect, 3),
          "(train range", round(stats["aspect_low"], 3), "-", round(stats["aspect_high"], 3), ")")
    print("  -> margin =", margin, "px   (5 = narrow garment ... 25 = wide garment)")
    print()

    # ---- Step 5: sleeve-aware arms ----
    with open("configs/garment_sleeves.json") as f:
        sleeves = json.load(f)
    sleeve_fraction = sleeves.get(garment_id)
    editable_arms = masks.make_editable_arms(parse_map, pose, sleeve_fraction)
    all_arms = masks.labels_to_mask(parse_map, [masks.LEFT_ARM, masks.RIGHT_ARM])
    print("Step 5: sleeve-aware arms")
    print("  new garment sleeve =", sleeve_fraction,
          "  (0 sleeveless, 0.25 short, 0.5 elbow, 0.75 three-quarter, 1 long)")
    print("  editable arm skin:", percent(editable_arms, all_arms), "% of the visible arms")
    print()
    save_overlay(person, editable_arms, [255, 165, 0], os.path.join(out_dir, "5_editable_arms.png"))

    # ---- Step 6: target M* (both versions, to compare) ----
    target_report = masks.make_target_mask(parse_map, initial_mask, protected, margin)
    target_sleeve = masks.make_target_mask(parse_map, initial_mask, protected, margin, editable_arms)
    print("Step 6: target M*")
    print("  report's rule (whole arm): M* =", percent(target_report, initial_mask), "% of M0")
    print("  sleeve-aware rule:         M* =", percent(target_sleeve, initial_mask), "% of M0")
    print()
    save_overlay(person, target_report, [0, 200, 0], os.path.join(out_dir, "6_target_report_rule.png"))
    save_overlay(person, target_sleeve, [0, 200, 0], os.path.join(out_dir, "6_target_sleeve_aware.png"))

    # ---- Step 7: boundary weight ----
    boundary = masks.make_boundary_weight(target_sleeve, parse_map)
    print("Step 7: boundary weight (thin band around the target's edge near arms/torso)")
    print("  band pixels:", int(boundary.sum()))
    print()
    save_image(boundary * 255, os.path.join(out_dir, "7_boundary_weight.png"))

    print("Done! Open the folder and look at the pictures in order (1_ ... 7_).")


if __name__ == "__main__":
    main()
