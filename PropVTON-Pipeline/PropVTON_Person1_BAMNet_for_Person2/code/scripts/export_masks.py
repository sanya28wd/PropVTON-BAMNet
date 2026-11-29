"""
Export BAM-Net masks for CatVTON (Person 2) on the VITON-HD test set.

For every test pair it saves
    <out>/bamnet_M/<person>__<garment>.png    768 x 1024, uint8, 255 = editable, 0 = protected

Two pair lists are used:
    paired    each person with their own garment (00001_00__00001_00)  -> SSIM / LPIPS
    unpaired  the official data/VITON-HD/test_pairs.txt                  -> FID / CLIP / PNPE

The mask is made exactly like in training, but at full resolution:
    M = (prob >= 0.5) * M0 * (1 - P)
BAM-Net runs at 512 x 384; its probability map is resized to 1024 x 768 before the threshold.

Run (from the project folder):
    python -m scripts.export_masks --run-name bamnet_hpc_final_20261128_01 --out outputs/bamnet_export
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from bamnet.dataset import load_binary_mask, load_rgb, mask_to_tensor, rgb_to_tensor
from scripts.evaluate_bamnet import load_model

FULL_HEIGHT, FULL_WIDTH = 1024, 768
NET_HEIGHT, NET_WIDTH = 512, 384
VITON_TEST = "data/VITON-HD/test"
DERIVED_TEST = "data/derived/test"


def read_pairs():
    """Return the paired and unpaired (person_id, garment_id) lists, ids without '.jpg'."""
    unpaired = []
    with open("data/VITON-HD/test_pairs.txt") as f:
        for line in f:
            person, garment = line.split()
            unpaired.append((person[:-4], garment[:-4]))
    people = sorted({person for person, _ in unpaired})
    paired = [(person, person) for person in people]
    return paired, unpaired


def load_official_mask(path):
    """Load a 0/255 official mask (768 x 1024) as 0/1 and refuse anything else."""
    values = np.array(Image.open(path))
    if values.shape != (FULL_HEIGHT, FULL_WIDTH) or not np.isin(values, (0, 255)).all():
        raise ValueError(f"Expected a binary 768x1024 mask: {path}")
    return (values > 0).astype(np.uint8)


class TestPairs(Dataset):
    """Builds the same 11-channel input as training: person, skeleton, garment, garment mask, M0."""

    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        person_id, garment_id = self.pairs[index]
        person = load_rgb(f"{VITON_TEST}/image/{person_id}.jpg")
        skeleton = load_rgb(f"{DERIVED_TEST}/skeleton/{person_id}.png")
        garment = load_rgb(f"{VITON_TEST}/cloth/{garment_id}.jpg")
        garment_mask = load_binary_mask(f"{VITON_TEST}/cloth-mask/{garment_id}.jpg")
        m0 = load_official_mask(f"{DERIVED_TEST}/automasker_M0/{person_id}.png")
        protected = load_official_mask(f"{DERIVED_TEST}/protected_P/{person_id}.png")

        inputs = torch.cat((
            rgb_to_tensor(person, NET_HEIGHT, NET_WIDTH),
            rgb_to_tensor(skeleton, NET_HEIGHT, NET_WIDTH),
            rgb_to_tensor(garment, NET_HEIGHT, NET_WIDTH),
            mask_to_tensor(garment_mask, NET_HEIGHT, NET_WIDTH),
            mask_to_tensor(m0, NET_HEIGHT, NET_WIDTH),
        ))
        return {"input": inputs, "m0": torch.from_numpy(m0), "protected": torch.from_numpy(protected),
                "name": f"{person_id}__{garment_id}"}


@torch.no_grad()
def export(model, pairs, mask_dir, device, num_workers):
    """Predict and save every mask. Returns per-mask area ratios and timing numbers."""
    loader = DataLoader(TestPairs(pairs), batch_size=16, num_workers=num_workers)
    area_ratios = {}
    model_seconds = 0.0
    for batch in loader:
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        prob = torch.sigmoid(model(batch["input"].to(device)))
        prob = torch.nn.functional.interpolate(prob, size=(FULL_HEIGHT, FULL_WIDTH), mode="bilinear",
                                               align_corners=False)
        if device == "cuda":
            torch.cuda.synchronize()
        model_seconds += time.perf_counter() - start

        raw = (prob[:, 0].cpu() >= 0.5).to(torch.uint8)
        final = raw * batch["m0"] * (1 - batch["protected"])
        for i, name in enumerate(batch["name"]):
            mask = final[i].numpy()
            Image.fromarray(mask * 255).save(os.path.join(mask_dir, f"{name}.png"))
            area_ratios[name] = float(mask.sum() / max(batch["m0"][i].sum().item(), 1))
    return area_ratios, model_seconds


def check_masks(names, mask_dir):
    """Re-read every saved mask: right size, only 0/255, inside M0 and outside P."""
    for name in names:
        person_id = name.split("__")[0]
        mask = load_official_mask(os.path.join(mask_dir, f"{name}.png"))
        m0 = load_official_mask(f"{DERIVED_TEST}/automasker_M0/{person_id}.png")
        protected = load_official_mask(f"{DERIVED_TEST}/protected_P/{person_id}.png")
        if np.any(mask > m0):
            raise ValueError(f"Mask goes outside M0: {name}")
        if np.any(mask * protected):
            raise ValueError(f"Mask touches the protected region P: {name}")


def save_check_sheet(names, mask_dir, path):
    """Five rows: person | garment | M0 (red) | BAM-Net M (yellow)."""
    rows = []
    for name in names:
        person_id, garment_id = name.split("__")
        person = load_rgb(f"{VITON_TEST}/image/{person_id}.jpg")
        garment = load_rgb(f"{VITON_TEST}/cloth/{garment_id}.jpg")
        m0 = load_official_mask(f"{DERIVED_TEST}/automasker_M0/{person_id}.png")
        mask = load_official_mask(os.path.join(mask_dir, f"{name}.png"))
        m0_view = person.copy()
        m0_view[m0 == 1] = (0.5 * m0_view[m0 == 1] + [127, 0, 0]).astype(np.uint8)
        m_view = person.copy()
        m_view[mask == 1] = (0.5 * m_view[mask == 1] + [127, 127, 0]).astype(np.uint8)
        row = np.concatenate((person, garment, m0_view, m_view), axis=1)
        rows.append(cv2.resize(row, (row.shape[1] // 4, row.shape[0] // 4), interpolation=cv2.INTER_AREA))
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def main():
    parser = argparse.ArgumentParser(description="Export BAM-Net test masks for CatVTON")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--out", required=True, help="output folder (must not exist yet)")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Mask export is meant to run on a CUDA GPU")
    if os.path.exists(args.out):
        raise FileExistsError(f"Refusing to overwrite an existing export: {args.out}")
    mask_dir = os.path.join(args.out, "bamnet_M")
    os.makedirs(mask_dir)

    model, config = load_model(args.run_name, "cuda")
    if config.get("input_source") != "official_schp_lip_dwpose":
        raise ValueError("Checkpoint was not trained on the official inputs")

    paired, unpaired = read_pairs()
    for file_name, pairs in (("test_eval_paired.txt", paired), ("test_eval_unpaired.txt", unpaired)):
        with open(os.path.join(args.out, file_name), "w") as f:
            f.writelines(f"{person} {garment}\n" for person, garment in pairs)
    all_pairs = sorted(set(paired) | set(unpaired))
    print(f"Paired {len(paired)} | unpaired {len(unpaired)} | unique masks {len(all_pairs)}")

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    area_ratios, model_seconds = export(model, all_pairs, mask_dir, "cuda", args.num_workers)
    total_seconds = time.perf_counter() - start
    peak_mb = torch.cuda.max_memory_allocated() / 2**20

    names = sorted(area_ratios)
    check_masks(names, mask_dir)
    paired_names = [f"{p}__{g}" for p, g in paired]
    unpaired_names = [f"{p}__{g}" for p, g in unpaired]
    save_check_sheet(unpaired_names[:5], mask_dir, os.path.join(args.out, "check_sheet.png"))

    summary = {
        "run_name": args.run_name,
        "checkpoint_epoch_note": "best.pt (best validation Dice)",
        "num_masks": len(names),
        "format": "PNG, mode L, 768x1024 (W x H), 255 = editable, 0 = protected; M subset of M0, M and P disjoint",
        "mean_area_ratio_paired": float(np.mean([area_ratios[n] for n in paired_names])),
        "mean_area_ratio_unpaired": float(np.mean([area_ratios[n] for n in unpaired_names])),
        "model_ms_per_image": 1000 * model_seconds / len(names),
        "total_ms_per_image_with_io": 1000 * total_seconds / len(names),
        "peak_gpu_memory_mb_batch16": peak_mb,
        "gpu": torch.cuda.get_device_name(0),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print("All masks passed the checks.")


if __name__ == "__main__":
    main()
