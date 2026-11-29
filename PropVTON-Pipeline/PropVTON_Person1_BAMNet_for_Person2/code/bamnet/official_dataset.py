"""Load the supplied SCHP-LIP, DensePose and DWPose inputs for final training."""
import json
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from bamnet import masks
from bamnet.dataset import BAMDataset, load_binary_mask, load_rgb, mask_to_tensor, rgb_to_tensor


class OfficialSample(TypedDict):
    input: torch.Tensor
    person: torch.Tensor
    skeleton: torch.Tensor
    garment: torch.Tensor
    garment_mask: torch.Tensor
    initial_mask: torch.Tensor
    target: torch.Tensor
    protected: torch.Tensor
    boundary_weight: torch.Tensor
    margin: int
    sleeve: torch.Tensor
    person_id: str
    garment_id: str


class PoseRecord(TypedDict):
    image_id: str
    width: int
    height: int
    detected: bool
    body: list[list[float]]


def read_labels(path: Path, maximum: int) -> NDArray[np.uint8]:
    with Image.open(path) as image:
        if image.size != (768, 1024) or image.mode != "L":
            raise ValueError(f"Invalid official map: path={path}, size={image.size}, mode={image.mode}")
        values: NDArray[np.uint8] = np.array(image, dtype=np.uint8)
    if int(values.max()) > maximum:
        raise ValueError(f"Official map has out-of-range labels: path={path}, maximum={maximum}")
    return values


def read_pose(path: Path) -> NDArray[np.float32]:
    """Map COCO-17 to the BODY_25 indices used by the existing arm geometry.

    Preserve the supplied unbounded scores; 0.2 remains a raw-score threshold,
    not a probability threshold. Neck and mid-hip are geometric midpoints.
    Feet are absent in this handoff and unused by the arm-target functions.
    """
    with path.open() as handle:
        record: PoseRecord = cast(PoseRecord, json.load(handle))
    body: NDArray[np.float32] = np.asarray(record["body"], dtype=np.float32)
    if body.shape != (17, 3) or not np.isfinite(body).all() or not record["detected"]:
        raise ValueError(f"Invalid or undetected official body keypoints: path={path}, shape={body.shape}")
    if (record["width"], record["height"]) != (768, 1024):
        raise ValueError(f"Unexpected official pose coordinate frame: path={path}")
    if record["image_id"] != path.stem:
        raise ValueError(f"Official pose image ID mismatch: path={path}, image_id={record['image_id']}")
    indices: tuple[int, ...] = (0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11)
    pose: NDArray[np.float32] = np.zeros((25, 3), dtype=np.float32)
    pose[list(indices)] = body
    pose[1, :2] = (body[5, :2] + body[6, :2]) / 2
    pose[1, 2] = min(body[5, 2], body[6, 2])
    pose[8, :2] = (body[11, :2] + body[12, :2]) / 2
    pose[8, 2] = min(body[11, 2], body[12, 2])
    return pose


def protected_from_official(lip: NDArray[np.uint8], densepose: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Protect the existing head/lower-body label groups and DensePose hands 3/4."""
    protected: NDArray[np.uint8] = masks.labels_to_mask(lip, masks.PROTECTED_LABELS)
    hands: NDArray[np.uint8] = np.isin(densepose, (3, 4)).astype(np.uint8)
    return np.maximum(protected, hands)


def garment_labels(lip: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Merge SCHP jumpsuits (10) into garment class 6 for existing sleeve helpers.

    SCHP-LIP has no separate neck class. Its original raw map stays unchanged.
    """
    return np.where(lip == 10, 6, lip).astype(np.uint8)


def official_target(lip: NDArray[np.uint8], m0: NDArray[np.uint8], protected: NDArray[np.uint8],
                    editable_arms: NDArray[np.uint8], margin: int) -> NDArray[np.uint8]:
    """Use actual SCHP clothing labels without interpreting jumpsuits as neck."""
    clothing: NDArray[np.uint8] = np.isin(lip, (5, 6, 7, 10)).astype(np.uint8)
    upper: NDArray[np.uint8] = np.maximum(clothing, editable_arms)
    return np.maximum(clothing, masks.dilate(upper, margin)) * m0 * (1 - protected)


class OfficialBAMDataset(BAMDataset):
    """Dataset connector for final inputs; legacy experiments keep their loader."""

    def __init__(self, dataset_dir: Path, derived_dir: Path, split_file: Path, folder: str,
                 height: int, width: int, random_garment_prob: float,
                 aspect_stats_file: Path, sleeve_file: Path) -> None:
        if not aspect_stats_file.is_file() or not sleeve_file.is_file():
            raise FileNotFoundError(f"Official training metadata missing: aspect={aspect_stats_file}, sleeves={sleeve_file}")
        super().__init__(str(dataset_dir), str(split_file), folder, height, width,
                         random_garment_prob, str(aspect_stats_file), str(sleeve_file), True)
        self.derived: Path = derived_dir / folder

    def load_pair(self, person_id: str, garment_id: str) -> OfficialSample:
        person: NDArray[np.uint8] = load_rgb(str(Path(self.root) / "image" / f"{person_id}.jpg"))
        skeleton: NDArray[np.uint8] = load_rgb(str(self.derived / "skeleton" / f"{person_id}.png"))
        garment: NDArray[np.uint8] = load_rgb(str(Path(self.root) / "cloth" / f"{garment_id}.jpg"))
        cloth_mask: NDArray[np.uint8] = load_binary_mask(str(Path(self.root) / "cloth-mask" / f"{garment_id}.jpg"))
        lip: NDArray[np.uint8] = read_labels(self.derived / "schp/lip" / f"{person_id}.png", 19)
        raw_m0: NDArray[np.uint8] = read_labels(self.derived / "automasker_M0" / f"{person_id}.png", 255)
        raw_p: NDArray[np.uint8] = read_labels(self.derived / "protected_P" / f"{person_id}.png", 255)
        if np.any((raw_m0 != 0) & (raw_m0 != 255)) or np.any((raw_p != 0) & (raw_p != 255)):
            raise ValueError(f"Nonbinary official masks: person_id={person_id}")
        m0: NDArray[np.uint8] = (raw_m0 > 0).astype(np.uint8)
        protected: NDArray[np.uint8] = (raw_p > 0).astype(np.uint8)
        pose: NDArray[np.float32] = read_pose(self.derived / "dwpose" / f"{person_id}.json")
        sleeve: float | None = self.sleeves[garment_id]
        if sleeve is None:
            raise ValueError(f"Official sleeve measurement missing: garment_id={garment_id}")
        aspect: float = masks.garment_aspect_ratio(cloth_mask)
        margin: int = masks.garment_margin(aspect, self.aspect_low, self.aspect_high)
        mapped: NDArray[np.uint8] = garment_labels(lip)
        arms: NDArray[np.uint8] = masks.make_editable_arms(mapped, pose, sleeve)
        target: NDArray[np.uint8] = official_target(lip, m0, protected, arms, margin)
        person_t: torch.Tensor = rgb_to_tensor(person, self.height, self.width)
        skeleton_t: torch.Tensor = rgb_to_tensor(skeleton, self.height, self.width)
        garment_t: torch.Tensor = rgb_to_tensor(garment, self.height, self.width)
        cloth_t: torch.Tensor = mask_to_tensor(cloth_mask, self.height, self.width)
        m0_t: torch.Tensor = mask_to_tensor(m0, self.height, self.width)
        return {
            "input": torch.cat((person_t, skeleton_t, garment_t, cloth_t, m0_t)),
            "person": person_t, "skeleton": skeleton_t, "garment": garment_t,
            "garment_mask": cloth_t, "initial_mask": m0_t,
            "target": mask_to_tensor(target, self.height, self.width),
            "protected": mask_to_tensor(protected, self.height, self.width),
            "boundary_weight": mask_to_tensor(masks.make_boundary_weight(target, mapped), self.height, self.width),
            "margin": margin, "sleeve": torch.tensor(sleeve, dtype=torch.float32),
            "person_id": person_id, "garment_id": garment_id,
        }
