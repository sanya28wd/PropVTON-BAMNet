"""PropVTON mask-selection entry point for CatVTON's existing pipeline.

`run_pair` selects the editable mask (AutoMasker M0 / BAM-Net M* / auto), calls
CatVTON, and applies **paste-back** so protected (non-editable) pixels are
copied bit-exactly from the original person while editable pixels come from the
generated image. Paste-back uses CatVTON's exact person/mask geometry
(`resize_and_crop` to (width, height); `prepare_person_and_mask`). Applied
consistently to Experiment A and B. See `inference/paste_back.py`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image
import torch

from models.mask_adapter import load_selected_mask, mask_tensor_to_pil, run_catvton_with_mask
from inference.paste_back import paste_back, prepare_person_and_mask, verify_paste_back_protected_identical


def _paste_back_outputs(images, person_image, mask_pil, width, height, paste_back_enabled):
    if not paste_back_enabled:
        return images, None
    person_prepared, mask_prepared = prepare_person_and_mask(person_image, mask_pil, width, height)
    outputs = []
    protected_ok = []
    for image in images:
        composited = paste_back(image, person_prepared, mask_prepared, width=width, height=height, prepared=True)
        outputs.append(composited)
        protected_ok.append(verify_paste_back_protected_identical(composited, person_prepared, mask_prepared))
    info = {
        "applied": True,
        "formula": "output = mask * generated + (1 - mask) * original_person",
        "mask_polarity": "editable_white (255=editable, 0=protected)",
        "output_size_wh": [width, height],
        "output_mode": "RGB",
        "protected_pixels_identical": all(protected_ok),
    }
    return outputs, info


def run_pair(pipe: Any, person_image: Image.Image, garment_image: Image.Image,
             derived_root: str | Path, split: str, person_id: str, garment_id: str,
             mask_source: str, expected_hw: tuple[int, int] = (1024, 768),
             device: str | torch.device = "cpu",
             automasker_directory: str = "automasker_M0",
             bamnet_directory: str = "bamnet_M",
             paste_back_enabled: bool = True,
             output_width: int | None = None,
             output_height: int | None = None,
             return_raw: bool = False, **pipeline_kwargs: Any):
    """Run one person/garment pair; return pasted-back images plus mask provenance.

    `expected_hw` is the mask/person size contract (H,W); `output_width/height`
    default to CatVTON pipeline `width`/`height` kwargs (else `expected_hw`).
    When `return_raw`, also include pre-paste-back generated images.
    """
    height, width = expected_hw
    mask, mask_path, selected_source = load_selected_mask(
        derived_root=derived_root,
        split=split,
        person_id=person_id,
        garment_id=garment_id,
        mask_source=mask_source,
        expected_hw=expected_hw,
        device=device,
        automasker_directory=automasker_directory,
        bamnet_directory=bamnet_directory,
    )
    mask_pil = mask_tensor_to_pil(mask)
    out_w = output_width or pipeline_kwargs.get("width") or width
    out_h = output_height or pipeline_kwargs.get("height") or height

    raw_images = run_catvton_with_mask(pipe, person_image, garment_image, mask, **pipeline_kwargs)
    images, paste_info = _paste_back_outputs(
        raw_images, person_image, mask_pil, out_w, out_h, paste_back_enabled)

    provenance: dict[str, Any] = {
        "mask_source": selected_source,
        "mask_path": str(mask_path),
        "mask_polarity": "editable_white",
        "mask_hw": [height, width],
        "paste_back": paste_info,
        "garment_used": True,
        "output_size_wh": [out_w, out_h],
        "output_mode": "RGB",
    }
    if return_raw:
        provenance["raw_images"] = raw_images
    return images, provenance
