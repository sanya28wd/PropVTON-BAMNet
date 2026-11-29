"""Paste-back compositing for PropVTON (Experiments A & B).

CatVTON's diffusion loop does NOT hard-composite protected pixels; the model is
trusted to preserve them. Paste-back enforces the editable/protected contract:

    output = mask * generated + (1 - mask) * original_person

Mask convention (verified against `models.mask_adapter` and CatVTON's
`prepare_mask_image`): **white/255/1 = editable**, **black/0 = protected**.
The editable region comes from the generated image; the protected region is
copied *bit-exactly* from the (prepared) original person. This matches CatVTON's
own `repaint_result(result, person_image, mask_image)` in
`catvtoncode/Comfyui-CatVTON/utils.py`, with added resizing, RGB conversion,
mask binarization, and shape checks.

What CatVTON feeds the model (see `model/pipeline.py`):
  - person `resize_and_crop(image, (width, height))`
  - mask   `resize_and_crop(mask, (width, height))`
  - garment `resize_and_padding(condition_image, (width, height))`
  - output PIL RGB at exactly (width, height).
Paste-back therefore uses the *prepared* person (post `resize_and_crop`) and the
*prepared* mask (post `resize_and_crop`), both at output size, and `generated`
resized to output size. We expose `prepare_person_and_mask` so callers paste
back onto exactly what was inpainted.

Verified properties (tests/test_paste_back.py):
  - pixels where mask==0 are byte-identical to original person,
  - pixels where mask==255 are taken from generated,
  - output size == person output size, mode == RGB, dtype uint8,
  - output never touches garment.
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

ImageLike = Union[Image.Image, np.ndarray, str, Path]

EDITABLE_WHITE = 255
PROTECTED_BLACK = 0

# Reuse CatVTON's exact geometry so paste-back matches inpainted inputs.
def _load_rgb(image: ImageLike) -> Image.Image:
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return im.convert("RGB").copy()
    if isinstance(image, np.ndarray):
        return Image.fromarray(image.astype(np.uint8)).convert("RGB")
    return image.convert("RGB")


def _load_mask(mask: ImageLike) -> Image.Image:
    if isinstance(mask, (str, Path)):
        with Image.open(mask) as im:
            return im.convert("L").copy()
    if isinstance(mask, np.ndarray):
        arr = mask
        if arr.ndim == 3:
            arr = arr[..., 0]
        return Image.fromarray(arr.astype(np.uint8), mode="L")
    return mask.convert("L")


def resize_and_crop(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """CatVTON `resize_and_crop` (size=(width,height))."""
    w, h = image.size
    target_w, target_h = size
    if w / h < target_w / target_h:
        new_w = w
        new_h = w * target_h // target_w
    else:
        new_h = h
        new_w = h * target_w // target_h
    image = image.crop(((w - new_w) // 2, (h - new_h) // 2, (w + new_w) // 2, (h + new_h) // 2))
    return image.resize(size, Image.LANCZOS)


def prepare_person_and_mask(person_image: ImageLike, mask_image: ImageLike,
                            width: int, height: int) -> tuple[Image.Image, Image.Image]:
    """Apply CatVTON's exact person/mask geometry used before inpainting."""
    person = resize_and_crop(_load_rgb(person_image), (width, height))
    mask = resize_and_crop(_load_mask(mask_image), (width, height))
    return person, mask


def _mask_to_float(mask_l: Image.Image, size_wh: tuple[int, int],
                   binarize: bool, threshold: int) -> np.ndarray:
    mask_l = mask_l if mask_l.size == size_wh else mask_l.resize(size_wh, Image.NEAREST)
    arr = np.asarray(mask_l, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = np.clip(arr, 0.0, 255.0) / 255.0
    if binarize:
        arr = (arr >= threshold / 255.0).astype(np.float32)
    return arr[..., None]  # H,W,1


def paste_back(generated: ImageLike, person_image: ImageLike, mask_image: ImageLike,
               width: int | None = None, height: int | None = None,
               binarize_mask: bool = True, threshold: int = 128,
               mask_polarity: str = "editable_white",
               prepared: bool = False) -> Image.Image:
    """Composite generated into editable region; keep protected pixels identical.

    output = m * generated + (1 - m) * person, m = editable(1)/protected(0).

    `mask_polarity="editable_white"` (default; CatVTON convention): white=editable.
    `mask_polarity="editable_black"`: invert (for callers with opposite masks).

    If `prepared=False`, person & mask are first geometry-matched to CatVTON
    (`resize_and_crop` to (width,height); default = generated size). If
    `prepared=True`, person/mask are used as-is and only `generated` is resized
    to person size. Output: PIL RGB, person output size, uint8.
    """
    if mask_polarity not in {"editable_white", "editable_black"}:
        raise ValueError("mask_polarity must be 'editable_white' or 'editable_black'")

    gen = _load_rgb(generated)
    out_w = width or gen.size[0]
    out_h = height or gen.size[1]

    if prepared:
        person = _load_rgb(person_image)
        mask_l = _load_mask(mask_image)
        out_w, out_h = person.size
    else:
        person, mask_l = prepare_person_and_mask(person_image, mask_image, out_w, out_h)

    size_wh = (out_w, out_h)
    gen_arr = np.asarray(gen.resize(size_wh, Image.LANCZOS), dtype=np.float32)
    person_arr = np.asarray(person.resize(size_wh, Image.LANCZOS) if person.size != size_wh else person, dtype=np.float32)
    m = _mask_to_float(mask_l, size_wh, binarize_mask, threshold)
    if mask_polarity == "editable_black":
        m = 1.0 - m

    out = m * gen_arr + (1.0 - m) * person_arr
    out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def verify_paste_back_protected_identical(out: Image.Image, person_prepared: Image.Image,
                                          mask_prepared: Image.Image, threshold: int = 128,
                                          mask_polarity: str = "editable_white") -> bool:
    """Assert protected pixels in `out` are byte-identical to `person_prepared`."""
    out_arr = np.asarray(out.convert("RGB"))
    per_arr = np.asarray(person_prepared.convert("RGB").resize(out.size, Image.LANCZOS))
    m = _mask_to_float(mask_prepared.convert("L"), out.size, True, threshold)[..., 0]
    if mask_polarity == "editable_black":
        m = 1.0 - m
    protected = m < 0.5
    if not protected.any():
        return True
    return bool(np.array_equal(out_arr[protected], per_arr[protected]))
