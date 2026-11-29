"""BAM-Net (Person 1) checkpoint interface + mask integration for Experiment B.

Person 1 *develops and trains* BAM-Net; Person 2 only integrates it. This repo
does NOT contain BAM-Net's model definition, training code, or trained weights,
and the shared handoff ships no `bamnet_M` masks. Therefore **actual Experiment
B inference is BLOCKED on a Person 1 deliverable**. This module finishes the
adapter against a clearly documented checkpoint interface and is fully tested
with synthetic inputs. It NEVER substitutes AutoMasker masks and labels them
BAM-Net, and NEVER fabricates a checkpoint.

Two integration modes (both produce the same validated mask contract):

1. **Pre-generated masks (already supported by `models.mask_adapter`).**
   Person 1 exports binary PNGs to `data/derived/{split}/bamnet_M/{person}__{garment}.png`
   (white/255=editable, black=protected, single-channel L-mode, HxW=mask size,
   binary {0,255}). `load_selected_mask(..., mask_source="bamnet")` loads them.
   No BAM-Net model execution is needed at Person-2 inference time.

2. **Checkpoint execution (this module).** If Person 1 delivers a trained
   checkpoint + model definition, `load_bamnet_model` builds it and
   `generate_bamnet_mask` runs it to produce an editable mask. See
   `BamnetCheckpointSpec` for the exact required deliverables.

Output contract (identical to AutoMasker M0; see `models.mask_adapter`):
  - single-channel **binary** mask, values {0,255} (or {0,1} before encoding),
  - **255/white = editable**, **0/black = protected** (upper-body editable for VTON),
  - resized to (`height`,`width`) = (1024,768) default; nearest-neighbor,
  - saved as PNG; pair-specific filename `{person_id}__{garment_id}.png`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from PIL import Image

from models.mask_adapter import load_binary_mask, mask_tensor_to_pil
from models.device import resolve_device

# ---------------------------------------------------------------------------
# Checkpoint interface (what Person 1 must deliver)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BamnetCheckpointSpec:
    """Exact BAM-Net deliverable Person 1 must provide for checkpoint execution.

    (If Person 1 instead ships pre-exported `bamnet_M` PNGs, mode 1 needs no
    checkpoint at all.)
    """
    checkpoint_path: str                       # trained weights file (.pth/.safetensors/.ckpt)
    model_factory: str                         # "module:callable" returning torch.nn.Module, or TorchScript path
    config_path: Optional[str] = None          # BAM-Net model config (if not embedded in checkpoint)
    input_size_hw: tuple[int, int] = (1024, 768)
    num_input_channels: int = 3                # RGB person; note any extra inputs Person 1 needs
    extra_inputs: tuple[str, ...] = ()         # e.g. ("schp_lip", "densepose") if BAM-Net consumes them
    normalization_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalization_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    output_kind: str = "probability"           # "probability"|"logit"|"binary_mask"
    output_threshold: float = 0.5              # binarization threshold for probability/logit
    editable_value_in_output: int = 255        # which value in BAM-Net output means editable
    mask_polarity: str = "editable_white"      # final CatVTON polarity
    device: str = "auto"
    notes: str = field(default="Person 1 to confirm exact preprocessing/output; see docs/BAMNET_INTEGRATION.md")


BAMNET_CHECKPOINT_INTERFACE = BamnetCheckpointSpec(
    checkpoint_path="<Person1: path to trained BAM-Net weights>",
    model_factory="<Person1: module:callable returning BAM-Net nn.Module, or TorchScript .pt>",
)


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_bamnet_model(spec: BamnetCheckpointSpec) -> torch.nn.Module:
    """Load a trained BAM-Net checkpoint into an `nn.Module`. BLOCKED without Person 1.

    Loading rules:
      - checkpoint file must exist (no fabrication, no download, no AutoMasker swap),
      - `model_factory` is `module:attr` returning a fresh nn.Module (its own code
        supplied by Person 1 on `sys.path`), OR a TorchScript path (`torch.jit.load`),
      - weights loaded with `strict=True`, `map_location='cpu'`, then `.to(device)`,
      - model set `.eval()`, `requires_grad_(False)`.
    Raises FileNotFoundError / ImportError / RuntimeError with a clear message.
    """
    ckpt = Path(spec.checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(
            "BAM-Net checkpoint not found: "
            f"{ckpt}. Person 1 must deliver trained weights + model definition. "
            "Experiment B cannot run; NOT substituting AutoMasker. (See docs/BAMNET_INTEGRATION.md.)"
        )
    device = resolve_device(spec.device)

    factory = spec.model_factory
    if factory.endswith(".pt") or factory.endswith(".ts"):  # TorchScript path
        model = torch.jit.load(str(Path(factory)), map_location="cpu")
        model.to(device).eval().requires_grad_(False)
        return model

    if ":" not in factory:
        raise ValueError("model_factory must be 'module:callable' or a TorchScript path")
    module_name, attr = factory.split(":", 1)
    import importlib
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"cannot import BAM-Net model module {module_name!r}; Person 1 must provide the model code") from exc
    builder = getattr(module, attr, None)
    if not callable(builder):
        raise AttributeError(f"{module_name}:{attr} is not callable")
    kwargs = {} if spec.config_path is None else {"config_path": spec.config_path}
    model = builder(**kwargs)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("BAM-Net model_factory must return a torch.nn.Module")

    state = _load_state_dict(ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    # Require exact match for honesty; report precisely.
    if missing or unexpected:
        raise RuntimeError(
            f"BAM-Net checkpoint mismatch: missing={list(missing)[:10]} unexpected={list(unexpected)[:10]} "
            f"(missing {len(missing)}, unexpected {len(unexpected)}). Verify Person 1 checkpoint vs model.")
    model.to(device).eval().requires_grad_(False)
    return model


def _load_state_dict(ckpt: Path) -> dict:
    if ckpt.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(ckpt))
    obj = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        return obj["state_dict"]
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        return obj["model"]
    return obj


# ---------------------------------------------------------------------------
# Preprocessing + mask generation
# ---------------------------------------------------------------------------

def _to_tensor_rgb(image: Image.Image, size_hw: tuple[int, int],
                   mean: tuple[float, float, float], std: tuple[float, float, float],
                   device: torch.device) -> torch.Tensor:
    img = image.convert("RGB").resize((size_hw[1], size_hw[0]), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1,3,H,W]
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return ((t - mean_t) / std_t).to(device)


def generate_bamnet_mask(model: torch.nn.Module, person_image: Image.Image,
                         garment_image: Image.Image | None, spec: BamnetCheckpointSpec,
                         extra_inputs: dict[str, torch.Tensor] | None = None,
                         out_size_hw: tuple[int, int] = (1024, 768)) -> Image.Image:
    """Run BAM-Net -> validated binary editable mask PIL (L-mode, {0,255}, out_size_hw).

    `garment_image` is paired correctly (same pair as person); extra inputs
    (e.g. SCHP/DensePose) are passed through if `spec.extra_inputs` names them.
    Binarize at `spec.output_threshold`; map editable value to 255.
    """
    device = resolve_device(spec.device)
    person_t = _to_tensor_rgb(person_image, spec.input_size_hw, spec.normalization_mean, spec.normalization_std, device)
    inputs: dict[str, Any] = {"person": person_t, "image": person_t}
    if garment_image is not None:
        garment_t = _to_tensor_rgb(garment_image, spec.input_size_hw, spec.normalization_mean, spec.normalization_std, device)
        inputs["garment"] = garment_t
        inputs["condition_image"] = garment_t
    if extra_inputs:
        inputs.update(extra_inputs)

    with torch.no_grad():
        try:
            out = model(person_t)  # simplest contract; models needing more override via adapter
        except TypeError:
            out = model(**{k: v for k, v in inputs.items() if k in ("image", "person", "garment", "condition_image")})
    if isinstance(out, (tuple, list)):
        out = out[0]
    if isinstance(out, dict):
        out = out.get("mask", out.get("logits", next(iter(out.values()))))
    out = out.detach().float().cpu()
    # Reduce to [H,W]
    while out.dim() > 2:
        out = out[0] if out.shape[0] in (1, 3) else out.squeeze(0)
        if out.dim() > 2:
            out = out[0]
    arr = out.numpy()
    if spec.output_kind == "logit":
        arr = 1.0 / (1.0 + np.exp(-arr))
    if spec.output_kind == "binary_mask":
        # value already encoded; editable_value_in_output -> editable
        editable = (arr >= 0.5) if spec.editable_value_in_output == 1 else (arr >= spec.editable_value_in_output / 255.0)
    else:
        editable = arr >= spec.output_threshold
    if spec.mask_polarity == "editable_black":
        editable = ~editable
    mask_arr = (editable.astype(np.uint8)) * 255
    mask_img = Image.fromarray(mask_arr, mode="L").resize((out_size_hw[1], out_size_hw[0]), Image.NEAREST)
    # Re-validate binary contract.
    vals = set(np.unique(np.asarray(mask_img)).tolist())
    if not vals.issubset({0, 255}):
        raise RuntimeError(f"BAM-Net produced non-binary mask values {sorted(vals)}")
    return mask_img


def save_bamnet_mask(mask: Image.Image, derived_root: str | Path, split: str,
                     person_id: str, garment_id: str, bamnet_directory: str = "bamnet_M",
                     expected_hw: tuple[int, int] = (1024, 768)) -> Path:
    """Save a validated pair-specific M* PNG to `data/derived/{split}/bamnet_M/`."""
    height, width = expected_hw
    mask = mask.convert("L").resize((width, height), Image.NEAREST)
    vals = set(np.unique(np.asarray(mask)).tolist())
    if not vals.issubset({0, 255}):
        raise RuntimeError(f"refusing to save non-binary BAM-Net mask values {sorted(vals)}")
    if mask.size != (width, height):
        raise RuntimeError("BAM-Net mask size mismatch after resize")
    out_dir = Path(derived_root) / split / bamnet_directory
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{person_id}__{garment_id}.png"
    mask.save(out_path)
    return out_path
