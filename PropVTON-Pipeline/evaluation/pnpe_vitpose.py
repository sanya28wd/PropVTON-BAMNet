"""ViTPose-based PNPE proxy for Experiment C outputs.

The report (§III-E) specifies DWPose on source and output. DWPose runtime
(mmdet/mmpose/MMCV or ONNX) is unavailable on this host, so this proxy uses
the SAME frozen ViTPose + soft-argmax + SIPS pipeline on BOTH the source
person image and the generated output — identical preprocessing and
estimator, so the comparison is internally consistent.

Confidence: ViTPose soft-argmax peak probability (calibrated threshold 0.02,
matching PGS). w_i = min(q_i(src), q_i(out)). Same exclusion and
unevaluable-sample rules as the DWPose PNPE.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pgs.pgs_controller import PGSConfig
from pgs.sips_spec import sips_ratios, SEVEN_RIPS_NAMES
from pgs.soft_argmax import soft_argmax_2d
from pgs.vitpose_standalone import load_standalone_vitpose

MIN_CONF = 0.02
BETA = 0.1


def _load_rgb(path: str | Path, size: tuple[int, int]) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    if img.size != (size[1], size[0]):  # PIL size is (W,H)
        img = img.resize((size[1], size[0]), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def _sips(pose, rgb: torch.Tensor):
    with torch.no_grad():
        hm = pose(rgb)
        kpts, conf = soft_argmax_2d(hm, BETA)
    return sips_ratios(kpts, conf, min_confidence=MIN_CONF)


def vitpose_pnpe(source_path: str | Path, output_path: str | Path,
                 pose=None, size: tuple[int, int] = (1024, 768)) -> dict:
    if pose is None:
        pose = load_standalone_vitpose("checkpoints/ViTPose/vitpose_small.pth",
                                       device="cpu", expected_image_hw=None)
    s_vals, s_valid, s_q = _sips(pose, _load_rgb(source_path, size))
    o_vals, o_valid, o_q = _sips(pose, _load_rgb(output_path, size))

    num = den = 0.0
    valid_names = []
    details = {}
    for name in SEVEN_RIPS_NAMES:
        s_ok = bool(s_valid[name].item())
        o_ok = bool(o_valid[name].item())
        s_v = float(s_vals[name].item())
        o_v = float(o_vals[name].item())
        ok = s_ok and o_ok and s_v > 0
        w = 0.0
        rel = None
        if ok:
            w = min(float(s_q[name].item()), float(o_q[name].item()))
            rel = abs(o_v - s_v) / s_v
            num += w * rel
            den += w
            valid_names.append(name)
        details[name] = {"valid": ok, "source": s_v if s_ok else None,
                         "output": o_v if o_ok else None, "weight": w,
                         "rel_abs_err": rel}
    pnpe = (100.0 * num / den) if den > 0 else None
    return {"pnpe": pnpe, "valid_ratios": valid_names, "n_valid": len(valid_names),
            "evaluable": den > 0, "details": details,
            "estimator": "ViTPose-COCO17-softargmax (identical on both sides)",
            "min_confidence": MIN_CONF, "beta": BETA}
