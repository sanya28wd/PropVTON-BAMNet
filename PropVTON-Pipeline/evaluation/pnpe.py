"""PNPE: Proportion Normalized Percentage Error (report §III-E).

PNPE = 100 * Σ w_i |r_i(Iout) - r_i(Ip)| / r_i(Ip) / Σ w_i,
computed with DWPose on BOTH source and output, identical preprocessing.

DWPose body keypoints (first 17 of COCO-WholeBody) share COCO-17 ordering, so
the same pgs.sips_spec.sips_ratios computes the ratios. w_i = min(q_i(src),
q_i(out)). Invalid ratios (threshold or zero denominator, either side) are
excluded. If no valid ratios, the sample is unevaluable (None), never zero.

DWPose confidence: the local extractor emits raw scores >1 (observed 1.4-10).
The report assumes c_j in [0,1]; raw scores above 1 are clamped to 1 (fully
reliable), below-cap values pass through. The τ=0.5 report threshold then only
rejects genuinely weak landmarks.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from pgs.sips_spec import sips_ratios, SEVEN_RIPS_NAMES, RATIO_REQUIRED_LANDMARKS

DWPOSE_CONF_CLAMP = 1.0


def _sips_from_body(body: list[list[float]], min_confidence: float = 0.5):
    if len(body) != 17:
        raise ValueError(f"expected 17 body keypoints, got {len(body)}")
    pts = []
    for x, y, c in body:
        if not all(math.isfinite(v) for v in (x, y, c)):
            pts.append((0.0, 0.0, 0.0))
        else:
            pts.append((float(x), float(y), min(float(c), DWPOSE_CONF_CLAMP)))
    kp = torch.tensor([[p[0], p[1]] for p in pts], dtype=torch.float64).unsqueeze(0)
    conf = torch.tensor([[p[2] for p in pts]], dtype=torch.float64)
    return sips_ratios(kp, conf, min_confidence=min_confidence)


def pnpe_from_dwpose(source_body: list[list[float]], output_body: list[list[float]],
                     min_confidence: float = 0.5) -> dict:
    """Compute PNPE from DWPose body keypoints of source and output images.

    Returns dict with `pnpe` (None if unevaluable), `valid_ratios`,
    `weights`, and per-ratio details.
    """
    src_vals, src_valid, src_q = _sips_from_body(source_body, min_confidence)
    out_vals, out_valid, out_q = _sips_from_body(output_body, min_confidence)

    details: dict[str, dict] = {}
    num = 0.0
    den = 0.0
    valid_names: list[str] = []
    for name in SEVEN_RIPS_NAMES:
        s_ok = bool(src_valid[name].item())
        o_ok = bool(out_valid[name].item())
        s_v = float(src_vals[name].item())
        o_v = float(out_vals[name].item())
        # denominators (source ratio) nonzero and both sides valid
        ok = s_ok and o_ok and s_v > 0
        w = 0.0
        rel = None
        if ok:
            w = min(float(src_q[name].item()), float(out_q[name].item()))
            rel = abs(o_v - s_v) / s_v
            num += w * rel
            den += w
            valid_names.append(name)
        details[name] = {"valid": ok, "source": s_v if s_ok else None,
                         "output": o_v if o_ok else None, "weight": w,
                         "rel_abs_err": rel}
    pnpe = (100.0 * num / den) if den > 0 else None
    return {"pnpe": pnpe, "valid_ratios": valid_names, "n_valid": len(valid_names),
            "evaluable": den > 0, "details": details}


def pnpe_from_dwpose_files(source_json: str | Path, output_json: str | Path,
                           min_confidence: float = 0.5) -> dict:
    def read(p):
        d = json.loads(Path(p).read_text())
        if "body" not in d or len(d["body"]) != 17:
            raise ValueError(f"{p}: expected 'body' with 17 keypoints")
        return d["body"]
    return pnpe_from_dwpose(read(source_json), read(output_json), min_confidence)
