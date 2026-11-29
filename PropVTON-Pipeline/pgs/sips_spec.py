"""Spec-compliant SIPS: seven proportion ratios (report §III-B, Table III).

Keypoint model: COCO-17 ordering (ViTPose COCO-17 for PGS guidance; DWPose
body keypoints 0..16 share the same COCO ordering for PNPE evaluation):

    0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear,
    5 left_shoulder, 6 right_shoulder, 7 left_elbow, 8 right_elbow,
    9 left_wrist, 10 right_wrist, 11 left_hip, 12 right_hip,
    13 left_knee, 14 right_knee, 15 left_ankle, 16 right_ankle

Definitions (verified against ViTPose COCO-17 names and DWPose body layout):
  mid_shoulder = midpoint of left_shoulder(5) and right_shoulder(6)
  mid_hip      = midpoint of left_hip(11) and right_hip(12)
  T            = || mid_shoulder - mid_hip ||_2            (torso height)

  r1 = ||LS - RS|| / T          (shoulder width)
  r2 = ||LH - RH|| / T          (hip width)
  r3 = ||LS - LE|| / T          (left upper arm)
  r4 = ||RS - RE|| / T          (right upper arm)
  r5 = ||LE - LW|| / T          (left forearm)
  r6 = ||RE - RW|| / T          (right forearm)
  r7 = r1 / r2                  (shoulder-to-hip width ratio)

All landmarks used by a ratio's numerator AND denominator (including the
torso landmarks for r1..r6, and the hip/shoulder landmarks for r7's
constituent ratios) must be reliable: ratio confidence q_i = min conf over
every required landmark; valid only when that passes the threshold and the
denominator (T for r1..r6, r2 for r7) is nonzero.

This module is fully differentiable (pure tensor ops) so the same code serves
both the no-grad reference computation and the grad-enabled PGS path.
"""
from __future__ import annotations

import torch

# COCO-17 indices (verified against pgs.vitpose_standalone.COCO17_NAMES and
# the DWPose body-keypoint layout in test/dwpose/*.json).
LS, RS = 5, 6      # left / right shoulder
LE, RE = 7, 8      # left / right elbow
LW, RW = 9, 10     # left / right wrist
LH, RH = 11, 12    # left / right hip

#: Landmarks required by each ratio. A_i = landmarks needed for numerator and
#: denominator (report: "This includes the torso landmarks for ratios 1-6").
RATIO_REQUIRED_LANDMARKS: dict[str, tuple[int, ...]] = {
    "r1": (LS, RS, LH, RH),          # shoulder width / T (T uses all four)
    "r2": (LS, RS, LH, RH),
    "r3": (LS, LE, LH, RH),          # left upper arm / T
    "r4": (RS, RE, LH, RH),
    "r5": (LE, LW, LH, RH),
    "r6": (RE, RW, LH, RH),
    "r7": (LS, RS, LH, RH),          # r1 / r2
}

SEVEN_RIPS_NAMES = ("r1", "r2", "r3", "r4", "r5", "r6", "r7")


def sips_ratios(keypoints: torch.Tensor, confidence: torch.Tensor,
                min_confidence: float = 0.5, eps: float = 1e-8
                ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Compute the seven SIPS ratios from COCO-17 keypoints.

    ``keypoints``: [..., 17, 2] (x, y) coordinates, any consistent unit.
    ``confidence``: [..., 17] landmark confidences in [0, 1] (or raw scores
    already normalized by the caller; the threshold applies as-is).

    Returns (values, valid, ratio_confidence):
      values[name]           ratio value where valid, else 0 (finite)
      valid[name]            bool validity mask
      ratio_confidence[name] q_i = min landmark confidence over A_i
    """
    if keypoints.ndim < 2 or keypoints.shape[-2] != 17 or keypoints.shape[-1] != 2:
        raise ValueError(f"expected keypoints [...,17,2], got {tuple(keypoints.shape)}")
    if confidence.shape != keypoints.shape[:-1]:
        raise ValueError(f"confidence shape {tuple(confidence.shape)} must match {tuple(keypoints.shape[:-1])}")
    if not 0 <= min_confidence:
        raise ValueError("min_confidence must be nonnegative")
    if eps <= 0:
        raise ValueError("eps must be positive")

    def pt(j: int) -> torch.Tensor:
        return keypoints[..., j, :]

    mid_shoulder = (pt(LS) + pt(RS)) / 2
    mid_hip = (pt(LH) + pt(RH)) / 2
    torso = mid_shoulder - mid_hip
    T = torso.norm(dim=-1)

    def dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a - b).norm(dim=-1)

    d_shoulder = dist(pt(LS), pt(RS))
    d_hip = dist(pt(LH), pt(RH))
    d_l_arm = dist(pt(LS), pt(LE))
    d_r_arm = dist(pt(RS), pt(RE))
    d_l_fore = dist(pt(LE), pt(LW))
    d_r_fore = dist(pt(RE), pt(RW))

    def safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
        return num / den.clamp_min(eps)

    # r7 = r1 / r2 = (d_shoulder/T) / (d_hip/T) = d_shoulder / d_hip
    r7 = safe_div(d_shoulder, d_hip)

    raw = {
        "r1": safe_div(d_shoulder, T),
        "r2": safe_div(d_hip, T),
        "r3": safe_div(d_l_arm, T),
        "r4": safe_div(d_r_arm, T),
        "r5": safe_div(d_l_fore, T),
        "r6": safe_div(d_r_fore, T),
        "r7": r7,
    }
    denominators = {"r1": T, "r2": T, "r3": T, "r4": T, "r5": T, "r6": T, "r7": d_hip}

    values: dict[str, torch.Tensor] = {}
    valid: dict[str, torch.Tensor] = {}
    ratio_conf: dict[str, torch.Tensor] = {}
    for name in SEVEN_RIPS_NAMES:
        idx = RATIO_REQUIRED_LANDMARKS[name]
        q = confidence[..., list(idx)].amin(dim=-1)
        den = denominators[name]
        ok = ((q >= min_confidence)
              & (den > eps)
              & torch.isfinite(raw[name])
              & torch.isfinite(den))
        values[name] = torch.where(ok, raw[name], torch.zeros_like(raw[name]))
        valid[name] = ok
        ratio_conf[name] = q
    return values, valid, ratio_conf


def sips_from_dwpose_json(body_keypoints: list[list[float]],
                          min_confidence: float = 0.5,
                          conf_clip_max: float | None = 1.0
                          ) -> tuple[dict[str, float], dict[str, bool], dict[str, float]]:
    """Compute SIPS from a DWPose body-keypoint list [[x,y,conf] * 17] (pixels).

    DWPose raw scores can exceed 1; ``conf_clip_max`` caps them to [0, 1]
    before thresholding (conf / conf_clip_max when > 1 is NOT applied — scores
    above the cap count as fully reliable, below-cap values are used as-is
    after clipping, i.e. clamped into [0,1]).
    """
    import math
    if len(body_keypoints) != 17:
        raise ValueError(f"expected 17 body keypoints, got {len(body_keypoints)}")
    pts: list[tuple[float, float, float]] = []
    for j, (x, y, c) in enumerate(body_keypoints):
        if not all(math.isfinite(v) for v in (x, y, c)):
            pts.append((0.0, 0.0, 0.0))
        else:
            c_n = min(c, conf_clip_max) if conf_clip_max is not None else c
            pts.append((float(x), float(y), float(c_n)))
    kp = torch.tensor([[p[0], p[1]] for p in pts], dtype=torch.float64).unsqueeze(0)
    conf = torch.tensor([[p[2] for p in pts]], dtype=torch.float64)
    values, valid, ratio_conf = sips_ratios(kp, conf, min_confidence=min_confidence)
    out_v = {k: float(v.item()) for k, v in values.items()}
    out_ok = {k: bool(v.item()) for k, v in valid.items()}
    out_q = {k: float(q.item()) for k, q in ratio_conf.items()}
    return out_v, out_ok, out_q
