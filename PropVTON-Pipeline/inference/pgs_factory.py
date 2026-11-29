"""Construct a spec-compliant PGS runtime (SpecPGSObjective) for Experiment C.

Returns a `pgs.objective_spec.SpecPGSObjective`. Uses hardcoded COCO-17-keyed
seven SIPS ratios from the DL project report §III-B/Table III; no external
deliverable from Person 3 is required because the spec fully defines them.

Required for Experiment C:
  - pgs.enabled: true
  - ViTPose: pure-torch `pgs/vitpose_standalone.py` (no MMCV); local
    checkpoints/ViTPose/vitpose_small.pth (COCO-17 ViTPose-S, verified).
  - `pgs.correction_strength` (ρ=0.01), `pgs.forward_iteration_indices`
    [9,14,19,24,29,34] (0-based = 1-based iterations 10,15,20,25,30,35), `beta`, etc.
"""
from __future__ import annotations

from pathlib import Path

from pgs.pgs_controller import PGSConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Spec-defined 0-based iteration indices (report: "iterations count forward from
# 1 to 50 at iterations 10, 15, 20, 25, 30, 35" → 0-based 9,14,19,24,29,34).
SPEC_FORWARD_ITERATION_INDICES = (9, 14, 19, 24, 29, 34)


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def build_pgs_config(pgs_cfg: dict, rho_override: float | None = None) -> PGSConfig:
    """Build PGSConfig from the `pgs:` YAML section. ρ = correction_strength.

    Iteration indices: spec-compliant 0-based [9,14,19,24,29,34] unless
    explicitly overridden in pgs_cfg.
    """
    correction_strength = float(pgs_cfg.get("correction_strength", 0.01))
    if rho_override is not None:
        correction_strength = float(rho_override)
    # Use spec-defined 0-based iteration indices; allow YAML override.
    raw_indices = pgs_cfg.get("forward_iteration_indices")
    if raw_indices:
        forward_iteration_indices = tuple(int(i) for i in raw_indices)
    else:
        forward_iteration_indices = SPEC_FORWARD_ITERATION_INDICES
    return PGSConfig(
        enabled=bool(pgs_cfg.get("enabled", False)),
        beta=float(pgs_cfg.get("beta", pgs_cfg.get("soft_argmax_temperature", 0.1))),
        forward_iteration_indices=forward_iteration_indices,
        correction_strength=correction_strength,
        strength_by_step={int(k): float(v) for k, v in (pgs_cfg.get("strength_by_step", {}) or {}).items()},
        min_confidence=float(pgs_cfg.get("min_confidence", 0.5)),
        epsilon=float(pgs_cfg.get("epsilon", 1e-8)),
        correction_mask=pgs_cfg.get("correction_mask", "editable_person"),
    )


def load_pose_model(pgs_cfg: dict, device: str, expected_image_hw: tuple[int, int] | None = (1024, 768)):
    """Load frozen differentiable ViTPose standalone (no MMCV)."""
    vit = pgs_cfg.get("vitpose", {}) or {}
    checkpoint = vit.get("checkpoint", "checkpoints/ViTPose/vitpose_small.pth")
    checkpoint_path = _abs(checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"ViTPose checkpoint not found: {checkpoint_path}. "
            "Expected checkpoints/ViTPose/vitpose_small.pth (COCO-17 ViTPose-S).")
    from pgs.vitpose_standalone import load_standalone_vitpose
    return load_standalone_vitpose(checkpoint_path, device=device, expected_image_hw=expected_image_hw)


def build_pgs_runtime(pgs_cfg: dict, device: str, rho_override: float | None = None,
                      expected_image_hw: tuple[int, int] | None = (1024, 768),
                      num_keypoints_override: int | None = None):
    """Build SpecPGSObjective. `rho_override` (ρ) overrides pgs.correction_strength."""
    pose_model = load_pose_model(pgs_cfg, device, expected_image_hw)
    n_kpts = getattr(pose_model, "num_keypoints", None)
    if n_kpts is not None and n_kpts != 17:
        raise ValueError(
            f"ViTPose checkpoint has {n_kpts} keypoints but SIPS requires COCO-17 (17 keypoints). "
            "Verify that checkpoints/ViTPose/vitpose_small.pth is a COCO-17 model.")
    config = build_pgs_config(pgs_cfg, rho_override=rho_override)
    from pgs.objective_spec import SpecPGSObjective
    return SpecPGSObjective(pose_model=pose_model, config=config)
