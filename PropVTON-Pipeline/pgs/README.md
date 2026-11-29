# PGS

Pose-Guided Sampling. Frozen CatVTON + frozen **ViTPose** + differentiable
soft-argmax + **SIPS** proportion constraints + confidence-weighted loss +
RMS-normalized latent correction inside the denoising loop. 

- `soft_argmax.py`, `sips.py`, `proportion_loss.py`, `latent_correction.py`, `scheduler.py`, `pgs_controller.py`, `objective.py`
- `vitpose.py` (legacy MMPose) **and `vitpose_standalone.py` (pure-torch, no MMCV, strict; local `vitpose_small.pth`=COCO-17)**
- `sips_definitions.py` — **seven SIPS ratios from Person 3; NOT invented; `name->[a,b,c,d]`**
- `ρ = pgs.correction_strength`; see **`docs/PGS.md`** (ρ sweep `scripts/pgs_rho_sweep.py`).
- Integrated in `catvtoncode/Comfyui-CatVTON/model/pipeline.py` via `pgs_runtime`.
- Synthetic tests: `python -m pytest -q tests/test_pgs_synthetic.py tests/test_pgs_in_catvton_loop.py`.
- **Experiment C BLOCKED** until Person-1 BAM-Net + compatible ViTPose + Person-3 seven SIPS.
