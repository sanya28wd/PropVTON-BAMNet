"""Spec-compliant PGS objective using the seven SIPS ratios (report §III-D,E).

Replaces pgs/objective.py for Experiment C. Key differences from the previous
generic implementation:

1. Uses pgs.sips_spec.sips_ratios (midpoint-based torso height, r7=r1/r2).
2. Preview = M * decoded_person + (1-M) * original_person  (Eq. 8).
3. ViTPose runs on the full-size preview image (crop held fixed = whole image
   since we operate at 1024×768 and always pass the full prepared person).
4. Confidence weights / validity gates are DETACHED before gradient use.
5. Loss formula: J = Σ w_i * (r_i(preview)/r_i(src) - 1)^2 / Σ w_i  (relative).
   This matches Eq. 10 in the report (normalized percentage difference in squared
   form; PGS uses squared loss, PNPE uses abs for evaluation).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .pgs_controller import PGSConfig
from .sips_spec import sips_ratios, SEVEN_RIPS_NAMES


class SpecPGSObjective(nn.Module):
    """Frozen ViTPose + spec-compliant SIPS; callable inside the grad-enabled block.

    Args:
        pose_model: FrozenStandaloneViTPose; must accept [B,3,H,W] in [0,1].
        config: PGSConfig with beta, min_confidence, epsilon.

    Call interface:
        set_reference(original_person_rgb: Tensor[B,3,H,W]) -> None
        forward(decoded_person_rgb: Tensor[B,3,H,W],
                person_mask: Tensor[B,1,H,W],
                original_person_rgb: Tensor[B,3,H,W])
            -> (loss: Tensor|None, valid_count: int, skipped_reason: str|None)
    """

    def __init__(self, pose_model: nn.Module, config: PGSConfig):
        super().__init__()
        self.pose_model = pose_model
        self.config = config
        self._ref_ratios: dict[str, torch.Tensor] | None = None
        self._ref_valid: dict[str, torch.Tensor] | None = None
        self._ref_conf: dict[str, torch.Tensor] | None = None

    def set_reference(self, original_person_rgb: torch.Tensor) -> None:
        """Cache source SIPS ratios (no-grad). Call once before the denoising loop."""
        with torch.no_grad():
            heatmaps = self.pose_model(original_person_rgb)
            from .soft_argmax import soft_argmax_2d
            kpts, conf = soft_argmax_2d(heatmaps, self.config.beta)
            # Map soft-argmax [0,1] coordinates back to pixel domain for SIPS.
            # sips_ratios uses ratios of distances so the absolute scale cancels;
            # pass normalized [0,1] coordinates directly (consistent scale).
            ratios, valid, ratio_conf = sips_ratios(
                kpts, conf,
                min_confidence=self.config.min_confidence,
                eps=self.config.epsilon,
            )
        self._ref_ratios = {k: v.detach() for k, v in ratios.items()}
        self._ref_valid = {k: v.detach() for k, v in valid.items()}
        self._ref_conf = {k: v.detach() for k, v in ratio_conf.items()}

    def forward(
        self,
        decoded_person_rgb: torch.Tensor,
        person_mask: torch.Tensor,
        original_person_rgb: torch.Tensor,
    ) -> tuple[torch.Tensor | None, int, str | None]:
        """Compute guidance loss on the masked preview.

        Returns:
            loss: differentiable scalar, or None if no valid ratios.
            valid_count: number of valid ratios used.
            skipped_reason: human-readable reason if correction skipped.
        """
        if self._ref_ratios is None:
            raise RuntimeError("set_reference(original_person_rgb) must be called first")

        # --- build preview: M * decoded + (1-M) * original (Eq. 8) ---
        # person_mask: [B,1,H,W] in [0,1]; 1 = editable region
        mask = person_mask.to(dtype=decoded_person_rgb.dtype, device=decoded_person_rgb.device)
        # Ensure spatial dims match; upsample mask if needed (latent→image scale)
        if mask.shape[-2:] != decoded_person_rgb.shape[-2:]:
            mask = torch.nn.functional.interpolate(
                mask, size=decoded_person_rgb.shape[-2:], mode="nearest")
        orig = original_person_rgb.to(dtype=decoded_person_rgb.dtype,
                                       device=decoded_person_rgb.device)
        preview = mask * decoded_person_rgb + (1.0 - mask) * orig
        preview = preview.clamp(0.0, 1.0)

        # --- ViTPose on preview (grad enabled through this call) ---
        heatmaps = self.pose_model(preview)
        from .soft_argmax import soft_argmax_2d
        kpts, conf = soft_argmax_2d(heatmaps, self.config.beta)
        ratios, valid, ratio_conf = sips_ratios(
            kpts, conf,
            min_confidence=self.config.min_confidence,
            eps=self.config.epsilon,
        )

        # --- confidence-weighted relative loss (Eq. 10) ---
        terms: list[torch.Tensor] = []
        weights: list[torch.Tensor] = []
        active_names: list[str] = []
        for name in SEVEN_RIPS_NAMES:
            ref_ok = self._ref_valid[name]
            prev_ok = valid[name]
            combined_ok = ref_ok & prev_ok.to(ref_ok.device)
            if not combined_ok.any():
                continue

            ref_r = self._ref_ratios[name].to(ratios[name])
            pred_r = ratios[name]

            # Confidence weight: min of source and preview ratio confidences.
            # Both are DETACHED to avoid differentiating through the confidence
            # gate (report: "confidence weights and validity gates are detached").
            w_src = self._ref_conf[name].to(pred_r)
            w_prev = ratio_conf[name].detach().to(pred_r)
            w = torch.min(w_src, w_prev)
            gate = combined_ok.to(pred_r.device, dtype=pred_r.dtype).detach()
            w = (w * gate).clamp_min(0.0)

            if not (w.any() if isinstance(w, torch.Tensor) else w > 0):
                continue

            # Relative error squared: (r_preview / r_src - 1)^2
            safe_ref = ref_r.clamp_min(self.config.epsilon)
            rel_err = pred_r / safe_ref - 1.0
            loss_term = rel_err.square() * w
            terms.append(loss_term)
            weights.append(w)
            active_names.append(name)

        if not terms:
            return None, 0, f"no valid ratios (all source/preview pairs failed confidence or zero-denom)"

        numerator = sum(t.sum() for t in terms)
        denominator = sum(ww.sum() for ww in weights)
        denominator = denominator.clamp_min(torch.finfo(numerator.dtype).eps)
        loss = numerator / denominator
        return loss, len(active_names), None
