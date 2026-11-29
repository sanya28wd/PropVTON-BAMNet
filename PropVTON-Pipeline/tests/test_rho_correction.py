"""ρ (correction_strength) semantics + correction scheduling + region handling (Phase 5/7)."""
import torch

from pgs.latent_correction import normalized_masked_correction
from pgs.pgs_controller import PGSConfig


def _setup():
    torch.manual_seed(0)
    z = torch.randn(1, 4, 4, 4, requires_grad=True)          # [B,C,2H',W'] person top + garment bottom
    # person height=2; editable person mask top half partially
    mask = torch.ones(1, 1, 2, 4)
    return z, mask


def test_rho_zero_is_noop():
    z, mask = _setup()
    loss = (z[:, :, :2] ** 2).sum()
    out, _ = normalized_masked_correction(z, loss, mask, strength=0.0, person_height=2)
    assert torch.allclose(out.detach(), z.detach())
    assert not out.requires_grad


def test_rho_scales_rms_normalized_step_linearly():
    z, mask = _setup()
    loss = (z[:, :, :2] ** 2).sum()
    out1, _ = normalized_masked_correction(z, loss, mask, strength=0.1, person_height=2)
    # rebuild identical graph
    z2 = z.detach().clone().requires_grad_(True)
    loss2 = (z2[:, :, :2] ** 2).sum()
    out2, _ = normalized_masked_correction(z2, loss2, mask, strength=0.2, person_height=2)
    d1 = (out1 - z.detach()); d2 = (out2 - z.detach())
    assert torch.allclose(d2, 2 * d1, atol=1e-5)


def test_garment_and_protected_untouched():
    z, _ = _setup()
    person_editable = torch.tensor([[[[1., 1., 0., 0.], [1., 1., 0., 0.]]]])  # editable subset
    loss = (z ** 2).sum()
    out, grad = normalized_masked_correction(z, loss, person_editable, strength=0.5, person_height=2)
    p = z.detach()
    # garment bottom half rows 2: identical
    assert torch.equal(out[:, :, 2:, :], p[:, :, 2:, :])
    assert torch.equal(grad[:, :, 2:, :], torch.zeros_like(grad[:, :, 2:, :]))
    # protected person pixels (mask==0) in top half identical
    assert torch.allclose(out[:, :, 0:2, 2:4], p[:, :, 0:2, 2:4])
    assert torch.equal(grad[:, :, 0:2, 2:4], torch.zeros_like(grad[:, :, 0:2, 2:4]))


def test_rho_not_confused_with_beta_or_confidence():
    # PGSConfig: correction_strength (ρ) independent of beta + min_confidence
    c = PGSConfig(enabled=True, beta=0.5, correction_strength=0.01, min_confidence=0.3, epsilon=1e-8)
    assert c.beta == 0.5 and c.correction_strength == 0.01 and c.min_confidence == 0.3
    assert c.strength_at(10) == 0.01
    c2 = PGSConfig(enabled=True, correction_strength=0.01, strength_by_step={10: 0.5})
    assert c2.strength_at(10) == 0.5 and c2.strength_at(15) == 0.01


def test_correction_scheduling():
    c = PGSConfig(enabled=True, forward_iteration_indices=(10, 15, 20, 25, 30, 35))
    assert c.should_correct(10) and c.should_correct(35)
    assert not c.should_correct(11) and not c.should_correct(0)
    assert not c.should_correct(10, has_valid_ratios=False)
    assert not PGSConfig(enabled=False, forward_iteration_indices=(10,)).should_correct(10)
    assert PGSConfig(enabled=True, forward_iteration_indices=(0,)).should_correct(0)
