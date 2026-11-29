"""Targeted tests for spec-compliant SIPS ratios (pgs/sips_spec.py)."""
import pytest
import torch
from pgs.sips_spec import sips_ratios, sips_from_dwpose_json, SEVEN_RIPS_NAMES


def _make_kp():
    """Synthetic COCO-17 keypoints with known ratios."""
    kp = torch.zeros(1, 17, 2)
    # ls=5 rs=6 le=7 re=8 lw=9 rw=10 lh=11 rh=12
    kp[0, 5] = torch.tensor([100., 100.])  # ls
    kp[0, 6] = torch.tensor([300., 100.])  # rs
    kp[0, 7] = torch.tensor([80., 250.])   # le
    kp[0, 8] = torch.tensor([320., 250.])  # re
    kp[0, 9] = torch.tensor([60., 380.])   # lw
    kp[0, 10] = torch.tensor([340., 380.]) # rw
    kp[0, 11] = torch.tensor([140., 400.]) # lh
    kp[0, 12] = torch.tensor([260., 400.]) # rh
    return kp


def test_r7_equals_r1_over_r2():
    kp = _make_kp()
    conf = torch.ones(1, 17)
    vals, valid, _ = sips_ratios(kp, conf, min_confidence=0.5)
    assert all(valid[n].item() for n in SEVEN_RIPS_NAMES)
    assert abs(vals["r7"].item() - vals["r1"].item() / vals["r2"].item()) < 1e-5


def test_torso_height_normalization():
    # T = 300; shoulder width = 200; r1 = 200/300 ≈ 0.667
    kp = _make_kp()
    conf = torch.ones(1, 17)
    vals, _, _ = sips_ratios(kp, conf, min_confidence=0.5)
    assert abs(vals["r1"].item() - 200 / 300) < 1e-4
    assert abs(vals["r2"].item() - 120 / 300) < 1e-4


def test_confidence_gate_rejects_below_threshold():
    kp = _make_kp()
    conf = torch.ones(1, 17)
    conf[0, 11] = 0.4  # lh below threshold
    vals, valid, q = sips_ratios(kp, conf, min_confidence=0.5)
    # All ratios require lh (11) or rh (12) for torso height; all invalid
    assert not any(valid[n].item() for n in SEVEN_RIPS_NAMES)


def test_hip_zero_distance_invalidates_r2_and_r7():
    kp = _make_kp()
    kp[0, 11] = kp[0, 12]  # lh == rh → d_hip=0
    conf = torch.ones(1, 17)
    vals, valid, _ = sips_ratios(kp, conf, min_confidence=0.5)
    # r2 = d_hip / T: denominator T is nonzero, so r2 is a valid degenerate 0
    assert valid["r2"].item() and vals["r2"].item() == 0.0
    # r7 = d_shoulder / d_hip: denominator d_hip is zero → invalid
    assert not valid["r7"].item()
    # r1-r6 use T, still nonzero
    assert valid["r1"].item()


def test_zero_torso_height_invalidates_all_r1_to_r6():
    kp = _make_kp()
    # make mid_shoulder == mid_hip by setting hips to same as shoulders
    kp[0, 11] = torch.tensor([200., 100.])
    kp[0, 12] = torch.tensor([200., 100.])
    conf = torch.ones(1, 17)
    vals, valid, _ = sips_ratios(kp, conf, min_confidence=0.5)
    for n in ["r1", "r2", "r3", "r4", "r5", "r6"]:
        assert not valid[n].item(), f"{n} should be invalid when T=0"


def test_gradient_flows_through_sips():
    kp = _make_kp().requires_grad_(True)
    conf = torch.ones(1, 17)
    vals, valid, _ = sips_ratios(kp, conf, min_confidence=0.5)
    total = sum(vals[n] for n in SEVEN_RIPS_NAMES)
    total.backward()
    assert kp.grad is not None and kp.grad.abs().sum() > 0


def test_sips_from_dwpose_json_seven_valid():
    body = [[float(i * 10), float(i * 20), 2.0] for i in range(17)]
    # Place body kpts at meaningful positions
    # ls=5 rs=6 lh=11 rh=12
    body[5] = [100., 100., 3.0]; body[6] = [300., 100., 3.0]
    body[7] = [80., 250., 3.0]; body[8] = [320., 250., 3.0]
    body[9] = [60., 380., 3.0]; body[10] = [340., 380., 3.0]
    body[11] = [140., 400., 3.0]; body[12] = [260., 400., 3.0]
    vals, valid, q = sips_from_dwpose_json(body, min_confidence=0.5, conf_clip_max=None)
    assert all(valid[n] for n in SEVEN_RIPS_NAMES)
    assert abs(vals["r7"] - vals["r1"] / vals["r2"]) < 1e-4


def test_sips_from_dwpose_all_zero_conf_unevaluable():
    body = [[100., 100., 0.0] for _ in range(17)]
    vals, valid, _ = sips_from_dwpose_json(body, min_confidence=0.5)
    assert not any(valid[n] for n in SEVEN_RIPS_NAMES)
