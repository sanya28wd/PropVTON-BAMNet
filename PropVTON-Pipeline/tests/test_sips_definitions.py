"""SIPS: exact caller-supplied definitions; no invented seven ratios (Phase 5)."""
import pytest
import torch

from pgs.sips import calculate_sips
from pgs.sips_definitions import load_sips_definitions, SEVEN_SIPS_COUNT, PERSON3_DELIVERABLE_SCHEMA


def test_missing_definitions_raises():
    with pytest.raises(ValueError) as e:
        load_sips_definitions(None)
    assert "Person 3" in str(e.value)
    with pytest.raises(ValueError):
        load_sips_definitions({})


def test_requires_exactly_seven_when_asked():
    six = {f"r{i}": [0, 1, 2, 3] for i in range(6)}
    with pytest.raises(ValueError) as e:
        load_sips_definitions(six, require_seven=True)
    assert str(SEVEN_SIPS_COUNT) in str(e.value)
    seven = {f"r{i}": [0, 1, 2, 3] for i in range(7)}
    out = load_sips_definitions(seven, require_seven=True)
    assert len(out) == 7


def test_invalid_quadruple_rejected():
    with pytest.raises(ValueError):
        load_sips_definitions({"r": [0, 1, 2]}, require_seven=False)
    with pytest.raises(ValueError):
        load_sips_definitions({"r": [0, 1, 2, -3]}, require_seven=False)
    with pytest.raises(ValueError):
        load_sips_definitions({"r": [0, 1, 2, "x"]}, require_seven=False)


def test_distance_ratio_numerical_correctness():
    # keypoints: a=(0,0), b=(3,0) -> 3 ; c=(0,0), d=(0,4) -> 4 ; ratio=0.75
    kp = torch.tensor([[[0., 0.], [3., 0.], [0., 0.], [0., 4.]]])
    conf = torch.ones(1, 4)
    vals, valid = calculate_sips(kp, conf, {"r": (0, 1, 2, 3)})
    assert torch.allclose(vals["r"], torch.tensor([0.75])) and valid["r"].item()
    # doubling numerator segment doubles ratio
    kp2 = kp.clone(); kp2[0, 1, 0] = 6.0
    vals2, _ = calculate_sips(kp2, conf, {"r": (0, 1, 2, 3)})
    assert torch.allclose(vals2["r"], torch.tensor([1.5]))


def test_person3_schema_lists_requirements():
    s = PERSON3_DELIVERABLE_SCHEMA
    assert s["ratios"].find("seven") >= 0 or "seven" in s["ratios"].lower() or "7" in s["ratios"]
    assert "DWPose" in s["keypoint_model"] or "ViTPose" in s["keypoint_model"]
