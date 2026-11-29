"""Standalone pure-torch ViTPose loading + differentiable heatmaps (Phase 5)."""
import torch
import pytest

from pgs.vitpose_standalone import (
    load_standalone_vitpose, COCO17_NAMES, StandaloneViTPose, ViTBackbone, TopdownHeatmapSimpleHead,
)

CKPT = "checkpoints/ViTPose/vitpose_small.pth"


def test_local_checkpoint_loads_strict_and_is_coco17():
    import os
    if not os.path.isfile(CKPT):
        pytest.skip("local ViTPose checkpoint not present")
    m = load_standalone_vitpose(CKPT, device="cpu", expected_image_hw=(1024, 768))
    assert m.num_keypoints == 17                       # NOT wholebody-133
    assert m.keypoint_names == COCO17_NAMES
    assert m.input_size == (192, 256)                  # (W,H)
    assert all(not p.requires_grad for p in m.parameters())  # frozen


def test_differentiable_raw_heatmap_and_shape():
    torch.manual_seed(0)
    backbone = ViTBackbone(embed_dim=32, depth=2, num_heads=4)
    head = TopdownHeatmapSimpleHead(in_channels=32, num_keypoints=17)
    m = StandaloneViTPose(backbone, head, num_keypoints=17).eval().requires_grad_(False)
    x = torch.rand(1, 3, 256, 192, requires_grad=True)
    with torch.enable_grad():
        hm = m(x)
    assert hm.ndim == 4 and hm.shape[0] == 1 and hm.shape[1] == 17   # [B,J,h,w]
    assert hm.requires_grad
    hm.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    # frozen weights got no grad
    assert all(p.grad is None for p in m.parameters())


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_standalone_vitpose(tmp_path / "nope.pth", device="cpu")


def test_synthetic_checkpoint_strict_roundtrip(tmp_path):
    backbone = ViTBackbone(embed_dim=32, depth=1, num_heads=4)
    head = TopdownHeatmapSimpleHead(in_channels=32, num_keypoints=5)
    model = StandaloneViTPose(backbone, head, num_keypoints=5)
    sd = {("keypoint_head." + k[len("keypoint_head."):]) if k.startswith("keypoint_head.") else k: v
          for k, v in model.state_dict().items()}
    # save with `head.` prefix to test remapping
    remap = {(("head." + k[len("keypoint_head."):]) if k.startswith("keypoint_head.") else k): v for k, v in sd.items()}
    path = tmp_path / "synth_vitpose.pth"; torch.save({"state_dict": remap}, path)
    m = load_standalone_vitpose(path, device="cpu", expected_image_hw=None)
    assert m.num_keypoints == 5
