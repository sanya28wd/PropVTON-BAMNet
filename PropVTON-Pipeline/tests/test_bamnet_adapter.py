"""BAM-Net adapter: checkpoint interface, preprocessing, mask contract, no fabrication (Phase 5)."""
import numpy as np
import torch
from PIL import Image

import pytest

from models.bamnet_adapter import (
    BamnetCheckpointSpec, BAMNET_CHECKPOINT_INTERFACE, load_bamnet_model,
    generate_bamnet_mask, save_bamnet_mask, _to_tensor_rgb,
)


def test_missing_checkpoint_blocked_not_fabricated(tmp_path):
    spec = BamnetCheckpointSpec(checkpoint_path=str(tmp_path / "nope.pth"), model_factory="x:y")
    with pytest.raises(FileNotFoundError) as e:
        load_bamnet_model(spec)
    assert "Person 1" in str(e.value) and "NOT substituting AutoMasker" in str(e.value)


def test_documented_interface_fields():
    spec = BAMNET_CHECKPOINT_INTERFACE
    for f in ("checkpoint_path", "model_factory", "mask_polarity", "output_threshold", "normalization_mean", "normalization_std"):
        assert hasattr(spec, f)
    assert spec.mask_polarity == "editable_white"


def test_checkpoint_roundtrip_strict(tmp_path):
    # synthetic model + synthetic checkpoint; NOT a real BAM-Net
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 64 * 8 * 8))
    ckpt = tmp_path / "synth.pth"; torch.save(model.state_dict(), ckpt)
    modfile = tmp_path / "synthmod.py"
    modfile.write_text(
        "import torch\n"
        "def build():\n"
        "    return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3*8*8, 64*8*8))\n")
    import sys; sys.path.insert(0, str(tmp_path))
    spec = BamnetCheckpointSpec(checkpoint_path=str(ckpt), model_factory="synthmod:build",
                                input_size_hw=(8, 8), device="cpu")
    loaded = load_bamnet_model(spec)
    assert not loaded.training and all(not p.requires_grad for p in loaded.parameters())


def test_generate_bamnet_mask_binary_contract_and_pairing(tmp_path):
    # synthetic model producing a half/half mask; verify binary + size + polarity
    class HalfMask(torch.nn.Module):
        def forward(self, x):
            b = x.shape[0]; h = x.shape[2]; w = x.shape[3]
            m = torch.zeros(b, 1, h, w); m[..., : w // 2] = 1.0
            return m
    person = Image.new("RGB", (16, 16), (123, 50, 200))
    garment = Image.new("RGB", (16, 16), (10, 240, 10))
    spec = BamnetCheckpointSpec(checkpoint_path="<unused>", model_factory="x:y",
                                input_size_hw=(8, 8), device="cpu")
    mask = generate_bamnet_mask(HalfMask(), person, garment, spec, out_size_hw=(1024, 768))
    assert mask.mode == "L" and mask.size == (768, 1024)
    vals = set(np.unique(np.asarray(mask)).tolist()); assert vals.issubset({0, 255})
    assert 255 in vals and 0 in vals


def test_save_bamnet_mask_layout_and_binary(tmp_path):
    mask = Image.fromarray((np.arange(8 * 8).reshape(8, 8) % 2 * 255).astype(np.uint8), "L").resize((768, 1024))
    mask = Image.fromarray(((np.asarray(mask) >= 128) * 255).astype(np.uint8), "L")
    out = save_bamnet_mask(mask, tmp_path, "test", "00006_00", "00001_00", expected_hw=(1024, 768))
    assert out.name == "00006_00__00001_00.png"
    assert out.parent.name == "bamnet_M"
    re = Image.open(out); assert set(np.unique(np.asarray(re)).tolist()).issubset({0, 255})
    assert re.size == (768, 1024)


def test_preprocessing_normalization_and_device():
    img = Image.new("RGB", (32, 32), (255, 0, 0))
    t = _to_tensor_rgb(img, (8, 8), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), torch.device("cpu"))
    assert t.shape == (1, 3, 8, 8)
    # red channel normalized: (1-0.485)/0.229 ; green: (0-0.456)/0.224 ; blue: (0-0.406)/0.225
    assert abs(t[0, 0].mean().item() - (1 - 0.485) / 0.229) < 1e-3
    assert abs(t[0, 1].mean().item() - (0 - 0.456) / 0.224) < 1e-3
    assert abs(t[0, 2].mean().item() - (0 - 0.406) / 0.225) < 1e-3
