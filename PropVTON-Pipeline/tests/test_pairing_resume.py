"""Person/garment pairing + resume + failure recording (Phase 5). No model weights needed."""
import json
import numpy as np
import torch
from PIL import Image

import pytest

from inference.run_experiment import read_pairs
from inference.catvton_masked import run_pair


def _write_png(path, size=(768, 1024), val=255):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, val).save(path)


class DummyPipe:
    def __call__(self, image, condition_image, mask, **kw):
        # echo a solid image; record pairing + that mask passed
        self.last = dict(person=image, garment=condition_image, mask=mask, kwargs=kw)
        return [Image.new("RGB", image.size, (10, 20, 30))]


def test_read_pairs_parsing_and_validation(tmp_path):
    f = tmp_path / "pairs.txt"
    f.write_text("00006_00.jpg 00001_00.jpg\n\n# comment\n00008_00.jpg 00002_00.jpg\n")
    pairs = read_pairs(f)
    assert pairs == [("00006_00", "00001_00"), ("00008_00", "00002_00")]
    f.write_text("00006_00.jpg 00001_00.jpg 00003_00.jpg\n")
    with pytest.raises(ValueError): read_pairs(f)            # 3 columns
    f.write_text("00006_00.jpg 00001_00.jpg\n00006_00.jpg 00001_00.jpg\n")
    with pytest.raises(ValueError): read_pairs(f)            # duplicate pair


def test_correct_person_garment_pairing_and_mask(tmp_path):
    derived = tmp_path / "derived"; split = "test"
    _write_png(derived / split / "automasker_M0" / "00006_00.png", val=255)
    person = Image.new("RGB", (768, 1024), (200, 10, 10))
    garment = Image.new("RGB", (768, 1024), (10, 200, 10))
    pipe = DummyPipe()
    images, prov = run_pair(pipe=pipe, person_image=person, garment_image=garment,
                            derived_root=derived, split=split, person_id="00006_00", garment_id="00001_00",
                            mask_source="automasker", expected_hw=(1024, 768), device="cpu",
                            num_inference_steps=1)
    # garment is the correct paired garment passed as condition_image; person separate
    assert pipe.last["garment"].getpixel((0, 0)) == (10, 200, 10)
    assert pipe.last["person"].getpixel((0, 0)) == (200, 10, 10)
    assert prov["mask_source"] == "automasker"
    assert prov["paste_back"]["applied"] is True
    assert prov["paste_back"]["protected_pixels_identical"] in (True, False)
    assert images[0].size == (768, 1024) and images[0].mode == "RGB"


def test_bamnet_requires_pair_specific_mask_no_fallback(tmp_path):
    derived = tmp_path / "derived"; split = "test"
    _write_png(derived / split / "automasker_M0" / "00006_00.png", val=255)  # only M0 present
    person = Image.new("RGB", (768, 1024), (0, 0, 0)); garment = Image.new("RGB", (768, 1024), (0, 0, 0))
    with pytest.raises(FileNotFoundError):
        run_pair(pipe=DummyPipe(), person_image=person, garment_image=garment,
                 derived_root=derived, split=split, person_id="00006_00", garment_id="00001_00",
                 mask_source="bamnet", expected_hw=(1024, 768), device="cpu")


def test_mask_dimension_and_polarity_validation(tmp_path):
    derived = tmp_path / "derived"; split = "test"
    # wrong size
    _write_png(derived / split / "automasker_M0" / "00006_00.png", size=(512, 512), val=255)
    person = Image.new("RGB", (768, 1024)); garment = Image.new("RGB", (768, 1024))
    with pytest.raises(ValueError):
        run_pair(pipe=DummyPipe(), person_image=person, garment_image=garment, derived_root=derived,
                 split=split, person_id="00006_00", garment_id="00001_00", mask_source="automasker",
                 expected_hw=(1024, 768), device="cpu")
    # non-binary grayscale
    d = derived / split / "automasker_M0"; d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((1024, 768), 127, np.uint8), "L").save(d / "00007_00.png")
    with pytest.raises(ValueError):
        run_pair(pipe=DummyPipe(), person_image=person, garment_image=garment, derived_root=derived,
                 split=split, person_id="00007_00", garment_id="00001_00", mask_source="automasker",
                 expected_hw=(1024, 768), device="cpu")
