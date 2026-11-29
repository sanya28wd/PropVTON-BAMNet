"""Paste-back correctness (Phase 5). output = m*generated + (1-m)*person."""
import numpy as np
from PIL import Image

from inference.paste_back import (
    paste_back, prepare_person_and_mask, verify_paste_back_protected_identical,
)


def _person(h=64, w=48, color=(120, 30, 200)):
    arr = np.zeros((h, w, 3), np.uint8); arr[..., 0] = color[0]; arr[..., 1] = color[1]; arr[..., 2] = color[2]
    return Image.fromarray(arr, "RGB")


def _mask(h=64, w=48, editable_box=(8, 8, 40, 56)):
    m = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = editable_box
    m[y0:y1, x0:x1] = 255
    return Image.fromarray(m, "L")


def _generated(h=64, w=48, color=(10, 250, 10)):
    arr = np.zeros((h, w, 3), np.uint8); arr[..., 0] = color[0]; arr[..., 1] = color[1]; arr[..., 2] = color[2]
    return Image.fromarray(arr, "RGB")


def test_outside_editable_identical_inside_from_generated():
    person, mask, gen = _person(), _mask(), _generated()
    out = paste_back(gen, person, mask, prepared=True)
    o = np.asarray(out); p = np.asarray(person); g = np.asarray(gen)
    m = (np.asarray(mask) >= 128)
    # outside editable: byte-identical to original person
    assert np.array_equal(o[~m], p[~m])
    # inside editable: from generated
    assert np.array_equal(o[m], g[m])
    # size + format
    assert out.size == person.size and out.mode == "RGB"
    assert verify_paste_back_protected_identical(out, person, mask)


def test_formula_output_equals_m_times_gen_plus_1m_times_person():
    person, mask, gen = _person(color=(100, 100, 100)), _mask(editable_box=(0, 0, 24, 32)), _generated(color=(200, 0, 0))
    out = np.asarray(paste_back(gen, person, mask, prepared=True)).astype(int)
    p = np.asarray(person).astype(int); g = np.asarray(gen).astype(int)
    m = (np.asarray(mask) >= 128).astype(int)[..., None]
    expected = m * g + (1 - m) * p
    assert np.abs(out - expected).max() <= 1


def test_mask_polarity_inversion():
    person, gen = _person(color=(5, 5, 5)), _generated(color=(250, 250, 250))
    mask = _mask(editable_box=(0, 0, 24, 32))  # white box editable
    out_white = np.asarray(paste_back(gen, person, mask, prepared=True, mask_polarity="editable_white"))
    out_black = np.asarray(paste_back(gen, person, mask, prepared=True, mask_polarity="editable_black"))
    # polarity flips which region is editable
    assert not np.array_equal(out_white, out_black)


def test_generated_resized_to_person_size():
    person = _person(h=64, w=48); mask = _mask(h=64, w=48, editable_box=(0, 0, 48, 64))
    gen = _generated(h=32, w=32, color=(250, 0, 0))  # different size
    out = paste_back(gen, person, mask, prepared=True)
    assert out.size == (48, 64) and out.mode == "RGB"


def test_prepare_person_and_mask_catvton_geometry():
    person = _person(h=200, w=200); mask = _mask(h=200, w=200, editable_box=(0, 0, 200, 200))
    p, m = prepare_person_and_mask(person, mask, width=768, height=1024)
    assert p.size == (768, 1024) and m.size == (768, 1024)


def test_protected_outside_remains_identical_after_resize_and_paste():
    person = _person(h=768, w=768); mask = _mask(h=768, w=768, editable_box=(100, 100, 600, 600))
    person1024, mask1024 = prepare_person_and_mask(person, mask, 768, 1024)
    gen = _generated(h=1024, w=768, color=(1, 2, 3))
    out = paste_back(gen, person1024, mask1024, width=768, height=1024, prepared=True)
    assert verify_paste_back_protected_identical(out, person1024, mask1024)
    assert out.size == (768, 1024)
