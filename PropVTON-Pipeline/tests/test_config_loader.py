"""Experiment configuration validation + defaults merge (Phase 5)."""
import pytest

from inference.config_loader import load_config, validate_config


def test_defaults_merge_and_validation(tmp_path):
    (tmp_path / "base.yaml").write_text("resolution: {height: 1024, width: 768}\ncatvton: {num_inference_steps: 50, guidance_scale: 2.5}\nruntime: {precision: fp32}\nbatch_size: 1\nmask_source: automasker\n")
    (tmp_path / "child.yaml").write_text("defaults: base.yaml\nexperiment: A\nmask_source: automasker\n")
    cfg = load_config(tmp_path / "child.yaml")
    assert cfg["resolution"]["height"] == 1024 and cfg["catvton"]["num_inference_steps"] == 50
    assert cfg["experiment"] == "A" and "defaults" not in cfg


def test_real_experiment_configs_load():
    a = load_config("configs/experiment_a.yaml"); assert a["experiment"] == "A" and a["mask_source"] == "automasker" and not a["pgs"]["enabled"]
    b = load_config("configs/experiment_b.yaml"); assert b["experiment"] == "B" and b["mask_source"] == "bamnet" and not b["pgs"]["enabled"]
    c = load_config("configs/experiment_c.yaml"); assert c["experiment"] == "C" and c["mask_source"] == "bamnet" and c["pgs"]["enabled"]
    assert c["resolution"] == {"height": 1024, "width": 768} and c["batch_size"] == 1
    assert c["catvton"]["num_inference_steps"] == 50 and c["catvton"]["guidance_scale"] == 2.5


def test_invalid_configs_rejected():
    with pytest.raises(ValueError): validate_config({"resolution": {"height": 100, "width": 100}})  # not /8
    with pytest.raises(ValueError): validate_config({"batch_size": 0})
    with pytest.raises(ValueError): validate_config({"mask_source": "nope"})
    with pytest.raises(ValueError): validate_config({"experiment": "A", "mask_source": "bamnet"})
    with pytest.raises(ValueError): validate_config({"experiment": "B", "mask_source": "automasker"})
    with pytest.raises(ValueError):
        validate_config({"experiment": "C", "mask_source": "bamnet", "pgs": {"enabled": True, "correction_strength": -1}})
    with pytest.raises(ValueError):
        validate_config({"experiment": "C", "mask_source": "bamnet",
                         "catvton": {"num_inference_steps": 10},
                         "pgs": {"enabled": True, "forward_iteration_indices": [12]}})
