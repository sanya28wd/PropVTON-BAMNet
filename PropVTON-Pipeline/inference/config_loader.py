"""Experiment config loader with `defaults:` merge + validation.

`configs/experiment_{a,b,c}.yaml` use `defaults: experiment.yaml`. We resolve
that relative to the config file's directory, deep-merge, then validate. The
`defaults:` key itself is removed. Unknown top-level keys are allowed but
reported. Nothing here changes research methodology; it only makes settings
explicit.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_TOP = {
    "resolution", "batch_size", "runtime", "development", "catvton", "mask_source",
    "masks", "pgs", "dataset", "checkpoints", "experiment", "defaults",
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml(path: Path) -> dict:
    import yaml
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config {path} must be a mapping at top level")
    return data


def load_config(path: str | Path, _seen: set[Path] | None = None) -> dict:
    """Load YAML, resolving `defaults:` (single name or list), deep-merge, validate."""
    path = Path(path)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path) if not path.exists() else path
    path = path.resolve()
    _seen = _seen or set()
    if path in _seen:
        raise ValueError(f"circular defaults in config: {path}")
    _seen.add(path)

    data = _load_yaml(path)
    defaults = data.pop("defaults", None)
    base: dict = {}
    if defaults:
        names = defaults if isinstance(defaults, list) else [defaults]
        for name in names:
            dpath = Path(name)
            if not dpath.is_absolute():
                dpath = (path.parent / dpath)
            if dpath.suffix == "":
                dpath = dpath.with_suffix(".yaml")
            base = _deep_merge(base, load_config(dpath, _seen))
    merged = _deep_merge(base, data)
    validate_config(merged)
    return merged


def validate_config(cfg: dict) -> None:
    """Validate experiment configuration; raise ValueError on inconsistencies."""
    errors: list[str] = []
    res = cfg.get("resolution", {})
    h, w = res.get("height", 1024), res.get("width", 768)
    if not isinstance(h, int) or not isinstance(w, int) or h <= 0 or w <= 0:
        errors.append(f"resolution must be positive ints, got {res}")
    if h % 8 or w % 8:
        errors.append(f"resolution {h}x{w} must be divisible by 8 (VAE scale factor)")
    bs = cfg.get("batch_size", 1)
    if not isinstance(bs, int) or bs < 1:
        errors.append(f"batch_size must be positive int, got {bs}")
    cat = cfg.get("catvton", {})
    steps = cat.get("num_inference_steps", 50)
    if not isinstance(steps, int) or steps < 1:
        errors.append(f"catvton.num_inference_steps must be >=1 int, got {steps}")
    gs = cat.get("guidance_scale", 2.5)
    if not isinstance(gs, (int, float)) or gs < 0:
        errors.append(f"catvton.guidance_scale must be >=0, got {gs}")
    prec = cfg.get("runtime", {}).get("precision", "fp32")
    if prec not in {"fp32", "fp16", "bf16", "float32", "float16", "bfloat16"}:
        errors.append(f"runtime.precision invalid: {prec}")
    ms = cfg.get("mask_source", "automasker")
    if ms not in {"automasker", "bamnet", "auto"}:
        errors.append(f"mask_source invalid: {ms}")
    exp = cfg.get("experiment")
    if exp is not None:
        if exp not in {"A", "B", "C"}:
            errors.append(f"experiment must be A/B/C, got {exp}")
        elif exp == "A" and ms != "automasker":
            errors.append("Experiment A must use mask_source=automasker")
        elif exp in {"B", "C"} and ms != "bamnet":
            errors.append(f"Experiment {exp} must use mask_source=bamnet")
    pgs = cfg.get("pgs", {})
    if pgs.get("enabled"):
        if exp == "A":
            errors.append("PGS cannot be enabled for Experiment A")
        cs = pgs.get("correction_strength", 0.01)
        if not isinstance(cs, (int, float)) or cs < 0:
            errors.append(f"pgs.correction_strength (ρ) must be >=0, got {cs}")
        beta = pgs.get("beta", pgs.get("soft_argmax_temperature", 0.1))
        if not isinstance(beta, (int, float)) or beta <= 0:
            errors.append(f"pgs beta must be >0, got {beta}")
        idxs = pgs.get("forward_iteration_indices", [])
        if any((not isinstance(i, int)) or i < 0 for i in idxs):
            errors.append(f"pgs.forward_iteration_indices must be nonnegative ints, got {idxs}")
        if idxs and max(idxs) >= steps:
            errors.append(f"pgs.forward_iteration_indices max {max(idxs)} >= num_inference_steps {steps}")
        if pgs.get("correction_mask", "editable_person") not in {"editable_person", "whole_person"}:
            errors.append("pgs.correction_mask invalid")
        # NOTE: seven-SIPS readiness is checked at runtime in inference/pgs_factory.py
        # (build_pgs_runtime), not here, so draft C configs remain loadable for inspection.
    unknown = sorted(set(cfg.keys()) - ALLOWED_TOP)
    if unknown:
        # not fatal; surfaced for callers
        cfg["_unknown_top_level_keys"] = unknown
    if errors:
        raise ValueError("invalid experiment config:\n  - " + "\n  - ".join(errors))
