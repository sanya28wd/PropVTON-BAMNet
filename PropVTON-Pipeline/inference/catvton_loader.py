"""Checkpoint-explicit CatVTON pipeline loading (Experiment A/B/C).

Loads `CatVTONPipeline` from the in-repo ComfyUI-CatVTON checkout using ONLY
local checkpoints; never triggers a Hugging Face `snapshot_download`. All
runtime-critical settings are explicit so a run is reproducible.

CatVTON source: `catvtoncode/Comfyui-CatVTON` (ComfyUI port; canonical upstream
Zheng-Chong/CatVTON; see docs/CATVTON_BASELINE.md + .gitmodules).

Default local checkpoints (verified present; see docs/CHECKPOINT_MANIFEST.md):
  base_ckpt  checkpoints/SD15-inpainting           (Stable Diffusion 1.5 inpainting; scheduler + unet)
  attn_ckpt  checkpoints/CatVTON                   (CatVTON; mix-48k-1024/attention/model.safetensors)
  vae_ckpt   checkpoints/sd-vae-ft-mse             (stabilityai sd-vae-ft-mse; scaling_factor 0.18215)

The package directory name `Comfyui-CatVTON` contains a hyphen and is not a
normal Python identifier; we load it with `importlib` and add `catvtoncode`
(repo root already on `sys.path`).
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATVTON_DIR = PROJECT_ROOT / "catvtoncode" / "Comfyui-CatVTON"

PRECISION_MAP = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16,
                 "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


@dataclass(frozen=True)
class CatVTONSettings:
    """Explicit, reproducible inference settings (mirrors configs/*.yaml)."""
    base_ckpt: str = "checkpoints/SD15-inpainting"
    attn_ckpt: str = "checkpoints/CatVTON"
    attn_ckpt_version: str = "mix"
    vae_ckpt: str = "checkpoints/sd-vae-ft-mse"
    precision: str = "fp32"
    device: str = "auto"
    # inference-time (passed to __call__)
    height: int = 1024
    width: int = 768
    num_inference_steps: int = 50
    guidance_scale: float = 2.5
    seed: int = 42
    eta: float = 1.0
    batch_size: int = 1
    # memory
    chunked_attention_query_size: int = 512  # informational; processor is chunked in-repo

    @property
    def weight_dtype(self) -> torch.dtype:
        try:
            return PRECISION_MAP[self.precision.lower()]
        except KeyError as exc:
            raise ValueError(f"unknown precision {self.precision!r}; use fp32/fp16/bf16") from exc


def _resolve_local(path: str | Path) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"local checkpoint path not found: {p}")
    return str(p)


def load_catvton_pipeline(settings: CatVTONSettings | None = None, **overrides: Any):
    """Load `CatVTONPipeline` with explicit local checkpoints; no network download.

    Guarantees `attn_ckpt` resolves to an existing local directory so
    `CatVTONPipeline.auto_attn_ckpt_load` does NOT call `snapshot_download`.
    """
    if settings is None:
        settings = CatVTONSettings(**overrides)
    elif overrides:
        raise ValueError("pass either settings or keyword overrides, not both")

    # Ensure repo root + CatVTON checkout importable (hyphenated package name).
    for entry in (str(PROJECT_ROOT), str(PROJECT_ROOT / "catvtoncode")):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    pkg = importlib.import_module("Comfyui-CatVTON")
    CatVTONPipeline = pkg.CatVTONPipeline  # noqa: N806

    from models.device import resolve_device

    base_ckpt = _resolve_local(settings.base_ckpt)
    attn_ckpt = _resolve_local(settings.attn_ckpt)
    vae_ckpt = _resolve_local(settings.vae_ckpt)

    # Sanity: CatVTON needs scheduler + unet in base; attention dir must exist.
    for needed in ("scheduler", "unet"):
        if not (Path(base_ckpt) / needed).exists():
            raise FileNotFoundError(f"base_ckpt missing subfolder {needed!r}: {base_ckpt}")
    # CatVTON uses fixed sub-folder names; mix -> mix-48k-1024
    sub = {"mix": "mix-48k-1024", "vitonhd": "vitonhd-16k-512", "dresscode": "dresscode-16k-512"}[settings.attn_ckpt_version]
    attn_dir = Path(attn_ckpt) / sub / "attention"
    if not attn_dir.is_dir():
        raise FileNotFoundError(f"CatVTON attention directory not found: {attn_dir}")

    device = resolve_device(settings.device)
    pipe = CatVTONPipeline(
        base_ckpt=base_ckpt,
        attn_ckpt=attn_ckpt,
        attn_ckpt_version=settings.attn_ckpt_version,
        weight_dtype=settings.weight_dtype,
        device=device,
        use_tf32=False,  # reproducibility; TF32 would change numerics on CUDA
        vae_ckpt=vae_ckpt,
    )
    # Freeze everything (CatVTON already does; assert for safety).
    pipe.unet.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    pipe.unet.eval()
    pipe.vae.eval()
    # Native per-block gradient checkpointing (use_reentrant=False). Under the
    # normal no-grad denoising steps this is INERT (both modules gate on
    # torch.is_grad_enabled()); it only activates inside PGS's grad-enabled
    # correction block, where it bounds the UNet/VAE-decoder activation peak
    # (~7.6 GB -> ~3-4 GB on CPU). Recomputation in fp32 is deterministic, so
    # gradients are identical to the non-checkpointed path. Memory management
    # only; no algorithm change. Without this, macOS jetsam kills the process
    # during the correction backward (peak exceeds available memory).
    pipe.unet.enable_gradient_checkpointing()
    pipe.vae.enable_gradient_checkpointing()
    return pipe


def make_generator(seed: int, device: torch.device | str) -> torch.Generator:
    """Deterministic generator on pipe device; caller also seeds global RNG for VAE sampling."""
    return torch.Generator(device=device).manual_seed(int(seed))
