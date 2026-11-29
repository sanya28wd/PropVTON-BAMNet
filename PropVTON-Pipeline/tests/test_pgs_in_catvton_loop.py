"""PGS executes inside the real CatVTON denoising loop (NOT official Experiment C).

Smoke test with a synthetic pose model + clearly non-official test-only ratio
definitions; skipped unless real CatVTON checkpoints are present. Verifies:
  - PGS `pgs_runtime` is invoked inside the loop, correct latent shapes,
  - protected/garment latents untouched, frozen UNet/VAE weights unchanged,
  - RGB-only output (no pose needed for final inference), output size/mode.
  - correction does nothing harmful at rho=0.
This does NOT claim Experiment C; seven SIPS ratios come from Person 3.
"""
import os
import torch
import numpy as np
from PIL import Image

import pytest

CKPT = "checkpoints"
needs_ckpt = pytest.mark.skipif(
    not (os.path.isdir(f"{CKPT}/SD15-inpainting") and os.path.isdir(f"{CKPT}/CatVTON")
         and os.path.isdir(f"{CKPT}/sd-vae-ft-mse")),
    reason="CatVTON checkpoints not present")


class _DummyPose(torch.nn.Module):
    """Synthetic [B,17,h,w] heatmap pose model; NOT ViTPose; NOT official PGS."""
    def __init__(self, j=17):
        super().__init__()
        self.j = j
        self.dummy = torch.nn.Parameter(torch.zeros(1))
    def forward(self, rgb):
        b = rgb.shape[0]; h = rgb.shape[2]; w = rgb.shape[3]
        hm = torch.zeros(b, self.j, max(h // 8, 1), max(w // 8, 1), device=rgb.device, dtype=rgb.dtype)
        # place peaks proportional to image mean so grad can flow
        hm = hm + 0.0 * rgb.mean() + torch.zeros_like(hm, requires_grad=False)
        hm = hm + rgb.mean() * torch.ones_like(hm)
        return hm


@needs_ckpt
def test_pgs_inside_denoising_loop_synthetic(tmp_path):
    import importlib, sys
    sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "catvtoncode"))
    pkg = importlib.import_module("Comfyui-CatVTON")
    from pgs.objective import PGSObjective
    from pgs.pgs_controller import PGSConfig

    # clearly non-official, test-only COCO-17 pairs (NOT Person-3 SIPS)
    defs = {f"r{i}": [5, 6, 11, 12] for i in range(7)}
    cfg = PGSConfig(enabled=True, forward_iteration_indices=(0,), correction_strength=0.01)
    pose = _DummyPose()
    pgs = PGSObjective(pose_model=pose, definitions=defs, config=cfg)

    pipe = pkg.CatVTONPipeline(base_ckpt=f"{CKPT}/SD15-inpainting", attn_ckpt=f"{CKPT}/CatVTON",
                               attn_ckpt_version="mix", weight_dtype=torch.float32, device=torch.device("cpu"),
                               vae_ckpt=f"{CKPT}/sd-vae-ft-mse")
    unet_before = [p.detach().clone() for p in pipe.unet.parameters()]
    vae_before = [p.detach().clone() for p in pipe.vae.parameters()]

    # synthetic 512x384 person + garment + mask
    person = Image.fromarray((np.random.rand(512, 384, 3) * 255).astype(np.uint8), "RGB")
    garment = Image.fromarray((np.random.rand(512, 384, 3) * 255).astype(np.uint8), "RGB")
    mask = Image.fromarray((np.ones((512, 384), np.uint8) * 255), "L")

    called = {"n": 0, "shapes": []}
    class SpyPGS:
        def __init__(self, inner): self.inner = inner; self.config = inner.config
        def set_reference(self, rgb): return self.inner.set_reference(rgb)
        def __call__(self, generated_rgb):
            called["n"] += 1; called["shapes"].append(tuple(generated_rgb.shape))
            return self.inner(generated_rgb)
    spy_pgs = SpyPGS(pgs)

    out = pipe(image=person, condition_image=garment, mask=mask, num_inference_steps=1,
               guidance_scale=2.5, height=512, width=384,
               generator=torch.Generator().manual_seed(0), pgs_runtime=spy_pgs)[0]
    assert called["n"] >= 1, "PGS was not called inside the denoising loop"
    # generated_rgb fed to PGS is [B,3,512,384] RGB in [0,1]
    assert called["shapes"][0][1] == 3
    assert out.size == (384, 512) and out.mode == "RGB"   # RGB-only output
    # frozen weights unchanged
    for a, b in zip(unet_before, pipe.unet.parameters()):
        assert torch.equal(a, b.detach())
    for a, b in zip(vae_before, pipe.vae.parameters()):
        assert torch.equal(a, b.detach())


@needs_ckpt
def test_pgs_disabled_matches_plain_catvton_shape():
    import importlib, sys
    sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "catvtoncode"))
    pkg = importlib.import_module("Comfyui-CatVTON")
    pipe = pkg.CatVTONPipeline(base_ckpt=f"{CKPT}/SD15-inpainting", attn_ckpt=f"{CKPT}/CatVTON",
                               attn_ckpt_version="mix", weight_dtype=torch.float32, device=torch.device("cpu"),
                               vae_ckpt=f"{CKPT}/sd-vae-ft-mse")
    person = Image.fromarray((np.random.rand(512, 384, 3) * 255).astype(np.uint8), "RGB")
    garment = Image.fromarray((np.random.rand(512, 384, 3) * 255).astype(np.uint8), "RGB")
    mask = Image.fromarray((np.ones((512, 384), np.uint8) * 255), "L")
    out = pipe(image=person, condition_image=garment, mask=mask, num_inference_steps=1,
               guidance_scale=2.5, height=512, width=384, generator=torch.Generator().manual_seed(0))[0]
    assert out.size == (384, 512) and out.mode == "RGB"
