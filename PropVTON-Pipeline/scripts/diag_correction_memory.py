"""Diagnostic: measure peak RSS of one PGS correction block (no image output).

Reproduces the exact grad-enabled block from the pipeline:
  _predict_noise (CFG, grad) -> ddim x0 -> VAE decode person half ->
  preview -> ViTPose -> loss -> backward -> latent correction
Runs it on pair 2's real inputs with a synthetic random latent (matching
in-loop conditions at a mid denoise step) and samples RSS before/after.
NOT inference: produces no outputs; exits after one correction.
"""
import gc
import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("catvtoncode"))

import psutil
import torch
import yaml
from PIL import Image

PROC = psutil.Process(os.getpid())


def rss_mb():
    return PROC.memory_info().rss // 1024 // 1024


def avail_mb():
    return psutil.virtual_memory().available // 1024 // 1024


def main():
    print(f"[t=0] rss={rss_mb()}MB avail={avail_mb()}MB", flush=True)

    from inference.pgs_factory import build_pgs_runtime
    from inference.catvton_loader import CatVTONSettings, load_catvton_pipeline
    from pgs.latent_correction import normalized_masked_correction
    from pgs.scheduler import ddim_pred_original_sample
    import importlib.util
    _u = importlib.util.spec_from_file_location(
        "catvton_utils", os.path.join("catvtoncode", "Comfyui-CatVTON", "utils.py"))
    _um = importlib.util.module_from_spec(_u)
    _u.loader.exec_module(_um)
    compute_vae_encodings = _um.compute_vae_encodings
    prepare_image = _um.prepare_image
    prepare_mask_image = _um.prepare_mask_image
    resize_and_crop = _um.resize_and_crop
    resize_and_padding = _um.resize_and_padding

    with open("configs/experiment_c.yaml") as f:
        pgs_cfg = yaml.safe_load(f)["pgs"]
    pgs = build_pgs_runtime(pgs_cfg, device="cpu", expected_image_hw=(1024, 768))
    print(f"[vitpose] rss={rss_mb()}MB avail={avail_mb()}MB", flush=True)

    settings = CatVTONSettings(device="cpu", precision="fp32")
    pipe = load_catvton_pipeline(settings)
    print(f"[pipeline] rss={rss_mb()}MB avail={avail_mb()}MB", flush=True)

    # Pair 2 inputs
    person = Image.open("data/VTON-HD/test/image/02532_00.jpg").convert("RGB")
    garment = Image.open("data/VTON-HD/test/cloth/14096_00.jpg").convert("RGB")
    mask = Image.open("data/derived/test/bamnet_M/02532_00__14096_00.png").convert("L")

    # Prepare exactly like __call__
    image = prepare_image(resize_and_crop(person, (768, 1024))).to("cpu", dtype=torch.float32)
    condition = prepare_image(resize_and_padding(garment, (768, 1024))).to("cpu", dtype=torch.float32)
    m = prepare_mask_image(mask).to("cpu", dtype=torch.float32)
    original_person_rgb = image.float().div(2).add(0.5).clamp(0, 1)
    person_edit_mask = m
    masked_image = image * (m < 0.5)
    with torch.no_grad():
        masked_latent = compute_vae_encodings(masked_image, pipe.vae)
        condition_latent = compute_vae_encodings(condition, pipe.vae)
    mask_latent = torch.nn.functional.interpolate(m, size=masked_latent.shape[-2:], mode="nearest")
    person_height = masked_latent.shape[-2]
    print(f"[latents] rss={rss_mb()}MB avail={avail_mb()}MB", flush=True)

    concat_dim = -2
    guidance_scale = 2.5
    masked_latent_concat = torch.cat([masked_latent, condition_latent], dim=concat_dim)
    mask_latent_concat = torch.cat([mask_latent, torch.zeros_like(mask_latent)], dim=concat_dim)
    cfg_concat = torch.cat([
        torch.cat([masked_latent, torch.zeros_like(condition_latent)], dim=concat_dim),
        masked_latent_concat])
    mask_cfg = torch.cat([mask_latent_concat] * 2)

    # Mid-denoise latent (t index 9 of 50 with timesteps spacing)
    pipe.noise_scheduler.set_timesteps(50, device="cpu")
    t = pipe.noise_scheduler.timesteps[9]
    print(f"timestep t={t}", flush=True)

    g = torch.Generator().manual_seed(42)
    latents = torch.randn(masked_latent_concat.shape, generator=g) * pipe.noise_scheduler.init_noise_sigma

    peak = {"rss": rss_mb(), "t": 0.0}
    t0 = time.time()

    class PeakTracker:
        # sample RSS during backward via a module hook on the UNet? simpler:
        # thread sampling
        pass

    import threading
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            r = rss_mb()
            if r > peak["rss"]:
                peak["rss"] = r
            time.sleep(0.25)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    # === exact correction block (native per-block gradient checkpointing
    #     enabled by load_catvton_pipeline) ===
    with torch.enable_grad():
        latent_for_grad = latents.detach().requires_grad_(True)
        model_input = torch.cat([latent_for_grad] * 2)
        model_input = pipe.noise_scheduler.scale_model_input(model_input, t)
        model_input = torch.cat([model_input, mask_cfg, cfg_concat], dim=1)
        noise_pred = pipe.unet(model_input, t.to("cpu"), encoder_hidden_states=None, return_dict=False)[0]
        noise_uncond, noise_cond = noise_pred.chunk(2)
        noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
        print(f"[unet fwd] rss={rss_mb()}MB peak={peak['rss']}MB avail={avail_mb()}MB "
              f"({time.time()-t0:.0f}s)", flush=True)
        pred_x0 = ddim_pred_original_sample(pipe.noise_scheduler, noise_pred, t, latent_for_grad)
        person_x0 = pred_x0.split(person_height, dim=concat_dim)[0]
        decoded = pipe.vae.decode(person_x0 / pipe.vae.config.scaling_factor).sample
        decoded_rgb = (decoded.float() / 2 + 0.5).clamp(0, 1)
        print(f"[vae decode] rss={rss_mb()}MB peak={peak['rss']}MB avail={avail_mb()}MB "
              f"({time.time()-t0:.0f}s)", flush=True)
        pgs.set_reference(original_person_rgb)  # normally done once before loop
        loss, count, reason = pgs(decoded_rgb, person_edit_mask, original_person_rgb)
        print(f"[loss] loss={loss} count={count} reason={reason} "
              f"rss={rss_mb()}MB peak={peak['rss']}MB ({time.time()-t0:.0f}s)", flush=True)
        if loss is not None and count > 0:
            correction_mask = torch.nn.functional.interpolate(
                person_edit_mask.float(), size=masked_latent.shape[-2:], mode="nearest")
            latents, _ = normalized_masked_correction(
                latent_for_grad, loss, correction_mask, 0.01,
                epsilon=1e-8, person_height=person_height, person_first=True)
            print(f"[correction] rss={rss_mb()}MB peak={peak['rss']}MB avail={avail_mb()}MB "
                  f"({time.time()-t0:.0f}s)", flush=True)
        else:
            latents = latents.detach()

    del latent_for_grad, noise_pred, decoded, decoded_rgb
    gc.collect()
    stop.set(); th.join(timeout=1)
    print(f"[done] final rss={rss_mb()}MB PEAK={peak['rss']}MB avail={avail_mb()}MB "
          f"total={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
