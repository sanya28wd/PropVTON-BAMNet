# Pose-Guided Sampling (PGS) — Person 2

PGS adds **proportion-preserving latent corrections** inside CatVTON's frozen
DDIM denoising loop. Experiment C = CatVTON + BAM-Net M* + PGS. See also
`docs/PGS_DESIGN.md` (original design notes) and `pgs/`.

## Architecture

- **Frozen CatVTON backbone.** UNet + VAE `requires_grad_(False)`, `eval()`.
  PGS never modifies model weights; gradients are taken **only w.r.t. the current
  latent `x_t`**. (`pipeline.py` `unet.requires_grad_(False)`, `vae.requires_grad_(False)`.)
- **Frozen ViTPose.** `pgs/vitpose.py FrozenViTPose` (legacy MMPose, no NumPy
  decode, grad-enabled forward) **or** `pgs/vitpose_standalone.py
  FrozenStandaloneViTPose` (pure-PyTorch, no MMCV, STRICT key match). Outputs RAW
  heatmaps `[B,J,h,w]`. No `torch.no_grad` on the generated-image path.
- **Differentiable pose heatmaps → soft-argmax.** `pgs/soft_argmax.py
  soft_argmax_2d(heatmaps, beta)`: spatial `softmax(heatmap/β)`, returns
  normalized `(x,y)∈[0,1]` + peak-probability confidence; non-finite→invalid.
- **SIPS-based proportion constraints.** `pgs/sips.py calculate_sips`:
  `dist(a,b)/dist(c,d)` for configured `(a,b,c,d)`. **Seven ratios supplied by
  Person 3** (`pgs/sips_definitions.py`, `pgs.sips.ratio_definitions`). NOT
  invented. Reference computed once on the **original person** (no-grad); garment
  is never a reference.
- **Confidence-weighted proportion loss.** `pgs/proportion_loss.py`:
  `L = Σ w_r (r_gen − r_orig)² / Σ w_r`, `w_r`=min confidence of the 4 keypoints,
  invalid→0 weight; `None` if no valid ratios → correction skipped.
- **Latent corrections at selected denoising iterations.** `pipeline.py` +
  `pgs/latent_correction.py`. **RGB-only final inference** (see below).

## ViTPose details (verified on local checkpoint)

- Local `checkpoints/ViTPose/vitpose_small.pth`, 97,217,470 bytes, `{meta,state_dict}`.
- **ViTPose-Small + TopdownHeatmapSimpleHead, num_keypoints=17 (COCO-17), NOT
  wholebody-133.** The repo default config references a wholebody-133 checkpoint
  that is ABSENT. Keypoint ordering assumed COCO-17 (`pgs/vitpose_standalone.COCO17_NAMES`).
- Input 192×256 (W×H), bilinear resize, ImageNet mean/std. Heatmap output
  **[B,17,64,48]** for 256×192 input (num_deconv=2 → 4× backbone 16×12).
- **Provenance of local file unverified; numerical equivalence to official
  MMPose runtime not verified** (no MMCV/MMPose on this host). Strict
  `load_state_dict` key match against our reimplementation IS verified.
- Confidence = max spatial probability after softmax; `min_confidence` gate.
- **Distinction:** Person 2 uses **ViTPose** for differentiable PGS heatmaps.
  Person 3 uses **DWPose** for keypoint extraction/skeletons/etc. NOT
  interchangeable; outputs NOT assumed identical. SIPS keypoint indices must be
  keyed to the pose model actually used in PGS.

## CatVTON latent layout (audited against real loop)

- Latent `[B,4,H',W']`, H'=H/8, W'=W/8. **Spatial concatenation along `dim=-2`
  (height)**, person first: `[person_latent, garment_latent]`. NOT channel concat.
- Separately, UNet input channel-concats `dim=1`: `[x_t(4), mask(1), masked(4)]→9`.
- Garment mask latent half = zeros. Garment latent = clean condition.
- **Editable-person region:** person `mask`, `F.interpolate(nearest)→(H',W')`.
  `correction_mask="editable_person"`→editable only; `"whole_person"`→all person;
  **garment half always zeroed.** Protected person pixels not corrected. (Paste-back
  then protects them at image level.)
- **Person height** = `masked_latent.shape[-2]`; `person_first=True`.

## PGS scheduled correction (actual loop)

At 0-based denoise `i`, `pgs_runtime.config.should_correct(i)`:
```
latent_for_grad = latents.detach().requires_grad_(True)
noise_pred = _predict_noise(latent_for_grad, t, ...)             # frozen UNet
pred_x0    = ddim_pred_original_sample(scheduler, noise_pred, t, latent_for_grad)
person_x0  = pred_x0.split(person_height, dim=-2)[0]
decoded    = vae.decode(person_x0 / scaling_factor).sample        # frozen VAE
generated_rgb = (decoded/2 + 0.5).clamp(0,1)                      # [B,3,H,W] RGB
loss, valid_count = pgs_runtime(generated_rgb)
if loss is not None and valid_count>0:
    latents,_ = normalized_masked_correction(latent_for_grad, loss, correction_mask,
                    strength_at(i), epsilon, person_height, person_first=True)
noise_pred = _predict_noise(latents, t, ...)                      # reevaluate at corrected x_t
latents = scheduler.step(noise_pred, t, latents, **extra).prev_sample
```
- `scheduler` = CatVTON **DDIM**; `ddim_pred_original_sample` matches installed
  diffusers (`epsilon`/`sample`/`v_prediction`, thresholding/clip branches).
- Only scheduled `torch.enable_grad()` block; rest `@torch.no_grad`.
- **Correction does not touch frozen weights, garment latents, protected person,
  `masked_latent_concat`, `mask_latent_concat`.** `torch.autograd.grad(loss,x_t)` only.
- **scheduling** `forward_iteration_indices`, per-step `strength_by_step`, `strength_at`.
- **correction strength ρ** below.

## ρ (rho) — correction strength

**ρ = `pgs.correction_strength`.** Precisely, in `normalized_masked_correction`:
```
g   = ∂L/∂x_t                      # only editable person entries kept
RMS = sqrt( Σ_editable g² / Σmask + epsilon )
x_t' = x_t − ρ · mask · g / RMS     # then detached
```
- ρ scales an **RMS-normalized** latent step; `ρ=0` → no-op **no-correction baseline**.
- Per-step `pgs.strength_by_step[i]` overrides ρ at denoise index `i`.
- **ρ is NOT** β (soft-argmax temp), `min_confidence`, `guidance_scale`, DDIM `eta`,
  `epsilon`, DDIM clip/threshold, or `num_inference_steps`. 
- ρ sweep: `scripts/pgs_rho_sweep.py` (`--rho-values ...`, includes ρ=0; all else fixed).

## RGB-only final inference

Final output decodes **only** `x0` person-half latents → RGB; **no pose/DWPose/
skeleton input at final inference.** ViTPose is used only inside scheduled
corrections. Paste-back uses person + mask, not pose. (Verified code + synthetic
test `tests/test_pgs_in_catvton_loop.py`.)

## SIPS — what Person 3 must provide

Exactly **seven** `name -> [a,b,c,d]`, `dist(a,b)/dist(c,d)`, keyed to the
ViTPose ordering used (COCO-17 vs wholebody-133 confirmed), coordinate convention
(normalized [0,1], top-left origin as `soft_argmax` emits), `min_confidence`,
missing-keypoint handling, `eps`, reference=original person. **Not invented.**
`pgs.sips.ratio_definitions` empty → `build_pgs_runtime` raises; **Experiment C BLOCKED**.

## Running Experiment C

```bash
# after Person-1 BAM-Net + bamnet_M masks, compatible ViTPose ckpt, Person-3 7 SIPS:
python inference/run_experiment.py --experiment C --config configs/experiment_c.yaml \
    --mask-source bamnet --device cpu --precision fp32 --num-pairs 4 \
    --rho 0.01 --vitpose-checkpoint checkpoints/ViTPose/<compatible>.pth \
    --sips-file <person3>/sips_seven.yaml --output-dir outputs/C
```
See `docs/REPRODUCIBILITY.md`.
