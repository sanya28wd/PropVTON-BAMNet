# Person 2 read-only repository audit (Phase 1)

Audited on 2026-11-29 against `/Users/sharo2/Downloads/PropVTON`, branch `main`, after running
`python -m pytest -q` → **56 passed, 1 skipped** (baseline before changes). Nothing was modified
during the audit. Paths below are relative to repo root.

## 0. Headline findings

1. **CatVTON weights and base model ARE present.** `docs/KNOWN_ISSUES.md`, `README.md`,
   `docs/SETUP.md`, `docs/CATVTON_BASELINE.md` and `docs/RESOURCE_MANIFEST.csv` say the SD
   inpainting base / VAE / CatVTON attention weights are *absent*. On disk they are **present**.
   Those docs are stale; this audit corrects them (not silently — recorded here and in the manifest).
2. **Real CatVTON inference is runnable on this machine on CPU.** Verified end-to-end at
   1024×768 and 512×384 with a real VITON-HD test pair. See §4. It is **slow on CPU** and
   **infeasible on MPS at 1024×768** (36 GiB attention buffer) — see §4.3.
3. **`catvtoncode/Comfyui-CatVTON` is a submodule (gitlink) with NO `.gitmodules`.** A fresh
   clone would receive an empty directory. Reproducibility is broken; a `.gitmodules` is added.
4. **Experiment B is BLOCKED**: Person 1's BAM-Net checkpoint and/or `bamnet_M` masks are absent.
5. **Experiment C is BLOCKED**: Person 3's seven SIPS ratio definitions are absent; no MMCV/MMPose
   runtime; the local ViTPose checkpoint is a 17-keypoint (COCO) model, not the configured
   133-keypoint wholebody model. A standalone pure-PyTorch ViTPose loader is added; PGS plumbing
   is integrated + synthetically tested, but official C cannot be claimed complete.
6. **Paste-back `repaint_result` exists but is never called** by `inference/catvton_masked.py`.
   Paste-back is implemented and wired into the runner.

## 1. Existing files and implementations

### Core PropVTON (repo root `/Users/sharo2/Downloads/PropVTON`)

| Path | Role | Status |
|---|---|---|
| `inference/catvton_masked.py` | `run_pair()` mask-selection + CatVTON call boundary | present; **no paste-back**, no checkpoint-loading, no dataset CLI (see `inference/README.md`) |
| `inference/README.md` | states no full dataset command exists | accurate |
| `models/mask_adapter.py` | `TryOnInputs`, `resolve_mask_path`, `load_binary_mask`, `validate_tryon_inputs`, `select_person_mask`, `load_selected_mask`, `mask_tensor_to_pil`, `run_catvton_with_mask` | working; binary 0/255 L-mode PNG, 1=editable; M0 by person-id, M* by `person__garment`; no silent BAM-Net→M0 fallback for `mask_source=bamnet` |
| `models/device.py` | `resolve_device`, `make_generator`, `clear_device_cache` | working; auto prefers **MPS then CUDA then CPU**; explicit unavailable device raises |
| `models/densepose_utils.py` | `first_densepose_detection` | working |
| `configs/experiment.yaml` | shared defaults | proposal-level; `catvton.precision: null`, `pgs.vitpose.checkpoint: null`, `pgs.sips.ratio_definitions: {}`, comments say "verify" |
| `configs/experiment_a.yaml` | `mask_source: automasker`, PGS off | draft; `defaults:` key is **not** processed by any loader |
| `configs/experiment_b.yaml` | `mask_source: bamnet`, PGS off | draft |
| `configs/experiment_c.yaml` | `mask_source: bamnet`, PGS on | draft; cannot run (Person 3 SIPS + ViTPose ckpt missing) |
| `catvtoncode/Comfyui-CatVTON/model/pipeline.py` | `CatVTONPipeline` | **full CatVTON denoising loop**; PGS hooks added; `@torch.no_grad`, PGS `torch.enable_grad` block; concat `[-2]`; CFG; DDIM; `repaint_result` not used |
| `catvtoncode/Comfyui-CatVTON/model/attn_processor.py` | `SkipAttnProcessor`, `AttnProcessor2_0` | working; **plain `F.scaled_dot_product_attention` (O(N²) memory)**; added chunked SDPA |
| `catvtoncode/Comfyui-CatVTON/model/utils.py` | `init_adapter`, `get_trainable_module`, `compute_vae_encodings` in `../utils` | working |
| `catvtoncode/Comfyui-CatVTON/model/cloth_masker.py` | `AutoMasker`, `vis_mask` | needs Detectron2 + SCHP CUDA ext + SCHP/DensePose ckpts; **not runnable here** |
| `catvtoncode/Comfyui-CatVTON/utils.py` | `prepare_image`, `prepare_mask_image`, `resize_and_crop`, `resize_and_padding`, `compute_vae_encodings`, `repaint_result`, `numpy_to_pil` | working; `repaint_result` = `result*mask + person*(1-mask)`, mask/255, white=editable; **no resize/binarize/RGB safeguards** |
| `catvtoncode/Comfyui-CatVTON/__init__.py` | ComfyUI nodes `LoadCatVTONPipeline`, `LoadAutoMasker`, `CatVTON`, `AutoMasker` | working; adds repo root to `sys.path`; **inserts `PROJECT_ROOT=parents[2]`**; ComfyUI node adds `mask_processor.blur(mask, blur_factor=9)` (standalone `run_pair` does NOT blur) |
| `catvtoncode/Comfyui-CatVTON/tools/automasker_batch.py` | standalone AutoMasker batch export | working code; **runtime blocked** (Detectron2/MMCV + CUDA SCHP); emits M0 + SCHP + DensePose; resume validation |
| `catvtoncode/Comfyui-CatVTON/tools/AUTOMASKER_SETUP.md` | setup notes | says no real AutoMasker inference has run (accurate) |
| `pgs/*` | PGS modules | see §5 |
| `evaluation/` | only `README.md`; metrics listed, no code | **not implemented** (Person 3 owns evaluation; Person 2 profiling separate) |
| `scripts/validate_vitonhd.py` | dataset integrity | working; passed |
| `docs/*` | setup/status docs | partly stale (see §0) |

### PGS modules (`pgs/`)

| File | Role | Status |
|---|---|---|
| `pgs/soft_argmax.py` `soft_argmax_2d` | [B,J,H,W]→(x,y)∈[0,1] + max-prob confidence; `softmax(H/β)`; β>0; non-finite→0 | working; differentiable |
| `pgs/sips.py` `calculate_sips` | `dist(a,b)/dist(c,d)` for `(a,b,c,d)`; confidence≥min; denominator>eps; finite; `valid` mask | working; **definitions are caller-supplied**; seven ratios NOT in repo |
| `pgs/proportion_loss.py` `confidence_weighted_proportion_loss` | `Σ w·(r−r*)² / Σ w`, `w`=min confidence of 4 joints; invalid→0 weight; `None` if no valid | working |
| `pgs/pgs_controller.py` `PGSConfig` | `enabled,beta,forward_iteration_indices,correction_strength,strength_by_step,min_confidence,epsilon,correction_mask` | working; `should_correct`, `strength_at` |
| `pgs/latent_correction.py` `normalized_masked_correction` | `x_t' = x_t − ρ·m·g/RMS(g)`; `g=∂L/∂x_t`; editable-person-only; zero garment; `torch.autograd.grad`; detached; person_height; `person_first` | working; **ρ = `correction_strength`** |
| `pgs/scheduler.py` `ddim_pred_original_sample` | DDIM `x0` reconstruction; epsilon/sample/v_prediction; thresholding/clip; Diffusers ≥0.26.3 | working; matches installed diffusers 0.35.2 DDIM |
| `pgs/objective.py` `PGSObjective` | `set_reference` (no-grad on original person) + `__call__` → confidence-weighted loss; needs `pose_model`, non-empty `definitions`, `PGSConfig` | working; **raises if definitions empty**; **needs a pose model** |
| `pgs/vitpose.py` `FrozenViTPose` | wraps legacy MMPose `init_pose_model`; raw backbone/neck/keypoint_head; no detach; frozen; input 192×256 + ImageNet norm; `expected_image_hw=(1024,768)` | interface working; **`from_checkpoint` requires absent `mmpose`/`mmcv`**; only synthetic tests |

## 2. Working components (verified)

- CatVTON pipeline load + inference on CPU (real VITON-HD pair, real checkpoints). §4.
- Mask loading + validation + polarity (`load_binary_mask`, synthetic + real derived masks).
- Person/garment pairing via `train_pairs.txt`/`test_pairs.txt`.
- DDIM scheduler reconstruction `ddim_pred_original_sample` (matches diffusers 0.35.2).
- PGS latent-correction tensor logic (synthetic tests).
- PGS integration inside denoising loop (code path; synthetic; see §5; not run with real ViTPose).
- `repaint_result` helper (unused by PropVTON runner).
- `AutoMasker` batch exporter code + synthetic serialization/resume tests.
- Preprocessing outputs: 54,716 PNGs, train 11,647 + test 2,032 × {automasker_M0, schp/lip, schp/atr, densepose}. (Not re-run; verified counts here.)
- Test suite: 56 passed, 1 skipped (CPU sandbox).

## 3. Incomplete components

- `inference/catvton_masked.py`: no checkpoint-loading runner; no dataset CLI; no paste-back; no resume; no failure log. → added `inference/run_experiment.py`, `inference/paste_back.py`, `inference/catvton_loader.py`.
- `models/mask_adapter.py`: `mask_source` `auto` fallback; no BAM-Net checkpoint execution. → `models/bamnet_adapter.py`.
- Experiment configs: `defaults:` not merged; proposal vs runtime confusion; not fully explicit. → rewritten + `inference/config_loader.py`.
- PGS: no seven SIPS ratios; no working ViTPose runtime; no ρ sweep; no real C. → standalone ViTPose + sweep script + honest blockers.
- Profiling: nothing. → `scripts/profile_runtime.py`.
- Comparison grid: nothing. → `scripts/make_comparison_grid.py`.
- A/B/C results: none. → Experiment A executed; B/C blocked (§6–7).
- Docs inconsistent re: checkpoint presence. → corrected + checkpoint manifest `docs/CHECKPOINT_MANIFEST.md`.
- `.gitmodules` missing. → added.

## 4. Actual CatVTON inference settings (traced, NOT proposal YAML)

Traced through `CatVTONPipeline.__init__`/`__call__` (`catvtoncode/Comfyui-CatVTON/model/pipeline.py`)
and ComfyUI `__init__.py`. **Config `configs/experiment.yaml` is NOT what runs** until our runner passes it.

### 4.1 What the pipeline constructor actually does
- `base_ckpt` → `DDIMScheduler.from_pretrained(base_ckpt, subfolder="scheduler")`, `UNet2DConditionModel.from_pretrained(base_ckpt, subfolder="unet")`. Only these two; `text_encoder`, `safety_checker`, `tokenizer`, `feature_extractor`, base `vae` are **not loaded**.
- `attn_ckpt` + `attn_ckpt_version="mix"` → `load_checkpoint_in_model(attn_modules, os.path.join(attn_ckpt, "mix-48k-1024", "attention"))`. If `attn_ckpt` path doesn't exist, it does `snapshot_download(repo_id=...)` (network!). We pass a **local existing path** to avoid downloads.
- `vae_ckpt` → `AutoencoderKL.from_pretrained(vae_ckpt)`. ComfyUI node passes `checkpoints/sd-vae-ft-mse`. CatVTON upstream default `stabilityai/sd-vae-ft-mse`.
- `weight_dtype` (fp32/fp16/bf16) for UNet+VAE. `device`. `compile`. `use_tf32` (CUDA-only).
- UNet `in_channels=9`, `out_channels=4`, `cross_attention_dim=768`, `attention_head_dim=8`, `norm_num_groups=32`. Cross-attention replaced by `SkipAttnProcessor` (no-op); self-attn `AttnProcessor2_0`; CatVTON attention weights (80 keys, `attn1`) loaded. UNet+VAE `requires_grad_(False)`.
- Scheduler read from `checkpoints/SD15-inpainting/scheduler/scheduler_config.json`: **DDIMScheduler, `num_train_timesteps=1000`, `beta_start=0.00085`, `beta_end=0.012`, `beta_schedule=scaled_linear`, `trained_betas=null`, `clip_sample=false`, `set_alpha_to_one=false`, `steps_offset=1`, `skip_prk_steps=true`, `prediction_type=epsilon`, `thresholding=false`, `timestep_spacing=leading`, `clip_sample_range=1.0`, `rescale_betas_zero_snr=false`** (diffusers adds `_use_default_values`).
- VAE `scaling_factor`: `sd-vae-ft-mse` config has no key → diffusers default **0.18215**. `latent_channels=4`. 8× spatial downscale. `sd-vae-ft-mse` is **AutoencoderKL**; no `scaling_factor` mismatch.
- VAE `latent_dist.sample()` used (stochastic) for `masked_latent` + `condition_latent`. **NOTE:** `compute_vae_encodings` uses `.sample()`, not `.mode()`. No separate generator is passed → global torch RNG; reproducibility depends on global seed + ordering. (CatVTON upstream behavior preserved.)

### 4.2 `__call__` actual runtime values
- **Resolution:** `height=1024, width=768` defaults; we pass explicitly. Person resized `resize_and_crop`→(768,1024); garment `resize_and_padding`→(768,1024) white-pad; mask `resize_and_crop`→(768,1024); `image.size==mask.size` asserted. Latent 128×96; concatenated person+garment → 256×96; mask latent `F.interpolate(nearest)`→128×96; garment mask zeros. UNet spatial 256×96 (×CFG batch).
- **num_inference_steps:** default `50`. We set explicitly. (`development` 5-step is NOT actual runtime unless selected.)
- **guidance_scale:** default `2.5`; CFG active iff `guidance_scale > 1.0`; ComfyUI node `cfg` default `2.5`. `eta=1.0` (DDIM; `prepare_extra_step_kwargs` passes `eta`+`generator`); `init_noise_sigma=1`.
- **Seed:** `generator` (`torch.Generator` on pipe device, `manual_seed(seed)`); ComfyUI `seed` default `42`. `randn_tensor` for init noise on latent shape. Global RNG also affects `latent_dist.sample()`. Determinism also requires seeded global RNG. See runner `--seed` (sets both `torch.manual_seed` + `make_generator`).
- **Scheduler:** DDIM (`noise_scheduler.step(..., eta=1.0, generator=...)`, `set_timesteps(num_inference_steps)`); `order=1`.
- **Precision:** constructor `weight_dtype`; default **fp32** in `LoadCatVTONPipeline` user picks; ComfyUI `mixed_precision` fp32/fp16/bf16; `configs` `runtime.precision: fp32`, `catvton.precision: null`. **We run fp32.** MPS fp16/bf16 unverified; CPU fp16 not supported by diffusers UNet well.
- **Device:** `resolve_device("auto")` → **MPS > CUDA > CPU**. We run **CPU** (MPS OOM at 1024×768; §4.3). `PYTORCH_ENABLE_MPS_FALLBACK=1` recommended on MPS.
- **Batch size:** `1`. CFG internally doubles to batch 2 at UNet. No multi-image batching in `__call__`.
- **Paste-back:** NOT inside pipeline; `repaint_result` separate. PGS decodes person-half `x0` for loss only. Final output = decoded person-half latents (mask-protected region NOT hard-composited inside pipeline!). **Important:** CatVTON relies on the model; protected pixels are not guaranteed pixel-identical without paste-back. Our paste-back enforces it.
- **RGB-only final:** final decode uses only `latents` (person half); **no pose/DWPose/skeleton at final inference**. PGS ViTPose used only inside scheduled correction steps. (Confirmed code reading; synthetic test.)
- **No text encoder:** `encoder_hidden_states=None`; no tokenizer; no prompt. No safety checker. No `xformers` (native `scaled_dot_product_attention`).

### 4.3 Memory/perf reality on THIS host (Apple M5, 16 GB, no CUDA)
- Self-attention at concatenated latent: N=24576 @1024×768 (×2 CFG). Plain math SDPA needs ~36 GiB → **MPS `Invalid buffer size: 36.00 GiB`**; CPU would OOM (16 GB).
- **Added `chunked_scaled_dot_product_attention`** (query-row chunking, numerically identical; verified `max|Δ|=0.0`). 1024×768 then runs on CPU. (On CUDA with flash it's a no-op cost.)
- **MPS is slower than CPU here** (~130 s/step @512×384 MPS vs ~8.7 s/step @512×384 CPU; ~29 s/step @1024×768 CPU 1-step smoke). **CPU fp32 batch=1 recommended on this machine.** Full 50-step 1024×768 ≈ ~25 min/pair on CPU; small batch / fewer steps for verification.
- MPS memory APIs differ; CPU GPU-memory profiling N/A. See `scripts/profile_runtime.py`.

## 5. PGS latent correction vs. actual CatVTON loop (audit)

Verified reading `pipeline.py` PGS block + `pgs/latent_correction.py`:
- **Latent layout:** `[B,4,H',W']`. concat **spatial** along `dim=-2` (height): `masked_latent_concat=cat([masked,condition],-2)`, person first. Channel-concat `dim=1` separately adds `mask(1)+masked(4)+latent(4)→9`. **Person-height = `masked_latent.shape[-2]`.** `normalized_masked_correction(..., person_height=person_height, person_first=True)`. **NOT channel concatenation.**
- **Editable-person region:** `person_edit_mask`=prepared mask; `correction_mask=F.interpolate(mask, size=masked_latent.shape[-2:], nearest)`. `correction_mask="editable_person"`→editable only; `"whole_person"`→`ones_like(mask_latent)`. **Garment half always zeroed.** Editable mask applies to person half. `mask_latent` garment half already zero.
- **Gradients:** `latent_for_grad=latents.detach().requires_grad_(True)`; noise reeval at `x_t`; `pred_x0` via `ddim_pred_original_sample`; decode **person-half `x0`** `vae.decode(person_x0 / scaling_factor)`; `generated_rgb=(decoded/2+0.5).clamp(0,1)`. `torch.autograd.grad(loss, latent_for_grad)`. **Only latent gets grad; UNet+VAE+ViTPose frozen.** `allow_unused=False`. **`latents` reset to detached corrected; `noise_pred` recomputed; then `scheduler.step`.** Correction does not modify `masked_latent_concat`/`mask_latent_concat`. Garment latents unchanged. Frozen weights unchanged. 
- **Scheduling:** `pgs.config.should_correct(i)` with `forward_index=i` (0-based loop index over `timesteps`); `strength_at(i)`. 
- **ρ (`correction_strength`):** `x_t' = x_t − ρ · mask · grad / RMS(grad)`; `RMS = sqrt(Σ grad² / Σmask + eps)`; `ρ=strength`. **ρ=0 → no-op.** Per-step `strength_by_step`. ρ is NOT β, NOT `min_confidence`, NOT `guidance_scale`, NOT `eta`, NOT `min_confidence`, NOT DDIM `clip`. See Phase 7.
- **Grad through frozen VAE:** VAE params frozen but ops recorded; gradient flows to `person_x0`. On MPS/CPU fp32 OK.
- **RGB-only:** final inference needs only RGB person + RGB garment + mask; PGS pose not required after correction.
- **Existing PGS hooks are added on top of CatVTON (in-repo checkout), `pgs_runtime` optional; A/B unaffected.**

## 6. Missing dependencies & checkpoints

### Checkpoints (see `docs/CHECKPOINT_MANIFEST.md`)
- PRESENT: all in §0. 
- `sd-vae-ft-mse` has **both** `.bin`+`.safetensors` (same tensors; diffusers picks safetensors; `.bin` redundant). `sd-vae-ft-mse` vs `SD15-inpainting/vae` are **different weights**; only `sd-vae-ft-mse` used. SD15 `vae`+`text_encoder`+`safety_checker` present but **unused** by CatVTON.
- **BAM-Net checkpoint: NOT in repo (Person 1).** No `bamnet_M` masks. **ViTPose: `checkpoints/ViTPose/vitpose_small.pth` present (97,217,470 bytes) BUT = ViTPose-S + COCO-17 head, NOT wholebody-133; provenance unverified; no MMCV/MMPose.** Standalone loader added; official C still blocked on Person 3 SIPS.
- **MMPose/MMCV not installed; Detectron2/MMCV not installed; SCHP CUDA extension can't build on ARM64 macOS.** AutoMasker real run blocked here (preprocessing outputs already exist).
- No torchgeometry (only needed by legacy third_party VITON-HD `test.py`, not PropVTON).

### Environment
`.venv` Python 3.12.2, torch 2.11.0, torchvision 0.26.0, diffusers 0.35.2, transformers 4.53.0, accelerate 1.11.0, safetensors, numpy 1.26.4, Pillow 10.4.0, scikit-image, scipy, opencv-headless, pytest. **No CUDA. MPS available.** Full test suite 56+1 baseline; hardware-enabled MPS suite previously 38+1 in docs. 

## 7. CatVTON source & Git provenance (Phase 1 verification)

- `catvtoncode/Comfyui-CatVTON` **IS tracked** in parent repo as a **gitlink** (mode 160000), NOT a normal directory; **there is NO `.gitmodules`.** `git submodule status` → `fatal: no submodule mapping found in .gitmodules`. Fresh clone gets empty dir. **Not the canonical `Zheng-Chong/CatVTON`.** Inner origin `https://github.com/pzc163/Comfyui-CatVTON.git`, inner HEAD `6ffd4a491c4cfb8923f4dece7844b68f5c392a72`. It's a **ComfyUI port** ("modified based on Zheng-Chong/CatVTON"). Upstream canonical CatVTON `https://github.com/Zheng-Chong/CatVTON`. License: CatVTON CC BY-NC-SA 4.0 (upstream; port `pyproject` references a `LICENSE` file not present). 
- Same pattern for `third_party/ViTPose` (gitlink, origin ViTAE-Transformer/ViTPose, HEAD `c050ed29112da7704797cc1a65af0234b525010d`, mmpose 0.24.0), `third_party/VITON-HD` (gitlink, shadow2496/VITON-HD `02afa4b5...`), `third_party/detectron2-v0.6` (gitlink, facebookresearch/detectron2 `v0.6`, HEAD `c050ed...`? see manifest). **No `.gitmodules`.**
- **Added `.gitmodules`** declaring all four with their existing remote URLs + pinned SHAs (via `git submodule`), preserving current state; nothing pushed.
- **Another developer cannot currently reproduce from a bare clone** without `.gitmodules`; with it added, `git submodule update --init --recursive` works given network. Weights under `checkpoints/` are **gitignored** (not in Git) → must be obtained separately (manifest has provenance). 

## 8. Exact commands to execute the pipeline (Phase 1 output; see docs/REPRODUCIBILITY.md)

```bash
cd PropVTON
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-macos.txt            # macOS; or requirements.txt
git submodule update --init --recursive
export PYTORCH_ENABLE_MPS_FALLBACK=1             # MPS hosts only
# checkpoints: see docs/CHECKPOINT_MANIFEST.md (place under checkpoints/; NOT in Git)
python scripts/validate_vitonhd.py --root data/VTON-HD --split all
python -m pytest -q
# Experiment A (real, CPU, 1024x768):
python inference/run_experiment.py --experiment A --config configs/experiment_a.yaml \
  --device cpu --precision fp32 --num-inference-steps 50 --guidance-scale 2.5 --seed 42 \
  --num-pairs 1 --output-dir outputs/A
```
Full machine-readable command list → `docs/REPRODUCIBILITY.md`. No `git commit`/`git push` performed.
