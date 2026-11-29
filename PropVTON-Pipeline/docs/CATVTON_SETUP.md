# CatVTON setup (Person 2)

## Source & provenance

- In-repo checkout: **`catvtoncode/Comfyui-CatVTON`**.
- It is a **submodule (gitlink)**. `.gitmodules` (added) declares it:
  `url = https://github.com/pzc163/Comfyui-CatVTON.git`, pinned SHA `6ffd4a491c4cfb8923f4dece7844b68f5c392a72`.
- **NOT the canonical `Zheng-Chong/CatVTON`.** It's a **ComfyUI port** ("modified
  based on Zheng-Chong/CatVTON"). Canonical upstream: `https://github.com/Zheng-Chong/CatVTON`.
  Original CatVTON = CatVTON paper (arXiv 2407.15886), **CC BY-NC-SA 4.0**.
- The ComfyUI port's `pyproject.toml` references a `LICENSE` file not present in the checkout.
- **Reproducible from bare clone:** `git submodule update --init --recursive`
  (needs network + the pinned SHAs). Weights are gitignored → see `docs/CHECKPOINT_MANIFEST.md`.
- Previously there was **no `.gitmodules`** → bare clone would be empty. Fixed.

## Environment

See `docs/ENVIRONMENT.md`, `MAC_SETUP.md`, `requirements.txt`, `requirements-macos.txt`.
Python 3.12; torch 2.11.0; diffusers 0.35.2; transformers 4.53.0; accelerate 1.11.0; safetensors.
We run **`.venv/bin/python`.** 

## Required local checkpoints (NOT downloaded; verified present)

```text
checkpoints/SD15-inpainting/                 # Stable Diffusion 1.5 inpainting base
    scheduler/scheduler_config.json          # DDIM (see docs/audit/PERSON2_AUDIT.md §4.1)
    unet/config.json + diffusion_pytorch_model.bin   # UNet2DConditionModel in_channels=9 out=4
    ... (text_encoder/safety_checker/tokenizer/vae/feature_extractor present but UNUSED by CatVTONPipeline)
checkpoints/CatVTON/mix-48k-1024/attention/model.safetensors   # CatVTON attention adapter (80 keys, attn1)
checkpoints/sd-vae-ft-mse/                   # stabilityai/sd-vae-ft-mse AutoencoderKL scaling_factor=0.18215
    diffusion_pytorch_model.safetensors (+ .bin duplicate)
```
CatVTON `auto_attn_ckpt_load(attn_ckpt, version="mix")` → `<attn_ckpt>/mix-48k-1024/attention`.
**Pass a LOCAL existing `attn_ckpt`**; otherwise CatVTON calls `huggingface_hub.snapshot_download`.
We pass `attn_ckpt=checkpoints/CatVTON`. 

## We are NOT replacing CatVTON

CatVTONPipeline + SD15-inpainting base + sd-vae-ft-mse + mix-48k-1024 attention,
DDIM epsilon, CatVTON `SkipAttnProcessor`. No other architecture substituted.

## Loading

```python
from inference.catvton_loader import CatVTONSettings, load_catvton_pipeline
pipe = load_catvton_pipeline(CatVTONSettings(
    base_ckpt="checkpoints/SD15-inpainting", attn_ckpt="checkpoints/CatVTON",
    attn_ckpt_version="mix", vae_ckpt="checkpoints/sd-vae-ft-mse",
    precision="fp32", device="cpu", height=1024, width=768,
    num_inference_steps=50, guidance_scale=2.5, seed=42))
```
`inference/run_experiment.py` wraps this. 

## Actual inference settings (traced; not proposal YAML)

See `docs/audit/PERSON2_AUDIT.md` §4. Summary: **1024×768, batch 1, 50 steps,
guidance 2.5 (CFG>1), DDIM eta=1.0, seed=42 (generator + global), fp32,
scheduler from base (DDIM epsilon, clip=false, set_alpha_to_one=false,
steps_offset=1, scaled_linear 0.00085/0.012, 1000 train steps, timestep_spacing=leading),
VAE sd-vae-ft-mse scaling 0.18215, no text/prompt, no safety checker,
paste-back ON.** `use_tf32=false` for reproducibility.

### Hardware reality (this host: Apple M5, 16 GB, no CUDA)
- **CPU fp32 batch1 recommended.** MPS available but **OOM at 1024×768** (`Invalid
  buffer size: 36 GiB`) and **slower** here. `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Added **`chunked_scaled_dot_product_attention`** in
  `catvtoncode/Comfyui-CatVTON/model/attn_processor.py` (query-row chunking;
  numerically identical `max|Δ|=0.0`) → 1024×768 runs on CPU.
- **CUDA/NVIDIA recommended for production** (CatVTON <8 GB VRAM; flash attention).
  fp16/bf16 unverified on MPS; fp32 safest. `models.device.resolve_device`.
- CPU speed ~30 s/step @1024×768 (varies); full 50-step ~25 min/pair. Use fewer
  steps / smaller res / fewer pairs for verification; keep evaluation settings
  fixed for A/B/C.

## Paste-back

`inference/paste_back.py` + `models.mask_adapter`. `output = mask*generated +
(1-mask)*person`; mask **255=editable / 0=protected**; CatVTON `resize_and_crop`
geometry; output RGB 1024×768; protected pixels byte-identical. Applied to A & B
(and C). `--no-paste-back` disables. 

## AutoMasker M0

M0 from `data/derived/{split}/automasker_M0/{person_id}.png` (or regenerate with
`catvtoncode/Comfyui-CatVTON/tools/automasker_batch.py`, **blocked here**:
Detectron2/MMCV + SCHP CUDA ext). Binary 0/255 L PNG 1024×768; **255=editable**
(upper-body editable for VTON upper); M0 by person-id. Preprocessing already
complete (54,716 PNGs). ComfyUI node adds `VaeImageProcessor.blur(blur_factor=9)`
+ `resize_and_crop`; standalone `run_pair` does NOT blur. **We use standalone M0.**

## Known CatVTON-internals notes
- `compute_vae_encodings` uses `latent_dist.sample()` (stochastic); reproducibility
  needs global `torch.manual_seed(seed)` + generator; ordering matters. (Preserved.)
- `original_person_rgb` captured pre-masking for PGS reference (not garment).
- `mask` re-binarized at 0.5 in `prepare_mask_image`.
- No `xformers`; native `scaled_dot_product_attention`. 
- PGS modifications were added to this in-repo checkout; see `docs/PGS.md`.
