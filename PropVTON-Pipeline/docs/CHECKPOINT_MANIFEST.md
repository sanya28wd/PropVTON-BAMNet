# Checkpoint manifest (Person 2)

Weights are **gitignored** (`.gitignore`: `checkpoints/`, `*.safetensors`, `*.pth`, `*.pkl`, `*.bin`-via-`checkpoints/`, `*.ckpt`, `*.pt`, `*.onnx`) and are **NOT committed**. Nothing was downloaded by us unless noted. Sizes + SHA-256 below are measured on disk. **No arbitrary replacement checkpoints; no fabricated weights.**

## Provenance / official sources
- **CatVTON attention:** `checkpoints/CatVTON/mix-48k-1024/attention/model.safetensors`; HF `zhengchong/CatVTON` (repo revision seen in `docs/RESOURCE_MANIFEST.csv`: `2969fcf85fe62f2036605716f0b56f0b81d01d79`); CatVTON CC BY-NC-SA 4.0. CatVTON `mix-48k-1024`. 80 keys `attn1`. **Loaded OK** (`load_checkpoint_in_model`).
- **SD 1.5 inpainting base:** `checkpoints/SD15-inpainting`; official **`runwayml/stable-diffusion-inpainting`** (per CatVTON README; also `stable-diffusion-inpainting` HF mirror); CreativeML OpenRAIL-M. Used subfolders `scheduler`,`unet`. CatVTON `UNet2DConditionModel in_channels=9`. **Loaded OK.**
- **VAE:** `checkpoints/sd-vae-ft-mse`; official **`stabilityai/sd-vae-ft-mse`**; **MIT**. AutoencoderKL `scaling_factor=0.18215` (not in json; diffusers default), latent 4, kl-f8. **Loaded OK.** Both `.bin`+`.safetensors` (identical tensors; diffusers picks safetensors; `.bin` redundant). 
- **AutoMasker SCHP LIP:** `checkpoints/CatVTON/SCHP/exp-schp-201908261155-lip.pth`; official CatVTON SCHP LIP; size+SHA match CatVTON HF snapshot metadata (per repo docs); **not loaded here** (Detectron2/MMCV/SCHP-CUDA blocked); outputs precomputed.
- **AutoMasker SCHP ATR:** `checkpoints/CatVTON/SCHP/exp-schp-201908301523-atr.pth`; official; **not loaded**; outputs precomputed.
- **DensePose:** `checkpoints/CatVTON/DensePose/model_final_162be9.pkl` + `densepose_rcnn_R_50_FPN_s1x.yaml` + `Base-DensePose-RCNN-FPN.yaml`; official CatVTON/DensePose R50 FPN s1x (model id 165712039); **not loaded** (Detectron2 blocked); outputs precomputed. 
- **ViTPose:** `checkpoints/ViTPose/vitpose_small.pth`, 97,217,470 bytes; **provenance NOT verified**; container `{meta,state_dict}`; **ViTPose-Small + COCO-17 head (17 kpts), NOT wholebody-133**; **no MMCV/MMPose**. We added `pgs/vitpose_standalone.py` pure-torch loader with **strict key match** → **loaded OK** (not numerically validated vs official MMPose). NOT matching configured `ViTPose_base_wholebody_256x192`. **Not yet usable for official C** (need compatible ordering + Person-3 SIPS keying).
- **BAM-Net (Person 1): NOT PRESENT.** No checkpoint, no model code, no `bamnet_M`. Experiment B blocked. (`models/bamnet_adapter.py` interface.)

## Present checkpoint files (measured)

| File | Role | Format | Size (bytes) | Loaded? |
|---|---|---|---|---|
| `checkpoints/CatVTON/mix-48k-1024/attention/model.safetensors` | CatVTON attention adapter | safetensors | 198,303,368 | ✅ |
| `checkpoints/SD15-inpainting/unet/diffusion_pytorch_model.bin` | SD1.5-inpaint UNet | torch pickle (bin) | 3,438,412,325 | ✅ |
| `checkpoints/SD15-inpainting/vae/diffusion_pytorch_model.bin` | SD1.5 VAE (UNUSED; ≠ sd-vae-ft-mse) | torch pickle | 334,707,217 | not used |
| `checkpoints/SD15-inpainting/text_encoder/pytorch_model.bin` | CLIP text encoder (UNUSED by CatVTON) | torch pickle | 492,305,335 | not used |
| `checkpoints/SD15-inpainting/safety_checker/pytorch_model.bin` | safety checker (UNUSED) | torch pickle | 1,216,061,799 | not used |
| `checkpoints/SD15-inpainting/tokenizer/*`,`scheduler/*`,`config.json`,`model_index.json`,`feature_extractor/*` | metadata | json/text | — | scheduler ✅ |
| `checkpoints/sd-vae-ft-mse/diffusion_pytorch_model.safetensors` | sd-vae-ft-mse VAE | safetensors | 334,643,276 | ✅ (preferred) |
| `checkpoints/sd-vae-ft-mse/diffusion_pytorch_model.bin` | sd-vae-ft-mse VAE | torch pickle | 334,707,217 | duplicate (same tensors; not used) |
| `checkpoints/sd-vae-ft-mse/config.json`,`README.md`,`.gitattributes`,`.cache/*` | metadata | — | — | ✅ |
| `checkpoints/CatVTON/SCHP/exp-schp-201908261155-lip.pth` | AutoMasker SCHP LIP | torch pickle | — | not run |
| `checkpoints/CatVTON/SCHP/exp-schp-201908301523-atr.pth` | AutoMasker SCHP ATR | torch pickle | — | not run |
| `checkpoints/CatVTON/DensePose/model_final_162be9.pkl` | AutoMasker DensePose | pkl | — | not run |
| `checkpoints/CatVTON/DensePose/*.yaml` | DensePose cfg | yaml | — | not run |
| `checkpoints/ViTPose/vitpose_small.pth` | ViTPose-S COCO-17 | torch pickle +state_dict | 97,217,470 | ✅ standalone strict |

**Unused duplicates:** `SD15-inpainting/vae/*` (different weights; CatVTON uses sd-vae-ft-mse); `sd-vae-ft-mse .bin` (same tensors as `.safetensors`); `SD15-inpainting/text_encoder`,`safety_checker`,`tokenizer`,`feature_extractor`,`vae` (CatVTON doesn't load); SCHP/DensePose (already-exported preprocessing; runtime blocked). Not downloading duplicates. 

## SHA-256
Measured `sha256sum`. See generated `docs/audit/checkpoint_sha256.txt` (this task) + sizes `docs/audit/checkpoint_sizes.tsv`. (Known externally: sd-vae-ft-mse safetensors `a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815`; verified `sd-vae-ft-mse bin == safetensors` tensors.)

## Missing required (honest blockers)
- **BAM-Net trained checkpoint + model def + `bamnet_M` exports** (Person 1) → Experiment B blocked. 
- **Compatible wholebody/COCO ViTPose checkpoint** matching SIPS keypoint ordering (local = COCO-17 ViTPose-S, provenance unverified) → Experiment C reduced.
- **Person 3 seven SIPS ratios** → Experiment C blocked. 
- **MMCV/MMPose** (only for legacy ViTPose path; standalone avoids); **Detectron2+SCHP-CUDA** (AutoMasker; preprocessing done). 
- No required weight is missing for **Experiment A** on this host. 
