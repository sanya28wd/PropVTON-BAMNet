# PropVTON

**Proportion-Preserving Virtual Try-On with a Frozen Diffusion Backbone.**

PropVTON transfers a garment onto a target person while keeping the person's body
proportions and all non-garment pixels intact. It keeps a strong diffusion backbone
(CatVTON / Stable Diffusion 1.5 inpainting) **frozen** and instead controls the
*editable region* (masks) and the *sampling trajectory* (PGS) so the wearer's real
shoulders, waist, hips and arms are preserved.

> **Tested on macOS CPU (fp32).** The commands below were verified on the original
> host. **GPU/CUDA execution has NOT been independently validated** — the recipient
> running on a GPU machine must verify device/precision behaviour themselves. No code
> changes are required to try `--device cuda`; results are expected to match fp32 within
> numerical tolerance but this is unconfirmed.

---

## 1. Project overview

### What it does
Given a person image `I_p`, a garment image `I_g`, and an editable-region mask `M`,
PropVTON produces a try-on image `I_o` where the garment is realistically rendered and:

- the person's **body proportions are preserved** (no re-imagined average body),
- **protected pixels are byte-identical** to the source via paste-back
  `output = M·generated + (1−M)·original_person`.

### The problem it addresses
Diffusion VTON methods re-synthesize the whole person, which can silently change
shoulder width, waist, hips and limb proportions — unacceptable for fit-sensitive
garments. PropVTON freezes the model and constrains geometry instead of retraining.

### Key components
- **CatVTON** — the frozen diffusion backbone (SD 1.5 inpainting UNet + `sd-vae-ft-mse`
  VAE + CatVTON attention adapter). No text conditioning. This repo uses the ComfyUI port
  `catvtoncode/Comfyui-CatVTON` (canonical upstream: `Zheng-Chong/CatVTON`).
- **BAM-Net** — boundary-aware mask refinement (Person 1) producing sharper garment masks
  `bamnet_M` than the original AutoMasker `automasker_M0`.
- **SIPS** — seven body-proportion ratios `distance(a,b)/distance(c,d)` (shoulder width,
  hip width, upper arms, forearms, normalized by torso height, plus `r1/r2`). Implemented
  in `pgs/sips_spec.py` (COCO-17 keypoint indices).
- **PGS (Pose-Guided Sampling)** — proportion-preserving latent corrections applied inside
  the frozen DDIM loop. A frozen ViTPose produces differentiable keypoints → SIPS →
  confidence-weighted proportion loss → a small latent correction `x_t' = x_t − ρ·mask·grad/RMS(grad)`.
  `ρ = pgs.correction_strength` (ρ=0 is a no-op baseline). PGS never changes model weights.

### The three experimental configurations
| Exp | Mask | PGS | Config |
|-----|------|-----|--------|
| **A** | AutoMasker `M0` | off | `configs/experiment_a.yaml` |
| **B** | BAM-Net `M*` | off | `configs/experiment_b.yaml` |
| **C** | BAM-Net `M*` | **on** (ρ=0.01, ViTPose + SIPS) | `configs/experiment_c.yaml` |

All three share `configs/experiment.yaml` (1024×768, seed 42, 50 steps, CFG 2.5, DDIM,
fp32, paste-back on).

---

## 2. Project structure

| Path | Purpose |
|------|---------|
| `inference/` | `run_experiment.py` (CLI runner), `catvton_loader.py`, `catvton_masked.py` (pair loop + paste-back), `config_loader.py`, `pgs_factory.py`, `paste_back.py` |
| `pgs/` | PGS implementation: `pgs_controller.py`, `latent_correction.py`, `proportion_loss.py`, `sips.py`/`sips_spec.py`/`sips_definitions.py`, `soft_argmax.py`, `vitpose.py`/`vitpose_standalone.py`, `objective*.py`, `scheduler.py` |
| `models/` | `bamnet_adapter.py`, `mask_adapter.py` (mask dim/polarity checks), `densepose_utils.py`, `device.py` |
| `evaluation/` | `pnpe.py` (official-protocol stub), `pnpe_vitpose.py` (**ViTPose proxy — NOT official PNPE**) |
| `scripts/` | `run_experiment_c_pairs.sh` (one pair per fresh process), `make_comparison_grid.py`, `pgs_rho_sweep.py`, `profile_runtime.py`, `diag_correction_memory.py`, `validate_*` |
| `configs/` | `experiment.yaml` (base) + `experiment_{a,b,c}.yaml` |
| `catvtoncode/Comfyui-CatVTON/` | frozen backbone code (git submodule) |
| `third_party/` | `ViTPose`, `VITON-HD`, `detectron2-v0.6` (git submodules) |
| `PropVTON_Person1_BAMNet_for_Person2/` | Person 1 BAM-Net handoff: `code/` (model/train/export), `checkpoint/` (weights, gitignored), `bamnet_M/` (masks, gitignored), eval |
| `outputs/` | experiment outputs (gitignored; shared separately) |
| `data/VTON-HD/` | dataset (gitignored; shared separately) |
| `data/derived/` | precomputed masks `automasker_M0/`, `bamnet_M/` (gitignored; shared separately) |
| `checkpoints/` | model weights (gitignored; shared separately) |
| `docs/` | design, audit, environment, reproducibility docs |
| `tests/` | pytest suite (`python -m pytest -q`) |

---

## 3. Requirements and setup

### 3.1 Clone
```bash
git clone https://github.com/sanya28wd/PropVTON-BAMNet.git
cd PropVTON-BAMNet/PropVTON-Pipeline
# CatVTON and third_party/ are vendored here (no submodules). Verify that CatVTON
# carries PropVTON's modifications (PGS hook, local VAE, CPU/MPS fixes), which
# A, B and C all require. Safe and read-only with --check; see patches/README.md.
bash scripts/setup_catvton_patch.sh --check
```

### 3.2 Python environment
```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### 3.3 Dependencies
The original host used macOS wheels (Apple Silicon). On a **GPU machine** install a CUDA
build of PyTorch first, then the project deps:
```bash
# GPU (CUDA) — choose the wheel matching your CUDA toolkit, e.g.:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# macOS (Apple Silicon) reference environment:
pip install -r requirements-macos.txt
```
`requirements.txt` intentionally does not pin a global stack; install the official CatVTON
requirements for your CUDA/PyTorch combo (see `docs/SETUP.md`, `docs/CATVTON_SETUP.md`).
Core runtime deps: `diffusers`, `transformers`, `accelerate`, `huggingface-hub`, `safetensors`,
`numpy`, `scipy`, `Pillow`, `opencv-python-headless`, `PyYAML`, `scikit-image`, `tqdm`, `pytest`.

### 3.4 Checkpoints
Download the weights in §4 into `checkpoints/` (exact layout below). Large weights are
**not** in Git.

### 3.5 Dataset (VITON-HD)
Obtain VITON-HD and place it at `data/VTON-HD/` with:
```
data/VTON-HD/test/image/<person>.jpg
data/VTON-HD/test/cloth/<garment>.jpg
data/VTON-HD/test_pairs.txt        # 2032 pairs (line 1 = 05006_00.jpg 11001_00.jpg)
data/VTON-HD/train_pairs.txt       # 11,647 pairs
```
Precomputed masks must be at `data/derived/test/automasker_M0/` and
`data/derived/test/bamnet_M/` (see §4). If you regenerate masks yourself, keep the same
paths and polarity (**white = editable, black = protected**).

### 3.6 Configure paths
Defaults already point at `data/VTON-HD`, `data/derived`, and `checkpoints/`. Override per run
with `--dataset-root`, `--derived-root`, `--pairs-file`, `--base-ckpt`, `--attn-ckpt`,
`--vae-ckpt` if your layout differs.

---

## 4. Model checkpoints

All weights are **gitignored** and must be transferred/downloaded separately. Expected paths:

| Checkpoint | Exact file / dir | Size | Required by |
|------------|------------------|------|-------------|
| SD 1.5 inpainting base | `checkpoints/SD15-inpainting/` (`unet/`, `scheduler/`, `config.json`) | 5.1 GB | A, B, C |
| CatVTON attention adapter | `checkpoints/CatVTON/mix-48k-1024/attention/model.safetensors` | ~189 MB | A, B, C |
| VAE | `checkpoints/sd-vae-ft-mse/` (`diffusion_pytorch_model.safetensors`, `config.json`) | 638 MB | A, B, C |
| ViTPose-S (COCO-17) | `checkpoints/ViTPose/vitpose_small.pth` | 93 MB | C (and proxy eval) |
| AutoMasker SCHP LIP | `checkpoints/CatVTON/SCHP/exp-schp-201908261155-lip.pth` | ~255 MB | A mask generation only |
| AutoMasker SCHP ATR | `checkpoints/CatVTON/SCHP/exp-schp-201908301523-atr.pth` | ~255 MB | A mask generation only |
| AutoMasker DensePose | `checkpoints/CatVTON/DensePose/model_final_162be9.pkl` (+ `.yaml`) | ~244 MB | A mask generation only |
| BAM-Net (Person 1) | `PropVTON_Person1_BAMNet_for_Person2/checkpoint/best.pt` (+ `config.json`) | ~55 MB | B, C mask generation |

**Sources:** CatVTON attention from HF `zhengchong/CatVTON` (rev `2969fcf…`, CC BY-NC-SA 4.0);
SD1.5-inpainting from `runwayml/stable-diffusion-inpainting` (CreativeML OpenRAIL-M); VAE from
`stabilityai/sd-vae-ft-mse` (MIT); ViTPose from the ViTAE-Transformer/ViTPose release; BAM-Net
from Person 1. SHA-256 values are in `docs/CHECKPOINT_MANIFEST.md` and `docs/audit/`.

> If masks are already precomputed under `data/derived/`, the SCHP/DensePose/BAM-Net weights are
> only needed to **regenerate** masks, not to run inference.

---

## 5. Exact execution instructions

All commands run from the repo root with the virtualenv active. The runner is
`inference/run_experiment.py`; `--num-pairs N` runs the **first N** pairs of the split
(default `1` = single sample). `--resume` skips pairs whose PNG + JSON already exist.

### Experiment A — CatVTON + AutoMasker (mask `automasker_M0`, PGS off)
```bash
python inference/run_experiment.py --experiment A --config configs/experiment_a.yaml \
  --device cuda --precision fp32 --num-inference-steps 50 --guidance-scale 2.5 \
  --seed 42 --height 1024 --width 768 \
  --num-pairs 4 --output-dir outputs/experiment_a --resume
```
- Runs: frozen CatVTON + AutoMasker M0 mask + paste-back, first 4 test pairs.
- Needs: SD1.5-inpainting, CatVTON attention, sd-vae-ft-mse; `data/derived/test/automasker_M0/`.
- Output: `outputs/experiment_a/A/*.png|json`, `outputs/experiment_a/artifacts/A/`, `summary.json`.
- Single sample: `--num-pairs 1`. Full test split: `--num-pairs 2032`.
- Resume: add `--resume` (re-run safely skips finished pairs).

### Experiment B — CatVTON + BAM-Net (mask `bamnet_M`, PGS off)
```bash
python inference/run_experiment.py --experiment B --config configs/experiment_b.yaml \
  --device cuda --precision fp32 --num-inference-steps 50 --guidance-scale 2.5 \
  --seed 42 --height 1024 --width 768 \
  --num-pairs 4 --output-dir outputs/experiment_b --resume
```
- Runs: frozen CatVTON + BAM-Net M* mask + paste-back, first 4 test pairs.
- Needs: same checkpoints as A; `data/derived/test/bamnet_M/<person>__<garment>.png`.
- Output: `outputs/experiment_b/B/`, `artifacts/B/`, `summary.json`.
- Single sample: `--num-pairs 1`. Full test split: `--num-pairs 2032`.

### Experiment C — CatVTON + BAM-Net + PGS (ρ=0.01, ViTPose + SIPS)
```bash
python inference/run_experiment.py --experiment C --config configs/experiment_c.yaml \
  --device cuda --precision fp32 --num-inference-steps 50 --guidance-scale 2.5 \
  --seed 42 --height 1024 --width 768 \
  --num-pairs 1 --output-dir outputs/experiment_c --resume
```
- Runs: frozen CatVTON + BAM-Net M* + PGS latent corrections (steps 9,14,19,24,29,34,
  ρ=0.01, frozen ViTPose COCO-17, `spec_iii_b` SIPS) + paste-back.
- Needs: A/B checkpoints **plus** `checkpoints/ViTPose/vitpose_small.pth` and the BAM-Net masks.
- Output: `outputs/experiment_c/C/`, `artifacts/C/`, `summary.json`.
- **Memory note:** PGS peaks at ~8 GB per correction step on CPU. On a GPU with ≥16 GB VRAM
  this should be comfortable; on limited hosts run **one pair per fresh process** via
  `bash scripts/run_experiment_c_pairs.sh` (uses `--resume`, restartable).
- Single sample: `--num-pairs 1`. More pairs: increase `--num-pairs` (each adds ~40–45 min CPU).
- Optional overrides: `--rho <float>`, `--vitpose-checkpoint <path>`, `--sips-file <path>`.

### Notes
- `--device {cpu,mps,cuda,auto}`; `--precision {fp32,fp16,bf16}` (CPU requires fp32).
- `--split {test,train,val}` (default `test`); `--pairs-file <path>` for a custom list.
- Outputs are written under `--output-dir` (default `outputs/experiment`).

---

## 6. Existing results (verified on the original host)

| Experiment | Configuration | Status | Location |
|------------|---------------|--------|----------|
| **A** | AutoMasker + frozen CatVTON | **4/4 pairs complete** | `outputs/experiment_a/` |
| **B** | BAM-Net + frozen CatVTON | **4/4 pairs complete** | `outputs/experiment_b/` |
| **C** | BAM-Net + PGS + frozen CatVTON | **1/4 pairs complete** | `outputs/experiment_c/` |

The four pairs are the first four test pairs:
`05006_00__11001_00`, `02532_00__14096_00`, `03921_00__08015_00`, `12419_00__01944_00`.

**Experiment C** was stopped after its first completed pair. The remaining C pairs were **not**
completed because of **memory-related process termination** (PGS correction peaks ~8 GB and the
host repeatedly killed the process before later pairs finished). C is therefore a **single-pair**
result and must be reported with that unequal sample size (A/B = 4 pairs, C = 1 pair).

> These outputs are committed results metadata only in spirit — the PNG/JSON files live under
> `outputs/` which is **gitignored** and shared separately. The recipient regenerates outputs by
> running the commands above.

---

## 7. Excluded from Git (share separately)

The following are **not** in the repository and must be transferred/downloaded separately:

- **Weights** (`checkpoints/**`): SD1.5-inpainting (5.1 GB), CatVTON attention (189 MB),
  sd-vae-ft-mse (638 MB), ViTPose (93 MB), SCHP LIP/ATR (255 MB each), DensePose (244 MB),
  BAM-Net `best.pt` (55 MB).
- **Dataset** (`data/VTON-HD/**`, ~5.4 GB).
- **Derived masks** (`data/derived/**`, ~506 MB) — or regenerate with the scripts above.
- **Generated outputs** (`outputs/**`) and **preprocessing renders** (`train/`, `test/`).
- **Local handover package** `PropVTON_Project_Handover.zip` (102 MB).

See `.gitignore` for the full list. Do not commit weights or datasets to ordinary Git
(GitHub blocks files >100 MB).

---

## 8. Testing
```bash
python -m pytest -q
```

## 9. License / attribution
Upstream CatVTON CC BY-NC-SA 4.0; `sd-vae-ft-mse` MIT; SD1.5-inpainting CreativeML OpenRAIL-M;
VITON-HD dataset under its own terms; project license pending. Model weights are **not** committed.

## 10. Further reading
`docs/PERSON2_COMPLETION_REPORT.md`, `docs/audit/PERSON2_AUDIT.md`, `docs/REPRODUCIBILITY.md`,
`docs/ENVIRONMENT.md`, `docs/CHECKPOINT_MANIFEST.md`, `docs/PGS.md`, `docs/KNOWN_ISSUES.md`,
and `PROPVTON_HANDOVER.md` (full handover for analysis/reporting).