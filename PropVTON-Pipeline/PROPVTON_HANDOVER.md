# PropVTON — Final Project Handover (Person 3)

**Project:** PropVTON — Proportion-Preserving Virtual Try-On with a Frozen Diffusion Backbone
**Handover to:** Person 3 (result analysis, comparison, documentation, final report)
**Handover date:** 2026-11-29
**Scope of this handover:** analysis and reporting only. **No further inference is to be run.**

> **Read this first.** Experiments A and B are complete on all four selected pairs. Experiment C
> was **officially stopped after its first completed pair** (1/4). Do **not** attempt to complete
> C pairs 2–4. The remaining C pairs were not produced because of host memory constraints and
> repeated process termination (see §11). Experiment C is therefore a **one-pair** result, not a
> four-pair experiment, and must be reported as such.

---

## 1. Project overview and motivation

Virtual try-on (VTON) transfers a garment image onto a target person image. Most diffusion-based
VTON methods treat the person's body proportions as something to be re-synthesized, which can
change shoulder width, waist, hips and limb proportions — a serious problem for fit-sensitive
garments. **PropVTON** keeps a strong diffusion backbone **frozen** and instead controls the
*editable* region and the *sampling trajectory* so that the person's original proportions are
preserved while the garment is realistically rendered.

Motivation:
- Preserve the wearer's real body geometry (shoulders, waist, hips, arms) rather than an
  imagined average body.
- Preserve original pixels outside the garment region exactly (byte-identical paste-back).
- Improve garment-region masks (AutoMasker vs BAM-Net) and add a proportion-preserving latent
  correction (PGS) without retraining the diffusion model.

## 2. Problem statement and proposed approach

**Problem.** Given a person image `I_p`, a garment image `I_g`, and an editable-region mask `M`,
produce a try-on image `I_o` in which the garment is worn naturally **and** the person's body
proportions and non-garment pixels are preserved.

**Approach.** A frozen CatVTON (Stable Diffusion 1.5 inpainting) backbone conditioned on the
person and garment latents. Three controlled factors:
1. **Mask source** — `AutoMasker` (SCHP/DensePose-derived) vs `BAM-Net` refined masks.
2. **PGS (Pose-Guided Sampling)** — optional latent-space proportion corrections inside the frozen
   DDIM loop, driven by frozen ViTPose keypoints and seven SIPS ratios.
3. **Paste-back** — `output = M·generated + (1−M)·original_person`, so protected pixels are
   byte-identical to the source.

## 3. Overall architecture

```
 person image ─┐
 garment image ┼─► CatVTON (frozen SD1.5-inpainting UNet + sd-vae-ft-mse VAE)
 mask M ───────┘        │  (person latent ‖ garment latent, spatial concat on height)
                        │  UNet in: [x_t(4), mask(1), masked(4)] -> 9 ch, no text
                        ▼
                 DDIM denoise (50 steps, CFG 2.5, eta 1.0, seed 42, 1024x768, fp32)
                        │   (Experiment C only: PGS latent correction at steps 9,14,19,24,29,34)
                        ▼
                 VAE decode → generated RGB
                        │
                        ▼
        paste-back: output = M·generated + (1−M)·original_person
```

- **Frozen backbone:** UNet and VAE `requires_grad_(False)`, `eval()`. PGS never changes weights;
  gradients are taken only w.r.t. the current latent `x_t`.
- **Frozen pose (C only):** standalone pure-PyTorch ViTPose (no MMCV), COCO-17, soft-argmax →
  keypoints → SIPS ratios → confidence-weighted proportion loss → latent correction.

## 4. Component glossary

- **AutoMasker** — the original CatVTON mask pipeline (SCHP LIP/ATR human parsing + DensePose),
  producing the editable-region mask `automasker_M0` (white = editable, black = protected).
  Used in Experiment A. Runtime is blocked on this host (no Detectron2/MMCV/SCHP-CUDA); masks are
  **precomputed** under `data/derived/test/automasker_M0/`.
- **BAM-Net** — Person 1's boundary-aware mask refinement network. Produces `bamnet_M` masks
  (per-pair, sharper garment boundaries). Used in Experiments B and C. Assets supplied by Person 1
  in `PropVTON_Person1_BAMNet_for_Person2/` and exported to `data/derived/test/bamnet_M/`.
- **CatVTON** — the frozen diffusion backbone. This repo uses the **ComfyUI port**
  `catvtoncode/Comfyui-CatVTON` (upstream canonical: `Zheng-Chong/CatVTON`; weights from
  HF `zhengchong/CatVTON`, `mix-48k-1024`). SD1.5-inpainting base + `sd-vae-ft-mse` VAE.
- **PGS (Pose-Guided Sampling)** — proportion-preserving latent corrections inside the frozen DDIM
  loop. ρ (`correction_strength`) scales the correction; ρ=0 is a no-op baseline. See `pgs/`,
  `docs/PGS.md`, `docs/PGS_DESIGN.md`.
- **SIPS (Size/Proportion-Sensitive Ratios)** — seven body-proportion ratios
  `distance(a,b)/distance(c,d)` (shoulder width, hip width, upper arms, forearms, all normalized by
  torso height `T = ||mid_shoulder − mid_hip||`, plus `r7 = r1/r2`). Defined in `pgs/sips_spec.py`
  against COCO-17 indices. PGS minimizes the confidence-weighted squared error between generated and
  original SIPS.
- **PNPE (Pose-based Non-target Proportion Error)** — the report's official proportion-preservation
  metric. Official protocol: run **DWPose** on the **source** and **generated** images with
  **identical preprocessing**, extract keypoints, compute SIPS, and aggregate the proportion error.
  **DWPose is NOT available on this host.** A ViTPose-based **proxy** exists
  (`evaluation/pnpe_vitpose.py`) but is **NOT official PNPE** (see §12).
- **ViTPose** — the pose estimator used by PGS and by the proxy metric. Local checkpoint is
  **ViTPose-Small, COCO-17 (17 keypoints)**, not wholebody-133; provenance unverified.

## 5. Repository structure

```
PropVTON/
├── inference/            # run_experiment.py, catvton_loader.py, catvton_masked.py,
│                         #   config_loader.py, paste_back.py, pgs_factory.py
├── models/               # bamnet_adapter.py, mask_adapter.py, densepose_utils.py, device.py
├── pgs/                  # PGS: controller, latent_correction, proportion_loss, sips*,
│                         #   soft_argmax, vitpose, vitpose_standalone, objective*, scheduler
├── evaluation/           # pnpe.py, pnpe_vitpose.py (ViTPose proxy — NOT official PNPE)
├── scripts/              # run_experiment_c_pairs.sh, make_comparison_grid.py,
│                         #   pgs_rho_sweep.py, profile_runtime.py, diag_correction_memory.py,
│                         #   validate_experiment_config.py, validate_vitonhd.py
├── configs/              # experiment.yaml (base) + experiment_{a,b,c}.yaml
├── outputs/              # experiment_a/, experiment_b/, experiment_c/ (+ logs, summaries)
├── data/
│   ├── VTON-HD/          # dataset (test/image, test/cloth, test_pairs.txt, ...) — NOT in ZIP
│   └── derived/test/     # automasker_M0/, bamnet_M/, schp/ — precomputed masks (large)
├── checkpoints/          # SD15-inpainting, CatVTON attn, sd-vae-ft-mse, ViTPose — NOT in ZIP
├── third_party/          # ViTPose, VITON-HD, detectron2-v0.6 (git submodules)
├── catvtoncode/          # Comfyui-CatVTON submodule (frozen backbone code)
├── PropVTON_Person1_BAMNet_for_Person2/   # Person 1 BAM-Net handoff (code, checkpoint, masks)
├── docs/                 # design + audit + environment docs (see §8/§10)
├── tests/                # pytest suite
├── requirements.txt / requirements-macos.txt / environment-macos.yml
└── PROPVTON_HANDOVER.md / README_FIRST.md   # this package
```

## 6. Dataset and the four selected pairs

- **Dataset:** VITON-HD (`data/VTON-HD`), official splits 11,647 train / 2,032 test. Test pairs
  listed in `data/VTON-HD/test_pairs.txt`. No invented validation split.
- **Resolution used:** 1024×768 (H×W), fp32, batch 1, seed 42.
- **Four selected identical test pairs** (used by A and B; C uses only the first):

| # | Person | Garment | Pair id |
|---|--------|---------|---------|
| 1 | `05006_00` | `11001_00` | `05006_00__11001_00` |
| 2 | `02532_00` | `14096_00` | `02532_00__14096_00` |
| 3 | `03921_00` | `08015_00` | `03921_00__08015_00` |
| 4 | `12419_00` | `01944_00` | `12419_00__01944_00` |

Source assets: `data/VTON-HD/test/image/<person>.jpg`, `data/VTON-HD/test/cloth/<garment>.jpg`.
Masks: `data/derived/test/automasker_M0/<person>.png`, `data/derived/test/bamnet_M/<pair>.png`.

## 7. Model checkpoints and locations

All weights are **gitignored** and **NOT included in the ZIP** (too large). Exact on-disk paths:

| Checkpoint | Path | Size | Role |
|---|---|---|---|
| SD1.5 inpainting base | `checkpoints/SD15-inpainting/` | 5.1 GB | UNet + scheduler |
| CatVTON attention | `checkpoints/CatVTON/mix-48k-1024/attention/model.safetensors` | 943 MB (dir) | attention adapter |
| VAE | `checkpoints/sd-vae-ft-mse/` | 638 MB | AutoencoderKL (0.18215) |
| ViTPose-S COCO-17 | `checkpoints/ViTPose/vitpose_small.pth` | 93 MB | PGS + proxy pose |
| SCHP LIP/ATR, DensePose | `checkpoints/CatVTON/SCHP/`, `.../DensePose/` | — | AutoMasker (precomputed) |
| BAM-Net (Person 1) | `PropVTON_Person1_BAMNet_for_Person2/checkpoint/` | — | mask refinement |

**To obtain weights** (not downloaded by this handover): fetch from the official sources —
`zhengchong/CatVTON` (HF), `runwayml/stable-diffusion-inpainting` (HF),
`stabilityai/sd-vae-ft-mse` (HF), and the Person 1 BAM-Net checkpoint from the Person 1 handoff.
See `docs/CHECKPOINT_MANIFEST.md` for SHA-256 and provenance. **No duplicate weights are needed.**

## 8. Environment setup and dependencies

Verified host: Apple M5 (16 GB unified memory, ARM64, no CUDA), Python 3.12.2, torch 2.11.0,
torchvision 0.26.0, diffusers 0.35.2, transformers 4.53.0, accelerate 1.11.0, numpy 1.26.4,
Pillow 10.4.0, PyYAML, pytest 8.4.2, psutil. **Not installed:** mmpose, mmcv, mmengine, detectron2,
timm, xformers (standalone ViTPose avoids MMCV).

Recreate:
```bash
git submodule update --init --recursive
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-macos.txt      # or requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1       # MPS only
python -m pytest -q
```
Experiments were run on **CPU fp32** (MPS OOMs at 1024×768 on 16 GB). See `docs/ENVIRONMENT.md`,
`MAC_SETUP.md`, `docs/SETUP.md`.

## 9. Exact configurations for A, B and C

Shared base `configs/experiment.yaml`: 1024×768, seed 42, batch 1, fp32, 50 steps, CFG 2.5, eta 1.0,
DDIMScheduler (from base ckpt), VAE `sd-vae-ft-mse`, no text, paste-back on, mask polarity
editable-white.

| | A | B | C |
|---|---|---|---|
| Config | `configs/experiment_a.yaml` | `configs/experiment_b.yaml` | `configs/experiment_c.yaml` |
| Mask source | `automasker` (M0) | `bamnet` (M*) | `bamnet` (M*) |
| PGS | disabled | disabled | **enabled**, ρ=0.01, β=0.1 |
| PGS steps (0-based) | — | — | 9,14,19,24,29,34 |
| correction_mask | — | — | editable_person |
| min_confidence | — | — | 0.02 (ViTPose soft-argmax calibrated) |
| ViTPose | — | — | standalone, COCO-17, frozen |
| SIPS | — | — | `spec_iii_b` (7 ratios) |

## 10. Verified experiment results and output locations

> **Verified** = produced by an actual run with a recorded `results.jsonl` / summary and a PNG on
> disk. **Preliminary** = qualitative/observational, not a measured metric.

| Experiment | Config | Status | Output dir |
|---|---|---|---|
| **A** | AutoMasker + frozen CatVTON | **4/4 complete** | `outputs/experiment_a/` |
| **B** | BAM-Net + frozen CatVTON | **4/4 complete** | `outputs/experiment_b/` |
| **C** | BAM-Net + PGS + frozen CatVTON | **1/4 complete** (pair 1 only) | `outputs/experiment_c/` |

**Verified facts (from summaries/results):**
- A: `succeeded=4, failed=0`, CPU fp32, 50 steps, CFG 2.5, paste-back protected pixels identical
  (`paste_back_protected_identical=true` for all four).
- B: `succeeded=4, failed=0`, same settings, paste-back protected identical for all four.
- C: one pair (`05006_00__11001_00`) succeeded, ρ=0.01, paste-back protected identical; per-run
  `runtime_seconds≈2635`. No `summary.json` was written for C (run was terminated after pair 1).
- Per-pair PNG + JSON: `outputs/experiment_{a,b}/<X>/<pair>.png|.json`; artifacts (person, garment,
  masks) under `outputs/experiment_{a,b}/artifacts/<X>/`. C: `outputs/experiment_c/C/05006_00__11001_00.png|.json`
  + `outputs/experiment_c/artifacts/C/05006_00__11001_00__*.png`.
- Logs: `outputs/experiment_a.log`, `outputs/experiment_c/{run.log,run2.log,wrapper.log,diag_memory*.log}`.

**Preliminary observations (NOT measured metrics):** visual inspection suggests BAM-Net masks give
tighter garment boundaries than AutoMasker M0; PGS pair-1 output is broadly similar to B with subtle
proportion differences. These are **qualitative impressions only** and must be validated by Person 3.

## 11. Experiment C memory issue and why it was stopped

Experiment C runs PGS inside the frozen DDIM loop, which requires a **backward pass through the UNet
w.r.t. the latent** at six denoising steps, plus a ViTPose forward on the generated image. On the
16 GB Apple M5 host this pushes peak memory to ~8 GB per correction step and the per-pair wall time
to ~40–45 min; pairs 2–4 were repeatedly terminated by the OS/process supervisor under memory
pressure. Diagnostics (`outputs/experiment_c/diag_memory*.log`) show peak RSS ≈ 8.0 GB and
`available` memory dropping to ~3.8 GB during the UNet forward, then the process being killed before
completion. **Decision: Experiment C is officially stopped after pair 1.** Do not attempt pairs 2–4.
C must be reported as a **single-pair** result with unequal evaluation sample size vs A/B.

## 12. Known limitations and unresolved evaluation issues

- **Unequal sample sizes:** A/B have 4 pairs; C has 1 pair. Any A/B vs C comparison is on **one**
  overlapping pair (`05006_00__11001_00`) only.
- **No official PNPE.** Official PNPE requires **DWPose** on source and generated images with
  identical preprocessing. DWPose is unavailable here. `evaluation/pnpe_vitpose.py` is a
  **ViTPose-based proxy** (same frozen ViTPose + soft-argmax + SIPS on both source and output) —
  internally consistent but **NOT official PNPE** and not comparable to DWPose numbers.
- **ViTPose provenance:** local `vitpose_small.pth` is COCO-17 ViTPose-S, provenance unverified,
  not numerically validated against official MMPose. SIPS keypoint ordering is COCO-17.
- **AutoMasker runtime blocked** (no Detectron2/MMCV/SCHP-CUDA); masks are precomputed.
- **Small sample:** four pairs (one for C). **Do not claim statistical significance or
  generalization.**
- **Qualitative only:** no quantitative garment-alignment / FID / LPIPS / PNPE numbers have been
  computed in this package.
- **Outdated docs:** some pre-existing docs (e.g. `README.md`, `docs/CHECKPOINT_MANIFEST.md`,
  `docs/KNOWN_ISSUES.md`) predate B/C execution and may say B/C are "blocked"; the **actual outputs
  in `outputs/`** are authoritative.

## 13. Recommended next steps for Person 3 (analysis & reporting only)

1. **Compare A vs B** across all four identical pairs (side-by-side PNGs + artifacts).
2. **Compare C vs A/B** on the one available pair (`05006_00__11001_00`) only.
3. Build **side-by-side qualitative figures** (use `scripts/make_comparison_grid.py`; columns:
   person | garment | AutoMasker M0 | BAM-Net M* | A | B | C; missing cells labeled, never dropped).
4. **Analyse** garment alignment, shoulder shape, waist, hips, and preservation of original pixels
   (note paste-back guarantees byte-identical protected pixels — verify and report).
5. **Document AutoMasker vs BAM-Net mask differences** (boundary tightness, coverage).
6. **Explain PGS contribution and limitations** (ρ=0.01, six correction steps, one pair only).
7. **Include the ViTPose proxy measurement with an explicit warning that it is NOT official PNPE.**
8. **State that official PNPE requires DWPose** on source and generated images with identical
   preprocessing.
9. Prepare **experiment tables, qualitative analysis, and limitations** for the final report.
10. **Disclose unequal sample sizes** (A/B = 4 pairs, C = 1) and make **no significance or
    generalization claims**.

**Do not:** run more inference, modify A/B/C outputs, change PGS/configs/thresholds, or fabricate
missing results.