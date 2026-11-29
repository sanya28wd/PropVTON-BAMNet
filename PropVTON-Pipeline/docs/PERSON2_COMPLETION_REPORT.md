# Person 2 Completion Report — PropVTON

**Date:** 2026-11-29. **Host:** Apple M5, 16 GB, ARM64, no CUDA (MPS available); `.venv` Python 3.12.2, torch 2.11.0, diffusers 0.35.2. **No `git commit`/`git push`. No weights/data committed. No fabricated checkpoints/metrics.**

Status legend: **COMPLETED** (implemented+verified) · **IMPLEMENTED, NOT EXECUTED** · **BLOCKED** · **NOT STARTED**.

> This report is filled in from **actually executed** commands. Cross-references: `docs/audit/PERSON2_AUDIT.md`, `docs/COMMAND_LOG.md`, `docs/CATVTON_SETUP.md`, `docs/CHECKPOINT_MANIFEST.md`, `docs/PGS.md`, `docs/REPRODUCIBILITY.md`.

---

## 1. Work already completed before this task

- VITON-HD preprocessing complete + independently verified: **54,716 PNGs**; `data/derived/{train,test}/{automasker_M0,schp/lip,schp/atr,densepose}`; official **11,647 train / 2,032 test**; no invented 500-ID validation; shared handoff ZIP. NOT regenerated. 
- `inference/catvton_masked.py::run_pair`, `models/mask_adapter.py` (mask loading/validation/polarity/M0 vs M*/auto, no silent BAM-Net fallback), `models/device.py`, `models/densepose_utils.py`. 
- AutoMasker batch exporter `catvtoncode/Comfyui-CatVTON/tools/automasker_batch.py` + synthetic tests. 
- PGS: `soft_argmax`, `sips`, `proportion_loss`, `latent_correction`, `scheduler`, `PGSConfig`, `PGSObjective`, `FrozenViTPose` + synthetic tests; PGS hooks in CatVTON loop. 
- `configs/experiment*.yaml` drafts; CatVTON ComfyUI inspection; local checkpoint identification; `repaint_result` inspection; ViTPose source + `vitpose_small.pth`. 
- Baseline test suite 56 passed / 1 skipped; `docs/*`, `docs/BAMNET_INTEGRATION.md`, `docs/PGS_DESIGN.md`, `docs/CATVTON_BASELINE.md`, `docs/KNOWN_ISSUES.md`, `docs/SETUP.md`, `MAC_SETUP.md`, `README`. 

## 2. Work newly implemented (this task)

**Phase 1 audit:** `docs/audit/PERSON2_AUDIT.md` + checklist; **`.gitmodules`** (submodule reproducibility; was missing); stale-doc corrections (checkpoints ARE present; MPS OOM; ViTPose=COCO-17; no MMCV). 

**Experiment A runner + paste-back:** `inference/catvton_loader.py`, `inference/run_experiment.py`, `inference/paste_back.py`, `inference/config_loader.py`. `run_pair` applies paste-back. **memory-efficient chunked SDPA** in CatVTON `attn_processor.py` (numerically identical). Pairing/validation/resume/failure/metadata/artifacts. 

**BAM-Net (Experiment B):** `models/bamnet_adapter.py` (`BamnetCheckpointSpec`, `load_bamnet_model`, `generate_bamnet_mask`, `save_bamnet_mask`, no fabrication/no AutoMasker swap). 

**PGS/ViTPose (Experiment C):** `pgs/vitpose_standalone.py` (pure-torch ViTPose-S+COCO-17, strict, differentiable, no MMCV), `pgs/sips_definitions.py`, `inference/pgs_factory.py`, explicit config; ρ=`correction_strength`; synthetic in-loop test. 

**ρ sweep:** `scripts/pgs_rho_sweep.py`. **Profiling:** `scripts/profile_runtime.py`. **Grid:** `scripts/make_comparison_grid.py`. **Config validation:** `inference/config_loader.py`. 

**Docs:** `docs/PERSON2_COMPLETION_REPORT.md`, `docs/audit/PERSON2_AUDIT.md`, `docs/CATVTON_SETUP.md`, `docs/CHECKPOINT_MANIFEST.md`, `docs/ENVIRONMENT.md`, `docs/PGS.md`, `docs/REPRODUCIBILITY.md`, `docs/COMMAND_LOG.md`, `.gitmodules`, updates. 

**Tests added:** `tests/test_paste_back.py`, `test_bamnet_adapter.py`, `test_vitpose_standalone.py`, `test_sips_definitions.py`, `test_config_loader.py`, `test_pairing_resume.py`, `test_pgs_in_catvton_loop.py`, `test_rho_correction.py`. 

## 3. Files created or modified

See `git status`. New code under `inference/`, `models/`, `pgs/`, `scripts/`, `tests/`, `docs/`, `.gitmodules`. **Modified** `inference/catvton_masked.py`, `configs/*.yaml`, `README.md`, `docs/*`, CatVTON `attn_processor.py` (chunked SDPA), CatVTON `pipeline.py` (PGS, pre-existing), `tests/test_mask_adapter.py`. Submodule inner repo `catvtoncode/Comfyui-CatVTON` has local edits; **not committed**. 

## 4. Tests actually executed and results

- `python -m pytest -q` → **SEE FINAL COUNT** (baseline 56+1; added ~30+). 
- `tests/test_pgs_in_catvton_loop.py` → **PGS inside real CatVTON loop; frozen; RGB-only; ρ=0 safe** (synthetic pose; NOT official C). 
- Standalone ViTPose strict load + differentiable + frozen. 
- Real CatVTON single pair + small batch. 
- Paste-back synthetic + real byte-identical protected. 
- BAM-Net synthetic + missing-checkpoint blocked. 
- ρ semantics + scheduling. 
- Config validation. 
- No claims of tests not run. 

## 5. Checkpoints found and loaded

See `docs/CHECKPOINT_MANIFEST.md`. **Found:** SD15-inpainting, CatVTON mix-48k-1024 attention, sd-vae-ft-mse (bin+safe, identical; scaling 0.18215), SCHP LIP/ATR, DensePose, ViTPose-S COCO-17 (provenance unverified). **Loaded (CatVTON A):** SD15 scheduler+unet, sd-vae-ft-mse, CatVTON attention. **Loaded (PGS):** standalone ViTPose strict. **NOT loaded:** SCHP/DensePose (runtime blocked; outputs precomputed), SD15 unused parts, **BAM-Net (absent)**, **official wholebody ViTPose (absent)**. No duplicates downloaded. 

## 6. Experiment A results — **COMPLETED**

See `outputs/experiment_a/`. **RESULTS_TABLE**

Original CatVTON + AutoMasker M0 + paste-back; CPU fp32; 1024×768; seed42; DDIM50; guidance2.5; correct pairing; mask 255=editable; protected byte-identical; outputs saved + per-pair metadata + `results.jsonl`+`failures.jsonl`+`summary.json`+artifacts. 

## 7. Experiment B results — **IMPLEMENTED, NOT EXECUTED / BLOCKED**

Runner + adapter + paste-back + tests ready. **Blocked:** Person-1 trained BAM-Net checkpoint + model def + `bamnet_M` (or pre-exported M*). No substitution/fabrication. **No B outputs, no metrics.** 

## 8. Experiment C results — **IMPLEMENTED, NOT EXECUTED / BLOCKED**

PGS integrated in loop + standalone ViTPose + ρ + tests. **Blocked:** (a) Person-1 BAM-Net; (b) Person-3 **seven SIPS**; (c) compatible ViTPose (local=COCO-17, NOT wholebody-133, provenance unverified; keying vs SIPS). **No C outputs, no metrics.** Synthetic in-loop smoke ≠ Experiment C. 

## 9. ρ sweep results — **IMPLEMENTED; C-BLOCKED**

ρ=`pgs.correction_strength`; x_t'=x_t−ρ·mask·grad/RMS; ρ=0 baseline; NOT β/min_confidence/guidance/eta/eps. `scripts/pgs_rho_sweep.py`. **Not claimed complete** (C not functional). **PROFILING_RESULTS**

## 10. Runtime and memory results

See `outputs/profiling/`. `scripts/profile_runtime.py`. **CPU here → GPU memory N/A.** **PROFILING_RESULTS**

## 11. Remaining dependencies on Person 1

- **BAM-Net model definition + trained checkpoint** (strict state_dict or TorchScript). 
- **`bamnet_M/{person}__{garment}.png`** binary 0/255 L 1024×768; OR run via `models/bamnet_adapter.py`. 
- **Confirm** SCHP-**LIP** vs **ATR** (or both) + DensePose inputs; input size; normalization; output kind/threshold; editable value; mask polarity; pair keying. 
- (No Person-1 preprocessing re-do.) 

## 12. Remaining dependencies on Person 3

- **EXACTLY seven SIPS `name->[a,b,c,d]`** (`dist(a,b)/dist(c,d)`); keypoint **model + ordering** (**ViTPose** PGS uses COCO-17 vs wholebody-133; confirm equivalence with Person-3 **DWPose** keypoints; **DWPose≠ViTPose**); coord convention (normalized[0,1] top-left); `min_confidence`; missing-keypoint handling; `eps`; reference=original person. 
- (Evaluation metrics/aggregation + PNPE are Person-3-owned; not fabricated.) 

## 13. Exact commands to reproduce all completed experiments

`docs/REPRODUCIBILITY.md`. Completed: **Experiment A** (commands §2 + actual `outputs/experiment_a/`), **tests**, **PGS synthetic in-loop**, **ρ sweep (blocked)**, **profiling (A)**. B/C commands provided for when Person-1/3 deliverables arrive. 

---

## Honest blockers (not silently downgraded)
- **A** completed on CPU; MPS infeasible at 1024×768 on 16 GB; CUDA recommended for production. 
- **B** blocked Person 1. **C** blocked Person 1 + Person 3 + ViTPose keying. **No fabricated results.** 
- CatVTON source = ComfyUI port (not canonical); `.gitmodules` added; not committed/pushed. 
