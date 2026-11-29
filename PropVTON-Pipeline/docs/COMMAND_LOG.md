# Command log (Person 2)

Append-only record of commands run and results. Times from this host (Apple M5, 16 GB, CPU/MPS, no CUDA). Secrets never recorded.

## Phase 1 — audit (read-only)
- `python -m pytest -q` → **56 passed, 1 skipped** (baseline). `.venv` python 3.12.2 torch 2.11.0 diffusers 0.35.2.
- `git submodule status` → `fatal: no submodule mapping found in .gitmodules`; no `.gitmodules`. `git ls-files catvtoncode/Comfyui-CatVTON`→1 gitlink; inner origin `pzc163/Comfyui-CatVTON`, HEAD `6ffd4a49...`. Same for third_party/*. → added `.gitmodules`.
- `find checkpoints ... sha256sum` → `docs/audit/checkpoint_sha256.txt`, sizes `docs/audit/checkpoint_sizes.tsv`.
- Verified `sd-vae-ft-mse` bin==safetensors tensors; `sd-vae-ft-mse` ≠ `SD15-inpainting/vae` (140/248 differ); scaling 0.18215.
- Verified `vitpose_small.pth` = ViTPose-S + COCO-17 (17 kpts), NOT wholebody-133; `{meta,state_dict}`; 97,217,470 bytes.
- Counted `data/derived` PNGs = **54,716**; VITON-HD `test_pairs`=2032 `train_pairs`=11647. 

## Phase 1/2 — CatVTON real inference verification
- `CatVTONPipeline(base_ckpt=checkpoints/SD15-inpainting, attn_ckpt=checkpoints/CatVTON, attn_ckpt_version=mix, vae_ckpt=checkpoints/sd-vae-ft-mse, weight_dtype=fp32, device=...)`. Loads 4.8s. **No snapshot_download (local attn path).**
- **MPS 1024×768 → `RuntimeError: Invalid buffer size: 36.00 GiB`** (math SDPA N²); MPS@512×384 ~130 s/step. **CPU recommended.**
- **CPU@512×384 1-step → 8.7 s/step, output (384,512) RGB.** 
- Added `chunked_scaled_dot_product_attention` (query chunk; `max|Δ|=0.0` verified). **CPU@1024×768 1-step → 28.8 s/step, output (768,1024) RGB.**
- `PYTORCH_ENABLE_MPS_FALLBACK=1` for MPS.

## Experiment A (REAL, CPU fp32, 1024×768)
- smoke 8-step 1 pair → `outputs/smoke_A/A/05006_00__11001_00.png`, `paste_back_protected_identical=true`, runtime 279.8s. 
- `python inference/run_experiment.py --experiment A --config configs/experiment_a.yaml --device cpu --precision fp32 --num-inference-steps 50 --num-pairs 4 --output-dir outputs/experiment_a` → see `outputs/experiment_a.log` + `summary.json`. (see §results in PERSON2_COMPLETION_REPORT.md)
- person `05006_00`, garment `11001_00`, split test, seed 42, DDIM 50, guidance 2.5, M0 `data/derived/test/automasker_M0/05006_00.png`.

## PGS / ViTPose
- `load_standalone_vitpose(checkpoints/ViTPose/vitpose_small.pth)` → strict load, **17 kpts**, heatmap **[B,17,64,48]**, grad→input, frozen. 
- `tests/test_pgs_in_catvton_loop.py` → **PGS invoked inside real CatVTON loop**, correct shapes, frozen UNet/VAE unchanged, RGB-only output; ρ=0 safe. (synthetic pose; NOT official C.)
- Experiment C **BLOCKED**: no Person-1 BAM-Net; no Person-3 seven SIPS; ViTPose COCO-17≠wholebody-133/provenance; no MMCV (standalone avoids runtime, not SIPS). 
- ρ sweep script + profiling script implemented; not claimed complete for C.

## Tests
- `python -m pytest -q` → see final count in `docs/PERSON2_COMPLETION_REPORT.md`. New: test_paste_back, test_bamnet_adapter, test_vitpose_standalone, test_sips_definitions, test_config_loader, test_pairing_resume, test_pgs_in_catvton_loop.

## Blocked dependencies
- **Person 1:** BAM-Net model def + trained checkpoint + `bamnet_M` exports (and confirm SCHP LIP vs ATR input + I/O + normalization). 
- **Person 3:** exactly seven SIPS `name->[a,b,c,d]`, keypoint model+ordering (ViTPose COCO-17 vs wholebody-133), coord convention, `min_confidence`, missing-keypoint handling, `eps`, reference; DWPose≠ViTPose noted. (Also evaluation metrics ownership.) 
- (Preprocessing NOT re-run; no 500-ID validation invented.)

## Final test suite
- `python -m pytest -q` → **91 passed, 1 skipped** (was 56+1 baseline; +35 new tests). No test downloads weights or runs unguarded inference; PGS-in-loop test skipped if CatVTON ckpts absent.

## Scripts added
- `scripts/pgs_rho_sweep.py`, `scripts/profile_runtime.py`, `scripts/make_comparison_grid.py`, `scripts/validate_experiment_config.py`.

## Experiment A artifacts
- `outputs/experiment_a/` (not committed). `summary.json`, `results.jsonl`, `failures.jsonl`, `A/*.png`, `A/*.json`, `artifacts/A/*`.
