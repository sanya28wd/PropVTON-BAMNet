# Reproducibility — exact commands (Person 2)

All commands run from repo root with `.venv/bin/python`. **No `git commit`/`git push`.**
Set `PYTORCH_ENABLE_MPS_FALLBACK=1` on Apple MPS. This host runs **CPU fp32**.
Fixed: 1024×768, seed=42, DDIM(50, CatVTON scheduler), guidance=2.5, batch=1,
same pairs across A/B/C, paste-back ON. Nothing in preprocessing is regenerated.

## 0. Setup
```bash
git submodule update --init --recursive          # uses .gitmodules; pinned SHAs
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-macos.txt            # or requirements.txt
# checkpoints: place under checkpoints/ (NOT in Git). See docs/CHECKPOINT_MANIFEST.md
```

## 1. Validate data + tests
```bash
python scripts/validate_vitonhd.py --root data/VTON-HD --split all   # 11647 train / 2032 test
python -m pytest -q                                                   # full suite
```
Data: `data/VTON-HD/{train,test}/{image,cloth}`, `test_pairs.txt`/`train_pairs.txt`
(official splits; **no invented validation**; `val` accepted only if a real
manifest is supplied). Preprocessed: `data/derived/{train,test}/{automasker_M0,schp/lip,schp/atr,densepose}`
(54,716 PNGs; not regenerated). AutoMasker regen (blocked here):
`python catvtoncode/Comfyui-CatVTON/tools/automasker_batch.py --split test --input-dir data/VTON-HD/test/image --output-dir data/derived/test --models checkpoints/CatVTON --limit 5 --resume --device auto`.

## 2. Experiment A (COMPLETED on CPU fp32)
```bash
python inference/run_experiment.py --experiment A --config configs/experiment_a.yaml \
  --device cpu --precision fp32 --num-inference-steps 50 --guidance-scale 2.5 \
  --seed 42 --num-pairs 1 --output-dir outputs/A/single           # one sample
python inference/run_experiment.py --experiment A --config configs/experiment_a.yaml \
  --device cpu --precision fp32 --num-inference-steps 50 --guidance-scale 2.5 \
  --seed 42 --num-pairs 4 --output-dir outputs/A/batch --resume   # small batch + resume
```
- outputs `outputs/<dir>/A/<person>__<garment>.png` + per-pair `.json`, `results.jsonl`, `failures.jsonl`, `summary.json`, `artifacts/`.
- `--num-pairs N`; `--resume` skips completed; failures recorded (no silent skip); `--no-paste-back`.
- See actual executed artifacts in `outputs/experiment_a/` (this task; not committed).

## 3. Experiment B (implemented; BLOCKED on Person 1)
Same as A with `--experiment B --config configs/experiment_b.yaml --mask-source bamnet`.
**Requires** `data/derived/{split}/bamnet_M/{person}__{garment}.png` (binary 0/255 L 1024×768; 255=editable)
and/or Person-1 BAM-Net checkpoint via `models/bamnet_adapter.py`. **No AutoMasker substitution; no fabricated checkpoint.**
```bash
python inference/run_experiment.py --experiment B --config configs/experiment_b.yaml \
  --mask-source bamnet --device cpu --precision fp32 --num-pairs 4 --output-dir outputs/B --resume
```

## 4. Experiment C (implemented; BLOCKED on Person 1 + Person 3)
**Requires** BAM-Net M* (Person 1); a **compatible trained ViTPose** (local = COCO-17 ViTPose-S, provenance unverified,
NOT wholebody-133; keying must match); **Person 3 seven SIPS** `name->[a,b,c,d]` in `pgs.sips.ratio_definitions`
(or `--sips-file`). Backend `pgs.vitpose.backend: standalone` (no MMCV) or `mmpose`. ρ=`pgs.correction_strength`.
```bash
python inference/run_experiment.py --experiment C --config configs/experiment_c.yaml \
  --mask-source bamnet --device cpu --precision fp32 --num-pairs 4 \
  --rho 0.01 --vitpose-checkpoint checkpoints/ViTPose/<compatible>.pth \
  --sips-file <person3>/sips_seven.yaml --output-dir outputs/C --resume
```

## 5. ρ sweep (implemented; C-blocked)
ρ=`pgs.correction_strength`; x_t' = x_t − ρ·mask·grad/RMS(grad); **ρ=0 no-correction baseline**; NOT β/min_confidence/guidance/eta/epsilon.
```bash
python scripts/pgs_rho_sweep.py --config configs/experiment_c.yaml \
  --rho-values 0.0,0.001,0.005,0.01,0.02,0.05 --num-pairs 4 --output-dir outputs/pgs_rho_sweep
```
Keeps all other settings + test pairs fixed. Records ρ, successful samples, runtime, metrics(none fabricated), outputs. `sweep_completed` honest.

## 6. Runtime + GPU memory profiling
```bash
python scripts/profile_runtime.py --experiment A --num-pairs 4 --device cpu --precision fp32 --output-dir outputs/profiling/A
# B: add --mask-source bamnet ; C: --experiment C (requires C functional)
```
Measures model-load, per-image, total-batch, peak allocated/reserved GPU mem (CUDA), MPS snapshots (not CUDA; no reset-peak),
CPU→not applicable; device/precision/batch/resolution; does NOT change experiment settings. `docs/PGS.md`.

## 7. Qualitative comparison grid
```bash
python scripts/make_comparison_grid.py --artifacts-root outputs --output outputs/comparison_grid.png
```

## Command log
`docs/COMMAND_LOG.md`. 
