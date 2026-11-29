# Environment & dependencies (Person 2)

## Verified on this host
- Apple M5 (Mac17,2), **16 GB unified memory, ARM64, no CUDA. MPS available.**
- Python **3.12.2**, `.venv` (ARM64).
- torch **2.11.0**, torchvision **0.26.0**, **diffusers 0.35.2**, transformers 4.53.0,
  accelerate 1.11.0, safetensors 0.8.0, huggingface-hub 0.36.0, numpy 1.26.4,
  Pillow 10.4.0, scipy 1.13.1, scikit-image 0.24.0, opencv-headless 4.10.0.84,
  PyYAML, pytest 8.4.2, psutil. (`pip list`.)
- **NOT installed:** `mmpose`, `mmcv`, `mmengine`, `detectron2`, `timm`, `xformers`,
  `torchgeometry`. (ViTPose **source** is vendored at `third_party/ViTPose`; its
  runtime deps are NOT installed. **Standalone ViTPose avoids MMCV.**)

## Recreate
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-macos.txt        # macOS; or requirements.txt (see files)
git submodule update --init --recursive
export PYTORCH_ENABLE_MPS_FALLBACK=1         # MPS only
python -m pytest -q
```
`requirements.txt` / `requirements-macos.txt` are minimal core; **MMCV/MMPose not
included** (use `pgs.vitpose_standalone`; or build legacy MMCV on a CUDA host for
`FrozenViTPose.from_checkpoint`). 

## Device & precision
- `models.device.resolve_device`: explicit unavailable device raises; auto MPS>CUDA>CPU.
- We run **CPU fp32** on this host. MPS OOM at 1024×768 + slower; `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- CUDA: `use_tf32=false` for reproducibility; fp16/bf16 optional (unverified); CPU requires fp32.

## External runtime needs NOT in this repo
- **Detectron2 + MMCV + SCHP CUDA extension** for AutoMasker (preprocessing already done).
- **MMCV/MMPose** for legacy ViTPose MMPose path (standalone avoids).
- **CUDA NVIDIA host** recommended for production CatVTON + PGS speed/memory.
- **BAM-Net (Person 1)** model code + checkpoint; **ViTPose compatible wholebody/COCO ckpt**
  if overriding local COCO-17; **Person 3 seven SIPS**. (Not environment packages.)
