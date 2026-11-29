# CatVTON AutoMasker export

`automasker_batch.py` imports the CatVTON checkout's `model/cloth_masker.py` directly; it does not launch ComfyUI or alter the model implementation. It exports four grayscale PNGs per person image while retaining raw SCHP palette indices and DensePose part IDs.

## Dataset and split naming

The local dataset root is `data/VTON-HD` (upstream project name VITON-HD), with person images at `train/image/` and `test/image/`. The pair lists are `train_pairs.txt` (11,647 pairs) and `test_pairs.txt` (2,032 pairs). Real sample loading has been checked at 1024x768. AutoMasker execution remains dependent on compatible SCHP/DensePose runtime dependencies; model checkpoint files are present under `checkpoints/CatVTON/`.

Use the actual split name. The exporter accepts `train`, `test`, and `val`, and requires `--output-dir` to end in the same split name. It never maps `val` to `test`. Dataset download instructions and terms are in the [official VITON-HD README](https://github.com/shadow2496/VITON-HD#dataset); download/confirmation is manual.

## Required model files

Pass a `--models` directory with this layout:

```text
models/AutoMasker/
  DensePose/densepose_rcnn_R_50_FPN_s1x.yaml
  DensePose/Base-DensePose-RCNN-FPN.yaml
  DensePose/model_final_162be9.pkl
  SCHP/exp-schp-201908261155-lip.pth
  SCHP/exp-schp-201908301523-atr.pth
```

The two SCHP checkpoints are documented by the included SCHP README and link to its [LIP checkpoint](https://drive.google.com/file/d/1k4dllHpu0bdx38J7H28rVVLpU-kOHmnH/view?usp=sharing) and [ATR checkpoint](https://drive.google.com/file/d/1ruJg4lqR_jgQPj-9K0PP-L2vJERYOxLP/view?usp=sharing). DensePose uses the R50 FPN s1x model (model id 165712039) at [model_final_162be9.pkl](https://dl.fbaipublicfiles.com/densepose/densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl). Copy both `densepose_rcnn_R_50_FPN_s1x.yaml` and `Base-DensePose-RCNN-FPN.yaml` from `model/SCHP/mhp_extension/detectron2/projects/DensePose/configs/` into the model directory. The child YAML names the base file with `_BASE_`; Detectron2 resolves that path relative to the YAML file, not from an installed package search path. The exporter now checks for both YAML files before constructing AutoMasker.

No model files are downloaded by the exporter. The two YAML files and all three checkpoint files are present under `checkpoints/CatVTON/`. SCHP checkpoint sizes and hashes, and the DensePose checkpoint size/hash, match the local Hugging Face snapshot metadata. This confirms file identity/completeness against that manifest, not runtime usability. The current ARM64 environment lacks Detectron2/MMCV and cannot build SCHP's CUDA-only extension; verify matching compiled dependencies on the target NVIDIA Linux system before inference.

## Export behavior

- M0 is binary: 255 editable, 0 protected.
- SCHP LIP labels are integer IDs 0–19; ATR labels are 0–17. Palette mode is read from its stored index array, never converted to grayscale.
- DensePose labels are integer part IDs 0–24, including background 0.
- The default expected person image dimensions are width 768, height 1024. Each output is checked against the input size before and after writing.
- A bad dimension, missing output, invalid label value, or failed inference is logged with the image ID and counted as a failure. Any failure makes the process exit nonzero. M0 accepts only values 0/1/255 before encoding 0/255. DensePose now raises on empty extraction; it does not create a fabricated zero map or 1x1 placeholder.
- `--limit` selects the first N lexically sorted image paths for a smoke test. `--resume` skips only when all four existing PNGs pass dimension, format, binary/range, and completeness validation. Invalid or partial sets are regenerated.
- The exporter preserves relative subdirectories and image stems, changing only the output extension to `.png`.

Example: process five existing training images to `data/derived/train/`:

```bash
python catvtoncode/Comfyui-CatVTON/tools/automasker_batch.py \
  --input-dir /path/to/VITON-HD/train/image \
  --output-dir data/derived/train \
  --split train \
  --models /path/to/models/AutoMasker \
  --device auto \
  --mask-type upper \
  --limit 5 \
  --resume
```

For test, use `--input-dir /path/to/VITON-HD/test/image --output-dir data/derived/test --split test`. Review all four outputs for the smoke-test IDs before removing `--limit` to process the split. Existing outputs are retained only when `--resume` validates all four; without `--resume`, outputs for processed IDs are overwritten.

## Current readiness

Synthetic serialization/resume tests cover palette indices, M0 polarity, DensePose labels, dimensions, relative IDs, missing outputs, invalid/partial output sets, and empty DensePose detections. Full dataset integrity validation passed. No real AutoMasker inference has been run. The checkpoint files and dataset are available, but this Mac environment lacks Detectron2/DensePose runtime support and SCHP requires a CUDA extension, so the real smoke test remains blocked locally.
