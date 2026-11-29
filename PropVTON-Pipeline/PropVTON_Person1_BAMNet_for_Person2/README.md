# Person 1 → Person 2: BAM-Net for Experiment B

**You don't need to run BAM-Net.** The refined masks for the whole test set are already in `bamnet_M/`.
For Exp B, copy that folder to `data/derived/test/bamnet_M/` and run your pipeline with
`mask_source: bamnet` (configs/experiment_b.yaml). The format matches `models/mask_adapter.py`.

## Mask format and polarity (bamnet_M/)
- 4,064 files: `<person_id>__<garment_id>.png`, e.g. `05006_00__11001_00.png`
  - 2,032 **paired** (person with own garment, `00006_00__00006_00`): listed in `test_eval_paired.txt`
  - 2,032 **unpaired** (official `test_pairs.txt`): listed in `test_eval_unpaired.txt`
  - Pair-list format: `person_id garment_id` per line, no `.jpg`
- PNG, single channel, mode `L`, uint8, **768 × 1024 (W × H)**, values **only {0, 255}**
- **255 / white = editable** (CatVTON may repaint), **0 / black = protected**: the same polarity as `automasker_M0`
- Guarantees, checked on every file:
  - `M ⊆ M0`: BAM-Net only removes pixels from your AutoMasker mask, never adds
  - `M ∩ P = ∅`: no protected pixels. P = SCHP-LIP head + lower body + DensePose hands (parts 3, 4)
- `check_sheet.png`: 5 examples (person | garment | M0 in red | BAM-Net M in yellow)

## How the masks were made
`M = (sigmoid(BAM-Net(x)) ≥ 0.5) · M0 · (1 − P)`, with BAM-Net run at 512×384 and the probability
upsampled (bilinear) to 1024×768 before the threshold. Gating uses the full-resolution M0 and P.
Script: `code/scripts/export_masks.py`.

## Checkpoint (checkpoint/best.pt): only needed if you want to re-run BAM-Net
- `segmentation_models_pytorch.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=11, classes=1)`
- Load: `model.load_state_dict(torch.load("best.pt", map_location="cpu")["model"])` (epoch 12, best val Dice)
- 14.35 M parameters; 3.3 ms/image, 1.8 GB peak GPU memory (batch 16, H200)
- **Input: 11 channels at 512×384**, in this order:
  1. person RGB (3): VITON-HD `image/`
  2. DWPose skeleton RGB (3): `derived/<split>/skeleton/`
  3. garment RGB (3): VITON-HD `cloth/`
  4. garment mask (1): VITON-HD `cloth-mask/`, thresholded at 127 → 0/1
  5. AutoMasker M0 (1): `derived/<split>/automasker_M0/`, 255 → 1

  The RGB channels are scaled to [0,1] and then ImageNet-normalised (mean 0.485/0.456/0.406, std 0.229/0.224/0.225).
  Masks use nearest-neighbour resizing. Exact code: `code/scripts/export_masks.py` → `TestPairs`.
- SHA-256 in `checkpoint/best.pt.sha256`; training settings in `checkpoint/config.json`

## Other answers to your README's pending items
- BAM-Net uses SCHP **LIP** (not ATR).
- Validation split: `val_ids.txt` = the 500 IDs held out from the 11,647 official train IDs (seed 42).
  Train = the other 11,147. The test set (2,032) was never used for training or model selection.

## Validation results (eval_val/, 500 val images)
| | M0 only | BAM-Net |
|---|---|---|
| Dice vs target | 0.811 | 0.9645 |
| Boundary F | 0.18 | 0.87 |
| Leak into P | 0.079 | 0.015 |
| Area / M0 | 1.0 | 0.70 |

## For a fair A vs B comparison (from the plan)
Same seed, steps, guidance and resolution for A and B. Use the same paste-back for both:
`Iout = M ⊙ Igen + (1 − M) ⊙ Ip`, with M = M0 for A and M = bamnet_M for B.
