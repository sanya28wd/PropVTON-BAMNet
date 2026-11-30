# PropVTON · BAM-Net

### Learning where a virtual try-on model should edit

BAM-Net refines the editable mask used by a virtual try-on pipeline. Given a person, their pose, and a target garment, it predicts which pixels can change while preserving protected body regions. The goal is to give a diffusion model enough space to replace clothing without unnecessarily repainting the person.

**This repository contains the completed BAM-Net component of PropVTON:** training code, the final trained checkpoint, validation evidence, loss ablations, diagnostic images, and **4,064 masks ready for CatVTON integration**. In a 433-pair CatVTON comparison, BAM-Net's masks lowered body-proportion change (PNPE 4.69 → 4.24, p = 0.004).

| Validation Dice | Boundary F-score | Exported test masks | Model parameters |
| :---: | :---: | :---: | :---: |
| **0.9645** | **0.8664** | **4,064** | **14.35 million** |

[In plain words](#in-plain-words) · [Results](#results-on-official-inputs) · [How it works](#how-it-works) · [CatVTON results](#catvton-results-experiment-a-vs-b-433-test-pairs) · [Setup](#setup) · [Checkpoints and downloads](#checkpoints-and-downloads) · [Reproduce](#reproduce-the-final-run) · [Project status](#project-status)

## Why refine the mask?

A virtual try-on model needs an editable region: pixels inside it can be regenerated, while pixels outside it can be preserved. A broad mask is useful for removing the original clothing, but may also expose bare arms, hands, or other regions to unnecessary changes.

The target garment matters. A long-sleeve shirt needs more arm coverage than a sleeveless top. BAM-Net learns a **garment-dependent mask** rather than using the same upper-body region for every garment. Existing clothing remains editable so the original outfit can be removed.

![Official-input validation: person, garment, initial mask, target, refined mask, and pixel errors](outputs/eval/bamnet_hpc_final_20261128_01/random_samples.png)

*Each row shows a validation example. Red overlays are the initial AutoMasker region; green is the constructed target; yellow is BAM-Net's final mask. The error column shows correct editable pixels in white, extra predicted pixels in red, and missed pixels in blue. These are mask predictions, not generated try-on images.*

### In plain words

CatVTON, the try-on model, only repaints pixels inside a mask: **white = may change, black = keep**. Its built-in AutoMasker draws a deliberately large mask (`M0`) that covers the current top, both whole arms and the neck. Anything inside that mask is redrawn from noise by the diffusion model, so arms and shoulders can come back slightly thinner or wider, and the person's body proportions drift.

BAM-Net shrinks `M0` to what the *new* garment actually needs. If the new garment is sleeveless, the arms do not need repainting, so they leave the mask. If it has long sleeves, the arms stay in. CatVTON stays frozen; only the mask it receives changes.

| | Before: AutoMasker `M0` | After: BAM-Net `M` |
| --- | --- | --- |
| What is editable | current top, both whole arms, neck, wide border | current top + only the arm area the new sleeves cover |
| Depends on the new garment? | No | Yes |
| Average size | 100% | ≈70% of `M0` |

## How it works

```mermaid
flowchart LR
    A[Person RGB<br/>3 channels] --> X[Concatenate<br/>11 channels]
    B[DWPose skeleton RGB<br/>3 channels] --> X
    C[Target garment RGB<br/>3 channels] --> X
    D[Garment mask<br/>1 channel] --> X
    E[AutoMasker M0<br/>1 channel] --> X
    X --> N[U-Net<br/>ResNet-18 encoder]
    N --> Q[Sigmoid probability<br/>resize and threshold]
    Q --> G[Gate with M0 and inverse P]
    E --> G
    P[SCHP-LIP + DensePose<br/>protected region P] --> G
    G --> M[Final editable mask M]
    M -. future integration .-> V[CatVTON virtual try-on]
    classDef input fill:#eaf3ff,stroke:#3478b8,color:#15344d;
    classDef model fill:#e7f7f1,stroke:#278267,color:#173e32;
    classDef pending fill:#fff4df,stroke:#ba842a,color:#664b1a;
    class A,B,C,D,E,P input;
    class X,N,Q,G,M model;
    class V pending;
```

The network operates at **512 × 384 pixels (height × width)**. Its input is ordered as person RGB, skeleton RGB, garment RGB, garment mask, and initial mask: `3 + 3 + 3 + 1 + 1 = 11` channels. RGB inputs use ImageNet normalization. The protected mask `P` is used for target construction and output gating; it is not an additional network input.

![The five inputs for one validation person: photo, DWPose skeleton, garment photo, garment mask, AutoMasker mask](assets/inputs.png)

*The 11 input channels for validation person `12360_00`: person RGB (3), skeleton RGB (3), garment RGB (3), garment mask (1), AutoMasker `M0` (1).*

### Inside the network

BAM-Net is a U-Net with an ImageNet-pretrained ResNet-18 encoder (`segmentation_models_pytorch`). The encoder shrinks the input step by step to recognise *what* is in it; the decoder grows it back to say *where*. Skip connections copy the encoder's fine detail across, so mask edges stay sharp.

```mermaid
flowchart LR
    I["Input<br/>11 × 512×384"] --> E1["ResNet-18 stem<br/>64 × 256×192"]
    E1 --> E2["layer1<br/>64 × 128×96"]
    E2 --> E3["layer2<br/>128 × 64×48"]
    E3 --> E4["layer3<br/>256 × 32×24"]
    E4 --> E5["layer4<br/>512 × 16×12"]
    E5 --> D1["decoder<br/>256 × 32×24"]
    D1 --> D2["decoder<br/>128 × 64×48"]
    D2 --> D3["decoder<br/>64 × 128×96"]
    D3 --> D4["decoder<br/>32 × 256×192"]
    D4 --> D5["decoder + head<br/>1 × 512×384 logits"]
    E4 -. skip .-> D1
    E3 -. skip .-> D2
    E2 -. skip .-> D3
    E1 -. skip .-> D4
    classDef enc fill:#e7f7f1,stroke:#278267,color:#173e32;
    classDef dec fill:#eaf3ff,stroke:#3478b8,color:#15344d;
    class I,E1,E2,E3,E4,E5 enc;
    class D1,D2,D3,D4,D5 dec;
```

| Part | Parameters | Notes |
| --- | ---: | --- |
| ResNet-18 encoder | 11.2 M | pretrained on ImageNet; first layer adapted from 3 to 11 channels by reusing the RGB weights |
| U-Net decoder + head | 3.1 M | trained from scratch |
| **Total** | **14.35 M** | about 60× smaller than CatVTON (≈900 M), which stays frozen |

The encoder uses a learning rate of `1e-4` so its ImageNet features are not destroyed; the new decoder uses `3e-4`.

### Sleeve-aware supervision

Training targets combine the current clothing region with arm regions needed by the target garment. Sleeve coverage is estimated from parsing and pose, and a garment-dependent dilation margin allows room around the clothing. The result is clipped to the initial mask and excludes protected pixels.

For the final official-input loader, the implemented target is:

```text
U  = current_clothing ∪ garment_covered_arms
M* = (current_clothing ∪ dilate(U, garment_margin)) ∩ M0 ∩ complement(P)
```

`garment_margin` ranges from 5 to 25 full-resolution pixels and is derived from garment aspect ratio using training-set percentiles. `P` combines protected SCHP-LIP head/lower-body labels with DensePose hand parts 3 and 4. SCHP-LIP label 10 is treated as jumpsuit clothing in the official loader.

The same person gets a different target for different garments. That is what forces the network to read the garment inputs:

![Target ingredients: current clothing, arm pixels, protected region, AutoMasker mask](assets/target_parts.png)

*Ingredients for person `12360_00`: (1) current clothing `C_src`, always editable so the old top can be removed; (2) arm pixels; (3) protected region `P` (face, hair, hands, lower body); (4) AutoMasker `M0`.*

![Target for a sleeveless garment: no arm pixels, mask covers the torso only](assets/target_sleeveless.png)
![Target for a long-sleeve garment: whole visible arms included](assets/target_long.png)

*Sleeveless garment → no arm pixels needed, target = 0.65 of `M0`. Long-sleeve garment → the visible arms are needed, target = 0.78 of `M0`. Sleeve length is measured once per garment by walking down the arm of the VITON-HD model photo (checks at 0.25, 0.5, 0.75 and 1.0 of shoulder→wrist) and stored in [`configs/garment_sleeves_official.json`](configs/garment_sleeves_official.json).*

During training, 50% of samples pair the person with a **random garment** and rebuild the target for it. Without this, the network could score well by tracing the clothes the person already wears and ignoring the garment input.

The final training objective is **binary cross-entropy + Dice loss**. Boundary and leakage terms are implemented and were evaluated in earlier ablations, but their weights are both zero in the final run.

### Output constraints

```text
M = (sigmoid(logits) ≥ 0.5) × M0 × (1 − P)
```

For test export, probabilities are bilinearly resized to **1024 × 768 (height × width)** before thresholding. The exported mask is always contained in `M0` and cannot overlap `P`. Output PNGs use **255 = editable** and **0 = excluded from editing**.

## Results on official inputs

The final model was trained on **11,147 images**, selected using a **500-image validation split**, and evaluated against constructed sleeve-aware masks. Inputs use the supplied AutoMasker, SCHP-LIP, DensePose, and DWPose preprocessing. The best checkpoint is **epoch 12 of 20**.

| Metric | Initial mask M0 | BAM-Net | Interpretation |
| --- | ---: | ---: | --- |
| Dice ↑ | 0.8113 | **0.9645** | Overlap with the target mask |
| IoU ↑ | 0.6976 | **0.9372** | Intersection relative to union |
| Boundary F-score ↑ | 0.1835 | **0.8664** | Edge agreement within 3 evaluation pixels |
| Raw protected-region leakage ↓ | 7.90% | **1.49%** | Protected pixels marked editable before output gating |
| Mask area / M0 | 1.0000 | **0.6975** | Fraction of the initial editable region retained |

![Validation comparison generated from the saved evaluation JSON](assets/validation_metrics.png)

BAM-Net retains approximately **69.8%** of the initial mask area on this validation set. The nonzero leakage value measures the **raw prediction**; the final mask excludes protected pixels by construction.

These numbers measure agreement with automatically constructed targets. They do not establish improvements in generated image quality, body proportions, or human preference.

Source: [final evaluation JSON](outputs/eval/bamnet_hpc_final_20261128_01/results.json), [training log](outputs/training/slurm-474202.out), and [training configuration](checkpoints/bamnet_hpc_final_20261128_01/config.json).

### Does the garment change the mask?

In a separate check on **100 validation people**, each person was paired with a sleeveless garment and a long-sleeve garment. The predicted mask grew for the long-sleeve garment in **80%** of cases. Mean mask area rose from **0.697 to 0.775 of M0**, and mean swapped-garment Dice was **0.9687**. A larger mask is not necessary in every case because the person's existing clothing may already require those pixels to remain editable.

![Garment swap: the same person paired with sleeveless and long-sleeve garments](outputs/eval/bamnet_hpc_final_20261128_01/garment_swap.png)

### Earlier loss ablations

The following runs use the **earlier VITON-HD parsing/OpenPose input pipeline**. They are useful for comparing loss choices within that setup; their scores should not be directly ranked against the final official-input results above.

| Run | Boundary weight | Leakage weight | Dice | Boundary F-score |
| --- | ---: | ---: | ---: | ---: |
| [BCE + Dice + boundary + leakage](outputs/eval/bamnet_v1/results.json) | 1 | 1 | 0.9815 | 0.9065 |
| [Without boundary loss](outputs/eval/bamnet_r2_b0.0_l1.0/results.json) | 0 | 1 | 0.9832 | 0.9315 |
| [Without leakage loss](outputs/eval/bamnet_r3_b1.0_l0.0/results.json) | 1 | 0 | 0.9810 | 0.9015 |
| [BCE + Dice only](outputs/eval/bamnet_r4_b0.0_l0.0/results.json) | 0 | 0 | **0.9834** | **0.9340** |

The additional terms did not improve these runs, so the final configuration uses the simpler objective. The [whole-arm target ablation](outputs/eval/bamnet_no_sleeve/results.json) is also included. Its target differs from the sleeve-aware target, so its Dice is not a like-for-like measure of improvement. Proposed loss sweeps 5–7 were not run.

## Test-mask export

The exported set contains **2,032 paired** and **2,032 unpaired** masks, covering **4,064 unique person–garment pairs** from the official test split.

```text
outputs/bamnet_export_20261129_01/
├── bamnet_M/<person_id>__<garment_id>.png
├── test_eval_paired.txt
├── test_eval_unpaired.txt
├── check_sheet.png
└── summary.json
```

Each pair-list row is `person_id garment_id`, without file extensions. Each mask is a grayscale binary PNG, **768 pixels wide × 1024 pixels high**. All saved masks were checked for dimensions, binary encoding, containment within `M0`, and no overlap with `P`.

![Test export check: person, target garment, initial mask in red, BAM-Net mask in yellow](outputs/bamnet_export_20261129_01/check_sheet.png)

| Recorded export measurement | Value |
| --- | ---: |
| GPU | NVIDIA H200 NVL |
| Batch size | 16 |
| Model + probability resize | **3.27 ms/image** |
| Export loop including loading and PNG writes | **32.06 ms/image** |
| Peak PyTorch allocated GPU memory | **1,766 MiB** |

These are batch-averaged BAM-Net export measurements, not single-request latency or end-to-end CatVTON performance. File validation and the check-sheet step happen after the timed export loop. See the [export summary](outputs/bamnet_export_20261129_01/summary.json) and [export log](outputs/training/export-475460.out).

## Checkpoints and downloads

All lightweight experiment outputs and all individual test masks are committed here. Binary checkpoint bundles are available in [the v1.0.0 release](https://github.com/sanya28wd/PropVTON-BAMNet/releases/tag/v1.0.0):

| Asset | Contents |
| --- | --- |
| `bamnet-final-results.tar.gz` | Final `best.pt`, `last.pt`, configuration, evaluation images/JSON, and TensorBoard log |
| `bamnet-ablation-checkpoints.tar.gz` | Best and last checkpoints plus configs for all five earlier training runs |
| `bamnet-test-masks.tar.gz` | All 4,064 masks, pair lists, export summary, and check sheet |
| `SHA256SUMS` | Integrity checks for the release archives |

Download and unpack the final checkpoint from the repository root:

```bash
gh release download v1.0.0 --repo sanya28wd/PropVTON-BAMNet \
  --pattern 'bamnet-final-results.tar.gz' --pattern 'SHA256SUMS'
sha256sum --ignore-missing --check SHA256SUMS
tar -xzf bamnet-final-results.tar.gz
```

The checkpoint then lives at `checkpoints/bamnet_hpc_final_20261128_01/best.pt`. On macOS, use `shasum -a 256 -c SHA256SUMS` after downloading all listed archives, or compare the selected archive's hash directly.

## Setup

Clone the repository and create a Python **3.11** environment:

```bash
git clone https://github.com/sanya28wd/PropVTON-BAMNet.git
cd PropVTON-BAMNet
python3.11 -m venv .venv
source .venv/bin/activate
```

For the CUDA 12.1 environment used by the final H100/H200 run:

```bash
python -m pip install --retries 2 --timeout 30 -r requirements-cuda.txt
python -m pip check
```

For the original local development environment:

```bash
python -m pip install --retries 2 --timeout 30 -r requirements.txt
python -m pip check
```

Use one environment profile per virtual environment. The original local profile and final HPC profile use different PyTorch versions. The [recorded HPC package freeze](outputs/training/environment.freeze.txt) preserves the actual run environment; it includes a machine-local package path and is evidence rather than a portable install file. NVIDIA drivers and Python package availability must match the selected profile.

Final training, final evaluation, and mask export explicitly require CUDA. The earlier training/evaluation path also supports MPS and CPU. The scheduler files in [`hpc_sharanga/`](hpc_sharanga/) and cloud scripts in [`person2_cloud/`](person2_cloud/) preserve the original deployment workflow and contain machine-specific paths; adapt those before use. The preprocessing scripts also depend on external CatVTON/Detectron2 sources and their model weights.

## Data and preprocessing

Obtain VITON-HD from its official project and arrange the images locally. The original dataset, external pretrained models, and multi-gigabyte training-input transport archives are not redistributed in this repository. Saved experiment figures and derived output masks are included.

```text
data/
├── VITON-HD/
│   ├── train/{image,cloth,cloth-mask}/
│   ├── test/{image,cloth,cloth-mask}/
│   └── test_pairs.txt
└── derived/
    ├── train/
    │   ├── automasker_M0/<id>.png
    │   ├── schp/lip/<id>.png
    │   ├── densepose/<id>.png
    │   ├── dwpose/<id>.json
    │   ├── skeleton/<id>.png
    │   └── protected_P/<id>.png
    └── test/  # same folders as train
```

Official maps are full-resolution grayscale PNGs: `M0` and `P` use 0/255, SCHP-LIP uses raw labels 0–19, and DensePose uses raw part labels 0–24. Skeletons are RGB images. DWPose JSON must match the supplied COCO-17 `body` layout and image-coordinate metadata. The loader preserves the handoff's raw pose scores and applies a raw-score threshold of 0.2.

The supplied preprocessing was audited across **13,679 images** (11,647 official training images and 2,032 test images). Audit evidence is saved in [`outputs/person2_person3_audit/`](outputs/person2_person3_audit/). Protected masks were constructed locally from the supplied SCHP-LIP and DensePose maps because the corresponding handoff folders were empty.

The committed [`splits/train.txt`](splits/train.txt) and [`splits/val.txt`](splits/val.txt) preserve the 11,147/500 split, selected with seed 42. This is an image-ID split: VITON-HD does not provide person identities for enforcing separation by person. Do not regenerate the split when reproducing the reported results.

If you have the original three handoff archives, place `PropVTON_Shared_Handoff.zip`, `derived_train.zip`, and `derived_test.zip` in `person2_person3 outputs/`, then run:

```bash
python -m scripts.prepare_final_inputs
```

That command materializes supplied maps/poses, constructs `protected_P`, and measures sleeve metadata. It checks existing files and refuses conflicting contents. It requires the original archives; it does not download or generate the missing upstream preprocessing models. Earlier ablations additionally require VITON-HD's `image-parse-v3`, `openpose_img`, and `openpose_json` folders.

## Reproduce the final run

Run commands from the repository root after installing dependencies and arranging the data. To inspect the saved earlier ablation numbers without training:

```bash
python -m scripts.run_tuning --summary
```

To evaluate the released final checkpoint:

```bash
python -m scripts.evaluate_final \
  --run-name bamnet_hpc_final_20261128_01 \
  --num-workers 7 --num-swap 100 --seed 0
```

To train a new final-model run:

```bash
python train_final.py --run-name bamnet_official_reproduction \
  --epochs 20 --batch-size 8 --lr 0.0003 --encoder-lr 0.0001 \
  --lambda-boundary 0 --lambda-leak 0 --num-workers 7
```

Training uses AdamW with weight decay `1e-4`, a cosine learning-rate schedule, CUDA mixed precision, an ImageNet-pretrained ResNet-18 encoder, and random target-garment pairing for 50% of training samples. A new training run needs access to the pretrained encoder weights. The training entry point does not fix all random seeds, so retraining is not guaranteed to reproduce the saved scores exactly. It refuses an existing final-training run directory.

To regenerate test masks into a new output directory:

```bash
python -m scripts.export_masks \
  --run-name bamnet_hpc_final_20261128_01 \
  --out outputs/bamnet_export_reproduction --num-workers 3
```

## Repository guide

| Location | Purpose |
| --- | --- |
| [`bamnet/official_dataset.py`](bamnet/official_dataset.py) | Final official-input loader, protected regions, pose conversion, and target construction |
| [`bamnet/dataset.py`](bamnet/dataset.py) · [`bamnet/masks.py`](bamnet/masks.py) | Original dataset connector and reusable mask geometry |
| [`bamnet/losses.py`](bamnet/losses.py) | BCE, Dice, boundary, and leakage objectives |
| [`train.py`](train.py) · [`train_final.py`](train_final.py) | Shared training loop and final official-input entry point |
| [`scripts/evaluate_final.py`](scripts/evaluate_final.py) | Official validation metrics and garment-swap checks |
| [`scripts/export_masks.py`](scripts/export_masks.py) | Full-resolution paired/unpaired masks and export checks |
| [`configs/`](configs/) · [`splits/`](splits/) | Aspect statistics, sleeve metadata, and fixed image-ID splits |
| [`outputs/`](outputs/) | Final/ablation results, masks, visual checks, audits, and run evidence |
| [`logs/`](logs/) · [`logs_tuning.txt`](logs_tuning.txt) | Recorded TensorBoard and earlier training logs |
| [`checkpoints/`](checkpoints/) | Saved run settings; binary weights are in Releases |
| [`hpc_sharanga/`](hpc_sharanga/) · [`person2_cloud/`](person2_cloud/) | Original HPC and preprocessing/cloud deployment scripts |


## CatVTON results: Experiment A vs B (433 test pairs)

Frozen CatVTON was run overnight on the BITS HPC (two A100 GPUs) on **433 unpaired VITON-HD test pairs**, once with AutoMasker's `M0` (**A**) and once with BAM-Net's mask (**B**).
- **Identical settings for A and B:** `mix-48k-1024` attention, SD-1.5 inpainting base, bf16, 50 DDIM steps, guidance 2.5, seed 42, 1024×768.
- **Same paste-back for both:** `output = M·generated + (1 − M)·person`.
- **Scoring:** PNPE, the average % change in seven body-proportion ratios (DWPose keypoints), comparing each output with the original photo. **Lower = proportions better preserved.**

| | A: AutoMasker `M0` | B: BAM-Net mask |
| --- | ---: | ---: |
| Mean PNPE ± std | 4.69 ± 3.02 | **4.24 ± 2.35** |
| Median PNPE | 3.88 | 3.90 |
| Pairs with the lower PNPE | 192 | **241** |

A paired Wilcoxon signed-rank test gives **p = 0.004** (two-sided). The gain is largest where BAM-Net changes the mask most:

| New garment's sleeve label | Pairs | PNPE A | PNPE B | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: |
| sleeveless | 87 | 5.26 | **4.38** | 0.022 |
| short | 87 | 3.98 | **3.48** | 0.048 |
| elbow | 85 | 4.67 | 4.22 | 0.20 |
| three-quarter | 86 | 4.82 | 4.67 | 0.78 |
| long | 88 | 4.70 | 4.44 | 0.47 |

![CatVTON A vs B: person, garment, both masks, both outputs with PNPE](assets/catvton_ab_examples.png)

*Rows 1–2: with `M0`, CatVTON redraws the arms and shoulders and the pose drifts; with BAM-Net's mask they are kept. Row 3: the pose is kept, but the old black sleeves remain, because this T-shirt is labelled sleeveless and the mask leaves the arms out.*

What this does and does not show:
- **Proportions:** B reduces proportion change significantly. The medians are nearly equal, so the gain comes mainly from fewer large failures.
- **Garment quality is not measured yet** (SSIM, LPIPS, FID, CLIP). Tight masks can leave parts of the old garment when the sleeve label is wrong.
- **PNPE implementation:** this is our own version of the plan's definition ([`eval_pnpe.py`](outputs/catvton_ab_20261130/scripts/eval_pnpe.py)). On the team's pilot pair it gives A 3.01 / B 2.12, against the pilot's 3.23 / 2.28.
- **Experiment C (pose-guided sampling) was not run.** The CatVTON package's AutoMasker import failed to compile on the cluster; it is now patched, but no GPU was free afterwards.

Per-pair scores, the summary, the pair list and the scripts are in [`outputs/catvton_ab_20261130/`](outputs/catvton_ab_20261130/). All 866 output images are in the release asset `propvton-expAB-results-20261130.zip`.

The team's earlier **4-pair pilot** (A lower on 2 pairs, B on 1, 1 tie; C on 1 pair) is kept in [`assets/catvton_pilot_a.png`](assets/catvton_pilot_a.png) and [`assets/catvton_pilot_b.png`](assets/catvton_pilot_b.png). Four pairs could not separate the two settings; the 433-pair run above replaces it.

## Project status

| Component | State |
| --- | --- |
| BAM-Net final training on official inputs | Complete |
| Mask evaluation, earlier loss ablations, and diagnostics | Complete |
| Paired/unpaired test-mask export and integrity checks | Complete — 4,064 masks |
| BAM-Net export timing and peak allocated GPU memory | Recorded |
| CatVTON baseline vs BAM-Net mask experiments (A vs B) | Complete on 433 test pairs: PNPE 4.69 → 4.24, Wilcoxon p = 0.004 |
| Image paste-back | Complete (same paste-back for A and B) |
| Downstream image-quality evaluation (SSIM, LPIPS, FID, CLIP) | Pending |
| ViTPose/SIPS pose-guided sampling, correction schedule, and ρ sweep | Pending; outside this completed component |
| PNPE and paired statistical comparison for A vs B | Complete (433 pairs) |
| Experiment C (pose-guided sampling) | Not run: pipeline patched for the cluster, GPU time pending |

Parsing, pose, and sleeve estimates can be wrong, and target-mask errors affect reported overlap scores. A known example: the sleeve check's first point is halfway down the upper arm, and many short sleeves end before it, so a sizeable share of the 3,421 garments stored as sleeveless (0.0) are actually short-sleeved. For those, the target omits a small upper-arm strip, partly covered by the dilation margin. An extra check point near the shoulder would fix this. Garment-quality metrics and Experiment C are still needed before broader claims. The repository preserves completed evidence without presenting planned stages as measured results.

## Acknowledgements

This work builds on [VITON-HD](https://github.com/shadow2496/VITON-HD), [CatVTON](https://github.com/Zheng-Chong/CatVTON), [SCHP](https://github.com/GoGoDuck912/Self-Correction-Human-Parsing), [DensePose / Detectron2](https://github.com/facebookresearch/detectron2), [DWPose](https://github.com/IDEA-Research/DWPose), and [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch). The PropVTON team supplied the preprocessing handoffs used for the final BAM-Net run. Upstream datasets, models, and code retain their respective terms.
