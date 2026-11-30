# PropVTON: Experiment A vs B results (433 test pairs)

Run on 30 Nov 2026, BITS HPC, two NVIDIA A100 GPUs. Prepared by Person 1 for Person 3's analysis.

## What was run

Frozen CatVTON on **433 unpaired VITON-HD test pairs**, twice per pair:

| Exp | Mask given to CatVTON |
|---|---|
| **A** | AutoMasker `M0` (baseline) |
| **B** | BAM-Net refined mask `bamnet_M` |

Everything else was identical for A and B:
- **Model:** CatVTON `mix-48k-1024` attention on the SD-1.5 inpainting base, `sd-vae-ft-mse` VAE, bf16.
- **Sampling:** 50 DDIM steps, guidance 2.5, eta 1.0, seed 42, 1024×768.
- **Paste-back:** `output = M · generated + (1 − M) · original_person`, using that experiment's own mask.

**Pair selection:** the first 433 pairs of `scripts/eval_pairs_ordered.txt`. That list starts with the 4 pilot pairs, then cycles through the garment's sleeve type (sleeveless, short, elbow, three-quarter, long), so every type has about 87 pairs.

**Exp C (PGS) was not run.** Its first batches failed: the CatVTON package imports AutoMasker, whose SCHP CUDA extension can't compile with the cluster's GCC. That was fixed by making the import optional, but no GPU was free again before the presentation.

## Folders

| Path | What |
|---|---|
| `images/A/final/<person>__<garment>.png` | Exp A outputs, after paste-back (433) |
| `images/B/final/<person>__<garment>.png` | Exp B outputs, after paste-back (433) |
| `images/timing_shard*.jsonl` | Seconds per image and mask area, per output |
| `pairs_done.txt` | The 433 pairs, `person_id garment_id`, in run order |
| `pnpe_per_pair.csv` | PNPE for A and B per pair, plus the garment's sleeve label |
| `pnpe_summary.json` | Means, std, medians, Wilcoxon tests, per-sleeve breakdown |
| `figures/` | Example grids: person, garment, both masks, both outputs |
| `scripts/` | Generation, PNPE scoring and job scripts. Cluster paths are placeholders. |

Person, garment and `M0` images are not included: they are in the VITON-HD test set and the shared preprocessing. The BAM-Net masks are in Person 1's earlier hand-off (`bamnet_M/`).

## PNPE as computed here

This is our own implementation of the plan's definition (`scripts/eval_pnpe.py`), not Person 3's official script.

1. **Keypoints:** DWPose-l (RTMW-dw-x-l via `rtmlib`, ONNX, CPU), run on the original person photo and on each output, with the same preprocessing. It uses the COCO-17 body keypoints of the most confident person.
2. **SIPS, 7 ratios:**
   - shoulder width, hip width, left and right upper arm, left and right forearm, each ÷ torso height. Torso height is the distance from the shoulder midpoint to the hip midpoint.
   - shoulder width ÷ hip width.
3. **Valid ratio:** every keypoint it uses has a score ≥ 0.3 in both images.
4. **PNPE:** the confidence-weighted mean of `100 · |r_out − r_src| / r_src` over the valid ratios. The weight is the minimum keypoint score in either image.
5. **Evaluable pair:** at least 4 valid ratios. All 433 pairs had all 7 ratios valid for both A and B.

**Check against the team's pilot,** pair `05006_00__11001_00`: here A 3.01 and B 2.12; the team's pilot gave A 3.23 and B 2.28.

## Results

| | A (M0) | B (BAM-Net) |
|---|---|---|
| Mean PNPE ± std | 4.69 ± 3.02 | **4.24 ± 2.35** |
| Median PNPE | 3.88 | 3.90 |

- **Pairs where B is lower:** 241 of 433 (A is lower in 192).
- **Mean difference (B − A):** −0.45.
- **Wilcoxon signed-rank test, B vs A:** two-sided p = 0.0038; one-sided (B < A) p = 0.0019.

| Garment sleeve label | Pairs | A mean | B mean | B lower | Wilcoxon p |
|---|---|---|---|---|---|
| sleeveless | 87 | 5.26 | 4.38 | 53 | 0.022 |
| short | 87 | 3.98 | 3.48 | 53 | 0.048 |
| elbow | 85 | 4.67 | 4.22 | 45 | 0.20 |
| three-quarter | 86 | 4.82 | 4.67 | 43 | 0.78 |
| long | 88 | 4.70 | 4.44 | 47 | 0.47 |

How to read this:
- **Where B helps:** B reduces proportion change, most for sleeveless and short-sleeve garments. Those are the cases where BAM-Net keeps the arms out of the mask. For long sleeves both masks include the arms.
- **How B helps:** the medians are almost equal, so B mainly avoids large failures (lower std, fewer high-PNPE pairs).

## Known limitations (please check in your analysis)

1. **Garment quality was not measured.** SSIM, LPIPS, FID and CLIP still need computing. The images are here for that.
2. **Tight masks can leave the old garment.** Example: pair `13109_00__13383_00` keeps the old black sleeves. The sleeve-length labels in `garment_sleeves_official.json` put some short-sleeve T-shirts under "sleeveless", and for those garments the mask leaves out the arms.
3. **One seed only.** These are paired outputs; no repeats across seeds.
4. **Different stack from Sharon's runner.** A/B used CatVTON in bf16. Sharon's runner uses fp32, so pixel values differ slightly from her pilot outputs.
