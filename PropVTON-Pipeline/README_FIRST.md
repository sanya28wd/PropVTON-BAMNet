# README_FIRST — PropVTON Handover Package

Welcome, Person 3. This ZIP is the **final handover** of the PropVTON project
(Proportion-Preserving Virtual Try-On with a frozen CatVTON diffusion backbone).

## What this package is

A clean transfer of the project so you can do **result analysis, comparisons,
documentation and the final report** — **not** more inference.

**Experiment status (verified):**
- **A** (AutoMasker + frozen CatVTON): **4/4 pairs complete**
- **B** (BAM-Net + frozen CatVTON): **4/4 pairs complete**
- **C** (BAM-Net + PGS + frozen CatVTON): **1/4 complete** — officially stopped after
  the first pair due to memory constraints. **Do not attempt pairs 2–4.**

## Start here

1. Read **`PROPVTON_HANDOVER.md`** in full — it has the architecture, configs,
   verified results, the C memory issue, limitations, and your task list.
2. Look at the outputs:
   - `outputs/experiment_a/` (4 pairs), `outputs/experiment_b/` (4 pairs),
     `outputs/experiment_c/` (1 pair + logs).
3. Use `scripts/make_comparison_grid.py` to build side-by-side figures.

## Your first tasks (summary; full list in handover §13)

- Compare **A vs B** on all four identical pairs.
- Compare **C vs A/B** on the **one** available pair only.
- Build qualitative side-by-side figures; analyse alignment, shoulders, waist,
  hips, and original-pixel preservation.
- Document AutoMasker vs BAM-Net mask differences and PGS contribution/limits.
- Include the **ViTPose proxy** measurement with a clear warning it is **NOT official
  PNPE**; state that official PNPE needs **DWPose** with identical preprocessing.
- Disclose unequal sample sizes (A/B = 4, C = 1); make **no** significance or
  generalization claims.

## Important

- **Large weights and the dataset are NOT in this ZIP** (too large). Exact paths and
  download instructions are in `PROPVTON_HANDOVER.md` §7–§8.
- **Do not** run more inference, modify A/B/C outputs, change PGS/configs/thresholds,
  or fabricate results.