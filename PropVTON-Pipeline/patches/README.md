# CatVTON modifications (required for Experiments A, B and C)

PropVTON uses CatVTON (`github.com/pzc163/Comfyui-CatVTON`, pinned upstream commit
`6ffd4a491c4cfb8923f4dece7844b68f5c392a72`) as a frozen backbone, with a few
modifications. `comfyui-catvton-propvton.patch` records **all** of them as a
standard git patch against that upstream commit.

In this repository CatVTON is **vendored** (`catvtoncode/Comfyui-CatVTON/` is committed
as plain files), and the vendored copy **already includes the patch**. The patch file is
kept so the changes are reviewable and can be reapplied to a fresh upstream checkout.

## Verify after cloning

```bash
git clone https://github.com/sanya28wd/PropVTON-BAMNet.git
cd PropVTON-BAMNet/PropVTON-Pipeline
bash scripts/setup_catvton_patch.sh --check
# expected: "OK: PropVTON CatVTON modifications are present. Nothing to do."
```

The script detects whether CatVTON is vendored or a git submodule. It does nothing
if the modifications are already present, and runs `git apply --check` before
changing anything. It never resets, cleans or overwrites files. If CatVTON was
replaced with a pristine upstream copy, run it without `--check` to apply the patch.

## What the patch contains (20 files)

| Area | Files | Purpose |
|------|-------|---------|
| PGS hook | `model/pipeline.py` | `pgs_runtime=` argument, `set_reference()` on the original person, x0 preview + latent correction at the configured DDIM indices, local `vae_ckpt=`, frozen UNet/VAE, `resolve_device`, TF32 only on CUDA |
| Loader / device | `__init__.py`, `utils.py`, `model/attn_processor.py`, `model/cloth_masker.py`, `model/DensePose/__init__.py` | import fixes when loaded from PropVTON, CPU/MPS support |
| SCHP (AutoMasker) | `model/SCHP/**` (11 files) | CPU-compatible InPlaceABN replacement and import fixes |
| AutoMasker tools (new) | `tools/automasker_batch.py`, `tools/densepose_cpu_worker.py`, `tools/AUTOMASKER_SETUP.md` | batch generation of Experiment A's `automasker_M0` masks |

Without these changes, `CatVTONPipeline(..., vae_ckpt=...)` raises `TypeError`, so A,
B and C all fail to load. Worse, if only that were fixed, the upstream `__call__`
swallows `pgs_runtime` through `**kwargs`, so Experiment C would silently run
without PGS.

## Verification performed

- On a clean clone of upstream `6ffd4a4`, `git apply --check` passed and the patch
  applied. All 20 resulting files are byte-identical to the CatVTON tree that
  produced the project's A/B/C outputs.
- The vendored `catvtoncode/Comfyui-CatVTON/` in this repository is byte-identical
  to that patched tree for all 20 files, and `git apply --reverse --check` passes.
