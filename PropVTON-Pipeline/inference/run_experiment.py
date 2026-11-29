#!/usr/bin/env python3
"""Reliable PropVTON Experiment A/B/C inference runner (Person 2).

Original CatVTON + AutoMasker M0 (A) / BAM-Net M* (B) / BAM-Net M* + PGS (C).

Features:
  - explicit, reproducible settings (resolution, steps, guidance, seed, scheduler
    [from checkpoint], precision, device, batch_size=1, VAE, CatVTON attention),
  - correct person/garment pairing from `*_pairs.txt` (no cross-pairing),
  - mask dimension + polarity validation (`models.mask_adapter`),
  - **paste-back** `output = mask*generated + (1-mask)*person` (A & B & C),
  - one-sample smoke first, then small batch (CLI `--num-pairs`),
  - **resume** interrupted runs (`--resume`; skips pairs whose output+metadata exist),
  - **failure recording** (`failures.jsonl`, `results.jsonl`; failed pairs NOT silently skipped),
  - per-pair metadata (ids, mask source, seed, inference settings, runtime, output, failure),
  - saves original person, garment, AutoMasker M0, BAM-Net M* (if any), output.

Experiment C requires PGS + ViTPose + seven SIPS ratios; it raises clearly if
those Person-1/3 deliverables are absent. Nothing is fabricated.

Example (Experiment A, real, CPU, full res):
  python inference/run_experiment.py --experiment A --config configs/experiment_a.yaml \
      --device cpu --precision fp32 --num-inference-steps 50 --guidance-scale 2.5 \
      --seed 42 --num-pairs 1 --output-dir outputs/A
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.catvton_loader import CatVTONSettings, load_catvton_pipeline, make_generator  # noqa: E402
from inference.catvton_masked import run_pair  # noqa: E402
from inference.config_loader import load_config  # noqa: E402

# ---------------------------------------------------------------------------

@dataclass
class PairResult:
    person_id: str
    garment_id: str
    experiment: str
    mask_source: str
    mask_path: str | None
    seed: int
    num_inference_steps: int
    guidance_scale: float
    height: int
    width: int
    precision: str
    device: str
    rho: float | None
    runtime_seconds: float
    output_path: str | None
    paste_back_protected_identical: bool | None
    original_person_path: str | None
    garment_path: str | None
    automasker_mask_path: str | None
    bamnet_mask_path: str | None
    failed: bool
    error: str | None = None
    extra: dict = field(default_factory=dict)


def _stem(name: str) -> str:
    return Path(name).stem


def read_pairs(pairs_file: Path) -> list[tuple[str, str]]:
    """Parse `<person> <garment>` per line; verify pairing; keep order; reject dupes/malformed."""
    if not pairs_file.is_file():
        raise FileNotFoundError(f"pairs file not found: {pairs_file}")
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for ln, raw in enumerate(pairs_file.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"{pairs_file}:{ln}: expected exactly 2 columns '<person> <garment>', got {raw!r}")
        person_id, garment_id = _stem(parts[0]), _stem(parts[1])
        if not person_id or not garment_id:
            raise ValueError(f"{pairs_file}:{ln}: empty id")
        key = (person_id, garment_id)
        if key in seen:
            raise ValueError(f"{pairs_file}:{ln}: duplicate pair {key}")
        seen.add(key)
        pairs.append(key)
    return pairs


def _find_image(root: Path, split: str, kind: str, stem: str) -> Path:
    """Find `<stem>.jpg` (VITON-HD) under data/VTON-HD/<split>/<kind>. Verify exists."""
    base = root / split / kind
    for ext in (".jpg", ".jpeg", ".png"):
        cand = base / f"{stem}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"image not found for id {stem!r} under {base}")


# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config) if args.config else {}
    exp = args.experiment.upper()
    mask_source = args.mask_source or {"A": "automasker", "B": "bamnet", "C": "bamnet"}[exp]
    if exp == "C" and not args.mask_source:
        mask_source = cfg.get("mask_source", "bamnet")

    # explicit CLI values override config; otherwise use config; otherwise built-in defaults.
    res = cfg.get("resolution", {})
    cat = cfg.get("catvton", {})
    rt = cfg.get("runtime", {})
    device = args.device if args.device is not None else rt.get("device", "cpu")
    precision = args.precision if args.precision is not None else rt.get("precision", "fp32")
    height = args.height if args.height is not None else int(res.get("height", 1024))
    width = args.width if args.width is not None else int(res.get("width", 768))
    num_inference_steps = args.num_inference_steps if args.num_inference_steps is not None else int(cat.get("num_inference_steps", 50))
    guidance_scale = args.guidance_scale if args.guidance_scale is not None else float(cat.get("guidance_scale", 2.5))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))

    split = args.split or cfg.get("dataset", {}).get("split", "test")
    dataset_root = Path(args.dataset_root or cfg.get("dataset", {}).get("root", "data/VTON-HD"))
    if not dataset_root.is_absolute():
        dataset_root = PROJECT_ROOT / dataset_root
    derived_root = Path(args.derived_root or cfg.get("masks", {}).get("derived_root", "data/derived"))
    if not derived_root.is_absolute():
        derived_root = PROJECT_ROOT / derived_root
    automasker_directory = cfg.get("masks", {}).get("automasker_directory", "automasker_M0")
    bamnet_directory = cfg.get("masks", {}).get("bamnet_directory", "bamnet_M")

    pairs_file = Path(args.pairs_file) if args.pairs_file else (
        dataset_root / ("test_pairs.txt" if split == "test" else "train_pairs.txt"))
    if not pairs_file.is_absolute():
        pairs_file = PROJECT_ROOT / pairs_file
    all_pairs = read_pairs(pairs_file)

    # ---- verify pairing + that referenced assets exist BEFORE loading model ----
    checks = []
    for person_id, garment_id in all_pairs[: max(args.num_pairs, 1)]:
        person_path = _find_image(dataset_root, split, "image", person_id)
        garment_path = _find_image(dataset_root, split, "cloth", garment_id)
        mask0_path = derived_root / split / automasker_directory / f"{person_id}.png"
        checks.append((person_id, garment_id, person_path, garment_path, mask0_path))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- build explicit CatVTON settings ----
    ckpt_root = PROJECT_ROOT / "checkpoints"
    settings = CatVTONSettings(
        base_ckpt=args.base_ckpt or str(ckpt_root / "SD15-inpainting"),
        attn_ckpt=args.attn_ckpt or str(ckpt_root / "CatVTON"),
        vae_ckpt=args.vae_ckpt or str(ckpt_root / "sd-vae-ft-mse"),
        precision=precision, device=device, height=height, width=width,
        num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, seed=seed,
    )

    # ---- build PGS runtime for C ----
    pgs_runtime = None
    rho = None
    if exp == "C":
        from inference.pgs_factory import build_pgs_runtime
        pgs_cfg = copy.deepcopy(cfg.get("pgs", {}))
        pgs_cfg["enabled"] = True
        # allow CLI override of vitpose checkpoint + sips file
        if args.vitpose_checkpoint:
            pgs_cfg.setdefault("vitpose", {})["checkpoint"] = args.vitpose_checkpoint
        if args.sips_file:
            pgs_cfg.setdefault("sips", {})["definitions_file"] = args.sips_file
        rho = args.rho if args.rho is not None else pgs_cfg.get("correction_strength", pgs_cfg.get("rho", 0.01))
        pgs_runtime = build_pgs_runtime(pgs_cfg, device=str(settings.device),
                                        rho_override=args.rho,
                                        expected_image_hw=(height, width))

    # ---- load model once ----
    import torch
    t_load0 = time.time()
    pipe = load_catvton_pipeline(settings)
    model_load_seconds = time.time() - t_load0
    actual_device = str(pipe.device)

    from PIL import Image

    results: list[PairResult] = []
    failures: list[dict] = []
    results_path = output_dir / "results.jsonl"
    failures_path = output_dir / "failures.jsonl"
    pairs_to_run = all_pairs[: args.num_pairs]

    for person_id, garment_id in pairs_to_run:
        out_name = f"{person_id}__{garment_id}.png"
        out_path = output_dir / exp / out_name
        meta_path = output_dir / exp / f"{person_id}__{garment_id}.json"
        if args.resume and out_path.is_file() and meta_path.is_file():
            try:
                prev = json.loads(meta_path.read_text())
                if not prev.get("failed", True):
                    results.append(PairResult(**{k: prev[k] for k in PairResult.__dataclass_fields__ if k in prev}))
                    continue
            except Exception:
                pass  # re-run on corrupt metadata

        t0 = time.time()
        record = PairResult(
            person_id=person_id, garment_id=garment_id, experiment=exp, mask_source=mask_source,
            mask_path=None, seed=seed, num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
            height=height, width=width, precision=precision, device=actual_device, rho=rho,
            runtime_seconds=0.0, output_path=None, paste_back_protected_identical=None,
            original_person_path=None, garment_path=None, automasker_mask_path=None, bamnet_mask_path=None,
            failed=False,
        )
        try:
            person_path = _find_image(dataset_root, split, "image", person_id)
            garment_path = _find_image(dataset_root, split, "cloth", garment_id)
            person_image = Image.open(person_path).convert("RGB")
            garment_image = Image.open(garment_path).convert("RGB")
            # verify person/garment pairing (stem match against pairs file is by construction)
            record.original_person_path = str(person_path)
            record.garment_path = str(garment_path)

            # mask source paths for provenance
            m0_path = derived_root / split / automasker_directory / f"{person_id}.png"
            if m0_path.is_file():
                record.automasker_mask_path = str(m0_path)
            mstar_path = derived_root / split / bamnet_directory / f"{person_id}__{garment_id}.png"
            if mstar_path.is_file():
                record.bamnet_mask_path = str(mstar_path)

            # per-pair deterministic seed (same base seed; documented). seed global + generator.
            pair_seed = seed
            torch.manual_seed(pair_seed)
            generator = make_generator(pair_seed, pipe.device)

            kwargs = dict(
                num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
                height=height, width=width, generator=generator,
            )
            if pgs_runtime is not None:
                kwargs["pgs_runtime"] = pgs_runtime

            images, provenance = run_pair(
                pipe=pipe, person_image=person_image, garment_image=garment_image,
                derived_root=derived_root, split=split, person_id=person_id, garment_id=garment_id,
                mask_source=mask_source, expected_hw=(height, width), device=actual_device,
                automasker_directory=automasker_directory, bamnet_directory=bamnet_directory,
                output_width=width, output_height=height, paste_back_enabled=not args.no_paste_back,
                **kwargs,
            )
            record.mask_source = provenance["mask_source"]
            record.mask_path = provenance["mask_path"]
            pb = provenance.get("paste_back") or {}
            record.paste_back_protected_identical = pb.get("protected_pixels_identical")

            out_path.parent.mkdir(parents=True, exist_ok=True)
            images[0].save(out_path)
            record.output_path = str(out_path)

            # save artifacts (original person, garment, masks, generated) for comparison
            art_dir = output_dir / "artifacts" / exp
            art_dir.mkdir(parents=True, exist_ok=True)
            person_image.save(art_dir / f"{person_id}__{garment_id}__person.png")
            garment_image.save(art_dir / f"{person_id}__{garment_id}__garment.png")
            if m0_path.is_file():
                Image.open(m0_path).convert("L").save(art_dir / f"{person_id}__{garment_id}__automasker_M0.png")
            if mstar_path.is_file():
                Image.open(mstar_path).convert("L").save(art_dir / f"{person_id}__{garment_id}__bamnet_M.png")

            record.runtime_seconds = round(time.time() - t0, 3)
            meta = asdict(record)
            meta["mask_polarity"] = "editable_white"
            meta["paste_back"] = pb
            meta["scheduler"] = pipe.noise_scheduler.__class__.__name__
            meta["vae"] = settings.vae_ckpt
            meta["catvton_attention"] = settings.attn_ckpt + "/" + settings.attn_ckpt_version + "-48k-1024/attention"
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(meta, indent=2))
        except Exception as exc:  # record failed pair; do NOT silently skip
            record.failed = True
            record.error = f"{type(exc).__name__}: {exc}"
            record.runtime_seconds = round(time.time() - t0, 3)
            record.output_path = None
            meta = asdict(record)
            meta["traceback"] = traceback.format_exc()
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(meta, indent=2))
            failures.append(meta)
        results.append(record)

    # ---- write logs ----
    with results_path.open("w") as fh:
        for r in results:
            fh.write(json.dumps(asdict(r)) + "\n")
    with failures_path.open("w") as fh:
        for f in failures:
            fh.write(json.dumps(f) + "\n")

    summary = {
        "experiment": exp, "mask_source": mask_source, "num_pairs": len(pairs_to_run),
        "succeeded": sum(1 for r in results if not r.failed), "failed": sum(1 for r in results if r.failed),
        "model_load_seconds": round(model_load_seconds, 3),
        "device": actual_device, "precision": precision, "seed": seed,
        "num_inference_steps": num_inference_steps, "guidance_scale": guidance_scale,
        "height": height, "width": width, "rho": rho,
        "scheduler": pipe.noise_scheduler.__class__.__name__,
        "vae": settings.vae_ckpt, "paste_back": not args.no_paste_back,
        "results_path": str(results_path), "failures_path": str(failures_path),
        "output_dir": str(output_dir),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PropVTON Experiment A/B/C runner (Person 2)")
    p.add_argument("--experiment", required=True, choices=["A", "B", "C", "a", "b", "c"])
    p.add_argument("--config", default=None)
    p.add_argument("--mask-source", default=None, choices=["automasker", "bamnet", "auto"])
    p.add_argument("--split", default=None, choices=["train", "test", "val"])
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--derived-root", default=None)
    p.add_argument("--pairs-file", default=None)
    p.add_argument("--output-dir", default="outputs/experiment")
    p.add_argument("--num-pairs", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-paste-back", action="store_true")
    # explicit inference settings
    p.add_argument("--device", default=None, help="cpu | mps | cuda | auto")
    p.add_argument("--precision", default=None, choices=["fp32", "fp16", "bf16"])
    p.add_argument("--num-inference-steps", type=int, default=None)
    p.add_argument("--guidance-scale", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    # checkpoints
    p.add_argument("--base-ckpt", default=None)
    p.add_argument("--attn-ckpt", default=None)
    p.add_argument("--vae-ckpt", default=None)
    # PGS (C)
    p.add_argument("--rho", type=float, default=None, help="ρ = pgs.correction_strength; 0 = no-correction baseline")
    p.add_argument("--vitpose-checkpoint", default=None)
    p.add_argument("--sips-file", default=None)
    return p


def main(argv=None) -> int:
    args = build_argparser().parse_args(argv)
    args.experiment = args.experiment.upper()
    summary = run(args)
    print(json.dumps(summary, indent=2))
    # nonzero exit if any pair failed, but logs are still written
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
