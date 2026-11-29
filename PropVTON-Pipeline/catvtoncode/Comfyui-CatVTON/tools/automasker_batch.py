#!/usr/bin/env python3
"""Standalone CatVTON AutoMasker batch export (no ComfyUI runtime required)."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from models.device import resolve_device


OUTPUTS = (
    ("automasker_M0", "mask"),
    ("schp/lip", "schp_lip"),
    ("schp/atr", "schp_atr"),
    ("densepose", "densepose"),
)
SCHP_MAX_IDS = {"schp_lip": 19, "schp_atr": 17}


def output_paths(destination: Path, relative_path: Path) -> dict[str, Path]:
    png_path = relative_path.with_suffix(".png")
    return {key: destination / folder / png_path for folder, key in OUTPUTS}


def _indexed_pixels(image: Image.Image, key: str, expected_size: tuple[int, int]) -> np.ndarray:
    """Read label IDs from image storage without palette-to-grayscale conversion."""
    width, height = expected_size
    if image.size != expected_size:
        raise ValueError(f"{key}: image size {image.size} does not match input {expected_size}")
    if image.mode not in {"P", "L", "I", "I;16", "I;16B", "I;16L"}:
        raise ValueError(f"{key}: unsupported label image mode {image.mode!r}; expected indexed/integer pixels")

    # For mode P, np.asarray returns the stored palette indices, not palette colors.
    pixels = np.asarray(image)
    if pixels.shape != (height, width) or not np.issubdtype(pixels.dtype, np.integer):
        raise ValueError(f"{key}: expected a 2D integer label array, got {pixels.shape} {pixels.dtype}")
    return pixels


def serialize_output(image: Image.Image, key: str, expected_size: tuple[int, int]) -> Image.Image:
    """Validate and encode one AutoMasker result as an 8-bit grayscale PNG image."""
    pixels = _indexed_pixels(image, key, expected_size)
    if key == "mask":
        values = set(np.unique(pixels).tolist())
        if not values.issubset({0, 1, 255}):
            raise ValueError(f"{key}: expected binary values in {{0,1,255}}, got {sorted(values)[:10]}")
        pixels = np.where(pixels > 0, 255, 0).astype(np.uint8)
    elif key == "schp_lip":
        if pixels.min(initial=0) < 0 or pixels.max(initial=0) > 19:
            raise ValueError(f"{key}: expected raw SCHP LIP class IDs in [0,19]")
        pixels = pixels.astype(np.uint8, copy=False)
    elif key == "schp_atr":
        if pixels.min(initial=0) < 0 or pixels.max(initial=0) > 17:
            raise ValueError(f"{key}: expected raw SCHP ATR class IDs in [0,17]")
        pixels = pixels.astype(np.uint8, copy=False)
    elif key == "densepose":
        if pixels.min(initial=0) < 0 or pixels.max(initial=0) > 24:
            raise ValueError(f"{key}: expected raw DensePose part IDs in [0,24]")
        pixels = pixels.astype(np.uint8, copy=False)
    else:
        raise ValueError(f"unknown AutoMasker output key {key!r}")
    return Image.fromarray(pixels, mode="L")


def validate_saved_output(path: Path, key: str, expected_size: tuple[int, int]) -> tuple[int, int]:
    """Validate a serialized output and return its observed label range."""
    if not path.is_file():
        raise ValueError(f"missing output file: {path}")
    with Image.open(path) as saved:
        if saved.format != "PNG":
            raise ValueError(f"{path}: expected PNG, got {saved.format}")
        pixels = _indexed_pixels(saved, key, expected_size)
        lo, hi = int(pixels.min()), int(pixels.max())
        if key == "mask":
            if not set(np.unique(pixels)).issubset({0, 255}):
                raise ValueError(f"{path}: M0 must contain only 0 and 255")
        else:
            max_id = SCHP_MAX_IDS.get(key, 24)
            if lo < 0 or hi > max_id:
                raise ValueError(f"{path}: {key} values outside [0,{max_id}]")
        return lo, hi


def outputs_are_valid(destination: Path, relative_path: Path, image_size: tuple[int, int]) -> tuple[bool, str]:
    paths = output_paths(destination, relative_path)
    try:
        for key, path in paths.items():
            validate_saved_output(path, key, image_size)
    except (OSError, ValueError) as exc:
        return False, str(exc)
    return True, "all four outputs validated"


def save_result_outputs(result: dict, image_size: tuple[int, int], destination: Path, relative_path: Path,
                        preserve_valid: bool = True) -> dict[str, tuple[Path, int, int]]:
    """Save, reopen, and validate each map, preserving relative path and image ID."""
    paths = output_paths(destination, relative_path)
    reports = {}
    for folder, key in OUTPUTS:
        if key not in result:
            raise ValueError(f"AutoMasker result is missing required output {key!r}")
        encoded = serialize_output(result[key], key, image_size)
        output_path = paths[key]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if preserve_valid:
            try:
                validate_saved_output(output_path, key, image_size)
                reports[key] = (output_path, *validate_saved_output(output_path, key, image_size))
                continue
            except (OSError, ValueError):
                pass
        with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix=".png", delete=False) as tmp:
            temporary_path = Path(tmp.name)
        try:
            encoded.save(temporary_path, format="PNG")
            validate_saved_output(temporary_path, key, image_size)
            os.replace(temporary_path, output_path)
        finally:
            temporary_path.unlink(missing_ok=True)
        lo, hi = validate_saved_output(output_path, key, image_size)
        reports[key] = (output_path, lo, hi)
    if len(reports) != len(OUTPUTS):
        raise ValueError(f"expected {len(OUTPUTS)} output types, saved {len(reports)}")
    return reports


def load_automasker(source_root: Path):
    # Load the checked-in node as a regular package despite its hyphenated folder name.
    package_name = "catvton_standalone"
    package = type(sys)(package_name)
    package.__path__ = [str(source_root)]
    sys.modules[package_name] = package
    return importlib.import_module(f"{package_name}.model.cloth_masker").AutoMasker


def run_densepose_worker(worker_python: Path, worker_script: Path, manifest_path: Path,
                         models: Path, project_root: Path) -> subprocess.CompletedProcess:
    """Run official DensePose v0.6 in its isolated x86_64 CPU environment."""
    if not worker_python.is_file():
        raise RuntimeError(f"DensePose Python executable not found: {worker_python}")
    if not worker_script.is_file():
        raise RuntimeError(f"DensePose worker script not found: {worker_script}")
    command = ["arch", "-x86_64", str(worker_python), str(worker_script),
               "--manifest", str(manifest_path), "--models", str(models)]
    try:
        process = subprocess.Popen(command, cwd=project_root, text=True, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, bufsize=1)
    except OSError as exc:
        raise RuntimeError(f"DensePose subprocess could not start: {exc}") from exc
    lines = []
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return_code = process.wait()
    completed = subprocess.CompletedProcess(command, return_code, "".join(lines), "")
    if return_code:
        details = (completed.stdout or "no worker output").strip().replace("\n", " | ")
        raise RuntimeError(f"DensePose subprocess failed (exit {completed.returncode}): {details}")
    return completed


def _valid_densepose_map(path: Path, size: tuple[int, int]) -> bool:
    try:
        validate_saved_output(path, "densepose", size)
        return True
    except (OSError, ValueError):
        return False


def main():
    run_started = time.perf_counter()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", "--input", dest="input_dir", type=Path, required=True,
                   help="Directory containing person images for this split")
    p.add_argument("--output-dir", type=Path, required=True,
                   help="Split output directory, e.g. data/derived/train")
    p.add_argument("--models", type=Path, required=True, help="Folder containing DensePose/ and SCHP/ checkpoints")
    p.add_argument("--densepose-python", type=Path,
                   default=Path("/Users/sharo2/opt/anaconda3/envs/propvton-densepose-v06-x86_64/bin/python"),
                   help="Python executable for the isolated Rosetta Detectron2/DensePose v0.6 environment")
    p.add_argument("--densepose-worker", type=Path,
                   default=Path(__file__).with_name("densepose_cpu_worker.py"),
                   help="Project-owned DensePose CPU subprocess worker")
    p.add_argument("--split", choices=["train", "test", "val"], required=True,
                   help="Actual source split name; output-dir must end with this name")
    p.add_argument("--limit", type=int, help="Process only the first N sorted images (smoke tests)")
    p.add_argument("--resume", action="store_true", help="Skip a sample only when all four existing outputs validate")
    p.add_argument("--width", type=int, default=768, help="Expected input width (VITON-HD: 768)")
    p.add_argument("--height", type=int, default=1024, help="Expected input height (VITON-HD: 1024)")
    p.add_argument("--mask-type", choices=["upper", "lower", "overall", "inner", "outer"], default="upper")
    p.add_argument("--device", default="auto", help="auto (MPS, CUDA, CPU), mps, cuda, or cpu")
    args = p.parse_args()

    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be a positive integer")
    if args.width <= 0 or args.height <= 0:
        p.error("--width and --height must be positive")
    if args.output_dir.name != args.split:
        p.error(f"--output-dir must end in the selected split name {args.split!r}")
    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {args.input_dir}")

    required = [args.models / "DensePose/densepose_rcnn_R_50_FPN_s1x.yaml",
                args.models / "DensePose/Base-DensePose-RCNN-FPN.yaml",
                args.models / "DensePose/model_final_162be9.pkl",
                args.models / "SCHP/exp-schp-201908301523-atr.pth",
                args.models / "SCHP/exp-schp-201908261155-lip.pth"]
    missing = [str(f) for f in required if not f.is_file()]
    if missing:
        raise SystemExit("Missing required CatVTON models/configs:\n" + "\n".join(missing))

    source_root = Path(__file__).resolve().parents[1]
    try:
        device = resolve_device(args.device)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    AutoMasker = load_automasker(source_root)
    from_module = importlib.import_module(f"{AutoMasker.__module__.rsplit('.', 1)[0]}.SCHP")
    SCHP = from_module.SCHP
    lip_model = SCHP(str(args.models / "SCHP/exp-schp-201908261155-lip.pth"), device)
    atr_model = SCHP(str(args.models / "SCHP/exp-schp-201908301523-atr.pth"), device)
    files = sorted(f for f in args.input_dir.rglob("*") if f.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if args.limit is not None:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"No person images found under {args.input_dir}")

    expected_size = (args.width, args.height)
    selected = []
    for image_path in files:
        relative_path = image_path.relative_to(args.input_dir).with_suffix(".png")
        with Image.open(image_path) as im:
            if im.size != expected_size:
                raise SystemExit(f"{image_path}: expected dimensions {expected_size}, got {im.size}")
        selected.append((image_path, relative_path))

    # Generate only missing/invalid DensePose maps. Valid existing raw maps,
    # including the already validated three samples, are reused in place.
    missing_densepose = []
    for image_path, relative_path in selected:
        target = output_paths(args.output_dir, relative_path)["densepose"]
        if not _valid_densepose_map(target, expected_size):
            missing_densepose.append((image_path, relative_path, target))
    densepose_seconds = []
    if missing_densepose:
        with tempfile.TemporaryDirectory(prefix="propvton-dp-") as temp_dir:
            manifest = []
            for image_path, relative_path, target in missing_densepose:
                target.parent.mkdir(parents=True, exist_ok=True)
                manifest.append({"input": str(image_path.resolve()), "output": str(target.resolve())})
            manifest_path = Path(temp_dir) / "manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2))
            try:
                worker_result = run_densepose_worker(
                    args.densepose_python.expanduser(), args.densepose_worker.resolve(),
                    manifest_path, (args.models / "DensePose").resolve(), PROJECT_ROOT)
            except RuntimeError as exc:
                raise SystemExit(str(exc)) from exc
            densepose_seconds.extend(float(value) for
                                     value in re.findall(r"DENSEPOSE_OK .*? seconds=([0-9.]+)", worker_result.stdout))
            for image_path, relative_path, target in missing_densepose:
                if not _valid_densepose_map(target, expected_size):
                    raise SystemExit(f"DensePose worker did not produce a valid map for {relative_path}")

    failures = 0
    failed_records = []
    skipped = 0
    succeeded = 0
    schp_lip_seconds = 0.0
    schp_atr_seconds = 0.0
    mask_seconds = 0.0
    lip_calls = atr_calls = mask_calls = 0
    for index, (image_path, rel) in enumerate(selected, start=1):
        image_id = image_path.stem
        try:
            with Image.open(image_path) as im:
                image = im.convert("RGB")
            if image.size != expected_size:
                raise ValueError(f"input dimensions {image.size}, expected {expected_size} (W,H)")
            if args.resume:
                valid, reason = outputs_are_valid(args.output_dir, rel, expected_size)
                if valid:
                    skipped += 1
                    print(f"PROGRESS {index}/{len(selected)} SKIP image_id={image_id} split={args.split}: {reason}", flush=True)
                    continue
                print(f"RESUME image_id={image_id}: regenerating incomplete/invalid outputs: {reason}", flush=True)
            start = time.perf_counter()
            lip = lip_model(image)
            schp_lip_seconds += time.perf_counter() - start
            lip_calls += 1
            start = time.perf_counter()
            atr = atr_model(image)
            schp_atr_seconds += time.perf_counter() - start
            atr_calls += 1
            dense_path = output_paths(args.output_dir, rel)["densepose"]
            with Image.open(dense_path) as dense_image:
                dense = dense_image.copy()
            start = time.perf_counter()
            mask = AutoMasker.cloth_agnostic_mask(dense, lip, atr, part=args.mask_type)
            mask_seconds += time.perf_counter() - start
            mask_calls += 1
            result = {"mask": mask, "schp_lip": lip, "schp_atr": atr, "densepose": dense}
            reports = save_result_outputs(result, image.size, args.output_dir, rel, preserve_valid=True)
            succeeded += 1
            print(f"PROGRESS {index}/{len(selected)} OK image_id={image_id} split={args.split} size={image.width}x{image.height}", flush=True)
            for key, (path, lo, hi) in reports.items():
                values = np.unique(np.asarray(Image.open(path))).tolist()
                print(f"  {key}: path={path} dimensions={image.height}x{image.width} "
                      f"range=[{lo},{hi}] labels={values} dtype=uint8")
        except Exception as exc:
            failures += 1
            failed_records.append((image_id, f"{type(exc).__name__}: {exc}"))
            print(f"FAILED image_id={image_id} input={image_path}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            break

    print(f"TIMING device={device} "
          f"schp_lip_count={lip_calls} schp_lip_total={schp_lip_seconds:.3f}s "
          f"schp_lip_avg={schp_lip_seconds/max(lip_calls,1):.3f}s "
          f"schp_atr_count={atr_calls} schp_atr_total={schp_atr_seconds:.3f}s "
          f"schp_atr_avg={schp_atr_seconds/max(atr_calls,1):.3f}s "
          f"densepose_count={len(densepose_seconds)} densepose_total={sum(densepose_seconds):.3f}s "
          f"densepose_avg={sum(densepose_seconds)/max(len(densepose_seconds),1):.3f}s "
          f"mask_count={mask_calls} mask_total={mask_seconds:.3f}s "
          f"mask_avg={mask_seconds/max(mask_calls,1):.3f}s")
    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3)
    print(f"SUMMARY split={args.split} selected={len(selected)} generated={succeeded} resumed={skipped} failed={failures} "
          f"failed_records={failed_records} peak_rss_gib={peak_rss_gib:.3f} "
          f"elapsed_total_s={time.perf_counter()-run_started:.3f}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
