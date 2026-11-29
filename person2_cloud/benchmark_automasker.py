"""Benchmark real upper-body AutoMasker exports without starting a full batch."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from model.cloth_masker import AutoMasker


OUTPUT_FOLDERS: tuple[tuple[str, str], ...] = (
    ("mask", "automasker_M0"), ("schp_lip", "schp/lip"), ("schp_atr", "schp/atr"), ("densepose", "densepose"),
)


class ImageTiming(TypedDict):
    person_id: str
    seconds: float


class BenchmarkResult(TypedDict):
    image_count: int
    initialization_seconds: float
    warmup_seconds: float
    measured_images: int
    mean_seconds_per_image: float
    p95_seconds_per_image: float
    peak_gpu_memory_mib: float
    wall_seconds: float
    image_timings: list[ImageTiming]


def select_images(input_dir: Path, count: int) -> list[Path]:
    if count < 2:
        raise ValueError(f"Benchmark requires at least two images: count={count}")
    images: list[Path] = sorted(p for p in input_dir.glob("*.jpg") if not p.name.startswith("._"))
    if len(images) < count:
        raise ValueError(f"Insufficient benchmark images: directory={input_dir}, available={len(images)}, required={count}")
    indices: NDArray[np.int64] = np.linspace(0, len(images) - 1, num=count, dtype=np.int64)
    return [images[int(index)] for index in indices]


def serialize_output(image: Image.Image, key: str, expected_size: tuple[int, int]) -> Image.Image:
    if image.size != expected_size:
        raise ValueError(f"Output dimensions mismatch: output={key}, size={image.size}, expected={expected_size}")
    if image.mode not in {"P", "L", "1"}:
        raise ValueError(f"Expected raw label or binary image: output={key}, mode={image.mode}")
    pixels: NDArray[np.uint8] = np.asarray(image, dtype=np.uint8)
    values: set[int] = set(int(value) for value in np.unique(pixels))
    if key == "mask":
        if not values.issubset({0, 1, 255}):
            raise ValueError(f"AutoMasker mask is not binary: values={sorted(values)}")
        return Image.fromarray((pixels > 0).astype(np.uint8) * 255)
    maximum: int = {"schp_lip": 19, "schp_atr": 17, "densepose": 24}[key]
    if pixels.ndim != 2 or min(values) < 0 or max(values) > maximum:
        raise ValueError(f"Invalid output label IDs: output={key}, shape={pixels.shape}, values={sorted(values)}")
    return Image.fromarray(pixels.astype(np.uint8))


def save_outputs(outputs: dict[str, Image.Image], output_dir: Path, person_id: str) -> None:
    folders: dict[str, str] = dict(OUTPUT_FOLDERS)
    if set(outputs) != set(folders):
        raise ValueError(f"AutoMasker returned unexpected outputs: actual={sorted(outputs)}, expected={sorted(folders)}")
    encoded: dict[str, Image.Image] = {
        key: serialize_output(outputs[key], key, (768, 1024)) for key in folders
    }
    for key, folder in folders.items():
        directory: Path = output_dir / folder
        directory.mkdir(parents=True, exist_ok=True)
        encoded[key].save(directory / f"{person_id}.png")


def benchmark(input_dir: Path, models: Path, output_dir: Path, count: int) -> BenchmarkResult:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the approved L4 benchmark")
    images: list[Path] = select_images(input_dir, count)
    existing: list[Path] = list(output_dir.glob("**/*.png"))
    if existing:
        raise FileExistsError(f"Benchmark output directory contains existing images: directory={output_dir}")
    started: float = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    masker: AutoMasker = AutoMasker(
        densepose_ckpt=str(models / "DensePose"), schp_ckpt=str(models / "SCHP"), device="cuda",
    )
    torch.cuda.synchronize()
    initialization_seconds: float = time.perf_counter() - started
    timings: list[ImageTiming] = []
    for image_path in images:
        with Image.open(image_path) as original:
            if original.size != (768, 1024):
                raise ValueError(f"Unexpected source dimensions: image={image_path}, size={original.size}")
        torch.cuda.synchronize()
        image_started: float = time.perf_counter()
        with torch.inference_mode():
            outputs: dict[str, Image.Image] = masker(str(image_path), mask_type="upper")
        save_outputs(outputs, output_dir, image_path.stem)
        torch.cuda.synchronize()
        timing: ImageTiming = {"person_id": image_path.stem, "seconds": time.perf_counter() - image_started}
        timings.append(timing)
        print(json.dumps(timing), flush=True)
    measured: NDArray[np.float64] = np.array([entry["seconds"] for entry in timings[1:]], dtype=np.float64)
    return {
        "image_count": count,
        "initialization_seconds": initialization_seconds,
        "warmup_seconds": timings[0]["seconds"],
        "measured_images": count - 1,
        "mean_seconds_per_image": float(measured.mean()),
        "p95_seconds_per_image": float(np.percentile(measured, 95)),
        "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "wall_seconds": time.perf_counter() - started,
        "image_timings": timings,
    }


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    args: argparse.Namespace = parser.parse_args()
    result: BenchmarkResult = benchmark(args.input_dir, args.models, args.output_dir, args.count)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
