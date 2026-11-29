"""Export one complete dataset split, retaining only previously validated outputs."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from PIL import Image

from cloud.benchmark_automasker import OUTPUT_FOLDERS, save_outputs, serialize_output
from model.cloth_masker import AutoMasker


class ExportResult(TypedDict):
    input_directory: str
    output_directory: str
    total_images: int
    already_complete: int
    exported_images: int
    seconds: float


def has_complete_outputs(output_dir: Path, person_id: str) -> bool:
    paths: dict[str, Path] = {key: output_dir / folder / f"{person_id}.png" for key, folder in OUTPUT_FOLDERS}
    if not all(path.is_file() for path in paths.values()):
        return False
    for key, path in paths.items():
        with Image.open(path) as image:
            if image.format != "PNG" or image.mode != "L":
                raise ValueError(f"Existing output must be a raw grayscale PNG: path={path}, format={image.format}, mode={image.mode}")
            encoded: Image.Image = serialize_output(image, key, (768, 1024))
            if not np.array_equal(np.asarray(image), np.asarray(encoded)):
                raise ValueError(f"Existing output violates the label/binary encoding: path={path}")
    return True


def export_dataset(input_dir: Path, models: Path, output_dir: Path) -> ExportResult:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the L4 AutoMasker export")
    images: list[Path] = sorted(path for path in input_dir.glob("*.jpg") if not path.name.startswith("._"))
    if not images:
        raise FileNotFoundError(f"Dataset contains no JPEG person images: input_directory={input_dir}")
    missing: list[Path] = [path for path in images if not has_complete_outputs(output_dir, path.stem)]
    started: float = time.perf_counter()
    if missing:
        masker: AutoMasker = AutoMasker(
            densepose_ckpt=str(models / "DensePose"), schp_ckpt=str(models / "SCHP"), device="cuda",
        )
        for number, path in enumerate(missing, start=1):
            with Image.open(path) as image:
                if image.size != (768, 1024):
                    raise ValueError(f"Unexpected source dimensions: image={path}, size={image.size}")
            try:
                with torch.inference_mode():
                    outputs: dict[str, Image.Image] = masker(str(path), mask_type="upper")
                save_outputs(outputs, output_dir, path.stem)
            except (RuntimeError, ValueError, IndexError, OSError) as error:
                raise RuntimeError(f"AutoMasker export failed: image={path}, output_directory={output_dir}, error={error}") from error
            print(json.dumps({"person_id": path.stem, "exported": number, "pending_at_start": len(missing)}), flush=True)
    return {
        "input_directory": str(input_dir), "output_directory": str(output_dir),
        "total_images": len(images), "already_complete": len(images) - len(missing),
        "exported_images": len(missing), "seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args: argparse.Namespace = parser.parse_args()
    result: ExportResult = export_dataset(args.input_dir, args.models, args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "export_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
