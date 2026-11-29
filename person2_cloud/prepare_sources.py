"""Port the pinned preprocessing sources to the installed PyTorch/Pillow APIs."""
from __future__ import annotations

import argparse
from pathlib import Path


def replace_required(path: Path, old: str, new: str) -> None:
    source: str = path.read_text()
    if old not in source:
        raise ValueError(f"Expected upstream source fragment is absent: path={path}, fragment={old!r}")
    path.write_text(source.replace(old, new))


def prepare_schp(root: Path) -> None:
    source_root: Path = root / "model/SCHP/modules/src"
    for path in sorted(source_root.rglob("*")):
        if path.suffix not in {".cpp", ".cu", ".h", ".cuh"}:
            continue
        source: str = path.read_text()
        updated: str = source.replace(".type().scalarType()", ".scalar_type()")
        updated = updated.replace(".type().is_cuda()", ".is_cuda()")
        updated = updated.replace(".data<", ".data_ptr<")
        for name in ("x", "z", "dz"):
            updated = updated.replace(f"{name}.type(),", f"{name}.scalar_type(),")
        if updated != source:
            path.write_text(updated)
    replace_required(root / "model/cloth_masker.py", "from ..model.SCHP import SCHP", "from .SCHP import SCHP")
    replace_required(root / "model/cloth_masker.py", "from ..model.DensePose import DensePose", "from .DensePose import DensePose")
    replace_required(
        root / "model/SCHP/__init__.py",
        "torch.load(ckpt_path, map_location='cpu')",
        "torch.load(ckpt_path, map_location='cpu', weights_only=False)",
    )
    replace_required(
        root / "model/DensePose/__init__.py",
        "                try:\n                    self.execute_on_outputs(context, {\"file_name\": file_name, \"image\": img}, outputs)\n                except Exception as e:\n                    null_gray = Image.new('L', (1, 1))\n                    null_gray.save(output_path)",
        "                self.execute_on_outputs(context, {\"file_name\": file_name, \"image\": img}, outputs)",
    )
    replace_required(
        root / "model/DensePose/__init__.py",
        "        data, box = data[0]",
        "        if not data or data[0] is None:\n            raise RuntimeError('DensePose returned no extracted detections')\n        data, box = data[0]\n        if not data or box is None or len(box) == 0:\n            raise RuntimeError('DensePose returned no person detections')",
    )


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catvton", type=Path, required=True)
    parser.add_argument("--detectron2", type=Path, required=True)
    args: argparse.Namespace = parser.parse_args()
    prepare_schp(args.catvton)
    replace_required(
        args.detectron2 / "detectron2/data/transforms/transform.py",
        "interp=Image.LINEAR",
        "interp=Image.Resampling.BILINEAR",
    )
    replace_required(
        args.detectron2 / "detectron2/layers/csrc/deformable/deform_conv_cuda_kernel.cu",
        "#include <THC/THCAtomics.cuh>",
        "#include <ATen/cuda/Atomic.cuh>",
    )
    for path in sorted((args.detectron2 / "detectron2/layers/csrc").rglob("*.cu")):
        source: str = path.read_text()
        updated: str = source.replace("at::cuda::CUDAGuard", "c10::cuda::CUDAGuard")
        if updated != source:
            path.write_text(updated)


if __name__ == "__main__":
    main()
