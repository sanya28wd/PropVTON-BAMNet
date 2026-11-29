#!/usr/bin/env python3
"""Run official DensePose v0.6 CPU inference in the isolated Rosetta env."""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data.detection_utils import read_image
from detectron2.engine.defaults import DefaultPredictor
from densepose import add_densepose_config
from densepose.vis.base import CompoundVisualizer
from densepose.vis.densepose_results import DensePoseResultsFineSegmentationVisualizer
from densepose.vis.extractor import CompoundExtractor, create_extractor


def build_predictor(config_file: Path, checkpoint: Path):
    cfg = get_cfg()
    add_densepose_config(cfg)
    cfg.merge_from_file(str(config_file))
    cfg.MODEL.WEIGHTS = str(checkpoint)
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.8
    cfg.freeze()

    load_report = {}
    original_load_model = DetectionCheckpointer._load_model

    def capture_load_report(self, checkpoint_data):
        incompatible = original_load_model(self, checkpoint_data)
        load_report["missing_keys"] = list(incompatible.missing_keys)
        load_report["unexpected_keys"] = list(incompatible.unexpected_keys)
        return incompatible

    DetectionCheckpointer._load_model = capture_load_report
    try:
        predictor = DefaultPredictor(cfg)
    finally:
        DetectionCheckpointer._load_model = original_load_model
    if load_report.get("missing_keys") or load_report.get("unexpected_keys"):
        raise RuntimeError(f"DensePose checkpoint incompatibility: {load_report}")

    visualizer = DensePoseResultsFineSegmentationVisualizer(
        cfg=cfg, texture_atlas=None, texture_atlases_dict=None, alpha=1.0
    )
    extractor = CompoundExtractor([create_extractor(visualizer)])
    return predictor, extractor, load_report


def infer_raw_part_ids(predictor, extractor, image_path: Path) -> tuple[np.ndarray, float]:
    with Image.open(image_path) as original:
        if original.size != (768, 1024):
            raise ValueError(f"expected 768x1024 input, got {original.size}: {image_path}")
    image = read_image(str(image_path), format="BGR")
    if max(image.shape) > 1024:
        scale = 1024 / max(image.shape)
        image = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))

    start = time.perf_counter()
    with torch.no_grad():
        instances = predictor(image)["instances"]
    elapsed = time.perf_counter() - start

    extracted = extractor(instances)
    if not extracted or extracted[0] is None:
        raise RuntimeError("DensePose produced no person detections")
    results, boxes = extracted[0]
    if results is None or boxes is None or len(results) == 0:
        raise RuntimeError("DensePose extractor returned no usable result")

    # Match the original CatVTON DensePose wrapper: select its first detection,
    # place the extracted fine segmentation labels in the person bounding box,
    # and leave pixels outside that box as background ID 0.
    result = np.zeros(image.shape[:2], dtype=np.uint8)
    x, y, width, height = [int(value) for value in boxes[0].cpu().numpy()]
    labels = results[0].labels.detach().cpu().numpy()
    if labels.shape != (height, width):
        raise RuntimeError(
            f"DensePose label shape {labels.shape} does not match predicted box {(height, width)}"
        )
    if x < 0 or y < 0 or x + width > result.shape[1] or y + height > result.shape[0]:
        raise RuntimeError(f"DensePose returned an out-of-image box {(x, y, width, height)}")
    result[y : y + height, x : x + width] = labels.astype(np.uint8, copy=False)
    if result.shape != (1024, 768) or result.max(initial=0) > 24 or not np.any(result):
        raise RuntimeError("DensePose produced an empty, invalid, or incorrectly sized label map")
    return result, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="JSON array of {input, output} records")
    parser.add_argument("--models", type=Path, required=True,
                        help="CatVTON DensePose checkpoint/config directory")
    args = parser.parse_args()
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        raise SystemExit(f"DensePose worker must run as x86_64 under Rosetta; got {platform.machine()}")
    if torch.cuda.is_available():
        raise SystemExit("CPU worker unexpectedly reports CUDA available")

    model_dir = args.models.resolve()
    config = model_dir / "densepose_rcnn_R_50_FPN_s1x.yaml"
    checkpoint = model_dir / "model_final_162be9.pkl"
    for required in (config, model_dir / "Base-DensePose-RCNN-FPN.yaml", checkpoint):
        if not required.is_file():
            raise SystemExit(f"Required DensePose file missing: {required}")
    records = json.loads(args.manifest.read_text())
    if not isinstance(records, list) or not records:
        raise SystemExit("DensePose manifest must be a non-empty JSON array")

    predictor, extractor, report = build_predictor(config, checkpoint)
    print(f"DENSEPOSE_MODEL_READY arch={platform.machine()} device=cpu checkpoint={checkpoint} "
          f"missing_keys={len(report['missing_keys'])} unexpected_keys={len(report['unexpected_keys'])}", flush=True)
    failures = 0
    for index, record in enumerate(records, start=1):
        source = Path(record["input"])
        target = Path(record["output"])
        try:
            if target.exists():
                try:
                    with Image.open(target) as existing:
                        existing_array = np.asarray(existing)
                        if (existing.format == "PNG" and existing.mode == "L"
                                and existing.size == (768, 1024)
                                and existing_array.dtype == np.uint8
                                and existing_array.max(initial=0) <= 24
                                and np.any(existing_array)):
                            print(f"DENSEPOSE_REUSE id={source.stem} output={target}", flush=True)
                            continue
                except (OSError, ValueError):
                    pass
            labels, elapsed = infer_raw_part_ids(predictor, extractor, source)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".png", delete=False) as tmp:
                temporary_path = Path(tmp.name)
            try:
                Image.fromarray(labels, mode="L").save(temporary_path, format="PNG")
                os.replace(temporary_path, target)
            finally:
                temporary_path.unlink(missing_ok=True)
            print(f"DENSEPOSE_OK id={source.stem} output={target} dimensions=768x1024 "
                  f"range={int(labels.min())}:{int(labels.max())} "
                  f"labels={np.unique(labels).tolist()} foreground={int(np.count_nonzero(labels))} "
                  f"seconds={elapsed:.3f} progress={index}/{len(records)}", flush=True)
        except Exception as exc:
            failures += 1
            print(f"DENSEPOSE_FAILED id={source.stem} input={source} "
                  f"error={type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            break
    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3)
    print(f"DENSEPOSE_SUMMARY requested={len(records)} failed={failures} peak_rss_gib={peak_rss_gib:.3f}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
