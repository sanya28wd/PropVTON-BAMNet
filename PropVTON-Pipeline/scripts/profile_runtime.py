#!/usr/bin/env python3
"""Runtime + GPU memory profiling for Experiment A/B/C (Person 2, Phase 8).

Measures, under COMPARABLE settings (same resolution/seed/scheduler/steps/
guidance/pairs; profiling does NOT change experiment settings):
  - model loading time,
  - per-image inference time,
  - total batch time,
  - peak allocated GPU memory, peak reserved GPU memory (where supported),
  - device, precision, batch size, resolution.

Device-specific memory APIs (do NOT report CUDA values on MPS/CPU):
  - CUDA: torch.cuda.reset_peak_memory_stats + max_memory_allocated + max_memory_reserved.
  - MPS (Apple Silicon): torch.mps.current_allocated_memory + driver_allocated_memory;
    **no reset-peak / no reserved API**; reported values are snapshots; unified
    memory; PYTORCH_ENABLE_MPS_FALLBACK may move ops to CPU. Not CUDA values.
  - CPU: GPU memory profiling NOT APPLICABLE; report process RSS if available.

Experiment C profiling requires Experiment C to be functional (blocked otherwise).
Nothing is fabricated.

Example:
  python scripts/profile_runtime.py --experiment A --num-pairs 4 --output-dir outputs/profiling/A
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _mem_snapshot(torch, device_type: str) -> dict:
    out = {"device_type": device_type, "cuda_applicable": device_type == "cuda",
           "mps_applicable": device_type == "mps", "gpu_memory_note": None}
    if device_type == "cuda":
        out["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        out["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        out["current_allocated_bytes"] = int(torch.cuda.memory_allocated())
        out["current_reserved_bytes"] = int(torch.cuda.memory_reserved())
    elif device_type == "mps":
        mps = getattr(torch, "mps", None)
        out["current_allocated_bytes"] = int(mps.current_allocated_memory()) if mps and hasattr(mps, "current_allocated_memory") else None
        out["driver_allocated_bytes"] = int(mps.driver_allocated_memory()) if mps and hasattr(mps, "driver_allocated_memory") else None
        out["peak_allocated_bytes"] = None       # MPS has no reset-peak API
        out["peak_reserved_bytes"] = None         # MPS has no reserved API
        out["gpu_memory_note"] = ("Apple MPS unified memory; snapshot only; no reset-peak/reserved; "
                                  "not CUDA values; process RSS includes model+activations")
    else:
        out["peak_allocated_bytes"] = None
        out["peak_reserved_bytes"] = None
        out["gpu_memory_note"] = "CPU execution: GPU memory profiling not applicable"
    return out


def _process_rss_bytes() -> int | None:
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == "darwin" else 1024)
    except Exception:
        return None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="PropVTON runtime + memory profiling")
    p.add_argument("--experiment", default="A", choices=["A", "B", "C"])
    p.add_argument("--config", default=None)
    p.add_argument("--num-pairs", type=int, default=4)
    p.add_argument("--num-inference-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--output-dir", default="outputs/profiling")
    p.add_argument("--mask-source", default=None, choices=["automasker", "bamnet", "auto"])
    args = p.parse_args(argv)

    import torch
    from inference.run_experiment import build_argparser, run

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    device_type = torch.device(args.device).type if args.device != "auto" else (
        "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    cli = ["--experiment", args.experiment, "--device", args.device, "--precision", args.precision,
           "--seed", str(args.seed), "--num-pairs", str(args.num_pairs), "--output-dir", str(out / "runs"),
           *(["--config", args.config] if args.config else []),
           *(["--mask-source", args.mask_source] if args.mask_source else []),
           *(["--num-inference-steps", str(args.num_inference_steps)] if args.num_inference_steps else []),
           "--resume"]
    ns = build_argparser().parse_args(cli); ns.experiment = args.experiment

    # reset peaks on CUDA; snapshot baseline
    if device_type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    mem_before = _mem_snapshot(torch, device_type)
    rss_before = _process_rss_bytes()

    status = "COMPLETED"; err = None
    try:
        summary = run(ns)
    except Exception as exc:
        status = "BLOCKED"; summary = {}; err = f"{type(exc).__name__}: {exc}"
    mem_after = _mem_snapshot(torch, device_type)
    rss_after = _process_rss_bytes()

    num_pairs = summary.get("num_pairs", 0); succeeded = summary.get("succeeded", 0)
    # per-image times from results.jsonl if present
    per_image = []
    results = out / "runs" / "results.jsonl"
    if results.is_file():
        for l in results.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if not r.get("failed"):
                    per_image.append(r.get("runtime_seconds"))
    total_batch_time = summary.get("total_batch_seconds")
    # total batch time = sum per-pair runtime (excludes one-time model load)
    total_batch_time = round(sum(per_image), 3) if per_image else None

    report = {
        "experiment": args.experiment, "status": status, "error": err,
        "device": str(args.device), "device_type": device_type, "precision": args.precision,
        "batch_size": 1, "resolution": {"height": summary.get("height", 1024), "width": summary.get("width", 768)},
        "num_inference_steps": summary.get("num_inference_steps"), "guidance_scale": summary.get("guidance_scale"),
        "seed": args.seed, "scheduler": summary.get("scheduler"),
        "model_load_seconds": summary.get("model_load_seconds"),
        "num_pairs": num_pairs, "succeeded": succeeded,
        "per_image_inference_seconds": per_image,
        "mean_per_image_seconds": round(sum(per_image) / len(per_image), 3) if per_image else None,
        "total_batch_seconds": total_batch_time,
        "memory_before": mem_before, "memory_after": mem_after,
        "peak_allocated_gpu_bytes": mem_after.get("peak_allocated_bytes"),
        "peak_reserved_gpu_bytes": mem_after.get("peak_reserved_bytes"),
        "process_max_rss_bytes": rss_after, "process_rss_delta_bytes": (rss_after - rss_before) if (rss_after and rss_before) else None,
        "gpu_memory_note": mem_after.get("gpu_memory_note"),
        "settings_unchanged_by_profiling": True,
    }
    (out / "profiling_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("experiment", "status", "model_load_seconds",
                                             "mean_per_image_seconds", "total_batch_seconds",
                                             "peak_allocated_gpu_bytes", "peak_reserved_gpu_bytes",
                                             "device_type", "gpu_memory_note")}, indent=2))
    return 0 if status == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
