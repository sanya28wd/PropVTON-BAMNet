#!/usr/bin/env python3
"""ρ (correction-strength) sweep for PGS Experiment C (Person 2).

**ρ = `pgs.correction_strength`.** In `pgs/latent_correction.py::normalized_masked_correction`
    x_t' = x_t - ρ · editable_mask · grad / RMS(grad)
ρ scales the RMS-normalized latent correction. ρ=0 is the **no-correction
baseline**. Per-step `pgs.strength_by_step` can override ρ per denoise index.
ρ is NOT β (soft-argmax temperature), NOT `min_confidence`, NOT `guidance_scale`,
NOT DDIM `eta`, NOT `epsilon`, NOT the DDIM clip/threshold. See docs/PGS.md.

All other settings + test pairs are kept FIXED across ρ. We record ρ, number of
successful samples, runtime, available evaluation metrics, qualitative outputs.

**If Experiment C is not functional (missing BAM-Net/Person-1, compatible
ViTPose, Person-3 seven SIPS ratios), this does NOT claim a completed sweep;**
it records per-ρ status honestly. No metrics are fabricated.

Example:
  python scripts/pgs_rho_sweep.py --config configs/experiment_c.yaml \
      --rho-values 0.0,0.001,0.005,0.01,0.02,0.05 --num-pairs 4 --output-dir outputs/pgs_rho_sweep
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


def _parse_rhos(s: str) -> list[float]:
    vals = []
    for part in s.split(","):
        part = part.strip()
        if part:
            vals.append(float(part))
    if not vals:
        raise ValueError("no ρ values parsed")
    return vals


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="PGS ρ sweep (Experiment C)")
    p.add_argument("--config", default="configs/experiment_c.yaml")
    p.add_argument("--rho-values", default="0.0,0.001,0.005,0.01,0.02,0.05",
                   help="comma list; include 0.0 no-correction baseline")
    p.add_argument("--num-pairs", type=int, default=4)
    p.add_argument("--output-dir", default="outputs/pgs_rho_sweep")
    p.add_argument("--num-inference-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--split", default="test")
    args = p.parse_args(argv)

    from inference.run_experiment import build_argparser, run

    rhos = _parse_rhos(args.rho_values)
    out_root = Path(args.output_dir); out_root.mkdir(parents=True, exist_ok=True)
    sweep_records = []
    sweep_functional = True

    for rho in rhos:
        run_out = out_root / f"rho_{rho:g}"
        # build args namespace identical to run_experiment CLI; keep everything fixed except ρ
        ns = build_argparser().parse_args([
            "--experiment", "C", "--config", args.config, "--mask-source", "bamnet",
            "--device", args.device, "--precision", "fp32", "--seed", str(args.seed),
            "--num-pairs", str(args.num_pairs), "--output-dir", str(run_out),
            "--split", args.split, "--rho", str(rho),
            *(["--num-inference-steps", str(args.num_inference_steps)] if args.num_inference_steps else []),
        ])
        ns.experiment = "C"
        t0 = time.time()
        try:
            summary = run(ns)
            rec = {
                "rho": rho, "status": "COMPLETED" if summary["failed"] == 0 else "PARTIAL",
                "num_successful_samples": summary["succeeded"], "num_failed": summary["failed"],
                "num_pairs": summary["num_pairs"], "runtime_seconds": round(time.time() - t0, 3),
                "model_load_seconds": summary["model_load_seconds"],
                "available_evaluation_metrics": None,  # no evaluation metrics wired (Person 3); nothing fabricated
                "qualitative_output_dir": summary["output_dir"],
                "output_paths": [], "settings_fixed_except_rho": True,
            }
            # collect output paths
            results = out_root / f"rho_{rho:g}" / "results.jsonl"
            if results.is_file():
                rec["output_paths"] = [json.loads(l)["output_path"] for l in results.read_text().splitlines()
                                       if l.strip() and not json.loads(l)["failed"]]
        except Exception as exc:  # missing team deliverable etc.; do NOT claim sweep complete
            sweep_functional = False
            rec = {"rho": rho, "status": "BLOCKED", "num_successful_samples": 0,
                   "num_failed": args.num_pairs, "runtime_seconds": round(time.time() - t0, 3),
                   "available_evaluation_metrics": None, "qualitative_output_dir": str(run_out),
                   "output_paths": [], "error": f"{type(exc).__name__}: {exc}", "settings_fixed_except_rho": True}
        sweep_records.append(rec)

    report = {
        "rho_definition": "x_t' = x_t - rho*editable_mask*grad/RMS(grad); rho = pgs.correction_strength",
        "no_correction_baseline_rho": 0.0,
        "rho_values": rhos, "all_other_settings_fixed": True, "test_pairs_fixed": True,
        "sweep_completed": sweep_functional and all(r["status"] == "COMPLETED" for r in sweep_records),
        "records": sweep_records,
    }
    (out_root / "rho_sweep_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"sweep_completed": report["sweep_completed"], "n_rho": len(rhos),
                      "report": str(out_root / "rho_sweep_report.json")}, indent=2))
    return 0 if report["sweep_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
