#!/usr/bin/env python3
"""Validate an experiment YAML config; print resolved settings. No inference."""
from __future__ import annotations
import json, sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from inference.config_loader import load_config

def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("config")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    print(json.dumps(cfg, indent=2, default=str))
    print("\nVALIDATION OK", file=sys.stderr)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
