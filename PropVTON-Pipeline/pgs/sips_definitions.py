"""Seven SIPS ratio definitions — supplied by Person 3, NOT invented here.

Person 3 owns the seven SIPS (Spatial Invariant Proportion Score) ratios. This
repo does NOT contain the agreed definitions. The seven ratios are configured
(YAML `pgs.sips.ratio_definitions` or a JSON/YAML file) as a mapping

    name -> [a, b, c, d]      # distance(a,b) / distance(c,d) on keypoint ordering

matching `pgs.sips.calculate_sips`. Keypoint ordering must match the pose model
Person 2 uses for PGS. **Person 2 uses ViTPose** (`pgs/vitpose.py` MMPose wrapper
or `pgs/vitpose_standalone.py`). The locally present ViTPose checkpoint is
**COCO-17**, not wholebody-133; the repo's default config references a
wholebody-133 checkpoint that is absent. Therefore keypoint indices for the
seven ratios must be confirmed by Person 3 against the actual keypoint set.

**No ratio names, keypoint indices, confidence thresholds, coordinate convention,
or missing-keypoint handling are assumed.** `SEVEN_SIPS_COUNT=7` is the only
structural requirement. If definitions are missing, `load_sips_definitions`
raises with an exact message; PGS `PGSObjective` also raises. Experiment C is
BLOCKED until Person 3 provides them.

Important: Person 3 uses **DWPose** for keypoint extraction/skeleton outputs;
Person 2 uses **ViTPose** for *differentiable* pose heatmaps inside PGS. These
are DIFFERENT models; their outputs are not assumed identical. SIPS definitions
given by Person 3 must be re-keyed to ViTPose's keypoint ordering for PGS
(or Person 3 must confirm equivalence), while Person 3's own evaluation may use
DWPose keypoints.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

SEVEN_SIPS_COUNT = 7

# What Person 3 must deliver (machine-readable). NOT a set of invented ratios.
PERSON3_DELIVERABLE_SCHEMA = {
    "keypoint_model": "ViTPose (Person 2 PGS) ordering to use; confirm COCO-17 vs COCO-WholeBody-133 vs other",
    "num_keypoints": "must match pose model output J",
    "coordinate_convention": "e.g. normalized [0,1] (x,y) as produced by pgs.soft_argmax_2d; top-left origin",
    "confidence_threshold_min_confidence": "float in [0,1]; per-ratio or global",
    "missing_keypoint_handling": "invalidate ratio vs impute; matches pgs.calculate_sips `valid`",
    "ratios": "EXACTLY seven entries: name -> [a, b, c, d]; distance(a,b)/distance(c,d)",
    "eps": "denominator epsilon (default 1e-8)",
    "reference": "original person (NOT garment); computed once, no-grad",
}


def load_sips_definitions(source: str | Path | Mapping | None,
                          require_seven: bool = True) -> dict[str, list[int]]:
    """Load SIPS ratios. Raises if absent/invalid. Never invents ratios.

    `source`: mapping, or path to YAML/JSON with `ratio_definitions:` (or a bare
    `name: [a,b,c,d]` map), or the config sub-dict itself.
    """
    if source is None:
        raise ValueError(
            "SIPS ratio definitions are required and must come from Person 3. "
            "Set pgs.sips.ratio_definitions (name -> [a,b,c,d], distance(a,b)/distance(c,d)); "
            f"exactly {SEVEN_SIPS_COUNT} ratios expected. NONE are invented here."
        )
    data: Mapping
    if isinstance(source, Mapping):
        data = source
    else:
        p = Path(source)
        if not p.is_file():
            raise FileNotFoundError(f"SIPS definitions file not found: {p}")
        text = p.read_text()
        if p.suffix in {".yaml", ".yml"}:
            import yaml
            data = yaml.safe_load(text)
        else:
            import json
            data = json.loads(text)
    if isinstance(data, Mapping) and "ratio_definitions" in data:
        data = data["ratio_definitions"]
    if isinstance(data, Mapping) and "sips" in data and isinstance(data["sips"], Mapping):
        data = data["sips"].get("ratio_definitions", data["sips"])
    if not isinstance(data, Mapping) or not data:
        raise ValueError("SIPS definitions must be a non-empty mapping name -> [a,b,c,d]")

    out: dict[str, list[int]] = {}
    for name, quad in data.items():
        if not isinstance(quad, Sequence) or isinstance(quad, str) or len(quad) != 4:
            raise ValueError(f"{name}: expected [a,b,c,d] (distance(a,b)/distance(c,d)), got {quad!r}")
        idx = [int(v) for v in quad]
        if any(v < 0 for v in idx):
            raise ValueError(f"{name}: keypoint indices must be nonnegative, got {idx}")
        out[str(name)] = idx
    if require_seven and len(out) != SEVEN_SIPS_COUNT:
        raise ValueError(
            f"expected exactly {SEVEN_SIPS_COUNT} SIPS ratios from Person 3, got {len(out)}: {sorted(out)}. "
            "Do not invent ratios."
        )
    return out
