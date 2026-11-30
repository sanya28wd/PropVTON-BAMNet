"""
PNPE for Exp A vs Exp B, following the plan's definition.

SIPS = 7 body-proportion ratios from COCO-17 keypoints (DWPose-l via rtmlib):
    shoulder width / torso, hip width / torso,
    left/right upper arm / torso, left/right forearm / torso,
    shoulder width / hip width
torso = distance(shoulder midpoint, hip midpoint)

PNPE(pair) = confidence-weighted mean over valid ratios of 100 * |r_out - r_src| / r_src
A ratio is valid only if every keypoint it uses has score >= MIN_SCORE in BOTH images.
A pair is evaluable if at least 4 of the 7 ratios are valid. Unevaluable pairs are excluded.

Source keypoints and output keypoints come from the same detector, so both are measured alike.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import wilcoxon

MIN_SCORE = 0.3
MIN_VALID_RATIOS = 4
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12

# name: (segment numerator, segment denominator); a segment is a pair of keypoints or "torso"
RATIOS = {
    "shoulder_width": ((L_SH, R_SH), "torso"),
    "hip_width": ((L_HIP, R_HIP), "torso"),
    "upper_arm_left": ((L_SH, L_EL), "torso"),
    "upper_arm_right": ((R_SH, R_EL), "torso"),
    "forearm_left": ((L_EL, L_WR), "torso"),
    "forearm_right": ((R_EL, R_WR), "torso"),
    "shoulder_over_hip": ((L_SH, R_SH), (L_HIP, R_HIP)),
}
TORSO_POINTS = (L_SH, R_SH, L_HIP, R_HIP)


def segment(kp, seg):
    """Length of a segment and the keypoints it depends on."""
    if seg == "torso":
        top = (kp[L_SH] + kp[R_SH]) / 2
        bottom = (kp[L_HIP] + kp[R_HIP]) / 2
        return float(np.linalg.norm(top - bottom)), TORSO_POINTS
    a, b = seg
    return float(np.linalg.norm(kp[a] - kp[b])), (a, b)


def sips(kp, scores):
    """Return {ratio: (value, confidence, keypoints used)}."""
    out = {}
    for name, (num, den) in RATIOS.items():
        n, n_pts = segment(kp, num)
        d, d_pts = segment(kp, den)
        points = set(n_pts) | set(d_pts)
        conf = float(min(scores[p] for p in points))
        out[name] = (n / d if d > 1e-6 else float("nan"), conf, points)
    return out


def pnpe(src, dst):
    """Confidence-weighted percentage change between two SIPS dicts; None if not evaluable."""
    errors, weights, used = [], [], []
    for name in RATIOS:
        r_s, c_s, _ = src[name]
        r_d, c_d, _ = dst[name]
        if c_s < MIN_SCORE or c_d < MIN_SCORE or not np.isfinite(r_s) or not np.isfinite(r_d) or r_s <= 0:
            continue
        errors.append(100 * abs(r_d - r_s) / r_s)
        weights.append(min(c_s, c_d))
        used.append(name)
    if len(used) < MIN_VALID_RATIOS:
        return None, used
    return float(np.average(errors, weights=weights)), used


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ab-dir", required=True)
    parser.add_argument("--person-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pairs", default=None, help="ordered pair list; with --shard only score this shard")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    from rtmlib import Wholebody
    model = Wholebody(mode="performance", backend="onnxruntime", device=args.device)

    def keypoints(path):
        image = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()  # RGB -> BGR for rtmlib
        kps, scores = model(image)
        if len(kps) == 0:
            return None
        best = int(np.argmax(scores[:, :17].mean(axis=1)))  # most confident person
        return kps[best, :17], scores[best, :17]

    ab = Path(args.ab_dir)
    names = sorted(p.stem for p in (ab / "B" / "final").glob("*.png") if (ab / "A" / "final" / p.name).exists())
    if args.pairs:
        mine = {"__".join(l.split()) for l in open(args.pairs).read().splitlines()[args.shard::args.num_shards] if l.strip()}
        names = [n for n in names if n in mine]
    rows = []
    for i, name in enumerate(names):
        person_id = name.split("__")[0]
        src = keypoints(Path(args.person_dir) / f"{person_id}.jpg")
        row = {"pair": name}
        for exp in ("A", "B"):
            dst = keypoints(ab / exp / "final" / f"{name}.png")
            if src is None or dst is None:
                row[exp] = None
                continue
            value, used = pnpe(sips(*src), sips(*dst))
            row[exp] = value
            row[f"{exp}_ratios"] = used
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(names)} pairs scored", flush=True)

    both = [r for r in rows if r.get("A") is not None and r.get("B") is not None]
    a = np.array([r["A"] for r in both])
    b = np.array([r["B"] for r in both])
    summary = {
        "pairs_generated": len(rows),
        "pairs_evaluable_both": len(both),
        "evaluable_fraction": len(both) / max(len(rows), 1),
        "min_keypoint_score": MIN_SCORE,
        "min_valid_ratios": MIN_VALID_RATIOS,
    }
    if len(both) > 0:
        summary.update({
            "A_mean": float(a.mean()), "A_std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "A_median": float(np.median(a)),
            "B_mean": float(b.mean()), "B_std": float(b.std(ddof=1)) if len(b) > 1 else 0.0, "B_median": float(np.median(b)),
            "mean_difference_B_minus_A": float((b - a).mean()),
            "B_lower_count": int((b < a).sum()), "A_lower_count": int((a < b).sum()),
        })
        coverage = {name: sum(name in r.get("A_ratios", []) and name in r.get("B_ratios", []) for r in both) / len(both)
                    for name in RATIOS}
        summary["per_ratio_coverage"] = coverage
    if len(both) >= 10:
        test = wilcoxon(b, a, alternative="two-sided")
        summary["wilcoxon_two_sided_p"] = float(test.pvalue)
        summary["wilcoxon_B_lower_one_sided_p"] = float(wilcoxon(b, a, alternative="less").pvalue)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pnpe_per_pair.json").write_text(json.dumps(rows, indent=1))
    (out / "pnpe_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
