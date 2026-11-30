"""
Keep scoring PNPE while images are being generated (runs on the job's CPUs).

Every few minutes it scores any new outputs for this shard's pairs:
    A  = CatVTON + M0          (outputs/ab/A/final)
    B  = CatVTON + BAM-Net     (outputs/ab/B/final)
    Bp = Sharon's pipeline, BAM-Net mask, PGS off (rho 0)   (outputs/pgs_bp/C)
    C  = Sharon's pipeline, BAM-Net mask, PGS on (rho 0.01) (outputs/pgs_c/C)
PNPE is computed exactly as in eval_pnpe.py (DWPose-l keypoints, 7 SIPS ratios).
Keypoints are cached, so each image is only run through the pose model once.
Stops after one last round once <out>/STOP_shard<k> exists.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from eval_pnpe import pnpe, sips

EXPERIMENTS = {"A": "ab/A/final", "B": "ab/B/final", "Bp": "pgs_bp/C", "C": "pgs_c/C"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", required=True, help="the run's outputs folder")
    parser.add_argument("--person-dir", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--every-seconds", type=int, default=240)
    args = parser.parse_args()

    from rtmlib import Wholebody
    model = Wholebody(mode="performance", backend="onnxruntime", device="cpu")

    outputs = Path(args.outputs)
    score_dir = outputs / "pnpe"
    score_dir.mkdir(parents=True, exist_ok=True)
    cache_path = score_dir / f"keypoints_shard{args.shard}.json"
    rows_path = score_dir / f"pnpe_shard{args.shard}.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    lines = [l.split() for l in open(args.pairs) if l.strip()]
    mine = ["__".join(p) for p in lines[args.shard::args.num_shards]]

    def keypoints(path):
        key = str(path)
        if key not in cache:
            image = np.array(Image.open(path).convert("RGB"))[:, :, ::-1].copy()
            kps, scores = model(image)
            if len(kps) == 0:
                cache[key] = None
            else:
                best = int(np.argmax(scores[:, :17].mean(axis=1)))
                cache[key] = [kps[best, :17].tolist(), scores[best, :17].tolist()]
        value = cache[key]
        return None if value is None else (np.array(value[0]), np.array(value[1]))

    while True:
        stop_requested = (outputs / f"STOP_shard{args.shard}").exists()
        rows = []
        for name in mine:
            done = {e: outputs / sub / f"{name}.png" for e, sub in EXPERIMENTS.items()}
            done = {e: p for e, p in done.items() if p.exists()}
            if not done:
                continue
            src = keypoints(Path(args.person_dir) / f"{name.split('__')[0]}.jpg")
            row = {"pair": name}
            for exp, path in done.items():
                dst = keypoints(path)
                if src is None or dst is None:
                    row[exp] = None
                    continue
                value, used = pnpe(sips(*src), sips(*dst))
                row[exp] = value
                row[f"{exp}_ratios"] = len(used)
            rows.append(row)
        cache_path.write_text(json.dumps(cache))
        rows_path.write_text(json.dumps(rows, indent=1))
        print(f"{time.strftime('%H:%M:%S')} scored {len(rows)} pairs", flush=True)
        if stop_requested:
            break
        time.sleep(args.every_seconds)


if __name__ == "__main__":
    main()
