"""
Overnight PropVTON run: Experiments A, B and C in one GPU job, scored as it goes.

Phase 1 - A vs B (frozen CatVTON, bf16): A uses AutoMasker's M0, B uses BAM-Net's mask.
    Same weights, seed 42, 50 steps, guidance 2.5, 1024x768, same paste-back
    Iout = M * Igen + (1 - M) * Ip. A and B of a pair run back to back.
Phase 2 - C (Sharon's PropVTON pipeline, fp32, BAM-Net mask) in small batches:
    Bp = PGS off (rho 0) and C = PGS on (rho 0.01, ViTPose + 7 SIPS ratios),
    so C - Bp isolates the effect of PGS on identical code and precision.
Throughout - score_watch.py scores PNPE on the CPUs every few minutes.

Phase 2 starts at 09:05 IST, or 100 minutes after the job starts if that is
earlier, but never before 15 minutes in. Generation stops 228 minutes after start.
Outputs are skipped if they already exist, so the job can be restarted safely.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

RUN = Path("/scratch/YOUR_USER/propvton-catvton")
BAMNET = Path("/scratch/YOUR_USER/bamnet-final/code")
VITON_TEST = BAMNET / "data/VITON-HD/test"
M0_DIR = BAMNET / "data/derived/test/automasker_M0"
BAMNET_DIR = BAMNET / "outputs/bamnet_export_20261129_01/bamnet_M"
HUB = RUN / "cache/hf/hub"
ATTN_CKPT = HUB / "models--zhengchong--CatVTON/snapshots/2969fcf85fe62f2036605716f0b56f0b81d01d79"
VAE_CKPT = HUB / "models--stabilityai--sd-vae-ft-mse/snapshots/31f26fdeee1355a5c34592e401dd41e45d25a493"
VITPOSE = RUN / "weights/vitpose_small_mmpose_names.pth"

SEED = 42
STEPS = 50
GUIDANCE = 2.5
HEIGHT, WIDTH = 1024, 768
GEN_MINUTES = 228
C_START_IST = dt.time(9, 5)
C_BATCH = 3


def load_mask(path):
    """0/255 PNG -> PIL 'L' image and a 0/1 float array (H, W, 1)."""
    image = Image.open(path).convert("L")
    if image.size != (WIDTH, HEIGHT):
        raise ValueError(f"Mask has wrong size: {path} {image.size}")
    values = (np.array(image) > 127).astype(np.float32)
    return image, values[:, :, None]


def paste_back(generated, person, mask01):
    """Keep original pixels outside the mask: Iout = M * Igen + (1 - M) * Ip."""
    gen = np.array(generated.convert("RGB").resize((WIDTH, HEIGHT), Image.BICUBIC), dtype=np.float32)
    src = np.array(person, dtype=np.float32)
    out = mask01 * gen + (1 - mask01) * src
    return Image.fromarray(out.round().clip(0, 255).astype(np.uint8))


def minutes_since(start):
    return (time.time() - start) / 60


def c_phase_start(start):
    """Minutes after job start at which Experiment C begins."""
    now = dt.datetime.now()
    deadline = dt.datetime.combine(now.date(), C_START_IST)
    until_fixed_time = (deadline - dt.datetime.fromtimestamp(start)).total_seconds() / 60
    return max(15.0, min(100.0, until_fixed_time))


def run_ab(pairs, out, start, stop_at_minutes, log):
    """Phase 1: A and B for each pair until the time budget is used."""
    sys.path.insert(0, str(RUN / "shim_parent"))
    from cvshim.model.pipeline import CatVTONPipeline

    pipe = CatVTONPipeline(
        base_ckpt=str(RUN / "weights/sd15-inpainting"),
        attn_ckpt="zhengchong/CatVTON", attn_ckpt_version="mix",
        weight_dtype=torch.bfloat16, device="cuda", use_tf32=True,
    )
    print(f"A/B pipeline ready at {minutes_since(start):.1f} min", flush=True)
    done = 0
    for person_id, garment_id in pairs:
        if minutes_since(start) > stop_at_minutes:
            break
        name = f"{person_id}__{garment_id}"
        masks = {"A": M0_DIR / f"{person_id}.png", "B": BAMNET_DIR / f"{name}.png"}
        if all((out / e / "final" / f"{name}.png").exists() for e in masks):
            continue
        person = Image.open(VITON_TEST / "image" / f"{person_id}.jpg").convert("RGB").resize((WIDTH, HEIGHT))
        garment = Image.open(VITON_TEST / "cloth" / f"{garment_id}.jpg").convert("RGB")
        for exp, mask_path in masks.items():
            mask_image, mask01 = load_mask(mask_path)
            torch.cuda.synchronize()
            t0 = time.time()
            generator = torch.Generator(device="cuda").manual_seed(SEED)
            generated = pipe(person, garment, mask_image, num_inference_steps=STEPS,
                             guidance_scale=GUIDANCE, height=HEIGHT, width=WIDTH,
                             generator=generator)[0]
            torch.cuda.synchronize()
            generated.save(out / exp / "raw" / f"{name}.png")
            paste_back(generated, person, mask01).save(out / exp / "final" / f"{name}.png")
            log.write(json.dumps({"pair": name, "exp": exp, "seconds": round(time.time() - t0, 3),
                                  "mask_area": float(mask01.mean())}) + "\n")
            log.flush()
        done += 1
        if done % 10 == 0:
            print(f"A/B: {done} pairs at {minutes_since(start):.1f} min", flush=True)
    print(f"A/B phase done: {done} new pairs, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    del pipe
    torch.cuda.empty_cache()


def run_c(pairs, start, args):
    """Phase 2: Sharon's pipeline in batches; Bp (rho 0) then C (rho 0.01) for each batch."""
    common = [
        "--config", "configs/experiment_c.yaml", "--split", "test",
        "--dataset-root", str(RUN / "layout/vtonhd"), "--derived-root", str(RUN / "layout/derived"),
        "--device", "cuda", "--precision", "fp32", "--num-inference-steps", str(STEPS),
        "--guidance-scale", str(GUIDANCE), "--seed", str(SEED), "--height", str(HEIGHT), "--width", str(WIDTH),
        "--base-ckpt", str(RUN / "weights/sd15-inpainting"), "--attn-ckpt", str(ATTN_CKPT),
        "--vae-ckpt", str(VAE_CKPT), "--vitpose-checkpoint", str(VITPOSE), "--resume",
    ]
    batch_dir = RUN / "jobs/c_batches"
    batch_dir.mkdir(exist_ok=True)
    for i in range(0, len(pairs), C_BATCH):
        batch = pairs[i:i + C_BATCH]
        batch_file = batch_dir / f"shard{args.shard}_batch{i // C_BATCH:04d}.txt"
        batch_file.write_text("".join(f"{p} {g}\n" for p, g in batch))
        for label, rho, out_dir in (("Bp", "0", "pgs_bp"), ("C", "0.01", "pgs_c")):
            remaining = (GEN_MINUTES - minutes_since(start)) * 60
            if remaining < 120:
                print("C phase: time budget reached", flush=True)
                return
            cmd = [sys.executable, "-m", "inference.run_experiment", "--experiment", "C", "--rho", rho,
                   "--pairs-file", str(batch_file), "--num-pairs", str(len(batch)),
                   "--output-dir", str(RUN / "outputs" / out_dir)] + common
            print(f"{label} batch {i // C_BATCH} ({len(batch)} pairs) at {minutes_since(start):.1f} min", flush=True)
            try:
                result = subprocess.run(cmd, cwd=RUN / "pipeline", timeout=remaining, check=False,
                                        stdout=open(RUN / f"logs/c_shard{args.shard}.log", "a"),
                                        stderr=subprocess.STDOUT)
                if result.returncode != 0:
                    print(f"  {label} batch returned {result.returncode} (see logs/c_shard{args.shard}.log)", flush=True)
            except subprocess.TimeoutExpired:
                print("C phase: stopped at the time budget", flush=True)
                return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--stop-after-minutes", type=float, default=0, help="ignored; times are set above")
    args = parser.parse_args()

    start = time.time()
    out = Path(args.out)
    for exp in ("A", "B"):
        (out / exp / "final").mkdir(parents=True, exist_ok=True)
        (out / exp / "raw").mkdir(parents=True, exist_ok=True)
    pairs = [line.split() for line in open(args.pairs) if line.strip()][args.shard::args.num_shards]
    c_start = c_phase_start(start)
    print(f"Shard {args.shard}: {len(pairs)} pairs | C phase at {c_start:.0f} min | generation stops at {GEN_MINUTES} min", flush=True)

    scorer = subprocess.Popen(
        [sys.executable, str(RUN / "jobs/score_watch.py"), "--outputs", str(RUN / "outputs"),
         "--person-dir", str(VITON_TEST / "image"), "--pairs", args.pairs,
         "--shard", str(args.shard), "--num-shards", str(args.num_shards)],
        cwd=RUN / "jobs", env=dict(os.environ, OMP_NUM_THREADS="5"),
        stdout=open(RUN / f"logs/score_shard{args.shard}.log", "a"), stderr=subprocess.STDOUT)

    with open(out / f"timing_shard{args.shard}.jsonl", "a") as log:
        try:
            run_ab(pairs, out, start, c_start, log)
        except Exception as error:  # keep going to C even if A/B hits a problem
            print(f"A/B phase stopped by an error: {error!r}", flush=True)
    try:
        run_c(pairs, start, args)
    except Exception as error:
        print(f"C phase stopped by an error: {error!r}", flush=True)

    (RUN / f"outputs/STOP_shard{args.shard}").touch()
    try:
        scorer.wait(timeout=40 * 60)
    except subprocess.TimeoutExpired:
        scorer.kill()
    print(f"All done at {minutes_since(start):.1f} min", flush=True)


if __name__ == "__main__":
    main()
