"""
Train BAM-Net.

Quick test (a few steps, just to check it runs):
    python train.py --max-steps 20 --run-name test

Full training:
    python train.py --run-name bamnet_v1

Watch the curves while it trains (in a second terminal):
    tensorboard --logdir logs

Outputs:
    checkpoints/<run-name>/best.pt    model with the best validation Dice
    checkpoints/<run-name>/last.pt    model after the last epoch
    checkpoints/<run-name>/config.json   the settings used
    logs/<run-name>/                  TensorBoard logs
"""

import argparse
import json
import os
import time

import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from bamnet.dataset import BAMDataset
from bamnet.losses import total_loss


# ---------------------------------------------------------------
# Settings (all can be changed from the command line)
# ---------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(description="Train BAM-Net")
    parser.add_argument("--run-name", default="bamnet_v1", help="name for checkpoints and logs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4, help="learning rate for the decoder")
    parser.add_argument("--encoder-lr", type=float, default=1e-4, help="smaller lr for the pretrained encoder")
    parser.add_argument("--lambda-boundary", type=float, default=1.0)
    parser.add_argument("--lambda-leak", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4, help="processes that load data in parallel")
    parser.add_argument("--no-sleeve-aware", action="store_true", help="use the report's original rule (whole arm)")
    parser.add_argument("--max-steps", type=int, default=0, help="if > 0: stop each epoch after this many steps (for testing)")
    return parser.parse_args()


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def move_to_device(batch, device):
    """Move every tensor in the batch dictionary to the device."""
    result = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            result[key] = value.to(device)
        else:
            result[key] = value
    return result


# ---------------------------------------------------------------
# Validation
# ---------------------------------------------------------------
@torch.no_grad()
def validate(model, loader, device, max_steps):
    """
    Measure how good the predicted masks are on the validation set.

    The final mask is M = (prob >= 0.5) * M0 * (1 - P), exactly like at test time.
      dice / iou   overlap between M and the target M*  (higher = better)
      leak         % of protected pixels the RAW prediction marks editable (lower = better)
      area_ratio   |M| / |M0|: how much BAM-Net shrinks the original mask
    """
    model.eval()
    totals = {"dice": 0.0, "iou": 0.0, "leak": 0.0, "area_ratio": 0.0}
    num_images = 0

    for step, batch in enumerate(tqdm(loader, desc="  validating", leave=False)):
        if max_steps > 0 and step >= max_steps:
            break
        batch = move_to_device(batch, device)

        prob = torch.sigmoid(model(batch["input"]))
        raw_mask = (prob >= 0.5).float()
        final_mask = raw_mask * batch["initial_mask"] * (1 - batch["protected"])
        target = batch["target"]

        # Per-image numbers, summed over the batch
        for i in range(final_mask.shape[0]):
            m = final_mask[i]
            t = target[i]
            p = batch["protected"][i]
            m0 = batch["initial_mask"][i]

            intersection = (m * t).sum()
            union = ((m + t) > 0).float().sum()

            totals["dice"] += (2 * intersection / (m.sum() + t.sum()).clamp(min=1)).item()
            totals["iou"] += (intersection / union.clamp(min=1)).item()
            totals["leak"] += ((raw_mask[i] * p).sum() / p.sum().clamp(min=1)).item()
            totals["area_ratio"] += (m.sum() / m0.sum().clamp(min=1)).item()
            num_images += 1

    model.train()
    averages = {}
    for key in totals:
        averages[key] = totals[key] / max(num_images, 1)
    return averages


# ---------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------
def run_training(args: argparse.Namespace, train_set: BAMDataset, val_set: BAMDataset) -> None:
    device = get_device()
    print("Device:", device)

    # ---- Folders ----
    checkpoint_dir = os.path.join("checkpoints", args.run_name)
    os.makedirs(checkpoint_dir, exist_ok=True)
    with open(os.path.join(checkpoint_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    writer = SummaryWriter(os.path.join("logs", args.run_name))

    # ---- Data ----
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=True,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers,
                            persistent_workers=args.num_workers > 0)
    print("Train samples:", len(train_set), "| Val samples:", len(val_set))

    # ---- Model ----
    model = smp.Unet(encoder_name="resnet18", encoder_weights="imagenet", in_channels=11, classes=1)
    model = model.to(device)

    # Two learning rates: smaller for the pretrained encoder, bigger for the new decoder
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.encoder_lr},
        {"params": model.decoder.parameters(), "lr": args.lr},
        {"params": model.segmentation_head.parameters(), "lr": args.lr},
    ], weight_decay=1e-4)

    # Learning rate slowly goes down to ~0 over all epochs (cosine schedule)
    steps_per_epoch = len(train_loader)
    if args.max_steps > 0:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * steps_per_epoch)

    # Mixed precision only on NVIDIA GPUs (faster, less memory)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---- Training ----
    best_dice = -1.0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        start_time = time.time()
        running_loss = 0.0

        progress = tqdm(train_loader, total=steps_per_epoch, desc="Epoch " + str(epoch) + "/" + str(args.epochs))
        for step, batch in enumerate(progress):
            if step >= steps_per_epoch:
                break
            batch = move_to_device(batch, device)

            # Forward pass + loss
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(batch["input"])
            loss, parts = total_loss(logits.float(), batch, args.lambda_boundary, args.lambda_leak)

            # Backward pass + update
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # Logging
            running_loss += loss.item()
            global_step += 1
            progress.set_postfix(loss=round(loss.item(), 4))
            if global_step % 20 == 0:
                writer.add_scalar("train/loss", loss.item(), global_step)
                for name, value in parts.items():
                    writer.add_scalar("train/" + name, value, global_step)

        # ---- Validation after every epoch ----
        val = validate(model, val_loader, device, args.max_steps)
        for name, value in val.items():
            writer.add_scalar("val/" + name, value, epoch)

        minutes = (time.time() - start_time) / 60
        print("Epoch", epoch,
              "| train loss", round(running_loss / steps_per_epoch, 4),
              "| val dice", round(val["dice"], 4),
              "| iou", round(val["iou"], 4),
              "| leak", round(val["leak"], 4),
              "| area M/M0", round(val["area_ratio"], 3),
              "|", round(minutes, 1), "min")

        # ---- Save checkpoints ----
        checkpoint = {"model": model.state_dict(), "epoch": epoch, "val": val, "config": vars(args)}
        torch.save(checkpoint, os.path.join(checkpoint_dir, "last.pt"))
        if val["dice"] > best_dice:
            best_dice = val["dice"]
            torch.save(checkpoint, os.path.join(checkpoint_dir, "best.pt"))
            print("  -> new best model saved (val dice", round(best_dice, 4), ")")

    writer.close()
    print("Training finished. Best val dice:", round(best_dice, 4))


def main() -> None:
    args = get_args()
    sleeve_aware = not args.no_sleeve_aware
    train_set = BAMDataset(split_file="splits/train.txt", random_garment_prob=0.5, sleeve_aware=sleeve_aware)
    val_set = BAMDataset(split_file="splits/val.txt", random_garment_prob=0.0, sleeve_aware=sleeve_aware)
    run_training(args, train_set, val_set)


if __name__ == "__main__":
    main()
