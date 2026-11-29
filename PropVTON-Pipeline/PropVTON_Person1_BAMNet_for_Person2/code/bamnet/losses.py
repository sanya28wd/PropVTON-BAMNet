"""
The four BAM-Net losses (Eq. 5 in the report):

    L = BCE + Dice + lambda_boundary * Boundary + lambda_leak * Leakage

All functions take `logits` = raw model output (before sigmoid), shape (B, 1, H, W).
All masks have the same shape and values 0/1.
"""

import torch
import torch.nn.functional as F


def bce_loss(logits, target):
    """Pixel-wise binary cross-entropy: is each pixel correctly editable / not editable?"""
    return F.binary_cross_entropy_with_logits(logits, target)


def dice_loss(logits, target):
    """
    1 - Dice overlap between prediction and target.
    Dice looks at the mask as a whole shape, so it is not dominated by the
    many easy background pixels (BCE can be).
    """
    prob = torch.sigmoid(logits)
    smooth = 1.0                                     # avoids division by zero

    intersection = (prob * target).sum(dim=(1, 2, 3))
    total = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))

    dice = (2 * intersection + smooth) / (total + smooth)
    return 1 - dice.mean()


def boundary_loss(logits, target, boundary_weight):
    """
    BCE counted ONLY in the thin band around the target's edge near arms/torso.
    This pushes the network to get the arm and shoulder edges exactly right.
    """
    pixel_loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    band_pixels = boundary_weight.sum().clamp(min=1)
    return (pixel_loss * boundary_weight).sum() / band_pixels


def leakage_loss(logits, protected):
    """
    Average predicted probability inside protected regions (face, hair, hands, ...).
    It is 0 when the network never marks protected pixels as editable.
    """
    prob = torch.sigmoid(logits)
    protected_pixels = protected.sum().clamp(min=1)
    return (prob * protected).sum() / protected_pixels


def total_loss(logits, batch, lambda_boundary, lambda_leak):
    """Combine the four losses. Returns the total and each part (for logging)."""
    target = batch["target"]

    bce = bce_loss(logits, target)
    dice = dice_loss(logits, target)
    boundary = boundary_loss(logits, target, batch["boundary_weight"])
    leak = leakage_loss(logits, batch["protected"])

    total = bce + dice + lambda_boundary * boundary + lambda_leak * leak

    parts = {
        "bce": bce.item(),
        "dice": dice.item(),
        "boundary": boundary.item(),
        "leak": leak.item(),
    }
    return total, parts
