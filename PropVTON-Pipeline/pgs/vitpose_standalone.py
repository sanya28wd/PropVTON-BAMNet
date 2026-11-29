"""Standalone pure-PyTorch ViTPose (no MMCV/MMPose) for differentiable PGS.

Motivation: `pgs/vitpose.py` `FrozenViTPose.from_checkpoint` needs legacy
MMPose/MMCV, which is not installed. This module reimplements the exact
ViTPose architecture in pure PyTorch and loads `checkpoints/ViTPose/vitpose_small.pth`
with STRICT key matching. It returns RAW heatmaps (no NumPy decode, no detach),
so gradients flow to the generated RGB image. Frozen weights.

Verified local checkpoint facts (read with torch.load):
  - file `checkpoints/ViTPose/vitpose_small.pth`, 97,217,470 bytes,
  - container keys `{'meta','state_dict'}`,
  - **ViTPose-Small backbone** (embed_dim=384, depth=12, num_heads=12, mlp_ratio=4,
    patch=16, qkv_bias=True), keypoint head `TopdownHeatmapSimpleHead`
    (num_deconv_layers=2, filters=(256,256), kernels=(4,4), final_conv_kernel=1),
  - input img_size (H=256,W=192) i.e. input_size=(192,256) [W,H],
  - **num_keypoints = 17 (COCO-17), NOT wholebody-133.** The repo's configured
    `ViTPose_*_wholebody_256x192.py` expects 133 outputs; this checkpoint does
    NOT match it. Keypoint ordering assumed COCO-17 (see COCO17_NAMES); provenance
    of the local file is unverified.
  - checkpoint uses `backbone.*` + `head.*`; official mmpose names the head
    `keypoint_head.*`; we accept `head.`/`keypoint_head.` prefixes.
  - final heatmap size for 256x192 input = (W/8=24, H/8=32) → [B,J,32,24].

Architecture (matches official ViTPose ViT + TopdownHeatmapSimpleHead forward):
  patch_embed (conv16 s16) -> +pos_embed(cls concat) -> N x Block(LN->MHSA->+res, LN->FFN->+res)
  -> ln1 -> drop cls -> reshape [B,C,Hp,Wp]
  head: ConvTranspose2d(384->256,k4,s2,p1)+BN+ReLU, ConvTranspose2d(256->256,k4,s2,p1)+BN+ReLU,
        Conv2d(256->J,k1).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.device import resolve_device

# COCO-17 keypoint ordering (used when num_keypoints==17). See configs/_base_/datasets/coco.py.
COCO17_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
# COCO-WholeBody-133 ordering reference (used when num_keypoints==133): 17 body + 6 feet + 68 face + 42 hands.
COCO_WHOLEBODY133_NOTE = "133 = COCO-17 + 6 feet + 68 face + 42 hands (COCO-WholeBody); ordering per mmpose coco_wholebody"


class _PatchEmbed(nn.Module):
    def __init__(self, img_size=(256, 192), patch_size=16, in_chans=3, embed_dim=384, padding=0):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.projection = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, padding=padding)

    def forward(self, x):
        x = self.projection(x)
        hp, wp = x.shape[2], x.shape[3]
        return x.flatten(2).transpose(1, 2), (hp, wp)


class _Attention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class _FFN(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.layers = nn.Sequential(nn.Sequential(nn.Linear(dim, hidden), nn.GELU()), nn.Linear(hidden, dim))

    def forward(self, x):
        return self.layers(x)


class _Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attention(dim, num_heads, qkv_bias)
        self.ln2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = _FFN(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class ViTBackbone(nn.Module):
    def __init__(self, img_size=(256, 192), patch_size=16, embed_dim=384, depth=12, num_heads=12,
                 mlp_ratio=4.0, qkv_bias=True, patch_padding=0):
        super().__init__()
        self.patch_embed = _PatchEmbed(img_size, patch_size, 3, embed_dim, padding=patch_padding)
        hp = (img_size[0] + 2 * patch_padding - patch_size) // patch_size + 1
        wp = (img_size[1] + 2 * patch_padding - patch_size) // patch_size + 1
        num_patches = hp * wp
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.layers = nn.ModuleList([_Block(embed_dim, num_heads, mlp_ratio, qkv_bias) for _ in range(depth)])
        self.ln1 = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward_features(self, x):
        B = x.shape[0]
        x, (hp, wp) = self.patch_embed(x)
        cls = self.cls_token + self.pos_embed[:, :1]
        x = torch.cat((cls.expand(B, -1, -1), x + self.pos_embed[:, 1:]), dim=1)
        for blk in self.layers:
            x = blk(x)
        x = self.ln1(x)
        xp = x[:, 1:].permute(0, 2, 1).reshape(B, -1, hp, wp).contiguous()
        return xp

    def forward(self, x):
        return self.forward_features(x)


class TopdownHeatmapSimpleHead(nn.Module):
    def __init__(self, in_channels=384, num_keypoints=17, num_deconv_layers=2,
                 num_deconv_filters=(256, 256), num_deconv_kernels=(4, 4), final_conv_kernel=1):
        super().__init__()
        layers = []
        c_in = in_channels
        for i in range(num_deconv_layers):
            k = num_deconv_kernels[i]
            c_out = num_deconv_filters[i]
            padding = (k - 1) // 2  # output stride-2
            layers.append(nn.ConvTranspose2d(c_in, c_out, kernel_size=k, stride=2, padding=padding, bias=False))
            layers.append(nn.BatchNorm2d(c_out))
            layers.append(nn.ReLU(inplace=True))
            c_in = c_out
        self.deconv_layers = nn.Sequential(*layers)
        self.final_layer = nn.Conv2d(c_in, num_keypoints, kernel_size=final_conv_kernel, padding=final_conv_kernel // 2)

    def forward(self, x):
        return self.final_layer(self.deconv_layers(x))


class StandaloneViTPose(nn.Module):
    """Pure-torch ViTPose; `forward(rgb[B,3,H,W] in [0,1]) -> heatmaps[B,J,h,w]` raw."""
    def __init__(self, backbone: ViTBackbone, keypoint_head: TopdownHeatmapSimpleHead,
                 input_size: tuple[int, int] = (192, 256),
                 mean: Sequence[float] = (0.485, 0.456, 0.406),
                 std: Sequence[float] = (0.229, 0.224, 0.225),
                 keypoint_names: tuple[str, ...] | None = None,
                 num_keypoints: int = 17):
        super().__init__()
        self.backbone = backbone
        self.keypoint_head = keypoint_head
        self.with_neck = False
        self.neck = None
        self.input_size = input_size  # (W,H)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.num_keypoints = num_keypoints
        self.keypoint_names = keypoint_names

    def preprocess(self, rgb: torch.Tensor) -> torch.Tensor:
        w, h = self.input_size
        x = F.interpolate(rgb, size=(h, w), mode="bilinear", align_corners=False)
        return (x - self.mean.to(x)) / self.std.to(x)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(self.preprocess(rgb))
        return self.keypoint_head(feats)


def _remap_state_dict(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        nk = k
        for prefix in ("head.", "keypoint_head."):
            if nk.startswith(prefix):
                nk = "keypoint_head." + nk[len(prefix):]
                break
        out[nk] = v
    return out


def _infer_patch_padding(ckpt_obj: object) -> int:
    """Read patch_cfg padding from MMPose checkpoint meta.cfg if present (default 0)."""
    if not isinstance(ckpt_obj, dict):
        return 0
    meta = ckpt_obj.get("meta")
    if not isinstance(meta, dict):
        return 0
    cfg_text = meta.get("cfg")
    if not isinstance(cfg_text, str):
        return 0
    match = re.search(r"patch_cfg\s*=\s*dict\(\s*padding\s*=\s*(\d+)\s*\)", cfg_text)
    return int(match.group(1)) if match else 0


def load_standalone_vitpose(checkpoint_path: str | Path, device=None,
                            expected_image_hw: tuple[int, int] | None = (1024, 768),
                            require_strict: bool = True,
                            num_heads: int | None = None,
                            patch_padding: int | None = None) -> "FrozenStandaloneViTPose":
    """Load `vitpose_small.pth`-style checkpoint into pure-torch ViTPose. No MMCV.

    Auto-detects num_keypoints from `keypoint_head.final_layer.weight` and
    patch_cfg padding from checkpoint metadata when present. Strict key
    verification by default. Returns `FrozenStandaloneViTPose`.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"ViTPose checkpoint not found: {checkpoint_path}")
    obj = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    sd = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
    sd = _remap_state_dict(sd)

    # infer num_keypoints
    final_w = None
    for k, v in sd.items():
        if k.endswith("keypoint_head.final_layer.weight"):
            final_w = v
            break
    if final_w is None:
        raise RuntimeError("checkpoint missing keypoint_head.final_layer.weight; not a ViTPose keypoint head")
    num_keypoints = int(final_w.shape[0])
    # backbone embed_dim from cls_token; head input == embed_dim (NOT final_layer in-dim=256).
    embed_dim = 384
    for k, v in sd.items():
        if k.endswith("backbone.cls_token"):
            embed_dim = int(v.shape[-1])
            break

    names = None
    if num_keypoints == 17:
        names = COCO17_NAMES
    # infer depth from layer indices in checkpoint; num_heads not stored in weights.
    layer_ids = {int(k.split(".layers.")[1].split(".")[0]) for k in sd if k.startswith("backbone.layers.")}
    depth = (max(layer_ids) + 1) if layer_ids else 12
    if num_heads is None:
        num_heads = 12 if embed_dim % 12 == 0 else (8 if embed_dim % 8 == 0 else 1)
    resolved_padding = _infer_patch_padding(obj) if patch_padding is None else int(patch_padding)
    backbone = ViTBackbone(embed_dim=embed_dim, depth=depth, num_heads=num_heads, patch_padding=resolved_padding)
    head = TopdownHeatmapSimpleHead(in_channels=embed_dim, num_keypoints=num_keypoints)
    model = StandaloneViTPose(backbone, head, num_keypoints=num_keypoints, keypoint_names=names)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    # `mean`/`std` are deterministic constants we set, not checkpoint weights.
    missing = [m for m in missing if m not in ("mean", "std")]
    if require_strict and (missing or unexpected):
        raise RuntimeError(
            f"ViTPose checkpoint key mismatch. missing={list(missing)[:12]} "
            f"unexpected={list(unexpected)[:12]} (missing {len(missing)}, unexpected {len(unexpected)}). "
            "Verify checkpoint provenance/architecture; do NOT use a random ViTPose checkpoint.")
    model.eval().requires_grad_(False)
    if device is not None:
        model.to(resolve_device(device))
    return FrozenStandaloneViTPose(model, expected_image_hw=expected_image_hw)


class FrozenStandaloneViTPose(nn.Module):
    """PGS `pose_model` interface: frozen, differentiable, returns raw heatmaps."""
    def __init__(self, model: StandaloneViTPose, expected_image_hw: tuple[int, int] | None = (1024, 768)):
        super().__init__()
        self.model = model
        self.expected_image_hw = expected_image_hw
        self.num_keypoints = model.num_keypoints
        self.keypoint_names = model.keypoint_names
        self.input_size = model.input_size
        self.model.eval().requires_grad_(False)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("ViTPose input must be [B,3,H,W] RGB")
        if not torch.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError("ViTPose RGB input must be finite in [0,1]")
        if self.expected_image_hw is not None and tuple(rgb.shape[-2:]) != self.expected_image_hw:
            raise ValueError(f"ViTPose expected HxW {self.expected_image_hw}, got {tuple(rgb.shape[-2:])}")
        return self.model(rgb)
