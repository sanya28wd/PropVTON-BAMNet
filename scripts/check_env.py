"""
Check that the environment for BAM-Net is working.

How to run:
    python scripts/check_env.py

What it does:
    1. Prints the versions of the main libraries.
    2. Picks the best device (CUDA GPU, Apple GPU, or CPU).
    3. Builds BAM-Net (a U-Net with a ResNet-18 encoder and 11 input channels).
    4. Runs a few training steps on random data to make sure everything works.
"""

import torch
import torchvision
import cv2
import albumentations
import tensorboard
import wandb
import segmentation_models_pytorch as smp


# ---------------------------------------------------------------
# Step 1: Print library versions
# ---------------------------------------------------------------
print("Library versions:")
print("  torch:          ", torch.__version__)
print("  torchvision:    ", torchvision.__version__)
print("  smp:            ", smp.__version__)
print("  opencv:         ", cv2.__version__)
print("  albumentations: ", albumentations.__version__)
print("  tensorboard:    ", tensorboard.__version__)
print("  wandb:          ", wandb.__version__)
print()


# ---------------------------------------------------------------
# Step 2: Choose the device
#   - "cuda" = NVIDIA GPU (e.g. the RTX 5050 laptop)
#   - "mps"  = Apple GPU (Mac M1/M2/M3/M4)
#   - "cpu"  = no GPU, slowest
# ---------------------------------------------------------------
if torch.cuda.is_available():
    device = "cuda"
    print("Using NVIDIA GPU:", torch.cuda.get_device_name(0))
elif torch.backends.mps.is_available():
    device = "mps"
    print("Using Apple GPU (MPS)")
else:
    device = "cpu"
    print("Using CPU (no GPU found)")
print()


# ---------------------------------------------------------------
# Step 3: Build BAM-Net
#   Input has 11 channels:
#     person RGB (3) + skeleton RGB (3) + garment RGB (3)
#     + garment mask (1) + initial mask M0 (1)
#   Output has 1 channel: the refined mask (as logits).
# ---------------------------------------------------------------
model = smp.Unet(
    encoder_name="resnet18",      # ResNet-18 backbone
    encoder_weights="imagenet",   # start from ImageNet-pretrained weights
    in_channels=11,               # our 11 stacked input channels
    classes=1,                    # one output: the mask
)
model = model.to(device)

num_params = sum(p.numel() for p in model.parameters())
print("BAM-Net has", round(num_params / 1_000_000, 2), "million parameters")
print()


# ---------------------------------------------------------------
# Step 4: Run a few training steps on random (fake) data
#   Image size 512 x 384 = half of the VITON-HD size (1024 x 768).
# ---------------------------------------------------------------
batch_size = 4
height = 512
width = 384

fake_input = torch.randn(batch_size, 11, height, width).to(device)
fake_target = torch.randint(0, 2, (batch_size, 1, height, width)).float().to(device)

loss_function = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)

for step in range(3):
    prediction = model(fake_input)                 # forward pass
    loss = loss_function(prediction, fake_target)  # compare with target

    optimizer.zero_grad()                          # clear old gradients
    loss.backward()                                # compute new gradients
    optimizer.step()                               # update the weights

    print("Step", step, "| output shape:", tuple(prediction.shape), "| loss:", round(loss.item(), 4))

print()
print("Environment OK!")
