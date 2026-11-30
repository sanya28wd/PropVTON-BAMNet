#!/usr/bin/env bash
# Layered env for CatVTON + PNPE, and weights (login node: install/download only). Safe to re-run.
set -euo pipefail
R=/scratch/YOUR_USER/propvton-catvton
BASE=/scratch/YOUR_USER/base-env
export PIP_CACHE_DIR="$R/cache/pip" TMPDIR="$R/cache/tmp" XDG_CACHE_HOME="$R/cache/xdg"
export HF_HOME="$R/cache/hf" HUGGINGFACE_HUB_CACHE="$R/cache/hf/hub" HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HUGGINGFACE_HUB_CACHE" "$R/home" "$R/weights"
if [ ! -x "$R/env/bin/python" ]; then
  rm -rf "$R/env"
  "$BASE/bin/python" -m venv "$R/env"
fi
"$R/env/bin/python" -c 'import sysconfig,pathlib; pathlib.Path(sysconfig.get_path("purelib"),"base_env_readonly.pth").write_text("/scratch/YOUR_USER/base-env/lib/python3.11/site-packages\n")'
"$R/env/bin/python" -m pip install -q --retries 3 --timeout 60 "diffusers==0.31.0" "accelerate==1.1.1" "huggingface-hub==0.26.2" \
  "safetensors==0.4.5" "transformers==4.46.3" "hf-transfer==0.1.8" "scipy==1.14.1" "rtmlib==0.0.13" "onnxruntime-gpu==1.20.2"
"$R/env/bin/python" -m pip freeze > "$R/environment.freeze.txt"
echo PIP_DONE
"$R/env/bin/python" - <<'PY'
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
W = Path("/scratch/YOUR_USER/propvton-catvton/weights/sd15-inpainting")
(W / "unet").mkdir(parents=True, exist_ok=True); (W / "scheduler").mkdir(exist_ok=True)
repo = "stable-diffusion-v1-5/stable-diffusion-inpainting"
for name, dest in [("scheduler/scheduler_config.json", W / "scheduler/scheduler_config.json"),
                   ("unet/config.json", W / "unet/config.json"),
                   ("model_index.json", W / "model_index.json"),
                   ("unet/diffusion_pytorch_model.fp16.safetensors", W / "unet/diffusion_pytorch_model.safetensors")]:
    if not dest.exists():
        shutil.copy(hf_hub_download(repo, name), dest)
    print("READY", dest, flush=True)
print("READY", snapshot_download("stabilityai/sd-vae-ft-mse", allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"]), flush=True)
print("READY", snapshot_download("zhengchong/CatVTON", allow_patterns=["mix-48k-1024/attention/*"]), flush=True)
PY
echo WEIGHTS_DONE
