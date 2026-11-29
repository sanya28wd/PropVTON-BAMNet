#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/person2/checkpoints/CatVTON"
sha256sum --check <<'CHECKSUMS'
b8a7382001b16e453bad95ca9dbc68ae8f2b839b304cf90eaf5c27fbdb4dae91  DensePose/model_final_162be9.pkl
24fa3254ceeb74c8435458994a64b522fb439a3635b7b86ff470457e0413da00  SCHP/exp-schp-201908261155-lip.pth
e9d7c91ce3b4e7133df56b599fc817b533e3439c5e8d282a59126d2fda339a2a  SCHP/exp-schp-201908301523-atr.pth
CHECKSUMS
