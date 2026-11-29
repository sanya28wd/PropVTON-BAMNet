#!/usr/bin/env bash
set -euo pipefail
sudo apt-get update -o Acquire::Retries=2
sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends g++-12 python3.10-dev
bash "$HOME/person2-build-session.sh"
