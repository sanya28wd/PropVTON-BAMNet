#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/person2"
python3 -m venv .venv
python3 -c 'from pathlib import Path; import sysconfig; root: Path = Path.home() / "person2/.venv/lib/python3.10/site-packages"; shared: Path = Path.home() / "propvton/.venv/lib/python3.10/site-packages"; assert shared.is_dir(), shared; (root / "bamnet_readonly_packages.pth").write_text(str(shared) + "\n")'
.venv/bin/python -m pip install --retries 2 --timeout 30 ./cloud
.venv/bin/python -m pip check
