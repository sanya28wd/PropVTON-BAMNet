#!/usr/bin/env bash
set -euo pipefail
RUN=/scratch/shivang/incidentdesk/bamnet-final-20261128-01
BASE=/scratch/shivang/incidentdesk/env-p02
export PIP_CACHE_DIR="$RUN/cache/pip"
export TMPDIR="$RUN/cache/tmp"
export XDG_CACHE_HOME="$RUN/cache/xdg"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "$XDG_CACHE_HOME"
test ! -e "$RUN/env"
"$BASE/bin/python" -m venv "$RUN/env"
"$RUN/env/bin/python" -c 'from pathlib import Path; import sysconfig; base: Path=Path("/scratch/shivang/incidentdesk/env-p02/lib/python3.11/site-packages"); assert base.is_dir(); destination: Path=Path(sysconfig.get_path("purelib"))/"incidentdesk_readonly_base.pth"; destination.write_text(str(base)+"\n")'
"$RUN/env/bin/python" -m pip install --retries 2 --timeout 30 "$RUN/hpc"
"$RUN/env/bin/python" -m pip check
"$RUN/env/bin/python" -m pip freeze > "$RUN/hpc/environment.freeze.txt"
