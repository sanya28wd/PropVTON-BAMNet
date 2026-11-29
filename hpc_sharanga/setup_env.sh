#!/usr/bin/env bash
set -euo pipefail
RUN=/scratch/YOUR_USER/propvton/bamnet-final-20261128-01
BASE=/scratch/YOUR_USER/propvton/base-env
export PIP_CACHE_DIR="$RUN/cache/pip"
export TMPDIR="$RUN/cache/tmp"
export XDG_CACHE_HOME="$RUN/cache/xdg"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "$XDG_CACHE_HOME"
test ! -e "$RUN/env"
"$BASE/bin/python" -m venv "$RUN/env"
"$RUN/env/bin/python" -c 'from pathlib import Path; import sysconfig; base: Path=Path("/scratch/YOUR_USER/propvton/base-env/lib/python3.11/site-packages"); assert base.is_dir(); destination: Path=Path(sysconfig.get_path("purelib"))/"base_env_readonly.pth"; destination.write_text(str(base)+"\n")'
"$RUN/env/bin/python" -m pip install --retries 2 --timeout 30 "$RUN/hpc"
"$RUN/env/bin/python" -m pip check
"$RUN/env/bin/python" -m pip freeze > "$RUN/hpc/environment.freeze.txt"
