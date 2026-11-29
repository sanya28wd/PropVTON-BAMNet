#!/usr/bin/env bash
# Run Experiment C one pair at a time, each in a fresh process.
# Prevents macOS jetsam SIGKILL from accumulated allocator arena bloat:
# the PGS correction block peaks at ~7.6 GB RSS; a fresh process for each
# pair ensures that peak does not compound with prior pair allocations.
#
# --resume in run_experiment.py skips pairs whose output+metadata exist,
# so this script is fully restartable without duplicating work.
#
# Usage: bash scripts/run_experiment_c_pairs.sh [--dry-run]
# Outputs go to outputs/experiment_c/ (C/ subdir for PNGs, artifacts/).
# Logs: outputs/experiment_c/pair_<n>.log per pair.

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=".venv/bin/python3"
CONFIG="configs/experiment_c.yaml"
OUTDIR="outputs/experiment_c"
PAIRS=(1 2 3 4)   # --num-pairs index (cumulative: 1 runs pair 1 only, etc.)
LOG_DIR="$OUTDIR"
mkdir -p "$LOG_DIR"

# Shared inference settings — must match Experiment C spec exactly.
DEVICE="cpu"
PRECISION="fp32"
STEPS=50
GUIDANCE=2.5
SEED=42
HEIGHT=1024
WIDTH=768

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

echo "[run_experiment_c_pairs] $(date)" | tee -a "$LOG_DIR/wrapper.log"
echo "  PAIRS: ${PAIRS[*]}" | tee -a "$LOG_DIR/wrapper.log"

GLOBAL_FAIL=0
for N in "${PAIRS[@]}"; do
    LOG="$LOG_DIR/pair_${N}.log"
    echo "--- Pair ${N}/4 --- $(date)" | tee -a "$LOG_DIR/wrapper.log"

    # Check if this pair's output already exists (run_experiment --resume does
    # the same check, but this avoids launching Python at all if already done)
    # pair stem comes from test_pairs.txt lines 1..N; we just let --resume handle it.

    if $DRY_RUN; then
        echo "[dry-run] would run: $PYTHON inference/run_experiment.py --experiment C ..."
        continue
    fi

    "$PYTHON" inference/run_experiment.py \
        --experiment C \
        --config "$CONFIG" \
        --device "$DEVICE" \
        --precision "$PRECISION" \
        --num-inference-steps "$STEPS" \
        --guidance-scale "$GUIDANCE" \
        --seed "$SEED" \
        --height "$HEIGHT" \
        --width "$WIDTH" \
        --num-pairs "$N" \
        --output-dir "$OUTDIR" \
        --resume \
        > "$LOG" 2>&1
    EXIT=$?

    echo "[pair $N] exit=$EXIT $(date)" | tee -a "$LOG_DIR/wrapper.log"
    if [[ $EXIT -ne 0 ]]; then
        echo "[pair $N] FAILED — see $LOG" | tee -a "$LOG_DIR/wrapper.log"
        GLOBAL_FAIL=$((GLOBAL_FAIL + 1))
        # Continue with remaining pairs; --resume will skip completed ones.
    else
        echo "[pair $N] OK" | tee -a "$LOG_DIR/wrapper.log"
    fi

    echo "[memory before next pair] $(date)" >> "$LOG_DIR/wrapper.log"
    vm_stat 2>/dev/null | grep "Pages free\|Pages active\|Pages stored" >> "$LOG_DIR/wrapper.log" || true
    sysctl vm.swapusage 2>/dev/null >> "$LOG_DIR/wrapper.log" || true
    echo "" >> "$LOG_DIR/wrapper.log"
done

echo "=== DONE: $GLOBAL_FAIL failures ===" | tee -a "$LOG_DIR/wrapper.log"
exit $GLOBAL_FAIL
