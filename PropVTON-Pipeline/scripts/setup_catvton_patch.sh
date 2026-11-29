#!/usr/bin/env bash
# Verify / apply PropVTON's modifications to CatVTON (catvtoncode/Comfyui-CatVTON).
#
# The changes live in patches/comfyui-catvton-propvton.patch, generated against the
# pinned upstream commit github.com/pzc163/Comfyui-CatVTON @ 6ffd4a4. The patch adds:
#   - model/pipeline.py: PGS hook inside the DDIM loop (pgs_runtime=, set_reference,
#     latent correction), local vae_ckpt=, frozen weights, device resolution
#   - __init__.py, utils.py, model/attn_processor.py, model/cloth_masker.py,
#     model/DensePose, model/SCHP/*: import / CPU / MPS fixes
#   - tools/: AutoMasker M0 batch generation (Experiment A masks)
# WITHOUT these changes, A/B/C fail to load (vae_ckpt TypeError), and PGS would be
# silently ignored by the upstream pipeline (**kwargs).
#
# Works with both layouts:
#   * vendored  - CatVTON files committed directly in this repo (e.g. PropVTON-BAMNet).
#                 The vendored copy normally ALREADY contains the changes; the script
#                 then just verifies that and exits.
#   * submodule - CatVTON is a git submodule pinned at 6ffd4a4 (original repo layout).
#
# Safe by design: never resets, cleans, checks out, or overwrites anything.
#   - exits 0 without changes if the patch is already applied
#   - uses `git apply --check` first; on any conflict it aborts with nothing modified
#   - submodule layout: refuses to run if not at the pinned commit
#
# Usage (from anywhere inside the project):
#   bash scripts/setup_catvton_patch.sh            # verify, apply if needed
#   bash scripts/setup_catvton_patch.sh --check    # report status only, change nothing
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REL="catvtoncode/Comfyui-CatVTON"
SUB="${CATVTON_DIR:-$PROJECT_ROOT/$REL}"   # CATVTON_DIR override is for testing only
PATCH="$PROJECT_ROOT/patches/comfyui-catvton-propvton.patch"
PINNED="6ffd4a491c4cfb8923f4dece7844b68f5c392a72"
CHECK_ONLY=false
[[ "${1:-}" == "--check" ]] && CHECK_ONLY=true

die() { echo "ERROR: $*" >&2; exit 1; }
[[ -f "$PATCH" ]] || die "patch not found: $PATCH"

# ---- detect layout -------------------------------------------------------
MODE=""
if [[ -f "$SUB/model/pipeline.py" ]]; then
    SUB="$(cd "$SUB" && pwd -P)"
    TOP="$(git -C "$SUB" rev-parse --show-toplevel 2>/dev/null || true)"
    if [[ -n "$TOP" && "$(cd "$TOP" && pwd -P)" == "$SUB" ]]; then
        MODE=submodule
    else
        MODE=vendored
    fi
elif git -C "$PROJECT_ROOT" config -f .gitmodules --get "submodule.$REL.path" >/dev/null 2>&1 \
     && [[ -z "${CATVTON_DIR:-}" ]]; then
    $CHECK_ONLY && die "submodule $REL not initialised (run without --check to initialise)"
    echo "Initialising submodule $REL ..."
    git -C "$PROJECT_ROOT" submodule update --init -- "$REL"
    SUB="$(cd "$SUB" && pwd -P)"
    MODE=submodule
else
    die "CatVTON not found at $SUB (expected vendored files or a submodule)"
fi
echo "CatVTON layout: $MODE ($SUB)"

# ---- run `git apply` with paths relative to the CatVTON directory ----------
# submodule: the CatVTON repo itself. vendored: hide the enclosing repo via
# GIT_CEILING_DIRECTORIES so git apply behaves like a plain patch tool in $SUB.
gapply() {
    if [[ "$MODE" == submodule ]]; then
        git -C "$SUB" apply "$@"
    else
        (cd "$SUB" && GIT_CEILING_DIRECTORIES="$(dirname "$SUB")" git apply "$@")
    fi
}

if [[ "$MODE" == submodule ]]; then
    HEAD_SHA="$(git -C "$SUB" rev-parse HEAD)"
    [[ "$HEAD_SHA" == "$PINNED" ]] || die "CatVTON submodule is at $HEAD_SHA, expected $PINNED.
       Not touching it. Check it out manually:  git -C $REL checkout $PINNED"
fi

# ---- already applied? ------------------------------------------------------
if gapply --reverse --check "$PATCH" >/dev/null 2>&1; then
    echo "OK: PropVTON CatVTON modifications are present. Nothing to do."
    exit 0
fi

# ---- cleanly applicable? ---------------------------------------------------
ERR="$(mktemp)"
if ! gapply --check "$PATCH" 2>"$ERR"; then
    cat "$ERR" >&2; rm -f "$ERR"
    die "patch does not apply cleanly (local edits in CatVTON?). Nothing was modified."
fi
rm -f "$ERR"

if $CHECK_ONLY; then
    echo "CHECK: modifications NOT present yet; patch applies cleanly. Run without --check to apply."
    exit 0
fi

gapply "$PATCH"
gapply --reverse --check "$PATCH" || die "post-apply verification failed"
echo "OK: applied PropVTON patch to $SUB."
