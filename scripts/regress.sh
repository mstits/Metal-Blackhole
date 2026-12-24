#!/bin/bash
# Golden-image regression harness — the mechanism behind "don't regress the
# render". Every scene in the matrix renders headless with a pinned clock
# (BH_QA), a pinned pixel size (BH_HEADLESS), a pinned animation phase, and a
# deterministic filename (BH_STAMP) — so a scene's EXR is a pure function of
# its environment block, and two runs of the same scene are byte-comparable.
#
# `--update` stores each scene's EXR as a REFERENCE. Record references from a
# build you trust (for example main), not from the change under test: matching
# your own recording only shows the render is repeatable. A scene with no
# reference or no capture fails the run. Otherwise the capture is decoded and
# diffed against the reference sample-by-sample (tests/exr_read.py); any sample
# difference beyond --tol fails the scene. Byte-identical (max diff 0.0) is
# the expected steady state — the renderer is deterministic by construction —
# so the tolerance exists only for legitimately changed INTENT (a documented
# physics fix), never as a noise allowance.
#
# Usage:
#   scripts/regress.sh [path-to-binary] [--update] [--tol X] [--only KEY]
#     --update     (re)record references instead of comparing
#     --tol X      max |A-B| per sample (default 0.0 = byte-exact)
#     --only KEY   run just the scene whose key matches (substring)
#
# References live in $BH_REGRESS_REF (default: ./regress_ref, git-ignored —
# they are machine-scale EXRs; record them per machine that runs regress).

set -u
BIN=./build/MetalBlackhole
UPDATE=0
TOL=0.0
ONLY=""
while [ $# -gt 0 ]; do
    case "$1" in
        --update) UPDATE=1 ;;
        --tol)    TOL="$2"; shift ;;
        --only)   ONLY="$2"; shift ;;
        -*) echo "error: unknown option $1" >&2; exit 2 ;;
        *) BIN="$1" ;;
    esac
    shift
done
if [ ! -x "$BIN" ]; then
    echo "error: $BIN not found or not executable — build first (see README)" >&2
    exit 1
fi
REF="${BH_REGRESS_REF:-./regress_ref}"
ACT=$(mktemp -d) || exit 1
trap 'rm -rf "$ACT"' EXIT
mkdir -p "$REF" || exit 1
if [ "$UPDATE" = 1 ]; then
    echo "Recording references into $REF ..."
fi

# Scene matrix. Key = label; the rest is the env block. Keep the set small
# enough for a fast loop but covering: both disk models, the chaotic binary,
# a polarization render, the time-delay lens, and an observer-motion case.
SCENES=(
    "disk-thin|BH_SPIN=0.9 BH_MODEL=0 BH_LENS=0"
    "disk-vol|BH_SPIN=0.9 BH_MODEL=1 BH_LENS=0"
    "pol-wheel|BH_SPIN=0.9 BH_MODEL=0 BH_LENS=6 BH_POL=1"
    "timedelay|BH_SPIN=0.5 BH_LENS=5"
    "ringorder|BH_SPIN=0.0 BH_LENS=1"
    "mp-binary|BH_BINARY=12 BH_M2=1 BH_LENS=0"
    "obs-orbit|BH_SPIN=0.9 BH_MODEL=0 BH_LENS=0 BH_OBSMODE=1"
    "obs-infall|BH_SPIN=0.0 BH_MODEL=0 BH_LENS=0 BH_OBSMODE=2 BH_OBSBETA=0.5"
)

pass=0; fail=0
for spec in "${SCENES[@]}"; do
    key="${spec%%|*}"
    envs="${spec#*|}"
    if [ -n "$ONLY" ] && [[ "$key" != *"$ONLY"* ]]; then continue; fi
    if ! env BH_QA=1 BH_HEADLESS=1 BH_STAMP="$key" BH_SHOT_DIR="$ACT" \
        BH_EXR=1 $envs "$BIN" >"$ACT/render.log" 2>&1; then
        echo "FAIL $key (renderer exited with an error)"
        tail -n 12 "$ACT/render.log" >&2
        fail=$((fail+1))
        continue
    fi
    # The capture filename carries the 1-based frame count (QA frame 90 ->
    # ..._91.exr); resolve it by glob so a frame-index change can't skip
    # the whole matrix (this bit us on the first real run).
    got="$(ls "$ACT"/bh_${key}_*.exr 2>/dev/null | head -1)"
    ref="$REF/${key}.exr"
    if [ -z "$got" ] || [ ! -f "$got" ]; then
        echo "FAIL $key (no capture: the app failed)"
        fail=$((fail+1))
        continue
    fi
    if [ "$UPDATE" = 1 ]; then
        cp "$got" "$ref" || exit 1
        echo "RECORD $key"
        pass=$((pass+1))
        continue
    fi
    if [ ! -f "$ref" ]; then
        echo "FAIL $key (no reference: record one with --update)"
        fail=$((fail+1))
        continue
    fi
    # exr_read.py lives next to this script in tests/; call it by path.
    res=$(python3 "$(dirname "$0")/../tests/exr_read.py" diff "$ref" "$got" --tol "$TOL" 2>&1)
    if [ $? -eq 0 ]; then
        echo "PASS $key   ($(echo "$res" | head -1))"
        pass=$((pass+1))
    else
        echo "FAIL $key"
        echo "      $res"
        fail=$((fail+1))
    fi
done
echo "----"
echo "regress: $pass passed, $fail failed"
[ "$fail" -eq 0 ] && [ "$pass" -gt 0 ]   # an --only that matches nothing is a failure
