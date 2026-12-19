#!/bin/bash
# Benchmark harness — turns the README's performance claims into a mechanism.
#
# Runs the renderer headless at 1200x800 across the scene matrix. Each frame is
# timed from CPU encode to GPU completion, with no display vsync in the loop.
#
# Usage: scripts/benchmark.sh [path-to-binary]
#   default binary: ./build/MetalBlackhole
#
# Output: one "BENCH scene=..." line per scene, machine-parseable.

set -u
BIN="${1:-./build/MetalBlackhole}"
if [ ! -x "$BIN" ]; then
    echo "error: $BIN not found or not executable — build first (see README)" >&2
    exit 1
fi
DIR=$(mktemp -d)
trap 'rm -rf "$DIR"' EXIT

run() {  # run <label> [extra BH_* env]
    local label="$1"; shift
    # NOTE: the BH_* overrides arrive as quoted "$@" words; words produced by
    # "$@" expansion are never parsed as assignment prefixes, so they must go
    # through env(1) rather than the shell's env-prefix syntax.
    env BH_BENCH=1 BH_HEADLESS=1 BH_SHOT_DIR="$DIR" "$@" "$BIN" 2>/dev/null \
        | grep "^BENCH" | sed "s/^BENCH scene/BENCH scene=$label/"
}

# The claims in README.md's Performance section, one line each:
run "thin-disk-kerr0.9"      BH_SPIN=0.9 BH_MODEL=0
run "thin-disk-schwarzschild" BH_SPIN=0.0 BH_MODEL=0
run "volumetric-torus-kerr0.9" BH_SPIN=0.9 BH_MODEL=1
run "mp-binary"              BH_BINARY=6
run "analytic-closed-form"   BH_SPIN=0.9 BH_MODEL=0 BH_ANALYTIC=1
run "lens-timedelay"         BH_SPIN=0.9 BH_LENS=5
