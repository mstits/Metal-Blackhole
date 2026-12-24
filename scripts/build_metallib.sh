#!/bin/bash
# Compiles Metal shaders into a precompiled .metallib binary
# Requires Xcode (not just Command Line Tools) for xcrun metal
# Usage: build_metallib.sh <header_path> <shader_path> <output_dir>

HEADER="$1"
SHADER="$2"
OUTDIR="$3"

set -e

# Some Xcode installations expose Metal only through the default toolchain.
# Probe the same invocation we will use for both compilation and linking.
tool=(xcrun -sdk macosx)
has_metal() {
    "${tool[@]}" --find metallib >/dev/null 2>&1 &&
        echo | "${tool[@]}" metal -x metal -fsyntax-only - >/dev/null 2>&1
}
if ! has_metal; then
    tool=(xcrun)
    if ! has_metal; then
        # Never let the runtime load an older library after a shader edit.
        rm -f "${OUTDIR}/geodesic.metallib"
        echo "Metal compiler or linker unavailable. Using runtime shader compilation."
        exit 0
    fi
    echo "Using the default Metal toolchain (macOS SDK override unavailable)."
fi

COMBINED="${OUTDIR}/combined_shader.metal"
AIR="${OUTDIR}/geodesic.air"
METALLIB="${OUTDIR}/geodesic.metallib"

# Concatenate header + shader (mirrors runtime prepend approach)
cat "$HEADER" "$SHADER" > "$COMBINED"

# Compile to AIR (Metal Intermediate Representation).
# PRECISION POLICY: relaxed math (non-IEEE sqrt/division allowed, Inf/NaN
# preserved) — matches the runtime path's MTLMathModeRelaxed exactly. Full
# fast math remains forbidden. Toolchains without the flag fall back to
# -fno-fast-math, which is strictly safer.
if echo | "${tool[@]}" metal -x metal -fmetal-math-mode=relaxed -fsyntax-only - >/dev/null 2>&1; then
    MATH_FLAG="-fmetal-math-mode=relaxed"
else
    MATH_FLAG="-fno-fast-math"
fi
"${tool[@]}" metal -c -std=metal3.0 $MATH_FLAG "$COMBINED" -o "$AIR"

# Link to .metallib binary
"${tool[@]}" metallib "$AIR" -o "$METALLIB"

# Clean intermediates
rm -f "$COMBINED" "$AIR"

echo "Built $METALLIB"
