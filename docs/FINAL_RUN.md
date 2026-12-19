# Final-Run Runbook (the 21-loop campaign's last loop)

Every loop 3–20 wrote code and verified it **statically** — nothing has been
compiled or executed since Loop 2. This loop runs everything. The order below
is chosen so each step's failures are attributable to a single loop's changes.

## 0. Environment

- Toolchain: cmake is bootstrapped at `/tmp/toolchain/bin` (Homebrew blocked
  in the dev environment). Prefix `PATH=/tmp/toolchain/bin:$PATH`.
- Build: `PATH=/tmp/toolchain/bin:$PATH cmake --build build` in the repo root.
  The shader pipeline is dependency-tracked: this refreshes
  `build/geodesic.metal`, `build/ShaderCommon.h`, and `build/geodesic.metallib`
  from `shaders/` + `include/` automatically (no manual copy needed — the
  manual `cp` was only ever required for the patch-probe workflow).
- If `xcrun metal` is unavailable (CLT-only machine), the metallib step
  degrades gracefully to runtime compilation — expected, not an error.

## 1. First build — expect zero warnings

`-Wall -Wextra` is on. Watch specifically for:
- duplicate-declaration errors in `geodesic.metal` around the hoisted
  camera→BL block (Loop 10 deleted the Kerr-preamble copies; if any
  declaration survived, the compiler names it exactly),
- unused-variable warnings from the fate-0 changes (Loop 11):
  `exit_dir`/`trans` are still read, but verify.

## 2. Full test suite

`python3 tests/validate_physics.py` — 41 tests, ~150 checks. Expected
recalibration points (each has an in-test note):
- **TEST 26/35 (DP45)**: gates measured for the predecessor RK4. If a gate
  fails, re-measure the quantity at the shipped configuration and update the
  gate with a comment — the properties (convergence, reversibility,
  determinism) must hold; the numbers are the calibration.
- **TEST 36 (monitor)**: in fp64 the raw drift may sit under the 1e-8
  fallback, making checks 1–3 guard plumbing rather than physics. That is
  expected; the fp32 shader is where the monitor earns its keep.
- **TEST 37**: the fine-eps gates are matched-eps; the shipped-eps columns
  report the RK4 φ error in θ∈[0.01, 0.2] — record the measured value.
- **TEST 40**: straggler counts depend on the pole-starvation strength at
  eps=0.02. If the straggler guard fails, widen `deltas40` before touching
  anything else.
- **TEST 41**: the 2e-3 relative gate on the bisected-vs-double-root b_c.
  The mirror's near-critical RK4 truncation dominates; recalibrate if needed.

## 3. QA render + probes

```
BH_QA=1 BH_HEADLESS=1 BH_EXR=1 BH_STAMP=smoke ./build/MetalBlackhole
python3 tests/exr_read.py show /tmp/bh_smoke_90.exr
```
Sanity: finite everywhere, peak in the documented ~28x range, ~26% of
samples > 1.0 for the thin-disk scene. Decode exercises the nonstandard EXR
layout end to end.

## 4. Observer-motion renders (both spacetimes, static + moving)

- `BH_OBSMODE=0` vs `BH_OBSMODE=1`/`2`: with `BH_OBSMODE=0` the render must
  be byte-identical across observer modes (the neutrality invariant).
- The MP-binary scene (`BH_BINARY=12`) with `BH_OBSMODE=1`: first render of
  the unified camera-plane path in the binary — look for the aberrated sky
  pattern; the checker lens (`BH_LENS=3`) now takes the observer D⁴ in both
  spacetimes.
- The pole-cap azimuth fix: `BH_ELEV` near-pole framings must no longer show
  the 1-px streak along the projected spin axis (present even at a=0).

## 5. Golden-image regression

```
scripts/regress.sh ./build/MetalBlackhole --update      # record references
scripts/regress.sh ./build/MetalBlackhole               # must be byte-exact
```
References are recorded fresh here (loops 3–20 changed pixels: observer
motion unification, fate-0 rendering, checker D⁴, star sprites, background
fp32 sum). After recording, run the suite a second time unchanged to confirm
the steady state is byte-identical.

## 6. Benchmark

`scripts/benchmark.sh ./build/MetalBlackhole` — one BENCH line per scene;
refresh the README's performance table if the numbers moved (the second-wind
extension and the sweep quadrature only touch rare rays; no broad change is
expected).

## 7. Known-risk list (from the loop records)

| Risk | Where | Mitigation |
|------|-------|------------|
| Duplicate BL declarations survived the hoist | geodesic.metal | build errors name the line |
| DP45 gate drift | TEST 26/35 | recalibration notes in-test |
| fp64 drift under fallback floors | TEST 36 | expected; documented |
| Pole-band φ error at shipped eps | TEST 37 | reported column |
| Straggler-band estimate off | TEST 40 | widen deltas40 |
| Near-critical bisection truncation | TEST 41 | 2e-3 gate, recalibrate |
| exrPending honors BH_EXR in QA | main.mm | step 3 exercises it |
| TEST 34 negative control too tight/loose | validate_physics.py | >0.05 is 10σ away from roundoff |

## 8. What must NOT change

- `BH_QA` captures with no code change reproduce byte-for-byte across two
  consecutive runs (determinism invariant).
- `BH_POL=1` vs `0` on a standard lens: 0 differing pixels (bit-neutrality).
- The closed-form path agreement (TEST 31-adjacent): category-edge-only
  differences.
