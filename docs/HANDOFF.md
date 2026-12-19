# Handoff — 22-Loop Correctness & Performance Campaign

This document is the handoff contract for the work done between the
`Add optional closed-form (Gralla-Lupsasca) geodesics (#10)` baseline and the
current tree. It tells a new maintainer (human or automated) what changed,
what was verified, what is deliberately NOT fixed, and which invariants must
never be broken.

## 1. What happened here, in one paragraph

The project was critically reviewed (60 confirmed findings), then taken
through 22 review-fix-verify loops. Loops 1–20 added physics and product
features (polarization transport, relativistic observer motion with a
completed Wien/Doppler color law, error-controlled Dormand-Prince MP
integration, closed-loop null-constraint control, exact polar-cap azimuth
quadrature, camera paths, sequential HDR export, a golden-image regression
harness, a GPU benchmark harness) with every loop statically self-reviewed
before any run. Loop 21 was the full run: three fp32 constraint-monitor
traps were found by running the app, each reproduced bit-for-bit in an fp32
numpy replica before fixing. Loop 22 attacked the 12× frame-time regression
and found its root cause: an fp32 drift floor colliding with an unachievable
controller threshold. A review before merge then found two
more fp32 defects behind speckles, a dark arc and most of the remaining
slowdown (RENDERING_INVARIANTS.md, section 4 and 8b item 5). Final state: **42
tests / 206 checks green, thin disk 14 ms/frame at 1200×800** (6.4 ms before
these features).

## 2. Verification status (as of handoff)

| Gate | Command | Status |
|---|---|---|
| Physics suite | `python3 tests/validate_physics.py` | **42 tests / 206 checks, 0 failed** |
| Golden regression | `bash scripts/regress.sh ./build/MetalBlackhole` | **8/8 byte-exact** against its own recording, three runs |
| Benchmark | `bash scripts/benchmark.sh ./build/MetalBlackhole` | thin Kerr 14 ms · Schwarzschild 13 ms · torus 20 ms · MP binary 14 ms · closed-form 11 ms · time-delay 14 ms (1200×800) |
| QA smoke | `BH_QA=1 BH_SHOT_DIR=/tmp/shots ./build/MetalBlackhole` | f60/f90 stable, captures clean, peak/headroom reported |

Benchmark numbers are quiet-machine numbers; the physics suite running
concurrently inflates them badly (mp-binary 11 → 20 ms was measured).
Golden references live in `./regress_ref/` (gitignored — they are
per-machine; record them with `scripts/regress.sh --update` from a build you
trust, not from the change under test).

## 3. Build

Apple Silicon macOS, Xcode CLT only (no full Xcode needed):

```sh
# runtime shader compilation is the default path — no offline metallib needed
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # add -DCMAKE_PREFIX_PATH if deps are in a custom prefix
cmake --build build
./build/MetalBlackhole
```

A build recipe for this specific machine (cmake bootstrapped from source,
glfw/glm built into a `/tmp/toolchain` prefix) exists in the project memory;
the general recipe above is what a fresh machine should try first. There is
no offline `metal` toolchain on the dev machine — every launch compiles
`shaders/geodesic.metal` at runtime, which costs a one-time compile per
launch and is why `MTLLibraryOptimizationLevelSpeed` is set via a
documented ordinal cast in `src/main.mm`.

## 4. Key files

| File | Role |
|---|---|
| `shaders/geodesic.metal` (~3200 lines) | The whole GPU physics: Kerr-Newman RK4 tracer with null-constraint monitor + rescue, MP binary tracer (Dormand-Prince 5(4)), polarization transport, observer motion, lenses, per-pixel `shade_pixel()` + thin entry kernel |
| `src/main.mm` | App, runtime shader compile, camera paths, QA/bench/headless/export env plumbing |
| `tests/validate_physics.py` | The 41-test fp64 mirror suite. The mirrors (`trace_hmon`, `mp_trace_dp45`, `trace_polar`, …) are the SPEC, not just tests |
| `RENDERING_INVARIANTS.md` | **Read before touching the shader.** Every invariant that was paid for, incl. §8b/§8c field notes |
| `docs/FINAL_RUN.md` | The ordered runbook used for the final verification pass |
| `scripts/regress.sh`, `tests/exr_read.py`, `scripts/benchmark.sh` | Golden-image regression (byte-exact by default), standalone nonstandard-EXR decoder, GPU benchmark |

## 5. Invariants that must never be broken

Condensed; the full statements and their failure stories live in
`RENDERING_INVARIANTS.md`:

1. **fp32 drift floor**: the Kerr RK4's null residual cannot go below
   ~1e-5..2e-5 relative at healthy steps. Controller thresholds must sit
   above this — the rescue-first design (halve = rescue at 1e-4) is not a
   style choice, it is the measured floor.
2. **Bit-exact determinism**: same inputs → identical bytes. The QA clock is
   pinned; accumulation and export are pure functions. Any new codegen path
   must be checked for ULP-level divergence (kerr_rk4 vs kerr_rk4_pol was
   caught this way — one codegen, flag-gated arithmetic).
3. **Pol neutrality**: `BH_POL=1` must render byte-identically to `BH_POL=0`
   when no polarization is visible. The w-integration rides the same
   integrator with a flag.
4. **Budget-exhausted rays never paint sky** (both tracers). The undeflected
   fallback painted sky into the photon-ring region — the most wrong place.
5. **NaN guards must be magnitude comparisons** — `isnan`/`isinf` fold away
   under `MTLMathModeRelaxed` (measured).
6. **Spherical velocity components are meaningless until reconstructed
   through the BL hats** — never reintroduce `dot(beta_sph, rd_cart)`.
7. **`atan2(0,0)` returns garbage under relaxed math** — sign-preserving
   clamps where zero arguments are possible.
8. The mirror tests run in fp64 and verify MATH, not fp32 conditioning or
   PLUMBING. An expression that cancels in fp32 passes them (TEST 42). Plumbing changes need a
   plumbing-shaped check (the raw-triple frame bug survived TEST 34 through
   exactly this hole; the negative control in TEST 34 check 8 is the cure).

## 6. Known limitations (documented, accepted, NOT bugs)

- **1px polar streak** (O(a·CAP)) largely fixed by the Loop-7 quadrature;
  sub-pixel band remains for deep dips (θ_min < 1e-4).
- Runtime shader compile every launch (no offline metal toolchain on the
  dev machine); offline metallib path exists and is dependency-tracked.

## 7. Negative results worth knowing (do not re-try blindly)

- **Two rays per thread loses 7–23%** on Apple Silicon (measured both
  far-apart and adjacent pairing): the workload is occupancy-bound, not
  issue-bound. The per-pixel body is already extracted into `shade_pixel()`
  if a future scheme needs the shape.
- **Noise-adaptive controller thresholds** (capped and uncapped) were
  rejected twice: their apparent win came from disabling monitoring exactly
  where drift is most dangerous (whirlers, pole), and one "victory" was a
  decode bug counting disk hits as exhausted.

## 8. Suggested next work (for whoever picks this up)

- Offline metallib on a machine with full Xcode (removes per-launch compile,
  unlocks the offline optimizer).
- Camera-orbit animation in scene time as a product feature (the physics
  hook exists; Loop 14 made the path coherent with the observer velocity).
