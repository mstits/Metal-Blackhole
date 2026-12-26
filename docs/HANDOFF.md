# Maintenance handoff

## Current implementation

Start with [the renderer architecture](ARCHITECTURE.md) for the CPU/GPU boundary and solver decisions. The [capture guide](QA.md) covers headless runs and file formats. See [the validation index](VALIDATION.md) for the checks behind the numerical claims.

| Area | Current behavior | Scope |
| --- | --- | --- |
| Rendering | Interactive Metal drawable or hidden 1200 × 800 QA target | The interactive framebuffer follows display scaling. Still exports use independent textures. |
| Physics | Kerr-Newman RK4 with optional analytic disk hits, or static Majumdar-Papapetrou binary | The binary has its own tracer. Orbiting companion stars do not alter the metric. |
| Sampling | Live temporal history and separate adaptive still accumulation | Nominal export budgets can differ from per-pixel work. |
| Builds | Offline Metal library with runtime source fallback | Telemetry probes compile the instrumented source. |
| Verification | 39 numbered groups, including app probes in 31 and 42, plus eight image comparisons | A zero-failure summary can include skipped app checks. |

## Branch and build verification

On 2026-12-24 UTC, [Metal-Blackhole](https://github.com/mstits/Metal-Blackhole)
advertised one branch, `main`. Local `main` and `origin/main` both pointed to
[`b9a3931`](https://github.com/mstits/Metal-Blackhole/commit/b9a3931995af8488b5a18657fe22ec3467ae2f80)
before this documentation update. Git found zero commits ahead or behind and
no unmerged local or remote branches. No merge commit was needed.
`origin/HEAD` is a symbolic reference to `origin/main`.

### Changes and evidence

| Revision | What changed | Verification |
| --- | --- | --- |
| `10a6fa0` | Starting revision | The physics suite passed 206 checks across 39 groups. Eight local reference images were recorded before the window changes. |
| `b678af9` | Headless runs hide the GLFW window and skip menu bar activation. Optional background QA pauses 100 ms per frame. | All eight scenes matched the earlier captures at zero tolerance. During three spot checks, macOS reported no visible renderer window and the app did not have focus. |
| `b9a3931` | The shader build retries with the default Metal toolchain. The regression script reports renderer errors and checks reference writes. | The Release build succeeded. The shader library matched the previously verified binary byte for byte. All 2,880,000 thin-disk RGB samples matched. Simulated renderer failure and missing capture both failed the test as expected. With offline tools unavailable, the script removed a stale library and selected runtime compilation. |
| `3937c27` | Documentation baseline for the architecture audit. | The hidden thin-disk example reproduced both the PPM and EXR byte for byte. The orbit example produced three distinct 512 × 288 EXRs with finite RGB samples. |
| `f51ade1` | Full Release verification on 2026-12-26 UTC | [206 physics checks passed with no skips and all eight images matched at zero tolerance](VALIDATION.md#full-run-2026-12-26). |

The eight scenes covered both disk models, polarization, time delay, ring
order, the binary and two observer motions. The comparisons used local
captures from the same Mac. They show that the window changes preserved
rendered output. The physics suite checks the numerical model separately.
The full run at `f51ade1` extends the initial single-scene check of the
build-script update to all eight scenes and the complete physics suite.

### Recheck branch coverage

Run these commands from the repository root with `main` checked out. The
fetch updates remote-tracking references without changing working files.

```bash
git fetch origin '+refs/heads/*:refs/remotes/origin/*'
git ls-remote --heads origin
git rev-list --left-right --count main...origin/main
git branch --all --no-merged main
```

The counts show local-only and remote-only commits, respectively. Two zeros
mean the tips agree. The last command lists branches with commits outside
local `main`. Compare those names with the live GitHub branch list because
local tracking references can remain after a branch is deleted.

See [Building](../README.md#building) for the Release build and the
[QA guide](QA.md) for hidden captures, reference images and test commands.

---

## Historical campaign — 22 correctness and performance loops

The sections below describe the work from the closed-form geodesics
baseline (#10) through the physics and rendering campaign (#11). The
benchmark numbers and validation results refer to that campaign.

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
slowdown (RENDERING_INVARIANTS.md, section 4 and 8b item 5). Final state: **39 groups / 206 checks passed, thin disk 14 ms/frame at 1200×800** (6.4 ms before
these features).

## 2. Verification status (as of handoff)

| Gate | Command | Status |
|---|---|---|
| Physics suite | `python3 tests/validate_physics.py` | **39 groups / 206 checks, 0 failed** |
| Golden regression | `bash scripts/regress.sh ./build/MetalBlackhole` | Eight scenes matched their own recordings in three runs (repeatability) |
| Benchmark | `bash scripts/benchmark.sh ./build/MetalBlackhole` | thin Kerr 14 ms · Schwarzschild 13 ms · torus 20 ms · MP binary 14 ms · closed-form 11 ms · time-delay 14 ms (1200×800) |
| QA smoke | [Hidden capture recipe](QA.md#capture-a-frame) | f60/f90 stable, captures clean, peak/headroom reported |

Benchmark numbers are quiet-machine numbers; the physics suite running
concurrently inflates them badly (mp-binary 11 → 20 ms was measured).
Golden references live in `./regress_ref/` (gitignored — they are
per-machine; record them with `scripts/regress.sh --update` from a build you
trust, not from the change under test).

## 3. Build

Follow the [Release build instructions](../README.md#building) from the
repository root. CMake stages the runtime shader sources and attempts to
build `geodesic.metallib`. The startup log reports whether the app loaded
the precompiled library. Diagnostic fate probes compile from source.

See the [QA guide](QA.md) for a single hidden capture, lower-load test runs
and per-machine reference images.

## 4. Key files

| File | Role |
|---|---|
| `shaders/geodesic.metal` (~3200 lines) | The whole GPU physics: Kerr-Newman RK4 tracer with null-constraint monitor + rescue, MP binary tracer (Dormand-Prince 5(4)), polarization transport, observer motion, lenses, per-pixel `shade_pixel()` + thin entry kernel |
| `src/main.mm` | App, runtime shader compile, camera paths, QA/bench/headless/export env plumbing |
| `tests/validate_physics.py` | Numerical mirrors, single-precision checks and rendered probes |
| `RENDERING_INVARIANTS.md` | **Read before touching the shader.** Every invariant that was paid for, incl. §8b/§8c field notes |
| `scripts/regress.sh`, `tests/exr_read.py`, `scripts/benchmark.sh` | Exact decoded sample comparisons, project EXR reader and frame timing |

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
3. **Pol neutrality**: `BH_POL=1` must render byte-identically to a run with `BH_POL` unset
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
8. Double-precision mirrors can miss single-precision cancellation. Test 42 exercises fp32 explicitly. Check host and shader conventions together, as in the negative control for observer motion in test 34.

## 6. Known limitations

- **1px polar streak** (O(a·CAP)) largely fixed by the Loop-7 quadrature;
  sub-pixel band remains for deep dips (θ_min < 1e-4).
- The charged disk uses a Kerr ISCO approximation. The host floors the inner edge at 1.2 times the horizon radius.
- The binary models a static equilibrium. It does not simulate an inspiral.
- Adaptive stills and live frames use different accumulation paths. Compare like outputs when diagnosing a mismatch.

## 7. Negative results worth knowing (do not re-try blindly)

- **Two rays per thread loses 7–23%** on Apple Silicon (measured both
  far-apart and adjacent pairing): the workload is occupancy-bound, not
  issue-bound. The per-pixel body is already extracted into `shade_pixel()`
  if a future scheme needs the shape.
- **Noise-adaptive controller thresholds** (capped and uncapped) were
  rejected twice: their apparent win came from disabling monitoring exactly
  where drift is most dangerous (whirlers, pole), and one "victory" was a
  decode bug counting disk hits as exhausted.

## 8. Before changing the renderer

1. Record trusted EXRs on the target machine and keep them separate from the candidate build.
2. Read the [invariants](../RENDERING_INVARIANTS.md) and [failure history](../MISTAKES.md) for the affected path.
3. Build Release and run the [physics suite](../README.md#validation). Confirm the app probes ran.
4. Compare the eight scenes against the saved references. Record the revision, toolchain, scene and sample differences for any intended output change.
5. Measure performance separately on an idle machine. For UI or packaging changes, check the interactive window and the staged runtime files independently.
