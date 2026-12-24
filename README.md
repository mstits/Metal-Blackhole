# Metal Blackhole

A high-fidelity, real-time black hole visualization and learning tool for Apple Silicon via the Metal API. The engine integrates exact null geodesics per pixel in two different spacetimes — a single Kerr-Newman hole and an exact **Majumdar-Papapetrou binary** — renders either a Novikov-Thorne thin disk or an optically-thin plasma torus with full covariant radiative transfer, outputs true HDR on XDR displays, and includes a set of toggleable **learning lenses** — the same alternative visualizations researchers use in papers (photon-ring image orders, redshift maps, checkerboard lensing skies, EHT beam convolution) — validated against an fp64 analytic-GR suite (42 tests, 206 checks).
<img width="1312" height="940" alt="blackhole_screenshot" src="https://github.com/user-attachments/assets/98ee9e2e-913c-41ba-a067-f5cb44b1712f" />

---

## Table of Contents

- [Technical Highlights](#technical-highlights)
- [Learning Mode](#learning-mode)
- [Architecture](#architecture)
- [GPU Rendering Pipeline](#gpu-rendering-pipeline)
- [Physics Model](#physics-model)
- [Project Structure](#project-structure)
- [Controls](#controls)
- [Building](#building)
- [Presets](#presets)
- [Validation](#validation)
- [Security Considerations](#security-considerations)
- [Credits](#credits)

---

## Technical Highlights

### Core Physics & Metrics
- **Exact Kerr-Newman Metric:** Boyer-Lindquist coordinates, full mass + spin (`a`) + charge (`Q`). The charge enters every metric coefficient — the geodesic potentials, the camera tetrad, and the disk emitter — not just `Δ`.
- **Super-Hamiltonian Geodesic Integrator:** Carter-separated potentials with the momenta `(p_r, p_θ)` evolved by Hamilton's equations. Unlike the common `±√R, ±√Θ` root-tracking form, this passes smoothly through radial and polar turning points — the same choice the *Interstellar* renderer (DNGR) made for exactly this reason.
- **Past-Directed Backward Rays:** Each pixel traces the past-directed continuation of the *arriving* photon (`E = −1`), not its time-reverse — identical in Schwarzschild but essential in Kerr, where the time-reversed congruence mirrors every frame-dragging asymmetry and pairs the shadow's flattened side with the wrong Doppler side.
- **Adaptive RK4 Stepping:** Inverse-sum step controller (RAPTOR-style) with pole-proximity scaling and a stiffness term that resolves near-axis polar turning points — coarse in the far field, fine where photons whirl near the photon shell — wrapped in a **closed-loop null-constraint monitor**: the null residual 2H·Σ is *measured* every step (no metric inverse), shrinking the step above tolerance and re-projecting the momenta back onto the constraint surface after large drift, exactly as the MP tracer’s |ẋ| = E re-projection does.
- **ZAMO Camera Tetrad:** Zero-angular-momentum-observer frame, regular inside the ergosphere, with the full Kerr-Newman `g_tt`, `g_tφ`, `g_φφ` coefficients.
- **Signed Spin / Retrograde Disks:** `a < 0` renders a counter-rotating disk anchored at the **retrograde** ISCO (9M at extremal spin, vs 1M prograde), with a validity guard that emits nothing from spacelike orbits.
- **N-Body Gravity:** GPU velocity-Verlet leapfrog (KDK) at a **fixed physics timestep** (host-substepped), so orbital accuracy is independent of frame rate.
- **Dimensionless Units:** Length scale `rs = 2M`, with `M = ½` so `Δ = r² − r + a² + Q²` stays numerically well-conditioned.

### Spacetimes
- **Kerr-Newman (single hole):** mass + spin + charge, Carter-separated, past-directed congruence.
- **Majumdar-Papapetrou binary:** two extremally-charged holes in **exact** static equilibrium — a genuine solution of Einstein-Maxwell, not a superposition approximation (gravitational attraction is balanced by electrostatic repulsion). Null geodesics reduce to a strikingly simple exact form, `d²x/dλ² = (2/U)[E²∇U − (∇U·ẋ)ẋ]` with `U = 1 + Σ mᵢ/|x−xᵢ|`, and the camera setup is trivial (`ẋ = pixel direction`, `E = 1`). **There is no Carter constant here** — that is the point: the capture basin is a chaotic scatterer with a fractal boundary and self-similar "eyebrow" structures facing each companion. The Image-order lens renders the capture basins directly; the Checkerboard sky shows the lensing. Integration is **error-controlled**: a Dormand-Prince 5(4) embedded pair carries its own 4th-order error estimate per step, and the step size follows from the *measured* error under a geometry-tied absolute scale (`1e-3·r_min`) — closed-loop control where an open-loop heuristic cannot see the error it is accumulating, on exactly the fractal boundary where the error lands.

### Accretion Flow Models
- **Thin disk (optically thick):** Novikov-Thorne surface at the equator — the classic Luminet/EHT thin-disk image.
- **Volumetric torus (GRMHD-style):** an optically-thin plasma torus integrated with the covariant radiative-transfer equation `d(I_ν/ν³)/dλ = j_ν/ν² − (ν α_ν)(I_ν/ν³)`, with a non-Keplerian rotation law set by a specific-angular-momentum profile `l(R)` (the EHT code-comparison parameterization, Gold et al. 2020). Emissivity scales as `n²` (two-body/free-free), and self-absorption gives the flow a real photosphere. The Doppler asymmetry *emerges from the transport* rather than being applied by hand — at spectral index `α_s = −2` it cancels exactly, an identity the test suite verifies to machine precision.

### Rendering & Optics
- **Extended Dynamic Range:** a half-float drawable in extended-linear space with a tonemap that keeps the SDR look bit-for-bit below the knee and re-expands only the crushed highlights, so the Doppler-boosted inner limb genuinely emits ~2× above reference white on a Liquid Retina XDR panel instead of clipping to it.
- **Optically-Thick Novikov-Thorne Disk:** Page-Thorne flux `F ∝ (r_in/r)³(1 − √(r_in/r))` — zero at the ISCO (zero-torque boundary condition), peak at `(49/36) r_in`.
- **Physical Doppler Color:** A shifted blackbody is exactly another blackbody at `T_obs = g·T_emit`. The disk color comes from a baked Planck-spectrum → CIE → sRGB lookup, so the approaching limb genuinely turns blue-white and the receding limb red — no RGB tinting.
- **Correct Beaming Sign:** The g-factor is evaluated with the *arriving* photon's angular momentum (the backward-traced ray carries the opposite `L_z`), so the approaching limb brightens as `g⁴` — verified end-to-end by the test suite.
- **Photon Rings from Geodesics:** Higher-order images emerge naturally from the integrator; the Photon Ring Boost slider (0 = physical) amplifies `n ≥ 1` images for visibility.
- **Relativistic Observer Motion:** the camera itself can move: circular orbit (ZAMO with the exact Kerr-Newman orbital `Ω` at its radius) or radial infall/outflow at any speed up to 0.99c. Launch directions are aberrated (`d → [(d∥−β)+d⊥/γ]/(1−β·d)`), and a per-ray Doppler factor `D = γ(1+β·d')` is folded into every emitter's g — so an orbiting camera sees the disk light up in the forward direction and darken behind (searchlight), with the ISCO orbit giving β = 1/2 as an analytic sanity check. Transverse-look Doppler reduces to the textbook `1/γ`. The camera-plane stage is shared by BOTH spacetimes — the chaotic `BH_BINARY` scene gets the same aberrated launch directions and the same chromatic + bolometric sky Doppler. Env: `BH_OBSMODE`/`BH_OBSBETA`.
- **Light-Travel-Time Lens:** the integrator carries the coordinate-time integral `dt/dλ = [E·A − a(r−Q²)L]/(ΣΔ)` (Kerr-Newman, exact from the inverse metric) as a 6th RK4 state component — the image can be recolored by *when* its light left, exposing the photon-ring echo ladder (~16 rs per extra orbit) and the horizon's diverging coordinate delay live, at full frame rate.
- **Companion Stars with Occlusion:** N-body stars are sphere-intersected in world space from the ray's escape point — occluded by the disk and horizon, lensed by the geodesic bending, limb-darkened.
- **Temporal Accumulation AA:** Per-frame Halton subpixel jitter accumulates into a progressive supersample whenever the camera is static (reference-quality stills in ~64 frames); bounded history while the N-body animation runs.
- **Polar Relativistic Jets, Ergosphere Shimmer** (decorative, clearly gated).

### Projections & Export
- **Perspective**, **360° equirectangular** (2:1, for VR / spherical-video players), and **Mollweide** all-sky — a ray tracer gets these almost free, since only the pixel→direction mapping changes.
- **Reference stills:** an offline exporter renders at arbitrary resolution and projection with N accumulated jittered samples, independent of the window, and writes a **bit-exact scene-linear half-float OpenEXR**. The file holds true radiometric values with no tonemapping or UI baked in: a typical capture peaks near 28× reference white with ~26% of components above 1.0.
  - The EXR writer is vendored (`include/exr_out.h`, ~180 lines, libc + zlib) rather than using macOS ImageIO, which *can* write OpenEXR but runs pixels through an ICC transform first — measured here, that perturbs 35.5% of pixels and leaks nonzero values into channels whose source was exactly 0.0, so the shadow interior stops being exactly black. Disqualifying for reference data.
  - **Panoramas are levelled**: spherical projections lock the pole to the spin axis and put the image centre on the horizontal, because a viewer in a headset cannot roll or pitch to compensate for a baked-in tilt. They are also forced to 2:1.
  - Since ImageIO silently drops metadata from EXR, a panorama also gets a tonemapped 16-bit PNG companion carrying the **GPano XMP** so players recognise it as 360.

### Cinematic Suite
- **ACES Filmic Tonemapping** with exposure applied before all display-referred effects.
- **Auto-Exposure:** Mean log-luminance metering that excludes empty sky, targeting middle gray.
- **MPS Bloom** with a hue-preserving, exposure-consistent luminance threshold.
- **Anamorphic Flare, Vignette (toggleable), Film Grain** (applied after the tonemap, luminance-scaled, as real grain behaves).
- **Motion Blur** as an exponential accumulation in linear HDR.
- **Deterministic Camera Paths:** Orbit / Dolly-in / Plunge drive the spherical camera as a *pure function of path time* — start pose captured at the play transition, radius floors outside every KN horizon, zero apparent velocity at the eased ends. With `BH_OBSMODE=1` the orbit path's period auto-derives from the circular-orbit beta (`T = 2π·radius/βc`) so the turntable rides at exactly the physical orbit speed — the animated view is the movie a geodesic-riding observer actually sees, aberration and Doppler consistent with the path's own motion. UI: "Camera path" combo + Play/Restart/period; env: `BH_PATH`, `BH_PATH_PLAY`, `BH_PATH_PERIOD`.
- **Sequential Animation Export:** `BH_SEQ=N` renders N full-quality frames (still pipeline, `BH_SEQ_SPP` samples each, `BH_SEQ_W` wide) as scene-linear `seq_%04d.exr`, with the path advancing on the pinned 1/60 s cadence — the offline-video pipeline, deterministic run to run.
- **Golden-Image Regression:** `scripts/regress.sh` renders an 8-scene matrix headless (pinned clock, pinned pixel size, `BH_STAMP` deterministic filenames) and diffs each capture against a stored reference sample-by-sample with `tests/exr_read.py` — default tolerance **zero**: byte-identical is the steady state, and a non-zero diff always means something changed on purpose.

### Performance (Apple Silicon Optimized)
- **Triple Buffering** with a race-free auto-exposure readback (reads the slot the semaphore guarantees complete).
- **Precompiled `.metallib`** (dependency-tracked in the build; falls back to runtime compilation) with one consistent precision policy on both paths: relaxed math (Inf/NaN preserved), a documented 3× performance trade-off over safe math; full fast math is forbidden.
- **Adaptive stepping** typically converges rays in a few hundred steps. `scripts/benchmark.sh` times each frame from CPU encode to GPU completion at 1200×800. On an M4 Max: thin disk 14 ms at a = 0.9 and 13 ms at a = 0, volumetric torus 20 ms, Majumdar-Papapetrou binary 14 ms, closed-form thin disk 11 ms, time-delay lens 14 ms. The integrator before these features ran the thin disk in 6.4 ms, the torus in 10 ms and the binary in 6.5 ms; the difference pays for the null-constraint monitor, polarization transport, coordinate time, the polar-cap azimuth quadrature and the larger step budget.
- **Optional closed-form geodesics** (Gralla-Lupsasca elliptic integrals): evaluates equatorial crossings directly instead of stepping. Measured **4x faster on the raytrace** where the disk fills the frame (16.6 -> 3.9 ms/frame), and break-even on sky-dominated framings, since rays that miss the disk still fall back to RK4 and mixed threadgroups pay both. Agreement with the RK4 path: **0.018% of pixels differ in image order, all of them anti-aliased category edges** — that dual-path agreement is itself a validation of both.
- **SIMD-Reduced Metering:** one atomic per simdgroup.
- **ARC enabled** on the Objective-C++ sources (no per-frame leaks).

---

## Learning Mode

The **Learning** panel switches the renderer between the visualizations the research community actually uses. Lenses are exclusive full-screen remappings; overlays and physics switches stack on top of any lens.

| Kind | Control | What it teaches | Precedent |
|------|---------|------------------|-----------|
| Lens | **Standard** | The photographic image | Luminet 1979, DNGR |
| Lens | **Image order** | False-color by equatorial crossing count: n=0 direct, n=1 lensed far-side/underside, n=2 photon ring | Gralla-Holz-Wald 2019, EHT photon-ring papers |
| Lens | **Redshift map** | Diverging blue-white-red map of `g = E_obs/E_emit` at the first disk hit | Standard GRRT paper figure |
| Lens | **Checkerboard sky** | Lat-long checkerboard background exposes pure lensing; repeated patches = image orders | DNGR paint-swatch test, Bohn et al. |
| Lens | **EHT view** | Image convolved with a telescope restoring beam (FWHM slider in rs) through a radio colormap | EHT Paper IV |
| Lens | **Time delay** | Light-travel-time map: the coordinate time `t = ∫ (dt/dλ) dλ` accumulated along each traced ray (Shapiro + geometric delay), log-colormapped. Photon-ring echoes appear as nested equal-delay contours ~16 rs apart; the shadow renders as the *frozen star* — the horizon's diverging coordinate delay | Shapiro 1964; photon-ring echo structure (Stefanov et al.) |
| Lens | **Polarization** | False-color wheel of the observed linear-polarization angle (hue = E-vector angle on screen, value = polarization fraction): a screen-anchored reference 4-vector is parallel-transported along every geodesic (`dw^μ/dλ = −Γ^μ_{να} w^ν k̇^α`, full Kerr-Newman connection), and at each emission event the synchrotron E-vector of the toroidal magnetic field (`E ∥ n̂ × φ̂` in the local ZAMO frame) is compared against the transported reference — so face-on, the disk reads as the classic azimuthal E-ring; edge-on, the photon-ring fold flips the angle. Forces the RK4 tracer (the closed form can't transport w) | Kerr–Newman transport; EHT polarization maps (M87*, 2021/2024) |
| Switch | **Doppler/beaming** | Full `g⁴` / color-shift-only (the *Interstellar* convention) / off (Luminet bolometric) | DNGR Fig. 15 decomposition |
| Overlay | **Orbit markers** | Coordinate-space horizon, ergosphere, photon orbit, ISCO circles | Outreach "anatomy" diagrams |
| Overlay | **Critical curve** | Bardeen's analytic shadow boundary drawn over the live image — the rendered shadow edge must land on it | Bardeen 1973, EHT Paper VI |
| Overlay | **Geodesic fan** | 2D equatorial panel: parallel rays deflecting, orbiting, and being captured | Textbook figures, Müller's teaching tools |
| Overlay | **Spacetime grid** | Embedding-diagram gravity well (star-system scale) | Standard outreach visual |

Press **L** to cycle lenses. Every false-color lens draws its own colorbar legend and caption.

---

## Architecture

```mermaid
graph TD
    subgraph Host ["CPU Host (main.mm)"]
        GLFW["GLFW Window + Input"]
        CAM["Camera (Orbital)"]
        IMGUI["ImGui Control Panel<br/>+ Learning overlays"]
        UNI["Uniform Upload<br/>(Triple-Buffered)"]
        FAN["Geodesic-fan CPU mirror<br/>Bardeen critical curve"]
    end

    subgraph GPU ["Metal GPU Pipeline"]
        PHYS["N-Body Physics<br/>(fixed-dt substeps)"]
        RAY["Geodesic Raytracer<br/>(Hamiltonian RK4, adaptive)"]
        TA["Temporal Accumulation<br/>(jitter supersampling)"]
        BLOOM_EX["Bloom / EHT-beam Extract"]
        MPS["MPS Gaussian Blur"]
        LUM["Luminance Metering"]
        POST["Post-Processing<br/>(exposure → bloom → ACES)"]
        GRID["Grid Renderer"]
    end

    GLFW --> CAM --> UNI
    IMGUI --> UNI
    FAN --> IMGUI
    UNI --> PHYS --> RAY
    RAY --> TA --> BLOOM_EX --> MPS --> POST
    TA --> LUM --> POST
    TA --> POST
    POST --> DRAW(("Present"))
    GRID --> DRAW
    IMGUI --> DRAW
```

---

## GPU Rendering Pipeline

Each frame dispatches, in order:

1. **N-Body physics** — velocity-Verlet substeps at fixed `dt ≈ 9.3e4 s` (frame-rate independent).
2. **Geodesic raytrace** — full resolution, jittered, adaptive steps, → raw HDR.
3. **Temporal accumulation** — replace / progressive-supersample / motion-blur EMA, selected by camera state.
4. **Bloom or EHT-beam extraction** (half res) + **MPS Gaussian blur**.
5. **Luminance metering** (1 sample per 4×4 block, simd-summed, sky excluded).
6. **Post-processing** — exposure → bloom → flare → vignette → ACES → grain. False-color lenses bypass the photographic chain. There is no manual gamma in the shader: the drawable is extended-linear and the compositor applies the sRGB transfer function.
7. **Grid render + overlays + ImGui.**

### Raytracer Detail

Per pixel: decompose the jittered camera ray in the ZAMO tetrad → conserved quantities and initial momenta `(p_r, p_θ)` → adaptive RK4 on `(r, θ, φ, p_r, p_θ, t)` (the 6th state is the coordinate-time integral behind the time-delay lens). The traced ray is the **past-directed** continuation of the arriving photon, `E = −1`; the RHS is written in the general-`E` form (the same code path the fp64 test mirror and the host's geodesic-fan mirror use):

```
P       = E(r² + a²) − aL
B       = (L − aE)² + Q_C
R(r)    = P² − Δ B

dr/dλ   = Δ p_r / Σ
dθ/dλ   = p_θ / Σ
dφ/dλ   = [a(E(r − Q²) − aL)]/(ΔΣ) + L/(Σ sin²θ)
dp_r/dλ = [(R/Δ)' − Δ' p_r²] / (2Σ)
dp_θ/dλ = [−2a² sinθ cosθ + 2L² cosθ/sin³θ] / (2Σ)
```

with `Σ = r² + a²cos²θ`, `Δ = r² − r + a² + Q²`, and `E = −1` for camera rays. Turning points cost nothing — the momenta pass smoothly through zero. Equatorial crossings are detected by the sign flip of `cos θ` and interpolated to sub-step accuracy (valid for both crossing directions, so the disk renders correctly from below the plane). Disk hits terminate the ray (optically thick); escaped rays reconstruct a local exit direction for sky and star sampling. A polar-cap treatment handles the Boyer-Lindquist axis singularity: φ is frozen across the cap where RK4 cannot integrate the csc² rate, the π-per-axis-crossing part is replayed exactly, and the continuous sweep a non-crossing dip actually accumulates (~π/2 at the cap edge to ~π deep) is quadratured on each step's own RK4 stage points — dropping it left a 1-px streak along the projected spin axis (TEST 37).

---

## Physics Model

### Accretion Disk

| Property | Formula | Source |
|----------|---------|--------|
| Inner Edge | `r_in = max(r_isco, 1.2 r_+)`, signed-spin ISCO branch | Bardeen-Press-Teukolsky (1972) |
| Flux | `F ∝ (r_in/r)³ (1 − √(r_in/r))` — zero at ISCO, peak at `(49/36) r_in` | Page-Thorne |
| Temperature | `T = T_peak · F_norm^(1/4)` | Novikov-Thorne |
| Circular-orbit Ω | `Ω = √(Mr − Q²) / (r² + a√(Mr − Q²))`, signed `a` | Kerr-Newman circular geodesics |
| Emitter `U^t` | `1/√(−g_tt − 2g_tφΩ − g_φφΩ²)` (KN coefficients), no emission if spacelike | Four-velocity normalization |
| g-factor | `g = 1/(U^t(1 − Ω L_arr))` with `L_arr` the **arriving** photon's `L_z` | Cunningham 1975 |
| Observed color | Blackbody at `T_obs = g·T` via Planck×CIE LUT | Liouville / DNGR |
| Observed intensity | `F_norm · min(g⁴, 15)` (bolometric; cap keeps HDR in tonemap range) | Liouville invariant |
| Static Limit | `r_E(θ) = M + √(M² − a²cos²θ)` | Kerr |

### Spin/Charge-Dependent Structure (rs units)

| Feature | a=0 | a=0.9 | a=0.998 | a=−0.9 (retro) | Q=0.5 (RN) |
|---------|-----|-------|---------|----------------|------------|
| Horizon r₊ | 1.000 | 0.718 | 0.532 | 0.718 | 0.933 |
| ISCO | 3.000 | 1.160 | 0.618 | **4.359** | 3.000* |
| Photon orbit | 1.500 | 0.778 | 0.536 | 1.955 | **1.411** |
| Shadow b_c | 2.598 | 1.42–3.42 | D-shaped | mirrored | 2.484 |

*Kerr ISCO used for charged holes (documented approximation, floored at 1.2 r₊).
⁠†The rendered disk inner edge is additionally floored at `1.2 r₊` (zero-torque guard): at a=0.998 that floor (0.638) sits above the BPT ISCO (0.618), so the disk visibly starts there.

---

## Project Structure

```
metal_blackhole/
├── src/
│   └── main.mm                  # Metal engine, ImGui panel, overlays, N-body scene
├── shaders/
│   └── geodesic.metal           # All GPU kernels (raytrace, accumulate, post, physics, grid)
├── include/
│   ├── ShaderCommon.h           # Shared CPU/GPU struct definitions + lens/beaming enums
│   ├── Camera.h                 # Orbital camera controller
│   └── exr_out.h                # Vendored bit-exact OpenEXR writer (libc + zlib)
├── scripts/
│   ├── build_metallib.sh        # Offline shader precompilation (relaxed math, both paths)
│   ├── benchmark.sh             # GPU frame-time harness across the scene matrix
│   └── regress.sh               # Golden-image regression harness (byte-exact diffing)
├── tests/
│   ├── validate_physics.py      # 42-test physics validation suite (fp64 shader mirror)
│   └── exr_read.py              # EXR decoder + diff CLI (port of the in-suite decoder)
├── docs/
│   └── HANDOFF.md               # Campaign summary, verification gates, invariant contract
├── libs/imgui/                  # Dear ImGui (vendored)
├── RENDERING_INVARIANTS.md      # Critical shader invariants & lessons learned — read before touching the shader
├── CMakeLists.txt
└── README.md
```

---

## Controls

| Input | Action |
|-------|--------|
| **Left Click + Drag** | Rotate camera orbit |
| **Shift + Left Click + Drag** | Pan camera target |
| **Scroll Wheel** | Zoom in / out |
| **L** | Cycle learning lenses |
| **E** | Write the accumulated frame as a scene-linear EXR |
| **R** | Reference still: 4K, 256 accumulated samples → EXR |
| **3** | 360° panorama: 4096×2048 equirectangular, 128 samples → EXR |
| **P** | Capture screenshot (PPM) |
| **Escape** | Quit |

QA/scripting hooks (environment variables): `BH_QA=1` renders 100 frames, captures frame 90 (override with `BH_FATE_FRAME`), and exits; `BH_ELEV`, `BH_AZIM`, `BH_SPIN`, `BH_CHARGE`, `BH_LENS`, `BH_BEAMING`, `BH_OBSMODE` (0 static / 1 circular orbit / 2 radial infall / 3 radial outflow), `BH_OBSBETA` (v/c, clamped to [0, 0.99]; modes 2–3 use it directly, mode 1 derives β from the exact circular-orbit condition at the camera's radius — except in the MP-binary scene, where mode 1 falls back to azimuthal drift at this speed), `BH_OVERLAYS=mcfg`, `BH_MODEL` (0 thin / 1 volumetric), `BH_ALPHA`, `BH_ABSORB`, `BH_JETS`, `BH_NOEDR`, `BH_NODISK` (bare-geodesic renders — the silhouette the fp64 mirror compares against), `BH_BINARY=<separation>`, `BH_M2`, `BH_PROJ` (0/1/2), `BH_RADIUS` (in units of `r_s`, clamped to [1.05, 2000]), `BH_ROUT` (escape radius), `BH_ANALYTIC` (Gralla-Lupsasca closed-form path), `BH_POL` (polarization transport; implied by the LENS_POLARIZATION lens and forces the RK4 tracer), `BH_SEQ` (export N still-pipeline frames as seq_%04d.exr; `BH_SEQ_SPP`, `BH_SEQ_W`/`BH_SEQ_H` control quality; disables `BH_QA`), `BH_PATH` (1 orbit / 2 dolly-in / 3 plunge) with `BH_PATH_PLAY`, `BH_PATH_PERIOD`, `BH_STAMP` (deterministic capture filename stem for `scripts/regress.sh`), `BH_EXR`, `BH_PANO`, `BH_PANO_W`, `BH_STILL`, `BH_STILL_W`, `BH_STILL_H`, `BH_REFINE_TOL` (clamped to [1e-4, 0.5]), `BH_FATE_DEBUG=1` (diagnostic fate map: R = ray fate/4 — 0 budget-exhausted, 0.25 captured, 0.5 escaped, 0.75 disk hit, 1.0 absorbed — G = first non-finite stage/6 in the Kerr path, whirl crossings/8 in the MP-binary path, B = final non-finite; UI suppressed, replace-mode blending). Extended probe modes replace R/G/B
  with per-ray telemetry at a chosen step or the final state (mode `2`: fate +
  step count + minimum r; modes `3`–`9` and `A`–`G`: conserved quantities,
  step-20/60/1199/1200-1202 snapshots, wall-zone step counts, h_scale and
  residual telemetry — encodings documented inline in `geodesic.metal`'s
  output block), `BH_HEADLESS=1` (render offscreen into a private texture: captures work with the display asleep or locked, and the render size is pinned to 1200×800 regardless of the display's scale factor, so pixel-level regression captures are deterministic), `BH_SHOT_DIR` override state for reproducible captures. Captures report the peak linear value and the display's EDR headroom. All numeric env inputs are clamped before they reach the renderer. `BH_BENCH=1` instead runs a 150-frame timing pass (30-frame warmup discarded, serialized command buffers) and prints one machine-parseable `BENCH` line — `scripts/benchmark.sh` sweeps the whole scene matrix with it.

Headless runs keep the window hidden. To reduce GPU use while you work, run
`BH_BACKGROUND_QA=1 taskpolicy -b bash scripts/regress.sh` with existing
reference images. This gives the suite background priority and adds a 100 ms
pause per frame in headless QA mode. Interactive rendering and benchmarks
are unaffected by the pause.

---

## Building

### Requirements
- macOS with Apple Silicon (M1–M4)
- `cmake` ≥ 3.16
- `glfw` and `glm` (via Homebrew or vcpkg)
- Xcode (for precompiled `.metallib`; optional — falls back to runtime compilation)

### Build & Run
```bash
brew install cmake glfw glm

mkdir build && cd build
cmake ..
make

./MetalBlackhole
```

Shader edits are dependency-tracked: `make` refreshes the `.metallib` **and** the runtime-compile fallback copies.

---

## Presets

| Preset | Spin (a) | Charge (Q) | Notes |
|--------|----------|------------|-------|
| **Schwarzschild** | 0.0 | 0.0 | Pure GR baseline |
| **Kerr** | 0.7 | 0.0 | Frame dragging |
| **Extreme Kerr** | 0.998 | 0.0 | Near-maximal spin + jets |
| **Charged (RN)** | 0.0 | 0.5 | Reissner-Nordström (r_ph = 1.411 rs) |
| **Kerr-Newman** | 0.6 | 0.3 | Full KN metric |
| **Cinematic** | 0.85 | 0.0 | All visual effects + grid |
| **EHT M87\* view** | 0.9 | 0.0 | 17° inclination, beam-blurred EHT lens |
| **MP binary** | — | extremal | Two exact-equilibrium holes; fractal capture basins |
| **Volumetric torus** | 0.9 | 0.0 | GRMHD-style optically-thin plasma flow |
| **Luminet 1979** | 0.0 | 0.0 | Near edge-on classic view |

Spin and charge are jointly clamped to `a² + Q² ≤ 1` (no silent naked-singularity renders).

---

## Validation

```bash
python3 tests/validate_physics.py
# Expected: every check passes (0 failed). The pass count is dynamic —
# several checks run inside loops over parameter grids — so there is no
# fixed number to quote. Without the built app the end-to-end TEST 31
# (rendered shadow boundary) skips itself; everything else is a pure fp64
# mirror: polarization algebra (TEST 32), transport integration incl. the
# spatial-reprojection Case E (TEST 33), relativistic observer motion
# (TEST 34), error-controlled MP integration (TEST 35), the Kerr
# null-constraint monitor + rescue (TEST 36), the polar-cap azimuth
# quadrature (TEST 37), the Wien-covariance star tint (TEST 38), the star
# sprite anti-moiré structure (TEST 39), the budget second wind (TEST 40),
# the critical capture parameter b_c for spin + charge (TEST 41),
# and fp32 conditioning of the wall and residual (TEST 42).
```

The suite mirrors the shader integrator in double precision (same ZAMO Kerr-Newman tetrad, same Hamiltonian RHS, same adaptive controller) and verifies it against closed-form GR:

| § | Test | Reference |
|---|------|-----------|
| 1 | Kerr **and** Kerr-Newman horizons, extremal RN | closed form |
| 2 | BPT ISCO, prograde **and retrograde** branches (9M limit) | BPT 1972 |
| 3 | Photon-sphere instability — a genuinely dynamical test | null geodesic condition |
| 4 | Capture boundary bisection: `|L| = √27/2` to 1e-6 | critical impact parameter |
| 5 | **Exact Darwin deflection** at b = 3…10 rs to ~1e-5 (through periapsis) | Darwin 1959 quadrature |
| 6 | RN photon sphere + traced RN capture cross-section | closed form |
| 7 | **End-to-end Doppler sign**: approaching limb g>1 from first principles | catches inversion bugs |
| 8 | Cunningham ISCO limb extremes: g = √2, √2/3, 1/√2 exactly | Cunningham 1975 |
| 9 | Carter constant (from **evolved** p_θ) + null-norm drift, on **strong-field** photon-shell grazes | genuine conservation |
| 10 | KN circular-orbit Ω: closed form vs numerical geodesic condition | metric derivatives |
| 11 | ZAMO frequency, static limit r_E(θ) | exact Kerr |
| 12 | Disk visible from below the plane (ascending-crossing regression) | — |
| 13 | **Traced shadow boundary = Bardeen critical curve** (a=0.9, both sides) + shadow-flattening/Doppler-side pairing | Bardeen 1973 |
| 14 | Adaptive-integrator self-convergence | step-halving |
| 15 | Page-Thorne flux shape (zero at ISCO, peak at 49/36 r_in) | Page-Thorne |
| 16 | Accuracy at the **exact shipped GPU step constants** (honest gates) | Darwin quadrature |
| 17 | Through-the-pole continuation (φ jumps by π across the axis) | BL chart continuation |
| 18 | **Volumetric Doppler-cancellation identity** at α_s = −2 (machine precision, with an α_s = 0 asymmetry control) | Gold et al. 2020 Test 2 |
| 19 | Radiative-transfer limits: absorption dims monotonically; optically-thick intensity saturates at the source function `S = J/A` | transfer equation |
| 20 | **MP single hole = extremal Reissner-Nordström**: critical impact parameter `b = 4m` to 3×10⁻⁸ — reached through a completely independent formulation from the Carter-separated path that gets the same number in §6 | exact solution |
| 21 | MP binary: `L_x` conserved, `\|ẋ\| = E` drift < 1e-6 (measured, not re-projected in the mirror), and exact `x → −x` reflection symmetry for equal masses | conservation / symmetry |
| 22 | Wide-separation limit: each hole's shadow → the isolated `4m` value to 1 part in 10⁴ | asymptotics |
| 23 | **Extremal-charge signature in the deflection**: MP-traced bending matches the exact extremal-RN quadrature to 1.1×10⁻⁴, and the second-order coefficient is `3π` — not Schwarzschild's `15π/4` | Darwin-type quadrature |
| 24 | Photon-ring **Lyapunov exponent** `γ = E/(√2 m)` to 1.7×10⁻⁴ — the rate that sets how fast successive photon-ring images demagnify | closed form |
| 25 | **Equatorial crossing radii vs independent 40-digit ground truth** — 9 fixtures (Schwarzschild, Kerr to a/M=0.998, Kerr-Newman, Reissner-Nordström, a captured ray, a close camera) matched to ≤1.3×10⁻⁶, with no shared code between the reference and the integrator under test | Gralla-Lupsasca closed form + quadrature arbiter |
| 26 | **MP binary certified at the exact shipped GPU configuration** (error-controlled Dormand-Prince 5(4): rtol 1e-6, geometry-tied absolute scale, 7200-eval budget): capture radius, `L_x` conservation, `\|ẋ\| = E`, exit direction vs the fp64 mirror — closes the gap between idealized and shipped tolerances | measured, per-finding gates |
| 27 | **Coordinate-time integral** (the time-delay lens): end-to-end Shapiro delay vs exact Schwarzschild quadrature (4e-12 relative, verified 4th-order), and `g_tt·ṫ + g_tφ·φ̇ = p_t` with the null condition preserved in full Kerr-Newman to ~1e-16/1e-10 | exact quadrature + inverse-metric identity |
| 31 | **Image-space shadow boundary, rendered app vs the fp64 mirror**: the app's own fate encoding (headless, bit-exact EXR) measured along the projected spin axis for a spin/charge grid — Schwarzschild, charged (Q=0.6), Kerr a=0.5, KN a=0.9/Q=0.3 — against mirror-bisected critical rays from the exact camera the app printed; plus the a=0.9 Bardeen D-shape's horizontal extremes (prograde/retrograde photon impact parameters differ ~2.4×) against the mirror's horizontal bisection. Bare geodesics on both sides (`BH_NODISK`): with the disk on, frame dragging swings near-critical vertical rays through the disk annulus before the plunge, and the occluded silhouette is a different (also correct) boundary | end-to-end vs fp64 mirror |
| 32 | **Polarization transport algebra**: the shader's collapsed Christoffel assembly (directional derivatives D, t/φ cross couplings P/Q, r/θ cross term X) against a brute-force central-difference connection with all index loops explicit, over 24 random Kerr-Newman states; transport invariants d(w·k) = d(w·w) = 0; exact Schwarzschild Christoffel spot values (Γ^r_tt k^t, Γ^θ_rθ k^θ, Γ^r_θθ k^θ) | brute-force connection + exact values |
| 33 | **Polarization transport integration**: combined geodesic+transport RK4 along real lensed geodesics vs the brute-force connection integrated independently at matched converged steps (cos angle of final w); totally-geodesic checks — equatorial Kerr keeps w^θ = 0, meridional Schwarzschild keeps w^φ = 0; w·k and w·w conserved end to end; null-launch regression — `zamo_init` normalizes non-unit ray directions so the launched momentum satisfies H = 0 to 1e-12 (a non-unit direction integrates a timelike geodesic; the momentum RHS is exact only on the null surface) | independent integrator + geometry |
| 34 | **Relativistic observer motion**: the launch-site aberration map (camera-plane) against a full independent 4-vector Lorentz transform of the arriving photon momentum; the per-ray Doppler ratio D_obs = γ(1+β·d̂) against E′/E contracted in the ZAMO frame; the solid-angle law dΩ_ZAMO/dΩ_obs = (1+β·d̂)²/(1−β²) (forward expands ×4 at β=0.6); the KN circular-orbit camera velocity against the exact Ω(r) and an ISCO spot value β = 1/2; sky D⁴ bolometric scaling; frame-reconstruction consistency — the host's spherical-component velocity rebuilt through the BL hats must equal the local-frame aberration back-projected to Cartesian, and the raw spherical triple dotted against Cartesian rd must DIFFER off-axis (the Loop-10 frame-defect control) | exact Lorentz algebra + KN circular orbits |
| 35 | **Error-controlled MP integration (DP45)**: exit directions vs a converged fine-step reference on a 32-ray grid; rtol-halving convergence; time-reversal roundtrip through the binary field (smooth rays — chaotic whirl excluded by design); light-travel-delay convergence under step refinement; bit-exact determinism of repeated runs; error-estimate boundedness and trapped-ray fraction at the shipped budget (gates measured for the predecessor RK4 — recalibrated at the first full run) | self-convergence + reversibility |
| 36 | **Kerr null-constraint monitor + rescue**: the residual identity 2H·Σ = Δp_r² + p_θ² − R/Δ − Θ closed back onto the step size — monitored whirl-ray residual pinned ≤ 1e-6 while the unmonitored control quantifies the drift; winding accuracy vs a tiny-step monitored reference; exact single-projection rescue of a deliberately non-null state (residual → < 1e-12 with (E, L, Q_C) untouched); bit-exact neutrality on healthy rays that never leave the constraint surface | constraint-surface self-convergence |
| 37 | **Polar-cap azimuth quadrature**: the shipped cap freeze assumed a non-crossing dip sweeps the azimuth by zero — it sweeps by ~π/2 at the cap edge to ~π deep (the 1-px streak along the projected spin axis). The fix quadratures dφ/dλ on the step's own RK4 stage points (θ is non-stiff even where φ is not). Test: exit φ vs a freeze-free tiny-step reference at matched fine eps; crossing rays unchanged (π-replay preserved, expectation corrected for entry-coincident crossings); exit φ tracks the reference continuously across the cap edge; bit-neutrality for far-from-pole rays; the Schwarzschild dip sweep is O(1) rad — the old "exact in spherical symmetry" claim held only for crossings | freeze-free tiny-step reference |
| 38 | **Wien covariance (star Doppler tint)**: the chromatic law behind the sky's `T → D·T` shift — B_ν(D·T)(ν) = D³·B_ν(T)(ν/D) exact to 1e-11 over a T/D/ν grid; the blue/red radiance ratio strictly increases with D (approaching = bluer) for any photosphere; the frequency-integrated spectrum scales as D⁴ — the tint and the bolometric factor are two halves of one law | Planck-law identity |
| 39 | **Star sprites (anti-moiré structure)**: the procedural stars are smooth Gaussian sprites (hashed sub-cell centers) accumulated over the 27-cell neighborhood instead of binary cell hits. Structure verified with a synthetic single-star field: continuity across a cell face (bounded gradient vs the old full-peak block step), both-side visibility at the face, exactly-once accumulation vs the analytic sprite, and isotropy on a circle crossing the grid (constant to roundoff vs the old step function) | synthetic-field structure |
| 40 | **Kerr budget second wind**: the step budget (1200) doubles at most twice (to 4800) for any ray that reaches it unbroken, and budget-exhausted rays no longer render as sky at the undeflected direction — foreground emission only, matching the MP branch's convention. Verified on the actual fate-0 family (pole-skimming rays, which the controller starves near the BL pole): the straggler band exists at the shipped step scale, the extension strictly increases the resolved count, the still-exhausted deep band confines itself to the smallest miss distances, and rays terminating inside the first budget are bit-identical under the extension | fate-boundary bisection-free pole-dip sweep + bit-neutrality |
| 41 | **Critical capture parameter b_c for spinning AND charged holes**: the unstable photon orbit's b = |L| from a 2D Newton double-root solve of the radial potential R = P² − Δ(L−aE)² (no transcribed closed forms — continuation from the Schwarzschild seed; reproduces r_ph = 1.5 rs, b_c = 3√3/2 exactly, and the Reissner-Nordström closed form at a=0, Q≠0), cross-checked branch-by-branch (prograde/retrograde) against the mirror tracer's bisected capture boundary with the conserved L taken from zamo_init — the whole conserved-quantity chain including the charge terms in Δ, unpinned for Q ≠ 0 until now | double-root Newton + tracer bisection, subextremal only |
| 42 | **fp32 conditioning**: the polar-wall angle evaluated with every operation rounded to fp32 matches fp64 to 1e-6 (the textbook root is the failing control), the null residual stays small where p_r and p_θ turn together, and the app itself leaves at most 100 of 960,000 rays unresolved at a = 0.9 | fp32 rounding + app fate map |

---

## Security Considerations

- A precompiled `.metallib` is preferred at startup when present; otherwise the shader compiles from source at launch (the fallback also covers CLT-only machines). The metallib is not code-signed; it is loaded only from the application's own directory.
- All GPU uniforms clamped at the CPU→GPU write site; spin/charge jointly clamped to the black-hole family; environment-variable inputs (camera radius, refine tolerance, export sizes) clamped before reaching Metal.
- All capture files — PPM screenshots and EXR stills alike — open with `O_CREAT|O_EXCL|O_NOFOLLOW` (no symlink clobbering, no overwrites), and any failed or partial write is unlinked so a truncated file is never mistaken for a reference capture.
- Build enables `-Wall -Wextra -Wformat-security -fstack-protector-strong`; the project's own sources compile warning-free.

---

## Credits

Built by [mstits](https://github.com/mstits).
