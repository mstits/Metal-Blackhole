# How Metal Blackhole renders a frame

[Build and run](../README.md#building) · [Capture a frame](QA.md#capture-a-frame) · [Test index](VALIDATION.md#test-index) · [Rendering invariants](../RENDERING_INVARIANTS.md)

The host owns the camera, timing, simulation settings and Metal resources. A compute kernel traces each pixel. The frame then splits into an accumulated image for measurement and a display image for viewing. High-resolution stills use a separate sampling loop.

| Question | Start here |
| --- | --- |
| What gets built and copied? | [CMake targets](../CMakeLists.txt) and [Metal compiler selection](../scripts/build_metallib.sh) |
| Who owns input, time and resources? | [main, MetalEngine and exportStill](../src/main.mm) and [Camera](../include/Camera.h) |
| Which values cross the CPU/GPU boundary? | [Shared structures and enums](../include/ShaderCommon.h) |
| Where do light paths and image processing run? | [Metal kernels and shade_pixel](../shaders/geodesic.metal) |
| How are reference images written and measured? | [EXR writer](../include/exr_out.h), [decoder](../tests/exr_read.py) and [regression harness](../scripts/regress.sh) |

## Shader selection

```mermaid
flowchart TD
    Inputs["Header and shader"] --> Stage["Stage both beside the app"]
    Stage --> SDK{"SDK available?"}
    SDK -->|Yes| Compile["Compile and link library"]
    SDK -->|No| Default{"Default tools work?"}
    Default -->|Yes| Compile
    Default -->|No| Clear["Remove any stale library"]
    Compile -->|Success| Start["Start MetalEngine"]
    Compile -->|Error| Fail["Fail the build"]
    Clear --> Start
    Start --> Choice{"Usable library and no probe?"}
    Choice -->|Yes| Ready["Create Metal pipelines"]
    Choice -->|No| Source["Compile staged source at launch"]
    Source --> Ready
```

The probes check the linker location and compile a trivial input. A real shader error after a successful probe ends the build. Keep the two staged source files with the executable even if a library is present. `BH_FATE_DEBUG` forces source compilation to enable telemetry. Both compile paths request relaxed math where available and fall back to stricter arithmetic on older tools.

## Frame scheduling

```mermaid
sequenceDiagram
    participant H as Host
    participant S as Frame slot
    participant G as Metal GPU
    participant T as Output target
    H->>S: Wait for a free slot and read meter from N minus 3
    H->>S: Clear meter and upload frame N state
    H->>G: Commit commands for frame N
    opt Gravity enabled and positive time step
        G->>G: Drift and force kick for each substep
    end
    G->>G: Trace rays and accumulate HDR
    opt Bloom or telescope beam
        G->>G: Downsample and apply Gaussian blur
    end
    G->>S: Store luminance for later reuse
    G->>T: Post-process and draw enabled overlays
    opt Capture requested
        G->>G: Copy accumulation or display target to readback
    end
    G-->>H: Completion releases a slot
```

The three in-flight slots protect uniforms and meter readback. Exposure for frame N uses a completed measurement from N−3. Reading the immediately preceding frame could race the GPU. Two alternating textures hold image history separately from those slots.

- **Time and motion.** Interactive frames use elapsed time. QA and sequence runs advance by 1/60 second per frame. For companion bodies, the host divides the scaled interval into 1–32 velocity-Verlet substeps, targeting at most 93,000 simulated seconds per step. These bodies do not drive the two-hole metric.
- **Sampling.** Halton jitter supplies subpixel samples. A changed view normally replaces history. Motion blur can retain valid history across changes. Static accumulation reaches a minimum new-frame weight of 1/256. Animated scene content raises that minimum to 0.1. Fate diagnostics use replacement.
- **Display.** Standard and checkerboard views use exposure, optional bloom, flare and vignette, then the ACES-style curve and optional grain. The EHT view repurposes the half-resolution Gaussian blur as an unthresholded telescope beam. Image order, redshift, delay and polarization take the false-color path. The compositor applies the display transfer function.
- **Presentation.** Interactive frames use a Metal drawable. Headless frames use a private texture at 1200 × 800. QA hides the control panel and usually the overlays. A live EXR reads accumulation before post-processing. A PPM reads the final target after compositing. An EHT EXR therefore lacks the displayed telescope blur and color map.

## Choosing a light path

```mermaid
flowchart TD
    Pixel["Jittered pixel and projection"] --> Launch["Camera basis and observer aberration"]
    Launch --> Metric{"Spacetime"}
    Metric -->|Binary| MP["Binary DP5/4"]
    MP --> Basin["Capture basin, flight time or lensed sky"]
    Metric -->|Single hole| KN["Kerr-Newman launch"]
    KN --> Eligible{"Analytic eligible?"}
    Eligible -->|Yes| Cross{"Disk hit?"}
    Cross -->|Yes| Surface["Shade first thin-disk hit"]
    Cross -->|No| RK["Adaptive Hamiltonian RK4"]
    Eligible -->|No| RK
    RK --> Transfer["Disk, plasma, foreground and ray fate"]
    Surface --> Sample["Pixel sample"]
    Transfer --> Sample
    Basin --> Sample
```

**Projection and motion.** Perspective, equirectangular and Mollweide projections construct different initial directions. The observer velocity is expressed in the local spherical basis. The shader reconstructs it in Cartesian coordinates before computing aberration and the observer Doppler factor `D_obs`. This step precedes both tracers. A camera path changes position over time. Observer mode changes the measured light at that position.

**Single hole.** The zero-angular-momentum observer (ZAMO) frame defines the local launch basis. The optional analytic path evaluates up to eight equatorial crossings for an enabled thin disk without jets. Time delay needs the coordinate-time integral, and polarization needs a transported reference vector. Both require RK4. A missed annulus or unsupported camera position also returns to RK4. The ordinary integration budget grows from 1,200 to 2,400 and then 4,800 steps for unresolved rays. A null-residual monitor detects drift. See [the numerical safeguards](../RENDERING_INVARIANTS.md).

**Binary.** The two extremally charged sources remain in static equilibrium. The shader integrates in the Majumdar-Papapetrou field with a Dormand-Prince 5(4) error estimate, a limit of 1,200 attempts and a 7,200-evaluation budget. Both tracers distinguish exhausted rays from escaped rays. Only an escape can reveal the background sky.

## Units and notation

The controls specify spin `a/M` and charge `Q/M`. The solver measures distances in Schwarzschild radii, `rs = 2M`. In the equations below `M = 0.5`, `a = spin/2` and `Q = charge/2`. The host limits charge to keep the sum of squared control values at most one. The Carter constant `Q_C` is independent of electric charge.

## Single-hole integration

The numerical path derives conserved quantities and initial momenta from the local ray. Adaptive RK4 evolves position, momenta and coordinate time. The ray continues the arriving photon into the past with `E = −1`. The last equation supplies the time-delay lens.

```
P       = E(r² + a²) − aL
B       = (L − aE)² + Q_C
R(r)    = P² − Δ B

dr/dλ   = Δ p_r / Σ
dθ/dλ   = p_θ / Σ
dφ/dλ   = [a(E(r − Q²) − aL)]/(ΔΣ) + L/(Σ sin²θ)
dp_r/dλ = [(R/Δ)' − Δ' p_r²] / (2Σ)
dp_θ/dλ = [−2a² sinθ cosθ + 2L² cosθ/sin³θ] / (2Σ)
A       = (r² + a²)² − a² Δ sin²θ
dt/dλ   = [E A − a(r − Q²)L] / (Σ Δ)
```

Here `Σ = r² + a²cos²θ`, `Δ = r² − r + a² + Q²`, and `E = −1` for camera rays. The momenta pass smoothly through zero at turning points. A sign change of `cos θ` locates an equatorial crossing. Interpolating in either direction lets a camera below the disk see its underside. An opaque disk hit ends the ray. An escaped ray supplies the exit direction for sky and star sampling.

Near the spin axis, the azimuth rate becomes difficult to integrate directly. The solver handles actual axis crossings with a π jump and integrates the continuous sweep of near misses at the RK4 stage points. Omitting that sweep left a one-pixel streak along the projected axis. Test 37 covers both cases.

---

## Emission and characteristic radii

The following expressions describe the thin-disk model. The intensity row gives the full-beaming factor before the outer fade, density and brightness scale. The shader skips emission where a circular emitter would be spacelike. The radial flux is an approximation to a zero-torque disk.

### Accretion Disk

| Property | Formula | Source |
|----------|---------|--------|
| Inner Edge | `r_in = max(r_isco, 1.2 r_+)`, signed-spin ISCO branch | Bardeen-Press-Teukolsky (1972) |
| Flux | `F ∝ (r_in/r)³ (1 − √(r_in/r))` — zero at the rendered inner edge, peak at `(49/36) r_in` | Zero-torque radial approximation |
| Temperature | `T = T_peak · F_norm^(1/4)` | Local blackbody model |
| Circular-orbit Ω | `Ω = √(Mr − Q²) / (r² + a√(Mr − Q²))`, signed `a` | Kerr-Newman circular geodesics |
| Emitter `U^t` | `1/√(−g_tt − 2g_tφΩ − g_φφΩ²)` (KN coefficients), no emission if spacelike | Four-velocity normalization |
| g-factor | `g = D_obs / max(U^t(1 − Ω L_arr), 0.001)` with `L_arr` the **arriving** photon's `L_z` | Cunningham 1975 |
| Observed color | Blackbody at `T_obs = g·T` via Planck×CIE LUT | Liouville / DNGR |
| Observed intensity | `F_norm · min(g⁴, 15)` (capped bolometric boost) | Liouville invariant |
| Static Limit | `r_E(θ) = M + √(M² − Q² − a²cos²θ)` | Kerr-Newman |

### Selected radii in units of rs

| Feature | spin=0 | spin=0.9 | spin=0.998 | spin=−0.9 (retro) | charge=0.5 (RN) |
|---------|-----|-------|---------|----------------|------------|
| Horizon r₊ | 1.000 | 0.718 | 0.532 | 0.718 | 0.933 |
| ISCO | 3.000 | 1.160 | 0.618 | **4.359** | 3.000 |
| Photon orbit | 1.500 | 0.778 | 0.536 | 1.955 | **1.411** |

The table uses the dimensionless controls. The ISCO row gives the Kerr value before the safety floor. Charged disks also use this Kerr approximation. At spin 0.998 the floor raises the inner edge from about 0.618 to 0.638. The host uses a charge-aware photon radius for a nonrotating charged hole and a Kerr estimate for rotating holes.

The torus integrates emission and absorption along the ray instead of stopping at an equatorial surface. It is a parametric plasma model. Its temperature, density, spectral index and absorption are controls. Captured rays retain any foreground light already collected. See [the transport invariants](../RENDERING_INVARIANTS.md) and [tests 18 and 19](VALIDATION.md#test-index).
