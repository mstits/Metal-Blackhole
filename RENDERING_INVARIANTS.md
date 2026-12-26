# Rendering Invariants & Lessons Learned

Use this guide when changing the integrators, accumulation or display path. The [architecture diagrams](docs/ARCHITECTURE.md) show where each rule applies. The [validation index](docs/VALIDATION.md) maps the 39 test groups to numerical checks. Window behavior, GPU scheduling and display output also need direct observation.

---

## 1. Geodesic Integrator

### INVARIANT: Trace the PAST-directed ray (E = −1), never the time-reverse

The pixel's light ARRIVES at the camera; the backward ray is the past-directed
continuation of the arriving momentum, normalized to `E = −p_t = −1` with the
ZAMO denominator `α − ω_z √g_φφ n_φ`. A future-directed `E = +1` ray launched
along the view direction is the TIME-REVERSED photon: identical in
Schwarzschild (t → −t is an isometry there), but MIRRORED in Kerr — it flips
the sign of every `aL` coupling, so the shadow's flattened (prograde) side
lands on the side opposite the Doppler-approaching limb, which is physically
impossible (both are corotation effects and must coincide).

Regression: TEST 13 asserts the flattening/approaching pairing; the measured
rendered shadow extends 2.1× farther on the receding side (Bardeen: 2.4×,
partially disk-covered). The photon impact ratio for shading is `ξ = L/E = −L`.

### INVARIANT: Evolve momenta, never track √R / √Θ signs

The integrator uses the super-Hamiltonian first-order form on
`(r, θ, φ, p_r, p_θ)`. The classic `Σ dr/dλ = ±√R` root-tracking form has a
fatal failure mode: when an RK4 step lands past a turning point, `√(max(R,0))`
is identically zero in the forbidden region, so the coordinate freezes there
**permanently** — every ray with a radial or polar turning point stalls at
periapsis instead of turning around. The momentum form passes through turning
points smoothly (p_r crosses zero like any ODE variable).

Regression: validate_physics TEST 5 — rays at b = 3…10 rs must pass through
periapsis, re-escape, and reproduce Darwin's exact deflection to ~1e-5.

### INVARIANT: The step controller must include the p_θ stiffness term

```metal
float rate = fabs(d.r) / max(s.r, 0.5f) + fabs(d.th) / min(pole_dist, 1.0f)
           + fabs(d.pth) / (fabs(s.pth) + 1.0f)      // DO NOT REMOVE
           + fabs(d.ph) * sin_th_rate + 1e-9f;
```

Near-axis rays hit a *stiff* polar turning point: `|dθ/dλ|` vanishes exactly at
the turn while the `L²/sin³θ` wall kicks `p_θ` impulsively. Without the
`|dp_θ|` term the controller sails through the impulse, the θ-phase corrupts,
and every later equatorial-crossing radius is wrong — visible as a dotted
column of false disk hits along the projected spin axis.

### INVARIANT: Polar-cap φ — freeze REPLACED by stage-point quadrature

Inside `θ < 0.01` of the axis, `dφ/dλ` is numerically meaningless as an RK4
integrand (BL coordinate singularity: `h·|f'/f| ~ 2ε/θ ≫ 1`, so integrating
it corrupts φ). The shipped treatment froze φ at cap entry and replayed a π
jump per axis crossing — on the stated theory that a dip with NO crossing
rotates the azimuth by zero. **That theory is wrong.** A path passing the
pole at axial distance `0 < d < CAP·r` wraps AROUND the axis, and its BL
azimuth sweeps by `2·atan(d/X) − π` with `X = √(CAP²r² − d²)`: ~π/2 already
at the cap edge, → ~π for deep dips (flat-space check: a straight ray aimed
at `(0, Y, δ)` sweeps `atan2(δ, x)` monotonically through the cap window).
Dropping it left every non-crossing dip up to ~π out in azimuth while the
exactly-crossing neighbor beside it was correct — the 1-px streak along the
projected spin axis, present even at a = 0.

The cure keeps the freeze's *scaffolding* (entry bookkeeping, π-per-crossing
replay through `ph_rot`) but accumulates the true continuous sweep per step:

- **Quadrature on the RK4 stage points.** θ is non-stiff even where φ is
  not, so Simpson `(h/6)(f₀ + 2f₂ + 2f₃ + f_h)` over the step's own stage
  `dφ/dλ` values resolves the `csc²θ` peak whenever the controller resolves
  the θ motion (pole-distance term + the `|dp_θ|` impulse term above). The
  stage states are re-derived from the pre-step state (4 extra RHS
  evaluations, polar rays only).
- **Crossing steps contribute only the smooth frame-dragging piece** —
  their singular part IS the π jump, supplied by `ph_rot` (the chart's
  regularized finite part). Quadrature would double-count it.
- **Deep dips** (`θ_min < 1e-4`, no crossing) inherit the RHS's own pole
  clamp and under-count; that band is far below one pixel.
- **Steps entirely outside the cap never enter the block** — bit-identical
  to the previous integrator for every far-from-pole ray.

Regression: TEST 37 — exit φ vs a freeze-free tiny-step reference (matched
fine eps), crossing-ray π-replay preservation, continuity across the cap
edge, far-ray bit-neutrality, and the Schwarzschild O(1)-rad sweep that the
old "exact in spherical symmetry" claim denied.

### INVARIANT: Crossing interpolation must be valid for BOTH directions

```metal
// CORRECT — denominator |prev_cos| + |cos_th| never vanishes in this branch
float f = clamp(prev_cos / (prev_cos - cos_th), 0.0f, 1.0f);

// WRONG — max() destroys the sign for ascending crossings and silently
// discards every disk hit from below the equator
float f = prev_cos / max(prev_cos - cos_th, 1e-9f);
```

Regression: TEST 12 — a camera below the disk plane must see the disk.

### INVARIANT: Kerr-Newman charge enters EVERY metric coefficient

`2Mr → r − Q²` (rs units) in `g_tt`, `g_tφ`, `g_φφ` of the camera tetrad AND
the disk emitter — not only in `Δ`. A tetrad that is charge-aware in `g_rr`
(via Δ) but Kerr-only elsewhere is not orthonormal in the metric the ray is
propagated in, and biases `L_z`/`Q_C` per pixel.

Regression: TESTs 1, 6, 10 (KN horizons, RN photon sphere/capture, KN Ω).

### INVARIANT: the coordinate-time integral is the inverse-metric contraction

The time-delay lens integrates `t` as a 6th RK4 state component with

```metal
A   = (r²+a²)² − a²·Δ·sin²θ                     // the Carter bar
d.t = (E·A − a(r − Q²)·L) / (Σ·Δ)               // dt/dλ = g^{tν}p_ν
```

That is `g^{tt}p_t + g^{tφ}p_φ` for the KN inverse metric
(`g^{tt} = −A/(ΣΔ)`, `g^{tφ} = −a(2Mr−Q²)/(ΣΔ)`, `p_t = −E`) — NOT a
Euclidean path-length approximation. With the past-directed `E = −1`
congruence `dt/dλ < 0`, so the lens shows the flight time `−t`. Checks:
at `a = Q = 0` it reduces to `|dt/dλ| = r/(r−1)` (→ 1 at infinity, divergent
at the horizon — the Shapiro structure), and `g_tt·ṫ + g_tφ·φ̇ = p_t` must
hold to machine precision along any traced ray (fp64 mirror test). The
closed-form solver has no time integral, so `LENS_TIMEDELAY` must exclude
the analytic fast path. The MP binary accumulates `∫U²dλ` (`ṫ = E·U²`),
which is exact there. The horizon (fate 1) renders as saturated white:
coordinate time to cross r₊ diverges — the frozen star, not a bug.

---

## 2. Redshift & Beaming

### INVARIANT: The emitter g-factor uses the photon impact ratio ξ = L/E = −L

With the past-directed congruence the traced conserved `L` (for `E = −1`)
relates to the photon's impact ratio as `ξ = −L`:

```metal
kerr.L_arr = -kerr.L;                                   // xi = L/E
g = 1.0f / max(Ut * (1.0f - Omega * kerr.L_arr), 1e-3f);
```

Using the raw traced `L` here inverts the Doppler asymmetry — the approaching
limb dims and the receding limb brightens, which is wrong in the most
recognizable feature of every published black hole image.

Regression: TEST 7 — end-to-end first-principles check that the approaching
limb has g > 1.

### INVARIANT: Doppler color is a temperature shift, not an RGB tint

A shifted blackbody is exactly another blackbody at `T_obs = g·T_emit`. Color
must come from the Planck-locus LUT at `T_obs`; intensity from `Fn·g⁴`
(bolometric Liouville), capped at 15 to keep the approaching inner limb inside
tonemap range. An RGB lerp toward "hot"/"cool" colors cannot move along the
Planckian locus and reads as tinting, not physics.

### INVARIANT: No emission from spacelike orbits

If `U_denom = −g_tt − 2g_tφΩ − g_φφΩ² ≤ 0` the circular orbit is spacelike
(inside the sense-appropriate photon orbit) — return zero emission. Clamping
`U_denom` and emitting produces clamp noise, not physics. With the signed-spin
ISCO branches feeding `r_in` this region is normally never sampled; the guard
is the backstop.

---

## 3. Retrograde Spin & Volumetric Accumulation

### INVARIANT: The ISCO branch must match the disk's rotation sense

The disk always rotates in +φ. For `spin < 0` it is retrograde relative to the
hole: `kerr_radii()` must select the **retrograde** BPT branch (`+root`), which
is up to 7× larger than the prograde one (9M vs 1M at extremal spin). Using
`|a|` with the prograde branch anchors the disk deep inside the region where
counter-rotating circular orbits do not exist.

Regression: TEST 2 (retrograde values, exact 9M limit).

### INVARIANT: Volumetric emission is weighted by the affine step

Glow, ergosphere shimmer, and jet contributions accumulate as
`emissivity · vol_w` with `vol_w = dlam / (0.06 · max(r, 1))`, and attenuate
`trans` likewise. Per-STEP accumulation under the adaptive controller makes
brightness proportional to local step density — photon-shell whirl rays take
hundreds of tiny steps and glow ~2× brighter every time the accuracy constant
is halved. The `0.06·r` divisor reproduces the historical calibration of the
old fixed-step policy, so brightness is step-invariant without a retune.

### INVARIANT: Capture keeps foreground emission

On horizon capture: `trans = 0` (the fate gate keeps the background out) but
`col_accum` is KEPT — jet and glow light accumulated between the camera and
the horizon is real foreground emission. Zeroing it notches the jet where it
crosses the shadow. (Safe only together with the step-weighted accumulation
above; per-step glow would flood the shadow.)

### Ray fates

`0` budget-exhausted (falls back to the undeflected direction), `1` captured,
`2` escaped, `3` disk hit, `4` absorbed in foreground media (jet/glow at
`trans < 0.005`). The lenses color 4 distinctly — conflating it with the sky
would falsely label the optically-thick jet cone in the image-order map.

### INVARIANT: the escape condition terminates EVERY ray, whatever its fate

```metal
if (s.r > r_esc || (s.r > 30.0f && s.pr > 0.0f)) {
    ray_escaped = true;
    if (fate == 0) fate = 2;
    break;                     // DO NOT gate this on fate == 0
}
```

The escape check must not be gated on `fate == 0`. A volumetric-torus ray that
absorbs nothing keeps `fate == 3` while flying out of the grid; if the break is
gated, it coasts through the far field under the step controller's 1e-9 rate
floor — steps of `dlam ~ 5e7` that double `r` every step until fp32 overflows
near `r ~ 1e19`. Measured before the fix: the RK4 state went non-finite at
step ~525 (p50) on EVERY unabsorbed torus ray — 233k pixels per frame burning
~400 wasted far-field steps each, one bug away from leaking Inf into
`col_accum`. Classify with the separate `ray_escaped` flag (a fate-3 ray that
exits the grid still owns its volumetric classification), and keep the
background term for it: the torus is optically thin, so the attenuated
starfield behind the envelope is physical transport, not a leak.

Cost of the fix, 1200×800 on M5 Max: volumetric torus 21.3 → 9.9 ms.

### INVARIANT: a fate-3 ray that leaves the grid still sees the sky

With the unconditional escape break, escaped volumetric rays need
`col_accum += trans · background`: an optically thin envelope transmits the
starfield behind it. Gating the background on `fate == 2` only would black out
the torus silhouette against the sky.

### INVARIANT: stars are sprites with a 27-cell neighborhood scan

The procedural point stars are Gaussian sprites (hashed center inside the
grid cell, angular-distance profile, `σ = 5e-4` rad ≈ 0.3 cell), accumulated
over the sample's **27-cell neighborhood** — not just the sample's own cell.
Do not "simplify" the scan back to one cell: a star whose center sits near a
cell face must be visible from BOTH sides of that face, and a single-cell
lookup clips its profile exactly at the grid, replacing point aliasing with
grid aliasing (a square clip ring on every edge-grazing star). σ is tied to
the coverage: at 0.3 cell the profile is < 0.5% at the 1-cell edge of the
guaranteed neighborhood — a wider sprite would need a wider scan to stay
continuous. The sprite form is what makes the star layer survive lensing's
magnification swings without moiré; temporal accumulation does the rest.
Deterministic by construction: every sprite parameter is hashed from the
cell id, and the scintillation pulse rides the QA-pinned clock.

Regression: TEST 39 (continuity, both-side visibility, exactly-once
accumulation, cross-grid isotropy).

### INVARIANT: headless captures pin the render size

`BH_HEADLESS=1` must ignore the window's framebuffer size — it follows the
display's current scale factor, and a display asleep (1×) vs awake (2×) flips
the render between 1200×800 and 2400×1600 mid-run, invalidating every
pixel-level regression comparison. Pin `drawableW/H` at engine construction
and refuse resizes while headless.

Set `GLFW_COCOA_MENUBAR` before GLFW initialization and `GLFW_VISIBLE` before window creation on headless runs. Otherwise repeated tests can bring a blank window to the foreground. `BH_BACKGROUND_QA` pauses the host loop only in headless QA outside benchmark mode. Preserve the fixed simulation interval when throttling.

### The photon-ring fold is physics, not a seam

A 1–4 px bright line hugging the shadow edge (conspicuous under the checker
lens) is the critical-curve fold: rays just outside the shadow wind one or
more times around the photon sphere, so adjacent pixels map to directions tens
of degrees apart, sweeping a near-great-circle of sky whose plane contains the
line of sight (constant component along the camera's polar axis — measured at
full precision in the BH_FATE_DEBUG exit-direction probe). The luminance along
the fold is smooth; azimuth "families" 60–180° apart across adjacent columns
are winding orders, and the L sign flip across the line is the meridional
L ≈ 0 crossing. Do not "fix" it — smooth it only by sampling (temporal
accumulation), never by distorting the map.

### INVARIANT: BH_FATE_DEBUG must cover BOTH tracers

The MP-binary branch (`trace_mp`) writes its own color and returns before the
Kerr-path debug encode — without its own `sys.debug_fate` block, fate captures
of the binary scene silently render the beauty image instead of the encoding.
Same R = fate/4 convention (0 trapped/budget, 0.25 captured, 0.5 escaped), G =
inter-hole mass crossings / 8.

---

## 4. Temporal Pipeline

### INVARIANT: Auto-exposure reads the slot the semaphore guarantees complete

```objc
// CORRECT — this slot was last written by GPU frame N-3 (semaphore depth 3)
uint32_t* lumData = (uint32_t*)lumBuffer[currentFrame].contents;  // read BEFORE memset
// WRONG — slot (currentFrame+1)%3 belongs to frame N-2, which may not have
// executed yet when the GPU runs 2+ frames behind: the CPU reads only its own
// memset zeros and exposure never converges
```

### INVARIANT: Metering excludes sub-floor pixels

Pixels with luminance < 0.001 (empty sky) are **excluded** from the log-average
— not floored. Flooring them drags the mean so low that exposure pegs at its
clamp and the disk clips to white.

### INVARIANT: Accumulation must sanitize BOTH inputs, and clamp to the half range

Freshly created private textures have undefined contents; a NaN there persists
through `mix()` forever. `temporal_accum` replaces non-finite history with the
current frame before blending, and the current sample too (it can be stale
garbage on the very first frame) — a non-finite `cur` falls back to `prev`,
then to zero.

Every write into an `RGBA16Float` accumulation target is clamped to a finite
half value: radiance above 65504 becomes Inf in the texture write even though
the shader's fp32 value was finite, and Inf then flows into the blend and (via
ACES's `Inf/Inf`) turns into NaN on the live path while the EXR export — which
reads the accumulated texture directly — silently carries Inf/NaN into
"reference" data. The clamp is physically inert (ACES is flat well below it;
measured scene peak is ~28) and exists to make the storage format unobservable.

### INVARIANT: first Welford sample REPLACES, never blends

`accum_alpha >= 1` means the host just invalidated history (camera moved,
resize, first frame). Blending into the undefined `statsTex`/`prevTex` contents
seeds the running mean and variance with plausible-looking garbage the
non-finite sanitizer cannot catch — variance can be huge-but-finite and the
pixel then looks "converged" forever. The first sample writes REPLACE semantics.

### INVARIANT: Bounded history while ANY raytraced content animates

Companion stars sweep pixels per frame; jet turbulence, star twinkle, and
nebula drift all consume `sys.time` inside the accumulated raytrace pass. A
deep accumulator freezes them into a temporal mean, so `accum_alpha` is
floored at 0.1 whenever any of them is animating.

### INVARIANT: Never blend into invalid history; no jitter without history

After `createResources()` the accumulation textures hold undefined memory:
the motion-blur alpha override is gated on `accumHistoryValid`, which resize
clears. And when history is being REPLACED (`alpha ≈ 1`, camera moving), the
subpixel jitter is zeroed — uncompensated jitter just makes high-contrast
edges crawl during interaction.

---

## 4b. Volumetric Transport & EDR

### INVARIANT: Volumetric emission uses the INVARIANT transfer equation

`d(I_ν/ν³)/dλ = j_ν/ν² − (ν α_ν)(I_ν/ν³)`, with fluid-frame quantities at
`ν' = 1/g`. For `j_ν ∝ n² ν^-α_s` this gives `J_inv = n² g^(α_s+2)` and
`A_inv = A n² g^(α_s+1.5)`. Do NOT apply a Doppler boost on top — the g
dependence is already carried by the invariant emissivity, and double-counting
destroys the cancellation identity below.

Regression: TEST 18 — at `α_s = −2` the exponent vanishes, so mirror-image
sight lines through a relativistically rotating flow must give IDENTICAL
intensity (verified to 1e-15), while `α_s = 0` on the same geometry must stay
asymmetric (63%). This single test covers the four-velocity construction from
`l(R)`, the redshift factor, and the g-power weighting at once.

### INVARIANT: EDR tonemapping expands highlights, never retargets the curve

`H · ACES(x/H)` looks like the natural way to move the shoulder to the display
headroom, but it drags the midtones down with it — middle gray falls from
0.267 to 0.071 at H = 16. Keep the ACES result bit-for-bit below the knee and
add a logarithmic lift driven by the LINEAR signal above it. At `H = 1` the
operator must reduce exactly to the SDR curve.

### INVARIANT: everything written to the drawable must be scene-linear

The layer is `RGBA16Float` in extended-linear space, so the compositor applies
the transfer function. Display-authored colors — the false-color lenses, the
grid, ImGui's palette and every overlay `IM_COL32` — must be converted with
`srgb_to_linear` / `linCol()` first, or the UI washes out.

---

## 4c. Majumdar-Papapetrou Binary

### INVARIANT: the exact MP null-geodesic form

`d²x^i/dλ² = (2/U)[E² ∂_i U − (∇U·ẋ)ẋ^i]`, with `ṫ = E U²` and the algebraic
constraint `|ẋ| = E`. This was derived from the Lagrangian and **verified
symbolically** against the full Christoffel computation (sympy, all three
components identically zero after imposing the null condition). Do not
"simplify" the second term away — it is what keeps the ray on the light cone.

Camera setup is trivially simple in this chart and must stay that way: the
static tetrad is `e_0 = U ∂_t`, `e_i = U⁻¹ ∂_i`, so choosing local energy
`E_loc = U` gives `E = 1` and `ẋ = n`, the unit pixel direction itself.

### INVARIANT: the shader re-projects |ẋ| = E, the test mirror does NOT

The shader rescales `v` to `|v| = E` each step so round-off cannot drift rays
off the light cone over the long chaotic orbits between the holes. The Python
mirror deliberately leaves it free and **asserts the drift** instead
(TEST 21), so the projection can never hide an integrator error.

### INVARIANT: budget-exhausted rays are their own fate, not "captured"

Rays trapped on long-lived chaotic orbits between the holes are what make the
basin boundary fractal. Classifying them as captured would artificially fill
in the shadow; they get their own category (yellow in the basin lens).

### INVARIANT: budget-exhausted rays must not render as sky — in EITHER tracer

`trace_mp` returns fate 0 (trapped), 1 (captured), 2 (escaped). A ray still
whirling in the chaotic region between the holes is not looking at the sky, and
its `exit_dir` is meaningless. The production branch tests `fate != 2`, not
`fate == 1` — getting this wrong paints background stars into exactly the
fractal eyebrow region where it is most conspicuous. (Latent for an exterior
camera, which never exhausts the budget; reachable at ~0.03% of rays once the
camera flies between the holes.)

Loop 11 made this UNIVERSAL: the Kerr tracer used to render its own fate-0
rays as sky at the UNDEFLECTED camera direction (`exit_dir = rd` fallback) —
painting sky into the photon-ring region, where lensing is strongest and the
sky is exactly what those rays are not looking at. Now both tracers agree:
foreground emission already banked along the path (jets, glow — real light) is
kept; the background is rendered only for rays that actually escaped. The
special lenses classify fate 0 explicitly and are unaffected.

### INVARIANT: the Kerr budget doubles at most twice

The step budget starts at `kerr_budget = 1200` and doubles for any ray that
reaches the end unbroken, up to 4800. A ray that crosses both polar walls and
its radial turning point can need 2.5k to 4k steps. Rays that finish inside the
first budget break at the same states, so they are bit-identical with or
without the extension. A ray that exhausts 4800 steps renders foreground only,
per the invariant above. Regressions: TEST 40, and TEST 42, which counts the
rays the app leaves unresolved.

### INVARIANT: the acceleration is exactly perpendicular to the velocity

`a·ẋ = (2/U)[(∇U·ẋ) − (∇U·ẋ)|ẋ|²] = 0` whenever `|ẋ| = E = 1`. So the flow
preserves `|ẋ|` identically, and the shader's re-normalisation is a projection
onto the exact invariant manifold — legitimate, not a fudge. (Equivalently: MP
null geodesics are exactly Fermat rays in a medium of refractive index
`n = U²`, which is *why* the coordinate speed is constant. That also makes the
lensing independently reproducible with any classical ray tracer.)

Regressions: TEST 20 (b = 4m vs the independent Kerr-Newman path),
TEST 21 (L_x, drift, exact x → −x mirror symmetry), TEST 22 (wide-separation
limit to 1e-4), TEST 23 (the `3π` extremal-charge deflection signature, which
distinguishes this spacetime from Schwarzschild's `15π/4`).

### INVARIANT: reference EXRs never go through ImageIO

macOS *can* write `com.ilm.openexr-image`, but the encoder ICC-transforms to
sRGB primaries first. Measured: 35.5% of pixels perturbed by multiples of
1/65536, and channels whose source was exactly 0.0 come back nonzero — the
shadow interior stops being exactly black. Reference data must be bit-exact,
so the project vendors its own writer (`include/exr_out.h`).

### INVARIANT: spherical projections are levelled and 2:1

`exportStill` re-derives the basis with the pole locked to the world spin axis
for any non-perspective projection, and forces `H = W/2`. A tilted horizon
baked into a panorama is the classic VR discomfort trigger, and a 16:9
"equirect" is stretched by every player. Both fixes live inside `exportStill`
so every caller inherits them. Export width is clamped to 16384 — Metal
*aborts* on a larger texture descriptor rather than returning nil.

### The conserved-quantity bridge (for anyone comparing against the literature)

Papers state Kerr null geodesics with the future-directed `E = +1` normalization
and the impact parameters `λ = L/E`, `η = Q_C/E²`. This project traces the
past-directed ray with `E = −1`, so:

```
λ = −L_shader = L_arr      (exactly what zamo_init already returns)
η =  QC_shader             (E² = 1, no rescaling)
```

Verified end-to-end: TEST 25 drives the integrator from published `(λ, η)`
values and reproduces 40-digit crossing radii to ≤1.3e-6. Getting this bridge
backwards silently mirrors every frame-dragging asymmetry — the same class of
error as the E = −1 congruence itself.

---

## 4d. Closed-Form Geodesics (optional path)

### INVARIANT: never clamp a Carlson R_F argument away from zero

At the critical curve two of R_F's three arguments vanish linearly in the root
gap, producing the physical logarithmic divergence. R_F is *perfectly*
conditioned there (its duplication step is a sum of positive terms and never
cancels), so the small arguments are legitimate — flooring them truncates the
divergence and erases the higher-order photon rings.

### INVARIANT: the five corrections over the published recipes

1. The root pair that merges at the critical curve is **r3 -> r4**, not r1 -> r2.
2. The angular constants are 0/0 at `a = 0`. The textbook
   `u+- = Delta_th +- sqrt(...)` form is already 1% wrong in fp32 at `a = 1e-2`
   and NaN at `a = 0` — which the spin slider reaches. Use the
   cancellation-free `S^2` branch.
3. `j0 = (sign(beta) * F_o > 0)`. AART's `H(beta)` assumes a NORTHERN camera
   and returns negative Mino times, or skips a crossing, below the equator.
4. The outgoing branch (`p_r > 0` at the camera) must exist — every
   back-hemisphere pixel of the 360/Mollweide projections generates one.
5. A camera inside the outer photon shell (`r_o < r4`) is GL case Ia: bound but
   still crossing the equator. Not handled by the closed form; those pixels
   return -1 and fall back to RK4.

### The path is optional and RK4 remains the reference

For a single hole, missed disk crossings, unsupported camera positions, active jets, the volumetric torus, polarization and the time-delay lens all require RK4. The measured
agreement (0.018% of pixels, all anti-aliased category edges) is a live
cross-validation of both implementations — if it ever widens, one of them has
regressed.

---

## 4e. Polarization Transport

### INVARIANT: the reference is screen-anchored — never re-frame per image

The polarization reference w starts as the screen-RIGHT direction lifted into
a BL 4-vector orthogonal to the photon momentum at the camera (ZAMO spatial
map + null re-projection), then rides the geodesic under parallel transport.
Because backward-traced rays all START at the same screen frame, the angle
between an emitted E-vector and w's local spatial part IS the on-screen angle
from screen-right. Any scheme that transports a per-emission local frame and
reconstructs the screen mapping at the end must carry one extra frame per
image order and will drift; this one carries none.

### INVARIANT: the full Christoffel assembly — no "2D − D" collapse

The static/axisymmetric collapse of `Γ^μ_{να} k̇^α` kills the `∂_ν` and
`∂_σ` derivatives only when ν or σ is t or φ. For ν or σ in {r, θ} the
t/φ momentum components `k̇^t, k̇^φ` couple in through ∂_r, ∂_θ of
`g_tt, g_tφ, g_φφ` (the P/Q terms) plus one r/θ cross term X. The tempting
uniform `½g^{μσ}(2D[σ][ν] − D[ν][σ])` formula is correct only for
`k̇^t = k̇^φ = 0` — which no photon satisfies — and drops six of the twelve
nonzero (μ,ν) entries. The shader evaluates the GENERAL two-slot contraction
`Γ^μ_{να} w^ν k^α = ½g^{μσ}[A(σ)+B(σ)−C(σ)]` (A carries w in the derivative
index, B carries k, C is the plain `∂_σ g` term) — for w = k it reduces
exactly to the per-(μ,ν) table, and for w ≠ k (parallel transport) only the
general form is correct. Spot checks that pin the assembly: Schwarzschild
`Γ^r_tt k^t = ½g^rr k^t/r²`, `Γ^θ_{rθ} k^θ = k^θ/r`, `Γ^r_θθ k^θ =
−(r−1)k^θ`. TEST 32 validates the whole contraction — including general
w ≠ k references — against a brute-force central-difference connection with
all index loops explicit; TEST 33 validates the integrated transport along
real geodesics. If either ever fails, do not "fix" the tolerance — the
collapsed formula is wrong.

### INVARIANT: the pole reflection flips w^θ with p_θ

At the axis reflection `(θ, φ) → (−θ, φ+π)` the transported reference must
transform with the chart: `w^θ → −w^θ` exactly like `p_θ` (`∂_φ` is
invariant under the φ shift). Skipping it mirror-flips the polarization map
of every through-the-pole image.

### INVARIANT: LENS_POLARIZATION forces the RK4 tracer

The closed-form Gralla-Lupsasca path has no reference-vector state. The host
forces `solver_mode = 0` whenever polarization is on (BH_POL, or the lens
itself). Re-enabling BH_ANALYTIC with polarization silently renders the
wheel from the RK4 fallback pixels only — if the closed form is ever extended
to carry w, this invariant changes with it.

### INVARIANT: n̂ direction cancels in the Stokes angle
The emitted-E comparison is built from the traced tangent n̂, which for
backward rays points AWAY from the camera (the physical photon travels
opposite). A global n̂ flip shifts δ by π — hence 2δ by 2π — so cos 2δ and
sin 2δ are invariant. Do not "fix" the sign by negating n̂ at one emission
site only: the two emission sites (thin disk, volumetric torus) must use the
SAME tangent convention, and any real sign error shows as a mirror-image
wheel, which TEST 33's plane tests pin down.

### INVARIANT: pol_reproject projects against the T=0-SLICE tangent with a non-cancelling denominator

`pol_reproject` receives `w^mu` and the tangent `k^mu = dx^mu/dlambda` — both
contravariant — so its Gram-Schmidt coefficients must use the COVARIANT
metric `g_{mu nu}`. The invariant has a second, sharper half discovered by
the fp64 mirror (TEST 33 Case E): the projection direction must be the
T=0-SLICE of the tangent, `q = (0, dr, dth, dphi)`, NOT the full null
tangent. The textbook form `w - (w·k/k·k) k` degenerates for null k:
`g(k,k)` cancels to the fp floor (~1e-7 of the term scale in fp32), so
`corr = w·k/k·k` divides the drift by NOISE. While the gauge component
`w·k` is noise-sized (fresh launch) this is harmless, but accumulated fp32
transport over thousands of whirl steps grows it to a genuine value — then
corr saturates any clamp and the correction `w - corr*k` INJECTS
`~2*corr*(w·k)` into the norm. The mirror measured exactly this: seeded
0.42 gauge component → corr clamped at 1e3 → `wn2` swung NEGATIVE
(−8.4e3), `|w|` grew linearly with step count, the renormalization declined,
and the sky-plane projection NaN'd through huge-minus-huge cancellation —
the very disk-blacking failure the covariant revision was written to fix.

The spatial form is the mathematically correct target anyway: the observable
is `zamo_decompose(w).yzw` projected orthogonal to the local ray direction,
and the local triple of `q` is exactly `|k_s| * n_hat` with
`k_s = sqrt(g(q,q))` — so `w - (w·q/q·q) q` IS "remove the n_hat-parallel
component from the local spatial triple", with denominator
`g(q,q) = grr*dr^2 + gthth*dth^2 + gphph*dphi^2`, a PURE POSITIVE SUM
(`q^t = 0` kills every g_t. cross term — no cancellation, no noise floor,
no clamp in any regime). corr is bounded by the local magnitudes
(Cauchy-Schwarz) and the projection only ever shrinks the local spatial
magnitude. The renormalization still uses the full covariant `g(w,w)` —
the two must agree in FORM (covariant-on-contravariant), which is what the
original half of this invariant pins.

History: the FIRST revision contracted with the INVERSE metric `g^{mu nu}`
— benign for the angle (corrections lie in the kernel of the true form) but
it never controlled the gauge, and the k-gauge blowup NaN'd the disk. The
SECOND revision switched to the covariant metric but kept the null-tangent
denominator — better, and it un-blacked the disk in every tested render,
but the mirror proved it pumps the norm whenever the gauge component is
genuine. The mirror suite has no independent reprojection to compare
against — these properties ARE the specification.

### INVARIANT: under MTLMathModeRelaxed, NaN sentries are magnitude comparisons, never isfinite/isnan

`MTLMathModeRelaxed` promises nothing about non-finite values, and the
optimizer may PROVE no NaN is produced (inputs it can see are finite) and
fold `isnan`/`isinf`/`isfinite` to constant false — measured on Apple GPU:
a `isnan(pf)` flag read 0 while pf was NaN. Every runtime NaN guard in the
render path must therefore be a comparison NaN cannot survive
(`fabs(x) < LIMIT`, `!(m < LIMIT)`), because NaN fails every ordered
comparison. Three guards depend on this: the periodic w renormalization
(zeroes a blown-up reference), the two Stokes-accumulation sentries (thin
disk + volumetric torus — one NaN in Q/U blacks the whole pixel through the
pf/chi chain), and the final pre-write clamp
(`if (!(col_max < 60000)) col = 0`). Do not "simplify" any of them back to
isfinite.

### INVARIANT: atan2's x-argument is never exactly zero

`atan2(0, 0)` is an undefined input and relaxed math makes no special-case
promise for it. Measured failure: with `Ql = Ul = 0` (every unpolarized
pixel — the whole sky), the returned garbage propagated through
`chi -> xw -> cos` and collapsed the 120-degree wheel triple to a UNIFORM
GRAY for the entire frame — the PPM showed a flat (15,15,15) while every
capture looked "broken" in a different way per build, because the garbage
value is compiler-scheduling dependent. The fix clamps the x-argument away
from zero with the sign preserved (`xq = +-max(|Ql|, 1e-30)`), which is
mathematically exact for every defined (Ql, Ul) and returns 0 for the
degenerate case — the unpolarized hue pins to screen-right. General rule:
any trig/atan2 feeding a color ramp must have a defined value at every
input the shader can actually produce, not just the ones the math says are
generic.

### INVARIANT: observer motion is a camera-plane operation

An observer moving relative to the local ZAMO (velocity `beta` in LOCAL tetrad
components) is handled by exactly two operations at the camera, before the
geodesic integration:

1. **Aberration** of the launch direction:
   `d_zamo = [(d_par − beta) + d_perp/γ]/(1 − beta·d_obs)` (∥/⊥ split about
   the boost axis). Moving toward the scene crowds the forward directions —
   the searchlight effect is an image-space consequence, not a separate term.
2. **The observer Doppler factor** `D_obs = γ(1 + beta·d_launch)`, a PER-RAY
   CONSTANT folded into every emitter g-factor: `g_total = D_obs · g_old`.
   This is exact because both the emitter ratio and the observer ratio are
   contractions of the SAME camera-plane photon momentum `k_mu` (the E = −1
   launch normalization): `−k·u_obs` factors into `(−k·u_obs)/(−k·u_z)` times
   `(−k·u_z)/(−k·u_em)`, and the first factor is a purely local special-
   relativistic one. `γ(1 + beta·d)` and the full covariant ratio
   `(k·u_obs)/(k·u_z)` agree to 1e-9 at frame-dragging points (TEST 34).

Do NOT "improve" this into per-emission-point observer corrections: there are
none to make — the observer exists only at the camera. The intensity then
transforms as `I ∝ g_total⁴` (bolometric Liouville, already the disk's law),
which is precisely the resolved-source Doppler `δ⁴` law; the apparent-area
part of the searchlight comes from the aberrated ray mapping itself. The
transported polarization reference needs NO change: the observer's spatial
axes are the ZAMO axes boosted (shared as directions), so screen-right lifts
through the same `zamo_spatial` map, and the launch reprojection removes the
resulting ray-parallel residual.

Known boundary, CLOSED: the MP-binary tracer used to branch before the
camera-plane block and render from a static ZAMO. The block is now hoisted
ABOVE the spacetime branch — `normalize(rd)` and the aberration/D_obs
computation know nothing about which metric the ray is about to feel — so
the MP scene gets the same aberrated launch directions and the same sky
assembly (`star_doppler_tint` + `D⁴`) as the Kerr path. The hoisted
`rd = normalize(rd)` sits before the boost (re-normalizing an already-unit
vector is NOT bit-identical, so the order normalize→aberrate is load-bearing
for the Kerr path's bit-exactness; the MP static path gains one re-
normalization of its already-unit construction direction — ≤ 1 ulp, and it
makes the E = 1 MP launch exact even if a future projection branch forgets
its own normalize). The MP `emis` glow is intentionally not boosted: it is
a decorative emissive, not a radiometric emitter.

### INVARIANT: the host's spherical velocity components are meaningless until reconstructed through the BL hats

The host ships the camera velocity as SPHERICAL components
`(β_r, β_θ, β_φ)` of the local ZAMO frame; the launch direction `rd` is
WORLD-CARTESIAN. Dotting the raw triple against `rd` — the code shipped
from the observer-motion feature's introduction until Loop 10 — is frame-
correct ONLY where the BL hats coincide with the Cartesian axes (equatorial
+`x` camera, `β_θ = 0`): at any other azimuth the boost direction, hence the
whole aberrated image and `D_obs`, was silently wrong. TEST 34's own mirror
could not see it because the mirror works in tetrad components on BOTH
sides — the algebra was right, the shader plumbing was not. The fix:
compute the camera's BL coordinates and `bl_basis` hats ONCE, above the
spacetime branch (they depend only on the camera position and are identical
for both spacetimes — the hats are flat-space spherical unit vectors about
the hole, orthonormal regardless of metric), rebuild
`beta_cart = β_r·r̂ + β_θ·θ̂ + β_φ·φ̂`, and aberrate with THAT. Equivalently
(and TEST 34 check 8 pins this to 1e-12): project `rd` onto the hats,
aberrate in the local frame with the raw components, back-project — the
same boost conjugated by the same rotation. The negative control proves the
check bites: at a generic azimuth the raw-triple map must differ by > 0.05.
Never reintroduce a raw `dot(beta_sph, rd_cart)`.

### INVARIANT: BL conversion happens ONCE, above the spacetime branch

The camera→BL conversion (`r_obs, cos_th_obs, …, bl_basis`) is declared in
exactly one place, before the MP/Kerr branch, because two consumers need it:
the observer-motion reconstruction (above) and the Kerr tetrad setup. A
second copy inside the Kerr branch would be a redeclaration (compile error)
or, worse, a subtly different formula drifting from the first. The Kerr
branch only CONSUMES the hoisted values.

Layering with the beaming modes: `BEAM_NONE` (the didactic bolometric view)
deliberately removes ALL Doppler beaming from the DISK emitters, so an
orbiting camera shows only the aberrated pattern there — that is the mode's
contract, not a bug. The SKY (background + companion stars) always receives
the observer factor: the pattern is aberrated for free by the redirected
launch mapping, the escaped-ray block multiplies `bg` by `D_obs⁴`
(bolometric Liouville), and the CHROMATIC half rides `star_doppler_tint(D)`
= `blackbody_color(T_STAR·D)/blackbody_color(T_STAR)` applied to the point
stars and the companions (the nebula is dust, not thermal — it takes only
the bolometric factor). This is not an approximation for a blackbody:
Wien covariance (`I_ν/ν³` invariance) makes a blackbody observed with
Doppler factor D EXACTLY a blackbody at D·T, whose frequency integral is
the D⁴ factor — chromatic and bolometric are two halves of one law
(TEST 38). The star sprites' RGB is not literally that blackbody, but the
hue shift is the right one. For a static camera `D_obs == 1`: the tint is
`(1,1,1)` exactly (`x/x == 1` in IEEE) and `x·1.0f` is a bit-exact no-op —
the neutrality discipline of the polarization invariant applies here too:
With `BH_OBSMODE=0`, changing `BH_OBSBETA` must leave the static image unchanged.
(The background assembly itself now sums nebula + stars in fp32 rather
than fp16 — a strict precision improvement owned by this pass; pre-Loop-8
captures are superseded at the next reference recording.)

Host-side velocity composition: mode 1 (circular orbit) evaluates the EXACT
KN circular-orbit frequency `Ω = √(Mr − Q²)/(r² + a√(Mr − Q²))` at the
camera's radius (Kerr and Kepler limits verified), converts to a local ZAMO
azimuthal speed `β_φ = (Ω − ω)√g_φφ/α`, and the timelike guard rejects only
genuinely near-luminal results (`β² > 0.999`, strictly ABOVE the 0.99 UI/env
clamp so the maximum legal slider value renders). TEST 34 pins β = 1/2 at
the Schwarzschild ISCO. In the MP-binary scene mode 1 does NOT evaluate the
KN formula: the MP spacetime is static (`g_tφ = 0` — no ω to subtract) and
`camPos` measured from the world origin is neither hole's BL radius, so the
formula would be evaluated at a meaningless point with a meaningless answer.
There the orbit mode falls back to azimuthal drift at the user speed
(`β_φ = β_user` in hole-A's frame — the frame the shader reconstructs
against), which is well-defined in the static chart and keeps the slider
physical.

Path coherence: with `OBSMODE=1` AND the orbit camera path playing, the
turntable period auto-derives from the orbital beta —
`T = 2π·radius/(β·c)` — so the path's tangential speed equals `β·c`
EXACTLY and the animated view is the movie a geodesic-riding observer
actually sees: the aberrated, Doppler-shifted sky and the camera's own
motion agree by construction. Without this, the shader was told a velocity
the camera does not have: the kinematic default period corresponds to a
superluminal turntable (β ~ 500 at 20 rs over 24 s) wearing the Doppler
clothes of a β ~ 0.3 orbit. The producer is the observer-velocity block
(written per frame, `orbitPeriodEff`, consumed by the path block one frame
later — the path block runs before `camPos` exists for the frame, and the
lag is invisible on a smooth quantity); the timelike-guarded β is used, so
a rejected near-luminal orbit leaves the user period standing. Static
camera + `OBSMODE=1` (no path playing) keeps its Loop-3 semantics: the
instantaneous sky of an observer moving at the circular-orbit beta — a
physically exact frame, path or no path. Radial modes (2/3) with the orbit
path remain an overlay (a radial β with an azimuthal path is the user's
explicit choice, documented here rather than silently second-guessed).

### INVARIANT: one integrator function for both polarization modes

The geodesic is ALWAYS advanced by `kerr_rk4_pol` (with a `do_pol` flag that
gates only the w arithmetic), never by `kerr_rk4` on the standard path.
Reason, measured on Apple GPU: two functions containing textually identical
state-update expression trees compiled to DIFFERENT arithmetic under
`MTLMathModeRelaxed` (register pressure changes contraction decisions). The
polarization path and the standard path then diverged at the ULP level —
fates stayed bit-identical, but exit directions diverged enough that the
aliased corner starfield re-rolled: `BH_POL=1` visibly changed a
render with `BH_POL` unset although the transport is mathematically a pure side
channel. One function = one codegen = bitwise-identical states. Verified:
TIMEDELAY lens byte-identical with pol on/off; standard-lens EXR capture
shows 0 differing pixels.

### INVARIANT: camera paths and sequential export are pure functions

The camera paths (orbit / dolly-in / plunge) drive the spherical camera
(`radius/azimuth/elevation`) as a pure function of path time `camPathT`,
with the start pose frozen when a path first plays. Pausing keeps both the
pose and `camPathT`; Restart or choosing another path clears them. Nothing else may feed
the pose: no wall-clock, no GPU-load-dependent phase, no user input while
playing (the path block runs AFTER the input callbacks and overrides them
deliberately). `BH_SEQ` rides the live loop — which keeps the uniform
buffers fresh (N-body, path pose, exposure) — but exports through the
STILL pipeline (private textures, Halton jitter indexed by sample number,
fresh accumulation). `BH_SEQ_SPP` sets the nominal budget. The adaptive
loop can spend up to three times that budget and stop early when few
pixels remain active. See [the sampling loop](docs/QA.md#choose-an-output).
Filenames:
`exrNameOverride` (SEQ's `seq_%04d.exr`) takes precedence, then `BH_STAMP`
(regression keys), then the legacy pid-based name — never let a capture
name depend on the pid when determinism is the point. `BH_SEQ` and
`BH_QA` are mutually exclusive by construction (`BH_SEQ` clears `qaMode`):
both pin the clock, but one wants a single pinned capture and the other a
full-quality pass per frame.

### INVARIANT: QA mode pins the animation clock

`deltaTime` is wall-clock (`glfwGetTime()`); `sys.time` feeds the nebula and
scintillation phases. Wall-clock deltas make every capture depend on GPU
load — a heavier mode (polarization transport) shifted the phase and
re-rolled the aliased corner pattern of an otherwise bit-identical scene.
`qaMode` therefore pins `deltaTime = 1/60`, pins the EDR headroom (display
brightness feeds `stateHash()` and would restart accumulation), and ignores
keyboard and mouse input. Any golden-image regression
harness or A/B neutrality check depends on this; do not reintroduce live
timing under `BH_QA=1`.

### INVARIANT: the launch momentum is null — ray directions must be unit

The ZAMO tetrad map `k_(a) → p_μ` is linear, so the launched momentum
`p = E_loc · T(n)` is null **iff `n` is a unit 3-vector**. A non-unit ray
direction silently launches a timelike (or spacelike) geodesic: the null
norm comes out `E_loc²(|n|² − 1)`, and from then on every step is the wrong
orbit. This is not hypothetical — a test ray with `|rd|² = 0.9953` produced
`2H = −5.2e-3` and a +45% drift of the transported `w·k` over one lensed
pass (found Dec 2026, TEST 33 Case C).

The deeper reason this matters: the momentum RHS
`ṗ_r = (∂_r(R/Δ) − Δ′p_r²)/(2Σ)` (and its θ twin) is the **exact**
Kerr-Newman null-geodesic flow only on the constraint surface `H = 0`. The
full Hamiltonian `ṗ_μ = −∂_μH` carries two extra pieces,
`+ (∂_μΣ/Σ)·H` for μ = r, θ (`Σ′ = 2r`, `Σ_θ = −2a²sinθcosθ`), coming from
the `∂_μ(1/Σ)` of the `p²/(2Σ)` terms. They vanish **identically** when
`H = 0` — which is why the shader may omit them — but for `H ≠ 0` the flow
drifts off the Levi-Civita connection by exactly `−(∂_μΣ/Σ)·H` per unit λ,
which is how the discrepancy was cornered: finite-differencing the true
super-Hamiltonian reproduced the tangent-evolution gap to all shown digits
in both rows. Consequences, pinned by tests:

- the renderer and the mirror both `normalize(rd)` before the ZAMO
  projection (shader raytrace kernel, `zamo_init`); TEST 33 Case 0 checks
  `|2H| < 1e-12` for deliberately non-unit probes;
- the `null condition preserved along the flow` check (TEST 27) measures
  DRIFT, not magnitude — a constant non-null offset would pass it. That is
  correct as written (drift is the integrator's crime; magnitude is the
  launcher's), which is exactly why Case 0 exists;
- if massive-particle tracing is ever added (H ≠ 0 by design), the two
  `∂(1/Σ)` terms MUST be added to `ṗ_r, ṗ_θ` — the comment at the shader's
  `d.pr` assignment spells them out.

### INVARIANT: the MP binary tracer is error-controlled, and its budget is EVALUATIONS

`trace_mp` integrates the chaotic binary scattering with a Dormand–Prince
5(4) embedded pair (FSAL, `rtol = 1e-6`, absolute error scale
`1e-3·r_min` tied to the local curvature scale, geometric step cap
`0.10·r_min/E` clamped to [1e-6, 0.5], standard clamped controller with
safety 0.9 and factor limits [0.2, 6], accept-at-floor). This replaced an
open-loop heuristic (`h = min(0.03·E/|a|, 0.10·r_min/E)`), which could not
see accumulated error — fatal in the one place it matters, because the
capture-basin boundary this tracer renders is FRACTAL and lives exactly
where the error does.

Do not regress any of these without re-deriving them:

- **The absolute error scale is geometry-tied** (`1e-3·r_min`), NOT a fixed
  constant. A fixed atol makes the controller run needlessly tight steps in
  the far field (the camera sits at ~40m, so `rtol·|p|` there forces h ~
  0.15 instead of the 0.5 cap — ~3× wasted work), while a fixed atol loose
  enough for the far field under-resolves the throats. Tying atol to the
  distance to the nearest hole gives coarse far-field steps (the cap
  dominates, exactly as the old heuristic) and tight whirl steps from ONE
  knob.
- **The budget counts EVALUATIONS, not steps** (7200 ≈ the old 1500×4):
  adaptive stepping makes "steps" a meaningless resource unit — a rejected
  attempt costs the same 6 field evaluations as an accepted one.
- **`k1` is kept across REJECTED attempts** (it depends only on the
  unchanged state), and `k7` is reused as the next `k1` on acceptance
  (FSAL). The `|ẋ| = E` re-projection after acceptance perturbs the state
  by O(local error), so the reused `k1` technically belongs to the
  pre-projection state — that perturbation is below the per-step tolerance
  and keeps light-cone drift from accumulating (the mirror asserts the
  drift with the projection DISABLED, so the projection cannot hide
  integrator error — TEST 26).
- **Accept-at-floor** (`err > 1` but `h ≤ 1e-6` still accepts): guarantees
  the whirl always progresses; without it a ray could reject forever at the
  floor and burn its budget without moving.
- Delay (`∫U²dλ`), plane-crossing counts, and glow accumulate on ACCEPTED
  steps only — a rejected attempt moved nothing.
- TEST 35 certifies what is NEW here: rtol-halving convergence, the
  time-reversal roundtrip at fixed affine length (the mirror clips its
  final step to land exactly on λ_total — radius-based stops overshoot by
  up to a full step and would measure the stop, not the integrator),
  delay-integral convergence, and bit-exact determinism.

### INVARIANT: the Kerr tracer's null residual is MEASURED, not assumed

The single-hole RK4 integrates the tangent form of the geodesic equations,
which is the true Hamiltonian flow only ON the constraint surface H = 0.
The shader now evaluates the null residual every step — from the state and
the conserved quantities alone, no metric inverse:

    2H·Σ = Δ·p_r² + p_θ² − R/Δ − Θ

(verified by hand in Schwarzschild: both sides reduce to Δp_r² = r³/(r−1)
− L²). The residual is the natural error signal because the RHS drops the
∂(1/Σ) terms that are proportional to H — drift off the surface is exactly
the error the tangent form cannot see by itself.

Do not regress any of these without re-deriving them:

- **The controller is CLOSED-LOOP but bit-neutral in the healthy regime.**
  Above relative residual 1e-4 the NEXT step halves (`h_scale × 0.5`, floor
  1/256); at or below it, recovery is ×1.1/step clamped at 1.0 — so when
  the ray never leaves the surface, `h_scale` stays EXACTLY 1.0
  (`min(1.0·1.1, 1.0) == 1.0` bitwise) and `h *= 1.0` is an IEEE identity.
  Healthy rays are untouched to the last bit; TEST 36 check 5 asserts this
  on 12 smooth rays.
- **The residual is normalized by a scale that cannot vanish.** The divisor is
  |q| + |q_r| + K with q = Δp_r² + p_θ², q_r = R/Δ + Θ and K = (L − aE)² + Q_C.
  q and q_r both go to zero where p_r and p_θ turn together. Without K, fp32
  noise there read as a 1-4% violation, the step pinned at its floor, and the
  rescue re-pinned the momenta on every step so the ray never left the turn.
  That drew a dark arc across edge-on views (12,298 pixels at a = 0.9).
- **The rescue preserves the geodesic identity.** Above rel 1e-4 the state is
  re-projected with p_θ → ±√Θ and p_r → ±√R/Δ, which restores (E, L, Q_C) by
  construction. Skipped where Θ ≤ 0, since no null direction exists there.
- **The rescue slightly stales the w-pairing.** Polarization transport
  re-projects w against k each cycle; a rescued (p_r, p_θ) breaks that
  pairing until the next re-projection (≤ 8th-step cycle). The effect is
  confined to rays that were already 100× outside tolerance.
- TEST 36 certifies this in fp64: residual pinned ≤ 1e-6 on a whirl ray
  (selected by impact-parameter sweep near the critical capture
  parameter), the unmonitored control quantifying the drift, winding
  accuracy against a tiny-step monitored reference, exact single-shot
  rescue of a deliberately non-null state, and healthy-ray bit-neutrality.
  In fp64 the raw drift may sit under the 1e-8 fallback — the test then
  guards the plumbing, not the physics; the fp32 shader is where the
  monitor earns its keep. Measure both at the full run.

---

## 5. Post-Processing

- **Exposure first.** Bloom extraction, flare thresholding, and the grid's
  scene-occlusion test all operate on *exposed* values so their thresholds mean
  the same thing at any auto-exposure state.
- **Bloom threshold along luminance**, scaling the color, never per-channel
  `max()` — per-channel clipping shifts bloom hue.
- **Film grain after the tonemap**, scaled by √luminance. Grain added in linear
  HDR before ACES is half-wave rectified on black sky (lifts blacks).
- **False-color lenses bypass the photographic chain** (exposure, bloom, ACES);
  they are display-referred data visualizations and get gamma only.
- **The CAMetalLayer colorspace is extended-linear sRGB and the compositor
  applies the transfer function** — nothing in the shader gamma-encodes by
  hand. Setting the layer to plain sRGB while the shader writes linear (or
  vice versa) double-applies or drops the transfer; wide-gamut displays
  oversaturate or wash out everything.

---

## 6. Grid Rendering

### INVARIANT: Flat grid lines (depth < 0.008) use discard_fragment()

Alpha-blending hundreds of near-flat lines forms an opaque band
(`(1-0.03)^400 ≈ 0` transmission).

### INVARIANT: Scene occlusion tests EXPOSED luminance

```metal
if (scene_lum * sys.exposure > 0.05f) discard_fragment();
```

The scene texture is pre-exposure HDR; a fixed threshold on raw values makes
grid occlusion drift with auto-exposure.

---

## 7. Compiler & Precision

### INVARIANT: One precision policy on BOTH shader compile paths — relaxed, never fast

- Runtime path: `MTLMathModeRelaxed` (macOS 15+); pre-15 falls back to
  `fastMathEnabled = NO`, which is strictly SAFER (the deprecated API has no
  relaxed setting).
- Offline path: `scripts/build_metallib.sh` passes `-fmetal-math-mode=relaxed`
  (or `-fno-fast-math`, strictly safer, on older toolchains).

Be precise about what relaxed means: it PERMITS non-IEEE sqrt/division while
preserving Inf/NaN — it is not "IEEE-compliant fast math" (no Metal mode is).
It is a deliberate 3× performance trade-off: the fp64 mirror suite certifies
the algorithm, and A/B captures against `MTLMathModeSafe` show sub-1% mean
pixel differences. Full fast math (`MTLMathModeFast`) remains FORBIDDEN — it
additionally flushes NaN and reassociates aggressively, and historically made
the disk vanish at edge-on angles. If the metallib toolchain disappears, the
build script deletes any stale metallib so the app cannot silently prefer an
outdated binary over freshly edited source.

### INVARIANT: ARC on the Objective-C++ sources

`src/main.mm` and `imgui_impl_metal.mm` are written ARC-style. Compiled without
`-fobjc-arc` every implied release is a no-op: ~100 MB leaked per window
resize, plus per-frame ImGui transients. The flag is per-source in
CMakeLists.txt.

### INVARIANT: Shader edits must be dependency-tracked

The metallib + fallback-copy commands use `add_custom_command(OUTPUT … DEPENDS
shaders/geodesic.metal include/ShaderCommon.h …)`. POST_BUILD commands only run
on relink, which silently serves stale shaders after `make`.

The build script probes the SDK-specific invocation and then the default
toolchain. Keep compiler and linker selection together. A failed capability
probe may select runtime compilation. Errors compiling the actual shader
must fail the build. Fate diagnostics require the staged sources even with
a valid library present.

---

## 8. Diagnostic Tools

- **Captures.** PPM uses exclusive creation and displays the composited result in SDR. The EXR writer can truncate an existing file and stores pre-display half-float RGB. Use a fresh output directory.
- **QA.** `BH_HEADLESS=1 BH_QA=1` runs 100 frames offscreen. The default request at frame 90 writes frame 91. `BH_FATE_FRAME` selects the request frame.
- **Fate probes.** `BH_FATE_DEBUG=1` suppresses the UI and forces replacement. Read the [diagnostic channels](docs/QA.md#ray-diagnostics) from EXR for exact values. The SDR screenshot applies a transfer function.
- **Performance.** The [benchmark script](scripts/benchmark.sh) reports CPU encode through GPU completion. Use the reported frame count and check all six scene labels.
- **Validation.** Run [the physics and image checks](docs/VALIDATION.md) separately from timing. IDs 28–30 are unused. Check for skipped GPU probes.
- **Reading EXR files**: the writer uses ZIP compression, whose chunk payload
  is predictor-encoded — undo the delta predictor (`d[i] += d[i-1] - 128`,
  byte-wrapped) FIRST, then de-interleave even/odd bytes (first half = even).
  A decoder that skips the predictor reports phantom NaN/Inf on perfectly
  clean files — this bit us once.

## 8b. Constraint-Monitor Traps (Loop 21 field notes)

Three fp32-specific failure modes, each reproduced bit-for-bit in an fp32
numpy replica of the integrator before fixing, and each fixed at the root:

1. **The wall-Zeno deadlock.** Near a polar wall p_th -> 0, so the per-step
   theta motion |dtheta|*h falls below half an ulp of theta (~3.14,
   ulp 2.4e-7): theta FREEZES in fp32, Theta(theta_frozen) is a constant,
   and the floor rescue re-projects p_th to the SAME sqrt(Theta) every step
   — erasing the wall force's deceleration before it can act. Result: a
   period-1 limit cycle (RK4 step, rescue restore, bit-identical state) that
   burns the entire step budget. **Fix: the coordinate-motion floor** —
   raise the step until |dtheta|*h >= 2*ulp(theta), capped at 0.02 — and
   gate it to fire only when the step is ALREADY at its absolute floor
   (the deadlock condition; ungated it inflates ordinary mid-whirl
   theta-turn steps and degrades the photon-sphere whirl residual). The
   same deadlock exists at a RADIAL turning point (p_r -> 0 freezes r;
   the rescue re-pins p_r to the same sqrt(R/Delta)) — the floor covers
   r with the same gating.
2. **The zero-dwall cap.** A polar-wall step cap of the form
   `0.5*max(dwall, 0)/|dtheta|` zeroes the step for any ray AT or past the
   wall. Worse: for a QC ~ 0 whirler the wall sits at theta_min =
   pi/2 - 5e-34 (xw = 1 - QC/L^2), so dwall ~ 1e-33 and the cap floors
   EVERY step of the photon-sphere whirl — TEST 13's retrograde critical
   boundary moved 4% inward (near-critical whirlers captured early).
   **Fix: the cap applies only to near-polar walls (theta_min < 0.05), and
   only outside the wall heading in, with |dtheta| > 1e-6.** Mid-latitude
   turns are not impulses; capping them stalled rays launched at their own
   turning angle.
3. **The noise-threshold trap (a fix that wasn't — and a decode bug that
   hid it).** Theory: the fp32 evaluation of the null residual is itself
   noisy in the cancellation zones (Theta = QC - L^2c^2/s^2, R/Delta =
   P^2/Delta - B — subterms of magnitude ~100-140, ulp ~1.2e-5), sitting
   at the halving threshold and noise-driving h_scale to its floor. A
   noise-clearing threshold (halve_thr = max(1e-5, 2.4e-6*subterm_max/
   (q+qr))) DID appear to clear every exhausted ray — but the probe
   decode counted fate 3 (disk hits) as "exhausted", so the zero was
   vacuous; the real exhausted population (fate 0) barely moved. Worse,
   the elevation disables monitoring exactly where q ~ qr ~ 0 (whirlers)
   or where subterm magnitudes explode near the pole (L^2/sin^2 ~ 1e4):
   precisely the zones where drift is most dangerous. The measured
   exhaustion reduction came from UNMONITORED trajectory drift, not from
   integration health. **Shipped design: rescue-first control (Loop 22 —
   see section 8c; halve 1e-4 = rescue 1e-4) plus fixes 1 and 2.**

4. **Telemetry is not free.** The extended fate-probe snapshot variables
   (~27 loop-carried floats/float3s) cost ~12% of frame time in the
   production kernel even when no probe is requested — they are compiled
   in only when BH_FATE_DEBUG is set. The host then defines BH_TELEMETRY=1 and
   compiles from source, because the precompiled metallib has no probes.

5. **The cancelling wall root.** The polar wall is the smaller root of
   a²x² − bx + L² = 0 with b = Q_C + L² + a². Written as
   (b − √(b² − 4a²L²))/(2a²) it subtracts nearly equal numbers, and in fp32 it
   returns 0 for |L| below about 0.01 at b ~ 60. The wall then disappears for
   the near-axis rays that need it, which scattered speckles over spinning-hole
   renders and cost most of the frame time (112 → 16 ms). Use
   2L²/(b + √(b² − 4a²L²)), as `kerr_sin_wall` does. fp64 hides this, so the
   mirror suite passed throughout. TEST 42 checks it in fp32.

Field methodology: the fp32 replica (numpy, np.float32 throughout, shader
launch constants hardcoded) reproduces app behavior EXACTLY — use it before
touching the shader. Beware when extracting test functions from
validate_physics.py: module-level code runs on exec (use AST FunctionDef
extraction) and `_H` is redefined as Planck's constant later in the file.

## 8c. The fp32 Drift Floor and the Rescue-First Controller (Loop 22 field notes)

### INVARIANT: the fp32 RK4 integrator has a genuine constraint-drift floor — thresholds below it noise-drive the controller to a crawl

The 12x frame-time regression traced to the constraint controller, not the
integrator: with halve_thr = 1e-5, the fp32 RK4 monitor residual cannot get
below ~1e-5..2e-5 RELATIVE at healthy step sizes (h ~ 0.3–0.8) — proven with
a full-fp32 shader replica (`/tmp/rep32f.py`): the same state evaluated in
fp32 and fp64 gives the identical residual, so it is real off-shell drift of
the fp32 state, not evaluation noise. An unachievable halving threshold makes
h_scale noise-equilibrate at ~0.006 (halve/recover oscillation), every ray
crawls ~7x slower, and the 4800-step wall-crawl budget becomes 42–49% of
frame time. **The controller's halving threshold must sit above the
integrator's fp32 drift floor. Shipped design (rescue-first): halve only
above rel 1e-4 (simultaneously the rescue threshold); tolerate the
(1e-5, 1e-4) band with x1.1 recovery; rescue (full Carter re-projection)
still fires above 1e-4, so error is never allowed to accumulate unchecked.
The exhausted rays once accepted here as deep pole-grazers were the two
defects described in 8b item 5 and section 4; with those fixed, at
most 5 of 960,000 rays stay unresolved in the views checked.**
Physics results are unchanged: the full 201-check suite passes
before and after, and the mirror's controller was updated in lockstep
(including the post-h_scale-multiply step re-floor `max(h, 1e-4)` — a
mirror/shader parity point easy to miss: the shader re-floors the step AFTER
scaling by h_scale).

### INVARIANT: two rays per thread LOSES ~20% on Apple Silicon — occupancy is the regulator

Measured on the 1200×800 thin-disk scene after the rescue-first fix
(74 ms baseline): tracing two rays per thread with a half-width dispatch
costs 80 ms with far-apart pairing (x, x+w/2) and 92 ms with adjacent pairing
(2x, 2x+1) — worse both ways. The per-ray math is sequential inside the
thread, so there is no instruction-level parallelism to harvest; halving the
thread count just halves the latency-hiding pool. The GPU is occupancy-bound
on this workload, not issue-bound. The kernel was restructured anyway into
`shade_pixel(pix, out, statsTex, accumTex, cam, objs, u_obj, sys)` returning
the color (alpha-0 = refine-skip, nothing written) with a thin entry kernel —
that refactor is perf-neutral (~76 ms) and is the right shape if a future
multi-ray scheme ever needs it. Do not re-attempt multi-ray-per-thread on
this hardware without a fundamentally different integration structure.

---

## Quick Reference: What NOT to Change

| Guard | Why |
|-------|-----|
| `E = −1` past-directed congruence (`α − ω√g_φφ n_φ` denominator) | Kerr frame-dragging handedness |
| `vol_w = dlam/(0.06·max(r,1))` on glow/ergo/jet | step-density-invariant volumetrics |
| `fabs(d.pth)/(fabs(s.pth)+1)` in the step controller | resolves stiff polar turning points |
| Polar-cap φ: π-replay scaffolding + stage-point sweep quadrature | BL axis singularity (a bare freeze drops a ~π sweep — TEST 37) |
| `clamp(prev_cos/(prev_cos - cos_th), 0, 1)` | below-plane disk visibility |
| `d.t = (E·A − a(r−Q²)L)/(ΣΔ)` and `LENS_TIMEDELAY` skips the closed-form path | coordinate-time integral correctness |
| `kerr.L_arr` in the g-factor (never `kerr.L`) | Doppler asymmetry sign |
| `U_denom <= 1e-6 → no emission` | spacelike-orbit guard |
| Signed-spin ISCO/photon branches in `kerr_radii()` | retrograde disks |
| `lumBuffer[currentFrame]` read before memset | exposure convergence |
| `min(g⁴, 15)` | HDR cap for tonemapping |
| Relaxed math (not fast math) on both compile paths | geodesic precision |
| Sanitize + clamp both accumulation inputs (`60000` half ceiling) | half storage saturates to Inf above 65504 |
| First Welford sample replaces, never blends | undefined statsTex seeding |
| `-fobjc-arc` on the .mm sources | memory leaks |
