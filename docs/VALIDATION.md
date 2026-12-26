# Physics validation

[Run the suite](../README.md#validation) · [Image comparisons](QA.md#compare-rendered-images) · [Recorded results](#full-run-2026-12-26)

The [test script](../tests/validate_physics.py) prints 39 numbered groups. IDs 28–30 are absent. The IDs below match the log, so a failure in test 31 can be located directly. A group can run several checks.

| When investigating | Start with | What else to check |
| --- | --- | --- |
| Horizon size, shadow or disk edge | 1–6, 12–17, 25, 31, 41 | Compare bare rays with the rendered shadow. Disk occlusion changes the visible silhouette. |
| Light transport and color | 7–11, 15, 18–19, 27, 32–34, 38–39 | Check lens, emitter, observer and display settings separately. |
| Binary scattering | 20–24, 26, 35 | Inspect conserved quantities and convergence near capture boundaries. |
| Streaks or unresolved rays | 17, 36–37, 40, 42 | Inspect the single-precision checks and the actual GPU fate map. |

**Coverage depends on the executable.** Test 31 uses the app to measure the shadow. Test 42 runs single-precision arithmetic checks and uses the app for its last two ray counts. Look for skips in the log even when the process succeeds. These tests do not exercise the interactive window, display calibration or every export format.

## Full run 2026-12-26

Tested [`f51ade1`](https://github.com/mstits/Metal-Blackhole/commit/f51ade1ca464550743087e257d0de7c46d12f171) in Release mode on an Apple M4 Max running macOS 27.3.1 with Python 3.15.3. The physics suite ran first, followed by the image comparisons. Both used macOS background priority and `BH_BACKGROUND_QA=1`. Timing from this run is unsuitable for benchmarking.

### Physics

**206 checks passed across all 39 groups. No failures or skips.** The log included both sets of GPU probes.

| GPU check | Observed result | Acceptance limit |
| --- | --- | --- |
| 31 · Shadow boundary | Largest absolute difference across 10 edge measurements was 1.26 pixels | 2.5 pixels |
| 42 · Spin 0.9, elevation 1.10 rad | 3 of 960,000 rays exhausted the integration budget | At most 100 |
| 42 · Spin 0.9, elevation 1.45 rad | 0 of 960,000 rays exhausted the integration budget | At most 100 |

### Image regression

**8 of 8 scenes matched at zero tolerance.** Each 1200 × 800 frame contributed 2,880,000 decoded RGB samples. Across all 23,040,000 samples the maximum absolute difference was zero.

| Scenes | Matches | Differing samples |
| --- | ---: | ---: |
| `disk-thin`, `disk-vol` | 2/2 | 0 |
| `pol-wheel`, `timedelay`, `ringorder` | 3/3 | 0 |
| `mp-binary` | 1/1 | 0 |
| `obs-orbit`, `obs-infall` | 2/2 | 0 |

The [regression harness](../scripts/regress.sh) compared fresh captures against the same Mac's existing EXRs recorded at `10a6fa0`. All eight reference files retained their original SHA-256 checksums. This establishes agreement with those images on this machine. The numerical checks above independently test the physics.

## Test index

Most checks compare double-precision Python calculations with analytic results, independent numerical solutions or conservation laws. Rows that invoke the app include the host and Metal shader in the comparison.

| § | Test | Reference |
|---|------|-----------|
| 1 | Kerr **and** Kerr-Newman horizons, extremal RN | closed form |
| 2 | BPT ISCO, prograde **and retrograde** branches (9M limit) | BPT 1972 |
| 3 | Photon-sphere instability — a genuinely dynamical test | null geodesic condition |
| 4 | Capture boundary bisection: `\|L\| = √27/2` to 1e-6 | critical impact parameter |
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
| 41 | **Critical capture parameter b_c for spinning AND charged holes**: the unstable photon orbit's b = \|L\| from a 2D Newton double-root solve of the radial potential R = P² − Δ(L−aE)² (no transcribed closed forms — continuation from the Schwarzschild seed; reproduces r_ph = 1.5 rs, b_c = 3√3/2 exactly, and the Reissner-Nordström closed form at a=0, Q≠0), cross-checked branch-by-branch (prograde/retrograde) against the mirror tracer's bisected capture boundary with the conserved L taken from zamo_init — the whole conserved-quantity chain including the charge terms in Δ, unpinned for Q ≠ 0 until now | double-root Newton + tracer bisection, subextremal only |
| 42 | **fp32 conditioning**: the polar-wall angle evaluated with every operation rounded to fp32 matches fp64 to 1e-6 (the textbook root is the failing control), the null residual stays small where p_r and p_θ turn together, and the app itself leaves at most 100 of 960,000 rays unresolved at a = 0.9 | fp32 rounding + app fate map |
