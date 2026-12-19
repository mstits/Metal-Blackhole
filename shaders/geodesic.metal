#include <metal_stdlib>
using namespace metal;

// Structs (SimObject, CameraData, SystemUniforms, ObjectsUniform, GridUniforms)
// are provided by ShaderCommon.h, prepended at compile time.

// --- NOISE (background nebula + jets) ---

static inline float hash13(float3 p3) {
    p3  = fract(p3 * 0.1031f);
    p3 += dot(p3, p3.yzx + 33.33f);
    return fract((p3.x + p3.y) * p3.z);
}

static inline half noise_half(float3 x) {
    float3 i = floor(x);
    float3 f = fract(x);
    f = f*f*(3.0f-2.0f*f);
    float h000 = hash13(i+float3(0,0,0));
    float h100 = hash13(i+float3(1,0,0));
    float h010 = hash13(i+float3(0,1,0));
    float h110 = hash13(i+float3(1,1,0));
    float h001 = hash13(i+float3(0,0,1));
    float h101 = hash13(i+float3(1,0,1));
    float h011 = hash13(i+float3(0,1,1));
    float h111 = hash13(i+float3(1,1,1));
    return (half)mix(mix(mix(h000, h100, f.x), mix(h010, h110, f.x), f.y),
                    mix(mix(h001, h101, f.x), mix(h011, h111, f.x), f.y), f.z);
}

// --- BLACKBODY COLOR ---
// Luminance-normalized linear-sRGB chromaticity of a Planck spectrum,
// indexed by log10(T) in [3.0, 4.6] (1000 K .. ~40000 K, 32 entries).
// Baked offline: Planck x CIE-1931 CMFs (Wyman-Sloan-Shirley fits) -> XYZ -> sRGB.
// A Doppler/gravitationally shifted blackbody is exactly another blackbody at
// T_obs = g * T_emit, so disk color = BB_LUT(g * T) is the physically correct
// treatment (an RGB tint cannot move along the Planckian locus).
constant float3 BB_LUT[32] = {
    float3(4.28961f, 0.12308f, 0.00000f),  //    1000 K
    float3(3.95561f, 0.22237f, 0.00000f),  //    1126 K
    float3(3.61761f, 0.32284f, 0.00000f),  //    1268 K
    float3(3.28964f, 0.42033f, 0.00000f),  //    1428 K
    float3(2.98092f, 0.51210f, 0.00000f),  //    1609 K
    float3(2.69679f, 0.59656f, 0.00000f),  //    1812 K
    float3(2.43484f, 0.67163f, 0.02771f),  //    2040 K
    float3(2.19622f, 0.73653f, 0.08751f),  //    2298 K
    float3(1.98397f, 0.79219f, 0.16113f),  //    2588 K
    float3(1.79676f, 0.83907f, 0.24797f),  //    2914 K
    float3(1.63279f, 0.87784f, 0.34675f),  //    3282 K
    float3(1.49008f, 0.90927f, 0.45562f),  //    3696 K
    float3(1.36662f, 0.93420f, 0.57227f),  //    4163 K
    float3(1.26041f, 0.95347f, 0.69411f),  //    4688 K
    float3(1.16955f, 0.96793f, 0.81842f),  //    5279 K
    float3(1.09224f, 0.97838f, 0.94254f),  //    5946 K
    float3(1.02678f, 0.98558f, 1.06399f),  //    6696 K
    float3(0.97158f, 0.99021f, 1.18065f),  //    7541 K
    float3(0.92519f, 0.99288f, 1.29083f),  //    8492 K
    float3(0.88628f, 0.99410f, 1.39333f),  //    9564 K
    float3(0.85368f, 0.99429f, 1.48745f),  //   10771 K
    float3(0.82635f, 0.99378f, 1.57291f),  //   12130 K
    float3(0.80342f, 0.99284f, 1.64980f),  //   13661 K
    float3(0.78415f, 0.99163f, 1.71846f),  //   15385 K
    float3(0.76790f, 0.99031f, 1.77943f),  //   17326 K
    float3(0.75417f, 0.98895f, 1.83332f),  //   19513 K
    float3(0.74252f, 0.98762f, 1.88081f),  //   21975 K
    float3(0.73261f, 0.98635f, 1.92256f),  //   24748 K
    float3(0.72415f, 0.98517f, 1.95922f),  //   27872 K
    float3(0.71690f, 0.98407f, 1.99138f),  //   31389 K
    float3(0.71067f, 0.98308f, 2.01958f),  //   35350 K
    float3(0.70530f, 0.98218f, 2.04432f),  //   39811 K
};

static inline float3 blackbody_color(float T) {
    float u = (log10(max(T, 1.0f)) - 3.0f) / 1.6f * 31.0f;
    u = clamp(u, 0.0f, 30.999f);
    int   i = int(u);
    float f = u - float(i);
    return mix(BB_LUT[i], BB_LUT[i + 1], f);
}

// Diverging blue-white-red colormap for the redshift lens, centered at t=0.5.
static inline float3 diverging_map(float t) {
    t = clamp(t, 0.0f, 1.0f);
    float3 blue  = float3(0.13f, 0.30f, 0.89f);
    float3 white = float3(0.95f, 0.95f, 0.95f);
    float3 red   = float3(0.85f, 0.10f, 0.09f);
    return (t < 0.5f) ? mix(red, white, t * 2.0f)
                      : mix(white, blue, t * 2.0f - 1.0f);
}

// "Hot" colormap (black -> red -> orange -> white) for the EHT lens.
static inline float3 hot_map(float t) {
    t = clamp(t, 0.0f, 1.0f);
    return float3(clamp(3.0f * t,        0.0f, 1.0f),
                  clamp(3.0f * t - 1.0f, 0.0f, 1.0f),
                  clamp(3.0f * t - 2.0f, 0.0f, 1.0f));
}

// Sequential "delay" colormap (indigo -> teal -> yellow -> white) for the
// time-delay lens. Luminance rises monotonically, so no two delays share a
// color. Mirrored by the legend in src/main.mm.
static inline float3 delay_map(float t) {
    t = clamp(t, 0.0f, 1.0f) * 3.0f;
    const float3 c0 = float3(0.10f, 0.05f, 0.30f);
    const float3 c1 = float3(0.00f, 0.45f, 0.55f);
    const float3 c2 = float3(0.95f, 0.85f, 0.25f);
    const float3 c3 = float3(1.00f, 0.98f, 0.92f);
    if (t < 1.0f) return mix(c0, c1, t);
    if (t < 2.0f) return mix(c1, c2, t - 1.0f);
    return mix(c2, c3, t - 2.0f);
}

// Fate-probe snapshots are loop-carried state that costs every ray registers.
// The host defines BH_TELEMETRY=1 only when BH_FATE_DEBUG is set.
#ifndef BH_TELEMETRY
#define BH_TELEMETRY 0
#endif

// --- BACKGROUND ---

// Nominal photospheric temperature of the procedural point stars (K). The
// Doppler color shift treats them as blackbodies at this temperature: a
// blackbody observed with Doppler factor D is EXACTLY a blackbody at D*T
// (Wien covariance: B_nu(T)/nu^3 invariance gives B_nu(D*T)(nu) =
// D^3 * B_nu(T)(nu/D)), so the chromatic factor is the blackbody_color LUT
// ratio and the D^4 bolometric factor already applied is the other half of
// the exact law. The star sprites' RGB is not literally that blackbody, but
// the HUE shift is the right one and the static-camera case is bit-exact
// (ratio = blackbody_color(T)/blackbody_color(T) = (1,1,1)).
#define T_STAR 6500.0f

static inline float3 star_doppler_tint(float D) {
    // Guard: D comes from gamma(1 + beta*d) >= 0; a degenerate D<=0 must not
    // reach log10 inside blackbody_color.
    D = max(D, 1e-3f);
    float3 c_shift = blackbody_color(T_STAR * D);
    float3 c_rest  = blackbody_color(T_STAR);
    return float3(c_shift.x / c_rest.x, c_shift.y / c_rest.y,
                  c_shift.z / c_rest.z);
}

static inline void sampleBackground_parts(float3 rd, float time, float scint,
                                          float nebula_int,
                                          thread half3& nebula,
                                          thread half3& stars) {
    // Default: dark, smooth sky. Under single-sample raycasting through
    // curved spacetime the star layer is point-sampled against a lensing
    // map whose magnification swings by orders of magnitude — a moiré
    // factory. Two tames: (1) stars are SMOOTH SPRITES (hashed center inside
    // the cell, Gaussian profile in angular distance) instead of binary
    // cell hits, and (2) the sprite is accumulated over the 27-cell
    // neighborhood so a star near a cell edge is seen from BOTH sides —
    // without the neighborhood scan the profile would be clipped exactly at
    // the cell grid, replacing point aliasing with grid aliasing. Temporal
    // accumulation (jittered rays) does the rest.
    float n1 = (float)noise_half(rd * 2.5f + time * 0.04f);
    float n2 = (float)noise_half(rd * 4.5f - time * 0.02f);
    nebula = mix(half3(0.001h, 0.002h, 0.006h),
                 half3(0.012h, 0.006h, 0.024h),
                 (half)n1 * 0.5h + 0.5h) * (half)nebula_int;
    nebula += half3(0.04h, 0.015h, 0.06h) * pow(max(0.0f, n2), 4.0f) * (half)nebula_int;

    stars = half3(0.0h);
    if (scint > 0.0f) {
        const float GRID = 600.0f;
        // Sprite width ~ 0.3 cell: compact enough that the profile is < 0.5%
        // at the 1-cell edge of the guaranteed 27-neighborhood coverage (a
        // wider sprite would leave a faint square clip ring at the scan
        // boundary), yet ~1 camera pixel at default FOV — smooth where the
        // pixel resolves it, and the lensed demagnification map does the rest.
        const float SIGMA = 0.0005f;
        float3 p = rd * GRID;
        float3 id = floor(p);
        for (int oz = -1; oz <= 1; oz++) {
            for (int oy = -1; oy <= 1; oy++) {
                for (int ox = -1; ox <= 1; ox++) {
                    float3 cid = id + float3(float(ox), float(oy), float(oz));
                    float h = hash13(cid);
                    if (h > 0.99995f) {
                        // Star center: hashed offset inside the cell — the
                        // offset stays within ±0.3 cell so the sprite core
                        // is well inside the triggering cell and the
                        // neighborhood scan covers the full profile.
                        float3 o = float3(hash13(cid + 11.7f),
                                          hash13(cid + 23.3f),
                                          hash13(cid + 37.9f)) - 0.5f;
                        float3 p_star = (cid + 0.5f + 0.6f * o) / GRID;
                        float dstar = length(rd - normalize(p_star));
                        float sprite = exp(-dstar * dstar / (2.0f * SIGMA * SIGMA));
                        float pulse = 1.0f + scint * 0.5f * sin(time * 4.0f + h * 100.0f);
                        stars += half3(0.9h, 1.0h, 1.2h)
                               * (half)(pulse * pow(hash13(cid + 0.5f), 30.0f) * 4.0f * sprite);
                    }
                }
            }
        }
    }
}

// Lat-long checkerboard sky for the lensing-map lens: makes light deflection
// legible with all astrophysics stripped out (DNGR Fig. 13 convention: distinct
// quadrant tints + a marked antipode patch so multiple images are identifiable).
static inline float3 checker_sky(float3 rd, float3 cam_fwd) {
    float th = acos(clamp(rd.y, -1.0f, 1.0f));
    float ph = atan2(rd.z, rd.x);
    const float cell = 0.2617994f;             // 15 degrees
    float parity = fmod(floor(th / cell) + floor((ph + 3.14159265f) / cell), 2.0f);
    float3 base = (parity < 0.5f) ? float3(0.05f, 0.06f, 0.09f) : float3(0.55f, 0.58f, 0.65f);
    // Quadrant tint: hemisphere (up/down) x (front/back relative to phi=0).
    float3 tint = float3(1.0f);
    if (rd.y >  0.0f && cos(ph) >  0.0f) tint = float3(1.0f, 0.75f, 0.75f);
    if (rd.y >  0.0f && cos(ph) <= 0.0f) tint = float3(0.75f, 1.0f, 0.75f);
    if (rd.y <= 0.0f && cos(ph) >  0.0f) tint = float3(0.75f, 0.80f, 1.0f);
    if (rd.y <= 0.0f && cos(ph) <= 0.0f) tint = float3(1.0f, 1.0f, 0.72f);
    float3 col = base * tint;
    // Antipode patch (directly behind the camera): every appearance of this red
    // spot in the image is one more image order of the same sky point.
    if (dot(rd, -cam_fwd) > 0.9986f) col = float3(0.9f, 0.08f, 0.08f);
    return col;
}

// =====================================================================
// EXACT KERR-NEWMAN NULL GEODESICS — super-Hamiltonian first-order form.
//
//   Boyer-Lindquist coordinates, Carter-separated potentials, but the
//   integrator evolves the MOMENTA (p_r, p_theta) with Hamilton's
//   equations instead of the +/-sqrt(R), +/-sqrt(Theta) root-tracking
//   form. The root form freezes at turning points (sqrt(max(R,0)) has
//   zero derivative in the forbidden region); the Hamiltonian form
//   passes through them smoothly — the same reason DNGR (James et al.
//   2015, CQG 32 065001, Eq. A.15) chose it.
//
// Conventions (matching the host's slider semantics):
//   sys.spin    = a/M in [-1, 1]   (dimensionless Kerr spin)
//   sys.charge  = Q/M in [0, 1]    (dimensionless charge)
//   r, lambda   in rs = 2M units, so M = 1/2 and
//   Delta = r^2 - r + a^2 + Q^2,   "a" below = (a/M)/2,  Q = (Q/M)/2.
//
// Null-geodesic conserved quantities (E = -p_t = 1 by affine choice):
//   L  = p_phi
//   QC = p_theta^2 + cos^2(th) (L^2/sin^2(th) - a^2)      (Carter, mu = 0)
//
// On-shell (H = 0) Hamilton equations:
//   dr/dl      = Delta p_r / Sigma
//   dth/dl     = p_theta / Sigma
//   dphi/dl    = [a (r - Q^2) - a^2 L] / (Delta Sigma) + L / (Sigma sin^2 th)
//   dp_r/dl    = [ d/dr (R/Delta) - Delta' p_r^2 ] / (2 Sigma)
//   dp_th/dl   = [ -2 a^2 sin th cos th + 2 L^2 cos th / sin^3 th ] / (2 Sigma)
// with R(r) = P^2 - Delta [(L-a)^2 + QC],  P = r^2 + a^2 - a L,
//      Sigma = r^2 + a^2 cos^2 th,  Delta' = 2r - 1.
// The null condition Delta p_r^2 + p_th^2 = R/Delta + Theta(th) is enforced
// by the initial conditions and preserved to integrator accuracy.
// =====================================================================

struct KerrConst {
    float a;        // spin in rs units (= sys.spin / 2), signed
    float a2;
    float Q2;       // charge^2 in rs units (= (sys.charge / 2)^2)
    float E;        // conserved energy of the traced ray: -1 (past-directed).
                    // The pixel's light ARRIVES at the camera; its backward
                    // extension is the past-directed continuation of the
                    // arriving momentum. Tracing a future-directed E=+1 ray
                    // along the view direction instead integrates the TIME-
                    // REVERSED photon — harmless in Schwarzschild (t -> -t is
                    // an isometry) but mirrored in Kerr, which pairs the
                    // shadow's flattened side with the WRONG Doppler side.
    float L;        // traced ray's conserved L_z (for E = -1)
    float QC;       // Carter constant
    float L_arr;    // the photon's impact ratio xi = L/E = -L: used by the
                    // emitter g-factor g = 1/(U^t (1 - Omega xi)).
    float sin_wall; // |sin(theta)| at the polar turning point Theta = 0
    float th_wall;  // the same point as an angle in [0, pi/2]
};

// Polar turning point: the smaller root x = sin^2(theta) of
//   a^2 x^2 - (QC + L^2 + a^2) x + L^2 = 0.
// Written as 2L^2 / (b + sqrt(b^2 - 4 a^2 L^2)). The textbook form
// (b - sqrt(...)) / (2 a^2) subtracts nearly equal numbers: in fp32 it returns
// zero for |L| < ~0.01 at b ~ 60, which removes the wall for exactly the
// near-axis rays that need it. This form also covers a = 0.
static inline float kerr_sin_wall(float a2, float L, float QC) {
    float L2 = L * L;
    float b  = QC + L2 + a2;
    float root = sqrt(max(b * b - 4.0f * a2 * L2, 0.0f));
    return sqrt(clamp(2.0f * L2 / max(b + root, 1e-30f), 0.0f, 1.0f));
}

static inline float kerr_Sigma(float r, float cos_th, float a2) {
    return r * r + a2 * cos_th * cos_th;
}

static inline float kerr_Delta(float r, float a2, float Q2) {
    return r * r - r + a2 + Q2;
}

static inline float kerr_R(float r, KerrConst k) {
    float P = k.E * (r * r + k.a2) - k.a * k.L;
    float B = (k.L - k.a * k.E) * (k.L - k.a * k.E) + k.QC;
    return P * P - kerr_Delta(r, k.a2, k.Q2) * B;
}

static inline float kerr_Theta(float cos_th, float sin_th, KerrConst k) {
    // Floor sin^2 at 1e-12, NOT the 1e-4 the old guard used. The theta
    // potential Theta = QC + a^2 c^2 - L^2 c^2 / sin^2 must evaluate TRUE
    // near the axis: for a ray grazing the axis at rho_min = |L|/sqrt(QC)
    // below the old 1e-4 floor, the clamped Theta read positive inside the
    // geometrically forbidden band, the closed-loop residual then looked
    // on-shell there, and the (pr, pth) rescue scaled the state onto a fake
    // constraint surface — past the radial turning point and into a capture
    // that does not exist (b is far above b_crit for these rays). With the
    // 1e-12 floor the forbidden band reads Theta < 0 as it should: the
    // rescue's qr > 0 guard skips it and the controller sees the real
    // residual. fp32-safe: L^2/sin^2 at sin = 1e-6 is 1e8 * L^2, far below
    // the 3.4e38 half of fp32's range. Rays with sin >= 1e-4 are untouched,
    // so healthy trajectories keep their exact arithmetic.
    float s2 = max(sin_th * sin_th, 1e-12f);
    return k.QC + k.a2 * cos_th * cos_th - k.L * k.L * cos_th * cos_th / s2;
}

// Geodesic state and its lambda-derivative. The 6th component is the BL
// coordinate time t (for the time-delay lens): for a KN null geodesic,
// dt/dλ = g^{tν} p_ν = [E·A − a(r − Q²)L] / (ΣΔ), with
// A = (r²+a²)² − a²Δ sin²θ. The past-directed E=−1 congruence makes dt/dλ < 0
// (λ increases into the past); the lens shows the flight time −t. At a=Q=0
// this reduces to |dt/dλ| = r/(r−1): 1 at infinity, diverging at the horizon —
// exactly the Shapiro delay structure.
struct GeoState { float r, th, ph, pr, pth, t; };

static inline GeoState kerr_rhs(GeoState s, KerrConst k) {
    float c = cos(s.th);
    float sn = sin(s.th);
    float sn_g   = (sn >= 0.0f) ? max(sn, 1e-4f) : min(sn, -1e-4f);  // pole guard
    float s2     = sn_g * sn_g;
    float Sigma  = kerr_Sigma(s.r, c, k.a2);
    float Delta  = kerr_Delta(s.r, k.a2, k.Q2);
    float Dp     = 2.0f * s.r - 1.0f;                                 // Delta'
    float P      = k.E * (s.r * s.r + k.a2) - k.a * k.L;
    float B      = (k.L - k.a * k.E) * (k.L - k.a * k.E) + k.QC;
    float R      = P * P - Delta * B;
    float Rp     = 4.0f * s.r * P * k.E - Dp * B;                     // R'
    float D2     = Delta * Delta;
    float RoDp   = (Rp * Delta - R * Dp) / max(D2, 1e-12f);           // (R/Delta)'

    GeoState d;
    float inv_Sigma = 1.0f / Sigma;
    d.r   = Delta * s.pr * inv_Sigma;
    d.th  = s.pth * inv_Sigma;
    d.ph  = ((k.a * (k.E * (s.r - k.Q2)) - k.a2 * k.L) / max(Delta, 1e-9f) + k.L / s2) * inv_Sigma;
    // NOTE on exactness: the full Hamiltonian p-dot also carries -d(1/Sigma)
    // terms: p_r dot_true = p_r dot_here + (Sigma'/Sigma) * H, likewise for
    // p_theta with Sigma_theta = -2 a^2 sin(th) cos(th). On the null
    // constraint surface H = g^munu p_mu p_nu = 0 those terms vanish
    // IDENTICALLY, so this RHS is the exact Kerr-Newman null-geodesic flow.
    // Launch momenta are built null by construction (unit rd through the ZAMO
    // tetrad — see the raytrace kernel); a non-null state would integrate a
    // timelike/spacelike orbit and drift off the LC connection by
    // (dSigma/Sigma)*H per unit lambda. Tests 32/33 pin both facts.
    d.pr  = (RoDp - Dp * s.pr * s.pr) * 0.5f * inv_Sigma;
    // p_theta dot: the a^2 geometric term is bounded (|2 a^2 s c| <= a^2);
    // the L^2 polar-wall term diverges as sin^-3 toward the BL axis. The
    // divergence lives ENTIRELY inside the kinematically forbidden band
    // (Theta < 0), where no null direction exists and no accurate state ever
    // goes (the true trajectory turns exactly at Theta = 0). So the wall
    // force is evaluated as: TRUE force where Theta > 0 (the entire physical
    // approach and departure — exact dynamics, exact Carter conservation,
    // no clamp-induced residual plateau), ZERO where Theta <= 0 (RK4 stage
    // states that dip past the wall get a bounded kick instead of a 1/s^3
    // explosion; the hard-wall reflection after the step supplies the exact
    // elastic bounce there). This replaced an earlier magnitude clamp
    // (wall_fmax = 2000*Sigma), which could not conserve (L, QC) inside its
    // zone: the residual plateaued at ~5e-5 — under the rescue threshold,
    // over the halving threshold — pinning h_scale at its floor and crawling
    // wall-grazing rays into budget exhaustion.
    // The wall force F = 2 L^2 c / sin^3 is FROZEN at its wall-edge value
    // (evaluated at sin = |sin(theta_min)|) inside the forbidden band,
    // where the true force would explode as 1/sin^3. Freezing (rather than
    // the earlier zeroing) keeps the force CONTINUOUS at the band edge: a
    // hard jump there fed the closed-loop residual a ~6e-5 artifact every
    // straddling step, which sits in the halving band (1e-5, 1e-4) and
    // pinned h_scale at its floor — wall transits crawled 6x slower than
    // the same transit in fp64 and pole-on-view rays exhausted their whole
    // budget hovering at the wall. The frozen value still points outward
    // (restoring), the states that deep are transient RK4 stage debris
    // anyway, and the hard-wall reflection after the step supplies the
    // exact elastic bounce.
    float wall_f = 0.0f;
    if (k.L != 0.0f) {
        float s_min = k.sin_wall;
        float sn_f  = (sn >= 0.0f) ? max(sn, s_min) : min(sn, -s_min);
        wall_f = 2.0f * k.L * k.L * c / (sn_f * sn_f * sn_f);
    }
    d.pth = (-2.0f * k.a2 * sn * c + wall_f) * 0.5f * inv_Sigma;
    // Coordinate time (time-delay lens): dt/dλ = [E·A − a(r−Q²)L]/(ΣΔ).
    float A = (s.r * s.r + k.a2) * (s.r * s.r + k.a2) - k.a2 * Delta * s2;
    d.t   = (k.E * A - k.a * (s.r - k.Q2) * k.L) / (Sigma * max(Delta, 1e-9f));
    return d;
}

static inline GeoState geo_add(GeoState s, GeoState d, float h) {
    GeoState o;
    o.r = s.r + h * d.r;  o.th = s.th + h * d.th;  o.ph = s.ph + h * d.ph;
    o.pr = s.pr + h * d.pr;  o.pth = s.pth + h * d.pth;  o.t = s.t + h * d.t;
    return o;
}

// One RK4 step. No sign tracking: p_r, p_theta cross zero smoothly.
static inline GeoState kerr_rk4(GeoState s, float h, KerrConst k) {
    GeoState k1 = kerr_rhs(s, k);
    GeoState k2 = kerr_rhs(geo_add(s, k1, 0.5f * h), k);
    GeoState k3 = kerr_rhs(geo_add(s, k2, 0.5f * h), k);
    GeoState k4 = kerr_rhs(geo_add(s, k3, h), k);
    GeoState o;
    o.r   = s.r   + h * (k1.r   + 2.0f * (k2.r   + k3.r)   + k4.r)   / 6.0f;
    o.th  = s.th  + h * (k1.th  + 2.0f * (k2.th  + k3.th)  + k4.th)  / 6.0f;
    o.ph  = s.ph  + h * (k1.ph  + 2.0f * (k2.ph  + k3.ph)  + k4.ph)  / 6.0f;
    o.pr  = s.pr  + h * (k1.pr  + 2.0f * (k2.pr  + k3.pr)  + k4.pr)  / 6.0f;
    o.pth = s.pth + h * (k1.pth + 2.0f * (k2.pth + k3.pth) + k4.pth) / 6.0f;
    o.t   = s.t   + h * (k1.t   + 2.0f * (k2.t   + k3.t)   + k4.t)   / 6.0f;
    return o;
}

// =====================================================================
// POLARIZATION TRANSPORT.
//
// A light ray carries a polarization 4-vector w, parallel-transported along
// the null geodesic:  dw^mu/dλ = -Gamma^mu_nu_alpha w^nu kdot^alpha, with
// kdot^alpha the geodesic's tangent (for the traced ray, exactly its own
// dx/dλ — affine, E = -1). The contraction with the connection is computed
// from the metric and its PARTIAL DERIVATIVES only:
//
//   Gamma^mu_nu_a kdot^a = 1/2 g^{mu sigma} ( kdot^a d_nu g_{sigma a}
//                                           + kdot^a d_a  g_{sigma nu}
//                                           - kdot^a d_sigma g_{nu a} ).
//
// The KN metric is static and axisymmetric (d_t g = d_phi g = 0). That kills
// the d_nu / d_sigma derivatives ONLY when nu or sigma is t or phi; for
// nu or sigma in {r, theta} the t/phi momentum components kdot^t, kdot^phi
// still couple in through d_r, d_theta of g_tt, g_tphi, g_phiphi (P/Q terms
// in pol_rhs below), plus one r/theta cross term X. The full assembly is
// spot-checked against known Schwarzschild Christoffels in the pol_rhs
// comment, and every contraction is validated against a finite-difference
// of the metric itself in the fp64 mirror (TEST 32), so an algebra slip
// cannot survive.
//
// Only 5 covariant components (tt, tphi, phph, rr, thth) and their r/theta
// partials enter. Everything below is exact closed-form Kerr-Newman algebra
// (rs = 2M units: Delta = r^2 - r + a^2 + Q^2, Sigma = r^2 + a^2 cos^2 th,
// m = 2Mr - Q^2 = r - Q^2). The fp64 mirror validates every contraction
// against a finite-difference of the metric itself (TEST 32), so an algebra
// slip cannot survive.
// =====================================================================

struct KNMetric {
    // Covariant components and their r/theta partials (phi/t vanish).
    float gtt, gtphi, gphph, grr, gthth;
    float dr_gtt, dr_gtphi, dr_gphph, dr_grr, dr_gthth;
    float dth_gtt, dth_gtphi, dth_gphph, dth_grr, dth_gthth;
    // Contravariant: g^tt, g^tphi, g^phph, g^rr, g^thth.
    float gtt_u, gtphi_u, gphph_u, grr_u, gthth_u;
    // ZAMO frame scalars (gphph is the covariant component above).
    float alpha, omega;
};

static inline KNMetric kn_metric(float r, float c, float s, float a, float a2, float Q2) {
    // c = cos(th), s = sin(th) (s guarded > 0 by the caller's pole guard).
    float s2 = s * s;
    float Sigma = r * r + a2 * c * c;
    float Delta = r * r - r + a2 + Q2;
    float m     = r - Q2;                       // 2Mr - Q^2 in rs units
    float sc    = s * c;                        // sin(th)cos(th)
    float F     = (r * r + a2) * (r * r + a2) - a2 * Delta * s2;   // A

    KNMetric g;
    g.gtt   = -(1.0f - m / Sigma);
    g.gtphi = -a * m * s2 / Sigma;
    g.gphph = F * s2 / Sigma;
    g.grr   = Sigma / Delta;
    g.gthth = Sigma;

    float Sigma_r = 2.0f * r;
    float Sigma_th = -2.0f * a2 * sc;
    float Delta_r = 2.0f * r - 1.0f;

    g.dr_gtt = 1.0f / Sigma - m * Sigma_r / (Sigma * Sigma);
    g.dth_gtt = -m * Sigma_th / (Sigma * Sigma);
    g.dr_gtphi = -a * s2 / Sigma + a * m * s2 * Sigma_r / (Sigma * Sigma);
    g.dth_gtphi = -a * m * 2.0f * sc * (Sigma + a2 * s2) / (Sigma * Sigma);
    float F_r = 4.0f * r * (r * r + a2) - a2 * Delta_r * s2;
    float F_th = -2.0f * a2 * Delta * sc;
    g.dr_gphph = s2 * (F_r * Sigma - F * Sigma_r) / (Sigma * Sigma);
    // d/dth (F s2 / Sigma) = [ (F_th s2 + 2 F sc) Sigma - F s2 Sigma_th ] / Sigma^2
    g.dth_gphph = ((F_th * s2 + 2.0f * F * sc) * Sigma - F * s2 * Sigma_th) / (Sigma * Sigma);
    g.dr_grr = (Sigma_r * Delta - Sigma * Delta_r) / (Delta * Delta);
    g.dth_grr = Sigma_th / Delta;
    g.dr_gthth = Sigma_r;
    g.dth_gthth = Sigma_th;

    // Inverse metric (block-diagonal in (t,phi) x (r,th)).
    g.gtt_u   = -F / (Sigma * Delta);
    g.gtphi_u = -a * m / (Sigma * Delta);
    g.gphph_u = (Delta - a2 * s2) / (Sigma * Delta * s2);
    g.grr_u   = Delta / Sigma;
    g.gthth_u = 1.0f / Sigma;

    g.alpha  = sqrt(max(Sigma * Delta / F, 1e-30f));     // lapse = 1/sqrt(-g^tt) = sqrt(Sigma*Delta/A)
    g.omega  = -g.gtphi / g.gphph;                       // frame-drag rate
    return g;
}

// Transport RHS: slope of the BL-contravariant polarization vector w at a
// geodesic state with tangent kdot (the state's own dx/dlambda).
//
// General TWO-SLOT contraction (w and kdot are different vectors):
//   Gamma^mu_{nu alpha} w^nu kdot^alpha =
//     1/2 g^{mu sigma} ( w^nu kdot^a d_nu  g_{sigma a}
//                      + w^nu kdot^a d_a   g_{sigma nu}
//                      - w^nu kdot^a d_sigma g_{nu a} ).
// w rides the nu slot, kdot the alpha slot; the first two terms have the
// DERIVATIVE index carried by w and kdot respectively, so they merge only
// when w == kdot. The static/axisymmetric collapse (d_t g = d_phi g = 0)
// kills the d_nu and d_sigma derivatives only when nu/sigma is t or phi;
// for nu or sigma in {r, theta} the t/phi momentum components still couple
// in through d_r, d_theta of g_tt, g_tphi, g_phiphi. Dropping those terms
// would be correct only for kdot^t = kdot^phi = 0, which no photon
// satisfies.
// Spot-check (Schwarzschild, a = Q = 0): Gamma^r_tt k^t = +1/2 g^rr k^t/r^2
// (this assembly: -1/2 g^rr k^t dr_gtt, dr_gtt = -1/r^2 — match);
// Gamma^th_rth k^th = k^th/r (this assembly: -1/2 g^thth k^th dr_gthth,
// dr_gthth = 2r — match); Gamma^r_thth k^th = -(r-1) k^th (this assembly:
// 1/2 g^rr (-k^th dr_gthth) — match).
static inline float4 pol_rhs(GeoState s, float4 w, float4 kdot,
                             float a, float a2, float Q2) {
    float c = cos(s.th), sn = sin(s.th);
    float sn_g = (sn >= 0.0f) ? max(sn, 1e-4f) : min(sn, -1e-4f);
    KNMetric g = kn_metric(s.r, c, sn_g, a, a2, Q2);

    float ktt = kdot.x, ktr = kdot.y, kth = kdot.z, ktp = kdot.w;
    float wtt = w.x,    wtr = w.y,    wth = w.z,    wtp = w.w;

    // General TWO-SLOT contraction  Gamma^mu_{nu alpha} w^nu kdot^alpha
    //   = 1/2 g^{mu sigma} [ A(sigma) + B(sigma) - C(sigma) ],
    //   A(sigma) = w^r  (k^a d_r  g_{sigma a}) + w^th (k^a d_th g_{sigma a})
    //   B(sigma) = k^r  (w^a d_r  g_{sigma a}) + k^th (w^a d_th g_{sigma a})
    //   C(sigma) = w^nu k^a d_sigma g_{nu a}          (d_t = d_phi = 0)
    // w rides the nu slot, kdot the alpha slot; A has w in the DERIVATIVE
    // index, B has k there, so the two do not merge except when w == k.
    // For w == kdot this reduces EXACTLY to the older w=k assembly (A+B
    // doubles the directional-derivative terms, C is unchanged) that TEST 32
    // validates against the brute-force connection; the general form adds
    // only the w/k cross structure that parallel transport (w != k) needs.
    // k-weighted directional derivatives (A slot, k in the derivative):
    float Pt = ktt * g.dr_gtt   + ktp * g.dr_gtphi;    // sigma = t
    float Pf = ktt * g.dr_gtphi + ktp * g.dr_gphph;    // sigma = phi
    float Qt = ktt * g.dth_gtt   + ktp * g.dth_gtphi;  // sigma = t, d_th
    float Qf = ktt * g.dth_gtphi + ktp * g.dth_gphph;  // sigma = phi, d_th
    // w-weighted directional derivatives (B slot, w in the derivative):
    float wAt = wtt * g.dr_gtt   + wtp * g.dr_gtphi;
    float wAf = wtt * g.dr_gtphi + wtp * g.dr_gphph;
    float wQt = wtt * g.dth_gtt   + wtp * g.dth_gtphi;
    float wQf = wtt * g.dth_gtphi + wtp * g.dth_gphph;
    // r/theta rows: only the diagonal components carry r/theta partials
    // (g_rtheta = 0 in Boyer-Lindquist).
    float A_r = ktr * (wtr * g.dr_grr)   + ktr * (wth * g.dth_grr);
    float A_h = wtr * (kth * g.dr_gthth) + wth * (kth * g.dth_gthth);
    float B_r = ktr * (wtr * g.dr_grr)   + kth * (wtr * g.dth_grr);
    float B_h = ktr * (wth * g.dr_gthth) + kth * (wth * g.dth_gthth);
    float C_r = wtt * ktt * g.dr_gtt + (wtt * ktp + wtp * ktt) * g.dr_gtphi
              + wtp * ktp * g.dr_gphph + wtr * ktr * g.dr_grr
              + wth * kth * g.dr_gthth;
    float C_h = wtt * ktt * g.dth_gtt + (wtt * ktp + wtp * ktt) * g.dth_gtphi
              + wtp * ktp * g.dth_gphph + wtr * ktr * g.dth_grr
              + wth * kth * g.dth_gthth;
    // sigma-summed brackets: S_t/S_f have no C (d_t = d_phi = 0).
    float S_t = wtr * Pt + wth * Qt + ktr * wAt + kth * wQt;
    float S_f = wtr * Pf + wth * Qf + ktr * wAf + kth * wQf;
    float S_r = A_r + B_r - C_r;
    float S_h = A_h + B_h - C_h;

    // dw^mu/dlambda = -Gamma^mu_{nu alpha} kdot^alpha w^nu.
    return -0.5f * float4(
        g.gtt_u   * S_t + g.gtphi_u * S_f,     // mu = t
        g.grr_u   * S_r,                        // mu = r
        g.gthth_u * S_h,                        // mu = theta
        g.gtphi_u * S_t + g.gphph_u * S_f);     // mu = phi
}

// Combined geodesic + polarization RK4 step: returns the advanced state and
// advances w through the SAME stage states/tangents (the transport ODE is
// coupled to the geodesic's position and velocity at every RK4 stage).
// do_pol=false skips ONLY the w arithmetic (the geodesic statements are
// textually identical to kerr_rk4's). This is a neutrality requirement, not
// a convenience: measured on Apple GPU, running the standard render through
// kerr_rk4 while the polarization render runs kerr_rk4_pol produced
// ULP-level state divergence between the two code paths (different codegen
// for the same expression trees under MTLMathModeRelaxed), which the aliased
// corner starfield then amplified into a fully different background —
// BH_POL=1 visibly re-rolled the sky of a BH_POL=0 render despite the
// transport being mathematically a pure side channel. One function = one
// codegen = bitwise-identical states for both modes.
static inline GeoState kerr_rk4_pol(GeoState s, thread float4& w, float h, KerrConst k,
                                    bool do_pol) {
    GeoState k1 = kerr_rhs(s, k);
    float4 v1 = float4(k1.t, k1.r, k1.th, k1.ph);
    float4 w1 = float4(0.0f);
    if (do_pol) w1 = pol_rhs(s, w, v1, k.a, k.a2, k.Q2);

    GeoState s2 = geo_add(s, k1, 0.5f * h);
    GeoState k2 = kerr_rhs(s2, k);
    float4 v2 = float4(k2.t, k2.r, k2.th, k2.ph);
    float4 w2 = float4(0.0f);
    if (do_pol) w2 = pol_rhs(s2, w + 0.5f * h * w1, v2, k.a, k.a2, k.Q2);

    GeoState s3 = geo_add(s, k2, 0.5f * h);
    GeoState k3 = kerr_rhs(s3, k);
    float4 v3 = float4(k3.t, k3.r, k3.th, k3.ph);
    float4 w3 = float4(0.0f);
    if (do_pol) w3 = pol_rhs(s3, w + 0.5f * h * w2, v3, k.a, k.a2, k.Q2);

    GeoState s4 = geo_add(s, k3, h);
    GeoState k4 = kerr_rhs(s4, k);
    float4 v4 = float4(k4.t, k4.r, k4.th, k4.ph);
    float4 w4 = float4(0.0f);
    if (do_pol) w4 = pol_rhs(s4, w + h * w3, v4, k.a, k.a2, k.Q2);

    // Geodesic update (identical arithmetic to kerr_rk4), then the
    // polarization RK4 update with the same h.
    s.r   += h * (k1.r   + 2.0f * (k2.r   + k3.r)   + k4.r)   / 6.0f;
    s.th  += h * (k1.th  + 2.0f * (k2.th  + k3.th)  + k4.th)  / 6.0f;
    s.ph  += h * (k1.ph  + 2.0f * (k2.ph  + k3.ph)  + k4.ph)  / 6.0f;
    s.pr  += h * (k1.pr  + 2.0f * (k2.pr  + k3.pr)  + k4.pr)  / 6.0f;
    s.pth += h * (k1.pth + 2.0f * (k2.pth + k3.pth) + k4.pth) / 6.0f;
    s.t   += h * (k1.t   + 2.0f * (k2.t   + k3.t)   + k4.t)   / 6.0f;
    w += h * (w1 + 2.0f * (w2 + w3) + w4) / 6.0f;
    return s;
}

// Orthogonalize w against the photon momentum's SPATIAL direction (algebraic
// invariant drift control, same philosophy as the MP tracer's |xdot| = E
// re-projection): w_perp = w - (w·q / q·q) q, with q the T=0-SLICE part of
// the tangent, q = (0, dr, dth, dphi).
// BOTH w and kdot arrive as CONTRAVARIANT BL components (w^mu, dx^mu/dlam),
// so the contractions use the COVARIANT metric g_{mu nu}.
// WHY NOT THE FULL NULL TANGENT: k = (dt, dr, dth, dphi) is null, so g(k,k)
// cancels to the fp floor (~1e-7 of the term scale in fp32) and the textbook
// Gram-Schmidt coefficient w·k/k·k divides the drift by NOISE. Whenever the
// gauge component w·k grows to a genuine value (thousands of accumulated
// fp32 transport steps do exactly that), corr saturates its clamp and the
// correction w - corr*k INJECTS ~2*corr*(w·k) into the norm — the fp64
// mirror (TEST 33 Case E) measured wn2 swinging NEGATIVE and |w| growing
// linearly, the renormalization declining, and the sky-plane projection
// NaN-ing through huge-minus-huge cancellation: the very disk-blacking
// failure the covariant-form revision was written to fix.
// WHY THE SPATIAL PROJECTION IS THE RIGHT INVARIANT: the observable is
// zamo_decompose(w).yzw projected orthogonal to the local ray direction
// (pol_stokes). The local spatial triple of q is exactly |k_s| * n_hat with
// n_hat the unit local ray direction and k_s = sqrt(g(q,q)) — so
//   w - (w·q / q·q) q   ==   remove (w_hat · n_hat) n_hat from the local
//                            spatial triple,
// the exact Gram-Schmidt the sky-plane projection implies, with a
// denominator g(q,q) = grr*dr^2 + gthth*dth^2 + gphph*dphi^2 that is a PURE
// POSITIVE SUM: q^t = 0 kills every g_t. cross term, so there is no
// cancellation, no noise floor, and no clamp in any regime. corr is bounded
// by the local magnitudes themselves (Cauchy-Schwarz), the projection only
// ever SHRINKS the local spatial magnitude, and the projected observable is
// mathematically identical to what the null-tangent form was reaching for.
static inline float4 pol_reproject(float4 w, float4 kdot, KNMetric g) {
    float qq  = g.grr   * kdot.y * kdot.y
              + g.gthth * kdot.z * kdot.z
              + g.gphph * kdot.w * kdot.w;
    float wq  = g.grr   * w.y * kdot.y
              + g.gthth * w.z * kdot.z
              + g.gphph * w.w * kdot.w;
    float corr = wq / max(qq, 1e-30f);
    return w - corr * float4(0.0f, kdot.y, kdot.z, kdot.w);
}

// ZAMO-spatial BL 4-vector for a unit local direction (e_r, e_th, e_phi):
// a spatial vector orthogonal to the ZAMO 4-velocity has w^t = 0 (the ZAMO
// has zero angular velocity, so g_tphi + omega g_phiphi = 0 makes any
// (0, w^r, w^th, w^phi) orthogonal to it), and unit norm sets the scale.
static inline float4 zamo_spatial(float e_r, float e_th, float e_phi, KNMetric g) {
    return float4(0.0f,
                  e_r * sqrt(max(g.grr_u, 0.0f)),          // sqrt(Delta/Sigma)
                  e_th * sqrt(max(g.gthth_u, 0.0f)),       // 1/sqrt(Sigma)
                  e_phi * sqrt(max(g.gphph_u, 0.0f)));     // 1/sqrt(g_phiphi)
}

// Local ZAMO-frame components of a BL 4-vector w (signature -,+,:,+):
//   e_i = w · leg_i  (spatial legs, both spacelike: contraction is +e_i),
//   e_t = -w · u     (the component along the ZAMO 4-velocity u = (1/α)(∂_t + ω ∂_φ)).
// The screen-polarization angle uses the spatial triple; e_t only tilts the
// decomposition, not the orientation of the projected vector.
static inline float4 zamo_decompose(float4 w, KNMetric g) {
    float u_t = 1.0f / max(g.alpha, 1e-12f);
    float e_r  = w.y / sqrt(max(g.grr_u, 1e-30f));
    float e_th = w.z / sqrt(max(g.gthth_u, 1e-30f));
    float e_ph = w.w / sqrt(max(g.gphph_u, 1e-30f));
    float wu = u_t * (g.gtt * w.x + g.gtphi * w.w)
             + u_t * g.omega * (g.gtphi * w.x + g.gphph * w.w);
    return float4(-wu, e_r, e_th, e_ph);   // (e_t, e_rhat, e_thhat, e_phhat)
}

// Local ZAMO spatial direction of the traced tangent, normalized, in
// (r̂, θ̂, φ̂) components: p^(i) = dx^i √g_ii (the covariant-basis projection
// k·leg_i). Only the DIRECTION is meaningful here; a global sign flip of the
// tangent leaves every downstream Stokes term invariant (the E-vector is
// built from the same n, and a n-flip shifts δ by π, hence 2δ by 2π).
static inline float3 tangent_local(GeoState d, KNMetric g) {
    float3 p = float3(d.r * sqrt(max(g.grr, 1e-12f)),
                      d.th * sqrt(max(g.gthth, 1e-12f)),
                      d.ph * sqrt(max(g.gphph, 1e-12f)));
    return p / max(length(p), 1e-9f);
}

// Sky-plane polarization angle at an emission event, as (cos 2δ, sin 2δ).
// Emission model: toroidally-dominated magnetic field (the synchrotron
// picture for an accretion flow) — E ∥ n̂ × φ̂ in the local ZAMO frame,
// perpendicular to both the ray and the toroidal field. δ is the angle from
// the transported reference's sky-plane projection to E, measured about n̂.
// The reference (w) is orthogonal to the photon 4-momentum by transport, so
// its ZAMO spatial part already lies in the sky plane up to fp drift; the
// explicit projection removes the drift. Returns (0,0) — unpolarized — if
// the geometry degenerates (ray parallel to φ̂, or reference collapse).
static inline float2 pol_stokes(float3 n, float3 e_ref_sp) {
    float3 e_emit = cross(n, float3(0.0f, 0.0f, 1.0f));   // n̂ × φ̂
    float le = length(e_emit);
    if (le < 1e-4f) return float2(0.0f, 0.0f);
    e_emit /= le;
    float3 e_rp = e_ref_sp - dot(e_ref_sp, n) * n;
    float lr = length(e_rp);
    if (lr < 1e-4f) return float2(0.0f, 0.0f);
    e_rp /= lr;
    float dc = dot(e_emit, e_rp);
    float sc = dot(cross(e_emit, e_rp), n);
    float den = dc * dc + sc * sc;
    return float2((dc * dc - sc * sc) / den, 2.0f * dc * sc / den);
}

// BL (r, th, ph) -> BH-local Cartesian (rs units), y = spin axis.
static inline float3 bl_to_cart(float r, float sin_th, float cos_th, float sin_ph, float cos_ph) {
    return float3(r * sin_th * cos_ph, r * cos_th, r * sin_th * sin_ph);
}

// Local spherical basis at (r, th, ph) in Cartesian (rs units).
static inline void bl_basis(float sin_th, float cos_th, float sin_ph, float cos_ph,
                            thread float3& r_hat, thread float3& th_hat, thread float3& ph_hat) {
    r_hat  = float3(sin_th * cos_ph,  cos_th,           sin_th * sin_ph);
    th_hat = float3(cos_th * cos_ph, -sin_th,           cos_th * sin_ph);
    ph_hat = float3(-sin_ph,           0.0f,            cos_ph);
}

// =====================================================================
// Optically-thick Novikov-Thorne surface emission with the physical
// temperature-shift color pipeline:
//
//   F(r)  ∝ (r_in/r)^3 (1 − sqrt(r_in/r))     (Page-Thorne flux; zero-torque
//                                              BC: F = 0 at r_in, peak at
//                                              r = (49/36) r_in)
//   T(r)  = T_peak · Fn(r)^{1/4}               (Fn = F normalized to peak 1)
//   g     = 1 / [U^t (1 − Ω L_arr)]            (covariant redshift+Doppler,
//                                              KN metric, ARRIVING photon L)
//   T_obs = g · T                              (shifted blackbody is a
//                                              blackbody at gT)
//   I_obs = Fn · g^4 (capped)                  (bolometric Liouville)
//
// The Kerr-Newman circular-orbit frequency (rs units, M = 1/2):
//   Ω = sqrt(M r − Q^2) / (r^2 + a sqrt(M r − Q^2)),  signed a: for
//   spin < 0 the flow (always +phi) is retrograde relative to the hole
//   and the host supplies the RETROGRADE ISCO as r_in.
// =====================================================================
static float3 disk_surface_emission(
    float rh,
    KerrConst kerr,
    constant SystemUniforms& sys,
    float r_in,
    float r_out,
    float D_obs,              // observer Doppler factor nu_obs/nu_ZAMO (per-ray
                              // constant; 1 for the static camera). Folds into
                              // the SAME g: T_obs = g_total T and the g^4
                              // boost then carry the observer's Doppler and
                              // searchlight physics with no further changes.
    thread float& g_out)
{
    float r_ratio = r_in / rh;
    float flux    = r_ratio * r_ratio * r_ratio * max(1.0f - sqrt(r_ratio), 0.0f);
    // Normalize: peak of x^3(1-sqrt(x)) over x = r_in/r is at x = 36/49.
    const float x_pk = 36.0f / 49.0f;
    const float f_pk = x_pk * x_pk * x_pk * (1.0f /* - sqrt(36/49) = 1/7 */) / 7.0f;
    float Fn = flux / f_pk;

    float outer_fade = 1.0f - smoothstep(r_out * 0.7f, r_out, rh);

    // Kerr-Newman equatorial metric + circular-orbit frequency (charge-aware).
    float m_kn   = (rh - kerr.Q2) / (rh * rh);        // (2Mr - Q^2)/r^2 in rs units
    float gtt_eq   = -(1.0f - m_kn);
    float gtphi_eq = -kerr.a * m_kn;
    float gphph_eq =  rh * rh + kerr.a2 + kerr.a2 * m_kn;
    float s_kn     = sqrt(max(0.5f * rh - kerr.Q2, 0.0f));
    float Omega    = s_kn / (rh * rh + kerr.a * s_kn);

    float U_denom  = -gtt_eq - 2.0f * gtphi_eq * Omega - gphph_eq * Omega * Omega;
    if (U_denom <= 1e-6f) { g_out = 1.0f; return float3(0.0f); }  // spacelike orbit: no emitter
    float Ut       = rsqrt(U_denom);
    float g        = D_obs / max(Ut * (1.0f - Omega * kerr.L_arr), 1e-3f);
    g_out = g;

    float T_emit = sys.disk_temp * pow(max(Fn, 1e-6f), 0.25f);
    float T_obs  = T_emit;
    float boost  = 1.0f;
    if (sys.beaming_mode == BEAM_FULL) {
        T_obs = g * T_emit;
        boost = min(g * g * g * g, 15.0f);   // BPT g^4 cap: keeps the approaching
                                             // inner limb inside tonemap range
    } else if (sys.beaming_mode == BEAM_NO_BOOST) {
        T_obs = g * T_emit;
    }

    float3 chroma = blackbody_color(T_obs);
    // The 18.0 multiplier is the only artistic knob: calibrated so the disk
    // reads mid-gray after auto-exposure on the default scene. Shape and
    // ratios come from the Page-Thorne + Liouville physics above.
    return chroma * Fn * boost * outer_fade * sys.disk_density * 18.0f;
}

// =====================================================================
// Optically-thin volumetric plasma torus with covariant radiative transfer.
//
// Geometry and flow follow the EHT code-comparison parameterization
// (Gold et al. 2020, ApJ 897:148) — an analytic stand-in for a GRMHD
// snapshot with the same qualitative structure, and the setup that paper
// uses for its cross-code imaging tests:
//
//   n(r, th) = n0 exp(-[((r - r0)/w)^2 + (h cos th)^2] / 2),  w = 0.4 r0
//   l(R)     = (l0 / (1 + R)) R^(3/2),   R = r sin th
//
// (Gold et al. write the radial factor as exp(-(r/r0)^2/2), which peaks at
// the origin — fine for their test geometry, where the peak sits inside the
// horizon, but it renders as central fog rather than a torus. A Gaussian
// RING at r0 is the standard analytic stand-in and changes none of the
// transport physics: the Doppler-cancellation identity below is a property
// of the frequency dependence, not of the density profile.)
//
// l is the specific angular momentum -u_phi/u_t, which fixes the orbital
// frequency from the metric alone:
//
//   Omega = -(g_tphi + l g_tt) / (g_phph + l g_tphi)
//
// — a genuinely non-Keplerian rotating flow, unlike the thin disk.
//
// Transport is the covariant radiative-transfer equation in INVARIANT
// form (Mihalas & Mihalas; the formulation ipole/RAPTOR integrate):
//
//   d(I_nu / nu^3)/dlambda = (j_nu / nu^2) - (nu alpha_nu)(I_nu / nu^3)
//
// with fluid-frame quantities evaluated at nu' = nu_obs / g. Writing the
// power-law emissivity j_nu = C n nu^-alpha_s in invariant form gives
//
//   J_inv = C n g^(alpha_s + 2),   A_inv = A C n g^(alpha_s + 1.5)
//
// so the Doppler asymmetry EMERGES from the transport instead of being
// applied by hand — and at alpha_s = -2 it cancels exactly, the
// non-trivial symmetry of Gold et al. Test 2 that the suite checks.
//
// Color remains the documented visible-light remap: a blackbody at the
// g-shifted local temperature, as for the thin disk.
// =====================================================================

struct TorusSample {
    float n;        // density (normalized to 1 at the torus core)
    float g;        // redshift factor nu_obs / nu_emit
    float T;        // local (unshifted) color temperature
};

static inline bool torus_sample(float r_rs, float cos_th, float sin_th,
                                KerrConst k, constant SystemUniforms& sys,
                                thread TorusSample& out)
{
    // The literature parameterization is in M units; ours is rs = 2M.
    float r_M   = 2.0f * r_rs;
    float R_cyl = r_M * sin_th;

    float r0 = max(sys.torus_r0, 0.5f);
    float ar = (r_M - r0) / (0.4f * r0);
    float az = sys.torus_h * cos_th;
    float n  = exp(-0.5f * (ar * ar + az * az));
    if (n < 2.0e-3f) return false;                 // outside the emitting body

    // Specific angular momentum (M units) -> rs units (l has dimension length).
    float l_rs = 0.5f * (sys.torus_l0 / (1.0f + R_cyl)) * pow(max(R_cyl, 1e-4f), 1.5f);

    // Kerr-Newman metric components at this point (general theta, rs units).
    float Sigma  = kerr_Sigma(r_rs, cos_th, k.a2);
    float s2     = max(sin_th * sin_th, 1e-6f);
    float m_kn   = r_rs - k.Q2;
    float gtt    = -(1.0f - m_kn / Sigma);
    float gtphi  = -k.a * m_kn * s2 / Sigma;
    float gphph  = ((r_rs * r_rs + k.a2) * Sigma + k.a2 * m_kn * s2) * s2 / Sigma;

    // l = -u_phi/u_t  =>  Omega, then the four-velocity normalization.
    float denom = gphph + l_rs * gtphi;
    denom = (abs(denom) > 1e-9f) ? denom : copysign(1e-9f, denom);
    float Omega = -(gtphi + l_rs * gtt) / denom;

    float U_denom = -(gtt + 2.0f * Omega * gtphi + Omega * Omega * gphph);
    if (U_denom <= 1e-6f) return false;            // spacelike flow: no emitter
    float Ut = rsqrt(U_denom);

    // Same covariant redshift as the thin disk, with the torus Omega:
    //   g = 1 / [u^t (1 - Omega xi)],  xi = L/E the photon impact ratio.
    out.g = 1.0f / max(Ut * (1.0f - Omega * k.L_arr), 1e-3f);
    out.n = n;
    // Visible-light color remap: hotter toward the centre (virial scaling).
    out.T = sys.torus_temp * sqrt(max(sys.torus_r0, 0.5f) / max(r_M, 1.0f));
    return true;
}

static inline float luma709(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

// --- ADAPTIVE SAMPLING ---
//
// At a shadow boundary a pixel is genuinely BIMODAL: some sub-pixel rays are
// captured (black), others reach the sky (bright). Its sample variance never
// decays no matter how many samples are taken — but that pixel is not wrong,
// it just needs enough samples to resolve its true area average. So the
// stopping rule uses the variance OF THE MEAN (sigma^2/N), which does decay
// as 1/N, rather than the sample variance. This is the only criterion that
// terminates correctly at a fractal boundary, where neighbouring pixels
// legitimately differ and no amount of smoothing is the right answer.
static inline bool pixel_converged(float2 stats, float mean_luma, float tol) {
    float N = stats.y;
    if (N < 16.0f) return false;                       // always take a base budget
    float var = stats.x / max(N - 1.0f, 1.0f);         // sample variance
    float sem = sqrt(max(var, 0.0f) / N);              // standard error of the mean
    return sem < tol * (mean_luma + 0.01f);            // relative, with a black floor
}

// =====================================================================
// MAJUMDAR-PAPAPETROU: N extremally-charged black holes in exact static
// equilibrium (an EXACT solution of Einstein-Maxwell, not a superposition
// approximation — gravitational attraction is balanced by electrostatic
// repulsion, so the configuration is genuinely static).
//
//   ds^2 = -U^-2 dt^2 + U^2 (dx^2 + dy^2 + dz^2),   U = 1 + sum_i m_i/|x - x_i|
//
// Null geodesics reduce to a strikingly simple exact form. With t cyclic,
// E = U^-2 tdot is conserved; the null condition then forces the COORDINATE
// SPEED to be constant, |dx/dlambda| = E, and the spatial equation is
//
//   d^2 x^i / dlambda^2 = (2/U) [ E^2 dU/dx^i - (grad U . xdot) xdot^i ]
//
// (verified symbolically against the full Christoffel computation, and
// numerically: a single hole reproduces the extremal Reissner-Nordstrom
// critical impact parameter b = 4m to 5e-10 — an independent cross-check of
// the Kerr-Newman path, which reaches the same number via Carter separation.)
//
// The camera setup is trivial in this chart: a static observer's tetrad is
// e_0 = U d_t, e_i = U^-1 d_i, so choosing the local energy E_loc = U gives
// E = 1 and xdot = n, the unit pixel direction itself. No tetrad algebra.
//
// There is no Carter constant here — that is the point. Binary shadows are
// chaotic scatterers: the capture basin boundary is fractal, and each hole
// carries self-similar "eyebrow" structures on the side facing its companion.
// =====================================================================

struct MPField { float U; float3 gradU; float r_min; int nearest; };

static inline MPField mp_field(float3 p, constant SystemUniforms& sys) {
    MPField f;
    f.U = 1.0f;
    f.gradU = float3(0.0f);
    f.r_min = 1e30f;
    f.nearest = 0;
    float hsep = 0.5f * sys.mp_sep;   // ('half' is a reserved MSL type name)
    float m[2] = { sys.mp_m1, sys.mp_m2 };
    float3 c[2] = { float3(-hsep, 0.0f, 0.0f), float3(hsep, 0.0f, 0.0f) };
    for (int i = 0; i < 2; i++) {
        if (m[i] <= 0.0f) continue;
        float3 d = p - c[i];
        float r = max(length(d), 1e-6f);
        f.U += m[i] / r;
        f.gradU -= d * (m[i] / (r * r * r));
        if (r < f.r_min) { f.r_min = r; f.nearest = i; }
    }
    return f;
}

struct MPState { float3 p; float3 v; };

static inline MPState mp_rhs(MPState s, float E, constant SystemUniforms& sys) {
    MPField f = mp_field(s.p, sys);
    float gv = dot(f.gradU, s.v);
    MPState d;
    d.p = s.v;
    d.v = (2.0f / f.U) * (E * E * f.gradU - gv * s.v);
    return d;
}

struct MPResult {
    int    fate;        // 1 captured, 2 escaped, 0 budget exhausted (trapped)
    int    hole;        // which hole absorbed the ray
    int    crossings;   // equatorial-plane crossings (proxy for winding order)
    float  delay;       // accumulated light-travel time ∫U²dλ (time-delay lens)
    float3 exit_dir;
    float3 emis;        // accumulated decorative glow
};

static MPResult trace_mp(float3 ro, float3 rd, constant SystemUniforms& sys) {
    MPResult res;
    res.fate = 0; res.hole = 0; res.crossings = 0;
    res.exit_dir = rd; res.emis = float3(0.0f); res.delay = 0.0f;

    const float E = 1.0f;                       // xdot = n gives E = 1 exactly
    MPState s; s.p = ro; s.v = rd;

    float r_esc = max(length(ro) * 1.05f, 60.0f);
    // Extremal horizons sit at r_i = 0 in this chart (an infinite throat);
    // terminate at a small fraction of the hole mass.
    float r_stop = 0.02f * max(min(sys.mp_m1, sys.mp_m2), 1e-3f);
    float prev_y = s.p.y;

    // ----- Error-controlled integration: Dormand-Prince 5(4), FSAL. -----
    //
    // The binary is a chaotic scatterer: neighbouring rays separate
    // exponentially, so ANY fixed-step heuristic either wastes work in the
    // smooth regions or quietly loses accuracy in the whirl — and the
    // capture-basin boundary (the fractal eyebrow structure this tracer
    // exists to show) is exactly where the error lands. The heuristic
    //     h = min(0.03·E/|a|, 0.10·r_min/E)
    // was an open-loop PROXY for error (bending per step, horizon approach);
    // it cannot see what error actually accumulated. The embedded pair can:
    // every attempt carries its own 4th-order error estimate, the step is
    // accepted only when that estimate is inside the tolerance, and the next
    // step size follows from the measured error — closed-loop control, the
    // same mechanism the pixel-convergence rule uses at the image level.
    //
    // Why a 5th-order pair and not a tighter 4th: per accepted step the
    // local error scales ~h^6 vs RK4's h^5, so at EQUAL accuracy the
    // controller runs LARGER steps — fewer steps, less budget exhaustion
    // in the whirl (the documented ~1-2% fate-0 artifact), even though each
    // step costs 6 evaluations instead of 4. The eval budget below is
    // comparable to the old 1500 x 4.
    //
    // Divergence is acceptable here: the loop already exits at different
    // iterations per ray (fates differ); adaptive steps only widen what
    // exists. Determinism is preserved the way it always is in this file:
    // the step sequence is a pure function of the inputs — no clocks.
    //
    // FSAL (first-same-as-last): the 7th stage is evaluated at the accepted
    // solution point with the b5 weights, so it IS the next attempt's k1 —
    // 6 fresh evaluations per attempt, not 7. After a REJECTION the state
    // did not move, but the old k1 is still valid (k1 depends only on s) —
    // so it is kept across rejections too. The one theoretical wrinkle: the
    // |xdot|=E re-projection after acceptance perturbs v by O(local error),
    // so the reused k1 belongs to the pre-projection state. That
    // perturbation is below the per-step tolerance we already accept and
    // keeps the light-cone drift from ever accumulating (the mirror asserts
    // the drift with the projection DISABLED, so it cannot hide integrator
    // error).
    const float rtol = 1.0e-6f;
    // Absolute error scale tied to GEOMETRY, not a fixed constant: within a
    // step, position/direction errors only matter relative to the local
    // curvature scale r_min. With atol_local = 1e-3·r_min the far field
    // (r_min ~ camera distance) tolerates coarse steps and the 0.5 cap
    // dominates exactly as the old heuristic did — no wasted work — while
    // near a throat (r_min ~ 0.02·m) the scale collapses and the controller
    // concentrates the budget in the whirl. One knob, rtol, governs
    // everything the cap does not.
    const float atol_geo = 1.0e-3f;
    float h = 0.05f;                      // first guess; controller takes over
    int   evals    = 0;
    bool  have_k1  = false;
    MPState k1; k1.p = float3(0.0f); k1.v = float3(0.0f);

    // Dormand-Prince coefficients (a-rows), exact rationals in fp32.
    const float A21 = 0.2f;
    const float A31 = 0.075f,           A32 = 0.225f;
    const float A41 = 0.9777777777777777f, A42 = -3.7333333333333334f, A43 = 3.5555555555555553f;
    const float A51 = 2.9525995893019147f, A52 = -11.595793230144405f, A53 = 9.822892852293343f,  A54 = -0.29059259259259257f;
    const float A61 = 2.8462752525668204f, A62 = -10.751755562974953f, A63 = 8.90641677821265f,   A64 = 0.2784090909090909f, A65 = -0.27353134860761035f;
    const float B1  = 0.09114583333333333f, B3 = 0.44923629838898813f, B4 = 0.6510416666666666f,  B5 = -0.32237617958672596f, B6 = 0.13095238095238096f;
    // Embedded-error weights (b5 - b4hat), exact rationals:
    const float E1  = 0.001232638888888889f, E3 = -0.004253536151559158f, E4 = 0.036979166666666664f,
                E5  = -0.050861797061671705f, E6 = 0.041904761904761905f,  E7 = -0.025f;

    for (int att = 0; att < 1200 && evals < 7200; att++) {
        MPField f = mp_field(s.p, sys);
        if (f.r_min < r_stop) { res.fate = 1; res.hole = f.nearest; break; }
        float R = length(s.p);
        if (R > r_esc && dot(s.p, s.v) > 0.0f) { res.fate = 2; break; }

        // Geometry stays the boss of the MAXIMUM step: never straddle more
        // than ~10% of the distance to the nearest throat-scale radius
        // (|grad U| ~ m/r^2 diverges there). Error control sets the size
        // INSIDE that cap; the old 0.03·E/|a| accuracy proxy is gone — the
        // controller measures the real thing.
        if (!have_k1) { k1 = mp_rhs(s, E, sys); evals++; }
        float h_cap = clamp(0.10f * f.r_min / E, 1e-6f, 0.5f);
        h = clamp(h, 1e-6f, h_cap);

        float ha = h * A21;
        MPState s2; s2.p = s.p + ha * k1.p; s2.v = s.v + ha * k1.v;
        MPState k2 = mp_rhs(s2, E, sys);
        MPState s3; s3.p = s.p + h * (A31 * k1.p + A32 * k2.p);
        s3.v = s.v + h * (A31 * k1.v + A32 * k2.v);
        MPState k3 = mp_rhs(s3, E, sys);
        MPState s4; s4.p = s.p + h * (A41 * k1.p + A42 * k2.p + A43 * k3.p);
        s4.v = s.v + h * (A41 * k1.v + A42 * k2.v + A43 * k3.v);
        MPState k4 = mp_rhs(s4, E, sys);
        MPState s5; s5.p = s.p + h * (A51 * k1.p + A52 * k2.p + A53 * k3.p + A54 * k4.p);
        s5.v = s.v + h * (A51 * k1.v + A52 * k2.v + A53 * k3.v + A54 * k4.v);
        MPState k5 = mp_rhs(s5, E, sys);
        MPState s6; s6.p = s.p + h * (A61 * k1.p + A62 * k2.p + A63 * k3.p + A64 * k4.p + A65 * k5.p);
        s6.v = s.v + h * (A61 * k1.v + A62 * k2.v + A63 * k3.v + A64 * k4.v + A65 * k5.v);
        MPState k6 = mp_rhs(s6, E, sys);
        // k7 stage = accepted solution point (FSAL: this IS the next k1).
        MPState s7; s7.p = s.p + h * (B1 * k1.p + B3 * k3.p + B4 * k4.p + B5 * k5.p + B6 * k6.p);
        s7.v = s.v + h * (B1 * k1.v + B3 * k3.v + B4 * k4.v + B5 * k5.v + B6 * k6.v);
        MPState k7 = mp_rhs(s7, E, sys);
        evals += 6;

        // ---- embedded error estimate: e = h * sum((b5-b4)_i k_i) ----
        float3 ep = h * (E1 * k1.p + E3 * k3.p + E4 * k4.p + E5 * k5.p + E6 * k6.p + E7 * k7.p);
        float3 ev = h * (E1 * k1.v + E3 * k3.v + E4 * k4.v + E5 * k5.v + E6 * k6.v + E7 * k7.v);
        // Componentwise relative RMS against the SOLUTION scale (the scale
        // the error would actually corrupt): near the throat p is small, so
        // a relative measure there automatically shrinks h — this is what
        // concentrates the budget in the whirl.
        float3 p_sol = s7.p, v_sol = s7.v;
        // (no float6 in MSL: accumulate the normalized squares directly)
        float acc = 0.0f;
        {
            float atol = atol_geo * f.r_min;
            float2 sc;
            float sz;
            sc = float2(atol + rtol * max(abs(p_sol.x), abs(s.p.x)),
                        atol + rtol * max(abs(p_sol.y), abs(s.p.y)));
            acc += (ep.x * ep.x) / (sc.x * sc.x) + (ep.y * ep.y) / (sc.y * sc.y);
            sz = atol + rtol * max(abs(p_sol.z), abs(s.p.z));
            acc += (ep.z * ep.z) / (sz * sz);
            sc = float2(atol + rtol * max(abs(v_sol.x), abs(s.v.x)),
                        atol + rtol * max(abs(v_sol.y), abs(s.v.y)));
            acc += (ev.x * ev.x) / (sc.x * sc.x) + (ev.y * ev.y) / (sc.y * sc.y);
            sz = atol + rtol * max(abs(v_sol.z), abs(s.v.z));
            acc += (ev.z * ev.z) / (sz * sz);
        }
        float err = sqrt(acc / 6.0f);

        // Standard step controller, clamped: growth/decay from the MEASURED
        // error, order p+1 = 5 for the accepted step.
        float fac = 0.9f * pow(max(err, 1e-10f), -0.2f);
        fac = clamp(fac, 0.2f, 6.0f);

        if (err <= 1.0f || h <= 1e-6f) {
            // ACCEPT.
            s.p = p_sol; s.v = v_sol;
            // Light-travel time (time-delay lens): tdot = E·U² along the
            // traced spatial path; the reversed traversal has the same
            // flight time as the arriving photon: delay = ∫U²dλ. Accumulated
            // on ACCEPTED steps only — a rejected attempt moved nothing.
            res.delay += h * f.U * f.U;
            if (prev_y * s.p.y < 0.0f) res.crossings++;
            prev_y = s.p.y;
            // |xdot| = E is an exact algebraic invariant of the null
            // condition; re-project so round-off cannot drift the ray off
            // the light cone over the long chaotic orbits between the holes.
            s.v *= E / max(length(s.v), 1e-12f);
            if (sys.mp_glow > 0.0f) {
                float glow = sys.mp_glow * 0.0015f / max(f.r_min * f.r_min, 1e-4f);
                res.emis += float3(0.35f, 0.55f, 1.0f) * min(glow * h, 0.05f);
            }
            h *= fac;                       // grow into the smooth regions
            have_k1 = true;                 // k7 is the next k1 (FSAL)
        } else {
            h *= min(fac, 1.0f);            // shrink; never grow on a reject
            have_k1 = true;                 // k1 depends only on s — still valid
        }
    }
    res.exit_dir = normalize(s.v);
    return res;
}

// =====================================================================
// CLOSED-FORM NULL GEODESICS (Gralla-Lupsasca)
//
// Kerr and Kerr-Newman null geodesics have exact solutions in elliptic
// integrals, so the ordered equatorial-crossing radii a thin disk needs can
// be evaluated DIRECTLY — no stepping, constant time per pixel, and no
// step-size artifacts in the photon ring, where the RK4 path spends most of
// its budget whirling.
//
// This is a port of a prototype validated against a 40-digit quadrature
// arbiter (median 7.5e-14 in fp64). Five corrections over the published
// recipes are baked in and must not be "simplified" back out:
//
//  1. The root pair that merges at the critical curve is r3 -> r4, NOT
//     r1 -> r2 (r2-r1 stays O(1) the whole way in).
//  2. The angular constants are 0/0 at a = 0 — the textbook
//     u_pm = Delta_th +/- sqrt(...) form is already 1% wrong in fp32 at
//     a = 1e-2 and NaN at a = 0, which the spin slider reaches. The
//     cancellation-free S2 branch below is exact down to and including a = 0.
//  3. j0 = (sign(beta)*F_o > 0) — AART's H(beta) silently assumes a NORTHERN
//     camera and returns negative Mino times (or skips a crossing) below the
//     equator.
//  4. The outgoing branch (p_r > 0 at the camera) exists: every back-
//     hemisphere pixel of the 360/Mollweide projections generates one.
//  5. A camera inside the outer photon shell (r_o < r4) is GL case Ia — the
//     ray is bound but still crosses the equator. Not handled here; those
//     pixels fall back to RK4.
//
// NEVER clamp an R_F argument away from zero: the small arguments are the
// photon ring, and flooring them erases the higher-order images.
// =====================================================================

// Carlson symmetric elliptic integral of the first kind. Duplication until
// the arguments are within 3% of their mean, then the DLMF 19.36.1 series.
// The duplication step is a sum of positive terms, so it never cancels — this
// stays exact even when two arguments nearly vanish at the critical curve.
static inline float carlson_RF(float x, float y, float z) {
    float A = 0.0f, dx = 0.0f, dy = 0.0f, dz = 0.0f;
    for (int i = 0; i < 40; i++) {
        A = (x + y + z) / 3.0f;
        dx = 1.0f - x / A; dy = 1.0f - y / A; dz = 1.0f - z / A;
        float s = max(max(fabs(dx), fabs(dy)), fabs(dz));
        if (s < 0.03f) break;
        float sx = sqrt(x), sy = sqrt(y), sz = sqrt(z);
        float lam = sx * sy + sy * sz + sz * sx;
        x = 0.25f * (x + lam); y = 0.25f * (y + lam); z = 0.25f * (z + lam);
    }
    float e2 = dx * dy - dz * dz;
    float e3 = dx * dy * dz;
    return (1.0f - e2 / 10.0f + e3 / 14.0f + e2 * e2 / 24.0f
            - 3.0f * e2 * e3 / 44.0f - 5.0f * e2 * e2 * e2 / 208.0f
            + 3.0f * e3 * e3 / 104.0f + e2 * e2 * e3 / 16.0f) / sqrt(A);
}

static inline float ell_K(float m) { return carlson_RF(0.0f, 1.0f - m, 1.0f); }

// Incomplete F(phi|m) fed (sin phi, cos phi) directly — no asin anywhere, so
// no accuracy is lost forming the angle. cos may be negative (phi in [0, pi]).
static inline float ell_F_sc(float sn_, float cs, float m) {
    float base = sn_ * carlson_RF(cs * cs, 1.0f - m * sn_ * sn_, 1.0f);
    return (cs >= 0.0f) ? base : (2.0f * ell_K(m) - base);
}

// Jacobi sn/cn by the descending Landen (AGM) transformation.
static inline void jacobi_sncn(float u, float m, thread float& sn, thread float& cn) {
    float aa[24], cc[24];
    float A = 1.0f, B = sqrt(max(1.0f - m, 0.0f)), Cc = sqrt(max(m, 0.0f));
    int n = 0;
    aa[0] = A; cc[0] = Cc;
    while (n < 20 && fabs(Cc) > 1.0e-7f * fabs(A)) {
        float An = 0.5f * (A + B), Bn = sqrt(A * B);
        Cc = 0.5f * (A - B);
        A = An; B = Bn; n++;
        aa[n] = A; cc[n] = Cc;
    }
    float phi = u * A;
    for (int i = 0; i < n; i++) phi *= 2.0f;
    for (int i = n; i >= 1; i--) {
        float t = clamp((cc[i] / aa[i]) * sin(phi), -1.0f, 1.0f);
        phi = 0.5f * (phi + asin(t));
    }
    sn = sin(phi); cn = cos(phi);
}

struct QuarticRoots { float r1, r2, r3re, r3im, r4; int nreal; };

// Roots of the radial potential. Charge enters ONLY through Cq — which is why
// the whole Kerr machinery ports to Kerr-Newman unchanged.
// MSL has no cbrt; the real cube root must keep the sign of its argument.
static inline float real_cbrt(float v) {
    return (v < 0.0f) ? -pow(-v, 1.0f / 3.0f) : pow(v, 1.0f / 3.0f);
}

static QuarticRoots radial_roots(float a, float Qc, float lam, float eta, float M) {
    QuarticRoots R;
    float KK = (lam - a) * (lam - a) + eta;
    float A  = a * a - lam * lam - eta;
    float B  = 2.0f * M * KK;
    float Cq = -a * a * eta - Qc * Qc * KK;
    float P  = -A * A / 12.0f - Cq;
    float Qq = -(A / 3.0f) * ((A / 6.0f) * (A / 6.0f) - Cq) - B * B / 8.0f;
    float disc = (P / 3.0f) * (P / 3.0f) * (P / 3.0f) + (Qq / 2.0f) * (Qq / 2.0f);
    float xi;
    if (disc >= 0.0f) {
        float s = sqrt(disc);
        xi = real_cbrt(-Qq / 2.0f + s) + real_cbrt(-Qq / 2.0f - s) - A / 3.0f;
    } else {
        float rr = sqrt(-P / 3.0f);
        float ca = clamp((-Qq / 2.0f) / (rr * rr * rr), -1.0f, 1.0f);
        xi = 2.0f * rr * cos(acos(ca) / 3.0f) - A / 3.0f;
    }
    for (int i = 0; i < 3; i++) {          // Newton polish on the resolvent
        float f  = xi * xi * xi + A * xi * xi + (A * A / 4.0f - Cq) * xi - B * B / 8.0f;
        float fp = 3.0f * xi * xi + 2.0f * A * xi + (A * A / 4.0f - Cq);
        if (fp != 0.0f) xi -= f / fp;
    }
    if (xi <= 0.0f) xi = -xi;
    float z  = sqrt(xi / 2.0f);
    float e1 = -A / 2.0f - z * z + B / (4.0f * z);
    float e2 = -A / 2.0f - z * z - B / (4.0f * z);
    float t1 = sqrt(max(e1, 0.0f));
    R.r1 = -z - t1; R.r2 = -z + t1;
    if (e2 > 0.0f) {
        float t2 = sqrt(e2);
        R.r3re = z - t2; R.r4 = z + t2; R.r3im = 0.0f; R.nreal = 4;
    } else {
        R.r3re = z; R.r3im = sqrt(-e2); R.r4 = z; R.nreal = 2;
    }
    return R;
}

// Ordered equatorial-crossing radii. Returns the count; -1 means "this pixel
// needs the RK4 fallback" (camera inside the outer photon shell).
static int analytic_crossings(float a, float Qc, float lam, float eta,
                              float ro, float tho, float Th_o,
                              float sgn_pth, float sgn_pr, float M,
                              int nmax, thread float* out)
{
    if (eta <= 0.0f) return 0;                     // vortical: never reaches the equator
    float ct = cos(tho), st = sin(tho);

    // Angular sector — identical for Kerr and Kerr-Newman (charge is absent).
    float X  = 0.5f * (a * a - eta - lam * lam);
    float D  = sqrt(X * X + a * a * eta);
    float S2 = (X > 0.0f) ? (a * a * eta / (D + X)) : (D - X);   // cancellation-free
    if (!(S2 > 0.0f)) return 0;
    float S  = sqrt(S2);
    float up = eta / S2;
    float m  = -a * a * eta / (S2 * S2);           // finite at a = 0
    float sphi = clamp(ct * S / sqrt(eta), -1.0f, 1.0f);
    float c2 = clamp(Th_o * st * st / (up * (a * a * ct * ct + S2)), 0.0f, 1.0f);
    float Fo = ell_F_sc(sphi, sqrt(c2), m);
    float Kc = ell_K(m);
    float sb = -sgn_pth;                           // = sign(beta)
    int   j0 = (sb * Fo > 0.0f) ? 1 : 0;

    float d2 = M * M - a * a - Qc * Qc;
    float rp = M + sqrt(max(d2, 0.0f));
    QuarticRoots R = radial_roots(a, Qc, lam, eta, M);
    int nout = 0;

    if (R.nreal == 4) {
        float r1 = R.r1, r2 = R.r2, r3 = R.r3re, r4 = R.r4;
        if (ro < r4) return -1;                    // GL case Ia: fall back to RK4
        float r31 = r3 - r1, r42 = r4 - r2, r41 = r4 - r1, r32 = r3 - r2, r43 = r4 - r3;
        float k2 = r32 * r41 / (r31 * r42);
        float c  = 0.5f * sqrt(r31 * r42);
        float den = (ro - r3) * r41;
        float so = sqrt((ro - r4) * r31 / den), co = sqrt(r43 * (ro - r1) / den);
        float Fo_r = ell_F_sc(so, co, k2);
        float si = sqrt(r31 / r41), ci = sqrt(r43 / r41);
        float Fi = ell_F_sc(si, ci, k2);
        float tau_esc = (sgn_pr < 0.0f) ? (Fo_r + Fi) / c : (Fi - Fo_r) / c;
        for (int n = 0; n < nmax; n++) {
            float tau = (2.0f * float(j0 + n) * Kc - sb * Fo) / S;
            if (tau >= tau_esc) break;             // past escape: no more crossings
            float Xv = c * tau + sgn_pr * Fo_r;
            float sn_, cn_; jacobi_sncn(Xv, k2, sn_, cn_);
            float s2 = sn_ * sn_;
            out[nout++] = (r4 * r31 - r3 * r41 * s2) / (r31 - r41 * s2);
        }
    } else {
        float r1 = R.r1, r2 = R.r2, ar = R.r3re, ai = R.r3im;
        float Aa = sqrt((ar - r2) * (ar - r2) + ai * ai);
        float Bb = sqrt((ar - r1) * (ar - r1) + ai * ai);
        float r21 = r2 - r1;
        float k3 = ((Aa + Bb) * (Aa + Bb) - r21 * r21) / (4.0f * Aa * Bb);
        float sab = sqrt(Aa * Bb);
        float co, so, ch, sh, ci, si;
        {   float p = Aa * (ro - r1), q = Bb * (ro - r2);
            co = (p - q) / (p + q);
            so = sqrt(max(4.0f * p * q / ((p + q) * (p + q)), 0.0f)); }
        {   float p = Aa * (rp - r1), q = Bb * (rp - r2);
            ch = (p - q) / (p + q);
            sh = sqrt(max(4.0f * p * q / ((p + q) * (p + q)), 0.0f)); }
        ci = (Aa - Bb) / (Aa + Bb);
        si = sqrt(max(4.0f * Aa * Bb / ((Aa + Bb) * (Aa + Bb)), 0.0f));
        float Fo_r = ell_F_sc(so, co, k3);
        float Fh   = ell_F_sc(sh, ch, k3);
        float Fi   = ell_F_sc(si, ci, k3);
        float tau_end = (sgn_pr < 0.0f) ? (Fo_r - Fh) / sab : (Fi - Fo_r) / sab;
        for (int n = 0; n < nmax; n++) {
            float tau = (2.0f * float(j0 + n) * Kc - sb * Fo) / S;
            if (tau >= tau_end) break;
            float Xv = fabs((sgn_pr < 0.0f) ? (sab * tau - Fo_r) : (-sab * tau - Fo_r));
            float sn_, cn_; jacobi_sncn(Xv, k3, sn_, cn_);
            out[nout++] = ((Aa * r1 - Bb * r2) - (Aa * r1 + Bb * r2) * cn_)
                        / ((Aa - Bb) - (Aa + Bb) * cn_);
        }
    }
    return nout;
}

static inline bool all_is_finite3(float3 v) {
    return !(isnan(v.x)||isnan(v.y)||isnan(v.z)||isinf(v.x)||isinf(v.y)||isinf(v.z));
}

// --- PER-PIXEL SHADE ---
// Return contract: rgb + alpha 1.0 = write; alpha 0.0 = refine-converged
// skip (pixel keeps its accumulated texture content, nothing is written).
static float4 shade_pixel(uint2 pix,
                          texture2d<float, access::write> out,
                          texture2d<float, access::read> statsTex,
                          texture2d<float, access::read> accumTex,
                          constant CameraData& cam,
                          const device SimObject* objs,
                          constant ObjectsUniform& u_obj,
                          constant SystemUniforms& sys)
{
    uint w = out.get_width(); uint h = out.get_height();
    if (pix.x >= w || pix.y >= h) return float4(0.0f);

    // Refine pass: converged pixels cost one texture read instead of a full
    // geodesic trace. Boundary pixels cluster on curves, so most threadgroups
    // skip entirely; the ones that straddle a boundary pay for their slowest
    // lane, which is the price of avoiding an indirect-dispatch compaction.
    if (sys.accum_mode == ACCUM_REFINE) {
        float2 stats = statsTex.read(pix).xy;
        if (pixel_converged(stats, luma709(accumTex.read(pix).rgb), sys.refine_tol)) return float4(0.0f);
    }

    // Subpixel jitter (Halton, from the host): with temporal accumulation this
    // converges to supersampled ground truth on a static camera.
    float px = float(pix.x) + 0.5f + sys.jitter_x;
    float py = float(pix.y) + 0.5f + sys.jitter_y;
    float3 F = cam.camForward.xyz, Rt = cam.camRight.xyz, Up = cam.camUp.xyz;
    float3 rd;
    if (sys.projection == PROJ_EQUIRECT) {
        // 360 lat-long, 2:1. Longitude sweeps the full circle with the camera
        // forward direction at the image centre; latitude runs +90 (top) to
        // -90 (bottom). This is the convention spherical-video players expect.
        float lon = (2.0f * px / float(w) - 1.0f) * 3.14159265f;
        float lat = (0.5f - py / float(h)) * 3.14159265f;
        float cl = cos(lat);
        rd = normalize(cl * cos(lon) * F + cl * sin(lon) * Rt + sin(lat) * Up);
    } else if (sys.projection == PROJ_MOLLWEIDE) {
        // Equal-area all-sky. Inverse Mollweide: solve for the auxiliary angle
        // theta, then latitude; pixels outside the ellipse are not on the sky.
        float X = 2.0f * px / float(w) - 1.0f;
        float Y = 1.0f - 2.0f * py / float(h);
        if (X * X + Y * Y > 1.0f) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
        float th = asin(clamp(Y, -1.0f, 1.0f));
        float lat = asin(clamp((2.0f * th + sin(2.0f * th)) / 3.14159265f, -1.0f, 1.0f));
        float lon = 3.14159265f * X / max(cos(th), 1e-6f);
        if (abs(lon) > 3.14159265f) { return float4(0.0f, 0.0f, 0.0f, 1.0f); }
        float cl = cos(lat);
        rd = normalize(cl * cos(lon) * F + cl * sin(lon) * Rt + sin(lat) * Up);
    } else {
        float ur = (2.0f * px / float(w) - 1.0f) * cam.aspect * cam.tanHalfFov;
        float vr = (1.0f - 2.0f * py / float(h)) * cam.tanHalfFov;
        rd = normalize(ur * Rt + vr * Up + F);
    }
    float3 ro = cam.camPos.xyz;

    if (u_obj.bh_index < 0 || u_obj.bh_index >= u_obj.count) return float4(0.0f);
    const device SimObject* bh = &objs[u_obj.bh_index];
    float rs = bh->posRadius.w;
    float3 bhPos = bh->posRadius.xyz;
    float3 ro_bh = (ro - bhPos) / rs;

    // ----- Camera Cartesian -> Boyer-Lindquist (SHARED by both spacetimes).
    // The observer-motion block below needs the BL hats to reconstruct the
    // host's spherical-component velocity into a world-Cartesian vector, and
    // the Kerr path needs them for the tetrad; ro_bh is the same in either
    // spacetime, so compute once here.
    float r_obs       = length(ro_bh);
    float cos_th_obs  = clamp(ro_bh.y / r_obs, -1.0f, 1.0f);
    float sin_th_obs  = sqrt(max(1.0f - cos_th_obs * cos_th_obs, 1e-9f));
    float phi_obs     = atan2(ro_bh.z, ro_bh.x);
    float sin_ph_obs  = sin(phi_obs);
    float cos_ph_obs  = cos(phi_obs);

    float3 r_hat, th_hat, ph_hat;
    bl_basis(sin_th_obs, cos_th_obs, sin_ph_obs, cos_ph_obs, r_hat, th_hat, ph_hat);

    // rd MUST be a unit 3-vector before anything consumes it as a direction:
    // the ZAMO tetrad map k_(a) -> p_mu is linear, so p = E_loc * T(n) is
    // null IFF |n| = 1. A non-unit rd launches a timelike/spacelike
    // "geodesic" — the momentum RHS is exact only on the null constraint
    // surface H = 0 (the dropped d(1/Sigma) curvature terms are proportional
    // to H and vanish there).
    rd = normalize(rd);

    // ----- Relativistic observer motion (camera-plane operations). -----
    // Shared by BOTH spacetimes: the MP binary branch below consumes the
    // aberrated launch direction and the same per-ray D_obs as the Kerr path
    // (the operations are local and flat — they know nothing about which
    // metric the ray is about to feel). The camera may move relative to the
    // local ZAMO with velocity
    // beta = (beta_r, beta_th, beta_phi) in LOCAL ZAMO-frame components.
    // Two exact local-flatness operations turn that into observables:
    //
    // 1. ABERRATION of the launch direction. The screen direction rd is the
    //    scene-ward view direction in the OBSERVER's local frame (the camera
    //    basis is attached to the moving observer; the observer's spatial
    //    axes are the ZAMO axes boosted — shared as directions). The same
    //    photon's view direction in the ZAMO frame follows from the SR
    //    aberration of the photon momentum, inverted:
    //      d_zamo = [ (d_par - beta) + d_perp/gamma ] / (1 - beta·d_obs)
    //    (∥/⊥ split about the boost axis). Moving TOWARD the scene shifts
    //    everything toward the forward direction (the searchlight effect
    //    emerges as the image-space consequence).
    //
    // 2. The OBSERVER DOPPLER factor, carried as a per-ray constant:
    //      D_obs = nu_obs / nu_ZAMO = gamma (1 + beta · d_launch)
    //    (the physical photon propagates along -d_launch, so this is the
    //    standard gamma(1 - beta·n_ph); EQUIVALENCE PRINCIPLE: the relation
    //    is local and holds exactly at a curved-worldline point). Every
    //    emitter g-factor below is nu_ZAMO/nu_emit, so
    //      g_total = D_obs * g_old
    //    is the full covariant answer: -k·u_obs / -k·u_em factors exactly
    //    into the camera-plane ratio times the emitter ratio, because both
    //    contractions use the SAME camera-plane photon momentum k_mu
    //    (E = -1 normalization). One multiply per emitter site — no
    //    per-emission-point changes. TEST 34 pins the flat-space limits and
    //    the covariant/local agreement at frame-dragging points.
    //
    // FRAME NOTE (a real Loop-3 defect, fixed here): the host ships the
    // velocity as SPHERICAL components (br, bth, bphi) of the local ZAMO
    // frame; rd is WORLD-CARTESIAN. Dotting the raw triple with rd is only
    // frame-correct where the BL hats coincide with the Cartesian axes
    // (equatorial +x camera) — at any other azimuth the boost direction was
    // silently wrong. Reconstruct the Cartesian vector with the BL hats
    // computed above (r_hat/th_hat/ph_hat are world-Cartesian unit vectors,
    // so this is exact — and identical for both spacetimes, whose local
    // static frames share the same BL triad directions).
    float  D_obs    = 1.0f;
    float3 beta_obs = sys.cam_beta_r   * r_hat
                    + sys.cam_beta_th  * th_hat
                    + sys.cam_beta_phi * ph_hat;
    if (sys.cam_moving != 0) {
        float b2 = dot(beta_obs, beta_obs);
        b2 = min(b2, 0.99980f);                 // gamma <= ~50: no degenerate boosts
        if (b2 > 1e-12f) {
            float gam   = rsqrt(1.0f - b2);
            float bd    = dot(beta_obs, rd);
            float denom = 1.0f - bd;
            float3 d_par  = (bd / max(b2, 1e-12f)) * beta_obs;   // component along beta
            float3 d_perp = rd - d_par;
            rd   = normalize((d_par - beta_obs) / denom + d_perp / (gam * denom));
            D_obs = gam * (1.0f + dot(beta_obs, rd));
        }
    }

    // ----- Majumdar-Papapetrou binary: a different spacetime entirely. -----
    if (sys.bh_mode == BH_MP_BINARY) {
        MPResult mp = trace_mp(ro_bh, rd, sys);
        float3 col;
        if (sys.lens_mode == LENS_RING_ORDER) {
            // Capture-basin map: this is where the chaotic scattering shows —
            // the boundary between the two basins is fractal, and each hole's
            // basin grows self-similar "eyebrows" facing its companion.
            if      (mp.fate == 1) col = (mp.hole == 0) ? float3(0.90f, 0.35f, 0.10f)
                                                        : float3(0.10f, 0.55f, 0.90f);
            else if (mp.fate == 0) col = float3(0.95f, 0.90f, 0.20f);   // trapped
            else {
                float w8 = clamp(float(mp.crossings) * 0.2f, 0.0f, 1.0f);
                col = mix(float3(0.05f, 0.06f, 0.10f), float3(0.55f, 0.20f, 0.65f), w8);
            }
        } else if (sys.lens_mode == LENS_TIMEDELAY) {
            // MP flight time ∫U²dλ: captured rays → saturated (infinite
            // coordinate time at the extremal throat), trapped rays → mid gray.
            float u = log2(1.0f + mp.delay / 2.0f) / log2(65.0f);
            col = (mp.fate == 1) ? float3(1.00f, 0.98f, 0.92f)
                 : (mp.fate == 0) ? float3(0.50f, 0.50f, 0.52f)
                 : delay_map(u);
        } else if (mp.fate != 2) {
            // Captured OR budget-exhausted. A ray still whirling in the chaotic
            // region between the holes is not looking at the sky — rendering it
            // as background paints stars into exactly the fractal eyebrow region
            // where it is most conspicuous.
            col = float3(0.0f);
        } else {
            // Same sky treatment as the Kerr path: chromatic + bolometric
            // observer Doppler (the MP branch consumes the hoisted
            // camera-plane block, so D_obs is live here too). The stylized
            // glow is intentionally not boosted — it is a decorative
            // emissive, not a radiometric emitter.
            if (sys.lens_mode == LENS_CHECKER) {
                // Same observer treatment as the Kerr checker path (whose
                // checker background flows through the standard bg block and
                // takes the bolometric D^4 there): the pattern is aberrated
                // for free by the redirected launch, the intensity takes the
                // bolometric factor, and there is no chromatic tint to apply
                // — the checkerboard is monochrome.
                float doppler4_ck = D_obs * D_obs;
                doppler4_ck *= doppler4_ck;
                col = checker_sky(mp.exit_dir, cam.camForward.xyz) * doppler4_ck;
            } else {
                half3 neb_part, star_part;
                sampleBackground_parts(mp.exit_dir, sys.time, sys.star_scint,
                                       sys.nebula_int, neb_part, star_part);
                float doppler4_mp = D_obs * D_obs;
                doppler4_mp *= doppler4_mp;
                col = ((float3)neb_part + (float3)star_part
                       * star_doppler_tint(D_obs)) * doppler4_mp;
            }
            col += mp.emis;
        }
        if (sys.debug_fate) {
            // Same R = fate/4 convention as the Kerr path (0 trapped/budget-
            // exhausted, 0.25 captured, 0.5 escaped). G carries the whirl
            // count: number of inter-hole mass crossings / 8 — the chaotic
            // scattering diagnostic (the RING_ORDER lens quantizes it to 5
            // colors; this keeps the raw count).
            col = float3(mp.fate == 2 ? 0.5f : (mp.fate == 1 ? 0.25f : 0.0f),
                         float(mp.crossings) * 0.125f, 0.0f);
        }
        return float4(col, 1.0f);
    }

    KerrConst kerr;
    kerr.a  = 0.5f * sys.spin;
    kerr.a2 = kerr.a * kerr.a;
    float Q_ch = 0.5f * sys.charge;
    kerr.Q2 = Q_ch * Q_ch;

    float r_horizon = sys.r_horizon;
    const float r_in  = max(sys.r_isco, r_horizon * 1.2f);
    const float r_out = sys.disk_r_out;

    // (Camera BL coordinates + hats were computed ABOVE the spacetime
    // branch — the observer-motion block shares them, see the frame note.)

    float n_r  = dot(rd, r_hat);
    float n_th = dot(rd, th_hat);
    float n_ph = dot(rd, ph_hat);

    // ----- ZAMO tetrad initial conditions (Kerr-Newman: 2Mr -> r - Q^2). -----
    //   alpha^2 = -g_tt + g_tphi^2 / g_phph      (lapse)
    //   omega_z = -g_tphi / g_phph               (frame-drag rate)
    // With affine parameter chosen so E = 1:
    //   L    =  sqrt(g_phph) n_phi / (alpha + omega_z sqrt(g_phph) n_phi)
    //   p_r  =  sqrt(g_rr)   n_r   / (same denominator)
    //   p_th =  sqrt(g_thth) n_th  / (same denominator)
    float Sigma_obs = kerr_Sigma(r_obs, cos_th_obs, kerr.a2);
    float Delta_obs = kerr_Delta(r_obs, kerr.a2, kerr.Q2);
    float s2_obs    = sin_th_obs * sin_th_obs;
    float m_kn      = r_obs - kerr.Q2;               // 2Mr - Q^2 in rs units
    float gtt_neg   = 1.0f - m_kn / Sigma_obs;
    float gtphi     = -kerr.a * m_kn * s2_obs / Sigma_obs;
    float grr       = Sigma_obs / max(Delta_obs, 1e-9f);
    float gthth     = Sigma_obs;
    float gphph     = ((r_obs * r_obs + kerr.a2) * Sigma_obs
                       + kerr.a2 * m_kn * s2_obs) * s2_obs / Sigma_obs;

    float gphph_safe = max(gphph, 1e-9f);
    float omega_z    = -gtphi / gphph_safe;
    float alpha      = sqrt(max(gtt_neg + gtphi * gtphi / gphph_safe, 1e-9f));
    float sqrt_gphph = sqrt(max(gphph, 0.0f));

    // Past-directed backward ray: the arriving photon's momentum, continued
    // into the past, normalized so E = -p_t = -1. In the ZAMO frame this
    // gives the (alpha - omega_z ...) denominator — the future-directed
    // (alpha + ...) normalization would trace the time-reversed photon and
    // mirror every frame-dragging asymmetry.
    float E_setup     = alpha - omega_z * sqrt_gphph * n_ph;
    float E_setup_inv = 1.0f / max(E_setup, 1e-6f);
    kerr.E      = -1.0f;
    kerr.L      = sqrt_gphph  * n_ph * E_setup_inv;
    float p_r0  = sqrt(grr)   * n_r  * E_setup_inv;
    float p_th0 = sqrt(gthth) * n_th * E_setup_inv;
    // The photon's impact ratio xi = L/E = -L drives the emitter g-factor.
    kerr.L_arr = -kerr.L;

    {
        float c2 = cos_th_obs * cos_th_obs;
        kerr.QC = p_th0 * p_th0 + c2 * (kerr.L * kerr.L / max(s2_obs, 1e-9f) - kerr.a2);
        kerr.sin_wall = kerr_sin_wall(kerr.a2, kerr.L, kerr.QC);
        kerr.th_wall  = asin(kerr.sin_wall);
    }

    // ----- Polarization reference transport (declared ahead of the closed-
    // form early-out; computed after the photon state exists below). The
    // reference 4-vector w starts as the SCREEN-RIGHT direction lifted into a
    // spacelike BL vector orthogonal to the photon momentum (ZAMO spatial
    // map), then rides the geodesic under parallel transport. Backward
    // raytracing with a screen-anchored reference means the angle between an
    // emitted E-vector and w's local spatial part IS the on-screen
    // polarization angle measured from screen-right — no per-image-frame
    // bookkeeping at the observation end. Requires the RK4 tracer: the host
    // forces solver_mode = 0 when polarization is on, so the closed-form
    // path (which has no transport) never runs with w live.
    float4 w_pol = float4(0.0f);
    bool  pol_on = (sys.polarization != 0);

    // ----- Closed-form path (thin disk, Kerr-Newman). -----
    // Evaluates the equatorial-crossing radii directly instead of stepping.
    // Anything it does not cover — a camera inside the photon shell, a ray
    // that misses the disk, jets/glow in front of it — falls through to the
    // RK4 loop below, which remains the reference implementation.
    if (sys.solver_mode == 1 && sys.disk_model == DISK_THIN &&
        sys.jet_int <= 0.0f && sys.disk_density > 0.0f &&
        sys.lens_mode != LENS_TIMEDELAY) {   // closed form has no time integral
        float xs[8];
        int nx = analytic_crossings(kerr.a, Q_ch, kerr.L_arr, kerr.QC,
                                    r_obs, acos(cos_th_obs), p_th0 * p_th0,
                                    (p_th0 < 0.0f) ? -1.0f : 1.0f,
                                    (p_r0  < 0.0f) ? -1.0f : 1.0f,
                                    0.5f, 8, xs);
        if (nx >= 0) {
            for (int n = 0; n < nx; n++) {
                if (xs[n] > r_in && xs[n] < r_out) {
                    float g_here;
                    float3 emis = disk_surface_emission(xs[n], kerr, sys, r_in, r_out, D_obs, g_here);
                    if (n >= 1 && sys.photon_ring_boost > 0.0f)
                        emis *= (1.0f + sys.photon_ring_boost);
                    float3 colA = emis;
                    if (sys.lens_mode == LENS_RING_ORDER) {
                        float shade = 0.45f + 0.55f * clamp(length(emis) * 0.2f, 0.0f, 1.0f);
                        if      (n == 0) colA = float3(0.90f, 0.62f, 0.08f) * shade;
                        else if (n == 1) colA = float3(0.10f, 0.75f, 0.85f) * shade;
                        else if (n == 2) colA = float3(0.80f, 0.20f, 0.85f) * shade;
                        else             colA = float3(0.95f, 0.10f, 0.15f) * shade;
                    } else if (sys.lens_mode == LENS_REDSHIFT) {
                        colA = diverging_map((clamp(g_here, 0.4f, 1.6f) - 0.4f) / 1.2f);
                    }
                    return float4(colA, 1.0f);
                }
            }
        }
        // nx < 0 (camera inside the photon shell) or no crossing in the disk
        // annulus: fall through to RK4 for sky, horizon and foreground media.
    }

    GeoState s;
    s.r = r_obs; s.th = acos(cos_th_obs); s.ph = phi_obs;
    s.pr = p_r0; s.pth = p_th0; s.t = 0.0f;

    if (pol_on) {
        // Lift screen-right into the BL frame at the camera. r_hat/th_hat/
        // ph_hat are orthonormal Cartesian directions, so the dots ARE the
        // local ZAMO spatial components of Rt; w^t = 0 makes w orthogonal to
        // the ZAMO observer, and the spatial projector (pol_reproject) then
        // removes any residual component along the ray's local direction
        // (Rt is perpendicular to rd in flat screen space, so this is a
        // small correction only).
        KNMetric g_obs = kn_metric(r_obs, cos_th_obs, sin_th_obs, kerr.a, kerr.a2, kerr.Q2);
        w_pol = zamo_spatial(dot(Rt, r_hat), dot(Rt, th_hat), dot(Rt, ph_hat), g_obs);
        GeoState d0 = kerr_rhs(s, kerr);
        w_pol = pol_reproject(w_pol, float4(d0.t, d0.r, d0.th, d0.ph), g_obs);
    }

    float prev_cos = cos_th_obs;
    float prev_r   = r_obs;
    float prev_ph  = phi_obs;
    // Polar-cap phi bypass: inside th < CAP of the axis, dphi/dlambda is
    // numerically meaningless (BL coordinate singularity, clamped 1/sin^2
    // integrand). Freeze phi at cap entry; replay the azimuth rotation of any
    // pole crossings that happened during the visit, both at exit and — this
    // is the part the old "always add pi on exit" rule got wrong — while
    // still inside the cap, so a ray that ESCAPES inside the cap and a
    // neighbor that exits it one step apart reconstruct the same sky
    // direction. Each physical crossing of the axis rotates the azimuth by
    // exactly pi (the BL chart's double cover); a cap dip with NO crossing
    // must rotate it by zero.
    const float POLE_CAP = 0.01f;
    bool  in_pole_cap = false;
    float ph_cap_entry = 0.0f;
    float ph_rot       = 0.0f;   // accumulated pi-per-pole-crossing rotation
    float ph_rot_entry = 0.0f;   // ph_rot when the current cap visit began
    float ph_sweep     = 0.0f;   // true azimuthal sweep accumulated inside the
                                 // current cap visit (quadrature per step — see
                                 // the sweep block in the loop; the plain freeze
                                 // assumed non-crossing dips sweep by zero,
                                 // which is off by up to ~pi)
    float ph_rot_prev_step = 0.0f; // ph_rot before the current step's flips
    int   crossings = 0;         // equatorial crossings BEFORE the accepted hit
    int   hit_order = -1;        // image order n of the accepted disk hit
    float hit_g     = 1.0f;      // g-factor at the accepted disk hit
    float g_accum   = 0.0f;      // emission-weighted g (volumetric lens readout)
    float g_weight  = 0.0f;
    // Volumetric emitting body extent: the density profile is Gaussian, so
    // 4 scale radii is where n falls below the 2e-3 sampling threshold.
    const float vol_r_max = 0.5f * (sys.torus_r0 * 2.4f) + 1.0f;
    int   fate      = 0;         // 0 = budget exhausted, 1 = captured, 2 = escaped,
                                 // 3 = disk hit, 4 = absorbed in foreground media
    bool  ray_escaped = false;   // integration ended on the escape condition
                                 // (fate may still be 3: a volumetric hit has
                                 // priority for the lens diagnostics, but the
                                 // background term still applies — the torus
                                 // is optically thin, so stars shine through)
#if BH_TELEMETRY
    float dbg_stage = 0.0f;      // BH_FATE_DEBUG: first stage that went non-finite
                                 // 1 rk4-state, 2 post-torus, 3 post-disk,
                                 // 4 post-glow, 5 post-background
    float dbg_minr = 1e30f;      // BH_FATE_DEBUG=2: minimum r over the trace
    float dbg_r10 = -1.0f, dbg_pr10 = 0.0f, dbg_pth10 = 0.0f;   // DEBUG=5 snapshot
    float dbg_r5  = -1.0f, dbg_pr5  = 0.0f, dbg_pth5  = 0.0f;   // DEBUG=6 snapshot
    float dbg_s20 = -1.0f, dbg_p20 = 0.0f, dbg_q20 = 0.0f;      // DEBUG=7: state after step 20
    float dbg_ta = 0.0f, dbg_tb = 0.0f, dbg_ha = 0.0f;
    float3 dbg_D = float3(0.0f), dbg_E = float3(0.0f), dbg_F = float3(0.0f);
    float3 dbg_G = float3(0.0f);
    float dbg_tpb = 0.0f, dbg_hb = 0.0f, dbg_tc = 0.0f;
    float dbg_s60 = -1.0f, dbg_p60 = 0.0f, dbg_q60 = 0.0f;      // DEBUG=8: state after step 60
    int   dbg_n = 0;
    int   dbg_nwall = 0;      // steps with |sin(theta)| < 2e-3
#endif

    const float r_esc = max(500.0f, r_obs * 1.05f);

    float3 col_accum = float3(0.0f);
    // Constraint-controller step scale: 1.0 = the geometry controller's own
    // verdict; shrunk (halved, floor 1/256) whenever the measured null
    // residual exceeds tolerance, recovering x1.1 per step. Stays exactly
    // 1.0 in the healthy regime — bit-neutral there.
    float h_scale = 1.0f;
    // Linear-polarization Stokes accumulators (Q, U in the screen-anchored
    // reference frame; same units as col_accum — emission-weighted, so
    // Q/I is the observed polarization fraction). Zero unless pol_on.
    float3 Q_accum = float3(0.0f);
    float3 U_accum = float3(0.0f);
    float  trans     = 1.0f;
    // Step budget, doubled up to twice ("second wind"): a ray still
    // un-resolved at the end of its budget is overwhelmingly a strong-field
    // straggler — a near-critical photon-ring orbit winding around the shell,
    // or a near-horizon crawler whose controller-mandated tiny steps have not
    // yet reached the horizon. Both are rays whose fate is DECIDABLE with more
    // steps, and both were previously dumped into fate 0, whose old rendering
    // (undeflected sky) painted the sky into exactly the photon-ring region
    // where that is most wrong. The budget doubles at most twice for
    // every ray that reaches the end unbroken; genuinely trapped whirlers
    // still terminate, now honestly (see the fate-0 rendering below). Rays
    // that break earlier are untouched: they exit through the same breaks at
    // the same states, so renders are bit-identical everywhere except the
    // former fate-0 population.
    int kerr_budget = 1200;

    for (int i = 0; i < kerr_budget; i++) {
        // Capture: trans = 0 keeps the background out (the escape block is
        // gated on fate), but emission already accumulated BETWEEN the camera
        // and the horizon (jets, glow) is real foreground light and is kept —
        // zeroing it would notch the jet where it crosses the shadow.
        if (s.r < r_horizon * 1.02f) { fate = 1; trans = 0.0f; break; }
        // Escape: only *classify* as fate=2 if no volumetric hit already
        // decided the fate, but ALWAYS stop integrating. A fate=3 ray that
        // keeps flying used to run out the whole step budget: past r~30 the
        // controller's 1e-9 rate floor hands out dlam~5e7 steps that double r
        // every step until fp32 overflows near r~1e19 — measured: the RK4
        // state goes non-finite at step ~525 on EVERY unabsorbed torus ray
        // (harmless to the image only because emission was banked before the
        // blow-up, but it burns ~400 far-field steps per ray and is one bug
        // away from leaking Inf into col_accum).
        if (s.r > r_esc || (s.r > 30.0f && s.pr > 0.0f)) {
            ray_escaped = true;
            if (fate == 0) fate = 2;
            break;
        }

        // ----- Adaptive affine step (RAPTOR-style inverse-sum controller). -----
        // Step shrinks where any coordinate moves fast (photon-shell whirls,
        // near-horizon approach) and grows to ~0.05 r in the far field.
        GeoState d = kerr_rhs(s, kerr);
        // Pole treatment: the BL axis is a COORDINATE singularity, not a
        // physical one — a trajectory crossing it is smooth in Cartesian
        // space, so theta itself must NOT be charged a 1/pole_dist stiffness
        // (that term made every axis-crossing ray's cost diverge
        // logarithmically: pole-dipping rays exhausted any finite budget).
        // The genuinely stiff polar effects keep their own terms: the
        // dphi term is weighted by sin(theta) (coordinate phi-motion at the
        // axis is degenerate; the CARTESIAN azimuthal rate dphi*sin(theta)
        // stays bounded for every ray, since L != 0 keeps the ray a finite
        // axial distance from the axis, and L = 0 has no phi motion), and
        // the p_theta term below resolves the STIFF polar turning point:
        // |dtheta| vanishes exactly at the turn while the L^2/sin^3(theta)
        // wall kicks p_theta impulsively — without it the controller steps
        // through the impulse and the theta-phase (hence every later
        // equatorial crossing radius) is corrupted for near-axis rays.
        float sin_th_rate = sqrt(max(1.0f - prev_cos * prev_cos, 0.0f));
        // NOTE: no force-gradient term here. One was tried (bounding the
        // relative change of the 1/sin^3 wall force at 5%/step) and removed:
        // rays with tiny |L| spend their ENTIRE outbound flight near the BL
        // axis (their asymptote IS the axis: axial offset ~ |L|*r), where
        // sin ~ 1e-3 forever and the gradient term capped h at ~0.02 for
        // hundreds of steps — budget exhaustion for every pole-on-view ray.
        // The wall turn is instead protected by (a) the proactive wall cap
        // below, (b) the exact hard-wall reflection after the step, and
        // (c) the full invariant re-projection in the controller — together
        // they make ramp-quadrature errors both bounded and self-healing.
        float rate = fabs(d.r) / max(s.r, 0.5f) + fabs(d.th)
                   + fabs(d.pth) / (fabs(s.pth) + 1.0f)
                   + fabs(d.ph) * sin_th_rate + 1e-9f;
        float dlam = 0.05f / rate;
        dlam = min(dlam, 0.35f * max(s.r - r_horizon, 1e-3f) / max(fabs(d.r), 1e-6f));
        // Proactive polar-wall cap. The ray's own turning angle is known in
        // closed form from the constants — Theta(theta_min) = 0 gives
        // sin(theta_min) = |L|/sqrt(QC + a^2) near the pole — so the step is
        // capped to land short of the wall, exactly like the radial horizon
        // cap above. This is PROACTIVE by design: the wall force is an
        // impulse no reactive term can anticipate (measured: with h ~ 0.7 a
        // ray covers 300x the wall distance in one step, the RK4 quadrature
        // through that single step destroyed the Carter split p_th^2
        // 84 -> 33, and the ray — on-shell after every rescue — flew on a
        // b_eff = 5.4 capturing orbit it does not belong to). L = 0 rays are
        // exempt: they have no wall at all, and their axis crossing is smooth
        // in Cartesian space (the lesson of the removed pole-stiffness term).
        if (kerr.L != 0.0f) {
            // Only near-polar walls are impulses. Mid-latitude turns are
            // resolved by the reactive terms, and capping them starves rays
            // launched at their own turning angle (dwall ~ 0). The cap binds
            // only outside the wall heading in: past the wall dwall <= 0
            // would floor every step.
            float th_min = kerr.th_wall;
            bool near_pole = th_min < 0.05f;
            bool north_in = near_pole && (d.th < -1e-6f) && (s.th > th_min);
            bool south_in = near_pole && (d.th > 1e-6f) && (s.th < 3.14159265f - th_min);
            if (north_in || south_in) {
                float dwall = (d.th < 0.0f) ? (s.th - th_min)
                                            : ((3.14159265f - th_min) - s.th);
                dlam = min(dlam, 0.5f * max(dwall, 0.0f) / max(fabs(d.th), 1e-9f));
            }
        }
        // Volumetric mode integrates an extended emitting body rather than a
        // surface: cap the step so the density profile is sampled, not
        // stepped over. (The geometry-driven controller alone would take
        // dlam ~ 0.05 r, far too coarse across the torus.)
        if (sys.disk_model == DISK_VOLUMETRIC && s.r < vol_r_max)
            dlam = min(dlam, 0.35f);
        dlam = max(dlam, 1e-4f);
        // Closed-loop constraint control: the measured null residual scales
        // the step (see the post-step block below — it computes the residual
        // at the ARRIVED state, so it governs the NEXT step's size here).
        dlam *= h_scale;
        dlam = max(dlam, 1e-4f);
        // Coordinate-motion floor (the wall-turn Zeno deadlock, Loop 21).
        // Near a polar wall the closing speed |dtheta| collapses with
        // p_theta (p_th ~ sqrt(Theta) -> 0 at the turn), and the controller's
        // floor step h = 1e-4 then moves theta by |dtheta|*h ~ 1.2e-7 —
        // BELOW half an ulp of theta ~ 3.14 (ulp = 2.4e-7). theta freezes
        // exactly; Theta(theta_frozen) becomes a constant; and the floor
        // rescue re-projects p_th = sign*sqrt(Theta) to that SAME value
        // every step, erasing the wall force's deceleration before it can
        // accumulate. The ray enters a period-1 limit cycle — RK4 step,
        // rescue restore, identical state — and burns its entire budget
        // parked one ulp from the wall (fp32 mirror-reproduced: theta,
        // p_th, p_r bit-identical across 3600 consecutive steps, rescue
        // firing every step, rel parked at 2.4e-5). The cure is to guarantee
        // theta can always cross at least ~2 ulp per step: raise the step
        // until |dtheta|*h >= 2*ulp(theta), capped hard (the cap only
        // engages when |dtheta| ~ 0 — exactly the turn — where the frozen
        // wall force makes the RK4 quadrature exact anyway, and the
        // reflection + rescue repair any stage-state excursion). Non-binding
        // everywhere the controller is healthy: the natural step exceeds
        // this floor by orders of magnitude away from polar turns.
        // Gated on the step already being at its absolute floor: that is
        // the deadlock condition (h_scale pinned, controller step clamped).
        // Ungated, the floor inflates steps whenever |dtheta| * h < 2 ulp —
        // which includes ordinary mid-whirl theta-turn dips — and measurably
        // degraded the photon-sphere whirl residual (TEST 36, 2.10e-8).
        float dth_abs = fabs(d.th);
        if (dth_abs > 1e-12f && dlam <= 1.0001e-4f) {
            float ulp_th = 2.3841858e-07f * max(fabs(s.th), 0.25f);
            dlam = max(dlam, min(2.0f * ulp_th / dth_abs, 0.02f));
        }
        // Same Zeno deadlock at a RADIAL turning point: p_r -> 0 there, so
        // |dr|*h falls below an ulp of r, r freezes bit-exact, R(r_frozen)
        // is constant, and the rescue re-projects p_r to the SAME
        // sqrt(R/Delta) every step — a period-1 limit cycle that burns the
        // budget (measured: spin-0.9 pole-on exhausted rays parked at
        // r ~ 9.3 in a compound radial+polar turn with h_scale = 1.0 —
        // the CONTROLLER was healthy; the coordinate itself was frozen).
        float dr_abs = fabs(d.r);
        if (dr_abs > 1e-12f && dlam <= 1.0001e-4f) {
            float ulp_r = 2.3841858e-07f * max(s.r, 0.5f);
            dlam = max(dlam, min(2.0f * ulp_r / dr_abs, 0.02f));
        }

        // Periodic algebraic re-projection of w against k (w·k = 0). RK4
        // transports the pair together so the constraint drifts only at
        // O(h²) per step, but near-critical whirls stack thousands of steps;
        // every 8th step projects the drift back out using the pre-step
        // state/tangent pair (d is evaluated exactly at s, so this is the
        // consistent pairing). The metric poles are guarded like pol_rhs's.
        if (pol_on && ((i & 7) == 0)) {
            float sn_p = max(sqrt(max(1.0f - prev_cos * prev_cos, 0.0f)), 1e-4f);
            KNMetric g_p = kn_metric(s.r, prev_cos, sn_p, kerr.a, kerr.a2, kerr.Q2);
            w_pol = pol_reproject(w_pol, float4(d.t, d.r, d.th, d.ph), g_p);
            // Renormalize the reference to unit TRUE norm g(w,w) — covariant
            // metric on contravariant components, same form pol_reproject
            // now uses. pol_stokes normalizes the projected reference anyway,
            // so the scale is physically irrelevant; the point is bounding
            // |w| so the sky-plane projection in zamo_decompose cannot
            // NaN through huge - huge*n cancellation. A w whose norm is not
            // finite and positive (k-gauge-dominated: w ~ alpha*k has
            // g(w,w) ~ 0, or an RK4 blowup) is left / zeroed respectively;
            // pol_stokes degrades such pixels to unpolarized (0,0), never
            // to NaN. Magnitude comparisons, not isfinite(): under
            // MTLMathModeRelaxed the compiler may assume NaNs never occur
            // and fold isfinite/isnan checks away entirely (measured), so
            // every NaN sentinel in this pipeline is a range test.
            float wn2 = g_p.gtt * w_pol.x * w_pol.x
                      + 2.0f * g_p.gtphi * w_pol.x * w_pol.w
                      + g_p.gphph * w_pol.w * w_pol.w
                      + g_p.grr * w_pol.y * w_pol.y
                      + g_p.gthth * w_pol.z * w_pol.z;
            if (wn2 > 1e-8f && wn2 < 1e8f) {
                w_pol *= 1.0f / sqrt(wn2);
            } else if (!(wn2 < 1e8f)) {
                w_pol = float4(0.0f);   // NaN or huge: unpolarized fallback
            }
        }

        // Always the SAME integrator function (see kerr_rk4_pol: one codegen
        // for both modes is what makes BH_POL=1 bitwise-neutral on the
        // standard render).
        GeoState s_prev = s;   // pre-step state: the polar-cap sweep quadrature
                               // below reconstructs this step's stage points
        s = kerr_rk4_pol(s, w_pol, dlam, kerr, pol_on);
        // Hard-wall reflection (safety net behind the proactive cap): a step
        // that still lands past theta_min sits where Theta < 0 — no null
        // direction exists. Replace the overshoot with the exact elastic
        // bounce about the turning point (theta -> 2*theta_min - theta,
        // p_th directed off the wall): 1D energy-conserving, preserves |p_th| and hence
        // the Carter constant to second order in the (now tiny) overshoot.
        // L = 0 rays have no wall (Theta = QC > 0 everywhere) and never
        // enter this branch; their theta = 0 crossing keeps the existing
        // axis reflection below.
        if (kerr.L != 0.0f) {
            float cos_w = cos(s.th);
            float sn_w  = sin(s.th);
            if (kerr_Theta(cos_w, sn_w, kerr) < 0.0f) {
                float th_min_w = kerr.th_wall;
                float th_wall  = (s.th > 1.5707963f) ? (3.14159265f - th_min_w) : th_min_w;
                s.th  = 2.0f * th_wall - s.th;
                // Point p_theta away from the wall. Flipping the sign instead
                // would send a ray that RK4 already turned back into it.
                s.pth = (th_wall > 1.5707963f) ? -fabs(s.pth) : fabs(s.pth);
            }
        }
#if BH_TELEMETRY
        dbg_minr = min(dbg_minr, s.r);
        if (dbg_r10 < 0.0f && s.r < 10.0f) {
            dbg_r10 = s.r; dbg_pr10 = s.pr; dbg_pth10 = s.pth;
        }
        if (dbg_r5 < 0.0f && s.r < 5.0f) {
            dbg_r5 = s.r; dbg_pr5 = s.pr; dbg_pth5 = s.pth;
        }
        dbg_n++;
        if (fabs(sin(s.th)) < 2e-3f) dbg_nwall++;
        if (dbg_n == 20) { dbg_s20 = s.r; dbg_p20 = s.pr; dbg_q20 = s.pth; }
        if (dbg_n == 60) { dbg_s60 = s.r; dbg_p60 = s.pr; dbg_q60 = s.pth; }
    if (dbg_n == 1199) { dbg_s60 = s.r; dbg_p60 = s.th; dbg_q60 = s.pth; }   // reused: mid-flight
        if (dbg_n == 1200) { dbg_ta = s.th; dbg_tpb = s.pth; dbg_ha = dlam; }
        if (dbg_n == 1400) { dbg_tb = s.th; dbg_ta = s.pth; dbg_hb = dlam; dbg_tc = s.r; }
        // stage 1: RK4 step produced non-finite state (first hit is sticky)
        if (dbg_stage == 0.0f && sys.debug_fate &&
            (isnan(s.r) || isinf(s.r) || isnan(s.pr) || isinf(s.pr) ||
             isnan(s.th) || isinf(s.th) || isnan(s.pth) || isinf(s.pth))) {
            dbg_stage = 1.0f;
        }
#endif

        // ----- Closed-loop constraint control (the MP tracer's philosophy
        // applied to the null condition). The RHS above is exact ONLY on
        // H = 0 (the dropped d(1/Sigma) terms are proportional to H), so
        // keeping the state on that surface is not bookkeeping — it is what
        // makes every subsequent step the correct flow. The residual
        // 2H*Sigma is free to evaluate (state + conserved quantities, no
        // metric inverse) and drives two responses:
        //   * step control: residual above tolerance halves the next step;
        //     recovery is x1.1 per step back to full size. In the healthy
        //     regime (rel ~ 1e-10 for RK4 at these step sizes) h_scale stays
        //     EXACTLY 1.0 — 1.0*1.1 clamps to 1.0 — so healthy renders are
        //     bit-identical to the unmonitored integrator.
        //   * rescue: a residual above the rescue threshold means the state
        //     has fallen OFF the surface; re-project (pr, pth) jointly along
        //     their common direction onto Delta pr^2 + pth^2 = R/Delta +
        //     Theta. That preserves the geodesic identity (E, L, QC all
        //     fixed) and restores H = 0 exactly — the same move as the MP
        //     tracer's |xdot| = E re-projection. The threshold sits ONE
        //     decade above the halving band, NOT far above it: integration
        //     error accumulates monotonically (smaller steps prevent NEW
        //     drift but never remove the accumulated bias), so a residual
        //     stranded between the two thresholds would deadlock the
        //     controller — h_scale pinned at its floor with the ray frozen
        //     mid-trajectory until the budget exhausts. Rescue IS the
        //     remedy for exactly that band. Skipped when the required
        //     value is negative (the state sits in a kinematically forbidden
        //     region — no null direction exists there; step shrinking is the
        //     only honest response) or the current form is ~0 (nothing to
        //     scale). A rescue slightly stales the w-reprojection pairing
        //     below (d was evaluated pre-step); the next 8th-step cycle
        //     re-projects w against the current tangent, which cleans it.
        float cos_new = cos(s.th);
        float sn_new  = sin(s.th);
        float Delta_n = kerr_Delta(s.r, kerr.a2, kerr.Q2);
        float q_new   = Delta_n * s.pr * s.pr + s.pth * s.pth;
        float qr_rad  = kerr_R(s.r, kerr) / max(Delta_n, 1e-9f);
        float Theta_n = kerr_Theta(cos_new, sn_new, kerr);
        float qr_new  = qr_rad + Theta_n;
        // The scale includes K = (L - aE)^2 + QC, which is conserved and does
        // not vanish. q and qr both go to zero where p_r and p_theta turn
        // together, so normalizing by them alone reads fp32 noise as a 1-4%
        // violation: h_scale pins at its floor, the rescue re-pins the
        // momenta every step, and the ray never leaves the turn.
        float L_aE    = kerr.L - kerr.a * kerr.E;
        float K_scale = L_aE * L_aE + kerr.QC;
        float rel_H   = fabs(q_new - qr_new)
                      / (fabs(q_new) + fabs(qr_new) + fabs(K_scale) + 1e-12f);
        // Threshold note (Loop 21): an evaluated-noise-aware threshold
        // (raising halve/rescue above the fp32 evaluation noise of the
        // cancelling subterms in the Theta and R/Delta zones) was built and
        // measured here. It is NOT shipped: with the coordinate-motion floor
        // and the directionally-gated wall cap (both below) the crawl it
        // targeted is gone under the FIXED thresholds, and the noise
        // elevation measurably disabled constraint monitoring for
        // photon-sphere whirlers (q ~ qr ~ 0 makes the relative measure
        // degenerate) — TEST 13's retrograde critical boundary moved 4%
        // inward. Fixed thresholds + the two gates are the winning design.
        // Halving threshold sits at the fp32 RK4 accuracy FLOOR, not
        // below it (Loop 22): the fp32 integrator's genuine constraint
        // drift at healthy steps (h ~ 0.3-0.8) is ~1e-5..2e-5 relative —
        // measured with a full-fp32 replica — so a 1e-5 threshold is
        // UNACHIEVABLE and h_scale noise-equilibrates at ~0.006, taking
        // ~7x more steps than the dynamics needs (the crawl that exhausted
        // edge-on views: 116k rays/frame burning 4800 steps each). The
        // rescue at 1e-4 still re-projects genuine excursions; whirlers
        // (rel ~ 2e-8) are untouched; the fp64 suite (drift ~1e-8) is
        // bit-identical under either threshold.
        // RESCUE-FIRST control (Loop 22). The fp32 RK4 integrator has a
        // genuine drift floor of ~1e-5..2e-5 relative at healthy steps
        // (h ~ 0.3-0.8) — measured with a full-fp32 replica — so halving
        // on violations below the rescue threshold can never converge: it
        // noise-equilibrates h_scale at ~0.006 and every ray crawls ~7x
        // slower than the dynamics needs (the wall-crawl family exhausted
        // 116k rays/frame at edge-on views). The Carter re-projection is
        // CHEAP and EXACT — it is the right tool for fp32's drift floor.
        // So: rescue and halve above 1e-4; tolerate the (1e-5, 1e-4) band
        // with normal recovery.
        float halve_thr = 1e-4f;
        if (rel_H > halve_thr) {
            h_scale = max(h_scale * 0.5f, 0.00390625f);
        } else {
            h_scale = min(h_scale * 1.1f, 1.0f);
        }
        bool rescue_H = rel_H > halve_thr;
        // The skip guard is Theta > 0 (the theta-motion is kinematically
        // allowed), NOT qr > 0. Inside the polar forbidden band Theta < 0,
        // but qr = R/Delta + Theta stays positive whenever R/Delta dominates
        // (measured: qr = +116 with Theta = -129 at r = 16) — under the old
        // qr > 0 guard the rescue fired IN-BAND.
        //
        // The re-projection itself is the FULL invariant projection, not the
        // earlier joint lam = sqrt(qr/q) scaling of (pr, pth). The lam scaling
        // enforces only the null cone q = qr — but the cone is a 1-parameter
        // family: the Carter SPLIT between p_th^2 and Delta*p_r^2 can slide
        // along it freely. Measured failure: a ray grazing the polar wall at
        // rho_min = 4e-5 lost p_th^2 84 -> 5.4 across the wall transit (RK4
        // quadrature error through the ~1/sin^3 force ramp); the state stayed
        // on-shell (rel ~ 3e-3, rescue nudged lam = 0.997) but its effective
        // Carter constant collapsed, b_eff fell 9.2 -> 2.3, and the ray
        // "captured" with b far above b_crit. The true flow conserves
        // QC = p_th^2 + L^2 cos^2/sin^2 identically (Carter's theorem), so the
        // exact re-projection is: p_th -> sign(p_th)*sqrt(Theta),
        // p_r -> sign(p_r)*sqrt(R/Delta) — which restores (E, L, QC) BY
        // CONSTRUCTION and lands exactly on the null cone. Repeated firings
        // are corrective, not corruptive: each one restores the true
        // invariants, so a wall-grazing ray self-heals every step it sits
        // near the wall. Ordinary rays (rel ~ 1e-7 fp32 noise) never fire and
        // keep their exact previous arithmetic.
        if (rescue_H && Theta_n > 0.0f) {
            s.pth = (s.pth >= 0.0f ? 1.0f : -1.0f) * sqrt(max(Theta_n, 0.0f));
            // On shell with p_th^2 = Theta: Delta*pr^2 + Theta = R/Delta + Theta
            // => pr^2 = R/Delta^2 (NOT R/Delta — the first cut of this
            // projection squared Delta into the momentum and wedged rays at
            // the wall with |pr| ~ 16 and rel ~ 0.99 every step).
            float R_here = kerr_R(s.r, kerr);
            if (R_here > 0.0f) {
                float pr_new = sqrt(R_here) / max(Delta_n, 1e-9f);
                s.pr = (s.pr >= 0.0f ? 1.0f : -1.0f) * pr_new;
            }
        }

        // ----- Polar-cap azimuth quadrature (supplies what the freeze drops).
        // The freeze below holds phi = entry + pi-per-crossing, i.e. it assumes
        // a cap dip with no axis crossing sweeps the azimuth by ZERO. That is
        // wrong: a path passing the pole at axial distance 0 < d < CAP*r wraps
        // AROUND the axis, and its Boyer-Lindquist azimuth sweeps by
        //     2*atan(d/X) - pi,   X = sqrt(CAP^2 r^2 - d^2),
        // which -> -pi as d -> 0 (continuously matching the crossing's exact
        // pi jump) and -> 0 at the cap edge. Dropping it leaves every
        // non-crossing dip up to ~pi out in azimuth while the exactly-
        // crossing neighbor beside it is correct — the 1-px streak along the
        // projected spin axis. The freeze exists because RK4 cannot INTEGRATE
        // the csc^2(theta) rate (h*|f'/f| ~ 2*eps/theta >> 1 near the axis),
        // but THETA itself is non-stiff — so the true sweep can be quadratured
        // on this step's own RK4 stage points: Simpson (h/6)(f0 + 4 f_mid + f1)
        // resolves the integrand's peak whenever theta is resolved, which the
        // controller guarantees (pole-distance term + the p_theta impulse
        // term that keeps the turning point stepped through). Crossing steps
        // quadrature ONLY the smooth frame-dragging piece here — their
        // singular part IS the pi jump, supplied by ph_rot (the chart's
        // regularized finite part). Deep dips (theta_min < 1e-4 with no
        // crossing) inherit the RHS's own pole clamp and under-count; that
        // band sits far below one pixel. Steps entirely outside the cap never
        // enter this block: bit-identical to the unfixed integrator.
        bool swept = in_pole_cap;
        if (!swept) {
            float sn2_prev = max(1.0f - prev_cos * prev_cos, 0.0f);
            float sn2_now  = max(1.0f - cos(s.th) * cos(s.th), 0.0f);
            swept = (sn2_prev < 1.0e-4f) || (sn2_now < 1.0e-4f);
        }
        if (swept) {
            GeoState k1s = kerr_rhs(s_prev, kerr);
            GeoState g2  = geo_add(s_prev, k1s, 0.5f * dlam);
            GeoState k2s = kerr_rhs(g2, kerr);
            GeoState g3  = geo_add(s_prev, k2s, 0.5f * dlam);
            GeoState k3s = kerr_rhs(g3, kerr);
            GeoState g4  = geo_add(s_prev, k3s, dlam);
            GeoState k4s = kerr_rhs(g4, kerr);
            // Axis crossing within the step: north (theta sign flip) or south
            // (theta passing pi). Both are chart jumps the reflection block
            // below books through ph_rot.
            bool crossed_axis = (s_prev.th * s.th < 0.0f) ||
                ((s_prev.th - 3.14159265f) * (s.th - 3.14159265f) < 0.0f);
            float sweep_step;
            if (crossed_axis) {
                float fd1 = (kerr.a * (kerr.E * (s_prev.r - kerr.Q2)) - kerr.a2 * kerr.L)
                          / (max(kerr_Delta(s_prev.r, kerr.a2, kerr.Q2), 1e-9f)
                             * kerr_Sigma(s_prev.r, cos(s_prev.th), kerr.a2));
                float fd2 = (kerr.a * (kerr.E * (g2.r - kerr.Q2)) - kerr.a2 * kerr.L)
                          / (max(kerr_Delta(g2.r, kerr.a2, kerr.Q2), 1e-9f)
                             * kerr_Sigma(g2.r, cos(g2.th), kerr.a2));
                float fd3 = (kerr.a * (kerr.E * (g3.r - kerr.Q2)) - kerr.a2 * kerr.L)
                          / (max(kerr_Delta(g3.r, kerr.a2, kerr.Q2), 1e-9f)
                             * kerr_Sigma(g3.r, cos(g3.th), kerr.a2));
                float fd4 = (kerr.a * (kerr.E * (g4.r - kerr.Q2)) - kerr.a2 * kerr.L)
                          / (max(kerr_Delta(g4.r, kerr.a2, kerr.Q2), 1e-9f)
                             * kerr_Sigma(g4.r, cos(g4.th), kerr.a2));
                sweep_step = (dlam / 6.0f)
                           * (fd1 + 2.0f * (fd2 + fd3) + fd4);
            } else {
                float fmid = 0.5f * (k2s.ph + k3s.ph);
                sweep_step = (dlam / 6.0f) * (k1s.ph + 4.0f * fmid + k4s.ph);
            }
            ph_sweep += sweep_step;
        }

        // Axis reflection: a ray that runs through the pole continues on the
        // other side (the BL chart's double cover). Each crossing rotates the
        // azimuth by exactly pi — applied directly to s.ph, and accumulated
        // in ph_rot so the polar-cap freeze below can replay the crossings
        // that happened while phi was frozen.
        // Chart change at the axis: (θ,φ) -> (−θ, φ+π). The transported
        // reference must transform with it — ∂_θ flips under the θ reflection
        // (∂_φ is invariant under the φ shift), so w^θ negates exactly like
        // p_θ does. Skipping this reflects the polarization map wrongly at
        // every pole-crossing image.
        if (s.th < 0.0f)             { s.th = -s.th;             s.pth = -s.pth; s.ph += 3.14159265f; ph_rot += 3.14159265f; if (pol_on) w_pol.z = -w_pol.z; }
        else if (s.th > 3.14159265f) { s.th = 6.2831853f - s.th; s.pth = -s.pth; s.ph += 3.14159265f; ph_rot += 3.14159265f; if (pol_on) w_pol.z = -w_pol.z; }

        bool in_cap_now = (s.th < POLE_CAP) || (s.th > 3.14159265f - POLE_CAP);
        if (in_cap_now && !in_pole_cap) {
            in_pole_cap = true;
            // True azimuth at entry, on the cover the ray is actually on now
            // (a crossing in the entry step has already flipped it).
            ph_cap_entry = prev_ph + (ph_rot - ph_rot_prev_step);
            ph_rot_entry = ph_rot;
            // ph_sweep already carries the entry step's quadratured sweep (the
            // sweep block ran before this check and the entry step touched the
            // cap by construction).
        } else if (!in_cap_now && in_pole_cap) {
            in_pole_cap = false;
            s.ph = ph_cap_entry + (ph_rot - ph_rot_entry) + ph_sweep;
            ph_sweep = 0.0f;
        }
        if (in_pole_cap) s.ph = ph_cap_entry + (ph_rot - ph_rot_entry) + ph_sweep;
        if (!in_pole_cap) ph_sweep = 0.0f;   // a one-step graze must not leak
                                             // into the next visit
        ph_rot_prev_step = ph_rot;
#if BH_TELEMETRY
        if (dbg_n == 1200) { dbg_D = float3(s.th / 3.14159265f, 8.0f + 4.0f * s.pth, 8.0f + 4.0f * s.pr); dbg_G = float3(rel_H * 4096.0f, h_scale * 256.0f, dlam * 65536.0f); }
        if (dbg_n == 1201) { dbg_E = float3(s.th / 3.14159265f, 8.0f + 4.0f * s.pth, 8.0f + 4.0f * s.pr); }
        if (dbg_n == 1202) { dbg_F = float3(s.th / 3.14159265f, 8.0f + 4.0f * s.pth, 8.0f + 4.0f * s.pr); }
#endif

        float cos_th = cos(s.th);

        // ----- Disk-surface intersection (optically thick). -----
        // The equatorial crossing is the disk's only geometric event; linear
        // interpolation to the sign change gives sub-step (r, phi) accuracy.
        // The interpolation factor is valid for BOTH crossing directions
        // (descending prev_cos > 0 > cos_th and ascending prev_cos < 0 < cos_th):
        // the denominator |prev_cos| + |cos_th| never vanishes inside this branch.
        bool just_crossed = (prev_cos * cos_th < 0.0f);
        if (just_crossed) crossings++;

        // ----- Optically-thin volumetric transport (GRMHD-style). -----
        if (sys.disk_model == DISK_VOLUMETRIC && s.r < vol_r_max && s.r > r_horizon * 1.05f) {
            float sin_th_v = sqrt(max(1.0f - cos_th * cos_th, 0.0f));
            TorusSample ts;
            if (torus_sample(s.r, cos_th, sin_th_v, kerr, sys, ts)) {
                ts.g *= D_obs;   // observer Doppler: one multiply covers the
                                 // emissivity power, T_obs and g_accum below
                // Emissivity scales with n^2 (two-body process, as for
                // free-free emission) — this is what concentrates the light
                // at the density peak instead of smearing it along the long
                // optically-thin sight lines through the envelope.
                float ne2 = ts.n * ts.n;
                float ga = sys.torus_alpha;
                float J_inv = ne2 * pow(ts.g, ga + 2.0f);
                float A_inv = sys.torus_absorb * ne2 * pow(ts.g, ga + 1.5f);

                float T_obs = (sys.beaming_mode == BEAM_NONE) ? ts.T : ts.g * ts.T;
                float3 chroma = blackbody_color(T_obs);
                if (sys.beaming_mode == BEAM_NO_BOOST) {
                    // Colour shift only: divide out the transport's own g
                    // dependence so intensity is Doppler-flat.
                    J_inv = ts.n;
                }
                float dI = J_inv * dlam * sys.torus_density * 1.2f;
                col_accum += trans * chroma * dI;

                // Same screen-anchored comparison as the thin disk: the
                // torus's synchrotron E-direction vs the transported
                // reference at the sample state.
                if (pol_on) {
                    float sin_th_v2 = sqrt(max(1.0f - cos_th * cos_th, 1e-12f));
                    KNMetric g_v = kn_metric(s.r, cos_th, max(sin_th_v2, 1e-4f),
                                             kerr.a, kerr.a2, kerr.Q2);
                    GeoState d_v = kerr_rhs(s, kerr);
                    float3 n_v = tangent_local(d_v, g_v);
                    float2 st_v = pol_stokes(n_v, zamo_decompose(w_pol, g_v).yzw);
                    // NaN sentry (magnitude test — see the renormalization
                    // note: isnan/isfinite fold away under relaxed math): a
                    // degraded reference must degrade this event to
                    // UNPOLARIZED, not poison the whole accumulator — one NaN
                    // in Q/U makes Ql/Ul NaN for every later emission on the
                    // ray and blacks the pixel out through the wheel chain.
                    // NaN fails every comparison, so the range test rejects
                    // it; legitimate Stokes components live in [-1, 1].
                    if (fabs(st_v.x) < 4.0f && fabs(st_v.y) < 4.0f) {
                        Q_accum += trans * chroma * (dI * st_v.x);
                        U_accum += trans * chroma * (dI * st_v.y);
                    }
                }

                // Emission-weighted redshift for the diagnostic lens.
                g_weight += dI * trans;
                g_accum  += ts.g * dI * trans;
                if (hit_order < 0) { hit_order = crossings; fate = 3; }

                if (A_inv > 0.0f) trans *= exp(-A_inv * dlam * sys.torus_density);
            }
        }
#if BH_TELEMETRY
        if (dbg_stage == 0.0f && !all_is_finite3(col_accum)) dbg_stage = 2.0f;
#endif

        // ----- Thin-disk surface intersection (optically thick). -----
        if (just_crossed && sys.disk_model == DISK_THIN) {
            float f     = clamp(prev_cos / (prev_cos - cos_th), 0.0f, 1.0f);
            float r_at  = mix(prev_r,  s.r,  f);
            float ph_at = mix(prev_ph, s.ph, f);
            if (r_at > r_in && r_at < r_out && sys.disk_density > 0.0f) {
                float g_here;
                float3 emis = disk_surface_emission(r_at, kerr, sys, r_in, r_out, D_obs, g_here);
                // Higher-order images (n >= 1) are physically demagnified; the
                // boost slider amplifies them for visibility (0 = physical).
                int order = crossings - 1;
                if (order >= 1 && sys.photon_ring_boost > 0.0f)
                    emis *= (1.0f + sys.photon_ring_boost);
                // Emission-side polarization: the reference rides the same
                // geodesic, so comparing the emitted E-vector (toroidal-B
                // synchrotron) with w's local spatial part at the hit state
                // gives the on-screen angle directly. The hit state is the
                // post-step state (within one step's θ-motion of the exact
                // crossing); the frame error is far below one pixel's ray
                // separation except deep inside the photon ring, where the
                // transported angle itself swings by ~180°/pixel anyway.
                if (pol_on) {
                    float sin_th_h = sqrt(max(1.0f - cos_th * cos_th, 1e-12f));
                    KNMetric g_h = kn_metric(s.r, cos_th, max(sin_th_h, 1e-4f),
                                             kerr.a, kerr.a2, kerr.Q2);
                    GeoState d_h = kerr_rhs(s, kerr);
                    float3 n_h = tangent_local(d_h, g_h);
                    float2 st = pol_stokes(n_h, zamo_decompose(w_pol, g_h).yzw);
                    // NaN sentry (same contract and same magnitude-test
                    // rationale as the torus site): a non-finite Stokes pair
                    // degrades this event to unpolarized instead of poisoning
                    // the accumulators — one NaN here blacks the whole pixel
                    // out through the wheel's pf/chi chain.
                    if (fabs(st.x) < 4.0f && fabs(st.y) < 4.0f) {
                        Q_accum += trans * emis * st.x;
                        U_accum += trans * emis * st.y;
                    }
                }
                col_accum += trans * emis;
                trans = 0.0f;
                hit_order = order;
                hit_g = g_here;
                fate = 3;
                (void)ph_at;
                break;   // optically thick — nothing shines through the disk
            }
        }

#if BH_TELEMETRY
        if (dbg_stage == 0.0f && !all_is_finite3(col_accum)) dbg_stage = 2.5f;  // post-disk-block
#endif

        // ----- Near-BH glow + ergosphere shimmer (decorative, faint). -----
        // Volumetric terms are weighted by the affine step so brightness is a
        // function of PATH LENGTH, not local step density — the adaptive
        // controller takes many tiny steps exactly where photons whirl, which
        // would otherwise overbrighten those rays and change the image
        // whenever the accuracy constant changes. The 0.06 max(r,1) divisor
        // reproduces the historical per-step calibration (old fixed policy
        // dlam = 0.06 r) so no visual retune is needed.
        float vol_w = dlam / (0.06f * max(s.r, 1.0f));
        if (s.r < 5.0f) {
            float glow = 0.0006f / (s.r * s.r);
            col_accum += trans * float3(0.12f, 0.07f, 0.04f) * glow * 30.0f * vol_w;
            trans *= (1.0f - min(glow * vol_w, 0.5f));

            float a_abs = abs(sys.spin);
            if (a_abs > 0.01f) {
                float spin2 = sys.spin * sys.spin;
                float r_E   = 0.5f + 0.5f * sqrt(max(1.0f - spin2 * cos_th * cos_th, 0.0f));
                if (s.r < r_E && s.r > r_horizon) {
                    float ergo_depth = (r_E - s.r) / max(r_E - r_horizon, 1e-6f);
                    float ergo_glow  = ergo_depth * ergo_depth * 0.015f * a_abs;
                    col_accum += trans * float3(0.2f, 0.05f, 0.35f) * ergo_glow * 5.0f * vol_w;
                }
            }
        }

#if BH_TELEMETRY
        if (dbg_stage == 0.0f && !all_is_finite3(col_accum)) dbg_stage = 3.0f;
#endif

        // ----- Polar relativistic jets (decorative). -----
        if (sys.jet_int > 0.0f && s.r > 1.2f && s.r < 25.0f) {
            float cos_axis = abs(cos_th);
            if (cos_axis > 0.92f) {
                float jet_core    = smoothstep(0.92f, 0.98f, cos_axis);
                float jet_falloff = exp(-s.r * 0.15f);
                float sin_th_j = sqrt(max(1.0f - cos_th * cos_th, 0.0f));
                float3 pj = bl_to_cart(s.r, sin_th_j, cos_th, sin(s.ph), cos(s.ph));
                float jet_turb = 0.7f + 0.3f * (float)noise_half(pj * 3.0f + sys.time * 0.5f);
                float jet_density = jet_core * jet_falloff * jet_turb * 0.08f * sys.jet_int;
                half3 jet_col  = mix(half3(0.4h, 0.6h, 1.0h), half3(0.8h, 0.9h, 1.0h), half(jet_core));
                col_accum += trans * float3(jet_col) * 20.0f * jet_density * vol_w;
                trans *= (1.0f - min(jet_density * vol_w, 0.5f));
            }
        }

        if (trans < 0.005f) { fate = 4; break; }   // opaque foreground (jet/glow)

        prev_cos = cos_th;
        prev_r   = s.r;
        prev_ph  = s.ph;

        // Second wind (see kerr_budget above): the budget doubles up to twice,
        // 1200 -> 2400 -> 4800. A ray that crosses both polar walls and its
        // radial turning point can need ~2.5k-4k steps.
        if (i == kerr_budget - 1 && kerr_budget < 4800) kerr_budget *= 2;
    }

    // ----- Background + stars at escape. -----
    // SKY IS RENDERED ONLY FOR RAYS THAT ESCAPED. A budget-exhausted ray
    // (fate 0, now rare after the second wind) has no trustworthy exit
    // direction: reconstructing one from a whirling state is bogus, and the
    // OLD fallback — the undeflected camera direction — was worse, painting
    // sky into the photon-ring region where lensing is strongest. The honest
    // rendering is the MP branch's convention (the "budget-exhausted rays
    // must not render as sky" invariant, now universal): keep the FOREGROUND
    // emission already banked along the path (jets, glow — real light), skip
    // the background. The special lenses classify fate 0 explicitly.
    float3 exit_dir = rd;
    if (ray_escaped) {
        float cos_th = cos(s.th);
        float sin_th = sqrt(max(1.0f - cos_th * cos_th, 1e-9f));
        float sin_ph_e = sin(s.ph), cos_ph_e = cos(s.ph);
        float3 r_hat_e, th_hat_e, ph_hat_e;
        bl_basis(sin_th, cos_th, sin_ph_e, cos_ph_e, r_hat_e, th_hat_e, ph_hat_e);

        // Local static-frame momentum components at the exit point:
        //   p^(r)  = sqrt(g_rr) dr/dl ~ Delta p_r / sqrt(Sigma Delta)
        //   p^(th) = p_th / sqrt(Sigma)
        //   p^(ph) = L / sqrt(g_phph) ~ L / (r sin th)
        float Sigma_e = kerr_Sigma(s.r, cos_th, kerr.a2);
        float Delta_e = max(kerr_Delta(s.r, kerr.a2, kerr.Q2), 1e-6f);
        float n_r_out  = Delta_e * s.pr / sqrt(max(Sigma_e * Delta_e, 1e-9f));
        float n_th_out = s.pth / sqrt(Sigma_e);
        float n_ph_out = kerr.L / max(s.r * sin_th, 1e-3f);
        float norm     = rsqrt(n_r_out * n_r_out + n_th_out * n_th_out + n_ph_out * n_ph_out + 1e-12f);
        exit_dir = (n_r_out * r_hat_e + n_th_out * th_hat_e + n_ph_out * ph_hat_e) * norm;
    }
    // Background applies to every ray that actually reached the sky —
    // including escaped volumetric-hit rays (the torus is optically thin, so
    // the attenuated starfield behind the envelope is physical transport, not
    // a leak). Fate 0 no longer renders sky (see the block header above).
    // The special lenses overwrite col from fate/hit_order/hit_g, so
    // this term never disturbs them.
    if (ray_escaped) {
        float cos_th = cos(s.th);
        float sin_th = sqrt(max(1.0f - cos_th * cos_th, 1e-9f));
        float sin_ph_e = sin(s.ph), cos_ph_e = cos(s.ph);
        float3 bg;
        if (sys.lens_mode == LENS_CHECKER) {
            bg = checker_sky(exit_dir, cam.camForward.xyz);
        } else {
            // Chromatic + bolometric Doppler, split by source: the point
            // stars shift hue as T -> D*T (exact for blackbodies — Wien
            // covariance), the nebula (dust, not thermal) keeps its color
            // and takes only the bolometric factor below.
            half3 neb_part, star_part;
            sampleBackground_parts(exit_dir, sys.time, sys.star_scint,
                                   sys.nebula_int, neb_part, star_part);
            float3 tint = star_doppler_tint(D_obs);
            bg = (float3)neb_part + (float3)star_part * tint;
        }

        // Companion stars: straight-ray sphere intersection from the escape
        // point in world space. Occlusion is inherent (only escaped rays get
        // here) and lensing comes from the geodesic bending before escape.
        // Residual deflection beyond the escape radius is O(2 rs / b) — negligible.
        if (sys.star_bodies != 0 && sys.lens_mode != LENS_CHECKER) {
            float3 p_esc = bl_to_cart(s.r, sin_th, cos_th, sin_ph_e, cos_ph_e) * rs + bhPos;
            float best_t = 1e30f;
            int   best_j = -1;
            for (int j = 0; j < u_obj.count; j++) {
                if (j == u_obj.bh_index) continue;
                float3 oc = objs[j].posRadius.xyz - p_esc;
                float  t  = dot(oc, exit_dir);
                if (t <= 0.0f) continue;
                float d2 = dot(oc, oc) - t * t;
                float R2 = objs[j].posRadius.w * objs[j].posRadius.w;
                if (d2 < R2 && t < best_t) { best_t = t; best_j = j; }
            }
            if (best_j >= 0) {
                float3 oc = objs[best_j].posRadius.xyz - p_esc;
                float d2 = dot(oc, oc) - best_t * best_t;
                float R2 = objs[best_j].posRadius.w * objs[best_j].posRadius.w;
                float limb = sqrt(max(1.0f - d2 / R2, 0.0f));        // limb darkening
                // Same Doppler tint as the point stars: the companion's RGB
                // is not a blackbody, but the hue shift is the right one.
                bg = objs[best_j].color.xyz * (0.6f + 1.4f * limb) * 2.0f
                   * star_doppler_tint(D_obs);
            }
        }
        // Observer Doppler on the sky: I_obs = D^4 I_ZAMO (specific-intensity
        // invariant I_nu/nu^3 integrated over frequency). The PATTERN is
        // already aberrated — the redirected launch direction re-maps
        // screen pixels to sky positions — and the CHROMATIC half now rides
        // the star tint above (T -> D*T, exact blackbody covariance); this
        // factor is the bolometric half. Special lenses overwrite col
        // downstream, so this factor never disturbs them; for a static
        // camera D_obs == 1: tint = (1,1,1) exactly (x/x in IEEE) and
        // x*1.0f is a bit-exact no-op (neutrality).
        float doppler4 = D_obs * D_obs;
        doppler4 *= doppler4;
        bg *= doppler4;
        col_accum += trans * bg;
#if BH_TELEMETRY
        if (dbg_stage == 0.0f && !all_is_finite3(col_accum)) dbg_stage = 5.0f;
#endif
    }

    if (sys.disk_model == DISK_VOLUMETRIC && g_weight > 0.0f) hit_g = g_accum / g_weight;

    // ----- Lens output. -----
    float3 col = col_accum;
    if (sys.lens_mode == LENS_RING_ORDER) {
        // Categorical false color by ray fate / image order (display-linear;
        // post applies gamma only). Precedent: Gralla-Holz-Wald image
        // decomposition, EHT photon-ring papers, Bohn et al. fate maps.
        if      (fate == 1)      col = float3(0.06f, 0.06f, 0.07f);          // captured
        else if (fate == 4)      col = float3(0.35f, 0.42f, 0.55f);          // absorbed (jet/glow)
        else if (fate == 3) {
            float shade = 0.45f + 0.55f * clamp(length(col_accum) * 0.2f, 0.0f, 1.0f);
            if      (hit_order == 0) col = float3(0.90f, 0.62f, 0.08f) * shade; // direct
            else if (hit_order == 1) col = float3(0.10f, 0.75f, 0.85f) * shade; // 1st lensed
            else if (hit_order == 2) col = float3(0.80f, 0.20f, 0.85f) * shade; // 2nd
            else                     col = float3(0.95f, 0.10f, 0.15f) * shade; // >= 3rd
        }
        else                     col = float3(0.02f, 0.03f, 0.10f);          // sky
    } else if (sys.lens_mode == LENS_REDSHIFT) {
        if (fate == 3) {
            // Diverging map centered at g = 1, clamped to [0.4, 1.6].
            float t = (clamp(hit_g, 0.4f, 1.6f) - 0.4f) / 1.2f;
            col = diverging_map(t);
        } else if (fate == 1) col = float3(0.03f);
        else if (fate == 4)   col = float3(0.10f, 0.12f, 0.16f);   // absorbed foreground
        else                  col = float3(0.01f, 0.01f, 0.02f);
    } else if (sys.lens_mode == LENS_TIMEDELAY) {
        // Light-travel-time map: |t| = flight time of the arriving photon
        // along the traced path (geometric + Shapiro delay). The photon-ring
        // echoes appear as nested equal-delay contours ~16 rs apart (the
        // coordinate period of the photon orbit); the shadow interior shows
        // the diverging delay of the frozen star. Log scale: the echo
        // structure lives in the 10-100 rs decade, which an exponential
        // saturation would crush into one hue.
        float delay = max(-s.t, 0.0f);
        float u = log2(1.0f + delay / 2.0f) / log2(65.0f);   // 128 rs -> 1.0
        col = delay_map(u);
        if (fate == 1)      col = float3(1.00f, 0.98f, 0.92f);      // horizon: t -> infinity
        else if (fate == 0) col = float3(0.50f, 0.50f, 0.52f);      // budget exhausted
        else if (fate == 4) col = float3(0.10f, 0.12f, 0.16f);      // absorbed foreground
    } else if (sys.lens_mode == LENS_POLARIZATION) {
        // Linear-polarization wheel. Hue = observed E-vector angle on screen
        // measured from screen-right (the wheel coordinate is chi/pi, the
        // 180°-periodic angle doubled away); value = polarization fraction,
        // so unpolarized light reads as dark regardless of angle. Q/U come
        // from the emission-weighted screen-anchored accumulation: every
        // emission event compared its synchrotron E-direction with the SAME
        // transported reference that started as screen-right at the camera,
        // so no per-image frame reconstruction is needed. The angle uses a
        // luminance weighting (per-channel Q/I ratios disagree where spectra
        // tilt; the dominant channel should own the hue), the fraction stays
        // per-luminance too — this is a diagnostic lens, not a Stokes render.
        float3 lum_w = float3(0.299f, 0.587f, 0.114f);
        float  Il = max(dot(col_accum, lum_w), 1e-9f);
        float  Ql = dot(Q_accum, lum_w) / Il;
        float  Ul = dot(U_accum, lum_w) / Il;
        float  pf = clamp(sqrt(Ql * Ql + Ul * Ul), 0.0f, 1.0f);
        // Degenerate-angle guard, TWO layers. (1) atan2(0,0) is an undefined
        // input, and under MTLMathModeRelaxed the implementation makes no
        // special-case accuracy promises — measured on Apple GPU it returns a
        // value whose downstream cos() triple collapses the wheel to a
        // UNIFORM GRAY for every unpolarized pixel, washing the whole lens
        // out. (2) isnan() cannot be trusted under relaxed math either (the
        // compiler may fold it to false), so the guard is a comparison on the
        // clamped x-argument: max(|Ql|, 1e-30) with the sign of Ql keeps the
        // exact quadrant for every DEFINED (Ql,Ul) and makes the (0,0) case
        // return atan2(0, +1e-30) = 0 — zero measured polarization, any hue
        // equally arbitrary, pinned to screen-right.
        float xq = (Ql >= 0.0f) ? max(Ql, 1e-30f) : min(Ql, -1e-30f);
        float  chi = 0.5f * atan2(Ul, xq);
        float  xw  = fract(0.5f + chi / 3.14159265f);
        float3 wheel = 0.5f + 0.5f * float3(
            cos(6.2831853f * xw),
            cos(6.2831853f * xw - 2.0943951f),
            cos(6.2831853f * xw + 2.0943951f));
        if      (fate == 1) col = float3(0.02f);                 // captured: no light
        else if (fate == 4) col = float3(0.10f, 0.12f, 0.16f);   // absorbed foreground
        else                col = wheel * (0.12f + 0.88f * pf);
    }

#if BH_TELEMETRY
    // BH_FATE_DEBUG=1 diagnostic encoding (host forces replace-mode blending
    // so the encoding is not smeared by temporal accumulation):
    //   R = fate / 4   (0 budget-exhausted, 0.25 captured, 0.5 escaped,
    //                   0.75 disk hit, 1.0 absorbed-in-foreground)
    //   G = col_accum had a non-finite component (the emitter hunt)
    //   B = final col non-finite
    if (sys.debug_fate) {
        col = float3(fate * 0.25f, dbg_stage / 6.0f, all_is_finite3(col) ? 0.0f : 1.0f);
    }
    // BH_FATE_DEBUG=2: R = fate/4 as above, G = dbg_stage/6, B = the ray's
    // MINIMUM r over the whole trace (half-float, exact enough to tell a
    // genuine horizon plunge from a capture test that should not have fired).
    if (sys.debug_fate == 2) {
        col = float3(fate * 0.25f, dbg_n / 4096.0f, dbg_minr);
    }
    // BH_FATE_DEBUG=3: R = |L| / 4, G = QC / 64, B = 8 + 4*p_r0 (launch
    // constants — per-ray launch corruption shows up here directly; the +8
    // offset keeps the encoded value positive through the output clamp).
    if (sys.debug_fate == 3) {
        col = float3(fabs(kerr.L) * 0.25f, kerr.QC / 64.0f, 8.0f + 4.0f * p_r0);
    }
    // BH_FATE_DEBUG=4: R = final r / 64, G = final theta / pi,
    // B = 8 + 4*final p_r — where the trace actually ended.
    if (sys.debug_fate == 4) {
        col = float3(s.r / 64.0f, s.th / 3.14159265f, 8.0f + 4.0f * s.pr);
    }
    // BH_FATE_DEBUG=5/6: state at the first r<10 / r<5 crossing of the trace
    // (R = r/16, G = 8+4*pr, B = 8+4*pth) — locates WHERE the trajectory
    // diverges from the mirror's.
    if (sys.debug_fate == 5) {
        col = float3(dbg_r10 / 16.0f, 8.0f + 4.0f * dbg_pr10, 8.0f + 4.0f * dbg_pth10);
    }
    if (sys.debug_fate == 6) {
        col = float3(dbg_r5 / 16.0f, 8.0f + 4.0f * dbg_pr5, 8.0f + 4.0f * dbg_pth5);
    }
    // BH_FATE_DEBUG=7/8: state after exactly 20 / 60 integrator steps
    // (R = r/32, G = 8+4*pr, B = 8+4*pth) — lambda-anchored divergence
    // localization.
    if (sys.debug_fate == 7) {
        col = float3(dbg_s20 / 32.0f, 8.0f + 4.0f * dbg_p20, 8.0f + 4.0f * dbg_q20);
    }
    if (sys.debug_fate == 8) {
        col = float3(dbg_s60 / 32.0f, 8.0f + 4.0f * dbg_p60, 8.0f + 4.0f * dbg_q60);
    }
    // BH_FATE_DEBUG=9: R = wall-zone steps / 4096, G = total steps / 4096,
    // B = min r — where the step budget actually goes.
    if (sys.debug_fate == 9) {
        col = float3(dbg_nwall / 4096.0f, dbg_n / 4096.0f, dbg_minr);
    }
    // BH_FATE_DEBUG=10: state at step 1199 (R = r/64, G = theta/pi,
    // B = 8+4*p_th) — mid-flight snapshot of budget-starved rays.
    if (sys.debug_fate == 10) {
        col = float3(dbg_s60 / 64.0f, dbg_p60 / 3.14159265f, 8.0f + 4.0f * dbg_q60);
    }
    if (sys.debug_fate == 11) {
        col = float3(dbg_ta / 3.14159265f, dbg_tb / 3.14159265f, 8.0f + 4.0f * dbg_tb);
    }
    if (sys.debug_fate == 12) {
        col = float3(8.0f + 4.0f * dbg_tpb, dbg_ha * 1048576.0f, dbg_hb * 1048576.0f);
    }
    if (sys.debug_fate == 13) {   // 'D': full state after step 1200
        col = dbg_D;
    }
    if (sys.debug_fate == 14) {   // 'E': full state after step 1201
        col = dbg_E;
    }
    if (sys.debug_fate == 15) {   // 'F': full state after step 1202
        col = dbg_F;
    }
    if (sys.debug_fate == 16) {   // 'G': rel, h_scale, dlam after step 1200
        col = dbg_G;
    }
#endif

    // rtTex is RGBA16Float: radiance above 65504 saturates to Inf in the
    // texture write (col itself is finite fp32 here), poisons temporal
    // accumulation and the EXR export, and turns into NaN in ACES (Inf/Inf).
    // Clamp to a finite half value with headroom for blending. Physically
    // inert: ACES is already flat (asymptote ~1.03) at this brightness.
    // Non-finite sentinel, magnitude form (see the polarization renormalization
    // note: under MTLMathModeRelaxed the compiler may fold isnan/isinf to
    // constant false, so the guard must be a comparison NaN cannot pass —
    // NaN fails "<" in both directions, making the negation true).
    float col_max = max(max(fabs(col.x), fabs(col.y)), fabs(col.z));
    if (!(col_max < 60000.0f)) col = float3(0.0f);
    col = clamp(col, 0.0f, 60000.0f);

    return float4(col, 1.0f);
}

kernel void raytrace(texture2d<float, access::write> out [[texture(0)]],
                     texture2d<float, access::read> statsTex [[texture(1)]],
                     texture2d<float, access::read> accumTex [[texture(2)]],
                     constant CameraData& cam [[buffer(0)]],
                     const device SimObject* objs [[buffer(1)]],
                     constant ObjectsUniform& u_obj [[buffer(2)]],
                     constant SystemUniforms& sys [[buffer(3)]],
                     uint2 pix [[thread_position_in_grid]])
{
    uint w = out.get_width();
    if (pix.x >= w || pix.y >= out.get_height()) return;
    float4 ca = shade_pixel(pix, out, statsTex, accumTex, cam, objs, u_obj, sys);
    if (ca.a > 0.0f) out.write(ca, pix);
}

// --- TEMPORAL ACCUMULATION ---
//
// One kernel serves three purposes, selected by sys.accum_alpha (host-set):
//   camera/params changed  -> alpha = 1        (replace: no ghosting)
//   camera static          -> alpha = 1/(N+1)  (progressive supersampling of
//                                               the jittered rays: converges
//                                               to ground truth in ~64 frames)
//   moving + motion blur   -> alpha = 1 - blur (exponential trail, in linear
//                                               HDR so exposure/bloom apply
//                                               uniformly afterwards)
kernel void temporal_accum(texture2d<float, access::read> curTex [[texture(0)]],
                           texture2d<float, access::read> prevTex [[texture(1)]],
                           texture2d<float, access::write> outTex [[texture(2)]],
                           texture2d<float, access::read_write> statsTex [[texture(3)]],
                           constant SystemUniforms& sys [[buffer(0)]],
                           device atomic_uint* activeCount [[buffer(1)]],
                           uint2 pix [[thread_position_in_grid]],
                           uint simd_lane [[thread_index_in_simdgroup]]) {
    uint w = outTex.get_width(); uint h = outTex.get_height();
    if (pix.x >= w || pix.y >= h) return;
    float3 cur  = curTex.read(pix).rgb;
    float3 prev = prevTex.read(pix).rgb;
    // Freshly created private textures have undefined contents; a NaN there
    // would persist forever. Sanitize before blending.
    if (any(isnan(prev)) || any(isinf(prev))) prev = cur;
    // cur can still be non-finite (stale garbage, or a texture stage that was
    // never sanitized): never let it enter the average.
    if (any(isnan(cur)) || any(isinf(cur))) cur = prev;
    if (any(isnan(cur)) || any(isinf(cur))) cur = float3(0.0f);

    if (sys.accum_mode == ACCUM_HOST_ALPHA) {
        outTex.write(float4(clamp(mix(prev, cur, clamp(sys.accum_alpha, 0.0f, 1.0f)),
                                  0.0f, 60000.0f), 1.0f), pix);
        return;
    }

    // First accumulation sample (host sets accum_alpha = 1.0): REPLACE, never
    // blend. statsTex and prevTex are freshly created private textures with
    // undefined contents here — seeding the Welford mean/variance from them
    // poisons the entire export (the NaN sanitize above only catches
    // non-finite garbage, not plausible-looking stale values).
    if (sys.accum_mode == ACCUM_WELFORD && sys.accum_alpha >= 1.0f) {
        statsTex.write(float4(0.0f, 1.0f, 0.0f, 0.0f), pix);
        outTex.write(float4(clamp(cur, 0.0f, 60000.0f), 1.0f), pix);
        return;
    }

    float2 stats = statsTex.read(pix).xy;              // (M2 of luma, N)
    bool converged = (sys.accum_mode == ACCUM_REFINE) &&
                     pixel_converged(stats, luma709(prev), sys.refine_tol);
    // Count pixels still doing work, simd-reduced so each simdgroup issues at
    // most one atomic. The host stops refining once this nears zero, so the
    // pass budget is a ceiling rather than a fixed cost.
    uint active = simd_sum(converged ? 0u : 1u);
    if (simd_lane == 0u && active > 0u)
        atomic_fetch_add_explicit(activeCount, active, memory_order_relaxed);
    if (converged) {
        outTex.write(float4(prev, 1.0f), pix);         // already converged: hold
        return;
    }
    // Welford: numerically stable running mean and M2 in fp32 even at N ~ 1e3.
    float N = stats.y + 1.0f;
    float lp = luma709(prev), lc = luma709(cur);
    float3 mean = (N <= 1.0f) ? cur : prev + (cur - prev) / N;
    float d1 = lc - lp, d2 = lc - luma709(mean);
    float M2 = (N <= 1.0f) ? 0.0f : stats.x + d1 * d2;
    statsTex.write(float4(M2, N, 0.0f, 0.0f), pix);
    outTex.write(float4(clamp(mean, 0.0f, 60000.0f), 1.0f), pix);
}

// --- POST-PROCESSING ---

// Colors authored as display (sRGB) values -> linear, for the extended-linear
// drawable. The compositor applies the transfer function, so everything the
// shader writes must be scene-linear.
static inline float3 srgb_to_linear(float3 c) {
    return select(c / 12.92f, pow((c + 0.055f) / 1.055f, 2.4f), c > 0.04045f);
}

static inline float3 aces_fit(float3 x) {
    const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    return (x * (a * x + b)) / (x * (c * x + d) + e);
}

// EDR tonemap = the SDR look, plus real highlights.
//
// Naively retargeting the curve (H * ACES(x/H)) moves the shoulder out to H
// but drags the midtones down with it — middle gray falls from 0.267 to 0.071
// at H = 16, darkening the whole image. Instead: keep the ACES result
// bit-for-bit below the knee (where essentially the entire image lives), and
// re-expand only the band the SDR curve was crushing into the last few
// percent below reference white. The expansion is driven by the LINEAR
// signal so highlight detail survives instead of flat-clipping, and it grows
// logarithmically, so even a 500x input lands at ~4x white rather than H.
static inline float3 tonemap_edr(float3 x, float H) {
    float3 sdr = saturate(aces_fit(x));
    if (H <= 1.001f) return sdr;                  // SDR display: unchanged
    const float x_knee = 2.0f;                    // linear value where ACES saturates
    float3 over = max(x - x_knee, 0.0f);
    float3 ext  = log2(1.0f + over) * 0.35f;      // gentle above-white lift
    return min(sdr + ext, H);
}

kernel void post_process_suite(texture2d<float, access::read> inTex [[texture(0)]],
                               texture2d<float, access::write> outTex [[texture(1)]],
                               texture2d<float, access::sample> bloomTex [[texture(2)]],
                               constant SystemUniforms& sys [[buffer(0)]],
                               uint2 pix [[thread_position_in_grid]]) {
    uint w = outTex.get_width(); uint h = outTex.get_height();
    if (pix.x >= w || pix.y >= h) return;

    // Diagnostic passthrough: BH_FATE_DEBUG encodes fate/mask into the color
    // itself — any tonemapping would corrupt the readout.
    if (sys.debug_fate) {
        outTex.write(inTex.read(pix), pix);
        return;
    }

    float3 col = inTex.read(pix).rgb;
    float2 uv = (float2(pix) + 0.5f) / float2(w, h);

    // False-color lenses are display-referred: bypass the photographic chain.
    if (sys.lens_mode == LENS_RING_ORDER || sys.lens_mode == LENS_REDSHIFT ||
        sys.lens_mode == LENS_TIMEDELAY || sys.lens_mode == LENS_POLARIZATION) {
        outTex.write(float4(srgb_to_linear(max(col, 0.0f)), 1.0f), pix);
        return;
    }

    // EHT observation lens: telescope-beam-blurred luminance through a radio
    // colormap (the bloom chain carries the beam-convolved image when active).
    if (sys.lens_mode == LENS_EHT) {
        float lum = luma709(bloomTex.sample(sampler(filter::linear), uv).rgb) * sys.exposure;
        float t = lum / (1.0f + lum);          // soft normalize into [0,1)
        outTex.write(float4(srgb_to_linear(hot_map(t * 1.6f)), 1.0f), pix);
        return;
    }

    // Exposure first: everything downstream operates on display-referred light.
    col *= sys.exposure;

    if (sys.enable_bloom != 0) {
        float3 bloom = bloomTex.sample(sampler(filter::linear), uv).rgb;
        col += bloom * 0.6f;                   // extract already applied exposure
    }

    if (sys.flare_int > 0.0f) {
        float flare = 0.0f;
        for (int i=-10; i<=10; i++) {
            uint2 p = uint2(clamp(int(pix.x) + i*4, 0, int(w)-1), pix.y);
            flare += max(0.0f, luma709(inTex.read(p).rgb) * sys.exposure - sys.bloom_threshold);
        }
        col += float3(0.1f, 0.3f, 1.0f) * (flare / 21.0f) * sys.flare_int;
    }

    if (sys.vignette_int > 0.0f) {
        float vignette = 1.0f - 0.4f * sys.vignette_int * dot(uv - 0.5f, uv - 0.5f) * 4.0f;
        col *= max(vignette, 0.0f);
    }

    // ACES filmic tonemap, extended to the display's EDR headroom. On an XDR
    // panel the Doppler-boosted inner limb genuinely emits above reference
    // white instead of being crushed to it.
    col = tonemap_edr(col, sys.edr_headroom);

    // Film grain rides on developed density: after the tonemap, scaled by a
    // photographic sqrt-luminance response (no black-floor lift on empty sky).
    if (sys.film_grain > 0.0f) {
        float g = (hash13(float3(uv * 100.0f, sys.time)) - 0.5f) * sys.film_grain;
        col = max(col + g * sqrt(max(luma709(col), 0.0f)), 0.0f);
    }

    // Scene-linear out: the drawable is extended-linear and the compositor
    // applies the transfer function.
    outTex.write(float4(col, 1.0f), pix);
}

// --- BLOOM / BEAM EXTRACTION ---
//
// Standard mode: threshold on the EXPOSED image (so the slider's meaning does
// not drift with auto-exposure) into a half-res target for the MPS blur.
// EHT lens: plain downsample (no threshold) — the MPS blur then acts as the
// telescope's restoring beam.
kernel void bloom_extract(texture2d<float, access::read> inTex [[texture(0)]],
                          texture2d<float, access::write> outTex [[texture(1)]],
                          constant SystemUniforms& sys [[buffer(0)]],
                          uint2 pix [[thread_position_in_grid]]) {
    uint w = outTex.get_width(); uint h = outTex.get_height();
    if (pix.x >= w || pix.y >= h) return;

    bool eht = (sys.lens_mode == LENS_EHT);
    if (!eht && sys.enable_bloom == 0) { outTex.write(float4(0.0f), pix); return; }

    uint2 src = pix * 2;
    uint sw = inTex.get_width(); uint sh = inTex.get_height();
    float3 c0 = inTex.read(min(src, uint2(sw-1, sh-1))).rgb;
    float3 c1 = inTex.read(min(src + uint2(1,0), uint2(sw-1, sh-1))).rgb;
    float3 c2 = inTex.read(min(src + uint2(0,1), uint2(sw-1, sh-1))).rgb;
    float3 c3 = inTex.read(min(src + uint2(1,1), uint2(sw-1, sh-1))).rgb;
    float3 avg = (c0 + c1 + c2 + c3) * 0.25f;

    if (eht) { outTex.write(float4(avg, 1.0f), pix); return; }

    avg *= sys.exposure;
    // Luminance-relative threshold preserves hue (no per-channel clipping).
    float lum = luma709(avg);
    float over = max(lum - sys.bloom_threshold, 0.0f);
    float3 bloom = (lum > 1e-6f) ? avg * (over / lum) : float3(0.0f);
    outTex.write(float4(bloom, 1.0f), pix);
}

// --- AUTO-EXPOSURE LUMINANCE ANALYSIS ---
//
// Mean of log2 luminance, one sample per 4x4 block, simd-summed so each
// simdgroup issues at most one atomic. Pixels below the floor (empty sky)
// are EXCLUDED from the average — flooring them at 0.001 used to drag the
// mean so low that exposure pegged at its clamp and clipped the disk white.
kernel void luminance_reduce(texture2d<float, access::read> inTex [[texture(0)]],
                             device atomic_uint* lumBuffer [[buffer(0)]],
                             uint2 pix [[thread_position_in_grid]],
                             uint simd_lane [[thread_index_in_simdgroup]]) {
    uint w = inTex.get_width(); uint h = inTex.get_height();
    uint2 src = pix * 4u;

    uint encoded = 0u;
    uint count = 0u;
    if (src.x < w && src.y < h) {
        float lum = luma709(inTex.read(src).rgb);
        if (lum >= 0.001f) {
            float log_lum = log2(lum);
            encoded = uint(clamp((log_lum + 12.0f) * 100.0f, 0.0f, 2400.0f));
            count = 1u;
        }
    }

    uint sum_simd = simd_sum(encoded);
    uint cnt_simd = simd_sum(count);
    if (simd_lane == 0u && cnt_simd > 0u) {
        atomic_fetch_add_explicit(lumBuffer, sum_simd, memory_order_relaxed);
        atomic_fetch_add_explicit(lumBuffer + 1, cnt_simd, memory_order_relaxed);
    }
}

// --- N-BODY PHYSICS ---
//
// Velocity-Verlet (kick-drift-kick) leapfrog with a FIXED physics timestep
// (sys.dt_phys, host-substepped): integration accuracy is independent of
// frame rate, and a stalled frame can no longer kick a star onto an escape
// orbit. Two dispatches per substep because all positions must commit before
// any body evaluates the new acceleration.

static inline float3 nbody_acceleration(uint id, const device SimObject* objects, int count) {
    constexpr float G   = 6.67430e-11f;
    constexpr float eps = 1e9f;
    float3 p = objects[id].posRadius.xyz;
    float3 a = float3(0.0f);
    for (int i = 0; i < count; i++) {
        if (i == (int)id) continue;
        float3 r_v = objects[i].posRadius.xyz - p;
        float r2 = dot(r_v, r_v);
        a += normalize(r_v) * (G * objects[i].mass / (r2 + eps * eps));
    }
    return a;
}

kernel void physics_init_accel(device SimObject* objects [[buffer(0)]],
                                constant ObjectsUniform& u [[buffer(1)]],
                                uint id [[thread_position_in_grid]]) {
    if (id >= (uint)u.count) return;
    if (objects[id].mass > 1e35f) {
        objects[id].acceleration.xyz = float3(0.0f);   // BH stays fixed
        return;
    }
    objects[id].acceleration.xyz = nbody_acceleration(id, objects, u.count);
}

kernel void physics_drift(device SimObject* objects [[buffer(0)]],
                          constant ObjectsUniform& u [[buffer(1)]],
                          constant SystemUniforms& sys [[buffer(2)]],
                          uint id [[thread_position_in_grid]]) {
    if (id >= (uint)u.count || objects[id].mass > 1e35f) return;
    float dt = sys.dt_phys;
    float3 p = objects[id].posRadius.xyz;
    float3 v = objects[id].velocity.xyz;
    float3 a = objects[id].acceleration.xyz;
    objects[id].posRadius.xyz = p + v * dt + 0.5f * a * (dt * dt);
}

kernel void physics_force_kick(device SimObject* objects [[buffer(0)]],
                                constant ObjectsUniform& u [[buffer(1)]],
                                constant SystemUniforms& sys [[buffer(2)]],
                                uint id [[thread_position_in_grid]]) {
    if (id >= (uint)u.count || objects[id].mass > 1e35f) return;
    float dt = sys.dt_phys;
    float3 a_old = objects[id].acceleration.xyz;
    float3 a_new = nbody_acceleration(id, objects, u.count);
    objects[id].velocity.xyz += 0.5f * (a_old + a_new) * dt;
    objects[id].acceleration.xyz = a_new;
}

// --- SPACETIME GRID (embedding diagram) ---

struct VertexOut { float4 position [[position]]; float depth; };
struct VertexIn { float3 position [[attribute(0)]]; };

vertex VertexOut grid_vertex(VertexIn in [[stage_in]], constant GridUniforms& u [[buffer(1)]], const device SimObject* o [[buffer(2)]], constant ObjectsUniform& uo [[buffer(3)]], constant SystemUniforms& sys [[buffer(4)]]) {
    VertexOut out; float3 p = in.position;
    float total_depression = 0.0f;

    // Visual depth parameters — calibrated to grid extent (±200e12)
    const float BH_WELL_DEPTH = 25.0e12f;   // Gentle funnel, ~6% of grid extent
    const float BH_SOFTENING  = 15.0e12f;   // Wide mouth for smooth conical shape
    const float STAR_WELL_DEPTH = 5.0e12f;  // Gentle stellar dimples
    const float GRID_BASELINE = 1.5e12f;    // Grid sits just below BH

    for (int i = 0; i < uo.count; i++) {
        float3 delta = p - o[i].posRadius.xyz;
        float d = length(delta.xz);
        bool is_bh = o[i].mass > 1e35f;

        if (is_bh) {
            total_depression += BH_WELL_DEPTH * BH_SOFTENING / sqrt(d * d + BH_SOFTENING * BH_SOFTENING);
        } else if (o[i].mass > 1e28f) {
            float star_soft = max(o[i].posRadius.w * 3.0f, 5.0e12f);  // floor prevents tubes
            float mass_ratio = o[i].mass / 12.0e30f;
            total_depression += STAR_WELL_DEPTH * mass_ratio * star_soft / sqrt(d * d + star_soft * star_soft);
        }

        // Stylised quadrupole-pattern ripple: decorative sin(kr − ωt)·cos(2φ),
        // NOT a strain solution — amplitude/wavelength chosen for legibility.
        if (sys.gw_amp > 0.0f && o[i].mass > 1e28f) {
            float mass_scale = is_bh ? 1.0f : 0.08f;
            float phase = d * 1e-11f - sys.time * 2.0f;
            float ripple = sin(phase) * (sys.gw_amp * 2e11f * mass_scale) / (1.0f + d * 1e-12f);
            ripple *= cos(2.0f * atan2(delta.z, delta.x));
            p.y += ripple;
        }
    }

    p.y -= total_depression;
    float well_depth = clamp(total_depression / BH_WELL_DEPTH, 0.0f, 1.0f);
    p.y -= GRID_BASELINE;
    out.position = u.viewProj * float4(p, 1.0f);
    out.depth = well_depth;
    return out;
}

fragment float4 grid_fragment(VertexOut in [[stage_in]],
                              texture2d<float, access::sample> sceneTex [[texture(0)]],
                              constant SystemUniforms& sys [[buffer(0)]]) {
    float d = in.depth;  // 0 = flat surface, 1 = deep in gravity well

    // CRITICAL: flat grid lines (d ≈ 0) MUST be fully discarded — alpha
    // stacking of hundreds of near-flat lines otherwise forms an opaque band.
    if (d < 0.008f) discard_fragment();

    // Scene occlusion: hide the grid behind anything bright. The scene texture
    // is pre-exposure HDR, so scale by the live exposure to keep the visible
    // threshold stable across auto-exposure states.
    float2 screen_uv = in.position.xy / float2(sceneTex.get_width(), sceneTex.get_height());
    constexpr sampler s(filter::linear);
    float scene_lum = dot(sceneTex.sample(s, screen_uv).rgb, float3(0.2126f, 0.7152f, 0.0722f));
    if (scene_lum * sys.exposure > 0.05f) discard_fragment();

    float3 col = mix(float3(0.15f, 0.8f, 1.0f),
                     float3(0.5f, 0.2f, 1.0f),
                     smoothstep(0.0f, 0.3f, d));
    col = mix(col,
              float3(1.0f, 0.3f, 0.05f),
              smoothstep(0.3f, 0.75f, d));
    col = srgb_to_linear(col) * (1.5f + d * 1.5f);   // linear target
    float alpha = smoothstep(0.008f, 0.06f, d) * mix(0.5f, 0.9f, d);
    return float4(col, alpha);
}
