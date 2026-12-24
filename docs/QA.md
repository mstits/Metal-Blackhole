# Headless rendering and validation

Run these commands from the repository root after the [Release build](../README.md#building). Use `./build/MetalBlackhole` on its own for the interactive viewer.

## Capture a frame

This example renders a thin disk around a spinning black hole. It writes a display image and a scene-linear EXR without opening a visible window.

```bash
mkdir -p build/captures
BH_HEADLESS=1 BH_QA=1 BH_BACKGROUND_QA=1 BH_EXR=1 \
  BH_SPIN=0.9 BH_MODEL=0 BH_STAMP=thin BH_SHOT_DIR="$PWD/build/captures" \
  taskpolicy -b ./build/MetalBlackhole
```

Look for `bh_thin_91.ppm` and `bh_thin_91.exr` in `build/captures/`. The app schedules the capture at frame 90, writes it on the next frame and exits at frame 100. Reusing the same stamp and directory replaces the previous capture.

- `BH_HEADLESS=1` hides the window and fixes the render target at 1200 × 800 regardless of display scaling. Pair it with QA, sequence or benchmark mode so the process exits automatically.
- `BH_BACKGROUND_QA=1` adds a 100 ms pause per headless QA frame. macOS `taskpolicy -b` lowers the process priority. The renderer still uses the GPU.
- `BH_QA=1` pins simulation time. Slowing the test does not change the simulated camera path.
- Unset presence flags such as `BH_HEADLESS` to disable them. Setting them to `0` still enables them.

## Compare rendered images

The suite covers the thin disk, volumetric torus, polarization, time delay, ring order, binary, orbiting observer and infalling observer. Run it on a trusted build first to record machine-local references. **The following command overwrites references** in the selected directory.

```bash
BH_BACKGROUND_QA=1 taskpolicy -b scripts/regress.sh --update
```

Rebuild the revision you want to check, then run either a single scene or the full suite.

```bash
BH_BACKGROUND_QA=1 taskpolicy -b scripts/regress.sh --only disk-thin
BH_BACKGROUND_QA=1 taskpolicy -b scripts/regress.sh
```

The default reference directory is `regress_ref/`, which Git ignores. Set `BH_REGRESS_REF` to the same alternate directory for both commands if needed. The script compares decoded RGB samples at zero tolerance. Each 1200 × 800 image contains 2,880,000 samples. A full match ends with `regress: 8 passed, 0 failed`.

A recording compared with the same build demonstrates repeatability. To detect a change between revisions, keep the previous trusted recording. If a scene differs, check its name, maximum absolute difference and differing sample count before replacing any references. A missing capture, failed process or missing reference also fails the run.

## Physics and timing

[Physics validation](../README.md#validation) checks the numerical model and probes the built renderer. For performance measurements, run `scripts/benchmark.sh` on an idle Mac with other tests stopped. Each scene runs 150 frames, discards 30 warmup frames and prints a `BENCH` line. Background QA pauses do not apply to benchmarks.

## Environment variables

### Camera and scene

| Variable | Effect |
| --- | --- |
| `BH_ELEV`, `BH_AZIM`, `BH_RADIUS` | Camera angles in radians and radius in Schwarzschild radii, clamped to 1.05–2000 for the radius. |
| `BH_SPIN`, `BH_CHARGE` | Set spin and charge. The renderer enforces a² + Q² ≤ 1. |
| `BH_BINARY`, `BH_M2` | Set binary separation and secondary mass parameter. Setting the separation selects the binary scene. |
| `BH_MODEL`, `BH_ROUT` | Select thin disk (0) or volumetric torus (1) and set the outer disk radius. |
| `BH_ALPHA`, `BH_ABSORB`, `BH_JETS`, `BH_NODISK` | Adjust the torus spectral index and absorption, enable jets or hide the disk for shadow tests. |
| `BH_OBSMODE`, `BH_OBSBETA` | Static (0), circular orbit (1), radial infall (2) or outflow (3). Radial modes use speed in units of c, clamped to 0–0.99. Orbit speed follows the circular orbit solution except in the binary scene, which uses the supplied speed for azimuthal drift. |
| `BH_PATH`, `BH_PATH_PLAY`, `BH_PATH_PERIOD` | Select orbit (1), dolly in (2) or plunge (3), enable playback and set the period in seconds. |

### Rendering and export

| Variable | Effect |
| --- | --- |
| `BH_LENS` | Standard (0), ring order (1), redshift (2), checkerboard (3), EHT (4), time delay (5) or polarization (6). |
| `BH_BEAMING`, `BH_NOEDR` | Full boost (0), color shift only (1) or neither (2). Set `BH_NOEDR` to disable extended dynamic range. |
| `BH_OVERLAYS` | Combine markers (`m`), critical curve (`c`), geodesic fan (`f`) and grid (`g`). |
| `BH_ANALYTIC`, `BH_POL` | Request the closed-form solver or polarization transport. Polarization requires RK4 and is implicit in lens 6. |
| `BH_PROJ` | Perspective (0), equirectangular (1) or Mollweide (2). |
| `BH_FATE_FRAME`, `BH_STAMP`, `BH_SHOT_DIR` | Schedule capture at frame 1–99, choose a filename stem and set an existing output directory. |
| `BH_EXR`, `BH_PANO`, `BH_PANO_W` | Save the accumulated EXR or request a 2:1 panorama with a chosen width. |
| `BH_STILL`, `BH_STILL_W`, `BH_STILL_H`, `BH_REFINE_TOL` | Request a still, set dimensions and control the refinement tolerance (0.0001–0.5). |
| `BH_SEQ`, `BH_SEQ_SPP`, `BH_SEQ_W`, `BH_SEQ_H` | Export numbered `seq_%04d.exr` frames with a chosen sample count and dimensions. Sequence mode overrides QA. |

### Ray diagnostics

`BH_FATE_DEBUG=1` disables the UI and encodes ray outcomes in RGB. Red gives the fate code divided by four. Values 0, 0.25, 0.5, 0.75 and 1 mean budget exhausted, captured, escaped, disk hit and absorbed, respectively. Green records the first non-finite stage divided by six for Kerr or whirl crossings divided by eight for the binary. Blue flags a non-finite final state.

Mode 2 records fate, step count and minimum radius. Modes 3–9 and A–G expose conserved quantities, step snapshots, wall-zone counts, step scaling and residuals. See the output block in [geodesic.metal](../shaders/geodesic.metal) for the channel encodings. These probes compile the instrumented shader from source.
