# Headless rendering and validation

Run these commands from the repository root after the [Release build](../README.md#building). Use `./build/MetalBlackhole` on its own for the interactive viewer.

## Capture a frame

This example renders a thin disk around a spinning black hole. It writes a display image and a scene-linear EXR without opening a visible window.

```bash
shots=$(mktemp -d "$PWD/build/captures.XXXXXX") || exit 1
echo "$shots"
BH_HEADLESS=1 BH_QA=1 BH_BACKGROUND_QA=1 BH_EXR=1 \
  BH_SPIN=0.9 BH_MODEL=0 BH_STAMP=thin BH_SHOT_DIR="$shots" \
  taskpolicy -b ./build/MetalBlackhole
```

Look for `bh_thin_91.ppm` and `bh_thin_91.exr` in the printed directory. The app schedules the capture at frame 90, writes it on the next frame and exits at frame 100. Reusing a name replaces the EXR but leaves an existing PPM untouched. Use the new directory each time to avoid mixing two runs.

- `BH_HEADLESS=1` hides the window and fixes the render target at 1200 × 800 regardless of display scaling. Pair it with QA, sequence or benchmark mode so the process exits automatically.
- `BH_BACKGROUND_QA=1` adds a 100 ms pause per headless QA frame. macOS `taskpolicy -b` lowers the process priority. The renderer still uses the GPU.
- `BH_QA=1` pins simulation time. Slowing the test does not change the simulated camera path.
- Unset presence flags such as `BH_HEADLESS` to disable them. Setting them to `0` still enables them.

## Choose an output

| Action | Source and files |
| --- | --- |
| **P** or QA | The composited output becomes an 8-bit sRGB PPM. Values above display white clip. The console reports the original peak. |
| **E** or QA with `BH_EXR=1` | The live accumulation becomes a ZIP-compressed half-float RGB EXR. This omits post-processing, the grid and UI. Diagnostic lenses can put encoded values in this buffer. |
| **R** or QA with `BH_STILL=1` | A separate adaptive render uses the current projection, 3840 × 2160 by default for perspective and a nominal budget of 256 samples. |
| **3** or QA with `BH_PANO=1` | A 4096 × 2048 equirectangular render uses a nominal budget of 128. Equirectangular EXRs also get a 16-bit PNG with GPano metadata. |
| `BH_SEQ=N` | Each frame uses the still renderer and writes `seq_0001.exr` through frame N. Defaults are 1920 × 1080 and 16 nominal samples. |

```mermaid
flowchart TD
    Pose["Snapshot scene and camera"] --> Base["Jittered rays and running variance"]
    Base --> Budget{"Budget left?"}
    Budget -->|No| Write["Write accumulated EXR"]
    Budget -->|Yes| Refine["Sample unconverged pixels"]
    Refine --> Check{"Early stop reached?"}
    Check -->|Yes| Write
    Check -->|No| Budget
```

The still renderer spends up to `max(16, floor(samples / 2))` passes building a variance estimate. The overall ceiling is three times the nominal budget, including those first passes. Every 16 refinement passes the host stops if the average active fraction drops below 0.15%. The printed nominal count does not describe every pixel. Lowering `BH_REFINE_TOL` from its default of 0.015 asks for tighter convergence.

### Export a short orbit

This small example exports three frames to a fresh directory. Sequence mode overrides QA, advances time by 1/60 second per frame and skips the first live frame to initialize the scene. It does not use the background QA sleep. Large sequences can occupy the GPU for an extended period.

```bash
frames=$(mktemp -d "$PWD/build/orbit.XXXXXX") || exit 1
echo "$frames"
BH_HEADLESS=1 BH_SHOT_DIR="$frames" BH_SEQ=3 BH_SEQ_SPP=8 \
  BH_SEQ_W=512 BH_SEQ_H=288 BH_PATH=1 BH_PATH_PLAY=1 BH_PATH_PERIOD=6 \
  taskpolicy -b ./build/MetalBlackhole
```

The orbit advances azimuth. The dolly approaches 2 Schwarzschild radii. The plunge spirals twice toward 1.15 radii. Orbital observer mode can derive the orbit period from the camera velocity. Spherical exports derive height from half the width. Sequence width and perspective height are limited to 256–3840 pixels, with 1–256 nominal samples and 1–10000 frames.

## Compare rendered images

The scene keys are `disk-thin`, `disk-vol`, `pol-wheel`, `timedelay`, `ringorder`, `mp-binary`, `obs-orbit` and `obs-infall`. The `--only` filter matches substrings. For example, `--only obs-` selects both moving observers. Run it on a trusted build first to record machine-local references. **The following command overwrites references** in the selected directory.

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

[Physics validation](../README.md#validation) checks the numerical model and probes the built renderer. For performance measurements, run `scripts/benchmark.sh` on an idle Mac with other tests stopped. The script sets `BH_BENCH=1` and runs six scenes. The host exits after frame 150. It prints `BENCH` at frame 149 using frames 31–149 (119 samples). Times include CPU encoding through GPU completion. Check for all six lines. Background QA pauses do not apply to benchmarks.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| White window or focus changes during testing | Rebuild the executable and set `BH_HEADLESS=1` alongside `BH_QA=1`. QA alone leaves the window visible. |
| A hidden process keeps running | Headless mode alone has no frame limit. Pair it with QA, sequence or benchmark mode. |
| Old PPM next to a new EXR | Use a fresh directory. PPM uses exclusive creation. Look for write errors in the console. |
| Shader compilation at launch | Check for the staged header and shader beside the binary. Fate probes always need them. See [shader selection](ARCHITECTURE.md#shader-selection). |
| No reference or missing capture | Check the reference directory, scene key, renderer log and write permissions. Use a clean shell without unrelated `BH_*` overrides. |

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

Mode 2 records fate, step count and minimum radius. For single-hole probes, modes 3–9 and A–G expose conserved quantities, step snapshots, wall-zone counts, step scaling and residuals. See the output block in [geodesic.metal](../shaders/geodesic.metal) for the channel encodings. These probes compile the instrumented shader from source.
