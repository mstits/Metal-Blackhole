# Metal Blackhole

Explore how gravity bends light around a rotating, charged black hole or a pair of black holes. Metal Blackhole traces light rays in real time on Apple Silicon. Switch between a thin disk and a plasma torus, then press **L** to see photon rings, redshift, light travel time and polarization.

[Build and run](#building) · [Controls](#controls) · [Capture a frame](docs/QA.md#capture-a-frame) · [Run the tests](#validation) · [Verification history](docs/HANDOFF.md#branch-and-build-verification)

| Thin disk | Volumetric torus | Polarization angle |
| :---: | :---: | :---: |
| ![Bright approaching limb of the thin disk](docs/images/disk-thin.png) | ![Lensed emission from the plasma torus](docs/images/disk-vol.png) | ![Screen-relative polarization angle in false color](docs/images/pol-wheel.png) |

These are 1200 × 800 captures from the Metal renderer with spin 0.9. The first two change the emitting material. The third uses the thin disk and maps polarization angle to hue. Open an image for the full frame.

## Building

Use an Apple Silicon Mac with the Xcode Command Line Tools or Xcode, CMake 3.16 or newer, GLFW 3.3 or newer and GLM. The validation scripts also need Python 3.

From the repository root, install the dependencies with Homebrew and build the Release configuration.

```bash
brew install cmake glfw glm
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/MetalBlackhole
```

The last command opens the interactive window. Drag to orbit, scroll to zoom and press **Esc** to quit. For a [single offscreen capture](docs/QA.md#capture-a-frame), skip the last command.

After editing the shader or its shared header, run `cmake --build build` again. CMake refreshes the shader sources beside the executable. The build tries the macOS SDK first, then the default Metal toolchain. If neither is available, the app compiles the shader at launch. A shader source error still fails the build when the offline compiler is available.

---

## First session

1. Choose **Schwarzschild** and orbit the camera to see how the far side of the disk appears above and below the shadow.
2. Switch to **Kerr**. Use the beaming control to compare the temperature shift with the intensity boost.
3. Press **L** to cycle through the lenses. Try **Image order** before switching to **MP binary**. The preset resets the lens. Press **L** again to see which hole captures each ray.
4. Press **P** for the displayed frame or **E** for the accumulated image before display effects. The console prints the output path. Use a fresh output directory for repeated captures.

## Controls

| Input | Action |
|-------|--------|
| **Left Click + Drag** | Rotate camera orbit |
| **Shift + Left Click + Drag** | Pan camera target |
| **Scroll Wheel** | Zoom in / out |
| **L** | Cycle learning lenses |
| **E** | Save the accumulated frame before display effects as EXR |
| **R** | Reference still: 4K, 256 nominal samples → EXR |
| **3** | 360° panorama: 4096×2048 equirectangular, 128 nominal samples → EXR |
| **P** | Capture screenshot (PPM) |
| **Escape** | Quit |

For scripted camera paths, diagnostic lenses and offscreen captures, see the [command-line guide](docs/QA.md).

---

## Architecture

```mermaid
flowchart TD
    Host["GLFW input, ImGui settings or scripted run"] --> State["Camera, observer and scene uniforms"]
    State --> Trace["Metal raytrace"]
    Trace --> History["Temporal accumulation"]
    History --> EXR["E · Live EXR"]
    History --> Post["Lens, exposure and display effects"]
    Post --> Composite["Optional grid, overlays and controls"]
    Composite --> View["Interactive drawable or hidden target"]
    View --> PPM["P · Display capture"]
    State --> Offline["Separate adaptive still renderer"]
    Offline --> Files["R · Still, 3 · Panorama, or EXR sequence"]
```

The single-hole renderer integrates light paths through Kerr-Newman spacetime. An optional closed-form solver handles eligible thin-disk hits. The static two-hole model uses a separate Majumdar-Papapetrou integrator. Companion stars can move independently of either spacetime.

[Follow one frame through the renderer](docs/ARCHITECTURE.md) · [Inspect the equations](docs/ARCHITECTURE.md#single-hole-integration) · [Review the rendering invariants](RENDERING_INVARIANTS.md)

## Learning mode

| L / ID | Lens | What to look for |
| --- | --- | --- |
| 0 | Standard | Photographic view with exposure, optional bloom and extended dynamic range on supported displays. |
| 1 | Image order | Equatorial crossings distinguish direct and higher-order disk images. In the binary, orange and blue identify capture basins. |
| 2 | Redshift | Compare the observed and emitted frequencies at a disk hit. |
| 3 | Checkerboard | Follow distorted sky patches through the lens. |
| 4 | EHT | A Gaussian beam smooths the image before the radio-style color map. This is a simulated observing mode. |
| 5 | Time delay | Compare coordinate travel times. Bright captured rays and gray unresolved rays have special colors. |
| 6 | Polarization | Hue gives the screen angle modulo 180°. Brightness gives the polarization fraction. |

Use a single hole for disk redshift and polarization. The binary tracer has its own capture, sky and time-delay calculations. Orbit markers, the analytic critical curve, the equatorial ray fan and the grid are explanatory overlays. The critical curve describes a bare shadow, which the luminous disk can obscure.

## Presets

| Preset | Spin (a/M) | Charge (Q/M) | Notes |
|--------|----------|------------|-------|
| **Schwarzschild** | 0.0 | 0.0 | Pure GR baseline |
| **Kerr** | 0.7 | 0.0 | Frame dragging |
| **Extreme Kerr** | 0.998 | 0.0 | Near-maximal spin + jets |
| **Charged (RN)** | 0.0 | 0.5 | Reissner-Nordström (r_ph = 1.411 rs) |
| **Kerr-Newman** | 0.6 | 0.3 | Charged rotating hole with jets |
| **Cinematic** | 0.85 | 0.0 | Enables effects and grid, retains the current spacetime and disk model |
| **EHT M87\* view** | 0.9 | 0.0 | 17° inclination, beam-blurred EHT lens |
| **MP binary** | — | extremal | Two stationary holes with fractal capture basins |
| **Volumetric torus** | 0.9 | 0.0 | Parametric plasma with emission and absorption |
| **Luminet 1979** | 0.0 | 0.0 | Near edge-on classic view |

For a single hole the host limits charge so that `(a/M)² + (Q/M)² ≤ 1`.

---

## Validation

**[2026-12-26 Release results](docs/VALIDATION.md#full-run-2026-12-26)** · 206 physics checks passed across 39 groups, with no failures or skips. All eight scenes matched their saved references exactly.

Build first to include the GPU checks in tests 31 and 42. Without `build/MetalBlackhole`, the suite skips the rendered shadow comparison and the final ray-budget checks.

```bash
python3 tests/validate_physics.py
```

Look for `0 failed` and check the log for skipped tests. For a lower GPU load while working, use `BH_BACKGROUND_QA=1 taskpolicy -b python3 tests/validate_physics.py`.

The [image regression guide](docs/QA.md#compare-rendered-images) covers all eight scenes, how to record trusted references and how to interpret an exact match.

[Browse all 39 test groups](docs/VALIDATION.md) · [Read the verification history](docs/HANDOFF.md) · [Review past failures](MISTAKES.md)

## Performance

The [benchmark script](scripts/benchmark.sh) measures six scenes at 1200 × 800. Run it separately from validation on an idle Mac. The [historical measurements](docs/HANDOFF.md) describe one machine and build. Interactive resolution, display scaling, the chosen tracer and scene complexity affect timing.

## Capture files

The default output directory is `/tmp`. Set `BH_SHOT_DIR` to an existing directory you control. PPM creation fails if its filename exists. EXR output can replace an existing file, including a numbered sequence frame. Both writers reject a symbolic link at the final path component. Equirectangular exports also write a tone-mapped PNG with panorama metadata.

See [capture and export options](docs/QA.md) for filename examples, adaptive sample budgets and troubleshooting.

## Credits

Built by [mstits](https://github.com/mstits).
