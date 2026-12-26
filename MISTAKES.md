# Failure history

Use these incidents alongside the [renderer invariants](RENDERING_INVARIANTS.md) and [verification history](docs/HANDOFF.md). The newest entries appear first.

## Documentation audit [coverage] Counts and output contracts drifted

The highest test ID, 42, was reported as the number of groups. The script skips IDs 28–30. Its log shows 39 groups and 206 passing checks. Count emitted headings separately from assertions. Check for skipped app probes.

The output guide also treated PPM and EXR writes alike. PPM refuses a duplicate name while EXR can replace it. Use a [fresh capture directory](docs/QA.md#capture-a-frame) so a repeated run cannot pair a stale preview with a new EXR.

## b9a3931 [build] A usable Metal compiler was skipped

The SDK-specific probe failed on a Mac where the default toolchain worked. The build selected runtime compilation unnecessarily. Retrying the default invocation produced a library identical to the verified manual build. Test both successful compilation and removal of a stale library when tools are unavailable.

## b678af9 [windowing] Offscreen tests opened blank windows

The app created a visible GLFW window before reading `BH_HEADLESS`. Each test launched a new process and rendered into a private texture, leaving its window blank. Move headless setup ahead of initialization and window creation. During a test, check that the renderer stays inactive and has no visible window. A correct EXR alone cannot prove that.

## 2026-12-19 [identity] Squash merge recorded the wrong author email

- **What happened:** PR 11 merged to main as a6ed203 under the wrong author
  address. The PR commit also carried a wrong one.
- **Root cause:** GitHub picks the author email of a squash merge from the
  account settings, not from local git config. Amending a commit keeps its
  original author.
- **Consequence:** main was rewritten and force-pushed as 6da904f. The code did
  not change. The old commits stay reachable by hash on GitHub for a while.
- **Prevention:** Check `git log --format='%ae'` on the branch before pushing,
  and the account's commit email before a squash merge.

## 2026-12-19 [precision] fp64 tests hid fp32 failures in the Kerr integrator

- **What happened:** PR 11 at f4e181d drew speckles and a dark arc on
  spinning-hole renders while all 201 physics checks passed.
- **Root cause:** Two expressions in shaders/geodesic.metal fail only in fp32.
  The polar-wall root subtracted nearly equal numbers and returned zero. The
  null residual divided by terms that vanish where p_r and p_theta turn
  together. The test mirror runs in fp64, where both look correct.
- **Consequence:** Up to 20,547 of 960,000 rays never resolved in the test
  views, and the a = 0.9 thin disk took 112 ms instead of 14 ms. The docs
  recorded the symptom as an accepted limitation. Nothing reached main.
- **Prevention:** Check any new shader expression with every operation rounded
  to fp32, and count the app's unresolved rays before accepting them (TEST 42).

## 2026-12-19 [gate] Checks reported success without testing the claim

- **What happened:** scripts/regress.sh exited 0 when every scene failed to
  render, and counted a missing reference as a pass. The telemetry macro was
  set in src/main.mm but never read by the shader, while the docs claimed a 12%
  saving from it.
- **Root cause:** Neither was tried against a case that should fail or change.
- **Consequence:** "8/8 byte-exact" was quoted as a regression result when it
  only showed the render was repeatable, so the visible defects went unnoticed.
- **Prevention:** Before relying on a gate or a switch, run it once on input
  that must fail, and compare renders with main as well as with themselves.
