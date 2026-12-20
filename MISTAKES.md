# Mistakes

Evidence log, newest first. Each entry records what happened, the root cause,
the consequence and the prevention. The bracketed tag names the root-cause
family.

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
