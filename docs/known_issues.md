# Known Issues

Tracked limitations and defects. Each entry lists its **impact** and **how to
reproduce**. Update the status when an issue is fixed or re-scoped.

Commands assume the project venv: `.venv/bin/python` (plain `python3` lacks the
test/plot dependencies; `/usr/bin/pytest` is Python 2 and will not run).

---

## 1. Stale test: `test_results_errors_2d_structure`

**Status:** open — pre-existing, unrelated to the stabilizer work.

The test expects a keypoint-keyed `errors_2D_px`
(`set(aio.KEYPOINTS_2D) | {"mean"}`), but `main.results_block` has since been
refactored to a variant-keyed structure
(`{"reference", "computed", "noisy"}`, see `main.py:665`). The test was never
updated.

**Impact:** the full unit suite reports `1 failed, 610 passed`, so CI is red and
the real signal (everything else green) is easy to miss. No runtime effect.

**How to reproduce:**
```bash
.venv/bin/python -m pytest unitests/test_solve.py::test_results_errors_2d_structure -q
```
Fails with `assert {'computed','noisy','reference'} == {'mean','p1_tail',...}`.
Confirmed to fail on a clean `HEAD` as well (`git stash` or inspect
`git show HEAD:main.py` around `results_block` — identical structure).

**Fix options:** update the assertion to the current variant-keyed structure, or
assert on `reprojection_errors_px(doc, "GT")`'s keys instead.

---

## 2. Stabilizer filter not wired into the real-time pipeline (Solve Full)

**Status:** FIXED.

`Solve Full` runs `online_pipeline.OnlineTracker` (the single-pass real-time
pipeline), which mirrored the filter independently and had no stabilization or
gimbal awareness. So on a re-pointing / lock-delta camera the manual
Solve-by-Frame → Fix Flip → Rigid Refit → Filter All sequence stabilized
correctly, but `Solve Full` filtered in the moving camera frame and came out
worse — the two paths disagreed.

**Fix:** `OnlineTracker` now reads `use_stabilizer_filter`, builds the per-frame
camera→world rotation from each frame's `Gimbal_pose`
(`reconstruction_utils.stabilizer_rotation`), and `OnlineFilter.step` rotates the
measurement into / the result out of the stabilized frame — the same math as
`trajectory_filter.filter_scenario`.

**How to reproduce (now passes):** solve + flip + refit + `filter_scenario(...,
stabilize_rotations=...)` versus `OnlineTracker(... use_stabilizer_filter=True)`
on `inputs/TEST4_with_delta` match frame-for-frame (filtered `xyz`/`ypr` differ
by 0.0). Regression test:
```bash
.venv/bin/python -m pytest unitests/test_stabilizer_filter.py::test_solve_full_matches_batch_stabilized -q
```

---

## 3. Metadata velocity is in the center-tracking frame, not the actual pointing

**Status:** open — latent; negligible for current datasets.

`velocity_wrt_camera` is expressed in the ideal (aircraft-centered) camera
orientation, not the actual delta-offset orientation the keypoints are imaged
in. The solver uses this velocity direction as the body-axis constraint, so a
large pointing offset makes the velocity and the keypoint rays inconsistent.

**Impact:** a bias in the single-frame solve that grows with the lock delta's
angular size. For `TEST4_with_delta` the deltas are sub-metre at ~6 km
(≈1e-4 rad), so the effect is negligible; a large or constant delta would make
it significant. (Note the dataset also carries `velocity_wrt_camera_rotating`,
which is a *different* vector — do not assume the two are interchangeable.)

**How to reproduce:**
```bash
.venv/bin/python -c "import json; m=json.load(open('inputs/TEST4_with_delta/TEST4_metadata.json'))['metadata'][0]; \
print(m['velocity_wrt_camera']); print(m['velocity_wrt_camera_rotating'])"
```
`velocity_wrt_camera` ≈ the no-delta TEST4 value (center-tracking frame);
`velocity_wrt_camera_rotating` differs. For a synthetic large constant delta the
solved body axis drifts from the keypoints.

**Fix (if needed):** rotate `V` into the actual camera frame (via the gimbal
pose) before `solve_joint`.

---

## 4. Stabilizer is orientation-only and assumes a stationary camera

**Status:** by design — documented limitation.

`reconstruction_utils.stabilizer_rotation` returns a rotation only; the constant
camera world-position is dropped because it does not affect smoothing. This is
correct only while the gimbal station is fixed (the case the data models:
battery at a constant North/East/Altitude).

**Impact:** on a moving camera platform the position track would not be
stabilized correctly (orientation still would). No effect on fixed-station data.

**How to reproduce:** conceptual — there is no moving-camera dataset in the repo.
A dataset whose `*_battery.json` position varies per frame would expose it.

**Fix (if needed):** also apply the per-frame camera world-position when mapping
to/from the stabilized frame.

---

## 5. Enabling the stabilizer silently no-ops without a gimbal pose

**Status:** open — minor UX.

`trajectory_filter.stabilize_rotations_from_docs` returns `None` when no frame
carries a `Gimbal_pose`, so `filter_scenario` falls back to camera-frame
filtering. `use_stabilizer_filter` can be on with no effect and no warning.

**Impact:** a user ticks "Use Stabilizer Filter" on a scenario that has no
`*_gimbal_pose.json` and sees unchanged (unstabilized) results with no
indication why.

**How to reproduce:** load a scenario folder without a `*_gimbal_pose.json`,
enable the toggle in Set Algo Params, run Filter All — output is identical to
the toggle off, with no message.

**Fix:** surface a status/log note when the toggle is on but no gimbal pose is
available.

---

## 6. Stabilizer roll term unvalidated against data

**Status:** open — low risk.

The camera→world convention (`stabilizer_rotation`) is validated end-to-end
against ground truth to ~1e-4 m, but every frame of `TEST4` / `TEST4_with_delta`
has gimbal `roll = 0`, so the roll-about-boresight term is exercised only by the
formula, never by data.

**Impact:** a gimbal with non-zero roll could reveal a sign/convention error in
the roll term that the current datasets cannot catch.

**How to reproduce:**
```bash
.venv/bin/python -c "import json,numpy as np; \
g=json.load(open('inputs/TEST4_with_delta/TEST4_gimbal_pose.json'))['gimbal_poses']; \
print('roll unique:', np.unique([x['roll'] for x in g]))"   # -> [0]
```

**Fix:** validate against a dataset (or synthetic case) with non-zero gimbal
roll; the generator convention is in
`/home/borisef/projects/ABT_RoutesGui/atraf/atraf_utils.py` (`_camera_basis`).

---

## 7. Camera↔world rotation is not recoverable from the keypoints alone

**Status:** by design — analysis gotcha, not a code defect.

The four aircraft keypoints are coplanar (body + wings lie in one plane), so a
rigid fit between `coords_wrt_camera` and `coords_wrt_world` is degenerate: the
rotation about the in-plane axis is unconstrained and the implied camera
position swings by hundreds to ~1500 m across frames.

**Impact:** any attempt to derive the gimbal pose (or validate the stabilizer)
by Kabsch/SVD on the keypoints gives garbage. Use the gimbal angles with the
documented ENU convention instead.

**How to reproduce:** run Kabsch per frame on the four keypoints of
`inputs/TEST4_with_delta` (`coords_wrt_camera` → `coords_wrt_world`): the
residual is ~0 but the smallest singular value is 0 and the recovered camera
position is non-constant.
