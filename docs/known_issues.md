# Known Issues

Tracked limitations and defects. Each entry lists its **impact** and **how to
reproduce**. Update the status when an issue is fixed or re-scoped.

Commands assume the project venv: `.venv/bin/python` (plain `python3` lacks the
test/plot dependencies; `/usr/bin/pytest` is Python 2 and will not run).

---

## 1. Stale test: `test_results_errors_2d_structure`

**Status:** FIXED.

The test expected a keypoint-keyed `errors_2D_px`
(`set(aio.KEYPOINTS_2D) | {"mean"}`), but `main.results_block` had been
refactored to a variant-keyed structure
(`{"reference", "computed", "noisy"}`, see `main.py:700`) and the test was never
updated.

**Fix:** the assertion now checks the variant-keyed structure — `reference ==
"GT"`, the per-keypoint + `mean` breakdown under `computed`, and `noisy is None`
for a GT solve.

**How to reproduce (now passes):**
```bash
.venv/bin/python -m pytest unitests/test_solve.py::test_results_errors_2d_structure -q
```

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

**Status:** FIXED.

`trajectory_filter.stabilize_rotations_from_docs` returns `None` when no frame
carries a `Gimbal_pose`, so `filter_scenario` falls back to camera-frame
filtering. `use_stabilizer_filter` could be on with no effect and no warning.

**Fix:** `Filter All` and `Solve Full` now detect "toggle on but no
`Gimbal_pose` in the scenario" and append a status note —
`stabilizer ON but no Gimbal_pose in scenario — filtered in camera frame` —
to the result summary and the status line.

**How to reproduce (now warns):** load a scenario folder without a
`*_gimbal_pose.json`, enable the toggle in Set Algo Params, run Filter All; the
status line shows the note. Regression tests:
```bash
.venv/bin/python -m pytest \
  unitests/test_trajectory_filter.py::test_filter_all_warns_when_stabilizer_on_without_gimbal_pose \
  unitests/test_trajectory_filter.py::test_filter_all_no_stabilizer_warning_without_toggle -q
```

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

---

## 8. Temporal outlier detection broke `Solve Full == Solve by Frame + …`

**Status:** FIXED.

The real-time `Solve Full` (`online_pipeline.OnlineTracker`) ran causal temporal
outlier detection and dropped the flagged keypoints, but the batch `Solve by
Frame` cleared `Temporal_outliers_2D` and never ran the detector. So with
`temporal_outliers` on, the two paths solved the outlier frames differently,
violating the pipeline identity `Solve Full == Solve by Frame + Fix Flip + Rigid
Refit + Filter All`. A parameter sweep measured up to ~0.21 m (Computed) /
~0.91 m (Filtered) divergence on the outlier frames; every other parameter axis
already matched to 0.

Two related detection bugs shared the same root (stale per-doc flags on reused
in-memory docs): a `Solve Full` with detection **off** did not clear flags left
by a prior **on** run (so it kept dropping), and the report's temporal-vs-single
branch keyed on the field's *presence* rather than a non-empty value.

**Fix:**
- `GUI.viewer._on_solve_by_frame` now runs `temporal_outliers.detect_in_docs`
  (causal over the ordered docs — equivalent to the tracker's inline per-frame
  detection) when `temporal_outliers` is on, else clears the field.
- `online_pipeline.OnlineTracker.push` always writes `Temporal_outliers_2D`
  (empty when off), so a detection-off run is authoritative.
- `GUI.viewer._outlier_report_lines` selects the temporal report branch on a
  *non-empty* flag, so the single-frame `outlier_mode` results show when
  multi-frame detection is off.

**How to reproduce (now 0.0):**
```bash
.venv/bin/python -m pytest unitests/test_online_pipeline.py::test_online_matches_batch_algo_params -q
```
Covers base / temporal / outlier_robust / outlier_drop / stabilizer /
temporal+stab / clean_input — all match frame-for-frame.

---

## 9. Stale tests: scenario-results baseline curve "always drawn"

**Status:** FIXED.

`test_trajectory_filter.test_scenario_results_curves_follow_grid` and
`test_scenario_plots_share_the_variant_colours` asserted the
`Noisy_GT → GT (baseline)` curve is always present. The product was changed so
the baseline follows its own Noisy_GT grid row (gated by
`AircraftViewer._variant_curve_visible("Noisy_GT")`, as
`test_viewer_scenario_results.test_noisy_baseline_curve_toggles_with_grid_row`
already asserts). The two tests encoded the old contract and failed standalone.

**Fix:** both tests now show the Noisy_GT grid row before asserting the baseline
(and keep it on while toggling the Computed/Filt rows, verifying the baseline is
independent of those rows).

**How to reproduce (now passes):**
```bash
.venv/bin/python -m pytest \
  unitests/test_trajectory_filter.py::test_scenario_results_curves_follow_grid \
  unitests/test_trajectory_filter.py::test_scenario_plots_share_the_variant_colours -q
```
