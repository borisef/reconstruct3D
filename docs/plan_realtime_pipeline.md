# Plan — real-time (single-pass) Solve Full

## Goal
Convert the GUI **Solve Full** from four full scenario passes (Solve by Frame →
Fix Flip → Rigid Refit → Filter All) into one causal, frame-by-frame loop that
mimics a live tracker: at frame *i* it runs solve → fix flip → rigid refit →
filter using only frames ≤ *i*, carrying history/state forward.

## Scope (confirmed with the user)
- **Full parity** across every filter option (kalman+poly, so3+euler,
  isotropic+los, all `geometry_mode`, all `unusable_policy`, partial channels,
  fill/reproject).
- **Keep the four batch buttons** (Solve by Frame / Fix Flip / Rigid Refit /
  Filter All) unchanged; only Solve Full becomes single-pass.
- **Match the batch pipeline frame-for-frame** (within numerical tolerance) and
  add a regression test proving it.

## Why parity is achievable
Every stage is already causal:
- `main.solve_document(doc)` — per-frame.
- `flip_fix.fix_frame(doc)` — strictly per-frame.
- `rigid_refit`: `causal_geometry` uses only frames ≤ i (median over a trailing
  window of the **solver's** points); `refit_frame(doc, geom)` is per-frame.
- `trajectory_filter`: the forward Kalman, trailing-window poly, hold and
  expanding-median estimators all use only frames ≤ i.

So a single forward loop produces the same per-frame result as the four passes.

### Critical ordering detail
Batch `refit_scenario` computes `causal_geometry` over the whole list **before**
refitting any frame, so geometry inputs are the pure solver points for every
frame. Online, frame *j < i* has already been refit (its `Computed` overwritten,
and `solved_points` returns that refit for non-switched frames). Therefore the
tracker must **snapshot each frame's solver geometry right after solve** (before
flip/refit) and build the running window from those snapshots — reproducing
`causal_geometry`'s inputs exactly.

## Design

### New module `online_pipeline.py`
- **Kalman steppers** (reuse `trajectory_filter._ca_block`, `_kf_update` for the
  exact arithmetic):
  - `_CAStepper(m, q, p0)` — streaming constant-acceleration KF (m=3 full-cov
    position, or m=1 scalar). Mirrors `_ca_kalman`'s loop body.
  - `_SO3Stepper(q, p0)` — streaming SO(3) KF. Mirrors `_so3_kalman`.
- **Windowed / holding / median** estimators are recomputed per frame on a
  trailing buffer using the *same inner math* as `_poly_fill` / `_so3_poly` /
  `_interp_fill` / `_expanding_median` (cheap: O(window) or O(k)), guaranteeing
  parity without touching the batch module. Euler path keeps an incremental
  unwrap to match `np.unwrap`.
- `OnlineFilter(params, track_wing)` — holds one estimator per channel group
  (position / rotation / three geometry channels) plus the all-measured
  fallback estimators used for the causal warm-up fill; `.step(meas, t_i, dt)`
  returns the `Filtered` block for the frame, reproducing
  `filter_scenario`'s position/rotation/geometry/policy/warm-up/reproject logic.
- `_RunningGeometry(history_frames, min_usable)` — streaming form of
  `rigid_refit.causal_geometry` (same bisect sliding-window median over solver
  snapshots); `.push(points, usable, accepted)` then `.value()` per frame.
- `OnlineTracker(algo_params, weight_params, filter_params)`:
  - `.push(doc)` per frame: `solve_document` → snapshot solver geometry →
    `fix_frame` → geom = running geometry → `refit_frame` → `OnlineFilter.step`
    → writes `Computed` + `Filtered` on the doc; returns a per-frame summary.
  - `.run(docs, progress)` loops frames in order and returns aggregate counts
    (solved / switched / refit / filtered / predicted) for the status line.

### GUI wiring (`GUI/viewer.py`)
- `_on_solve_full` builds an `OnlineTracker` from `self.algo_params`,
  `self.weight_params`, `self.filter_params` and calls `.run(docs, progress)` in
  one pass, then sets the same scenario flags the batch handlers set
  (`flip_fix_run`, `rigid_refit_run`, `filtered=True`) so Save All / navigation
  still work. Status line summarises the single pass.
- The four individual buttons keep calling the batch functions.

### Regression test (`unitests/test_online_pipeline.py`)
Run the batch 4-pass pipeline and the online single-pass on the same TEST4
window across several configs (kalman/poly, so3/euler, isotropic/los,
constant/filter/per_frame geometry, downweight/exclude/ignore). Assert the
per-frame `Computed` keypoints and `Filtered` pose/keypoints match within a
tight tolerance.

## Verification
- `./.venv/bin/python -m pytest unitests/ -q` (existing 590 + the new
  regression test).
- Headless TEST4 run of the online tracker vs the batch pipeline on a 120-frame
  window: confirm identical accepted/switched/refit counts and matching errors.

## Out of scope
- No change to the batch estimator math in `trajectory_filter.py` (kept intact
  so its 31 tests stay green; online reuses its primitives).
