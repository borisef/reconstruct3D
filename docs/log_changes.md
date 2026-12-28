# Change log

Implementation of the paper **"3D-2D analysis of aircraft"** (single-image 3D
reconstruction of an aircraft modeled as a 4-keypoint cross).

## 2026-12-28 — Save Replay: camera pyramid turns with the optical axis

### Cause
- In the replay the camera pyramid looked static while the optical-axis segment
  moved. The pyramid pointed along the true boresight `R @ +z`, which misses
  the GT centre by only ~0.003° (TEST6 median; max 0.013°), so it simply
  followed the GT centre. The axis ends at that miss enlarged ×200 about the GT
  centre (`aircraft_scale`), i.e. it carries the visible lock-deltas. TEST6
  frame-to-frame turn: pyramid 0.09° vs axis 0.93° (median), up to 3° apart.

### Method
- `scenario_to_replay.build_world_replay` poses the pyramid with
  `_align_rotation(boresight, hit_vis - cam_pos) @ R`. This is the smallest
  rotation putting its axis on the drawn optical axis, and it keeps the
  gimbal's roll about that axis.

### Results
- TEST6 Save Replay: pyramid vs axis direction ≤ 2e-6°; both turn a median
  0.93°/frame (max 4.8°). Apex still fixed at the battery position.
- Tests: `unitests/test_scenario_to_replay.py` (`_align_rotation`, pyramid
  along the drawn axis, gimbal roll kept).

## 2026-12-28 — Scenario results: robust Y-scale (3D error panel was a flat line)

### Cause
- *View: Scenario results* autoscaled every panel to its min/max. The Kalman
  filter's start-up transient (frames 1–8: the constant-acceleration model's
  rate/acceleration states start at zero, `trajectory_filter._ca_kalman`) puts
  a few Filtered spikes far above the bulk, so the whole 3D error panel
  collapsed into one horizontal line. TEST4 (user settings): Computed 3D error
  ≤ 0.41 m, Filtered transient up to 2.68 m; 2D error panel likewise
  (≤ 3.4 px vs a 24.3 px transient; TEST5/TEST6: 61.7 px).
- The drag-zoom Y fit ignored the Filtered curve (and used the Computed curve
  even when hidden).

### Method
- New `AircraftViewer._scn_fit_ylim` sets each of the four panels' Y-range
  from the curves actually shown (Noisy / Computed / Filtered). Values above
  `SCN_YCLIP_RATIO` (3) × the `SCN_YCLIP_PCT` (99th) percentile are left out
  of the range and drawn as ▲ markers on the top edge in the series' colour,
  with a "▲ N off-scale (max …)" note. With no such spike the range covers
  every value as before. The same fit runs inside a drag-zoom window, where a
  short window around a spike keeps the spike in range.
- The filter transient itself is unchanged (display only).

### Results
- TEST4 3D panel: Y 0–0.73 m (was 0–2.8 m), 7 transient points off-scale;
  2D panel: 0–8.1 px, 6 off-scale. TEST6 3D: 0–0.86 m, 3 off-scale. Body-angle
  and roll panels are unchanged (no spikes ≥ 3× their 99th percentile).
  Zooming onto frames 0–40 shows the full 2.68 m transient.
- Tests: `unitests/test_viewer_scenario_results.py` (robust Y-scale section).

## 2026-12-28 — Scenario replay export (world-frame, for replayScenario)

### Cause
- No way to *watch* a scenario play out in 3D: how the aircraft flies its
  trajectory while the fixed ground camera gimbals to track it, and how the
  reconstruction compares to ground truth over time. The prototype match was also
  only ever a text tally.

### Method
- New standalone converter `scenario_to_replay.py` + a **Save Replay** button
  (`GUI.viewer._on_save_scenario_to_replay`) that export the pair of CSVs the
  companion `replayScenario` (Rerun) project animates. Save Replay writes a
  **world-frame** scene to `outputs/scene4replay/`:
  - the aircraft moves along its world trajectory (`<prefix>_coords_wrt_world.json`);
  - the camera is fixed at the battery position and only **rotates with the
    gimbal** — its world pose per frame is recovered by a rigid fit
    (`rigid_fit`, Kabsch) of the GT keypoints (viewer frame) onto their world
    coordinates (camera translation came out constant ≈ battery to <1 m);
  - the **optical axis** follows the camera's true boresight (`R @ +z`), which
    carries the noisy lock-deltas, rather than snapping to the GT centre;
  - GT, 3D solution and prototype are enlarged for visibility about a **common
    centre (the GT centre)** so the GT-vs-solution difference (dominated by the
    along-line-of-sight range error) is preserved and varies per frame, matching
    the *View: 3D results* comparison;
  - the solution/prototype skeletons get a **synthetic vertical stabilizer** along
    their own reconstructed "up" axis, so a flipped (upside-down) solve is legible;
  - a matched prototype is drawn as its **3D mesh** (`Aircraft_Mesh` from the
    model JSON, posed onto the solution via `similarity_fit`), skipped on
    `UNKNOWN` frames; skeleton fallback when a model has no mesh.
  - Frames are kept in full up to `REPLAY_MAX_FRAMES` (4000) and strided down only
    above that (`_replay_stride`).
- `GUI.viewer._load_prototypes` now also records each prototype's model `path`
  (so the mesh can be located); `_build_scenario_output` (Save All) additionally
  records a `prototype_match` block.
- `replayScenario` gained a per-pose `polyline` primitive (wireframe from explicit
  world-space vertices) to carry the deforming skeletons.

### Results
- `outputs/scene4replay/` renders in Rerun as the scenario playing out: fixed
  gimballing camera, aircraft on its real trajectory, GT vs solution (with fins),
  and the prototype mesh when matched. New `unitests/test_scenario_to_replay.py`
  (18 tests) covers the fits, rotation vector, synthetic fin (incl. flip), the
  world builder (fixed camera / moving aircraft / boresight / fin / mesh), the
  camera-frame `convert`, the viewer helpers and an end-to-end Save Replay on a
  TEST5 slice. `replayScenario` adds polyline/mesh scene-builder tests.

## 2026-12-21 — Temporal-outlier correctness, pipeline identity, known-issue cleanup

### Cause
- On `TEST4_with_delta` the report was identical with and without multi-frame
  outlier detection. Three independent bugs: (a) `OnlineTracker.push` only wrote
  `Temporal_outliers_2D` when the detector was on, so a detection-**off** run on
  reused in-memory docs kept the stale flags from a prior on-run and still dropped
  those keypoints; (b) the outlier report chose the temporal-vs-single branch on
  the field's *presence*, which — after (a)'s fix always writes the field — always
  took the temporal branch and hid the single-frame `outlier_mode` results (off vs
  robust looked identical); (c) `Solve by Frame` cleared the flags and never ran
  the detector, so with `temporal_outliers` on it diverged from `Solve Full`,
  breaking `Solve Full == Solve by Frame + Fix Flip + Rigid Refit + Filter All`
  (up to ~0.21 m Computed / ~0.91 m Filtered on outlier frames; every other
  parameter axis already matched to 0).

### Method
- `online_pipeline.OnlineTracker.push` now always writes `Temporal_outliers_2D`
  (empty list when detection is off) — the run is authoritative.
- `GUI.viewer._on_solve_by_frame` runs `temporal_outliers.detect_in_docs` up front
  when `temporal_outliers` is on (causal over the ordered docs — equivalent to the
  tracker's inline per-frame detection), else clears the field.
- `GUI.viewer._outlier_report_lines` picks the temporal branch on a *non-empty*
  flag, so the single-frame `outlier_mode` detection shows when multi-frame is off.

### Results
- Report now responds to both toggles; the pipeline identity holds for **every**
  parameter combination. New `test_online_matches_batch_algo_params` (base /
  temporal / outlier_robust / outlier_drop / stabilizer / temporal+stab /
  clean_input) matches frame-for-frame; `test_online_run_with_detection_off_clears_stale_flags`
  locks in the stale-flag fix; `test_outlier_report_falls_back_to_single_frame_when_temporal_empty`
  locks in the report branch.

### Also — AlgoParams audit + stale/known-issue cleanup
- Audited every Set-Algo-Params control end-to-end: all are consumed; none is
  globally dead, but many are scoped (joint-constrained-only; `f_scale` inert when
  `loss=linear`; `outlier_sigma` inert when `outlier_mode=off`; temporal/stabilizer
  are Solve-Full-only). No code change — findings only.
- `known_issues.md` #1 (stale `test_results_errors_2d_structure`) FIXED — test now
  asserts the variant-keyed `errors_2D_px` (`reference`/`computed`/`noisy`).
- `known_issues.md` #5 (stabilizer silently no-ops without a `Gimbal_pose`) FIXED —
  `Filter All` and `Solve Full` append `stabilizer ON but no Gimbal_pose …` to the
  summary/status; new tests.
- `known_issues.md` #9 (new) — the Scenario-results baseline curve becoming grid-row
  gated (logged 2026-12-16 "Also") left two `test_trajectory_filter` tests asserting
  the old always-drawn behaviour; both now show the Noisy_GT row first. FIXED.
- Full unit suite green (658 passed, 0 failed; was 3 pre-existing failures).

## 2026-12-16 — Stabilizer filter for a re-pointing (lock-delta) camera

### Cause
- When the gimbal does not keep the target centred but tracks `centre + lock_delta`
  (per-frame offset; may be random, a constant bias, or a slow drift — assume
  nothing), the camera frame re-points every frame. The single-frame solve is
  unaffected (the bearing is an unknown of the fit), but the trajectory filter
  smooths in the camera frame, so a world-smooth track becomes jittery / a
  world-constant bias becomes a drift. A non-zero-mean offset cannot be averaged
  out; it must be removed with the known gimbal pose.
- `TEST4_with_delta` exposed it: filtering made things worse, and Solve Full
  (online pipeline) disagreed with the manual Solve-by-Frame → Fix Flip → Refit →
  Filter sequence.

### Method
- `reconstruction_utils.stabilizer_rotation(az, alt, roll)` builds the per-frame
  camera→world rotation `M = [r̂ û f̂]·diag(1,-1,1)` (world ENU; the data
  generator's camera basis, Y-flipped to this viewer's Y-down frame — a proper
  rotation). Convention reverse-engineered from
  `/home/borisef/projects/ABT_RoutesGui/atraf/atraf_utils.py` and validated against
  ground truth to ~1e-4 m.
- `trajectory_filter.filter_scenario(..., stabilize_rotations=...)` filters in the
  stabilized frame (measurement rotated in by `M`, LOS covariance follows) and maps
  the result back by `Mᵀ`, so the `Filtered` block stays in the camera frame.
  Default `None` → camera-frame filtering, byte-for-byte unchanged.
  `stabilize_rotations_from_docs(docs)` builds the list from each doc's `Gimbal_pose`.
- `GUI/viewer.py`: `load_scenario` reads `*_gimbal_pose.json`; `scenario_doc`
  attaches `doc["Gimbal_pose"]`; new AlgoParams toggle `use_stabilizer_filter`
  (checkbox in Set Algo Params, default off) wired through `_on_filter_all`.
- `online_pipeline.py`: `OnlineTracker` / `OnlineFilter` apply the same per-frame
  `M`, so Solve Full stabilizes identically to the batch Filter All.
- `main.py`: `use_stabilizer_filter` added to `DEFAULT_ALGO_PARAMS` (bool).

### Results
- `TEST4_with_delta`: filtered keypoint error 1.04 m → 0.66 m (−37%). Delta-free
  `TEST4`: unchanged (sub-mm) on or off — stabilize/un-stabilize is a near-identity
  round trip when the gimbal already tracks the centre.
- Solve Full == manual four-step sequence, frame for frame (filtered xyz/ypr diff
  0.0 over 140 frames of `TEST4_with_delta`).
- Tests: new `unitests/test_stabilizer_filter.py` (convention vs GT,
  identity==camera-frame, the re-pointing win, Solve-Full-vs-batch parity, the
  GUI rotation builder); existing filter/online suites still pass.
- Docs: Part IV subsection "Stabilizer Filter — a re-pointing (lock-delta) camera"
  in `docs/3D-2D_analysis_of_aircraft.md`; `docs/known_issues.md` issue #2 marked
  fixed.

### Also
- `GUI/viewer.py`: the Scenario-results upper panel's "Noisy_GT → GT (baseline)"
  curve is now gated by the N_GT grid row (it was always-on and untoggleable);
  zoom autoscale uses only the visible 2D series.

## 2026-12-16 — Solve Full becomes a single causal (real-time) pass

### Cause
- Solve Full swept the scenario four times (Solve by Frame, Fix Flip, Rigid
  Refit, Filter All). The algorithms are all causal (frame i uses only frames
  <= i), so the four sweeps can be fused into one forward loop that mimics a
  live tracker, processing each frame as it "arrives".

### Method
- New module `online_pipeline.py`:
  - `OnlineTracker.push(doc)` runs solve -> fix flip -> rigid refit -> filter on
    one frame, carrying the history forward: a running rigid-size window
    (`_RunningGeometry`, the streaming form of `rigid_refit.causal_geometry`)
    and a streaming trajectory filter (`OnlineFilter`). It snapshots each
    frame's SOLVER geometry right after the solve, before Fix Flip / Rigid Refit
    overwrite Computed, so the size window sees the same inputs the batch
    `causal_geometry` does.
  - The filter is streamed with the SAME math as `trajectory_filter`: Kalman
    steppers reuse its `_ca_block` / `_kf_update`; the poly / hold / median /
    SO(3) / euler estimators mirror its inner computations. Full parity across
    every option (kalman/poly, so3/euler, isotropic/los, all geometry_mode,
    all unusable_policy, partial channels, fill/reproject).
  - Reuses the per-frame primitives unchanged: `main.solve_document`,
    `flip_fix.fix_frame`, `rigid_refit.refit_frame`.
- `GUI/viewer.py`: `_on_solve_full` now runs `OnlineTracker` in one pass (status
  line "solve full (real-time): …") and records the same `flip_fix_run` /
  `rigid_refit_run` / `filtered` scenario state for Save All. The four
  individual step buttons are unchanged (batch, for inspecting one step).

### Results
- New `unitests/test_online_pipeline.py`: the online pass matches the batch
  four-pass pipeline frame for frame (Computed bit-for-bit, Filtered within
  1e-6) across 11 filter configurations; a prefix-stability test confirms a
  frame's result does not change when later frames are appended (causal).
- `test_trajectory_filter.py` Solve Full tests updated for the single-pass
  behaviour (it no longer delegates to the four handlers; the
  press-Solve-Full-equals-pressing-the-four-buttons snapshot test is kept as the
  regression guarantee).
- TEST4, 1000 frames, joint constrained: one pass in ~24 s (~24 ms/frame,
  dominated by the solver), 1000 solved, 9 flips switched, 1000 refit, 996
  filtered + 4 predicted. Full suite: 603 passed (1 pre-existing unrelated
  failure, `test_results_errors_2d_structure`).

### Save All completeness
- `_build_scenario_output` (Save All) now also writes `computed_weights` -- the
  per-frame confidence weights that fed a weighted "joint constrained" solve
  (omitted when weighting is disabled, i.e. all weights 1). With this, one saved
  JSON holds everything a re-run or an error analysis needs: the GT inputs
  (camera / camera_view / coords_wrt_camera / metadata), the exact noisy inputs
  used (noisy_camera_view / noisy_metadata) and their `noise_params`
  (seed + sigmas), every parameter set (algorithm / weight / filter, plus the
  flip_fix / rigid_refit run params), `frame_times_s`, the code version
  (`software`) and source (`scenario_source`), and all outputs (computed_* ,
  filtered_*, computed_rejection, computed_weights, flip_fix, rigid_refit).
- Tests: Save All saves per-frame weights when weighting is on and omits them
  when off; a completeness test guards that every params/inputs/outputs section
  is present after a full solve.

## 2026-12-15 — GUI: Solve Full runs the whole scenario pipeline

### Cause
- A scenario took four clicks, in a fixed order: Solve All, Fix Flip,
  Rigid Refit, Filter All.
- The name "Solve All" no longer said what the button does: it solves each
  frame on its own, as the first of the four steps.

### Method
- `GUI/viewer.py`:
  - "Solve All" is renamed "Solve by Frame" (`_btn_solve_by_frame`,
    `_on_solve_by_frame`). Its label is no longer bold.
  - New bold "Solve Full" button (`_on_solve_full`). It runs Solve by Frame →
    Fix Flip → Rigid Refit → Filter All with the current parameters, the same
    code the four buttons run.
  - Each step handler now returns a short summary, or None when it did not
    run (no scenario, nothing solved, an exception).
  - Solve Full stops at the first None and keeps that step's message in the
    status line. Otherwise the status line reads
    `[solve full: solved n/n; flip fix: k/n switched; rigid refit: n frames;
    filtered n/n, m predicted]`.
- Row 2 of the scenario buttons, with a small gap between groups:
  - Solve Full | Solve by Frame, Fix Flip, Rigid Refit, Filter All | Save All
  - Buttons are 0.044 wide with 0.012 group gaps. Row 2 therefore ends at
    x = 0.319, clear of the roll panel's y-label.
- Prompts and placeholders now name Solve Full / Solve by Frame.

### Results
- New tests:
  - Solve Full runs the four steps in order;
  - it stops at the first failed step;
  - it needs a loaded scenario;
  - its output is identical to pressing the four buttons one at a time;
  - the button labels and bold weights;
  - the row layout, including that every label fits inside its button.
- TEST4 frames 4840–4959 with Solve Full: solved 120/120, flip fix 2/120
  switched, rigid refit 120 frames, filtered 120/120. Frame 4904 shows
  "FLIP FIXED — RIGID REFIT".

## 2026-12-15 — GUI: one colour per variant, scenario buttons in two rows

### Cause
- Scenario results: the filtered roll line was drawn in the roll colour
  (brown), not cyan as in the other panels.
- The Computed line had a different colour in each panel: blue (2D),
  purple (3D), green (body angle), brown (roll).
- The 2D / 3D results connectors from GT to Computed were grey.
- Row 1 mixed loading, the pipeline and Save All. Row 2 held only the frame
  navigation.

### Method
- `GUI/viewer.py` has one colour per variant, used by every plot:
  - Noisy_GT orange (`SCN_NOISY`)
  - Computed blue (`SCN_COMPUTED`)
  - Filtered dashed cyan (`SCN_FILTERED`)
  - GT dark grey (`SCN_GT`)
- `SCN_3D`, `SCN_BODYANG` and `SCN_ROLL` are removed.
- `_plot_filtered_series` no longer takes a colour.
- Scenario results:
  - every panel's legend reads "Computed → GT" / "Filtered → GT";
  - the y-axis label names the quantity.
- The 2D and 3D results connectors use the Computed / Filtered colours.
- The scenario buttons are in two rows, with a wider gap between groups:
  1. Load Scenario | `<<` Prev Next `>>` Play
  2. Solve All, Fix Flip, Rigid Refit, Filter All | Save All
- The Fix Flip banner suffix is now " (fin fit)", so the banner fits with
  "RIGID REFIT".

### Results
- New test `test_scenario_plots_share_the_variant_colours`.
- Updated tests:
  - `test_viewer_scenario_rows_order_and_labels`
  - `test_scenario_results_curves_follow_grid`

## 2026-12-15 — Fix Flip: free-span fin fit for collapsed-span frames

### Cause
- TEST4 frame 4904 (1-based) of the 3.375 px / 3° run still showed the tail
  fin pointing down after Fix Flip (frame 4901 too).
- The wings point almost along the line of sight (knife-edge). The solve
  collapsed the 20 m span to 3.5 m: accepted, with L2_UNOBSERVABLE /
  ROLL_UNOBSERVABLE soft reasons, and 85–100° off.
- At that held size the four keypoints allow one pose: the mirror seed
  converges back to it. Fix Flip had no branch to switch to and only
  reported a `fin_conflict`; Rigid Refit fixed the frame later.

### Method
- New fallback in `flip_fix.fix_frame` (`FLIP_PARAMS["fin_fit"]`, on by
  default). It runs when every held-size branch's fin points against the
  observed fin and the solver flagged the span as unmeasured
  (`usable.L2` False, `span_unmeasured`).
- `fin_fit` refits that frame alone:
  - free variables: the rotation, the bearing and L2 (log-bounded by
    L2_min/max, plausible_L_min/max and ratio_max);
  - held: L1 and alpha;
  - an extra residual: the fin angle, weighted like a keypoint of the fin's
    length;
  - 8 roll seeds about the body axis; the lowest chi2 wins.
- It is taken (branch `"fin_fit"`) when its fin agrees (cos > 0, beating
  the best branch by `fin_min_cos_gap`) and its chi2 passes the frame's
  threshold. The frame keeps the solver's Rejection, with no un-rejection.
- A frame whose span was measured never gets a fin fit: a fin against a
  well-observed pose is more likely mislabelled. Those frames are still
  reported in `fin_conflict_idx`.
- Outputs:
  - `Flip_fix` gains `fin_fit` (L2, chi2, dof, threshold, fin_cos, used) and
    `chi2_fin_fit`;
  - the summary gains `n_fin_fit` / `fin_fit_idx`; Save All gains
    `flip_fix.fin_fit_ids`;
  - the GUI status and the banner name fin-fit frames.

### Results (TEST4 replay of the reported run, 7121 frames)

| | `fin_fit` off | `fin_fit` on |
|---|---|---|
| Fix Flip fin conflicts | 4901, 4904 | none (fin fit) |
| Frames 4901 / 4904 after Fix Flip | 84.5 / 99.9° | 31.1 / 31.4° (L2 ≈ 5.0 m) |
| Accepted frames > 90° after Fix Flip | 1 | 0 |
| Frames 4901 / 4904 after Rigid Refit | 1.3 / 2.0° (fin switch) | 1.3 / 2.0° (local refit) |
| Filtered rotation error p50 / p99 / max | 1.12 / 2.87 / 4.5° | identical |

- Fix Flip's own result for these frames now has the fin pointing the
  observed way. The correct roll still needs the rigid span (Rigid Refit):
  the image fin fixes the sign of the up-vector, not the roll angle.

## 2026-12-15 — No future frames: per-frame Fix Flip, causal filter

Rule: no stage may use a future frame, and Fix Flip may use only the frame
itself.

### What was not causal
- Fix Flip:
  - its branch fits held one geometry, the median over the whole scenario;
  - its temporal fallback (a Viterbi over the chain) used past and future
    frames;
  - rejected frames were decided against their accepted neighbours on both
    sides.
- `trajectory_filter.frame_times`: one bad timestamp anywhere switched the
  whole scenario to the dt grid.
- `trajectory_filter._tracks_wing_center`: a majority vote over all frames'
  `Range_reference`.
- The filter's geometry "never observable" fallbacks, chosen by looking at
  the whole scenario.

### Method
- **Fix Flip is strictly per frame** (`flip_fix.fix_frame`):
  - the branch fits hold the frame's own solved size (`frame_geometry`);
  - decision order: the frame's fin; else, for a nose against V, the
    velocity (head/tail turn); else **undecided**, meaning the solve is kept
    and no block is written (`undecided_idx`);
  - removed: `scenario_geometry`, `select_branches`, the Viterbi, the
    passengers, and the `times` argument;
  - a frame's result never depends on any other frame (tested).
- Un-rejection by Fix Flip is limited to `FIX_FLIP_CURABLE`
  (BODY_AXIS_FLIPPED, FIT_INCONSISTENT). With an unchanged size it cannot
  cure the size reasons (BOUND_ACTIVE, L2_RANGE_NOT_MET, NONPHYSICAL). Rigid
  Refit, which brings the causal size, still cures those (`FLIP_CURABLE`).
- **Rigid Refit picks the branch by the fin**:
  - When a frame has a usable fin, the rigid fit's mirror (and head/tail
    turn) is fitted as well, and the fin chooses (`refit_frame`).
  - Why it is needed: a knife-edge frame solved with a collapsed span (~3 m)
    has no distinct mirror at its own size. Fix Flip can only report it in
    `fin_conflict_idx`. With the rigid span, the mirror exists.
  - New outputs: `Rigid_refit.branch` / `fin_cos`; summary
    `fin_switched_idx`; Save All `fin_switched_ids`; and a status note.
  - It still uses only past sizes and the frame's own fin.
- **Causal filter**:
  - `frame_times`: each frame uses its own stamp when it is later than the
    previous frame's time; otherwise it steps by dt.
  - The tracked point is the first frame's `Range_reference`.
  - Missing geometry under a non-ignore policy is filled from the estimate
    over all frames measured so far.
- GUI:
  - Fix Flip status: "flip fix (per frame): … decided by the fin, V by the
    velocity, U undecided".
  - The Save All `flip_fix` block drops `geometry` and `frame_times_s`; each
    frame keeps its own `geometry`.

### Results
- TEST4, 3.375 px / 3° run (`outputs/TEST4_scenario_test_filter.json`), Fix
  Flip → Rigid Refit (all history) → Filter All:
  - Fix Flip: all 7121 frames decided by the fin; 52 switched (19 of them
    rejected); 3 un-rejected; fin conflicts at frames 4901 and 4904.
  - Rigid Refit: the fin switches those 2 frames; 110/110 rejected frames
    accepted.
  - Filtered rotation error p50 / p99 / max: 1.09 / 2.88 / 4.5°, no frame
    above 10°. Frames 3078 / 4902 / 6721: 0.6 / 0.3 / 0.9°. This is the same
    as the earlier, partly non-causal pipeline.
  - Without the refit's fin choice, frames 4901 and 4904 refit inverted, and
    the filtered max is 85°.
- TEST4, 2D noise only, 0.75 / 1.5 / 4 px: inverted accepted+rejected frames
  go from 6+2 / 9+3 / 23+14 after the solve to 0 after Fix Flip.

## 2026-12-15 — Rigid Refit: fixed-size pose refit (`rigid_refit.py`)

### Cause
- On TEST4 (3.375 px 2D, 3° velocity noise, seed 0), frames 3078, 4902 and
  6721 (1-based) filter 20–34° off. They are **not** flips: their fin agrees.
- They are knife-edge views (view angle 83–90°, wing ≈ 80 px), where the free
  solve trades span for roll (`L2_UNOBSERVABLE`). The solver returns
  L2 = 6.0 / 3.6 / 5.5 m (true 20 m) with roll errors of 26 / 79 / 51°, and
  the frame is still **accepted**.
- The filter takes that rotation as a measurement (std 15° under
  `ROLL_UNOBSERVABLE`; no outlier gate), and the constant-acceleration model
  carries the error over about 10 frames. The filtered keypoints use the
  constant 20 m span, so the wrong roll reprojects 40–60 px off. The solver's
  short wing had hidden this.

### Method
- Rigid Refit is a separate step: Solve All → Fix Flip → **Rigid Refit** →
  Filter All. It has its own "Rigid Refit" button, left of Filter All.
- Geometry is **causal** (`rigid_refit.causal_geometry`). For each of L1, L2
  and alpha, frame i uses the median of the solver's own values over the
  solver-accepted frames among the last N frames up to i.
  - N is `refit_history_frames` in Set Filter Params; 0 (the default) means
    all frames so far.
  - Only values flagged usable count, and only once the window holds at
    least `REFIT_PARAMS["min_usable"]` (10, capped at N) of them.
  - Otherwise the last such estimate is held. Before there is one, the median
    of all the window's values (usable or not) is used.
  - So a lone usable outlier cannot override a median of many. On TEST4 the
    first usable span (24.0 m) appears at frame 487, after 486 frames with
    no usable span.
  - Frames before any accepted frame are left unchanged (`n_no_geometry`).
  - Final TEST4 estimate: 10.04 / 20.01 m / 0.101.
- The refit uses no future frame. Fix Flip, which runs before it, is still
  offline (its geometry and temporal fallback use the whole scenario).
- Every frame with a solution, accepted and rejected, gets a pose-only fit
  (`flip_fix.pose_fit`) seeded from its current pose. The fit becomes its
  Computed 3D/2D/Results.
- The previous pose is kept in `doc["Rigid_refit"]["prev_P"]`.
- The fit is local, so a flipped pose stays flipped: run Fix Flip first.
- A rejected frame is **accepted** when the refit cures it: every hard reason
  is in `FLIP_CURABLE` and `flip_fix.unreject_check` passes. The cleared
  reasons go to `rigid_refit_cleared`, and L1/L2/alpha become unusable.
  Controlled by `REFIT_PARAMS["unreject"]`.
- Accepted frames keep their Rejection unchanged (also making rotation usable
  tested slightly worse).
- Idempotent: each run first undoes the previous one. Fix Flip also undoes it,
  and a re-solve clears the block.
- GUI:
  - status: history window, frames refit, rejected / now accepted,
    rotated >10°, final geometry;
  - banner: "RIGID REFIT (was rejected: …)";
  - results view: a "Cleared … (rigid refit)" line;
  - Save All: a `rigid_refit` block (ids, params incl. `history_frames`,
    `final_geometry`, per-frame data incl. each frame's `geometry`,
    `pre_refit_coord_wrt_camera`).
- CLI: `main_compare_filters.py --rigid-refit [--refit-history N]`.

### Results (TEST4 replay of the saved run, after Fix Flip)

| | before | after Rigid Refit |
|---|---|---|
| computed rotation error p99 / max (accepted) | 9.2 / 79.0° | 4.7 / 8.1° |
| filtered rotation error p99 / max | 11.3 / 50.7° | 2.9 / 4.5° |
| filtered frames > 20° | 23 | 0 |
| frames 3078 / 4902 / 6721 filtered | 19.9 / 33.7 / 31.2° | 0.6 / 0.3 / 0.9° |
| rejected frames | 94 | 0 (all `BOUND_ACTIVE`, some `L2_RANGE_NOT_MET`) |

The "after" column is causal, N = 0. It is identical to an offline run that
uses one scenario median for every frame.

History window N (min_usable 10). Filtered rotation error; L2 = |estimated
span − 20 m|:

| N | L2 p99 / max | filtered p50 / p99 / max | 3078 / 4902 / 6721 |
|---|---|---|---|
| 0 (all) | 0.49 / 1.22 m | 1.09 / 2.88 / 4.5° | 0.6 / 0.3 / 0.9° |
| 1000 | 0.49 / 1.22 m | 1.10 / 2.90 / 4.5° | 0.6 / 0.3 / 0.9° |
| 300 | 0.81 / 1.46 m | 1.11 / 2.87 / 4.5° | 0.6 / 0.3 / 0.9° |
| 100 | 0.81 / 1.66 m | 1.12 / 2.87 / 4.5° | 0.6 / 0.2 / 0.9° |
| 30 | 1.02 / 1.85 m | 1.14 / 2.91 / 4.5° | 0.7 / 0.2 / 1.4° |
| 10 | 1.49 / 3.17 m | 1.21 / 2.97 / 4.5° | 0.7 / 0.5 / 1.2° |
| 0 with min_usable 1 | 0.56 / 4.02 m | 1.09 / 2.93 / 7.4° | 0.6 / 0.3 / 0.9° |

- Tried and rejected as alternatives: a χ² innovation gate in the Kalman
  filter (0.999 never triggers; 0.99 fixes only 4902) and roll-only noise
  inflation (no gain).
- Runtime: about 9 s for 7121 frames.
- Tests: `unitests/test_rigid_refit.py`.

## 2026-12-15 — FixFlip: multi-frame flip correction (`flip_fix.py`)

### Cause
- On TEST4 the "weird" filtered frames come from 17 accepted frames that are
  solved on the **inverted branch**, with a rotation error of 145–171°. All of
  them are knife-edge views flagged `ROLL_UNOBSERVABLE`.
- At these views the inverted branch fits the noisy keypoints *better* than the
  GT pose. No per-frame rule on the 4 keypoints alone can choose correctly,
  including the old upright mirror. The observed fin can (see below).

### Method
- FixFlip is a separate, offline step that runs after Solve All and before
  Filter All.
- Fixed scenario geometry: the medians of L1, L2 and alpha over the usable
  frames.
- Per frame, two pose-only fits with that geometry:
  - "keep" is seeded from the solved rotation.
  - "alt" is seeded from its rigid upright mirror. It is kept only if it lands
    more than 30° from both the solved and the keep rotation.
- A Viterbi pass over time selects the branch. Its cost is the data χ² plus the
  squared angular step divided by (σ_rot² + (rate·dt)²), with
  `FLIP_PARAMS = {sigma_rot_deg: 10, max_rate_deg_s: 30, min_branch_sep_deg: 30}`.
  There is no upright prior, so genuinely inverted flight stays inverted.
- Hard-rejected frames that have a solution are corrected as **passengers**
  (added after the 0.75 px TEST4 run below):
  - each run of rejected frames between two accepted frames gets its own
    small Viterbi pass, anchored on the neighbours' chosen attitudes, so a
    rejected (possibly garbage) frame never changes an accepted decision;
  - they keep their Rejection verdict, so Filter All still ignores them.
- A third seed, **head_tail** (180° about the wing axis), is added when the
  solved body axis points against the velocity. These are the
  `BODY_AXIS_FLIPPED` nose-/tail-on frames that the roll mirror cannot reach.
- Switched frames get the chosen pose through `main.store_computed`, which
  rewrites Computed 3D/2D and Results. The original solution is kept in
  `doc["Flip_fix"]`, a block of `switched`, `branch`
  (solved/mirror/head_tail), `rejected`, `chi2_solved`, `chi2_mirror`,
  `chi2_head_tail`, `geometry` and `solved_P`.
- Re-running is idempotent. A frame that is no longer switched is restored.
  Re-solving a frame resets `Flip_fix` to `None`.

### TEST4 evidence (user's filter settings)
- 17 of 7074 frames switched; frames with >90° rotation error went from 17 to 0.
- Filtered results:

  | Metric | Before | After |
  |---|---|---|
  | 3D mean | 0.196 m | 0.149 m |
  | 3D max | 9.17 m | 4.92 m |
  | Rotation p99 | 31.5° | 7.6° |
  | Rotation max | 131° | 58.3° |
  | Frames with rotation >20° | 91 | 34 |

- Runtime is about 15 s, against 31 s for Solve All.
- With passengers on the same run: the 17 accepted switches are unchanged,
  and 10 rejected frames are switched as well (7 mirror, 3 head_tail). No
  frame is left above 90°; the rejected frames' max error is 8.4°.

### TEST4, 0.75 px 2D noise only (`outputs/TEST4_scenario_test_fix_flip.json`)
- The GUI shows frames **1-based**: "frame 3086" is index 3085 in the JSON.
- Index 3085 is hard-rejected (BOUND_ACTIVE, L2_RANGE_NOT_MET) and inverted
  (166°). The first FixFlip skipped rejected frames, so it stayed flipped.
- Now: the 8 accepted switches are unchanged, plus 1 rejected (3085, mirror).
  No frame is left above 90°.

### Reproducibility of Save All
- The old output could not reproduce a run. It lacked the input folder, the
  weight params, the frame times / filter params, the FixFlip params and the
  code version.
- New output keys:
  - `scenario_source` {folder, prefix} and `software` {git_commit, dirty};
  - `weight_params`, `filter_params` (always written) and `frame_times_s`;
  - `computed_rejection` (the per-frame Rejection block);
  - `flip_fix` gains `params`, `frame_times_s`, per-frame `frames` (switched,
    branch, rejected, χ² values) and `solved_coord_wrt_camera` (the solver's
    own solution of each switched frame, in the dataset frame).
- Check: re-solving TEST4 from the JSON alone (noisy inputs, algorithm and
  weight params, then FixFlip with the stored params and times) gives the
  same switched ids, 0.0 deviation in `computed_coord_wrt_camera` and the
  same rejections.

### Per-frame decision from the observed fin (`tail_top`)
- TEST4 also gives the fin tip, `tail_top`, in both the 2D and 3D files. The
  fin is 47–112 px long and always above the tail.
- The tail→tail_top image vector shows which way the aircraft's up-vector
  points. A flipped branch (mirror or head_tail) reverses that direction, so
  each frame can be decided **on its own, without neighbours**.
- `fin_choice`:
  - each branch's fin, cross(right−left, nose−tail) at the tail, is projected
    to an image direction;
  - the branch whose cosine to the observed fin is highest wins;
  - the fin decides only if it is at least `fin_min_px` = 5 px long and the
    winner beats the next branch by `fin_min_cos_gap` = 0.5. In TEST4 the
    cosines are ≈ +1 vs −1.
- It runs on **every** solved frame, accepted or rejected. Rejected frames
  keep their Rejection verdict unless the flip was its only cause (see the
  next section).
- The temporal Viterbi is now only the fallback for frames without a usable
  fin, with fin-decided frames held fixed in it.
- With no accepted frame at all:
  - the geometry comes from the rejected frames, and their fins still decide
    them;
  - frames without a fin keep their solve.
- The fin is an observation, not an upright prior, so an aircraft seen flying
  upside down stays upside down.
- New `Flip_fix` fields: `decided_by` ("fin"/"temporal"), `fin_cos` ({branch:
  cos}) and `fin_agrees`.
- New `fix_flips` summary keys: `n_fin` and `fin_conflict_idx`.
- Viewer changes:
  - `scenario_doc` loads `Tail_top_2D`;
  - 2D noise is applied to it, drawn after the 4 keypoints, so their noise is
    unchanged;
  - Save All writes it to `noisy_camera_view[i].tail_top`;
  - the status shows "N/M decided by the fin" and any frames that still
    contradict their fin.
- The solvers do not use `tail_top`.
- TEST4 results (2D noise only, seed 0; all 7121 frames decided by the fin):

  | 2D noise | Switched (accepted + rejected) | Frames left >90° |
  |---|---|---|
  | 0.75 px | 8 + 1 | 0 |
  | 1.5 px | 10 + 3 | 0 |
  | 4 px | 23 + 15 | 0 |

- Frame 3086 (index 3085) is fixed by its fin even when solved entirely
  alone: 166° → 6°.
- The remaining large errors are **not flips**: the fin agrees (cos ≈ 1).
  - At 0.75 px the worst are 59° at index 2179 and 45°.
  - These are roll-magnitude errors at knife-edge views (`ROLL_UNOBSERVABLE`).
  - The fin's direction cannot fix them; its length could.

### Un-rejecting frames whose rejection was the flip
- A switched rejected frame is **accepted** when both of these hold:
  - every hard reason is flip-related (`FLIP_CURABLE`): `BODY_AXIS_FLIPPED`,
    `BOUND_ACTIVE`, `L2_RANGE_NOT_MET`, `NONPHYSICAL` or `FIT_INCONSISTENT`;
  - the corrected pose passes `unreject_check`.
- `unreject_check` re-runs the solver's checks on the corrected pose:
  - `axis_dot` = R[:,1]·V > 0;
  - χ² ≤ the solver's p-value threshold, with pose-only dof (2·visible + 2 − 5);
  - the scenario geometry is inside the L1/L2 boxes, alpha_min/max,
    ratio_max and the plausible-L range.
- The new `Rejection` has:
  - `reject` False and no hard reasons, keeping the soft reasons;
  - `flip_fix_cleared` set to the original hard reasons;
  - `usable` flags: position True, rotation True unless `ROLL_UNOBSERVABLE`,
    and L1/L2/alpha False. Size still comes from the scenario geometry.
- New `Flip_fix` fields:
  - `unrejected`;
  - `solved_rejection`, the solver's verdict;
  - `unreject`, the check details.
- Chain/passenger selection uses `solved_rejection`, so re-running Fix Flip
  gives the same result. `FLIP_PARAMS["unreject"]` = False keeps the old
  behaviour.
- Frames that are no longer switched, re-solved or cleared get the solver's
  verdict back.
- New `fix_flips` summary keys: `n_unrejected` and `unrejected_idx`.
- Viewer changes:
  - the status adds "(K of them now accepted)";
  - the banner reads "FLIP FIXED (was rejected: …)";
  - the rejection panel shows a "Cleared … (flip fix)" line;
  - Save All writes `flip_fix.unrejected_ids`, plus per-frame `unrejected`,
    `solved_rejection` and `unreject`.
- TEST4 results with the user's settings (rotation errors are after Fix
  Flip; "Filtered p99" is with un-rejection, with un-rejection off in
  brackets):

  | 2D noise | Now accepted | Their rotation error | Filtered p99 |
  |---|---|---|---|
  | 0.75 px | 1/1 (frame 3086) | 0.2° | 1.2° (1.2°) |
  | 4 px | 15/15 | 1.2–4.0° | 5.7° (6.2°) |

  At 4 px, filtered frames with errors >20° drop from 7 to 4.

### GUI / CLI / parameters
- The scenario buttons are now a compact row with wrapped labels: Load
  Scenario, Solve All, Save All, **Fix Flip**, Filter All.
- Fix Flip:
  - invalidates any previous filtering;
  - reports switched accepted and rejected frames, how many were decided by
    the fin, and the geometry;
  - marks switched frames with a "FLIP FIXED" banner, including on rejected
    frames;
  - accepts rejected frames whose only problem was the flip.
- Save All writes a `flip_fix` block (see Reproducibility above).
- `fix_flip` is removed from the algorithm parameters, the GUI algo form and
  `main_compare_algorithms`. Stale `fix_flip` keys in old prefs or docs are
  ignored. `Rejection.upright_mirrored` no longer exists.
- `main_compare_filters.py --fix-flip` runs the step before filtering.
- Tests: `unitests/test_flip_fix.py`.

## 2026-12-14 — Code/maths audit fixes

### Joint solver: range reference point
- The measured range refers to a specific point on the aircraft, but the joint
  solver always pinned it to the body midpoint. New `range_reference` parameter
  (`auto` / `body_center` / `wing_center`, `main.RANGE_REFERENCE_OPTIONS`) threads through
  `ru.joint_solution`, `docs/joint_solver.py`, the GUI and
  `main_compare_filters.py`. Matching the reference to how TEST4 measures range
  (wing midpoint) cuts the joint GT error from 2.5 m to 0.004 m.

### Orientation / Euler conventions
- `compute_6dof` orthonormalises the frame with Gram-Schmidt and uses one
  documented convention, `R = Rz(yaw) Rx(pitch) Ry(roll)`, via the new
  `ru.rotation_from_ypr` / `ru.ypr_from_rotation`.

### Trajectory filter overhaul (`trajectory_filter.py`)
- Uses the real per-frame timestamps instead of a unit/assumed dt.
- The Kalman state is initialised from data and not from zeros.
- `unusable_policy` = `downweight` / `exclude` / `ignore` decides how
  frames flagged unusable are handled.
- Orientation is filtered on SO(3), so it no longer breaks at the
  Euler/gimbal singularity.
- The filter tracks the range-reference point.
- The default position noise model is `isotropic`.
- The GUI filter dialog exposes the new options.
- TEST4 filtered 3D mean error went from 0.85 m to 0.246 m.

### Rejection gates: alpha at its bound is soft
- `BOUND_ACTIVE` (hard reject) now fires only for size/ratio bounds.
- The new soft reason `ALPHA_AT_BOUND` marks only L1/alpha unusable. Rotation,
  position and L2 stay usable.
- `docs/rejection_parameters.md` and the verdict list in the analysis doc are
  updated.

### Fix flip: rigid upright mirror (superseded 2026-12-15 by FixFlip)
- The old `enforce_upright` deformed the cross. The wing midpoint moved off
  the body line by up to 4 m and the wing tilted up to 87° off perpendicular.
- The new `ru.upright_mirror` applies a rigid roll mirror of the wing about the
  body axis. `ru.enforce_upright(..., max_shift=)` accepts it only when the
  result is upright and both tip projections move at most `3·σ_px`, i.e. only
  when the image really is ambiguous (e.g. knife-edge views).
- The joint solver reported `Rejection.upright_mirrored`.
- *Superseded:* the per-frame `fix_flip` parameter and `upright_mirrored` flag
  were removed. Flip correction is now the multi-frame FixFlip step. The
  helpers `ru.upright_mirror`, `ru.is_upright` and `ru.enforce_upright`
  remain as utilities.

### Velocity correction: perspective-exact fusion
- `ru.correct_velocity_with_2d(V, uv_tail, uv_nose, sigma_uv, sigma_v)` now
  works in the perspective interpretation plane of the tail/nose rays. It keeps
  the depth tilt and fuses the image-plane azimuth by inverse variance; it no
  longer replaces it outright.
- At 3 px / 3° the mean direction error is 2.14°, against 2.37° raw and 2.40°
  for replacement. See `docs/plan_corrected_velocity.md`.

### Documentation / hygiene
- Corrected the sign of `h` in `body_solution2` to match the paper.
- Fixed the docstrings of `main`, `aircraft_frame` and
  `keypoints_from_rotation`.
- Labelled `compute_weights` as a simulation oracle.
- Put a `__main__` guard on the root `joint_solution.py` demo.

### Known, not fixed
- `cond(J)` is not column-scaled, and the `σ_α` √2 factor is approximate.
- "joint constrained" uses only `fx`.
- `main_compare_filters` synthetic data uses α=0.5.
- There is no multi-frame joint solve and no temporal handling of L/R swaps.
- World-frame filtering needs per-frame camera attitude.

## 2026-11-18

### GUI: live corrected velocity, velocity arrows everywhere, mean 3D error
- The `Computed` velocity slot now holds the **live** 2D-corrected velocity:
  the viewer recomputes it every render from the parameter-selected source
  (Noisy_GT / GT), so noise presses and GT edits update it immediately without
  pressing Solve. A full Solve still writes the same value, so the slot stays
  consistent with the solution. Extracted `main.corrected_velocity(doc, source)`
  as the single definition `solve_document` and the GUI both call;
  `AircraftViewer._refresh_corrected_velocity()` runs it at init, on load and at
  the top of `render()`.
- **2D view** now draws a velocity arrow for every checked variant
  (GT / Noisy_GT / Computed). Noisy_GT carries no 3D keypoints, so its arrow
  (and the Computed one) anchor on the GT body midpoint via the new
  `_velocity_anchor_3d`; previously only GT rendered.
- **3D results view** draws the velocity arrows too (checked variants, 0.8
  body-lengths long from the body midpoint) and the results table gains a single
  `MeanErr (m)` number — the mean `|GT - Computed|` over the four 3D keypoints,
  from the new `main.keypoint_errors_3d(doc)` (also surfaced in the saved
  `Results` block as `errors_3D_m` / `mean_error_3D_m`). Shows `-` before a solve.
- Velocity-arrow visibility stays controlled by the existing `Vel` cells in the
  visibility grid.
- Tests: `corrected_velocity` / `keypoint_errors_3d` in `test_solve.py`; the
  `MeanErr` line and live-velocity/anchor behaviour in `test_viewer_results.py`
  and `test_viewer_noise.py`; the `Results`-schema and 2D-noise coupling
  assertions in `test_viewer_algo_params.py` / `test_viewer_noise.py` updated for
  the new keys and the live corrected velocity.

### `corrected_by_2D_vel_vec`: fix a noisy velocity with the clean 2D body axis
- New algorithm parameter `velocity_source` (`vel_vec` default /
  `corrected_by_2D_vel_vec`) in `main.DEFAULT_ALGO_PARAMS`, listed in
  `main.VELOCITY_OPTIONS` and validated in `algo_params`. It composes with every
  head/tail solution (preprocessing step, not a separate algorithm).
- `reconstruction_utils.correct_velocity_with_2d(V, du, dv)` replaces the noisy
  velocity's image-plane azimuth with the labelled tail->nose direction
  `(u2-u1, v2-v1)` while keeping its depth (Vz) tilt and magnitude; returns `V`
  unchanged near nose-on (either the in-plane speed or the 2D step vanishing).
- `main.solve_document` computes the corrected vector after reading the velocity,
  always stores it in the `Computed` velocity slot (for visualization), and
  feeds it to the solvers only when `corrected_by_2D_vel_vec` is selected.
- GUI: "Set Algo Params" gains a "Velocity" dropdown (persisted with the other
  params); the corrected velocity is drawn in the same green but **dotted** (as
  the `Computed` velocity variant) in the 2D view and both pinhole-scheme views.
- Plan `docs/plan_corrected_velocity.md` marked implemented; benchmark condition
  in `main_compare_algorithms.py` left as follow-up.
- Tests: `test_reconstruction_utils.py` (magnitude/depth kept, oriented 2D
  direction, degenerate fallbacks), `test_solve.py` (default/validation,
  Computed velocity filled, corrected changes the solution under noise, GT solve
  stays accurate), `test_viewer_algo_params.py` (velocity_source persisted).

### Entry-point refactor: `main_GUI.py` / `main_compare_algorithms.py`
- Split the project's entry points by purpose so each `main_*` launches one
  task:
  - `main.py` — kept as the solver/algorithm library (imported as `algo` by the
    GUI and the comparison) plus its solve-one-JSON CLI; docstring updated to
    point at the two launchers.
  - `main_GUI.py` (new) — launches the interactive matplotlib viewer
    (`python main_GUI.py [PATH]`), equivalent to the old `python GUI/viewer.py`;
    a thin launcher that delegates to `GUI/viewer.py`'s `main()`.
  - `main_compare_algorithms.py` — the Monte-Carlo comparison, renamed from
    `compare_algorithms.py` (unchanged behaviour: the per-setting mean/std error
    table + histograms).
- Test renamed to `unitests/test_main_compare_algorithms.py` and its import
  updated; `docs/plan_corrected_velocity.md` reference updated. Suite: 302
  passing.

### `compare_algorithms.py` — per-setting mean/std error table
- Refocused the benchmark on a single per-sample error
  `Err = mean_i ‖GT_i − Computed_i‖` over the four 3D keypoints, reported as
  **mean ± population std** (np.std, ddof=0) per algorithm.
- Sweep is now a full grid: `alpha ∈ {0.3, 0.5, 0.8}` × `2D ∈ {0,5,10,20} px` ×
  `velocity ∈ {0,2,5,10} deg` = **48 settings**, default **100 samples** each.
- Simplified `run()` to return `{(alpha, px, vel): {algo: [Err per sample]}}`;
  dropped the six-metric / body-wing-edge machinery (`metrics_3d`,
  `edge_errors`, `METRICS`, `_frame`) in favour of `sample_error(doc)`.
- Outputs reduced to two: `outputs/algorithm_comparison.csv` — **one row per
  setting** with columns `alpha, sigma_px, sigma_vdeg, n_samples,
  mean_err_{1,2,joint}_m, std_err_{1,2,joint}_m` (48 rows) — and
  `outputs/algorithm_comparison_hist.png`, now the `Err` distribution per
  algorithm (rows = alpha) at one representative noise cell (default 10 px /
  5 deg). The stale `algorithm_comparison_summary.csv` was removed.
- Findings: noise-free, sequential Err is a systematic ~1.95 m (α=0.3) / ~2.84 m
  (α=0.8) from the off-midpoint wings while Joint is ~0; Joint leads across most
  of the grid. At the extreme velocity noise (10°) the means carry large stds
  from rare catastrophic solves — the histogram medians are robust to those.
- Tests rewritten for the new return shape / helpers (`_mean_std` population
  std, error-table columns incl. `mean_err_joint_m`, 48-row count, histogram
  PNG). Suite: 302 passing.

### `compare_algorithms.py` — alpha sweep + per-edge histograms (superseded)
- Narrowed the analysis to the three requested algorithms (`#1`, `#2`,
  `Joint with wings`; dropped `Average`, which tracked `#1`/`#2`).
- Added a **wing-attachment (alpha) sweep** to the Monte Carlo (default
  α ∈ {0.5, 0.65, 0.8}): `random_aircraft(rng, cam, alpha)` shifts the wing
  pair along the body, so for α ≠ 0.5 the wing midpoint is off the body centre
  — the regime where the sequential wings solver's midpoint assumption breaks.
- Per-keypoint 3D Euclidean error is now collected split into **body edges**
  (tail, nose) and **wing edges** (tips).
- Three outputs (in `outputs/`): `algorithm_comparison.csv` (detailed per
  (alpha, noise, algorithm) medians of the six metrics, now with an `alpha`
  column), `algorithm_comparison_summary.csv` (short body/wing edge **mean +
  median**), and `algorithm_comparison_hist.png` — a single image with a grid
  of histograms (rows = alpha, columns = body/wing edges), the three algorithms
  overlaid with median lines.
- CLI: `python compare_algorithms.py [--trials N] [--seed S]
  [--hist-noise PX DEG] [--outdir DIR]`.
- Noise sweep spans 2D keypoint noise 0..10 px and velocity-direction noise
  0..5 deg (isolated-axis sweeps plus combined mid/max); histograms default to
  the mid level 5 px / 2.5 deg.
- Findings (150-trial run): at α = 0.5 the three are comparable, but as the
  wings move off-centre the sequential wing-edge error grows to a systematic
  ~2.8 m (α = 0.65) and ~5.6 m (α = 0.8) regardless of noise, while
  **Joint with wings** stays well under ~0.6 m — it estimates the attachment
  point instead of assuming the midpoint. Body-edge errors stay similar across
  all three.
- Tests updated for the new API (alpha argument, edge collection, summary CSV,
  histogram PNG, joint-wins-on-offset-wings). Suite: 301 passing.

### `compare_algorithms.py` (new) — Monte-Carlo accuracy comparison
- Benchmarks the four `head_tail_solution` algorithms (`#1`, `#2`, `Average`,
  `Joint with wings`) against ground truth. Each trial samples a random
  aircraft pose (uniform orientation, random in-frame image position, view
  angle kept inside 20-70° to avoid nose-on/broadside degeneracy), projects the
  four keypoints, derives the GT velocity and range, adds Gaussian noise to the
  2D keypoints and the velocity direction at a chosen level (range left exact),
  then solves the SAME noisy document with all four algorithms via
  `main.solve_document`. Running them on identical noisy data per trial makes
  the comparison paired.
- 3D error metrics vs GT, aggregated as the median over trials: mean keypoint
  position error, body-centre error, body-length error, wingspan error,
  geodesic rotation error, and worst wingtip error. Reported per noise level as
  a table (best algorithm per column marked `*`) with a best-per-column tally,
  and written to `outputs/algorithm_comparison.csv`.
- CLI: `python compare_algorithms.py [--trials N] [--seed S] [--csv PATH]`
  (default 300 trials over a 9-point 2D×velocity noise sweep).
- Findings (150-trial run): the three sequential variants are nearly identical
  (they differ only in the body head/tail pick and share the wings solver);
  **Joint with wings** clearly wins under velocity-direction noise and combined
  noise — notably better rotation, wingspan and wingtip error — while under
  pure 2D-keypoint noise the sequential solvers are marginally better on a few
  metrics. This matches the paper's Part II / Section 13.3 results.
- Tests: `unitests/test_compare_algorithms.py` (structure, noise-free accuracy,
  joint-beats-sequential-rotation under velocity noise, sequential variants
  close, CSV output). Suite: 299 passing.

## 2026-11-04

### Environment
- Created virtual environment at `/home/borisef/Envs/reconstruct3D`
  (Python 3.10.20).
- Installed dependencies: `numpy==2.2.6`, `scipy==1.15.3`.
- Froze them to `requirements.txt`.

### `reconstruction_utils.py` (new)
Every solution/derivation from the paper, each as a separate pure function:
- `focal_length_from_fov(W_pixel, fov, S=1.0)` — Appendix, `f = W S / (2 tan(FOV/2))`.
- `normalize_coords(x_pixel, y_pixel, cx, cy, f)` — Appendix, pixel → normalized `(u, v)`.
- `body_solution1(u1, v1, u2, v2, V, D)` — Body **Solution #1** (direction first, then
  range): 3×2 least-squares system in scaled depths, scale fixed by range `D`.
- `body_solution2(u1, v1, u2, v2, V, D)` — Body **Solution #2** (range first, then
  direction): 6×3 overcomplete least-squares system for `(lambda1, lambda2, h)`.
- `wings_solution(u3, v3, u4, v4, V, D)` — Wings: perpendicular-to-`V` + range constraint
  reduced to the quadratic for `lambda3`, then `lambda4 = lambda3 * a`.
- `compute_6dof(P1, P2, P3, P4)` — translation, rotation matrix `R` (columns x=wing dir,
  y=body dir, z=x×y), Rodrigues vector (`scipy`), and pitch/yaw/roll via the paper's
  arctan2 formulas.
- Helpers: `_ray`, `_lstsq` (explicit normal equations to mirror the paper), `_normalize`.

### `main.py` (replaced PyCharm boilerplate)
- Builds a synthetic ground-truth aircraft (~2 km range, small FOV), projects its
  keypoints with the pinhole model, then runs every function and reports recovered vs.
  true values as a round-trip sanity check.

### Verification
Ran `main.py` with the venv. Results:
- Body Solution #1: `|err| ~ 1e-10` for P1, P2.
- Body Solution #2: `|err| ~ 8e-4` (expected — the 2D-midpoint-ray approximation differs
  slightly from the exact 3D midpoint projection); agrees with Solution #1 to the same
  tolerance.
- Wings: `|err| ~ 1e-13`; `(P3-P4)·V ~ 1e-15` (perpendicularity holds).
- 6DOF: translation, Rodrigues vector, and pitch/yaw/roll all match ground truth.
- Derived body length (30 m) and wingspan (40 m) recovered exactly.

### Docs layout
- Created `docs/` folder and moved `log_changes.md` into it; all Markdown files
  live under `docs/` from now on.

### Paper rewritten as Markdown
- Added `docs/3D-2D_analysis_of_aircraft.md` — a clean, corrected rewrite of the
  source PDF (`~/Downloads/3D-2D  analysis of aircraft.pdf`) with proper LaTeX
  math, a table of contents, and a "Corrections vs. original" section.
- Corrections applied vs. the original: fixed the 6-DOF `y`-axis formula
  (`(P2-P1)/‖P2-P1‖`, was an inconsistent `(P1-P0)`); used `u,v` consistently
  (original pinhole figure had a TODO about `x,y` vs `u,v`); unified the
  Solution #2 right-hand side casing; unified notation.
- Extracted the four figures from the PDF into `assets/` (`figure1.png`,
  `figure2.png`, `figure3.png`, `figure_pinhole.png`) via `pdftoppm` (150 DPI
  page render) + Pillow crop, and referenced them from the Markdown.

### JSON I/O (input document)
Introduced a JSON-driven interface. One document holds five top-level blocks:
`Camera_parameters` (`fov_X_deg`, `fov_Y_deg`, `H_pixels`, `W_pixels`),
`Coordinates_3D` (`P1_tail`, `P2_nose`, `P3_left_wing`, `P4_right_wing`),
`Coordinates_2D` (`p1_tail`, `p2_nose`, `p3_left_wing`, `p4_right_wing`, in
**pixels**), `Velocity_vector_3D`, and `Range_meters` (scalar range to the body
midpoint). Every entry carries five variants — `GT`, `Noisy_GT`, `Computed1`,
`Computed2`, `Computed3` — any of which may be `null`.
- `aircraft_io.py` (new): schema constants, value builders (`vec3`/`vec2`/`vel`/
  `scalar`/`variant_block`), camera model (`camera_intrinsics`, `project_pixel`,
  `pixel_to_normalized`), and `load_json`/`save_json`. Reused by the later solve
  step.
- `generate_input.py` (new): builds the synthetic ground truth (~2 km range,
  30 m body / 40 m wingspan, now centered near the optical axis so all keypoints
  land inside the 1920×1080 frame), projects to pixel 2D, derives `V` and the
  range, adds deterministic Gaussian noise (`default_rng(0)`; σ = 2 m / axis 3D,
  1.5 px / axis 2D, 0.01 / axis for `V` then re-normalized, 10 m range) for
  `Noisy_GT`, and writes `inputs/aircraft_input.json` with all `Computed*` null.
- Naming note: the request listed `P2_tail`; since `P1` is the tail this is a
  typo — the schema uses `P2_nose` (the paper's nose keypoint).
- Computed-slot mapping: 3D body → `body_solution1`→`Computed1`,
  `body_solution2`→`Computed2`; 3D wings → `wings_solution`→`Computed1`. All 2D
  `Computed*` and all `Computed3` stay null for now.
- Verified: generator runs with the venv, `inputs/aircraft_input.json` parses,
  all GT 2D pixels lie within the frame, `Range_meters.GT` ≈ 2000 m, `Noisy_GT`
  differs slightly from `GT`, and all `Computed*` are null.

### JSON solve driver (`main.py` rewritten)
Replaced the synthetic round-trip demo with a JSON-driven solver/example.
- `main.py` is now a CLI: `python main.py [INPUT] [OUTPUT] [--source VARIANT]`,
  defaulting to `inputs/aircraft_input.json` → `outputs/aircraft_output.json`,
  `--source Noisy_GT`.
- `solve_document(doc, source)`: reads the chosen variant's 2D pixel keypoints,
  velocity and range; converts pixels → normalized via `aircraft_io`; runs
  `body_solution1/2` and `wings_solution`; fills the Computed slots per the
  mapping above. Output JSON is the **exact same schema as the input, extended**
  — all other blocks/variants carried through unchanged. (The single body
  `Range_meters` serves the wings too: wing midpoint == body midpoint ==
  aircraft centre.)
- Verified: solving from `--source GT` recovers the GT 3D points to ~1e-3 m
  (sanity check); solving from `Noisy_GT` gives ~3.5 m errors (consistent with
  the injected noise); output top-level/nested keys are identical to the input,
  `GT`/`Noisy_GT` preserved, body `Computed1`/`Computed2` and wing `Computed1`
  filled, 2D `Computed*` and all `Computed3` still null.

### GUI (`GUI/viewer.py`) — matplotlib viewer
Added a matplotlib-based viewer (toolkit chosen: matplotlib-only, one new
dependency; `matplotlib==3.10.9` added to `requirements.txt`). Run with
`python GUI/viewer.py [PATH_TO_JSON]`.
- **Controls** (left panel):
  - A compact **variant × element visibility grid** (custom `CheckGrid` widget).
    Rows = variants (`GT`, `Noisy_GT`, `Computed1/2/3`), labelled once on the
    left. Columns are grouped: **3D pts** `P1..P4` (`Coordinates_3D`), **2D pts**
    `p1..p4` (`Coordinates_2D`), **Vel** (`Velocity_vector_3D`) and **Rng**
    (`Range_meters`) — so 2D / 3D / velocity / range are selectable
    independently (3D/range selections are accepted even though the 2D view does
    not draw them yet). Each cell is an independent checkbox; a cell whose field
    is null/empty is **disabled (greyed, non-clickable)**. Row labels are
    abbreviated (`GT`, `N_GT`, `Cmp1`, `Cmp2`, `Cmp3`) and the grid is tightened
    and shifted left to reduce bulk.
  - A single **"Legends"** checkbox toggling both legends at once.
  - A one-line **"View" dropdown** (custom `Dropdown` widget): `2D`,
    `Pinhole (scheme)`, `3D interactive`.
  - `Load JSON` (tkinter file dialog) and `Solve` (runs `main.solve_document`,
    source `Noisy_GT`) buttons; a status line showing the current file.
  - Note: matplotlib has no native grid-of-checkboxes or dropdown, so both are
    small custom widgets drawn on their own axes with click hit-testing.
- **Encoding** (shared by all views): point **colour** = element (orange/green/
  purple/brown); point **marker** = variant (GT filled dot, Noisy_GT open dot,
  Computed1 diamond, Computed2 square, Computed3 triangle); segment **arrows**
  tail→nose **red**, left→right wing **blue**, velocity **green**. When several
  variants of a segment are visible, the arrow uses the highest-priority visible
  one (GT > Noisy_GT > Computed1 > ...).
- **Views**: (a) **2D image plane** — implemented: pixel keypoints with image
  (v-down) convention, frame border, the two segment arrows, and the velocity
  projected from the body midpoint (300 m along V). (b) **Pinhole scheme** —
  implemented (see below). (c) **3D interactive** — implemented (see below).

### Pinhole scheme view (b) implemented
Styled after Figures 1-2 of the document: camera `[0,0,0]` bottom-left,
tilted translucent image plane (~45°), aircraft to the right, drawn via an
oblique orthographic projection (`SCHEME_M`).
- **Scale handling** (real config is undrawable: 5° FOV, 40 m aircraft, 2 km
  range): a *virtual* configuration — virtual focal distance `f_v = 1` with the
  aircraft centre at `2·f_v` along its viewing ray (camera→plane distance ==
  plane→aircraft distance, per user's midpoint idea); plane sized for an
  effective ~45° FOV. Deviation from the user's original "compress Z of each 3D
  point" suggestion (agreed in discussion): the aircraft keeps its **true
  shape** (uniform scale about its centre, wingspan = `0.85·f_v`) instead of
  anisotropic Z-compression, which would flatten the mostly-along-Z body.
  Ray consistency is guaranteed by drawing each plane point at the ray∩plane
  intersection of the camera→virtual-3D-point ray (pixel-mapped fallback for
  2D-only variants).
- **Content**, all driven by the visibility grid: 3D keypoints (full-size
  markers + `P1..P4` labels) with red-dashed body rays / blue-dotted wing rays
  for the priority variant; 2D plane points (small markers) + thin on-plane
  arrows; bold red body and blue wing 3D arrows (priority variant); green
  dashed velocity drawn from the camera centre as in Figure 2 (V ∥ body, so at
  the aircraft it would hide under the body arrow); thin "Range D = ... m" line
  camera→centre, gated by the Rng checkboxes.
- Verified headlessly: GT-only scheme matches the document composition;
  enabling `Cmp1` overlays diamonds offset from the GT dots (solver error made
  visible by the virtual scaling).

### 3D interactive view (c) implemented
Same virtual scene drawn into an `Axes3D` (second axes sharing the plot rect,
shown/hidden per view). Scene `(x,y,z)` plotted as `(z, x, -y)` so the optical
axis is horizontal and true-up points up. The axes use **orthographic**
projection (`set_proj_type('ortho')`, matching parallel view (b) — matplotlib's
`Axes3D` defaults to perspective) and the default camera is **calibrated**
(`elev=-21, azim=-58, roll=0`) so the home view reproduces the oblique
composition of view (b) to ~1e-5 (angles found by matching the scheme basis
`SCHEME_M` against matplotlib's projected axis directions). Reuses
`_scheme_geometry`; markers via `scatter`, plane via `Poly3DCollection`, arrows
via `quiver`.
- **Controls** (proposed to and accepted by the user):
  - Mouse: left-drag rotate (yaw/pitch), middle-drag pan, right-drag / scroll
    zoom (Axes3D built-ins + a scroll handler; roll untouched).
  - Keys: arrows pan; shift+arrows pitch/yaw (5° steps); `+`/`-` zoom;
    `0`/`Home` reset to default; `1` plane-from-pinhole view; `2` optical-axis-
    horizontal side view. Arrow keys are removed from matplotlib's
    back/forward keymaps so they can drive panning. A help line is shown in the
    view corner.
- Camera manipulations adjust only `view_init` / axis limits (no re-render);
  the scene is rebuilt only on data/visibility/legend changes, and the current
  camera is **preserved** across such rebuilds.
- Verified headlessly: default + both presets render correctly, zoom/rotate/pan
  keys behave, view round-trips (2D↔pinhole↔3D) raise no errors, and the camera
  survives a checkbox toggle in 3D.
- Default load: `outputs/aircraft_output.json` if present, else
  `inputs/aircraft_input.json`.
- Verified headlessly (Agg): the figure builds, the 2D view renders points,
  both arrows with correct colours/directions, the velocity arrow, and both
  legends; placeholder views render their message.

## 2026-11-12 — Local aircraft coordinate frame

### `aircraft_frame.py` added
Body-fixed right-handed frame: **X** left-wing→right-wing, **Y** tail→nose,
**Z = X×Y** "up" (through the pilot's head), origin at the aircraft centre
(body midpoint = wing midpoint). The frame is always built from the **GT**
keypoints — GT is the internal reference, and all other variants (Noisy_GT,
Computed*) are expressed in these GT-anchored local coordinates for comparison.
- `AircraftFrame`: `origin` + `R` (columns = local axes in camera coords);
  built via `from_points(...)` / `from_doc(doc)` with Y exact along the body
  and the wing axis re-orthogonalized (Z = X_raw×Y, X = Y×Z) so R stays
  orthonormal under noise. Transforms: `to_local` / `to_world` (points, also
  vectorized over (N,3)) and `direction_to_local` / `direction_to_world`
  (free vectors, e.g. velocity).
- `local_keypoints(doc, variant)`: the 4 keypoints of any variant in the GT
  frame.
- Verified on `inputs/aircraft_input.json`: det(R)=+1, R orthonormal; GT lands
  exactly on the axes (tail (0,−15,0), nose (0,15,0), wings (∓20,0,0)); local Z
  points up in the image (camera −Y dominant); GT velocity maps to local
  (0,1,0); world↔local round-trip error 0.

### GUI: "Local axes" checkbox + "Solve GT"/"Solve Noisy" buttons
- **Local axes** checkbox (stacked with "Legends", default on): draws the
  GT-anchored local aircraft triad (`aircraft_frame.AircraftFrame`) in the
  pinhole views (b) and (c) — origin [0,0,0] at the aircraft centre (between
  tail and nose), X_loc left→right wing (magenta), Y_loc tail→nose (olive),
  Z_loc up (cyan). Drawn length 0.52 virtual units, slightly past the nose /
  wing tips so X/Y stick out beyond the body/wing arrows they are parallel to.
  Skipped silently if any GT 3D keypoint is null (the frame is GT-defined).
  Not drawn in the 2D view.
- The single "Solve" button split into **Solve GT** and **Solve Noisy**, both
  routed through one interface `AircraftViewer._solve(source)` →
  `main.solve_document(doc, source=...)`, so further algorithm/source choices
  plug in at one point. Status line reports `[solved: GT]` / `[solved:
  Noisy_GT]` (or the failure + source).
- Verified headlessly: triad renders in (b) and (c) and toggles off; Solve GT
  gives |err|≈0 m, Solve Noisy ≈3.6 m on P1 Computed1 vs GT; Load/Solve row
  refitted to three buttons.

### GUI: 3D preset "4" — aircraft view (local Z up, 45°)
- New key `4` in the 3D interactive view: aircraft-centric camera computed at
  key press from the GT local frame (`aircraft_frame`), so it adapts to the
  loaded data. The camera sits 45° off the tail on the left-wing side
  (`VIEW3D_AIRCRAFT_AZ=-45`, chosen so the nose points right and the image
  plane sits left, as in the reference composition) and 15° above the
  aircraft's horizontal plane (`VIEW3D_AIRCRAFT_ELEV`); both the aircraft and
  the image plane behind it stay in view (axis limits untouched).
- Screen-up is aligned with the aircraft's local **Z**. Local Z is generally
  not the Axes3D z axis, so the preset computes a **roll**: matplotlib's roll
  is *minus* the geometric angle from the roll-0 up vector to the desired up
  about the viewing axis (sign determined numerically). Example data gives
  elev=18.8, azim=-117.1, roll=4.1.
- Roll is now preserved by shift+arrow rotations and across scene rebuilds
  (the keep-camera tuple gained `ax.roll`); `0`/Home still resets roll to 0.
  Preset skipped silently if any GT 3D keypoint is null.
- Verified headlessly: local Z projects to screen (0,1) exactly, nose points
  right, plane+camera in frame; roll survives rotate + checkbox toggle.

### GUI: "Change GT" view (d) — move the ground-truth aircraft
- New dropdown view **Change GT**: the same 3D scene as view (c), but the
  camera is parked (entry camera = preset "4", aircraft view) and the keyboard
  moves the **GT aircraft** as a rigid body in its LOCAL frame:
    * `←→` translate X (wings), `↑↓` translate Z (up/down), `+/-` translate Y
      (forward/back) — `GT_MOVE_STEP` = 2 m per press;
    * `shift+←→` yaw (about local Z), `shift+↑↓` pitch (about local X),
      `ctrl+←→` roll (about local Y) — `GT_ROT_STEP` = 5° per press, all about
      the aircraft centre; sign conventions: shift+left = nose left, shift+up =
      nose up, ctrl+right = right wing down;
    * `ctrl+z` undo (stack of GT snapshots, depth `GT_UNDO_MAX` = 200; cleared
      on Load JSON); `0`/Home resets the camera to the entry view;
    * the mouse still drives the camera (rotate/pan/scroll-zoom), consistent
      with view (c).
- Every motion keeps the document consistent: GT 2D keypoints are reprojected
  (`project_pixel`), GT velocity rotates with the body, GT range is recomputed
  to the new centre. Rotation uses a Rodrigues helper `_rotation_about`.
- Verified headlessly: entry camera equals preset 4; 10 mixed moves keep body
  30 m / wings 40 m exactly (rigid); reprojected 2D, range and velocity match
  recomputation; 10×ctrl+z restores the original document byte-exactly and an
  extra undo is a no-op; the camera survives edits and undos; view (c) keys
  are unaffected.

### Change-GT view: frozen virtual-scene anchor
- Previously the virtual scheme re-anchored to the GT every render (aircraft
  pinned at 2 f_v along its ray, span-normalized), so GT edits appeared to
  drag the whole scene instead of moving the aircraft. `_scheme_geometry` is
  split: `_scheme_anchor()` computes the (C3, Qc, s_air) anchor; in the
  Change-GT view this anchor is **frozen at view entry** (`_edit_anchor`, reset
  on view change / Load JSON), so keyboard edits move only the aircraft and
  its re-projected GT points on the image plane — the pinhole, plane and
  framing stay put. Mouse rotation still turns the whole scene (camera).
- The scheme's returned centre (range-line endpoint) is now `map3d` of the
  current ref-variant centre: identical to Qc outside the edit view, follows
  the moved GT inside it.
- Verified headlessly: plane corners and the frozen mapping are bit-identical
  across edits; the virtual centre moves and returns exactly on full undo;
  views (b)/(c) outside edit re-anchor as before (centre back at z = 2 f_v).

### Change-GT view: controls legend box
- The Change-GT view now draws a boxed controls legend in the lower-left
  corner (`EDIT_CONTROLS_BOX`, monospace in a rounded light box): Move GT
  (←→ X wings, ↑↓ Z, +/- Y, 2 m/step), Rotate GT (shift+←→ yaw, shift+↑↓
  pitch, ctrl+←→ roll — about the centre, 5°/step, position kept), Undo
  (ctrl+z) and Camera (mouse drags/scroll, 0/Home reset). Only in this view;
  the compact top help line stays.

### GUI: Save JSON + Noise Up / Noise Down buttons
- Buttons re-laid-out into two rows: Load JSON · Save JSON · Solve GT, and
  Solve Noisy · Noise Up · Noise Down (status + View dropdown moved down).
- **Save JSON** always opens a save dialog pre-filled with the loaded path
  (`asksaveasfilename`, `.json` default extension), writes the full in-memory
  document via `aircraft_io.save_json`, updates `self.path`/status (`[saved]`).
- **Noise Up / Noise Down** re-sample the 2D `Noisy_GT` pixels as
  GT + N(0, σ) per axis (persistent unseeded `default_rng`; keypoints without
  a GT 2D reference are left untouched). σ starts at 1.5 px
  (`NOISE2D_DEFAULT`, = generate_input's SIGMA_2D), each press multiplies or
  divides by 1.5 (`NOISE2D_FACTOR`), capped at 100 px (`NOISE2D_MAX`); going
  below 0.5 px (`NOISE2D_MIN`) snaps to exactly 0 (Noisy_GT == GT), and Up
  from 0 restarts at 0.5. Status line shows `[noise2D σ=… px]`; grid redrawn
  (cells can newly enable) and the active view re-rendered.
- Verified headlessly: σ sequence 1.5→…→100 (cap) →…→0 (floor) →0.5; at σ=0
  Noisy_GT equals GT exactly; empirical std at σ=8 is 8.04 px over 200
  resamples; stubbed-dialog save writes a byte-exact copy of the document.

### GUI: "Noise target" radio (2D / Velocity / Range)
- New radio group under the button rows selects which Noisy_GT block the
  Noise Up/Down buttons re-sample; each target keeps its **own sigma**
  (`NOISE_PARAMS`, shared ×1.5 step `NOISE_FACTOR`, snap-to-0 floors):
    * **2D**: default 1.5 px, cap 100 px (as before);
    * **Velocity**: per-axis sigma on the direction then re-normalized to the
      GT magnitude — default 0.01, cap 0.5 (≈30–40° typical direction error);
    * **Range**: metres, clamped ≥1 m — default 10 m, cap 500 m (~25% of the
      ~2 km range).
  Defaults match generate_input's SIGMA_2D / SIGMA_V / SIGMA_RANGE. Status
  line shows `[noise <target> σ=…]` on both radio change and button press.
- Layout: radio at [0.015, 0.295] with a bold title; status moved to 0.283 and
  the View dropdown to 0.21 (its 4-option expanded list still fits above the
  figure bottom). First placement in the gap column overlapped the 2D axes'
  tick labels — moved into the left panel stack instead.
- Verified headlessly: per-target sigmas independent; caps reached exactly
  (100 px / 0.5 / 500 m) and floors give Noisy_GT == GT bit-exactly; each
  target modifies only its own JSON block; noisy velocity stays unit-length
  (30.0° from GT at the cap); expanded dropdown does not collide.

### Unit tests: `unitests/` suite (pytest)
- New `unitests/` folder with 160 tests covering every implemented module;
  `conftest.py` forces the Agg backend and puts the repo root + `GUI/` on
  `sys.path`, so the whole suite (GUI included) runs headlessly.
- `test_aircraft_io.py` (schema constants, None-safe builders, camera
  intrinsics/projection round-trips, JSON I/O), `test_aircraft_frame.py`
  (orthonormality, axis conventions, GT keypoints on local axes, transform
  round-trips, noisy-input re-orthogonalisation, `from_doc` errors),
  `test_reconstruction_utils.py` (both body solutions + wings recover the
  synthetic GT exactly; `compute_6dof` pose), `test_solve.py` (Computed-slot
  fill policy, GT→~0 error vs Noisy→nonzero, null-source `ValueError`,
  schema completeness), `test_rotation_about.py` (Rodrigues helper),
  `test_viewer_logic.py` (grid enable/check/toggle, priority variants),
  `test_viewer_noise.py` (sigma ladders, caps/floors, block isolation),
  `test_viewer_edit.py` (rigid-motion invariants, derived GT 2D/range/
  velocity, undo byte-exactness, frozen anchor), `test_viewer_save.py`
  (stubbed-dialog save, cancel no-ops).
- `pytest>=8.0` added to requirements. Run: `python -m pytest unitests/ -q`.

### GUI: "3D results" comparison view
- New View-dropdown entry **"3D results"** (view key `results`): GT vs
  Computed 3D keypoints drawn in REAL camera coordinates (metres) in the
  interactive Axes3D, auto-framed on the aircraft so every point is in view
  (no pinhole/plane — this view is about comparing the reconstructions).
  Data axes are the usual `_to3d` permutation, labelled Z/X/−Y (m).
- GT: filled markers, full-alpha red body / blue wing arrows, point labels.
  Computed: variant markers (diamond/square) at `RESULTS_PT_ALPHA` 0.75 and
  the **same segment colours at `RESULTS_SEG_ALPHA` 0.35**, so the two
  aircraft overlay but stay distinguishable. Dotted grey GT→computed
  connectors + a monospace box report per-point |error| in metres.
- Variant rule (`_results_computed_variant`): **Computed2 when any 3D
  Computed2 cell is checked (and has data), else Computed1**; wings only ever
  have Computed1 and fall back to it (marker/readout show the actual variant).
  Without any computed data the view shows a "press Solve" note.
- Camera: enters at the aircraft-centric preset-"4" view (also stored as this
  view's 0/Home); mouse + the same keys as the 3D interactive view work
  (`_on_key`/`_on_scroll` now accept `results`). New `_scene3d_kind` tag keeps
  the remembered camera **per 3D scene kind**, so the metre-scale results
  framing and the O(1)-unit virtual-scheme framing never leak into each other.
- 12 new tests in `unitests/test_viewer_results.py` (variant rule incl.
  stale-checkbox fallback, all points inside limits, per-kind camera
  isolation, camera kept across re-renders, zoom/pan keys); full suite now
  172 passing.

### GUI: results table in the "3D results" view (per the user's ODS example)
- The per-point |error| box is replaced by a summary table matching
  `example_table_results.ods`: rows **XYZ(m) / YPR(deg) / BodyLength /
  WingsSpan / CrossPoint**, columns **GT / Calc1 / Calc2** (Computed1/2;
  missing values shown as `-`). Dotted GT→computed connectors stay.
- `_aircraft_stats(variant)`: centre XYZ, body length, wingspan, yaw/pitch/
  roll in degrees via `ru.compute_6dof`, and **CrossPoint** — the parameter
  of the wings-segment crossing along the body, `t = (Wm−P1)·(P2−P1)/|P2−P1|²`
  with Wm the wings midpoint: 0 = tail, 1 = nose (0.5 = midpoint, > 0.5
  toward the nose), clamped to [0, 1]. For Calc2 the wings fall back to
  Computed1 (the only wings solution), as in the drawn overlay.
- The "no Computed data — press Solve" note moved right so it clears the
  table; the table always shows (GT column alone before solving).
- 10 new tests (GT stats exact 30 m / 40 m / 0.5; cross point 0.75 after
  shifting wings a quarter body toward the nose; clamping; Calc2 wings
  fallback; table tokens; GT-solve Calc values ≈ GT). Suite: 182 passing.

## 2026-11-13

### GUI: noise changes reflected in every view where the noisy element is visible
Rule: a Noise Up/Down press is reflected immediately wherever the re-sampled
Noisy_GT element is drawn — 2D noise in any view except "3D results";
Velocity/Range noise in any view except "2D" and "3D results". Computed*
data changes **only** on an explicit Solve (the short-lived auto re-solve
after a Noisy solve is reverted; "3D results" is intentionally untouched by
noise presses).
- `_scheme_geometry.map2d` now maps the **stored 2D pixels** linearly onto
  the virtual plane (3D ray ∩ plane only as a fallback when pixels are
  missing). Before, the on-plane 2D markers were derived from the 3D points,
  so 2D noise never moved them in the scheme / 3D interactive / Change GT
  views. GT consistency is kept: GT edits re-project GT pixels
  (`_refresh_gt_derived`), so GT plane markers still follow GT moves.
- Velocity: all three velocity drawings (2D view arrow, scheme, 3D
  interactive) drew only the highest-priority checked variant, hiding
  Noisy_GT whenever GT was also checked. New `_visible_velocity_variants()`
  draws **one arrow per checked variant** (non-GT at alpha 0.65, labelled
  with the variant short name).
- Range: the scheme range label showed only the first checked variant. New
  `_range_label_text()` lists **every** checked variant, e.g.
  `Range D: GT=2003m  N_GT=2011m`, so Range noise is visible immediately.
- Tests: the 4 auto-re-solve tests are replaced by 8 covering the new rule
  (noise never touches Computed*, plane marker tracks pixels + moves on 2D
  noise, all checked velocity variants drawn, multi-variant range label and
  its change on Range noise, clean re-render of every non-results view per
  noise target). Suite: 190 passing.

### Schema: remove Noisy_GT from 3D keypoints (obsolete variable)
The algorithm's noisy inputs are the 2D pixels + velocity + range only; a
Noisy_GT for the 3D keypoints never feeds anything, so it is removed from the
schema, the generator, the JSON files and the GUI.
- `aircraft_io.py`: new `VARIANTS_3D = [GT, Computed1..3]`; `variant_block()`
  takes an optional `variants=` (default: the full 5-variant set). Docstring
  states the exception.
- `generate_input.py`: `SIGMA_3D` and the 3D noise draw removed; 3D blocks
  are built with `variants=aio.VARIANTS_3D`. **Both JSON files regenerated**
  (`inputs/aircraft_input.json`, `outputs/aircraft_output.json`) — note the
  deterministic 2D/velocity/range noise values shifted because the rng no
  longer spends draws on 3D noise.
- GUI: `_cell_enabled` hard-disables the N_GT cell for 3D keypoint columns
  (even if an old file still carries the key); `point3d` and the
  `aircraft_frame` helpers use `.get(variant)` so the missing key reads as
  null.
- Tests: Noisy_GT-3D expectations replaced (`"Noisy_GT" not in` 3D blocks,
  `VARIANTS_3D` schema check, grid cell disabled for 3D points, toggle test
  moved to a 2D column) + 2 new `aircraft_io` tests. Suite: 192 passing.

## 2026-11-14

### GUI: 2D GT auto-corrected to match the 3D GT projection on load
The 2D GT pixels must always be the pinhole projection of the 3D GT points.
Loaded JSON files may violate this; the viewer now verifies and corrects it.
- `_check_gt_2d_consistency()`: for every keypoint with a 3D GT (Z > 0), the
  stored 2D GT is compared to the reprojection; values further off than
  `GT2D_TOL_PX` (1e-6 px) — or missing — are re-derived in place. Runs on
  construction and on every Load JSON.
- If anything was corrected, `_show_info()` pops a modal info box (OK button
  only) listing the corrected keypoints and noting that the in-memory
  document is now consistent (Save JSON to persist). Tk-based, same
  monkeypatchable pattern as the open/save dialogs; no-op when Tk is
  unavailable.
- GT edits were already consistent (`_refresh_gt_derived` re-projects after
  every Change-GT move); noise touches Noisy_GT only.
- 9 new tests in `unitests/test_viewer_gt2d.py` (consistent file untouched,
  stale/missing 2D GT fixed to the exact reprojection, no 3D GT -> left
  alone, other variants untouched, info box on correction and silence
  otherwise, corrupt file corrected via Load and via construction).
  Suite: 201 passing.

### Scheme views: camera->P_i rays now cross the plane exactly at p_i
The virtual scheme mapped 3D points affinely (`Qc + s_air*(P - C3)`); with
the exaggerated scheme FOV that mapping disagrees with true projection, so
the ray from [0,0,0] to the mapped P_i missed the pixel-mapped p_i marker on
the image plane (visible in the Pinhole/3D-interactive views).
- `map3d` is now projection-consistent: the affine map still sets the
  virtual **depth**, but the point is re-based onto the camera ray through
  the linear pixel map of its own true projection
  (`hit(project_pixel(P)) * z_aff/fv`). Rays therefore hit the plane exactly
  at p_i whenever the stored pixels match the 3D point's projection — which
  the on-load GT consistency check now guarantees for GT; Computed points
  align with their own reprojection automatically. Noisy_GT plane markers
  (pure measurements) remain intentionally off the GT rays. The aircraft
  centre still lands exactly on Qc, so framing/anchoring is unchanged.
- 5 new tests in `unitests/test_viewer_scheme_rays.py` (GT rays through GT
  plane points, centre == anchor, Computed rays through their reprojection,
  alignment preserved after Change-GT moves under the frozen anchor, noisy
  marker off-ray). Suite: 206 passing.

### GUI: vertical tail stabilizer (fin) as an orientation cue
A derived fin segment (cf. assets/figure1.png) makes the aircraft's
orientation readable at a glance: from P1_tail along the local +Z ("up")
direction, `FIN_FRACTION = 0.20` of the body length (6 m for the 30 m GT
body). Purely visual — nothing is added to the JSON schema.
- `_fin_from_points(P1, P2, P3, P4)` / `_fin_segment(variant)`:
  tip = P1 + 0.2*|P2-P1| * normalize((P4-P3) x (P2-P1)); Computed2 wings
  fall back to Computed1, matching the drawn overlay.
- Drawn wherever the aircraft is drawn: **2D view** (projected through the
  camera, same variant as the body arrow; skipped for 2D-only variants like
  Noisy_GT which have no 3D data), **Pinhole scheme** and **3D interactive /
  Change GT** (bold on the virtual aircraft + thin on the image plane via
  the ray \cap plane point), **3D results** (on both the GT and the Computed
  overlay, at the overlay's alpha). Body colour (red), plain line (no
  arrowhead).
- 9 new tests in `unitests/test_viewer_fin.py` (starts at tail, length
  0.2*body, along local Z, perpendicular to body+wings, rotates with
  Change-GT edits, None for Noisy_GT/empty variants, Computed2 wings
  fallback, render smoke across all views). Suite: 215 passing.

### GUI: "2D results" view (f) — reprojected Computed vs measured pixels
New dropdown option between "3D results" and "Change GT". An image-plane
comparison: **GT** (filled) and **Noisy_GT** (open) measured pixels, plus the
selected Computed 3D points **reprojected through the camera** (variant
markers at the results alpha, with body/wing arrows and the tail fin for
both the GT and the computed overlay). Computed1 by default, Computed2 when
its cell is checked; Computed2 wings fall back to Computed1.
- Pixel-error box (bottom-left): per-keypoint `|measured - reprojected|` in
  px + mean, measured against **the variant that fed the last solve** (GT or
  Noisy_GT) — tracked by the re-added `_last_solve_source` (set on a
  successful solve, cleared on Load). Dotted connectors join each reference
  pixel to its reprojection. Note the errors are ~0 right after a solve
  (solutions lie on the source rays) and grow when noise is pressed
  afterwards, since the reference pixels move.
- Without Computed data the view shows the measured points and a "press
  Solve" hint; without a solve this session there is no error reference and
  the box is omitted.
- 13 new tests in `unitests/test_viewer_results2d.py` (view key, renders
  with/without data, reprojection ≈ GT after a GT solve, Computed2 wings
  fallback, error text vs GT / vs N_GT, ~0 after solve, grows after
  post-solve noise, source tracking + reset on load). Suite: 228 passing.

### Change-GT view: slide wings along the body (CrossPoint editing)
New edit controls: **w** slides the GT wing pair toward the nose, **s**
toward the tail, `GT_CROSS_STEP = 0.05` CrossPoint units per press, clamped
to [0, 1] (0 = tail, 1 = nose). The plain "s" is freed from matplotlib's
save keymap (ctrl+s still saves the figure).
- `_shift_wings_gt(d_cross)`: a non-rigid GT edit — only P3/P4 translate
  along the body direction by `(new-cur)*|body|`; body points, velocity and
  range stay put; the wings' GT 2D projections are re-derived
  (`_refresh_gt_derived`), keeping the 2D GT consistency invariant. Each
  effective press lands on the undo stack (ctrl+z); a press at the clamp is
  a no-op and pushes nothing. Wing span/direction are preserved exactly.
- Help text and the boxed controls legend list the new keys.
- 11 new tests in `unitests/test_viewer_wings_slide.py` (0.5 start, ±step
  per key, clamping both ends, body/velocity/range untouched, span and
  direction preserved, 2D GT reprojected, undo depth semantics).
  Suite: 239 passing.

### Change-GT view: wingspan (a/d) and body-length (q/e) controls
Two more non-rigid GT edits, x1.05 per press (`GT_SCALE_STEP`), clamped so
neither size drops below `GT_SIZE_MIN` (1 m); plain "q" freed from
matplotlib's quit keymap (ctrl+w still quits).
- **a / d — wingspan narrower / wider**: `_scale_wings_gt(factor)` scales
  P3/P4 about the wings midpoint; midpoint, CrossPoint, body, velocity and
  range untouched.
- **q / e — body shorter / longer**: `_scale_body_gt(factor)` scales P1/P2
  about the body midpoint (centre and range untouched) and shifts the wing
  pair so its **CrossPoint station is preserved** — resizing the fuselage
  does not move where the wings sit on it; w/s stays the dedicated
  CrossPoint control.
- Both land on the undo stack, re-derive the GT 2D projections, and are
  listed in the help text + boxed controls legend.
- 13 new tests in `unitests/test_viewer_resize.py` (exact x1.05 scaling both
  ways, midpoint/cross/body invariants for span, centre/range/span
  invariants for body, cross-station preservation at 0.75, min clamps, 2D
  reprojection, velocity untouched, undo). Suite: 252 passing.

## 2026-11-15

### Single-solution refactor: algorithm parameters + Results in the JSON
- Variants reduced to `GT / Noisy_GT / Computed`: the solver now reports
  exactly ONE solution per run (`Computed1..3` removed from `aircraft_io`,
  `main`, the GUI, both sample JSONs and all fallback logic).
- New `Algorithm_parameters` block (persisted in the document, defaults in
  `main.DEFAULT_ALGO_PARAMS`): `input_noisy` (True -> solve from Noisy_GT,
  default on) and `head_tail_solution` (`#1` / `#2` / `Average` -- which of
  the two-fold-ambiguous body solutions is reported; Average = midpoint).
- `main.solve_document(doc, params=None)` replaces the `source=` API; merge
  order is defaults <- doc block <- call params. CLI: `--gt`, `--head-tail`.
- Output JSON now also carries a `Results` block written at solve time:
  `source`, `errors_2D_px` (the 2D-results-view pixel-error table incl.
  mean) and `table_3D` (GT/Computed rows of the 3D-results table: XYZ_m,
  YPR_deg, BodyLength_m, WingsSpan_m, CrossPoint). Shared helpers
  `aircraft_stats` / `reprojection_errors_px` / `results_block` live in
  `main.py` and back both the GUI tables and the saved JSON.
- GUI: "Solve Noisy" removed; a single "Solve" button runs with the current
  parameters. New "Set Algo Params" button pops a small Tk form (Input Type:
  Noisy checkbox; Head/Tail solution dropdown) and stores the result in the
  document, so Save JSON exports parameters + solution + results together.
  Results views compare GT vs the single Computed (table columns GT/Calc).
- Tests updated throughout; new `unitests/test_viewer_algo_params.py`
  (buttons, parameter state/merge, Solve honouring the form, Results block).
  Suite: 268 passing.

### Computed 2D keypoints filled at solve time
- `solve_document` now also writes `Coordinates_2D.*.Computed`: the single
  Computed 3D solution reprojected through the camera to pixels. The 2D
  drawing paths are variant-generic, so once filled the computed p1..p4 can
  be checked in the grid and appear in every view that draws 2D keypoints
  (2D, Pinhole scheme, 3D interactive, 2D results) with the Computed diamond
  marker; saved documents carry them alongside GT/Noisy_GT.
- Tests: solver-side reprojection-equality checks in `test_solve.py`,
  viewer-side enablement/rendering checks in `test_viewer_algo_params.py`.
  Suite: 272 passing.

### "Joint with wings" head/tail option (joint single-shot solver)
- Added `reconstruction_utils.joint_solution`: the paper's Part II joint
  least-squares fit (body length, wingspan, wing attachment point alpha and
  6-DOF pose with |t|=D) of all four keypoints at once, initialised from the
  sequential solution and refined with Levenberg-Marquardt (scipy). Unlike the
  sequential path it couples body and wings through one shared pose and
  estimates where the wings meet the body instead of assuming the midpoint.
- `head_tail_solution` gained a fourth value, "Joint with wings"; when chosen,
  `main.solve_document` fills all of P1..P4 from the joint fit (keypoint vs.
  velocity weighting from `JOINT_SIGMA_PX` / `JOINT_SIGMA_V_DEG`, sig_uv
  derived from the camera focal length). The GUI's Set Algo Params dropdown
  picks it up automatically (combobox widened for the longer label); CLI:
  `--head-tail "Joint with wings"`.
- Noise-free GT solve recovers all four points to machine precision, including
  non-midpoint wing attachment (alpha != 0.5), which the sequential wings
  solver cannot.
- Tests: new `unitests/test_joint_solution.py` (exactness across poses and
  alpha, structural properties, weighting/robustness) plus joint-option cases
  in `test_solve.py` and `test_viewer_algo_params.py`. Suite: 288 passing.

### Set Algo Params remembers the last choice across runs
- The algorithm parameters chosen in the Set Algo Params form are now
  persisted to a small prefs file (`$XDG_CONFIG_HOME/reconstruct3d/
  algo_params.json`, or `~/.config/...`; override with the
  `RECONSTRUCT3D_PREFS` env var) and restored on the next launch, so the form
  opens on the values you last used instead of the built-in defaults.
- Startup priority is: built-in defaults < the loaded document's own
  `Algorithm_parameters` block < the remembered preference. The remembered
  Set-Algo-Params choice wins so it genuinely sticks across runs (otherwise the
  output JSON loaded on startup, which always carries a block, would shadow
  it). When no preference has been set yet, a document's embedded params still
  apply. Corrupt/unreadable prefs fall back to the defaults.
- `AircraftViewer(path, prefs_path=...)` gained an optional prefs path (used by
  the tests for isolation); conftest points `RECONSTRUCT3D_PREFS` at a throwaway
  temp file so the suite never touches the real user config.
- Tests: persistence round-trip, form pre-fill, doc-block-overrides-pref, and
  corrupt-prefs fallback in `test_viewer_algo_params.py`. Suite: 292 passing.

### Fix: Set Algo Params dialog now opens on the last choice
- Root cause: the viewer runs on matplotlib's Tk root, but the params form
  created a *second* `tk.Tk()` each time. Two live Tk interpreters make the
  widgets ignore their initial values, so the dialog always opened on the
  defaults regardless of the stored/remembered parameters.
- The form now opens as a `Toplevel` over the existing root (falling back to
  its own `tk.Tk()` only when there is no root), sets the checkbox and dropdown
  values explicitly from `self.algo_params`, and is made modal with
  `wait_window()`/`grab_set()` instead of a nested `mainloop()`. It therefore
  pre-fills with the current parameters both within a session and across runs
  (combined with the remembered-preference load order).
- Not exercised by the headless suite (Tk needs a display); the 293 existing
  tests still pass.
