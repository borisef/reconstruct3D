"""Tests for the temporal trajectory filter (trajectory_filter.py) and its GUI
wiring (Set Filter Params / Filter All)."""
import copy
import os

import numpy as np
import pytest
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

import aircraft_io as aio
import reconstruction_utils as ru
import main as algo
import trajectory_filter as tf
import viewer as viewer_mod
from viewer import AircraftViewer, FILT, COLUMNS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.path.join(ROOT, "inputs", "aircraft_input.json")

CAM = {"fov_X_deg": 0.5, "fov_Y_deg": 0.5, "H_pixels": 512, "W_pixels": 512}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _doc_from_pose(center, ypr_deg, body_len=10.0, span=12.0, cross=0.45,
                   reject=False, computed=True):
    """A minimal solved document whose Computed solution is the given pose."""
    P = tf.rebuild_keypoints(center, np.deg2rad(ypr_deg), body_len, span, cross)
    doc = {"Camera_parameters": dict(CAM),
           "Coordinates_3D": {}, "Coordinates_2D": {}}
    for k in aio.KEYPOINTS_3D:
        doc["Coordinates_3D"][k] = aio.variant_block(aio.VARIANTS_3D)
    for k in aio.KEYPOINTS_2D:
        doc["Coordinates_2D"][k] = aio.variant_block()
    if computed:
        for k, Pk in zip(aio.KEYPOINTS_3D, P):
            doc["Coordinates_3D"][k]["Computed"] = aio.vec3(Pk)
    if reject:
        doc["Rejection"] = {"reject": True, "hard_reasons": ["TEST"]}
    return doc


def _const_accel_scenario(n=30, gap=range(12, 17), noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    cx = 0.0 + 1.0 * t + 0.05 * t ** 2
    cy = -5.0 + 0.3 * t
    cz = 150.0 - 0.8 * t
    yaw = 10 + 0.5 * t
    pitch = -5 + 0.1 * t
    roll = 2 * np.sin(t / 5)
    docs, truth = [], []
    gapset = set(gap)
    for i in range(n):
        c = np.array([cx[i], cy[i], cz[i]])
        truth.append(c)
        cn = c + rng.normal(0, noise, 3) if noise else c
        docs.append(_doc_from_pose(cn, [yaw[i], pitch[i], roll[i]],
                                   reject=(i in gapset)))
    return docs, truth, gapset


# --------------------------------------------------------------------------- #
# filter_params validation
# --------------------------------------------------------------------------- #
def test_filter_params_defaults():
    p = tf.filter_params()
    assert p["method"] == "kalman"
    assert p["channels"] == "x,y,z,yaw,pitch,roll"
    assert p["geometry_mode"] == "constant"       # rigid body by default
    assert isinstance(p["window_size"], int)


def test_filter_params_channels_normalised():
    p = tf.filter_params({"channels": "roll, x ,x"})
    assert p["channels"] == "x,roll"          # canonical order, de-duplicated


@pytest.mark.parametrize("bad", [
    {"method": "nope"},
    {"channels": "wing"},
    {"window_size": 2, "poly_degree": 2},     # window must exceed degree
    {"dt_seconds": 0},
    {"meas_noise_pos_m": -1},
    {"geometry_mode": "nope"},
    {"meas_noise_geom": -1},
    {"process_noise_geom": -1},
])
def test_filter_params_rejects_bad(bad):
    with pytest.raises(ValueError):
        tf.filter_params(bad)


# --------------------------------------------------------------------------- #
# pose <-> keypoints round-trip
# --------------------------------------------------------------------------- #
def test_rebuild_roundtrips_compute_6dof():
    center = np.array([3.0, -2.0, 120.0])
    ypr = np.array([20.0, -8.0, 15.0])
    P = tf.rebuild_keypoints(center, np.deg2rad(ypr), 10.0, 12.0, 0.45)
    pose = ru.compute_6dof(*P)
    assert np.linalg.norm(pose["translation"] - center) < 1e-9
    got = np.rad2deg([pose["yaw"], pose["pitch"], pose["roll"]])
    assert np.allclose(got, ypr, atol=1e-6)


# --------------------------------------------------------------------------- #
# filter_scenario
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["kalman", "poly"])
def test_filter_recovers_track_and_fills_gap(method):
    docs, truth, gap = _const_accel_scenario(noise=0.3, seed=1)
    res = tf.filter_scenario(docs, {"method": method, "dt_seconds": 1.0,
                                    "window_size": 7, "poly_degree": 2})
    assert all(b is not None for b in res)
    for i, b in enumerate(res):
        assert b["source"] == ("predicted" if i in gap else "measured")
        # the filled gap frames get a reprojected set of keypoints
        assert b["coords_2d"]["p2_nose"] is not None
        assert docs[i]["Filtered"] is b
        # raw Computed untouched on accepted frames
        if i not in gap:
            assert docs[i]["Coordinates_3D"]["P1_tail"]["Computed"] is not None
    errs = [np.linalg.norm(np.array(b["xyz"]) - truth[i])
            for i, b in enumerate(res)]
    assert np.mean(errs) < 1.0            # recovers the smooth track


def test_fill_rejected_false_leaves_gaps_empty():
    docs, _, gap = _const_accel_scenario(noise=0.0)
    res = tf.filter_scenario(docs, {"fill_rejected": False})
    for i in gap:
        assert res[i] is None
        assert docs[i]["Filtered"] is None


def test_no_measurements_returns_all_none():
    docs, _, _ = _const_accel_scenario(n=4, gap=range(4))   # every frame rejected
    res = tf.filter_scenario(docs, {})
    assert res == [None, None, None, None]


def test_reproject_toggle_off_skips_pixels():
    docs, _, _ = _const_accel_scenario(n=5, gap=())
    res = tf.filter_scenario(docs, {"reproject_update_results": False})
    assert all(res[i]["coords_2d"]["p2_nose"] is None for i in range(5))


def test_noiseless_filtered_matches_computed():
    # A pure constant-acceleration track with no gaps and no noise: the causal
    # trailing-window poly reproduces the (quadratic) centre exactly every frame.
    docs, truth, _ = _const_accel_scenario(n=20, gap=(), noise=0.0)
    res = tf.filter_scenario(docs, {"method": "poly", "window_size": 5,
                                    "poly_degree": 2})
    for i, b in enumerate(res):
        assert np.linalg.norm(np.array(b["xyz"]) - truth[i]) < 1e-6


# --------------------------------------------------------------------------- #
# causality (forward-only): no frame may use a later frame
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("params", [
    {"method": "kalman"},
    {"method": "poly", "window_size": 7},
    {"method": "kalman", "geometry_mode": "constant"},
    {"method": "kalman", "geometry_mode": "filter"},
    {"method": "poly", "geometry_mode": "per_frame", "window_size": 5},
])
def test_causal_no_future_dependence(params):
    base, _, _ = _const_accel_scenario(n=25, gap=(10, 11), noise=0.2, seed=5)
    d1 = copy.deepcopy(base)
    tf.filter_scenario(d1, params)
    early = {k: list(d1[5]["Filtered"]["coords_3d"][k]) for k in aio.KEYPOINTS_3D}
    # corrupt a LATER frame (index 20) by translating its aircraft far away
    # (keeps a valid rigid body, but a big change later in time) and re-filter
    d2 = copy.deepcopy(base)
    for k in aio.KEYPOINTS_3D:
        e = d2[20]["Coordinates_3D"][k]["Computed"]
        d2[20]["Coordinates_3D"][k]["Computed"] = \
            aio.vec3([e["X"] + 500.0, e["Y"] + 500.0, e["Z"]])
    tf.filter_scenario(d2, params)
    for k in aio.KEYPOINTS_3D:
        assert np.allclose(early[k], d2[5]["Filtered"]["coords_3d"][k]), params


# --------------------------------------------------------------------------- #
# geometry filtering (rigid body)
# --------------------------------------------------------------------------- #
def _rigid_noisy_scenario(n=40, seed=0, bl=10.0, sp=12.0, cr=0.45):
    rng = np.random.default_rng(seed)
    docs = []
    for i in range(n):
        c = np.array([i * 0.5, -2 + 0.1 * i, 120 - 0.3 * i])
        docs.append(_doc_from_pose(
            c, [10 + 0.2 * i, -3.0, 2.0],
            body_len=bl + rng.normal(0, 0.5),
            span=sp + rng.normal(0, 2.0),          # noisy wing span
            cross=cr + rng.normal(0, 0.05)))
    return docs, (bl, sp, cr)


def _filtered_span_series(docs):
    out = []
    for d in docs:
        c3 = {k: {"Computed": aio.vec3(d["Filtered"]["coords_3d"][k])}
              for k in aio.KEYPOINTS_3D}
        out.append(algo.aircraft_stats({"Coordinates_3D": c3},
                                       "Computed")["wing_span"])
    return np.array(out)


def test_geometry_constant_more_stable_and_accurate():
    docs, (bl, sp, cr) = _rigid_noisy_scenario()
    dC = copy.deepcopy(docs)
    tf.filter_scenario(dC, {"geometry_mode": "constant"})
    dP = copy.deepcopy(docs)
    tf.filter_scenario(dP, {"geometry_mode": "per_frame"})
    sC, sP = _filtered_span_series(dC), _filtered_span_series(dP)
    # constant mode: far less frame-to-frame variation and closer to true span
    assert sC.std() < 0.3 * sP.std()
    assert np.mean(np.abs(sC - sp)) < np.mean(np.abs(sP - sp))


def test_geometry_filter_mode_runs():
    docs, _ = _rigid_noisy_scenario(n=20)
    res = tf.filter_scenario(docs, {"geometry_mode": "filter"})
    assert all(b is not None for b in res)


# --------------------------------------------------------------------------- #
# GUI wiring
# --------------------------------------------------------------------------- #
@pytest.fixture
def viewer():
    v = AircraftViewer(INPUT)
    v.build_figure()
    yield v
    plt.close(v.fig)


def _load_mini_scenario(v, n=12, gap=(5, 6)):
    """n solved copies of the viewer's real input doc (so GT/velocity/range are
    present), with ``gap`` frames marked rejected to exercise gap-filling.

    Pins the per-ray "#1" solution with the stabilizer off -- the neutral
    baseline these filter tests were written against (no verdict, no weights,
    no gimbal de-rotation); tests that need those turn them on explicitly."""
    v.algo_params = dict(v.algo_params, input_noisy=True,
                         head_tail_solution="#1", use_stabilizer_filter=False)
    docs = []
    for i in range(n):
        d = copy.deepcopy(v.doc)
        algo.solve_document(d, params=v.algo_params)
        if i in set(gap):                 # simulate a rejected (gap) frame
            d["Rejection"] = {"reject": True, "hard_reasons": ["TEST"],
                              "reasons": ["TEST"]}
        docs.append(d)
    v._scenario = {"docs": docs, "n": n, "prefix": "T_", "label": "t",
                   "camera": {"H": 512, "W": 512, "FOV_H": 0.5, "FOV_V": 0.5},
                   "views": [{"id": i} for i in range(n)],
                   "coords": [{} for _ in range(n)], "meta": None}
    v._last_solve_source = "Noisy_GT"
    v._frame_idx = 0
    v.doc = docs[0]                 # as _on_load_scenario does
    return docs


def test_viewer_has_filter_controls(viewer):
    assert hasattr(viewer, "_btn_filter_params")
    assert hasattr(viewer, "_btn_filter_all")
    assert viewer.filter_params["method"] in tf.METHOD_OPTIONS


def test_filter_all_populates_filtered_blocks(viewer):
    docs = _load_mini_scenario(viewer)
    viewer._on_filter_all(None)
    assert viewer._scenario["filtered"] is True
    assert all(d.get("Filtered") is not None for d in docs)
    # a rejected frame is filled and flagged predicted
    assert docs[5]["Filtered"]["source"] == "predicted"


def test_filter_all_warns_when_stabilizer_on_without_gimbal_pose(viewer):
    # Issue #5: the mini scenario has no Gimbal_pose, so the stabilizer no-ops.
    # Filter All must say so instead of silently ignoring the toggle.
    _load_mini_scenario(viewer)
    viewer.algo_params = dict(viewer.algo_params, use_stabilizer_filter=True)
    summary = viewer._on_filter_all(None)
    assert "stabilizer ON but no Gimbal_pose" in summary
    assert "stabilizer ON but no Gimbal_pose" in viewer._status.get_text()


def test_filter_all_no_stabilizer_warning_without_toggle(viewer):
    _load_mini_scenario(viewer)
    summary = viewer._on_filter_all(None)
    assert "stabilizer ON" not in summary


def test_scenario_output_carries_filtered_fields(viewer):
    _load_mini_scenario(viewer)
    viewer._on_filter_all(None)
    out = viewer._build_scenario_output()
    for key in ("filtered_coord_wrt_camera", "filtered_ypr_deg_wrt_camera",
                "filtered_camera_view", "filter_params"):
        assert key in out
    # non-destructive: raw computed fields still present and intact
    assert "computed_coord_wrt_camera" in out
    assert len(out["filtered_coord_wrt_camera"]) == viewer._scenario["n"]


def test_scenario_output_omits_filtered_before_filtering(viewer):
    _load_mini_scenario(viewer)
    out = viewer._build_scenario_output()
    assert "filtered_coord_wrt_camera" not in out


def test_scenario_output_saves_per_frame_weights(viewer):
    # The confidence weights that fed a weighted solve must be saved for repro.
    _load_mini_scenario(viewer)
    viewer.algo_params = dict(viewer.algo_params,
                              head_tail_solution="joint constrained")
    viewer.weight_params = dict(viewer.weight_params, disable_weights=False)
    viewer._on_solve_full(None)
    out = viewer._build_scenario_output()
    assert "computed_weights" in out
    assert len(out["computed_weights"]) == viewer._scenario["n"]
    w0 = next(w for w in out["computed_weights"] if w is not None)
    assert set(aio.KEYPOINTS_2D) <= set(w0)


def test_scenario_output_omits_weights_when_disabled(viewer):
    _load_mini_scenario(viewer)                 # default: weights disabled
    out = viewer._build_scenario_output()
    assert "computed_weights" not in out


def test_scenario_output_is_complete_for_reproduction(viewer):
    # Save All must carry inputs (GT), the noise realisation, every parameter
    # set, provenance and the outputs -- enough to analyse and reproduce a run.
    _load_mini_scenario(viewer)
    viewer._on_solve_full(None)
    out = viewer._build_scenario_output()
    for key in ("camera", "camera_view", "coords_wrt_camera", "metadata",
                "noisy_camera_view", "noisy_metadata", "noise_params",
                "algorithm_params", "weight_params", "filter_params",
                "frame_times_s", "software", "scenario_source",
                "computed_coord_wrt_camera", "computed_ypr_deg_wrt_camera",
                "computed_camera_view", "computed_rejection",
                "filtered_coord_wrt_camera"):
        assert key in out, f"Save All missing {key!r}"


def test_scenario_results_renders_with_filter(viewer):
    _load_mini_scenario(viewer)
    viewer._on_filter_all(None)
    s = viewer._scenario_error_series()
    assert "filtered" in s
    viewer._on_view("Scenario results")   # must not raise with the overlay
    # The stats moved to the report view; the results plot no longer boxes them.
    viewer._on_view("Scenario: Report")
    box = " ".join(t.get_text() for t in viewer.ax.texts)
    assert "2D filtered" in box and "filt<comp" in box
    assert "noisy wins" in box and "comp  wins" in box


def test_filtcmp_is_a_grid_variant(viewer):
    from viewer import FILT, DISPLAY_VARIANTS
    assert FILT in DISPLAY_VARIANTS
    assert viewer._grid.nrows == len(DISPLAY_VARIANTS)
    docs = _load_mini_scenario(viewer)
    # before filtering: FiltCmp disabled everywhere; point lookups return None
    c = viewer._col_index("P1_tail", "3D")
    assert not viewer._cell_enabled(c, FILT)
    viewer._on_filter_all(None)
    # after Filter All: FiltCmp enabled and auto-checked on keypoint columns
    assert viewer._cell_enabled(c, FILT)
    assert viewer.visible[(c, FILT)] is True
    assert viewer.point3d("P1_tail", FILT) is not None
    assert viewer.point2d("P1_tail", FILT) is not None
    assert viewer.velocity(FILT) is None          # no filtered velocity


def test_filtcmp_renders_in_all_views(viewer):
    _load_mini_scenario(viewer)
    viewer._on_filter_all(None)
    for name in ("2D", "2D results", "3D results", "3D interactive",
                 "Pinhole (scheme)"):
        viewer._on_view(name)                     # must not raise with FiltCmp on


def test_results_views_respond_to_grid(viewer):
    from viewer import KEYPOINTS
    _load_mini_scenario(viewer)
    viewer._on_solve_by_frame(None)   # auto-shows Computed
    viewer._on_view("2D results")
    n_all = len(viewer.ax.lines)
    # uncheck Computed on every 2D keypoint column -> its markers disappear
    for el in KEYPOINTS:
        viewer.visible[(viewer._col_index(el, "2D"), "Computed")] = False
    viewer.render()
    assert len(viewer.ax.lines) < n_all


def test_scenario_dims_view_renders(viewer):
    _load_mini_scenario(viewer)
    viewer._on_solve_by_frame(None)
    s = viewer._scenario_dims_series()
    # Now carries predicted values AND the GT reference for each dimension.
    assert s is not None
    assert {"bl_c", "ws_c", "al_c", "bl_gt", "ws_gt", "al_gt"} <= set(s)
    viewer._on_filter_all(None)
    s = viewer._scenario_dims_series()
    assert s["filtered"] is True
    viewer._on_view("Scenario: Dimensions")       # must not raise
    # Each panel carries a horizontal GT reference line labelled "GT ...".
    labels = [t.get_text() for ax in (viewer._ax_sc2d, viewer._ax_sc3d,
                                      viewer._ax_scang)
              for t in ax.get_legend().get_texts()]
    assert any(t.startswith("GT") for t in labels)


def _set_variant_cells(viewer, variant, on):
    for c, (_k, kind, _l) in enumerate(COLUMNS):
        if kind in ("2D", "3D"):
            viewer.visible[(c, variant)] = bool(on) and \
                viewer._cell_enabled(c, variant)


def test_scenario_results_curves_follow_grid(viewer):
    _load_mini_scenario(viewer)
    viewer._on_solve_by_frame(None)   # auto-shows Computed
    viewer._on_filter_all(None)        # auto-shows FiltCmp
    viewer._on_view("Scenario results")
    # The baseline curve follows its own Noisy_GT grid row (see
    # test_viewer_scenario_results.test_noisy_baseline_curve_toggles_with_grid_row);
    # show that row so the baseline is drawn, and keep it on while toggling the
    # Computed/Filt rows below -- the baseline must not depend on those.
    _set_variant_cells(viewer, "Noisy_GT", True)
    viewer.render()

    def labels():
        return set(viewer._ax_sc2d.get_legend_handles_labels()[1]) \
            | set(viewer._ax_sc3d.get_legend_handles_labels()[1]) \
            | set(viewer._ax_scang.get_legend_handles_labels()[1]) \
            | set(viewer._ax_scroll.get_legend_handles_labels()[1])

    both = labels()
    assert "Computed → GT" in both and "Filtered → GT" in both
    assert "Noisy_GT → GT (baseline)" in both
    # Roll lives in its own (4th) panel now.
    assert viewer._ax_scroll.get_visible()
    # Every panel carries the same Computed / Filtered entries.
    for ax in viewer._scn_axes():
        lab = set(ax.get_legend_handles_labels()[1])
        assert {"Computed → GT", "Filtered → GT"} <= lab

    # Toggle the Cmp row off -> all Computed curves vanish, Filtered stays.
    _set_variant_cells(viewer, "Computed", False)
    viewer.render()
    off_c = labels()
    assert "Computed → GT" not in off_c
    assert "Filtered → GT" in off_c
    assert "Noisy_GT → GT (baseline)" in off_c     # baseline is always drawn

    # Toggle the Filt row off too -> filtered curves vanish, baseline remains.
    _set_variant_cells(viewer, FILT, False)
    viewer.render()
    off_both = labels()
    assert "Filtered → GT" not in off_both
    assert "Noisy_GT → GT (baseline)" in off_both


def _line_colors(ax):
    """{legend label: set of hex colours} of an axes' labelled lines."""
    out = {}
    for ln in ax.get_lines():
        lab = ln.get_label()
        if not lab.startswith("_"):
            out.setdefault(lab, set()).add(mcolors.to_hex(ln.get_color()))
    return out


def test_scenario_plots_share_the_variant_colours(viewer):
    # Noisy / Computed / Filtered have one colour each in every scenario panel
    # (the filtered roll line used to take the roll colour).
    _load_mini_scenario(viewer)
    viewer._on_solve_by_frame(None)
    viewer._on_filter_all(None)
    _set_variant_cells(viewer, "Noisy_GT", True)   # baseline follows the N_GT row
    want = {"Noisy_GT → GT (baseline)": {viewer_mod.SCN_NOISY},
            "Computed → GT": {viewer_mod.SCN_COMPUTED},
            "Filtered → GT": {viewer_mod.SCN_FILTERED},
            "Computed": {viewer_mod.SCN_COMPUTED},
            "Filtered": {viewer_mod.SCN_FILTERED}}
    seen = set()
    for view, axes in (("Scenario results", viewer._scn_axes()),
                       ("Scenario: Dimensions", viewer._scn_axes()[:3])):
        viewer._on_view(view)
        for ax in axes:
            for lab, cols in _line_colors(ax).items():
                if lab in want:
                    assert cols == want[lab], (view, lab, cols)
                    seen.add(lab)
                elif lab.startswith("GT"):
                    assert cols == {viewer_mod.SCN_GT}
    assert seen == set(want)
    assert len({viewer_mod.SCN_NOISY, viewer_mod.SCN_COMPUTED,
                viewer_mod.SCN_FILTERED, viewer_mod.SCN_GT}) == 4


def test_scenario_dims_curves_follow_grid(viewer):
    _load_mini_scenario(viewer)
    viewer._on_solve_by_frame(None)
    viewer._on_filter_all(None)
    viewer._on_view("Scenario: Dimensions")

    def labels():
        return set(viewer._ax_sc2d.get_legend_handles_labels()[1])

    assert "Computed" in labels() and "Filtered" in labels()
    _set_variant_cells(viewer, "Computed", False)
    viewer.render()
    assert "Computed" not in labels() and "Filtered" in labels()
    assert any(t.startswith("GT") for t in labels())   # GT line always drawn


def test_scenario_report_view_renders(viewer):
    _load_mini_scenario(viewer)
    viewer._on_solve_by_frame(None)
    viewer._on_filter_all(None)
    viewer._on_view("Scenario: Report")            # must not raise
    txt = " ".join(t.get_text() for t in viewer.ax.texts)
    # Error means + both who-wins tallies + dimension errors all live here now.
    assert "BodyLength" in txt and "WingsSpan" in txt and "Alpha" in txt
    assert "WHO WINS 2D" in txt and "WHO WINS 3D" in txt
    assert "2D beats noise" in txt


def test_solve_by_frame_clears_stale_filter(viewer):
    docs = _load_mini_scenario(viewer)
    viewer._on_filter_all(None)
    assert viewer._scenario.get("filtered") is True
    viewer._on_solve_by_frame(None)
    assert viewer._scenario.get("filtered") is False
    assert all(d.get("Filtered") is None for d in docs)


# --------------------------------------------------------------------------- #
# GUI: Solve Full = Solve by Frame -> Fix Flip -> Rigid Refit -> Filter All
# --------------------------------------------------------------------------- #
_PIPELINE = ("_on_solve_by_frame", "_on_fix_flip", "_on_rigid_refit",
             "_on_filter_all")


def _fake_steps(viewer, monkeypatch, fail=None):
    """Replace the four step handlers by recorders; ``fail`` returns None."""
    calls = []
    for name in _PIPELINE:
        def step(_e, name=name):
            calls.append(name)
            return None if name == fail else name[4:]
        monkeypatch.setattr(viewer, name, step)
    return calls


def test_solve_full_requires_a_scenario(viewer, monkeypatch):
    shown = []
    monkeypatch.setattr(viewer, "_show_info", lambda t, m: shown.append(t))
    calls = _fake_steps(viewer, monkeypatch)
    assert viewer._on_solve_full(None) is None
    assert shown == ["Solve Full"] and calls == []


def test_solve_full_runs_as_one_online_pass(viewer, monkeypatch):
    # Solve Full is now a single causal pass (online_pipeline), not a delegation
    # to the four batch handlers: those must NOT be called.
    n = len(_load_mini_scenario(viewer))
    calls = _fake_steps(viewer, monkeypatch)
    summary = viewer._on_solve_full(None)
    assert calls == []
    assert summary.startswith(f"solved {n}/{n}")
    assert "filtered" in summary
    assert viewer._status.get_text().endswith(
        f"[solve full (real-time): {summary}]")


def test_solve_full_surfaces_a_tracker_error(viewer, monkeypatch):
    _load_mini_scenario(viewer)

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(viewer_mod.op, "OnlineTracker", boom)
    assert viewer._on_solve_full(None) is None
    assert viewer._status.get_text().startswith("solve full failed:")


def test_solve_full_equals_pressing_the_four_buttons(viewer):
    # The regression guarantee: the single online pass yields exactly the state
    # that pressing Solve by Frame -> Fix Flip -> Rigid Refit -> Filter All does.
    import json
    docs = _load_mini_scenario(viewer)
    n = len(docs)

    def snapshot():
        return [json.dumps(viewer_mod._jsonable(
            {k: d.get(k) for k in ("Coordinates_3D", "Rejection", "Flip_fix",
                                   "Rigid_refit", "Filtered")}),
            sort_keys=True) for d in docs]

    summary = viewer._on_solve_full(None)
    assert summary.startswith(f"solved {n}/{n}; flip ")
    assert "; refit " in summary
    assert summary.split("; ")[-1].startswith(f"filtered {n}/{n}")
    assert viewer._status.get_text().endswith(
        f"[solve full (real-time): {summary}]")
    assert viewer._scenario["filtered"] is True
    assert {"flip_fix_run", "rigid_refit_run"} <= set(viewer._scenario)
    assert viewer._save_all_enabled
    full = snapshot()
    for name in _PIPELINE:                      # the same four, one at a time
        assert getattr(viewer, name)(None) is not None
    assert snapshot() == full


def test_solve_buttons_labels_and_weight(viewer):
    assert viewer._btn_solve_full.label.get_text() == "Solve\nFull"
    assert viewer._btn_solve_full.label.get_fontweight() == "bold"
    assert viewer._btn_solve_by_frame.label.get_text() == "Solve by\nFrame"
    assert viewer._btn_solve_by_frame.label.get_fontweight() == "normal"
