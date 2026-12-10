"""Tests for the temporal trajectory filter (trajectory_filter.py) and its GUI
wiring (Set Filter Params / Filter All)."""
import copy
import os

import numpy as np
import pytest
import matplotlib.pyplot as plt

import aircraft_io as aio
import reconstruction_utils as ru
import main as algo
import trajectory_filter as tf
from viewer import AircraftViewer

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
    # A pure constant-acceleration track with no gaps and no noise: filtering
    # must not move the accepted poses appreciably.
    docs, truth, _ = _const_accel_scenario(n=20, gap=(), noise=0.0)
    res = tf.filter_scenario(docs, {"method": "poly", "window_size": 5,
                                    "poly_degree": 2})
    for i, b in enumerate(res):
        assert np.linalg.norm(np.array(b["xyz"]) - truth[i]) < 1e-6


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
    present), with ``gap`` frames marked rejected to exercise gap-filling."""
    v.algo_params = dict(v.algo_params, input_noisy=True)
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


def test_scenario_results_renders_with_filter(viewer):
    _load_mini_scenario(viewer)
    viewer._on_filter_all(None)
    s = viewer._scenario_error_series()
    assert "filtered" in s
    viewer._on_view("Scenario results")   # must not raise with the overlay
    # the aggregate stats box must report the filtered trajectory + 3-way wins
    box = " ".join(t.get_text() for t in viewer._ax_sc2d.texts)
    assert "2D filtered" in box and "filt<comp" in box
    assert "noisy  wins" in box and "comp   wins" in box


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
    viewer._on_solve_all(None)                 # auto-shows Computed
    viewer._on_view("2D results")
    n_all = len(viewer.ax.lines)
    # uncheck Computed on every 2D keypoint column -> its markers disappear
    for el in KEYPOINTS:
        viewer.visible[(viewer._col_index(el, "2D"), "Computed")] = False
    viewer.render()
    assert len(viewer.ax.lines) < n_all


def test_scenario_dims_view_renders(viewer):
    _load_mini_scenario(viewer)
    viewer._on_solve_all(None)
    s = viewer._scenario_dims_series()
    assert s is not None and {"bl_c", "ws_c", "al_c"} <= set(s)
    viewer._on_filter_all(None)
    s = viewer._scenario_dims_series()
    assert s["filtered"] is True
    viewer._on_view("Scenario: Dimensions")       # must not raise
    box = " ".join(t.get_text() for t in viewer._ax_sc2d.texts)
    assert "BodyLength" in box and "WingsSpan" in box and "Alpha" in box


def test_solve_all_clears_stale_filter(viewer):
    docs = _load_mini_scenario(viewer)
    viewer._on_filter_all(None)
    assert viewer._scenario.get("filtered") is True
    viewer._on_solve_all(None)
    assert viewer._scenario.get("filtered") is False
    assert all(d.get("Filtered") is None for d in docs)
