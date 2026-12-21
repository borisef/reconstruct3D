"""Tests for the 'Scenario results' view (per-frame error time-series)."""
import os
import types

import numpy as np
import pytest
import matplotlib.pyplot as plt

import main as algo
from viewer import AircraftViewer, COLUMNS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.path.join(ROOT, "inputs", "aircraft_input.json")


@pytest.fixture
def viewer():
    v = AircraftViewer(INPUT)
    v.build_figure()
    yield v
    plt.close(v.fig)


def _mini_scenario(v, n=3, noisy=True):
    """Wrap n solved copies of the input doc as a minimal loaded scenario.

    Uses the per-ray "#1" head/tail solution (no reject verdict, no weights),
    which is what the no-verdict / baseline-series tests here expect; the
    joint-constrained scenarios use _joint_scenario instead.
    """
    import copy
    docs = []
    v.algo_params = dict(v.algo_params, input_noisy=noisy,
                         head_tail_solution="#1")
    for _ in range(n):
        d = copy.deepcopy(v.doc)
        algo.solve_document(d, params=v.algo_params)
        docs.append(d)
    v._scenario = {"docs": docs, "n": n, "prefix": "T_", "label": "t"}
    v._last_solve_source = "Noisy_GT" if noisy else "GT"


# ── view switching ────────────────────────────────────────────────────────────

def test_view_key_is_scenario_results(viewer):
    viewer._on_view("Scenario results")
    assert viewer.view == "scenario_results"

def test_renders_without_scenario(viewer):
    viewer._on_view("Scenario results")   # placeholder path; must not raise

def test_renders_with_scenario(viewer):
    _mini_scenario(viewer)
    viewer._on_view("Scenario results")   # real plots; must not raise

# ── error series ──────────────────────────────────────────────────────────────

def test_series_none_without_scenario(viewer):
    assert viewer._scenario_error_series() is None

def test_series_none_before_any_solve(viewer):
    import copy
    docs = [copy.deepcopy(viewer.doc) for _ in range(3)]   # Computed all null
    viewer._scenario = {"docs": docs, "n": 3, "prefix": "T_", "label": "t"}
    assert viewer._scenario_error_series() is None

def test_series_shapes_and_values(viewer):
    _mini_scenario(viewer, n=4, noisy=True)
    s = viewer._scenario_error_series()
    assert list(s["frames"]) == [0, 1, 2, 3]
    for key in ("e2d_c", "e2d_n", "e3d", "body_angle", "roll"):
        assert s[key].shape == (4,)
        assert np.all(np.isfinite(s[key]))
    # Per-ray head/tail solve: Computed reprojects onto the noisy pixel, so the
    # 2D computed error vs GT matches the noisy baseline vs GT.
    assert s["e2d_c"] == pytest.approx(s["e2d_n"], abs=0.01)
    assert np.all(s["body_angle"] >= 0.0) and np.all(s["roll"] >= 0.0)

def test_series_matches_single_frame_helpers(viewer):
    _mini_scenario(viewer, n=1, noisy=True)
    s = viewer._scenario_error_series()
    d = viewer._scenario["docs"][0]
    ang = algo.orientation_errors_deg(d)
    assert s["e2d_c"][0] == pytest.approx(
        algo.reprojection_errors_px(d, "GT")["mean"])
    assert s["e2d_n"][0] == pytest.approx(
        algo.pixel_errors_2d(d, "Noisy_GT", "GT")["mean"])
    assert s["e3d"][0] == pytest.approx(algo.keypoint_errors_3d(d)["mean"])
    assert s["body_angle"][0] == pytest.approx(ang["body_angle"])
    assert s["roll"][0] == pytest.approx(ang["roll"])

# ── baseline (Noisy_GT -> GT) curve is toggleable ─────────────────────────────

def _set_variant_cells(v, variant, on):
    """Check/uncheck every 2D/3D grid cell of ``variant`` (gates its curve)."""
    for c, (_k, kind, _lbl) in enumerate(COLUMNS):
        if kind in ("2D", "3D"):
            v.visible[(c, variant)] = on

_BASELINE = "Noisy_GT → GT (baseline)"

def _ax2d_labels(v):
    return [ln.get_label() for ln in v._ax_sc2d.get_lines()]

def test_noisy_baseline_curve_toggles_with_grid_row(viewer):
    _mini_scenario(viewer, n=4, noisy=True)
    viewer._on_view("Scenario results")

    _set_variant_cells(viewer, "Noisy_GT", True)
    viewer.render()
    assert _BASELINE in _ax2d_labels(viewer)

    _set_variant_cells(viewer, "Noisy_GT", False)
    viewer.render()
    assert _BASELINE not in _ax2d_labels(viewer)

# ── rejected frames on the scenario plots ─────────────────────────────────────

def _joint_scenario(v, n=3):
    """n solved copies with the 'joint constrained' verdict attached."""
    import copy
    v.algo_params = dict(v.algo_params, input_noisy=False,
                         head_tail_solution="joint constrained")
    docs = []
    for _ in range(n):
        d = copy.deepcopy(v.doc)
        algo.solve_document(d, params=v.algo_params)
        docs.append(d)
    v._scenario = {"docs": docs, "n": n, "prefix": "T_", "label": "t"}
    v._last_solve_source = "GT"
    return docs

def test_reject_series_collected_for_joint_constrained(viewer):
    _joint_scenario(viewer, n=3)
    s = viewer._scenario_error_series()
    assert s["has_verdict"] is True
    assert s["reject"].shape == (3,)
    assert s["reject"].dtype == bool

def test_no_verdict_without_joint_constrained(viewer):
    _mini_scenario(viewer, n=3)
    s = viewer._scenario_error_series()
    assert s["has_verdict"] is False
    assert not np.any(s["reject"])

def test_scenario_renders_with_rejected_frames(viewer):
    docs = _joint_scenario(viewer, n=3)
    docs[1]["Rejection"]["reject"] = True       # force a rejected middle frame
    viewer._on_view("Scenario results")         # overlay path must not raise
    s = viewer._scenario_error_series()
    assert bool(s["reject"][1]) is True
    assert int(np.sum(s["reject"])) == 1

# ── interactive scenario plots (drag=zoom, click=frame, dbl=reset) ────────────

def _ev(ax, x_pix, xdata, dbl=False):
    return types.SimpleNamespace(inaxes=ax, x=x_pix, y=100, xdata=xdata,
                                 ydata=1.0, dblclick=dbl)

def test_scn_drag_zooms_x(viewer):
    _mini_scenario(viewer, n=10)
    viewer._on_view("Scenario results")
    ax = viewer._ax_sc2d
    viewer._on_scn_press(_ev(ax, 100, 2.0))
    viewer._on_scn_release(_ev(ax, 400, 7.0))
    assert viewer._scn_xlim == (2.0, 7.0)

def test_scn_double_click_resets(viewer):
    _mini_scenario(viewer, n=10)
    viewer._on_view("Scenario results")
    viewer._scn_xlim = (2.0, 7.0)
    viewer._on_scn_press(_ev(viewer._ax_sc2d, 100, 3.0, dbl=True))
    assert viewer._scn_xlim is None

def test_scn_click_goes_to_nearest_frame(viewer):
    _mini_scenario(viewer, n=10)
    viewer._on_view("Scenario results")
    ax = viewer._ax_sc2d
    viewer._on_scn_press(_ev(ax, 300, 5.8))
    viewer._on_scn_release(_ev(ax, 301, 5.8))   # tiny move => a click
    assert viewer._frame_idx == 6

def test_scn_press_ignored_outside_scenario_view(viewer):
    _mini_scenario(viewer, n=10)
    viewer._on_view("2D")
    viewer._on_scn_press(_ev(viewer._ax_sc2d, 100, 2.0))
    assert viewer._scn_press is None

def test_scn_renders_zoomed(viewer):
    _mini_scenario(viewer, n=10)
    viewer._scn_xlim = (2.0, 7.0)
    viewer._on_view("Scenario results")         # applies the x-zoom, must not raise
    assert viewer._ax_sc2d.get_xlim()[0] == pytest.approx(2.0, abs=0.01)


# ── outlier report section (injected vs detected) ─────────────────────────────

def _scn_with(viewer, docs):
    viewer._scenario = {"docs": docs, "n": len(docs), "prefix": "T_", "label": "t"}


def test_outlier_report_counts_injected_detected_false_missed(viewer):
    # single-frame path (no Temporal_outliers_2D field on the docs)
    _scn_with(viewer, [
        {"Outlier_2D": ["p2_nose"], "Rejection": {"outlier_idx": 1}},      # correct
        {"Outlier_2D": ["p3_left_wing"], "Rejection": {"outlier_idx": None}},  # missed
        {"Outlier_2D": [], "Rejection": {"outlier_idx": 0}},               # false pos
        {"Outlier_2D": ["p1_tail"], "Rejection": {"outlier_idx": 2}},      # false + missed
        {"Outlier_2D": [], "Rejection": {"outlier_idx": None}},
    ])
    txt = "\n".join(viewer._outlier_report_lines())
    assert "OUTLIERS  (injected vs detected, single-frame)" in txt
    assert "injected      : 3 kpts in 3 frames" in txt
    assert "detected      : 3 kpts flagged" in txt
    assert "correct       : 1" in txt
    assert "false detect  : 2" in txt
    assert "missed        : 2" in txt


def test_outlier_report_uses_temporal_when_present(viewer):
    # When the pipeline ran temporal detection, the report tallies it per keypoint.
    _scn_with(viewer, [
        {"Outlier_2D": ["p2_nose"], "Temporal_outliers_2D": ["p2_nose"]},     # correct
        {"Outlier_2D": ["p3_left_wing"], "Temporal_outliers_2D": []},         # missed
        {"Outlier_2D": [], "Temporal_outliers_2D": ["p1_tail"]},              # false pos
        {"Outlier_2D": [], "Temporal_outliers_2D": []},
    ])
    txt = "\n".join(viewer._outlier_report_lines())
    assert "OUTLIERS  (injected vs detected, temporal)" in txt
    assert "injected      : 2 kpts in 2 frames" in txt
    assert "detected      : 2 kpts flagged" in txt
    assert "correct       : 1  (recall 50%)" in txt
    assert "false detect  : 1" in txt
    assert "missed        : 1" in txt


def test_outlier_report_falls_back_to_single_frame_when_temporal_empty(viewer):
    # Multi-frame detection off: the pipeline writes Temporal_outliers_2D = []
    # on every doc. The report must still surface the single-frame outlier_mode
    # verdict (Rejection.outlier_idx), not pick the temporal branch and show 0.
    _scn_with(viewer, [
        {"Outlier_2D": ["p2_nose"], "Temporal_outliers_2D": [],
         "Rejection": {"outlier_idx": 1}},                       # correct
        {"Outlier_2D": [], "Temporal_outliers_2D": [],
         "Rejection": {"outlier_idx": 0}},                       # false pos
    ])
    txt = "\n".join(viewer._outlier_report_lines())
    assert "OUTLIERS  (injected vs detected, single-frame)" in txt
    assert "detected      : 2 kpts flagged" in txt
    assert "correct       : 1" in txt


def test_outlier_report_empty_without_scenario(viewer):
    assert viewer._outlier_report_lines() == []


def test_outlier_report_injected_only_before_solve(viewer):
    _scn_with(viewer, [{"Outlier_2D": ["p2_nose"], "Rejection": None}])
    txt = "\n".join(viewer._outlier_report_lines())
    assert "injected      : 1 kpts in 1 frames" in txt
    assert "detection stats" in txt            # no verdict yet


def test_outlier_report_absent_when_none_injected_and_unsolved(viewer):
    _scn_with(viewer, [{"Outlier_2D": [], "Rejection": None}])
    assert viewer._outlier_report_lines() == []
