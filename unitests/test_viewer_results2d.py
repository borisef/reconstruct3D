"""Tests for the '2D results' view (reprojected Computed vs GT/Noisy pixels)."""
import os

import numpy as np
import pytest
import matplotlib.pyplot as plt

from viewer import AircraftViewer, KEYPOINTS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.path.join(ROOT, "inputs", "aircraft_input.json")


@pytest.fixture
def viewer():
    v = AircraftViewer(INPUT)
    v.build_figure()
    yield v
    plt.close(v.fig)


def _solve(v, noisy):
    """Run the viewer's Solve with the input-type parameter set as given."""
    v.algo_params = dict(v.algo_params, input_noisy=noisy)
    v._solve()


# ── view switching ────────────────────────────────────────────────────────────

def test_view_key_is_results2d(viewer):
    viewer._on_view("2D results")
    assert viewer.view == "results2d"

def test_renders_without_computed_data(viewer):
    viewer._on_view("2D results")   # Computed null; must not raise

def test_renders_after_solve(viewer):
    _solve(viewer, noisy=False)
    viewer._on_view("2D results")   # must not raise

# ── reprojection ──────────────────────────────────────────────────────────────

def test_projection_empty_without_computed(viewer):
    assert viewer._projected_computed_2d() == {}

def test_projection_close_to_gt_after_gt_solve(viewer):
    _solve(viewer, noisy=False)
    proj = viewer._projected_computed_2d()
    assert set(proj) == set(KEYPOINTS)
    for el in KEYPOINTS:
        gt = viewer.point2d(el, "GT")
        assert np.linalg.norm(proj[el] - gt) < 0.1, el

# ── error table ───────────────────────────────────────────────────────────────

def test_error_text_none_without_solve(viewer):
    assert viewer._results2d_error_text() is None

def test_error_text_vs_gt_after_gt_solve(viewer):
    _solve(viewer, noisy=False)
    txt = viewer._results2d_error_text()
    assert "vs GT" in txt
    assert "mean" in txt
    for el2d in ["p1_tail", "p2_nose", "p3_left_wing", "p4_right_wing"]:
        assert el2d in txt

def test_error_text_vs_gt_after_noisy_solve(viewer):
    # A Noisy_GT solve shows both the noisy input error and the computed
    # error, both referenced to GT (never Computed-vs-Noisy_GT).
    _solve(viewer, noisy=True)
    txt = viewer._results2d_error_text()
    assert "vs GT" in txt
    assert "noisy" in txt and "comp" in txt
    # p1_tail row carries two numeric columns (noisy, computed).
    row = [l for l in txt.splitlines() if "p1_tail" in l][0]
    vals = [float(tok) for tok in row.split()[1:]]
    assert len(vals) == 2

def test_error_small_for_gt_solve(viewer):
    # Solutions lie on the source rays: reprojection error vs GT is tiny.
    _solve(viewer, noisy=False)
    txt = viewer._results2d_error_text()
    mean_line = [l for l in txt.splitlines() if "mean" in l][0]
    assert float(mean_line.split()[-1]) < 0.1

def test_noisy_column_matches_pixel_errors_2d(viewer):
    # After a Noisy_GT solve, the box's noisy column is the raw Noisy_GT-vs-GT
    # pixel error (the number the user compares against the computed column).
    import main as algo
    viewer._rng = np.random.default_rng(7)
    _solve(viewer, noisy=True)
    viewer._on_noise_target("2D")
    for _ in range(6):
        viewer._on_noise(up=True)
    err_n = algo.pixel_errors_2d(viewer.doc, "Noisy_GT", "GT")
    txt = viewer._results2d_error_text()
    mean_line = [l for l in txt.splitlines() if "mean" in l][0]
    noisy_val = float(mean_line.split()[1])      # noisy column, then comp
    assert noisy_val == pytest.approx(err_n["mean"], abs=0.01)
    assert err_n["mean"] > 0.5                    # noise actually moved pixels

# ── pixel_errors_2d (2D-vs-2D helper) ──────────────────────────────────────────

def test_pixel_errors_2d_zero_vs_self(viewer):
    import main as algo
    errs = algo.pixel_errors_2d(viewer.doc, "GT", "GT")
    assert errs["mean"] == pytest.approx(0.0)
    for v in errs.values():
        assert v == pytest.approx(0.0)

def test_pixel_errors_2d_known_offset(viewer):
    import main as algo
    doc = viewer.doc
    # Shift every Noisy_GT pixel by (3, 4) from GT -> |err| == 5 everywhere.
    for el2d in ["p1_tail", "p2_nose", "p3_left_wing", "p4_right_wing"]:
        g = doc["Coordinates_2D"][el2d]["GT"]
        doc["Coordinates_2D"][el2d]["Noisy_GT"] = {"u": g["u"] + 3,
                                                   "v": g["v"] + 4}
    errs = algo.pixel_errors_2d(doc, "Noisy_GT", "GT")
    assert errs["p1_tail"] == pytest.approx(5.0)
    assert errs["mean"] == pytest.approx(5.0)


# ── solve-source tracking ─────────────────────────────────────────────────────

def test_solve_records_source(viewer):
    _solve(viewer, noisy=True)
    assert viewer._last_solve_source == "Noisy_GT"
    _solve(viewer, noisy=False)
    assert viewer._last_solve_source == "GT"

def test_load_resets_source(viewer):
    _solve(viewer, noisy=False)
    viewer._ask_open = lambda: INPUT
    viewer._on_load(None)
    assert viewer._last_solve_source is None
    assert viewer._results2d_error_text() is None


# ── outlier marker (red X) ────────────────────────────────────────────────────

def _red_x(ax):
    return [l for l in ax.get_lines()
            if l.get_marker() == "x" and l.get_markeredgecolor() == "#d62728"]

def test_outlier_marker_drawn_at_flagged_keypoint(viewer):
    # A Rejection carrying outlier_idx marks that keypoint with a red X over its
    # measured (solve-source) pixel, plus an "outlier" label.
    _solve(viewer, noisy=True)
    rej = dict(viewer.doc["Rejection"] or {}, outlier_idx=2)   # p3_left_wing
    viewer.doc["Rejection"] = rej
    viewer._on_view("2D results")
    xs = _red_x(viewer.ax)
    assert len(xs) == 1
    assert any(t.get_text() == "outlier" for t in viewer.ax.texts)
    q = viewer.point2d(KEYPOINTS[2], viewer._last_solve_source or "GT")
    assert xs[0].get_xdata()[0] == pytest.approx(q[0])
    assert xs[0].get_ydata()[0] == pytest.approx(q[1])

def test_no_outlier_marker_when_idx_none(viewer):
    _solve(viewer, noisy=True)
    rej = dict(viewer.doc["Rejection"] or {}, outlier_idx=None)
    viewer.doc["Rejection"] = rej
    viewer._on_view("2D results")
    assert _red_x(viewer.ax) == []
